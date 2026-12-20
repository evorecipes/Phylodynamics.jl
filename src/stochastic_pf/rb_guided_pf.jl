"""
    rb_guided_pf.jl

Catalyst-driven Marginal-Lineage Guided Particle Filter (`run_rb_pf`) with:
1. Zero-allocation fixed-step RK4 backward Riccati lookahead guide (`build_doob_guide!`)
   computed directly from any compiled `Catalyst.ReactionSystem` (`StochasticPhyloModel`)
   in < 0.05 ms.
2. Pre-allocated `RBParticleFilterWorkspace` with contiguous column-major particle
   arrays `(n_species x Np)` and `(m x n_lineages x Np)` and zero-allocation
   in-place `PFNoise` proposals (`propose_correlated_noise!`) for CPM-PMMH.
3. Exact-jump, pure CLE, and one-way mid-interval Hybrid Exact-Gillespie / CLE
   demographic propagation (exact discrete jumps below `hybrid_threshold`, O(1) CLE above).
4. Heuristic state-aware Riccati-guided demographic drift with exact Radon-Nikodym
   (discrete) / Girsanov (CLE) importance-sampling weight correction preserving the
   active demographic target (exact CTMC in `:exact_jump`; clipped Euler-Maruyama
   CLE in `:cle`/`:hybrid`).
5. Marginal lineage-state filtering (`Q ∈ ℝ^{m×ℓ}`) using closed-form 2×2 matrix
   exponentials for 2-deme models: exact for `m = 1` and `ℓ ≤ 1`, and Boyen-Koller
   assumed-density marginalization with Poisson-binomial capacity conditioning for
   `m > 1, ℓ > 1`.
"""


# ---------------------------------------------------------------------------
# Zero-Allocation Fast Fixed-Step RK4 Backward Riccati Doob-h Guide
# ---------------------------------------------------------------------------

"""
    DoobGuide

Holds the deterministic ODE reference trajectory `X̄(t)` and the backward
Riccati unsampled-lineage survival probabilities `g_k(t) ∈ (0, 1]` for each
infected deme `k = 1..m`, computed directly from a `StochasticPhyloModel`
via a zero-allocation in-place 4th-order Runge-Kutta integrator.
For LBDP, `g_1(t)` matches the exact analytical `G(t)` in `lbdp_exact` to < 1e-5.
"""
mutable struct DoobGuide
    m::Int
    n_sp::Int
    n_grid::Int
    t_grid::Vector{Float64}
    X_ref::Matrix{Float64}      # n_sp x n_grid
    g_vals::Matrix{Float64}     # m x n_grid (unsampled survival prob g_k(t))
    log_g::Matrix{Float64}      # m x n_grid (precomputed log g_k(t) <= 0)
    # Pre-allocated RK4 scratch buffers (zero heap allocation on update!)
    k1_x::Vector{Float64}
    k2_x::Vector{Float64}
    k3_x::Vector{Float64}
    k4_x::Vector{Float64}
    u_tmp::Vector{Float64}
    k1_g::Vector{Float64}
    k2_g::Vector{Float64}
    k3_g::Vector{Float64}
    k4_g::Vector{Float64}
    g_tmp::Vector{Float64}
    g_stage::Vector{Float64}
    u_mid::Vector{Float64}
end

function DoobGuide(model::StochasticPhyloModel, t0::Float64, tf::Float64; n_grid::Int=65)
    m = model.n_demes
    n_sp = model.n_species
    tg = collect(range(t0, tf; length=n_grid))
    return DoobGuide(
        m, n_sp, n_grid, tg,
        zeros(Float64, n_sp, n_grid),
        ones(Float64, m, n_grid),
        zeros(Float64, m, n_grid),
        zeros(Float64, n_sp), zeros(Float64, n_sp), zeros(Float64, n_sp), zeros(Float64, n_sp), zeros(Float64, n_sp),
        zeros(Float64, m), zeros(Float64, m), zeros(Float64, m), zeros(Float64, m), zeros(Float64, m), zeros(Float64, m),
        zeros(Float64, n_sp),
    )
end

@inline function _eval_det_rhs!(
    du::Vector{Float64},
    u::AbstractVector{Float64},
    model::StochasticPhyloModel,
    pvec::Vector{Float64},
    t::Float64=0.0,
)
    n_sp = model.n_species
    m = model.n_demes
    inf_idx = model.infected_idx
    χ_idx = model.χ_param_idx
    dest_idx = model.destruct_target_idx
    rxns = model.reactions
    @inbounds for i in 1:n_sp
        du[i] = 0.0
    end
    @inbounds for rx in rxns
        a = eval_propensity(rx, u, pvec, t)
        if a > 0.0
            for (si, st) in rx.nz_stoich
                du[si] += st * a
            end
        end
    end
    @inbounds for k in 1:m
        ci = χ_idx[k]
        if ci > 0 && pvec[ci] > 0.0
            sp_i = inf_idx[k]
            rem = pvec[ci] * max(0.0, u[sp_i])
            du[sp_i] -= rem
            di = dest_idx[k]
            if di > 0
                du[di] += rem
            end
        end
    end
    return nothing
end

@inline function _per_capita_rate(
    rx::CompiledReaction,
    src_sp::Int,
    u_t::AbstractVector{Float64},
    pvec::AbstractVector{Float64},
    t::Float64=0.0,
)::Float64
    rate = if !rx.has_custom_rate
        r = rx.rate_param_idx > 0 ? pvec[rx.rate_param_idx] * rx.rate_scale : rx.rate_scale
        if rx.div_pop
            pop = pvec[rx.pop_param_idx]
            r = pop > 0.0 ? r / pop : 0.0
        end
        r
    else
        max(0.0, _eval_custom_rate_f64(rx, u_t, pvec, t))
    end
    if rx.only_use_rate
        us = u_t[src_sp]
        return us > 0.0 ? rate / us : 0.0
    end
    used_src = false
    @inbounds for idx_r in eachindex(rx.reactant_idx)
        sp = rx.reactant_idx[idx_r]
        st = rx.reactant_stoich[idx_r]
        if sp == src_sp && !used_src
            used_src = true
            if st == 2
                rate *= 0.5 * max(0.0, u_t[sp] - 1.0)
            elseif st > 2
                rate *= max(0.0, u_t[sp])^(st - 1)
            end
        else
            if st == 2
                rate *= 0.5 * max(0.0, u_t[sp]) * max(0.0, u_t[sp] - 1.0)
            else
                rate *= max(0.0, u_t[sp])^st
            end
        end
    end
    return rate
end

@inline function _eval_riccati_rhs!(
    dg::Vector{Float64},
    g::AbstractVector{Float64},
    u_t::AbstractVector{Float64},
    model::StochasticPhyloModel,
    pvec::Vector{Float64},
    t::Float64=0.0,
)
    m = model.n_demes
    inf_idx = model.infected_idx
    ψ_idx = model.ψ_param_idx
    χ_idx = model.χ_param_idx
    rxns = model.reactions
    @inbounds for k in 1:m
        dg[k] = 0.0
    end
    @inbounds for rx in rxns
        if rx.role == ROLE_TRANSMISSION
            k = rx.src_deme
            j = rx.dst_deme
            rate = _per_capita_rate(rx, inf_idx[k], u_t, pvec, t)
            dg[k] += rate * (g[k] * g[j] - g[k])
        elseif rx.role == ROLE_MIGRATION
            k = rx.src_deme
            j = rx.dst_deme
            rate = _per_capita_rate(rx, inf_idx[k], u_t, pvec, t)
            dg[k] += rate * (g[j] - g[k])
        elseif rx.role == ROLE_REMOVAL
            k = rx.src_deme
            rate = _per_capita_rate(rx, inf_idx[k], u_t, pvec, t)
            dg[k] += rate * (1.0 - g[k])
        end
    end
    @inbounds for k in 1:m
        ψk = ψ_idx[k] > 0 ? pvec[ψ_idx[k]] : 0.0
        χk = χ_idx[k] > 0 ? pvec[χ_idx[k]] : 0.0
        dg[k] -= (ψk + χk) * g[k]
    end
    return nothing
end

"""
    build_doob_guide!(dg::DoobGuide, model, u0, pvec, t0, tf) -> DoobGuide

Zero-allocation in-place RK4 solver computing both the forward deterministic ODE
reference trajectory `X_ref` and the backward Riccati Doob-h survival function `g(t)`.
Automatically sub-steps if stiffness (max per-capita rate * dt_grid > 0.30) is detected.
"""
function build_doob_guide!(
    dg::DoobGuide,
    model::StochasticPhyloModel,
    u0::AbstractVector{Float64},
    pvec::Vector{Float64},
    t0::Float64,
    tf::Float64;
    skyline::Union{Nothing, SkylineSchedule}=nothing,
)
    n_grid = dg.n_grid
    n_sp = dg.n_sp
    m = dg.m
    dt_grid = (n_grid > 1 && tf > t0) ? (tf - t0) / (n_grid - 1) : 0.0

    @inbounds for j in 1:n_grid
        dg.t_grid[j] = t0 + (j - 1) * dt_grid
    end
    @inbounds for i in 1:n_sp
        dg.X_ref[i, 1] = max(0.0, u0[i])
    end

    if dt_grid <= 0.0
        fill!(dg.g_vals, 1.0)
        fill!(dg.log_g, 0.0)
        return dg
    end

    # Estimate stiffness scale (accounting for div_pop, bimolecular scale, and all skyline epochs)
    max_rate = 0.0
    tot_u0 = 0.0
    @inbounds for i in 1:n_sp
        tot_u0 += max(0.0, u0[i])
    end
    n_ep = isnothing(skyline) ? 1 : length(skyline.epoch_params)
    @inbounds for ep_i in 1:n_ep
        pv_e = isnothing(skyline) ? pvec : skyline.epoch_params[ep_i]
        for rx in model.reactions
            r = if !rx.has_custom_rate
                rv = rx.rate_param_idx > 0 ? abs(pv_e[rx.rate_param_idx] * rx.rate_scale) : abs(rx.rate_scale)
                if rx.div_pop
                    pop_val = rx.pop_param_idx > 0 ? pv_e[rx.pop_param_idx] : max(1.0, tot_u0)
                    if pop_val > 0.0
                        rv /= pop_val
                    end
                end
                rv
            else
                abs(_eval_custom_rate_f64(rx, u0, pv_e, 0.5 * (t0 + tf)))
            end
            if !rx.only_use_rate && (length(rx.reactant_idx) >= 2 || any(>(1), rx.reactant_stoich))
                max_u = 1.0
                for ri in rx.reactant_idx
                    ui = max(0.0, u0[ri])
                    ui > max_u && (max_u = ui)
                end
                r *= max_u
            end
            if r > max_rate
                max_rate = r
            end
        end
        for k in 1:m
            ψk = model.ψ_param_idx[k] > 0 ? pv_e[model.ψ_param_idx[k]] : 0.0
            χk = model.χ_param_idx[k] > 0 ? pv_e[model.χ_param_idx[k]] : 0.0
            if ψk + χk > max_rate
                max_rate = ψk + χk
            end
        end
    end
    raw_sub = max_rate * dt_grid / 0.30
    n_sub = (!isfinite(raw_sub) || raw_sub >= 16.0) ? 16 : max(1, ceil(Int, raw_sub))
    h = dt_grid / n_sub

    k1x, k2x, k3x, k4x, ut = dg.k1_x, dg.k2_x, dg.k3_x, dg.k4_x, dg.u_tmp
    k1g, k2g, k3g, k4g, gt, gs, um = dg.k1_g, dg.k2_g, dg.k3_g, dg.k4_g, dg.g_tmp, dg.g_stage, dg.u_mid

    # 1. Forward deterministic ODE via classic RK4
    @inbounds for j in 1:(n_grid - 1)
        t_j = dg.t_grid[j]
        pv_j = isnothing(skyline) ? pvec : skyline_params_at(skyline, t_j + 0.5 * dt_grid)
        for i in 1:n_sp
            ut[i] = dg.X_ref[i, j]
        end
        for s_i in 1:n_sub
            ts0 = t_j + (s_i - 1) * h
            tsm = ts0 + 0.5 * h
            ts1 = ts0 + h
            _eval_det_rhs!(k1x, ut, model, pv_j, ts0)
            for i in 1:n_sp; um[i] = max(0.0, ut[i] + 0.5 * h * k1x[i]); end
            _eval_det_rhs!(k2x, um, model, pv_j, tsm)
            for i in 1:n_sp; um[i] = max(0.0, ut[i] + 0.5 * h * k2x[i]); end
            _eval_det_rhs!(k3x, um, model, pv_j, tsm)
            for i in 1:n_sp; um[i] = max(0.0, ut[i] + h * k3x[i]); end
            _eval_det_rhs!(k4x, um, model, pv_j, ts1)
            for i in 1:n_sp
                ut[i] = max(0.0, ut[i] + (h / 6.0) * (k1x[i] + 2.0 * k2x[i] + 2.0 * k3x[i] + k4x[i]))
            end
        end
        for i in 1:n_sp
            dg.X_ref[i, j + 1] = ut[i]
        end
    end

    # 2. Backward Riccati ODE from t_grid[n_grid] = tf down to t_grid[1] = t0 via classic RK4
    @inbounds for k in 1:m
        dg.g_vals[k, n_grid] = 1.0
        dg.log_g[k, n_grid] = 0.0
    end
    @inbounds for j in (n_grid - 1):-1:1
        t_hi = dg.t_grid[j + 1]
        pv_j = isnothing(skyline) ? pvec : skyline_params_at(skyline, 0.5 * (dg.t_grid[j] + t_hi))
        for k in 1:m
            gt[k] = dg.g_vals[k, j + 1]
        end
        for s_i in 1:n_sub
            α0 = (s_i - 1) / n_sub
            αm = (s_i - 0.5) / n_sub
            α1 = s_i / n_sub
            ts0 = t_hi - (s_i - 1) * h
            tsm = ts0 - 0.5 * h
            ts1 = ts0 - h
            for i in 1:n_sp
                x_hi = dg.X_ref[i, j + 1]
                x_lo = dg.X_ref[i, j]
                ut[i] = (1.0 - α0) * x_hi + α0 * x_lo
                um[i] = (1.0 - αm) * x_hi + αm * x_lo
            end
            _eval_riccati_rhs!(k1g, gt, ut, model, pv_j, ts0)
            for k in 1:m; gs[k] = clamp(gt[k] + 0.5 * h * k1g[k], 1e-12, 1.0); end
            _eval_riccati_rhs!(k2g, gs, um, model, pv_j, tsm)
            for k in 1:m; gs[k] = clamp(gt[k] + 0.5 * h * k2g[k], 1e-12, 1.0); end
            _eval_riccati_rhs!(k3g, gs, um, model, pv_j, tsm)
            for i in 1:n_sp
                ut[i] = (1.0 - α1) * dg.X_ref[i, j + 1] + α1 * dg.X_ref[i, j]
            end
            for k in 1:m; gs[k] = clamp(gt[k] + h * k3g[k], 1e-12, 1.0); end
            _eval_riccati_rhs!(k4g, gs, ut, model, pv_j, ts1)
            for k in 1:m
                gt[k] = clamp(gt[k] + (h / 6.0) * (k1g[k] + 2.0 * k2g[k] + 2.0 * k3g[k] + k4g[k]), 1e-12, 1.0)
            end
        end
        for k in 1:m
            dg.g_vals[k, j] = gt[k]
            dg.log_g[k, j] = log(gt[k])
        end
    end

    return dg
end

function build_doob_guide(
    model::StochasticPhyloModel,
    u0::Vector{Float64},
    pvec::Vector{Float64},
    t0::Float64,
    tf::Float64;
    n_grid::Int=65,
)
    dg = DoobGuide(model, t0, tf; n_grid=n_grid)
    return build_doob_guide!(dg, model, u0, pvec, t0, tf)
end

@inline function _interp_log_g(dg::DoobGuide, k::Int, t::Float64)::Float64
    tg = dg.t_grid
    n = dg.n_grid
    t <= tg[1] && return @inbounds dg.log_g[k, 1]
    t >= tg[n] && return @inbounds dg.log_g[k, n]
    frac = (t - tg[1]) / (tg[n] - tg[1]) * (n - 1)
    idx = clamp(floor(Int, frac) + 1, 1, n - 1)
    α = frac - (idx - 1)
    @inbounds return (1.0 - α) * dg.log_g[k, idx] + α * dg.log_g[k, idx + 1]
end

@inline function _interp_x_ref(dg::DoobGuide, sp_idx::Int, t::Float64)::Float64
    tg = dg.t_grid
    n = dg.n_grid
    t <= tg[1] && return @inbounds dg.X_ref[sp_idx, 1]
    t >= tg[n] && return @inbounds dg.X_ref[sp_idx, n]
    frac = (t - tg[1]) / (tg[n] - tg[1]) * (n - 1)
    idx = clamp(floor(Int, frac) + 1, 1, n - 1)
    α = frac - (idx - 1)
    @inbounds return (1.0 - α) * dg.X_ref[sp_idx, idx] + α * dg.X_ref[sp_idx, idx + 1]
end

# ---------------------------------------------------------------------------
# Fast In-Place Backward Lineage Guide Updater (for m > 1 multi-deme models)
# ---------------------------------------------------------------------------

function _ensure_fsmarkov_guide_shape!(lg::FSMarkovGuide, tree::MGPTree)
    n_ev = length(tree.events)
    m = lg.m
    if length(lg.target) != n_ev
        resize!(lg.target, n_ev)
        resize!(lg.present, n_ev)
        for idx in 1:n_ev
            ev = tree.events[idx]
            lg.target[idx] = Matrix{Float64}(undef, m, length(ev.alllins))
            lg.present[idx] = Matrix{Float64}(undef, m, length(ev.chillins))
        end
        return lg
    end
    @inbounds for idx in 1:n_ev
        ev = tree.events[idx]
        na = length(ev.alllins)
        nc = length(ev.chillins)
        if !isassigned(lg.target, idx) || size(lg.target[idx], 1) != m || size(lg.target[idx], 2) != na
            lg.target[idx] = Matrix{Float64}(undef, m, na)
        end
        if !isassigned(lg.present, idx) || size(lg.present[idx], 1) != m || size(lg.present[idx], 2) != nc
            lg.present[idx] = Matrix{Float64}(undef, m, nc)
        end
    end
    return lg
end

function update_model_fsmarkov_guide!(
    lg::FSMarkovGuide,
    probs_buf::Matrix{Float64},
    model::StochasticPhyloModel,
    tree::MGPTree,
    pvec::Vector{Float64},
)
    _ensure_fsmarkov_guide_shape!(lg, tree)
    size(probs_buf, 1) == lg.m && size(probs_buf, 2) >= tree.n_lineages ||
        throw(DimensionMismatch("probs_buf ($(size(probs_buf))) too small for m=$(lg.m), n_lineages=$(tree.n_lineages)"))
    m = model.n_demes
    if m == 1
        return lg
    end
    # Update stationary distribution and reversible generator Q in-place
    fill!(lg.statdist, 1.0)
    fill!(lg.Q, 0.0)
    @inbounds for rx in model.reactions
        if rx.role == ROLE_MIGRATION
            rate = rx.rate_param_idx > 0 ? max(0.05, pvec[rx.rate_param_idx] * rx.rate_scale) : max(0.05, rx.rate_scale)
            lg.Q[rx.src_deme, rx.dst_deme] += rate
            lg.Q[rx.dst_deme, rx.src_deme] += rate
        elseif rx.role == ROLE_TRANSMISSION && !rx.same_deme
            rate = rx.rate_param_idx > 0 ? max(0.05, pvec[rx.rate_param_idx] * rx.rate_scale) : max(0.05, rx.rate_scale)
            lg.Q[rx.src_deme, rx.dst_deme] += 0.5 * rate
            lg.Q[rx.dst_deme, rx.src_deme] += 0.5 * rate
        end
    end
    @inbounds for k in 1:m
        if !model.can_sample[k] && !model.can_branch[k]
            lg.statdist[k] = 0.2
        end
    end
    inv_s = 1.0 / sum(lg.statdist)
    @inbounds for k in 1:m
        lg.statdist[k] *= inv_s
    end
    @inbounds for i in 1:m
        row_s = 0.0
        for j in 1:m
            if i != j
                val = lg.Q[i, j] * lg.statdist[j]
                lg.Q[i, j] = val
                row_s += val
            end
        end
        lg.Q[i, i] = -row_s
    end

    # Backward pass over tree events (zero-alloc closed-form 2x2 exp for SEIR!)
    fill!(probs_buf, 0.0)
    n_ev = length(tree.events)
    q12 = m == 2 ? lg.Q[1, 2] : 0.0
    q21 = m == 2 ? lg.Q[2, 1] : 0.0
    lam = q12 + q21
    π1 = lam > 0.0 ? q21 / lam : 0.5
    π2 = lam > 0.0 ? q12 / lam : 0.5

    @inbounds for idx in n_ev:-1:1
        ev = tree.events[idx]
        ells = ev.alllins
        dt = ev.tend - ev.tbeg
        targ = lg.target[idx]
        pres = lg.present[idx]

        # Copy targets and propagate backward across dt
        if !isempty(ells)
            for (c, lid) in enumerate(ells)
                for k in 1:m
                    targ[k, c] = probs_buf[k, lid]
                end
            end
            if dt > 0.0
                if m == 2
                    if lam > 0.0
                        e = exp(-lam * dt)
                        p11 = π1 + π2 * e
                        p12 = π2 - π2 * e
                        p21 = π1 - π1 * e
                        p22 = π2 + π1 * e
                        for (c, lid) in enumerate(ells)
                            t1 = targ[1, c]
                            t2 = targ[2, c]
                            probs_buf[1, lid] = p11 * t1 + p12 * t2
                            probs_buf[2, lid] = p21 * t1 + p22 * t2
                        end
                    end
                else
                    Pdt = exp(dt * lg.Q)
                    for (c, lid) in enumerate(ells)
                        for k in 1:m
                            acc = 0.0
                            for k2 in 1:m
                                acc += Pdt[k, k2] * targ[k2, c]
                            end
                            probs_buf[k, lid] = acc
                        end
                    end
                end
            end
        end

        # Store present probabilities for children
        for (c, ch) in enumerate(ev.chillins)
            for k in 1:m
                pres[k, c] = probs_buf[k, ch]
            end
        end

        ev.type == MGP_EPOCH && continue

        # Knowledge or child assimilation at parlin
        par = ev.parlin
        if ev.deme_hint > 0 && ev.deme_hint <= m
            for k in 1:m; probs_buf[k, par] = (k == ev.deme_hint ? 1.0 : 0.0); end
        elseif ev.type == MGP_TERMINAL_SAMPLE || ev.type == MGP_INLINE_SAMPLE
            s = 0.0
            for k in 1:m; v = model.can_sample[k] ? 1.0 : 0.0; probs_buf[k, par] = v; s += v; end
            if s > 0.0
                for k in 1:m; probs_buf[k, par] /= s; end
            else
                for k in 1:m; probs_buf[k, par] = lg.statdist[k]; end
            end
        elseif ev.type == MGP_BRANCH
            s = 0.0
            for k in 1:m; v = model.can_branch[k] ? 1.0 : 0.0; probs_buf[k, par] = v; s += v; end
            if s > 0.0
                for k in 1:m; probs_buf[k, par] /= s; end
            else
                for k in 1:m; probs_buf[k, par] = lg.statdist[k]; end
            end
        else
            if isempty(ev.chillins)
                for k in 1:m; probs_buf[k, par] = lg.statdist[k]; end
            else
                sv = 0.0
                for k in 1:m
                    pk = lg.statdist[k]
                    v = pk
                    for ch in ev.chillins
                        v *= (pk > 0.0 ? probs_buf[k, ch] / pk : 0.0)
                    end
                    probs_buf[k, par] = v
                    sv += v
                end
                if sv > 0.0
                    for k in 1:m; probs_buf[k, par] /= sv; end
                else
                    for k in 1:m; probs_buf[k, par] = lg.statdist[k]; end
                end
            end
        end
    end
    return lg
end

"""
    update_model_causal_guide!(lg::FSMarkovGuide, model::StochasticPhyloModel, tree::MGPTree, pvec) -> FSMarkovGuide

Strictly prefix-causal 1-step-lookahead lineage guide for multi-deme (`m > 1`) trees.
For each event `idx`, `target[idx]` and `present[idx]` depend ONLY on `(model, pvec, events[idx], events[idx+1])`
via slot identities (`active_slots`, `child_slots`, `ev_next.par_slot`), enabling exact, symmetric,
bit-identical prefix checkpointing (`pf_loglik_prefix!`) on multi-deme trees without any backward leakage
from downstream topology or height proposals.
"""
function update_model_causal_guide!(
    lg::FSMarkovGuide,
    model::StochasticPhyloModel,
    tree::MGPTree,
    pvec::Vector{Float64},
)
    _ensure_fsmarkov_guide_shape!(lg, tree)
    m = model.n_demes
    m == 1 && return lg

    # Build stationary distribution & reversible generator Q identical to update_model_fsmarkov_guide!
    fill!(lg.statdist, 1.0)
    fill!(lg.Q, 0.0)
    @inbounds for rx in model.reactions
        if rx.role == ROLE_MIGRATION
            rate = rx.rate_param_idx > 0 ? max(0.05, pvec[rx.rate_param_idx] * rx.rate_scale) : max(0.05, rx.rate_scale)
            lg.Q[rx.src_deme, rx.dst_deme] += rate
            lg.Q[rx.dst_deme, rx.src_deme] += rate
        elseif rx.role == ROLE_TRANSMISSION && !rx.same_deme
            rate = rx.rate_param_idx > 0 ? max(0.05, pvec[rx.rate_param_idx] * rx.rate_scale) : max(0.05, rx.rate_scale)
            lg.Q[rx.src_deme, rx.dst_deme] += 0.5 * rate
            lg.Q[rx.dst_deme, rx.src_deme] += 0.5 * rate
        end
    end
    @inbounds for k in 1:m
        if !model.can_sample[k] && !model.can_branch[k]
            lg.statdist[k] = 0.2
        end
    end
    inv_s = 1.0 / sum(lg.statdist)
    @inbounds for k in 1:m
        lg.statdist[k] *= inv_s
    end
    @inbounds for i in 1:m
        row_s = 0.0
        for j in 1:m
            if i != j
                val = lg.Q[i, j] * lg.statdist[j]
                lg.Q[i, j] = val
                row_s += val
            end
        end
        lg.Q[i, i] = -row_s
    end

    q12 = m == 2 ? lg.Q[1, 2] : 0.0
    q21 = m == 2 ? lg.Q[2, 1] : 0.0
    lam = q12 + q21
    π1 = lam > 0.0 ? q21 / lam : 0.5
    π2 = lam > 0.0 ? q12 / lam : 0.5

    next_vec = Vector{Float64}(undef, m)
    n_ev = length(tree.events)
    @inbounds for idx in 1:n_ev
        ev = tree.events[idx]
        targ = lg.target[idx]
        pres = lg.present[idx]
        has_next = (idx < n_ev)
        ev_next = has_next ? tree.events[idx + 1] : ev
        next_par_slot = (has_next && ev_next.type != MGP_EPOCH && ev_next.type != MGP_ROOT) ? ev_next.par_slot : 0

        if next_par_slot > 0
            if ev_next.deme_hint > 0 && ev_next.deme_hint <= m
                for k in 1:m; next_vec[k] = (k == ev_next.deme_hint ? 1.0 : 0.0); end
            elseif ev_next.type == MGP_TERMINAL_SAMPLE || ev_next.type == MGP_INLINE_SAMPLE
                s = 0.0
                for k in 1:m; v = model.can_sample[k] ? 1.0 : 0.0; next_vec[k] = v; s += v; end
                if s > 0.0
                    for k in 1:m; next_vec[k] /= s; end
                else
                    for k in 1:m; next_vec[k] = lg.statdist[k]; end
                end
            elseif ev_next.type == MGP_BRANCH
                s = 0.0
                for k in 1:m; v = model.can_branch[k] ? 1.0 : 0.0; next_vec[k] = v; s += v; end
                if s > 0.0
                    for k in 1:m; next_vec[k] /= s; end
                else
                    for k in 1:m; next_vec[k] = lg.statdist[k]; end
                end
            else
                for k in 1:m; next_vec[k] = lg.statdist[k]; end
            end
        end

        for (j, sl) in enumerate(ev.active_slots)
            if sl == next_par_slot
                for k in 1:m; targ[k, j] = next_vec[k]; end
            else
                for k in 1:m; targ[k, j] = lg.statdist[k]; end
            end
        end

        dt = ev.tend - ev.tbeg
        n_ch = length(ev.child_slots)
        if n_ch > 0
            if dt > 0.0
                if m == 2
                    e_l = exp(-lam * dt)
                    p11 = π1 + π2 * e_l
                    p12 = π2 * (1.0 - e_l)
                    p21 = π1 * (1.0 - e_l)
                    p22 = π2 + π1 * e_l
                    for c in 1:n_ch
                        sl = ev.child_slots[c]
                        t1 = (sl == next_par_slot) ? next_vec[1] : lg.statdist[1]
                        t2 = (sl == next_par_slot) ? next_vec[2] : lg.statdist[2]
                        pres[1, c] = p11 * t1 + p12 * t2
                        pres[2, c] = p21 * t1 + p22 * t2
                    end
                else
                    Pdt = exp(dt * lg.Q)
                    for c in 1:n_ch
                        sl = ev.child_slots[c]
                        for k in 1:m
                            acc = 0.0
                            for d in 1:m
                                td = (sl == next_par_slot) ? next_vec[d] : lg.statdist[d]
                                acc += Pdt[k, d] * td
                            end
                            pres[k, c] = acc
                        end
                    end
                end
            else
                for c in 1:n_ch
                    sl = ev.child_slots[c]
                    for k in 1:m
                        pres[k, c] = (sl == next_par_slot) ? next_vec[k] : lg.statdist[k]
                    end
                end
            end
        end
    end
    return lg
end

function build_model_fsmarkov_guide(model::StochasticPhyloModel, tree::MGPTree, pvec::Vector{Float64})
    m = model.n_demes
    if m == 1
        return build_fsmarkov_guide(tree, [1.0], zeros(1, 1), model.can_sample, model.can_branch)
    end
    lg = build_fsmarkov_guide(tree, ones(Float64, m), ones(Float64, m, m) .- Matrix{Float64}(I, m, m),
                              model.can_sample, model.can_branch)
    probs_buf = zeros(Float64, m, tree.n_lineages)
    return update_model_fsmarkov_guide!(lg, probs_buf, model, tree, pvec)
end

# ---------------------------------------------------------------------------
# Persistent Common Random Numbers (`PFNoise`) with Zero-Allocation Updates
# ---------------------------------------------------------------------------

"""
    PFNoise

Structured Gaussian noise arrays for Correlated Pseudo-Marginal MCMC (CPM-PMMH).
Supports zero-allocation in-place Crank-Nicolson proposals via
`propose_correlated_noise!(dest, src, ρ, rng)`.
"""
mutable struct PFNoise
    Np::Int
    n_events::Int
    n_rxns::Int
    n_substeps::Int
    Z_cle::Array{Float64, 4}        # (n_rxns, n_substeps, n_events, Np)
    Z_resamp::Vector{Float64}       # (n_events,) -> u0 = Φ(Z) for systematic resampling
    Z_branch::Matrix{Float64}       # (n_events, Np) -> u = Φ(Z) for cross-deme branch / term sample choice
end

function PFNoise(Np::Int, n_events::Int, n_rxns::Int, n_substeps::Int;
                 need_branch::Bool=true, rng::AbstractRNG=Random.default_rng())
    Z_br = need_branch ? randn(rng, n_events, Np) : Matrix{Float64}(undef, 0, 0)
    return PFNoise(
        Np, n_events, n_rxns, n_substeps,
        randn(rng, n_rxns, n_substeps, n_events, Np),
        randn(rng, n_events),
        Z_br,
    )
end

function Base.copy(n::PFNoise)
    return PFNoise(n.Np, n.n_events, n.n_rxns, n.n_substeps, copy(n.Z_cle), copy(n.Z_resamp), copy(n.Z_branch))
end

@inline function _cn_refresh_array!(dest::AbstractArray{Float64}, src::AbstractArray{Float64},
                                    ρ::Float64, s::Float64, rng::AbstractRNG)
    isempty(dest) && return nothing
    if dest === src
        @inbounds for i in eachindex(dest)
            dest[i] = muladd(ρ, src[i], s * randn(rng))
        end
    else
        randn!(rng, dest)
        @inbounds @simd for i in eachindex(dest)
            dest[i] = muladd(ρ, src[i], s * dest[i])
        end
    end
    return nothing
end

"""
    propose_correlated_noise!(dest::PFNoise, src::PFNoise, ρ::Float64, rng::AbstractRNG) -> PFNoise

Zero-allocation vectorized Crank-Nicolson correlated Gaussian proposal preserving N(0, I).
"""
function propose_correlated_noise!(dest::PFNoise, src::PFNoise, ρ::Float64, rng::AbstractRNG)
    if ρ <= 0.0
        randn!(rng, dest.Z_cle)
        randn!(rng, dest.Z_resamp)
        !isempty(dest.Z_branch) && randn!(rng, dest.Z_branch)
        return dest
    end
    s = sqrt(max(0.0, 1.0 - ρ * ρ))
    _cn_refresh_array!(dest.Z_cle, src.Z_cle, ρ, s, rng)
    _cn_refresh_array!(dest.Z_resamp, src.Z_resamp, ρ, s, rng)
    _cn_refresh_array!(dest.Z_branch, src.Z_branch, ρ, s, rng)
    return dest
end

function propose_correlated_noise(noise::PFNoise, ρ::Float64, rng::AbstractRNG)
    dest = PFNoise(
        noise.Np, noise.n_events, noise.n_rxns, noise.n_substeps,
        similar(noise.Z_cle), similar(noise.Z_resamp), similar(noise.Z_branch),
    )
    return propose_correlated_noise!(dest, noise, ρ, rng)
end

@inline function _pf_normcdf(z::Float64)::Float64
    return cdf(Normal(), z)
end

"""
    ExactJumpCRNNoise

Gaussian Common Random Numbers (CRN) container for Anderson (2007) Modified Next
Reaction Method (MNRM) exact-jump particle filtering (`mode = :exact_jump`).

Stores i.i.d. standard-normal arrays `Z_ssa` (`n_rxns × max_jumps × n_events × Np`),
`Z_resamp` (`n_events`), and `Z_branch` (`n_events × Np`) so Gaussian Crank–Nicolson
updates (`propose_correlated_ssa_noise!`) induce strong positive correlation between
exact-jump particle-filter log-likelihood estimates at nearby parameter vectors while
preserving exact unbiasedness for the continuous-time jump process.
"""
mutable struct ExactJumpCRNNoise
    Np::Int
    n_events::Int
    n_rxns::Int
    max_jumps::Int
    Z_ssa::Array{Float64, 4}    # n_rxns x max_jumps x n_events x Np
    Z_resamp::Vector{Float64}   # n_events
    Z_branch::Matrix{Float64}   # n_events x Np
end

function ExactJumpCRNNoise(
    Np::Int,
    n_events::Int,
    n_rxns::Int;
    max_jumps::Int=16,
    rng::AbstractRNG=Random.default_rng(),
)
    return ExactJumpCRNNoise(
        Np, n_events, n_rxns, max_jumps,
        randn(rng, n_rxns, max_jumps, n_events, Np),
        randn(rng, n_events),
        randn(rng, n_events, Np),
    )
end

function Base.copy(n::ExactJumpCRNNoise)
    return ExactJumpCRNNoise(
        n.Np, n.n_events, n.n_rxns, n.max_jumps,
        copy(n.Z_ssa), copy(n.Z_resamp), copy(n.Z_branch),
    )
end

function propose_correlated_ssa_noise!(
    dest::ExactJumpCRNNoise,
    src::ExactJumpCRNNoise,
    ρ::Float64,
    rng::AbstractRNG,
)
    0.0 <= ρ < 1.0 || throw(ArgumentError("Correlation ρ must lie in [0, 1); got $ρ"))
    s = sqrt(max(0.0, 1.0 - ρ * ρ))
    _cn_refresh_array!(dest.Z_ssa, src.Z_ssa, ρ, s, rng)
    _cn_refresh_array!(dest.Z_resamp, src.Z_resamp, ρ, s, rng)
    _cn_refresh_array!(dest.Z_branch, src.Z_branch, ρ, s, rng)
    return dest
end

function propose_correlated_ssa_noise(noise::ExactJumpCRNNoise, ρ::Float64, rng::AbstractRNG)
    dest = copy(noise)
    return propose_correlated_ssa_noise!(dest, noise, ρ, rng)
end

"""
    PFEventSnapshot

Immutable particle-system state captured immediately after event `ev_i` (post-resampling),
enabling exact prefix-checkpointed particle filtering (`pf_loglik_prefix!`).
"""
struct PFEventSnapshot
    ev_i::Int
    total_ll::Float64
    X_arr::Matrix{Float64}
    Q_arr::Array{Float64, 3}
    logw::Vector{Float64}
    log_psi::Vector{Float64}
    was_cle::Vector{Bool}
    flux_arr::Vector{Float64}
    rho_sampled_k::Matrix{Float64}
end

"""
    PFPrefixCheckpoint

Checkpointed prefix state of a deterministic per-event-seeded particle filter run.
Stores per-event input hashes (`event_keys`), per-event independent RNG seeds
(`event_seeds`), and post-event particle snapshots (`snapshots`) at `stride` intervals.
"""
mutable struct PFPrefixCheckpoint
    n_sp::Int
    m::Int
    Np::Int
    mode::Symbol
    lineage_mode::Symbol
    guide_mode::Symbol
    used_sc_bridge::Bool
    model_key::UInt64
    config_key::UInt64
    u0_f::Vector{Float64}
    pvec::Vector{Float64}
    t0::Float64
    tf::Float64
    has_aux_data::Bool
    aux_key::UInt64
    event_keys::Vector{UInt64}
    event_seeds::Vector{UInt64}
    stride::Int
    snapshots::Vector{PFEventSnapshot}
    loglik::Float64
end

@inline function _mgp_event_key(ev::MGPEvent)::UInt64
    h = hash(ev.type, hash(ev.tbeg, hash(ev.tend, hash(ev.par_slot, hash(ev.deme_hint)))))
    h = hash(ev.child_slots, hash(ev.active_slots, h))
    return h
end

function _pf_model_key(model::StochasticPhyloModel)::UInt64
    h = hash(objectid(model), hash(model.n_species, hash(model.n_demes, hash(length(model.reactions)))))
    h = hash(model.infected_idx, hash(model.can_sample, hash(model.ψ_param_idx, hash(model.χ_param_idx, h))))
    return h
end

function _pf_config_key(kwargs)::UInt64
    ks = sort!(collect(keys(kwargs)); by = string)
    h = UInt64(0x51a7b3c9d1e2f304)
    for k in ks
        # Exclude per-call seeds / workspace / checkpoint plumbing if ever passed
        (k === :rng || k === :workspace || k === :sc_guide) && continue
        h = hash(k, hash(kwargs[k], h))
    end
    return h
end

function _mgp_event_keys_full(tree::MGPTree, rho_pulses, case_data)::Vector{UInt64}
    n_ev = length(tree.events)
    keys_out = UInt64[_mgp_event_key(ev) for ev in tree.events]
    if !isnothing(rho_pulses) && !isempty(rho_pulses)
        ev_rho_idx = zeros(Int, n_ev)
        ev_rho_is_last = falses(n_ev)
        ev_rho_end_idx = zeros(Int, n_ev)
        for (r_i, rp) in enumerate(rho_pulses)
            last_match = 0
            for (ei, ev) in enumerate(tree.events)
                if abs(ev.tbeg - rp.time) <= 1e-9 &&
                   (ev.type == MGP_TERMINAL_SAMPLE || ev.type == MGP_INLINE_SAMPLE || ev.type == MGP_EPOCH)
                    ev_rho_idx[ei] = r_i
                    last_match = ei
                end
            end
            if last_match > 0
                ev_rho_is_last[last_match] = true
            else
                for ei in n_ev:-1:1
                    if abs(tree.events[ei].tend - rp.time) <= 1e-9
                        ev_rho_end_idx[ei] = r_i
                        break
                    end
                end
            end
        end
        @inbounds for ei in 1:n_ev
            keys_out[ei] = hash(ev_rho_idx[ei], hash(ev_rho_is_last[ei], hash(ev_rho_end_idx[ei], keys_out[ei])))
        end
    end
    if !isnothing(case_data)
        ev_in_case = falses(n_ev)
        ev_case_bin_end = zeros(Int, n_ev)
        edges = case_data.t_edges
        n_bins = length(case_data.counts)
        for b in 1:n_bins
            eb0 = edges[b]; eb1 = edges[b + 1]
            (eb0 >= tree.t0 - 1e-9 && eb1 <= tree.tf + 1e-9) || continue
            last_in_bin = 0
            for (ei, ev) in enumerate(tree.events)
                if ev.tbeg >= eb0 - 1e-9 && ev.tend <= eb1 + 1e-9 &&
                   (ev.tend > ev.tbeg + 1e-12 || ev.tbeg < eb1 - 1e-9 || (b == n_bins && abs(ev.tend - eb1) <= 1e-9))
                    ev_in_case[ei] = true
                    if abs(ev.tend - eb1) <= 1e-9
                        last_in_bin = ei
                    end
                end
            end
            last_in_bin > 0 && (ev_case_bin_end[last_in_bin] = b)
        end
        @inbounds for ei in 1:n_ev
            keys_out[ei] = hash(ev_in_case[ei], hash(ev_case_bin_end[ei], keys_out[ei]))
        end
    end
    return keys_out
end

function _aux_data_key(skyline, rho_pulses, case_data)::Tuple{Bool, UInt64}
    has_aux = !isnothing(skyline) || (!isnothing(rho_pulses) && !isempty(rho_pulses)) || !isnothing(case_data)
    has_aux || return (false, UInt64(0))
    h = UInt64(0)
    if !isnothing(skyline)
        h = hash(skyline.change_times, hash(skyline.epoch_params, h))
    end
    if !isnothing(rho_pulses)
        for rp in rho_pulses
            h = hash(rp.time, hash(rp.rho, hash(rp.destructive, h)))
        end
    end
    if !isnothing(case_data)
        h = hash(case_data.t_edges, hash(case_data.counts, hash(case_data.reporting_rate,
            hash(case_data.reporting_param_idx, hash(case_data.obs_model,
            hash(case_data.dispersion, hash(case_data.count_role, h)))))))
    end
    return (true, h)
end

"""
    pf_prefix_match_index(ckpt::PFPrefixCheckpoint, tree::MGPTree, u0_f, pvec, Np, mode;
                          skyline=nothing, rho_pulses=nothing, case_data=nothing,
                          model_key=nothing, config_key=nothing,
                          override_event_seeds=nothing) -> Int

Return the largest checkpointed event index `k` (`0` if none) such that all inputs,
model/config provenance, derived event flags, optional override seeds, and events `1:k`
of `tree` are bit-identical to `ckpt`. Refuses reuse whenever `ckpt.used_sc_bridge` is true.
"""
function pf_prefix_match_index(
    ckpt::Union{Nothing, PFPrefixCheckpoint},
    tree::MGPTree,
    u0_f::Vector{Float64},
    pvec::Vector{Float64},
    Np::Int,
    mode::Symbol;
    lineage_mode::Symbol=(mode === :hybrid ? :adaptive : :marginal),
    guide_mode::Symbol=:backward,
    skyline=nothing,
    rho_pulses=nothing,
    case_data=nothing,
    model_key::Union{Nothing, UInt64}=nothing,
    config_key::Union{Nothing, UInt64}=nothing,
    override_event_seeds::Union{Nothing, Vector{UInt64}}=nothing,
)::Int
    isnothing(ckpt) && return 0
    ckpt.used_sc_bridge && return 0
    (model_key === nothing || ckpt.model_key == model_key) || return 0
    (config_key === nothing || ckpt.config_key == config_key) || return 0
    (ckpt.Np == Np && ckpt.mode === mode && ckpt.lineage_mode === lineage_mode &&
     ckpt.guide_mode === guide_mode && ckpt.t0 == tree.t0 && ckpt.tf == tree.tf) || return 0
    (ckpt.u0_f == u0_f && ckpt.pvec == pvec) || return 0
    has_aux, aux_k = _aux_data_key(skyline, rho_pulses, case_data)
    (ckpt.has_aux_data == has_aux && ckpt.aux_key == aux_k) || return 0
    # Prefix reuse requires causal event independence:
    # - m == 1: always causal (no lineage guide)
    # - m > 1: strictly causal when guide_mode === :causal (1-step lookahead to ev_{i+1},
    #   so events[1:(k+1)] must all match -> max_ok = first_diff - 2)
    (ckpt.m == 1 || guide_mode === :causal) || return 0

    ev_keys_new = _mgp_event_keys_full(tree, rho_pulses, case_data)
    n_cmp = min(length(ev_keys_new), length(ckpt.event_keys))
    if override_event_seeds !== nothing
        n_cmp = min(n_cmp, length(override_event_seeds))
    end
    first_diff = n_cmp + 1
    @inbounds for i in 1:n_cmp
        if ev_keys_new[i] != ckpt.event_keys[i] ||
           (override_event_seeds !== nothing && override_event_seeds[i] != ckpt.event_seeds[i])
            first_diff = i
            break
        end
    end
    max_ok = (ckpt.m == 1) ? (first_diff - 1) : (first_diff - 2)
    max_ok <= 0 && return 0
    best_k = 0
    for snap in ckpt.snapshots
        if snap.ev_i <= max_ok && snap.ev_i > best_k
            best_k = snap.ev_i
        end
    end
    return best_k
end

# ---------------------------------------------------------------------------
# Pre-Allocated Contiguous Particle Filter Workspace (`RBParticleFilterWorkspace`)
# ---------------------------------------------------------------------------

struct _RBParticleScratch
    a_raw::Vector{Float64}
    a_prop::Vector{Float64}
    theta_vec::Vector{Float64}
    A_buf::Matrix{Float64}
    u_buf::Vector{Float64}
    ell_buf::Vector{Float64}
    sum_q_buf::Vector{Float64}
    sum_q2_buf::Vector{Float64}
    log_g_buf::Vector{Float64}
    X_old::Vector{Float64}
    pb_dp::Vector{Float64}
    pb_tmp::Vector{Float64}
    pb_q::Vector{Float64}
    pb_pref::Matrix{Float64}
    pb_suf_cdf::Vector{Float64}
    pb_suf_w2::Vector{Float64}
    pade_bufs::NTuple{8, Matrix{Float64}}
    br_rx::Vector{Int}
    br_d1::Vector{Int}
    br_d2::Vector{Int}
    br_wt::Vector{Float64}
    br_prop::Vector{Float64}
    g_score::Vector{Float64}
    eta_vec::Vector{Float64}
    mnrm_T::Vector{Float64}
    mnrm_P::Vector{Float64}
    mnrm_cnt::Vector{Int}
end

function _RBParticleScratch(n_sp::Int, m::Int, max_slots::Int, n_rxns::Int, max_br_opts::Int)
    pm = m >= 3 ? m : 0
    return _RBParticleScratch(
        zeros(Float64, n_rxns),
        zeros(Float64, n_rxns),
        zeros(Float64, n_rxns),
        zeros(Float64, m, m),
        zeros(Float64, m),
        zeros(Float64, m),
        zeros(Float64, m),
        zeros(Float64, m),
        zeros(Float64, m),
        zeros(Float64, n_sp),
        zeros(Float64, max_slots + 1),
        zeros(Float64, max_slots + 1),
        zeros(Float64, max_slots),
        zeros(Float64, max_slots + 1, max_slots),
        zeros(Float64, max_slots + 1),
        zeros(Float64, max_slots + 1),
        ntuple(_ -> zeros(Float64, pm, pm), 8),
        zeros(Int, max_br_opts),
        zeros(Int, max_br_opts),
        zeros(Int, max_br_opts),
        zeros(Float64, max_br_opts),
        zeros(Float64, max_br_opts),
        zeros(Float64, n_sp),
        zeros(Float64, n_rxns),
        zeros(Float64, n_rxns),
        zeros(Float64, n_rxns),
        zeros(Int, n_rxns),
    )
end

"""
    RBParticleFilterWorkspace

Reusable zero-allocation workspace for [`run_rb_pf`](@ref), storing contiguous
column-major particle arrays (`X_arr`: `n_sp × Np`, `Q_arr`: `m × n_lin × Np`),
resampling buffers, and pre-allocated `DoobGuide` + `FSMarkovGuide` buffers.
Passing a persistent workspace inside `run_cpm_pmmh` eliminates virtually all
per-iteration heap allocations and ODE setup overhead.
"""
mutable struct RBParticleFilterWorkspace
    Np::Int
    n_sp::Int
    m::Int
    n_lin::Int
    max_slots::Int
    n_ev::Int
    n_rxns::Int
    X_arr::Matrix{Float64}          # n_sp x Np
    X_new::Matrix{Float64}          # n_sp x Np
    Q_arr::Array{Float64, 3}        # m x max_slots x Np (compact active-slot storage)
    Q_new::Array{Float64, 3}        # m x max_slots x Np
    logw::Vector{Float64}
    w::Vector{Float64}
    w_sorted::Vector{Float64}
    anc::Vector{Int}
    ord::Vector{Int}
    sort_keys::Vector{Float64}
    sort_keys_u32::Vector{UInt32}
    a_raw::Vector{Float64}
    a_prop::Vector{Float64}
    theta_vec::Vector{Float64}
    A_buf::Matrix{Float64}
    u_buf::Vector{Float64}
    ell_buf::Vector{Float64}
    sum_q_buf::Vector{Float64}
    sum_q2_buf::Vector{Float64}
    log_g_buf::Vector{Float64}
    X_old::Vector{Float64}
    pb_dp::Vector{Float64}
    pb_tmp::Vector{Float64}
    pb_q::Vector{Float64}
    pb_pref::Matrix{Float64}
    pb_suf_cdf::Vector{Float64}
    pb_suf_w2::Vector{Float64}
    pade_bufs::NTuple{8, Matrix{Float64}}
    tr_rx_indices::Vector{Int}
    br_rx::Vector{Int}
    br_d1::Vector{Int}
    br_d2::Vector{Int}
    br_wt::Vector{Float64}
    br_prop::Vector{Float64}
    ess_trace::Vector{Float64}
    doob_guide::DoobGuide
    lineage_guide::FSMarkovGuide
    lg_probs_buf::Matrix{Float64}
    was_cle::Vector{Bool}
    was_cle_new::Vector{Bool}
    flux_arr::Vector{Float64}
    flux_new::Vector{Float64}
    rho_sampled_k::Matrix{Float64}      # m x Np (counts sampled in active simultaneous rho-pulse)
    rho_sampled_new::Matrix{Float64}    # m x Np (resampling swap buffer)
    log_psi::Vector{Float64}            # Np (active twisted-SMC lookahead log-potential)
    log_psi_new::Vector{Float64}        # Np (resampling swap buffer)
    serial_scratch::_RBParticleScratch
    thread_scratches::Vector{_RBParticleScratch}
    particle_rngs::Vector{StableRNGs.LehmerRNG}
end

function RBParticleFilterWorkspace(
    model::StochasticPhyloModel,
    tree::MGPTree,
    Np::Int;
    n_grid::Int=65,
    extra_ev_cap::Int=0,
    max_slots_cap::Int=0,
)
    n_sp = model.n_species
    m = model.n_demes
    n_lin = tree.n_lineages
    max_slots = max(1, tree.max_slots, max_slots_cap)
    n_ev = length(tree.events) + max(0, extra_ev_cap)
    n_rxns = length(model.reactions)
    tr_rx_indices = [r_i for r_i in 1:n_rxns if model.reactions[r_i].role == ROLE_TRANSMISSION]
    max_br_opts = max(2, 2 * length(tr_rx_indices))
    dg = DoobGuide(model, tree.t0, tree.tf; n_grid=n_grid)
    lg = build_fsmarkov_guide(
        tree,
        ones(Float64, m),
        m > 1 ? (ones(Float64, m, m) .- Matrix{Float64}(I, m, m)) : zeros(1, 1),
        model.can_sample,
        model.can_branch,
    )
    sc = _RBParticleScratch(n_sp, m, max_slots, n_rxns, max_br_opts)
    return RBParticleFilterWorkspace(
        Np, n_sp, m, n_lin, max_slots, n_ev, n_rxns,
        zeros(Float64, n_sp, Np),
        zeros(Float64, n_sp, Np),
        zeros(Float64, m, max_slots, Np),
        zeros(Float64, m, max_slots, Np),
        zeros(Float64, Np),
        zeros(Float64, Np),
        zeros(Float64, Np),
        Vector{Int}(undef, Np),
        collect(1:Np),
        zeros(Float64, Np),
        zeros(UInt32, Np),
        sc.a_raw, sc.a_prop, sc.theta_vec, sc.A_buf, sc.u_buf, sc.ell_buf,
        sc.sum_q_buf, sc.sum_q2_buf, sc.log_g_buf, sc.X_old,
        sc.pb_dp, sc.pb_tmp, sc.pb_q, sc.pb_pref, sc.pb_suf_cdf, sc.pb_suf_w2, sc.pade_bufs,
        tr_rx_indices,
        sc.br_rx, sc.br_d1, sc.br_d2, sc.br_wt, sc.br_prop,
        zeros(Float64, n_ev),
        dg,
        lg,
        zeros(Float64, m, n_lin),
        fill(false, Np),
        fill(false, Np),
        zeros(Float64, Np),
        zeros(Float64, Np),
        zeros(Float64, m, Np),
        zeros(Float64, m, Np),
        zeros(Float64, Np),
        zeros(Float64, Np),
        sc,
        _RBParticleScratch[],
        StableRNGs.LehmerRNG[],
    )
end

"""
    rebind_tree!(ws::RBParticleFilterWorkspace, model::StochasticPhyloModel, tree::MGPTree;
                 extra_ev_cap::Int=0) -> RBParticleFilterWorkspace

Ensure `ws` has sufficient capacity and per-event lineage-guide matrix shapes for `tree`
(which may have a different topology, event count, concurrent lineage count, or lineage
count than the tree used to construct `ws`). Reuses `ws` in-place whenever `max_slots`
and `n_ev` fit, and reallocates only when capacity grows.
"""
function rebind_tree!(
    ws::RBParticleFilterWorkspace,
    model::StochasticPhyloModel,
    tree::MGPTree;
    extra_ev_cap::Int=0,
)::RBParticleFilterWorkspace
    n_ev_req = length(tree.events) + max(0, extra_ev_cap)
    if ws.n_sp != model.n_species || ws.m != model.n_demes || ws.n_rxns != length(model.reactions) ||
       ws.max_slots < tree.max_slots || ws.n_ev < n_ev_req
        new_max_slots = max(ws.max_slots, tree.max_slots)
        new_extra = max(0, max(ws.n_ev, n_ev_req) - length(tree.events))
        return RBParticleFilterWorkspace(
            model, tree, ws.Np;
            n_grid = length(ws.doob_guide.t_grid),
            extra_ev_cap = new_extra,
            max_slots_cap = new_max_slots,
        )
    end
    if size(ws.lg_probs_buf, 2) < tree.n_lineages
        ws.lg_probs_buf = zeros(Float64, ws.m, tree.n_lineages)
    end
    ws.n_lin = max(ws.n_lin, tree.n_lineages)
    if ws.m > 1
        _ensure_fsmarkov_guide_shape!(ws.lineage_guide, tree)
    end
    return ws
end

function _ensure_thread_scratches!(ws::RBParticleFilterWorkspace, n_chunks::Int)
    max_br_opts = length(ws.br_rx)
    while length(ws.thread_scratches) < n_chunks
        push!(ws.thread_scratches, _RBParticleScratch(ws.n_sp, ws.m, ws.max_slots, ws.n_rxns, max_br_opts))
    end
    return ws.thread_scratches
end

@inline function _splitmix64(x::UInt64)::UInt64
    z = x + 0x9e3779b97f4a7c15
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return z ⊻ (z >> 31)
end

function _ensure_particle_rngs!(ws::RBParticleFilterWorkspace, Np::Int, base_seed::UInt64)
    rngs = ws.particle_rngs
    old_len = length(rngs)
    if old_len < Np
        resize!(rngs, Np)
        @inbounds for p in (old_len + 1):Np
            rngs[p] = StableRNG(_splitmix64(base_seed ⊻ UInt64(p)))
        end
    end
    @inbounds for p in 1:min(old_len, Np)
        Random.seed!(rngs[p], _splitmix64(base_seed ⊻ UInt64(p)))
    end
    return rngs
end

# Zero-allocation scaling-and-squaring diagonal Padé(6,6) matrix exponential R = exp(h * A)
# for m >= 3, using in-place pivoted Gaussian elimination (0 heap bytes per call for normal norms,
# with overflow-safe fallback to `exp(h .* A)` for ultra-stiff generators).
function _exp_pade6_inplace!(
    R::Matrix{Float64},
    A::Matrix{Float64},
    h::Float64,
    B::Matrix{Float64},
    B2::Matrix{Float64},
    B4::Matrix{Float64},
    B6::Matrix{Float64},
    U::Matrix{Float64},
    V::Matrix{Float64},
    W::Matrix{Float64},
)
    m = size(A, 1)
    nrm = 0.0
    @inbounds for j in 1:m
        cs = 0.0
        for i in 1:m
            cs += abs(h * A[i, j])
        end
        cs > nrm && (nrm = cs)
    end
    if !isfinite(nrm) || nrm > 1e8
        # Overflow-safe fallback for ultra-stiff generators (e.g., decay eigenvalues ~ -1e30
        # where standard Padé scaling overflows Float64): eigendecomposition first, else exp().
        M_h = h .* A
        try
            F = eigen(M_h)
            E_vals = exp.(F.values)
            if all(isfinite, E_vals)
                R_eig = real.((F.vectors * Diagonal(E_vals)) / F.vectors)
                if all(isfinite, R_eig)
                    copyto!(R, R_eig)
                    return R
                end
            end
        catch
        end
        copyto!(R, exp(M_h))
        return R
    end
    s = nrm > 0.25 ? ceil(Int, log2(nrm / 0.25)) : 0
    scale = ldexp(h, -s)
    @inbounds for j in 1:m, i in 1:m
        B[i, j] = scale * A[i, j]
    end
    mul!(B2, B, B)
    mul!(B4, B2, B2)
    mul!(B6, B4, B2)

    @inbounds for j in 1:m, i in 1:m
        W[i, j] = 42.0 * B4[i, j] + 10080.0 * B2[i, j] + (i == j ? 332640.0 : 0.0)
    end
    mul!(U, B, W)
    @inbounds for j in 1:m, i in 1:m
        v_ij = B6[i, j] + 840.0 * B4[i, j] + 75600.0 * B2[i, j] + (i == j ? 665280.0 : 0.0)
        V[i, j] = v_ij
        W[i, j] = v_ij - U[i, j]
        R[i, j] = v_ij + U[i, j]
    end

    # In-place partial-pivoting Gaussian elimination solving W * X = R into R
    @inbounds for k in 1:m
        piv = k
        maxv = abs(W[k, k])
        for i in (k + 1):m
            v = abs(W[i, k])
            if v > maxv
                maxv = v
                piv = i
            end
        end
        if piv != k
            for j in k:m
                W[k, j], W[piv, j] = W[piv, j], W[k, j]
            end
            for j in 1:m
                R[k, j], R[piv, j] = R[piv, j], R[k, j]
            end
        end
        inv_piv = 1.0 / W[k, k]
        for i in (k + 1):m
            fac = W[i, k] * inv_piv
            for j in (k + 1):m
                W[i, j] -= fac * W[k, j]
            end
            for j in 1:m
                R[i, j] -= fac * R[k, j]
            end
        end
    end
    @inbounds for k in m:-1:1
        inv_diag = 1.0 / W[k, k]
        for j in 1:m
            acc = R[k, j]
            for i in (k + 1):m
                acc -= W[k, i] * R[i, j]
            end
            R[k, j] = acc * inv_diag
        end
    end

    for _ in 1:s
        mul!(W, R, R)
        copyto!(R, W)
    end
    return R
end

"""
    _hilbert_index_2d(ix::Int, iy::Int) -> UInt32

16-bit Hilbert curve index for 2-deme CPM particle sorting (Gerber & Chopin 2015).
"""
@inline function _hilbert_index_2d(ix::Int, iy::Int)::UInt32
    x = UInt32(clamp(ix, 0, 65535))
    y = UInt32(clamp(iy, 0, 65535))
    d = UInt32(0)
    s = UInt32(32768)
    while s > UInt32(0)
        rx = (x & s) != UInt32(0) ? UInt32(1) : UInt32(0)
        ry = (y & s) != UInt32(0) ? UInt32(1) : UInt32(0)
        d += s * s * ((UInt32(3) * rx) ⊻ ry)
        if ry == UInt32(0)
            if rx == UInt32(1)
                x = UInt32(65535) - x
                y = UInt32(65535) - y
            end
            x, y = y, x
        end
        s >>= 1
    end
    return d
end

# Exact non-asymptotic Bernstein tail bound for a Poisson-binomial sum L = sum_j B_j:
# P(L > cap) <= exp(-t^2 / (2 * (var + t / 3))) for t = cap - mu > 0.
# When t^2 >= 80 * (var + t / 3), P(L > cap) <= exp(-40) < 4.3e-18 (< 0.02 * eps(1.0)),
# so L <= cap holds to full Float64 machine precision without running an O(n * cap) DP.
@inline function _pb_tail_negligible(cap::Int, mu::Float64, var::Float64, n_pos::Int)::Bool
    cap >= n_pos && return true
    t = Float64(cap) - mu
    return t > 0.0 && (t * t >= 80.0 * (var + t / 3.0))
end

"""
    _rb_pb_prob_le(Q, k, alllins, cap, pb_dp) -> Float64

Exact Poisson-binomial probability `P(sum_{j in alllins} B_j <= cap)` under
independent marginal columns `Q[k, lid]`, using pre-allocated `pb_dp` (zero allocations).
"""
function _rb_pb_prob_le(
    Q::AbstractMatrix{Float64},
    k::Int,
    alllins::Vector{Int},
    cap::Int,
    pb_dp::Vector{Float64},
)::Float64
    n_act = length(alllins)
    cap < 0 && return 0.0
    cap >= n_act && return 1.0
    mu = 0.0
    var = 0.0
    n_pos = 0
    @inbounds for j in 1:n_act
        q = clamp(Q[k, alllins[j]], 0.0, 1.0)
        if q > 0.0
            n_pos += 1
            mu += q
            var += q * (1.0 - q)
        end
    end
    _pb_tail_negligible(cap, mu, var, n_pos) && return 1.0
    @inbounds for c in 1:(cap + 1)
        pb_dp[c] = 0.0
    end
    @inbounds pb_dp[1] = 1.0
    @inbounds for j in 1:n_act
        q = clamp(Q[k, alllins[j]], 0.0, 1.0)
        omq = 1.0 - q
        for c in (cap + 1):-1:2
            pb_dp[c] = pb_dp[c] * omq + pb_dp[c - 1] * q
        end
        pb_dp[1] *= omq
    end
    z = 0.0
    @inbounds for c in 1:(cap + 1)
        z += pb_dp[c]
    end
    return z
end

"""
    _rb_condition_le_cap!(Q, k, alllins, cap, m, pb_dp, pb_tmp) -> Float64

Exact Poisson-binomial conditioning of independent marginal columns `Q[:, alllins]`
on the capacity event `L_k <= cap`: returns `log P(L_k <= cap)` (or `-Inf` if
infeasible) and updates each column `Q[:, lid]` to the exact marginal posterior
`P(c_lid = d | L_k <= cap)`. Zero heap allocations.
"""
function _rb_condition_le_cap!(
    Q::AbstractMatrix{Float64},
    k::Int,
    alllins::Vector{Int},
    cap::Int,
    m::Int,
    pb_dp::Vector{Float64},
    pb_tmp::Vector{Float64},
    pb_q::Vector{Float64},
    pb_pref::Union{Nothing, Matrix{Float64}}=nothing,
    pb_suf_cdf::Union{Nothing, Vector{Float64}}=nothing,
)::Float64
    n_act = length(alllins)
    cap < 0 && return -Inf
    cap >= n_act && return 0.0
    if cap == 0
        logw = 0.0
        @inbounds for j in 1:n_act
            lid = alllins[j]
            qk = Q[k, lid]
            if qk > 0.0
                rem = 1.0 - qk
                rem > 0.0 || return -Inf
                Q[k, lid] = 0.0
                inv_r = 1.0 / rem
                for d in 1:m
                    Q[d, lid] *= inv_r
                end
                logw += log(rem)
            end
        end
        return logw
    end

    # Snapshot original q_j before in-place column updates; fast-path when upper tail < 4.3e-18
    mu = 0.0
    var = 0.0
    n_pos = 0
    @inbounds for j in 1:n_act
        q = clamp(Q[k, alllins[j]], 0.0, 1.0)
        pb_q[j] = q
        if q > 0.0
            n_pos += 1
            mu += q
            var += q * (1.0 - q)
        end
    end
    _pb_tail_negligible(cap - 1, mu, var, n_pos) && return 0.0

    use_ps = !isnothing(pb_pref) && !isnothing(pb_suf_cdf)
    # Forward DP for P(L_k = c), c = 0..cap (recording prefix distributions when pb_pref is provided)
    @inbounds for c in 1:(cap + 1)
        pb_dp[c] = 0.0
    end
    @inbounds pb_dp[1] = 1.0
    @inbounds for j in 1:n_act
        if use_ps
            for c in 1:(cap + 1)
                pb_pref[c, j] = pb_dp[c]
            end
        end
        q = pb_q[j]
        omq = 1.0 - q
        for c in (cap + 1):-1:2
            pb_dp[c] = pb_dp[c] * omq + pb_dp[c - 1] * q
        end
        pb_dp[1] *= omq
    end
    z = 0.0
    @inbounds for c in 1:(cap + 1)
        z += pb_dp[c]
    end
    z > 1e-300 || return -Inf

    if use_ps
        # Exact subtraction-free O(n_act * cap) prefix/suffix leave-one-out conditioning
        @inbounds for c in 1:(cap + 1)
            pb_tmp[c] = 0.0
        end
        @inbounds pb_tmp[1] = 1.0
        @inbounds for j in n_act:-1:1
            lid = alllins[j]
            q = pb_q[j]
            if q > 0.0 && q < 1.0
                acc_s = 0.0
                for c in 1:(cap + 1)
                    acc_s += pb_tmp[c]
                    pb_suf_cdf[c] = acc_s
                end
                sum_le_cm1 = 0.0
                sum_le_c = 0.0
                for a in 0:(cap - 1)
                    pa = pb_pref[a + 1, j]
                    sum_le_cm1 += pa * pb_suf_cdf[cap - a]
                    sum_le_c += pa * pb_suf_cdf[cap + 1 - a]
                end
                sum_le_c += pb_pref[cap + 1, j] * pb_suf_cdf[1]

                w_in = q * max(0.0, sum_le_cm1)
                w_out = (1.0 - q) * max(0.0, sum_le_c)
                s_tot = w_in + w_out
                if s_tot > 0.0
                    Q[k, lid] = w_in / s_tot
                    scale_out = max(0.0, sum_le_c) / s_tot
                    for d in 1:m
                        if d != k
                            Q[d, lid] *= scale_out
                        end
                    end
                end
            end
            # Incorporate j into suffix DP for j - 1
            omq = 1.0 - q
            for c in (cap + 1):-1:2
                pb_tmp[c] = pb_tmp[c] * omq + pb_tmp[c - 1] * q
            end
            pb_tmp[1] *= omq
        end
    else
        # Fallback when called directly without pb_pref workspace
        @inbounds for j in 1:n_act
            lid = alllins[j]
            q = pb_q[j]
            if q <= 0.0 || q >= 1.0
                continue
            end
            if q <= 0.5
                inv_omq = 1.0 / (1.0 - q)
                prev = pb_dp[1] * inv_omq
                sum_le_cm1 = prev
                for c in 1:(cap - 1)
                    cur = max(0.0, (pb_dp[c + 1] - q * prev) * inv_omq)
                    sum_le_cm1 += cur
                    prev = cur
                end
                last_c = max(0.0, (pb_dp[cap + 1] - q * prev) * inv_omq)
                sum_le_c = sum_le_cm1 + last_c
            else
                for c in 1:(cap + 1)
                    pb_tmp[c] = 0.0
                end
                pb_tmp[1] = 1.0
                for j2 in 1:n_act
                    j2 == j && continue
                    q2 = pb_q[j2]
                    omq2 = 1.0 - q2
                    for c in (cap + 1):-1:2
                        pb_tmp[c] = pb_tmp[c] * omq2 + pb_tmp[c - 1] * q2
                    end
                    pb_tmp[1] *= omq2
                end
                sum_le_cm1 = 0.0
                for c in 1:cap
                    sum_le_cm1 += pb_tmp[c]
                end
                sum_le_c = sum_le_cm1 + pb_tmp[cap + 1]
            end

            w_in = q * max(0.0, sum_le_cm1)
            w_out = (1.0 - q) * max(0.0, sum_le_c)
            s_tot = w_in + w_out
            if s_tot > 0.0
                Q[k, lid] = w_in / s_tot
                scale_out = max(0.0, sum_le_c) / s_tot
                for d in 1:m
                    if d != k
                        Q[d, lid] *= scale_out
                    end
                end
            end
        end
    end
    return log(z)
end

# Exact post-branch capacity conditioning on non-branching active lineages `sl ∈ alllins \ {c1, c2}`.
# Reuses `pb_*` scratch buffers with zero heap allocations.
function _rb_condition_branch_others!(
    Q::AbstractMatrix{Float64},
    alllins::Vector{Int},
    c1::Int,
    c2::Int,
    ks::Int,
    kd::Int,
    same_deme::Bool,
    ns::Float64,
    nd::Float64,
    m::Int,
    pb_dp::Vector{Float64},
    pb_tmp::Vector{Float64},
    pb_q::Vector{Float64},
    pb_pref::Union{Nothing, Matrix{Float64}}=nothing,
    pb_suf_cdf::Union{Nothing, Vector{Float64}}=nothing,
)::Float64
    n_act = length(alllins)
    n_oth = n_act - 2
    n_oth <= 0 && return 0.0
    cap_s = floor(Int, ns + 1e-9) - (same_deme ? 2 : 1)
    cap_s < 0 && return -Inf
    cap_d = same_deme ? n_oth : (floor(Int, nd + 1e-9) - 1)
    cap_d < 0 && return -Inf
    (cap_s >= n_oth && cap_d >= n_oth) && return 0.0

    # Helper to condition other active lineages on L_k ∈ [lo_k, hi_k]
    function _cond_interval!(k::Int, lo_k::Int, hi_k::Int)::Float64
        lo_k = max(0, lo_k)
        hi_k = min(n_oth, hi_k)
        lo_k > hi_k && return -Inf
        (lo_k == 0 && hi_k >= n_oth) && return 0.0
        idx = 0
        mu = 0.0; var = 0.0; n_pos = 0
        @inbounds for j in 1:n_act
            sl = alllins[j]
            (sl == c1 || sl == c2) && continue
            idx += 1
            q = clamp(Q[k, sl], 0.0, 1.0)
            pb_q[idx] = q
            if q > 0.0
                n_pos += 1
                mu += q
                var += q * (1.0 - q)
            end
        end
        if lo_k == 0 && _pb_tail_negligible(hi_k - 1, mu, var, n_pos)
            return 0.0
        end
        @inbounds for c in 1:(hi_k + 1)
            pb_dp[c] = 0.0
        end
        @inbounds pb_dp[1] = 1.0
        use_ps = !isnothing(pb_pref) && !isnothing(pb_suf_cdf)
        @inbounds for i in 1:n_oth
            if use_ps
                for c in 1:(hi_k + 1)
                    pb_pref[c, i] = pb_dp[c]
                end
            end
            q = pb_q[i]; omq = 1.0 - q
            for c in (hi_k + 1):-1:2
                pb_dp[c] = pb_dp[c] * omq + pb_dp[c - 1] * q
            end
            pb_dp[1] *= omq
        end
        z = 0.0
        @inbounds for c in lo_k:hi_k
            z += pb_dp[c + 1]
        end
        z > 1e-300 || return -Inf
        if use_ps
            @inbounds for c in 1:(hi_k + 1)
                pb_tmp[c] = 0.0
            end
            @inbounds pb_tmp[1] = 1.0
            # Reverse map index i -> slot in alllins
            i = n_oth
            @inbounds for j in n_act:-1:1
                sl = alllins[j]
                (sl == c1 || sl == c2) && continue
                q = pb_q[i]
                if q > 0.0 && q < 1.0
                    acc = 0.0
                    for c in 1:(hi_k + 1)
                        acc += pb_tmp[c]
                        pb_suf_cdf[c] = acc
                    end
                    # j in k: c_other ∈ [max(0, lo_k - 1), hi_k - 1]
                    L_in = max(0, lo_k - 1); U_in = hi_k - 1
                    p_in = 0.0
                    if L_in <= U_in
                        for a in 0:U_in
                            pa = pb_pref[a + 1, i]
                            pa == 0.0 && continue
                            b_hi = U_in - a; b_lo = L_in - a
                            p_in += pa * (pb_suf_cdf[b_hi + 1] - (b_lo > 0 ? pb_suf_cdf[b_lo] : 0.0))
                        end
                    end
                    # j not in k: c_other ∈ [lo_k, hi_k]
                    p_out = 0.0
                    for a in 0:hi_k
                        pa = pb_pref[a + 1, i]
                        pa == 0.0 && continue
                        b_hi = hi_k - a; b_lo = lo_k - a
                        p_out += pa * (pb_suf_cdf[b_hi + 1] - (b_lo > 0 ? pb_suf_cdf[b_lo] : 0.0))
                    end
                    w_in = q * max(0.0, p_in)
                    w_out = (1.0 - q) * max(0.0, p_out)
                    st = w_in + w_out
                    if st > 0.0
                        Q[k, sl] = w_in / st
                        sc_out = max(0.0, p_out) / st
                        for d in 1:m
                            d != k && (Q[d, sl] *= sc_out)
                        end
                    end
                end
                omq = 1.0 - q
                for c in (hi_k + 1):-1:2
                    pb_tmp[c] = pb_tmp[c] * omq + pb_tmp[c - 1] * q
                end
                pb_tmp[1] *= omq
                i -= 1
            end
        end
        return log(z)
    end

    if same_deme
        return _cond_interval!(ks, 0, cap_s)
    elseif m == 2
        # Exact joint (L_ks <= cap_s AND L_kd <= cap_d) <=> (n_oth - cap_d <= L_ks <= cap_s)
        return _cond_interval!(ks, n_oth - cap_d, cap_s)
    else
        ll = _cond_interval!(ks, 0, cap_s)
        isfinite(ll) || return -Inf
        ll2 = _cond_interval!(kd, 0, cap_d)
        return isfinite(ll2) ? (ll + ll2) : -Inf
    end
end

# Exact division-free divide-and-conquer trinomial DP for m >= 3 binding capacities
# (cross-deme transmission or migration on (ks, kd) grouping spectators into category "other").
# Matches brute-force m^ℓ product-measure Boyen-Koller enumeration to machine precision.
function _rb_trinomial_jump_mge3!(
    Q::AbstractMatrix{Float64},
    is_trans::Bool,
    ks::Int,
    kd::Int,
    ns::Float64,
    nd::Float64,
    alllins::Vector{Int},
    m::Int,
)::Float64
    n_act = length(alllins)
    ns_cap = floor(Int, ns + 1e-9)
    nd_cap = floor(Int, nd + 1e-9)
    (nd_cap >= 1 && (is_trans ? ns_cap >= 1 : ns_cap >= 0)) || return -Inf

    qs_v = Vector{Float64}(undef, n_act)
    qd_v = Vector{Float64}(undef, n_act)
    qo_v = Vector{Float64}(undef, n_act)
    @inbounds for j in 1:n_act
        lid = alllins[j]
        qs = clamp(Q[ks, lid], 0.0, 1.0)
        qd = clamp(Q[kd, lid], 0.0, 1.0)
        qo = max(0.0, 1.0 - qs - qd)
        qs_v[j] = qs; qd_v[j] = qd; qo_v[j] = qo
    end

    inv_nd = 1.0 / nd
    inv_ndns = is_trans ? (1.0 / (nd * ns)) : 0.0
    Cs = is_trans ? min(n_act - 1, ns_cap) : min(n_act - 1, ns_cap + 1)
    Cd = min(n_act - 1, nd_cap - 1)
    # 2D table P[a+1, b+1] for a ∈ 0:Cs, b ∈ 0:Cd (size <= (Cs+1)*(Cd+1))
    P0 = zeros(Float64, Cs + 1, Cd + 1)
    P0[1, 1] = 1.0
    W_ref = Ref(0.0)
    has_W = Ref(false)

    function _convolve_range!(P::Matrix{Float64}, lo::Int, hi::Int)
        @inbounds for j in lo:hi
            qs = qs_v[j]; qd = qd_v[j]; qo = qo_v[j]
            for a in Cs:-1:0
                for b in Cd:-1:0
                    v = qo * P[a + 1, b + 1]
                    if a > 0
                        v += qs * P[a, b + 1]
                    end
                    if b > 0
                        v += qd * P[a + 1, b]
                    end
                    P[a + 1, b + 1] = v
                end
            end
        end
        return P
    end

    function _dc!(P::Matrix{Float64}, lo::Int, hi::Int)
        if lo == hi
            j = lo
            qs = qs_v[j]; qd = qd_v[j]; qo = qo_v[j]
            # Evaluate exact leave-one-out expectations over (a, b) = (L_{s,-j}, L_{d,-j})
            new_s = 0.0; new_d = 0.0; new_o = 0.0
            if is_trans
                a_max_s = min(Cs, ns_cap - 1)
                a_max_do = min(Cs, ns_cap)
                b_max_so = min(Cd, nd_cap - 1)
                b_max_d = min(Cd, nd_cap - 2)
                @inbounds for a in 0:a_max_do
                    fa = Float64(a)
                    for b in 0:b_max_so
                        pab = P[a + 1, b + 1]
                        pab == 0.0 && continue
                        fb = Float64(b)
                        # j in kd: requires a <= ns_cap, b <= nd_cap - 2
                        if qd > 0.0 && b <= b_max_d
                            w_dd = (nd - (fb + 1.0)) * inv_nd + fa * (ns - (fa - 1.0)) * inv_ndns
                            new_d += qd * pab * w_dd
                        end
                        # j in ks: requires a <= ns_cap - 1, b <= nd_cap - 1
                        if qs > 0.0 && a <= a_max_s
                            w_sd = (ns - fa) * inv_ndns
                            w_ss = (nd - fb) * inv_nd + fa * (ns - fa) * inv_ndns
                            new_d += qs * pab * w_sd
                            new_s += qs * pab * w_ss
                        end
                        # j in o: requires a <= ns_cap, b <= nd_cap - 1
                        if qo > 0.0
                            w_oo = (nd - fb) * inv_nd + fa * (ns - (fa - 1.0)) * inv_ndns
                            new_o += qo * pab * w_oo
                        end
                    end
                end
            else
                # Migration ks -> kd: post-jump counts (ns, nd)
                a_max_stay_do = min(Cs, ns_cap)
                a_max_sw_do = min(Cs, ns_cap + 1)
                a_max_stay_s = min(Cs, ns_cap - 1)
                a_max_sw_s = min(Cs, ns_cap)
                b_max_so = min(Cd, nd_cap - 1)
                b_max_d = min(Cd, nd_cap - 2)
                @inbounds for a in 0:a_max_sw_do
                    fa = Float64(a)
                    for b in 0:b_max_so
                        pab = P[a + 1, b + 1]
                        pab == 0.0 && continue
                        fb = Float64(b)
                        # j in kd: stay (a <= ns_cap), other switch (a <= ns_cap + 1), both b <= nd_cap - 2
                        if qd > 0.0 && b <= b_max_d
                            w_dd = (a <= a_max_stay_do ? (nd - (fb + 1.0)) * inv_nd : 0.0) + fa * inv_nd
                            new_d += qd * pab * w_dd
                        end
                        # j in ks: self switch (a <= ns_cap), stay (a <= ns_cap - 1), other switch (a <= ns_cap)
                        if qs > 0.0 && a <= a_max_sw_s
                            new_d += qs * pab * inv_nd
                            w_ss = (a <= a_max_stay_s ? (nd - fb) * inv_nd : 0.0) + fa * inv_nd
                            new_s += qs * pab * w_ss
                        end
                        # j in o: stay (a <= ns_cap), other switch (a <= ns_cap + 1)
                        if qo > 0.0
                            w_oo = (a <= a_max_stay_do ? (nd - fb) * inv_nd : 0.0) + fa * inv_nd
                            new_o += qo * pab * w_oo
                        end
                    end
                end
            end
            s_col = new_s + new_d + new_o
            if !has_W[]
                W_ref[] = s_col
                has_W[] = true
            end
            if s_col > 0.0
                lid = alllins[j]
                inv_c = 1.0 / s_col
                @inbounds begin
                    Q[ks, lid] = new_s * inv_c
                    Q[kd, lid] = new_d * inv_c
                    if qo > 0.0
                        sc_o = (new_o / qo) * inv_c
                        for d in 1:m
                            if d != ks && d != kd
                                Q[d, lid] *= sc_o
                            end
                        end
                    else
                        for d in 1:m
                            if d != ks && d != kd
                                Q[d, lid] = 0.0
                            end
                        end
                    end
                end
            end
            return nothing
        end
        mid = (lo + hi) >>> 1
        P_right = copy(P)
        _convolve_range!(P_right, lo, mid)
        _dc!(P_right, mid + 1, hi)
        _convolve_range!(P, mid + 1, hi)
        _dc!(P, lo, mid)
        return nothing
    end

    _dc!(P0, 1, n_act)
    W_tot = W_ref[]
    return W_tot > 0.0 ? log(W_tot) : -Inf
end

# ---------------------------------------------------------------------------
# Core Exact Marginal Lineage Operators (operating on contiguous views)
# ---------------------------------------------------------------------------

"""
    _discrete_apply_jump!(Q, rx, X, inf_idx, alllins, m, prng, targ_mat) -> Float64

Exact discrete-lineage multi-deme MGP off-tree jump operator (King, Lin & Ionides /
PhyloPOMP exact discrete-lineage tracking — zero Boyen-Koller assumed-density
approximation for `m > 1, ℓ > 1`).

Every active lineage slot `sl in alllins` maintains a one-hot column `Q[:, sl] = e_d`
encoding its exact discrete deme `d ∈ 1..m`. Returns the exact log importance weight
(or `-Inf` on capacity violation) and updates `Q` in place to remain strictly one-hot.
"""
@inline function _has_fractional_Q(Q::AbstractMatrix{Float64}, alllins::Vector{Int}, m::Int)::Bool
    @inbounds for sl in alllins
        for k in 1:m
            q = Q[k, sl]
            if q > 1e-12 && q < 1.0 - 1e-12
                return true
            end
        end
    end
    return false
end

"""
    _collapse_Q_to_discrete!(Q, X_cap, inf_idx, alllins, m, prng, pb_dp, pb_q, pb_pref) -> Float64

Exact unbiased collapse of fractional marginal columns `Q[:, alllins]` into a discrete one-hot
deme assignment conditioned on compartment capacities `L_k <= floor(X_cap[inf_idx[k]])`.
For `m == 2`, runs exact O(ℓ * cap) Poisson-binomial backward sampling with zero rejection
and returns `log P(L_1 <= cap_1, L_2 <= cap_2)`. For `m >= 3`, runs exact sequential
capacity-masked importance sampling.
"""
function _collapse_Q_to_discrete!(
    Q::AbstractMatrix{Float64},
    X_cap::AbstractVector{Float64},
    inf_idx::Vector{Int},
    alllins::Vector{Int},
    m::Int,
    prng::AbstractRNG,
    pb_dp::Vector{Float64},
    pb_q::Vector{Float64},
    pb_pref::Matrix{Float64},
)::Float64
    n_act = length(alllins)
    n_act == 0 && return 0.0
    if m == 2
        cap1 = min(n_act, floor(Int, X_cap[inf_idx[1]] + 1e-9))
        cap2 = min(n_act, floor(Int, X_cap[inf_idx[2]] + 1e-9))
        lo1 = max(0, n_act - cap2)
        hi1 = cap1
        lo1 > hi1 && return -Inf
        @inbounds for j in 1:n_act
            pb_q[j] = clamp(Q[1, alllins[j]], 0.0, 1.0)
        end
        @inbounds for c in 1:(hi1 + 1)
            pb_dp[c] = 0.0
        end
        @inbounds pb_dp[1] = 1.0
        @inbounds for j in 1:n_act
            for c in 1:(hi1 + 1)
                pb_pref[c, j] = pb_dp[c]
            end
            q = pb_q[j]; omq = 1.0 - q
            for c in (hi1 + 1):-1:2
                pb_dp[c] = pb_dp[c] * omq + pb_dp[c - 1] * q
            end
            pb_dp[1] *= omq
        end
        Z = 0.0
        @inbounds for c in lo1:hi1
            Z += pb_dp[c + 1]
        end
        Z > 1e-300 || return -Inf
        # Draw total count c_rem in lo1:hi1
        u_c = rand(prng) * Z
        c_rem = hi1
        @inbounds for c in lo1:hi1
            pc = pb_dp[c + 1]
            if u_c <= pc
                c_rem = c
                break
            end
            u_c -= pc
        end
        # Exact backward Poisson-binomial sampling of individual lineage assignments
        @inbounds for j in n_act:-1:1
            sl = alllins[j]
            d_j = 2
            if c_rem == 0
                d_j = 2
            elseif c_rem == j
                d_j = 1
                c_rem -= 1
            else
                q = pb_q[j]
                w1 = q * pb_pref[c_rem, j]
                w2 = (1.0 - q) * pb_pref[c_rem + 1, j]
                s12 = w1 + w2
                if s12 > 0.0 && rand(prng) * s12 < w1
                    d_j = 1
                    c_rem -= 1
                else
                    d_j = 2
                end
            end
            Q[1, sl] = (d_j == 1 ? 1.0 : 0.0)
            Q[2, sl] = (d_j == 2 ? 1.0 : 0.0)
        end
        return log(Z)
    else
        # General m >= 3: exact sequential capacity-masked sampling
        rem_cap = Vector{Int}(undef, m)
        @inbounds for k in 1:m
            rem_cap[k] = floor(Int, X_cap[inf_idx[k]] + 1e-9)
        end
        ll = 0.0
        @inbounds for j in 1:n_act
            sl = alllins[j]
            zj = 0.0
            for k in 1:m
                if rem_cap[k] > 0
                    zj += max(0.0, Q[k, sl])
                end
            end
            zj > 1e-300 || return -Inf
            ll += log(zj)
            u = rand(prng) * zj
            chosen_k = 0
            for k in 1:m
                if rem_cap[k] > 0
                    qk = max(0.0, Q[k, sl])
                    if qk > 0.0
                        chosen_k = k
                        u -= qk
                        u <= 0.0 && break
                    end
                end
            end
            chosen_k > 0 || return -Inf
            rem_cap[chosen_k] -= 1
            for k in 1:m
                Q[k, sl] = (k == chosen_k ? 1.0 : 0.0)
            end
        end
        return ll
    end
end

@inline function _discrete_guide_weight(targ_mat::Matrix{Float64}, ks::Int, kd::Int, j::Int)::Float64
    tk_s = targ_mat[ks, j]
    tk_d = targ_mat[kd, j]
    hi_cap = (tk_s < 0.02 && tk_d > 0.5) ? 200.0 : 20.0
    return clamp((tk_d + 1e-3) / (tk_s + 1e-3), 0.05, hi_cap)
end

function _discrete_apply_jump!(
    Q::AbstractMatrix{Float64},
    rx::CompiledReaction,
    X::AbstractVector{Float64},
    inf_idx::Vector{Int},
    alllins::Vector{Int},
    m::Int,
    prng::AbstractRNG,
    targ_mat::Union{Nothing, Matrix{Float64}}=nothing,
)::Float64
    n_act = length(alllins)
    n_act == 0 && return 0.0

    if rx.role == ROLE_DEMOGRAPHIC
        return 0.0
    elseif rx.role == ROLE_REMOVAL
        k = rx.src_deme
        nk = X[inf_idx[k]]
        ℓk = 0
        @inbounds for j in 1:n_act
            Q[k, alllins[j]] > 0.5 && (ℓk += 1)
        end
        return nk >= Float64(ℓk) - 1e-9 ? 0.0 : -Inf

    elseif rx.role == ROLE_TRANSMISSION && rx.same_deme
        k = rx.src_deme
        nk = X[inf_idx[k]]
        ℓk = 0
        @inbounds for j in 1:n_act
            Q[k, alllins[j]] > 0.5 && (ℓk += 1)
        end
        nk >= Float64(ℓk) - 1e-9 || return -Inf
        nk >= 1.0 - 1e-9 || return -Inf
        if ℓk <= 1
            return 0.0
        end
        nk > 1.0 + 1e-9 || return -Inf
        w_surv = 1.0 - (Float64(ℓk) * Float64(ℓk - 1)) / (nk * (nk - 1.0))
        return w_surv > 0.0 ? log(w_surv) : -Inf

    elseif rx.role == ROLE_TRANSMISSION && !rx.same_deme
        ks = rx.src_deme
        kd = rx.dst_deme
        ns = X[inf_idx[ks]]
        nd = X[inf_idx[kd]]
        (nd >= 1.0 - 1e-9 && ns >= 1.0 - 1e-9) || return -Inf

        ℓs = 0
        ℓd = 0
        @inbounds for j in 1:n_act
            sl = alllins[j]
            Q[ks, sl] > 0.5 && (ℓs += 1)
            Q[kd, sl] > 0.5 && (ℓd += 1)
        end

        # Outcome 0: stay (no lineage switches ks -> kd)
        w_stay = (ns >= Float64(ℓs) - 1e-9 && nd > Float64(ℓd) + 1e-9) ? ((nd - Float64(ℓd)) / nd) : 0.0
        # Outcomes j (for each active lineage j currently in ks): switch j from ks -> kd
        can_sw = (ℓs >= 1) && (nd >= Float64(ℓd + 1) - 1e-9) && (ns > Float64(ℓs - 1) + 1e-9)
        w_sw = can_sw ? ((1.0 / nd) * ((ns - Float64(ℓs - 1)) / ns)) : 0.0

        use_guide = !isnothing(targ_mat) && size(targ_mat, 1) >= m && size(targ_mat, 2) >= n_act
        p_stay = w_stay
        Z_prop = p_stay
        if w_sw > 0.0
            if use_guide
                @inbounds for j in 1:n_act
                    if Q[ks, alllins[j]] > 0.5
                        g_j = _discrete_guide_weight(targ_mat, ks, kd, j)
                        Z_prop += w_sw * g_j
                    end
                end
            else
                Z_prop += Float64(ℓs) * w_sw
            end
        end
        Z_prop > 0.0 || return -Inf

        u = rand(prng) * Z_prop
        if u <= p_stay
            # Chose stay: p_ch = p_stay / Z_prop, w_ch = w_stay = p_stay => w_ch / p_ch = Z_prop
            return log(Z_prop)
        end
        u -= p_stay
        chosen_sl = 0
        chosen_g = 1.0
        @inbounds for j in 1:n_act
            sl = alllins[j]
            if Q[ks, sl] > 0.5
                g_j = use_guide ? _discrete_guide_weight(targ_mat, ks, kd, j) : 1.0
                chosen_sl = sl
                chosen_g = g_j
                u -= w_sw * g_j
                u <= 0.0 && break
            end
        end
        chosen_sl > 0 || return -Inf
        @inbounds begin
            Q[ks, chosen_sl] = 0.0
            Q[kd, chosen_sl] = 1.0
        end
        # p_ch = (w_sw * chosen_g) / Z_prop => w_ch / p_ch = Z_prop / chosen_g
        return log(Z_prop / chosen_g)

    elseif rx.role == ROLE_MIGRATION
        ks = rx.src_deme
        kd = rx.dst_deme
        ns = X[inf_idx[ks]]
        nd = X[inf_idx[kd]]
        nd >= 1.0 - 1e-9 || return -Inf

        ℓs = 0
        ℓd = 0
        @inbounds for j in 1:n_act
            sl = alllins[j]
            Q[ks, sl] > 0.5 && (ℓs += 1)
            Q[kd, sl] > 0.5 && (ℓd += 1)
        end

        w_stay = (ns >= Float64(ℓs) - 1e-9 && nd > Float64(ℓd) + 1e-9) ? ((nd - Float64(ℓd)) / nd) : 0.0
        can_sw = (ℓs >= 1) && (ns >= Float64(ℓs - 1) - 1e-9) && (nd >= Float64(ℓd + 1) - 1e-9)
        w_sw = can_sw ? (1.0 / nd) : 0.0

        use_guide = !isnothing(targ_mat) && size(targ_mat, 1) >= m && size(targ_mat, 2) >= n_act
        p_stay = w_stay
        Z_prop = p_stay
        if w_sw > 0.0
            if use_guide
                @inbounds for j in 1:n_act
                    if Q[ks, alllins[j]] > 0.5
                        g_j = _discrete_guide_weight(targ_mat, ks, kd, j)
                        Z_prop += w_sw * g_j
                    end
                end
            else
                Z_prop += Float64(ℓs) * w_sw
            end
        end
        Z_prop > 0.0 || return -Inf

        u = rand(prng) * Z_prop
        if u <= p_stay
            return log(Z_prop)
        end
        u -= p_stay
        chosen_sl = 0
        chosen_g = 1.0
        @inbounds for j in 1:n_act
            sl = alllins[j]
            if Q[ks, sl] > 0.5
                g_j = use_guide ? _discrete_guide_weight(targ_mat, ks, kd, j) : 1.0
                chosen_sl = sl
                chosen_g = g_j
                u -= w_sw * g_j
                u <= 0.0 && break
            end
        end
        chosen_sl > 0 || return -Inf
        @inbounds begin
            Q[ks, chosen_sl] = 0.0
            Q[kd, chosen_sl] = 1.0
        end
        return log(Z_prop / chosen_g)
    end
    return 0.0
end

function _rb_apply_discrete_jump!(
    Q::AbstractMatrix{Float64},
    rx::CompiledReaction,
    X::AbstractVector{Float64},
    inf_idx::Vector{Int},
    alllins::Vector{Int},
    m::Int,
    pb_dp::Vector{Float64},
    pb_tmp::Vector{Float64},
    pb_q::Vector{Float64},
    pb_pref::Union{Nothing, Matrix{Float64}}=nothing,
    pb_suf_cdf::Union{Nothing, Vector{Float64}}=nothing,
    pb_suf_w2::Union{Nothing, Vector{Float64}}=nothing,
)::Float64
    n_act = length(alllins)
    n_act == 0 && return 0.0

    if rx.role == ROLE_DEMOGRAPHIC
        return 0.0
    elseif rx.role == ROLE_REMOVAL
        k = rx.src_deme
        nk = X[inf_idx[k]]
        cap = floor(Int, nk + 1e-9)
        if m == 1
            return cap >= n_act ? 0.0 : -Inf
        end
        return _rb_condition_le_cap!(Q, k, alllins, cap, m, pb_dp, pb_tmp, pb_q, pb_pref, pb_suf_cdf)

    elseif rx.role == ROLE_TRANSMISSION && rx.same_deme
        k = rx.src_deme
        nk = X[inf_idx[k]]
        nk >= 1.0 || return -Inf
        sum_q = 0.0
        sum_q2 = 0.0
        @inbounds for j in 1:n_act
            qk = Q[k, alllins[j]]
            sum_q += qk
            sum_q2 += qk * qk
        end
        pairs = max(0.0, sum_q * sum_q - sum_q2)
        w_surv = nk > 1.0 ? 1.0 - pairs / (nk * (nk - 1.0)) : (pairs <= 0.0 ? 1.0 : 0.0)
        return w_surv > 0.0 ? log(w_surv) : -Inf

    elseif rx.role == ROLE_TRANSMISSION && !rx.same_deme
        ks = rx.src_deme
        kd = rx.dst_deme
        nd = X[inf_idx[kd]]
        ns = X[inf_idx[ks]]
        (nd >= 1.0 && ns >= 1.0) || return -Inf

        ℓd = 0.0
        ℓs = 0.0
        var_s = 0.0
        n_pos_s = 0
        n_pos_d = 0
        @inbounds for j in 1:n_act
            lid = alllins[j]
            qd = clamp(Q[kd, lid], 0.0, 1.0)
            qs = clamp(Q[ks, lid], 0.0, 1.0)
            ℓd += qd
            ℓs += qs
            if qs > 0.0
                n_pos_s += 1
                var_s += qs * (1.0 - qs)
            end
            qd > 0.0 && (n_pos_d += 1)
        end

        if n_act == 1
            lid = alllins[1]
            qd = Q[kd, lid]
            qs = Q[ks, lid]
            ud = ((nd - 1.0) / nd) * qd + (1.0 / nd) * qs
            us = qs
            u_other = max(0.0, 1.0 - qd - qs)
            tot = ud + us + u_other
            tot > 0.0 || return -Inf
            inv_t = 1.0 / tot
            @inbounds for d in 1:m
                Q[d, lid] *= inv_t
            end
            Q[kd, lid] = ud * inv_t
            Q[ks, lid] = us * inv_t
            return log(tot)
        else
            nd_cap = floor(Int, nd + 1e-9)
            ns_cap = floor(Int, ns + 1e-9)
            (nd_cap >= 1 && ns_cap >= 1) || return -Inf

            # Exact O(n_act * cap) zero-allocation product-measure DP for m == 2 whenever
            # destination (L_d > nd_cap - 1) or source (L_s > ns_cap) capacity has non-negligible probability!
            # Enforces BOTH L_d <= nd_cap - 1 (so L_d+ <= nd_cap) AND L_s <= ns_cap,
            # matching brute-force 2^{n_act} enumeration to machine precision.
            cap_binds_tr = (nd_cap < n_act || ns_cap < n_act) &&
                !(_pb_tail_negligible(ns_cap - 1, ℓs, var_s, n_pos_s) &&
                  _pb_tail_negligible(nd_cap - 2, ℓd, var_s, n_pos_d))
            if m == 2 && cap_binds_tr && !isnothing(pb_pref) && !isnothing(pb_suf_cdf) && !isnothing(pb_suf_w2)
                (nd_cap + ns_cap >= n_act) || return -Inf
                cap_hi = min(n_act - 1, ns_cap)
                c_lo = max(0, n_act - nd_cap + 1)

                @inbounds for j in 1:n_act
                    pb_q[j] = clamp(Q[ks, alllins[j]], 0.0, 1.0)
                end
                @inbounds for c in 1:(cap_hi + 1)
                    pb_dp[c] = 0.0
                end
                @inbounds pb_dp[1] = 1.0
                @inbounds for j in 1:n_act
                    for c in 1:(cap_hi + 1)
                        pb_pref[c, j] = pb_dp[c]
                    end
                    q_j = pb_q[j]
                    omq = 1.0 - q_j
                    for c in (cap_hi + 1):-1:2
                        pb_dp[c] = pb_dp[c] * omq + pb_dp[c - 1] * q_j
                    end
                    pb_dp[1] *= omq
                end

                @inbounds for c in 1:(cap_hi + 1)
                    pb_tmp[c] = 0.0
                end
                @inbounds pb_tmp[1] = 1.0

                W_tot_ex = 0.0
                inv_nd = 1.0 / nd
                inv_ndns = 1.0 / (nd * ns)
                L_d = c_lo
                U_d = cap_hi
                L_s = max(0, c_lo - 1)
                U_s = min(cap_hi, ns_cap - 1)
                @inbounds for j in n_act:-1:1
                    acc_f = 0.0
                    acc_g = 0.0
                    acc_h = 0.0
                    for c in 0:cap_hi
                        pc = pb_tmp[c + 1]
                        acc_f += pc
                        acc_g += c * pc
                        acc_h += (c * c) * pc
                        pb_suf_cdf[c + 1] = acc_f
                        pb_dp[c + 1] = acc_g
                        pb_suf_w2[c + 1] = acc_h
                    end

                    qs = pb_q[j]
                    qd = 1.0 - qs
                    lid = alllins[j]

                    # Interval for j starting in kd (L_s = c in [L_d, U_d])
                    m0_d = 0.0; m1_d = 0.0; m2_d = 0.0
                    if L_d <= U_d
                        for a in 0:U_d
                            pa = pb_pref[a + 1, j]
                            pa == 0.0 && continue
                            b_hi = U_d - a
                            b_lo = L_d - a
                            df = pb_suf_cdf[b_hi + 1] - (b_lo > 0 ? pb_suf_cdf[b_lo] : 0.0)
                            dg = pb_dp[b_hi + 1] - (b_lo > 0 ? pb_dp[b_lo] : 0.0)
                            dh = pb_suf_w2[b_hi + 1] - (b_lo > 0 ? pb_suf_w2[b_lo] : 0.0)
                            m0_d += pa * df
                            m1_d += pa * (a * df + dg)
                            m2_d += pa * ((a * a) * df + (2.0 * a) * dg + dh)
                        end
                    end
                    # Interval for j starting in ks (L_s = c + 1, c in [L_s, U_s])
                    m0_s = 0.0; m1_s = 0.0; m2_s = 0.0
                    if L_s <= U_s
                        for a in 0:U_s
                            pa = pb_pref[a + 1, j]
                            pa == 0.0 && continue
                            b_hi = U_s - a
                            b_lo = L_s - a
                            df = pb_suf_cdf[b_hi + 1] - (b_lo > 0 ? pb_suf_cdf[b_lo] : 0.0)
                            dg = pb_dp[b_hi + 1] - (b_lo > 0 ? pb_dp[b_lo] : 0.0)
                            dh = pb_suf_w2[b_hi + 1] - (b_lo > 0 ? pb_suf_w2[b_lo] : 0.0)
                            m0_s += pa * df
                            m1_s += pa * (a * df + dg)
                            m2_s += pa * ((a * a) * df + (2.0 * a) * dg + dh)
                        end
                    end

                    new_d = max(0.0,
                        qd * (((nd - n_act) * m0_d + m1_d) * inv_nd + ((ns + 1.0) * m1_d - m2_d) * inv_ndns) +
                        qs * ((ns * m0_s - m1_s) * inv_ndns))
                    new_s = max(0.0,
                        qs * (((nd - n_act + 1.0) * m0_s + m1_s) * inv_nd + (ns * m1_s - m2_s) * inv_ndns))

                    s_col = new_d + new_s
                    if j == n_act
                        W_tot_ex = s_col
                        W_tot_ex > 0.0 || return -Inf
                    end
                    if s_col > 0.0
                        inv_c = 1.0 / s_col
                        Q[kd, lid] = new_d * inv_c
                        Q[ks, lid] = new_s * inv_c
                    end

                    omq = 1.0 - qs
                    for c in (cap_hi + 1):-1:2
                        pb_tmp[c] = pb_tmp[c] * omq + pb_tmp[c - 1] * qs
                    end
                    pb_tmp[1] *= omq
                end
                return log(W_tot_ex)
            elseif m >= 3 && cap_binds_tr
                return _rb_trinomial_jump_mge3!(Q, true, ks, kd, ns, nd, alllins, m)
            end

            # Exact O(n_act) unconstrained product-measure update (separating other-lineage swap
            # weight when j ∈ ks vs j ∉ ks so Q[ks, lid] is not inflated by missing 1/ns exclusion!)
            sum_qs2 = 0.0
            @inbounds for j in 1:n_act
                qs = Q[ks, alllins[j]]
                sum_qs2 += qs * qs
            end
            pairs_s = max(0.0, ℓs * ℓs - sum_qs2)
            w_off = max(0.0, (nd - ℓd) / nd)
            sum_swap = max(0.0, (ns * ℓs - pairs_s) / (nd * ns))
            W_tot = w_off + sum_swap
            W_tot > 0.0 || return -Inf

            inv_nd = 1.0 / nd
            inv_ndns = 1.0 / (nd * ns)
            @inbounds for j in 1:n_act
                lid = alllins[j]
                qd = Q[kd, lid]
                qs = Q[ks, lid]
                ℓs_other = max(0.0, ℓs - qs)
                pairs_other = max(0.0, ℓs_other * ℓs_other - (sum_qs2 - qs * qs))
                w_sw_j = qs * max(0.0, ns - ℓs_other) * inv_ndns
                ℓd_other = max(0.0, ℓd - qd)
                fac_d = max(0.0, (nd - 1.0 - ℓd_other) * inv_nd)
                fac_not_d = max(0.0, (nd - ℓd_other) * inv_nd)
                w_sw_not_s = max(0.0, (ns * ℓs_other - pairs_other) * inv_ndns)
                w_sw_in_s = max(0.0, ((ns - 1.0) * ℓs_other - pairs_other) * inv_ndns)

                new_d = qd * (fac_d + w_sw_not_s) + w_sw_j
                new_s = qs * (fac_not_d + w_sw_in_s)
                s_col = new_d + new_s
                for d in 1:m
                    if d != kd && d != ks
                        val = Q[d, lid] * (fac_not_d + w_sw_not_s)
                        Q[d, lid] = val
                        s_col += val
                    end
                end
                if s_col > 0.0
                    inv_c = 1.0 / s_col
                    Q[kd, lid] = new_d * inv_c
                    Q[ks, lid] = new_s * inv_c
                    for d in 1:m
                        if d != kd && d != ks
                            Q[d, lid] *= inv_c
                        end
                    end
                end
            end
            return log(W_tot)
        end

    elseif rx.role == ROLE_MIGRATION
        ks = rx.src_deme
        kd = rx.dst_deme
        ns = X[inf_idx[ks]]
        nd = X[inf_idx[kd]]
        nd >= 1.0 || return -Inf

        ℓs = 0.0
        ℓd = 0.0
        var_s = 0.0
        n_pos_s = 0
        n_pos_d = 0
        @inbounds for j in 1:n_act
            lid = alllins[j]
            qs = clamp(Q[ks, lid], 0.0, 1.0)
            qd = clamp(Q[kd, lid], 0.0, 1.0)
            ℓs += qs
            ℓd += qd
            if qs > 0.0
                n_pos_s += 1
                var_s += qs * (1.0 - qs)
            end
            qd > 0.0 && (n_pos_d += 1)
        end

        if n_act == 1
            lid = alllins[1]
            qs = Q[ks, lid]
            qd = Q[kd, lid]
            us = (ns >= 1.0 ? 1.0 : 0.0) * qs
            ud = (1.0 / nd) * qs + ((nd - 1.0) / nd) * qd
            u_other = max(0.0, 1.0 - qs - qd)
            tot = us + ud + u_other
            tot > 0.0 || return -Inf
            inv_t = 1.0 / tot
            @inbounds for d in 1:m
                Q[d, lid] *= inv_t
            end
            Q[ks, lid] = us * inv_t
            Q[kd, lid] = ud * inv_t
            return log(tot)
        else
            ns_cap = floor(Int, ns + 1e-9)
            nd_cap = floor(Int, nd + 1e-9)
            (ns_cap >= 0 && nd_cap >= 1) || return -Inf

            # Exact O(n_act * cap) zero-allocation marginal projection for m == 2 whenever
            # either source (L_s > ns_cap) or destination (L_d > nd_cap - 1) capacity has non-negligible probability!
            # Enforces BOTH upper source bound L_s <= ns_cap AND lower bound L_s >= n_act - nd_cap
            # (equivalently L_d <= nd_cap), producing exact scalar W_tot AND exact posterior columns Q[:, lid].
            cap_binds_mig = (ns_cap < n_act || nd_cap < n_act) &&
                !(_pb_tail_negligible(ns_cap - 1, ℓs, var_s, n_pos_s) &&
                  _pb_tail_negligible(nd_cap - 2, ℓd, var_s, n_pos_d))
            if m == 2 && cap_binds_mig && !isnothing(pb_pref) && !isnothing(pb_suf_cdf)
                ns_cap + nd_cap >= n_act || return -Inf
                cap_hi = min(n_act - 1, ns_cap + 1)
                c_lo_off = max(0, n_act - nd_cap + 1)
                c_lo_sw = max(0, n_act - nd_cap)

                @inbounds for j in 1:n_act
                    pb_q[j] = clamp(Q[ks, alllins[j]], 0.0, 1.0)
                end
                # Forward prefix DP: pb_pref[a+1, j] = P(L_{s, 1:(j-1)} = a) for a in 0:cap_hi
                @inbounds for c in 1:(cap_hi + 1)
                    pb_dp[c] = 0.0
                end
                @inbounds pb_dp[1] = 1.0
                @inbounds for j in 1:n_act
                    for c in 1:(cap_hi + 1)
                        pb_pref[c, j] = pb_dp[c]
                    end
                    q_j = pb_q[j]
                    omq = 1.0 - q_j
                    for c in (cap_hi + 1):-1:2
                        pb_dp[c] = pb_dp[c] * omq + pb_dp[c - 1] * q_j
                    end
                    pb_dp[1] *= omq
                end

                # Backward suffix DP in pb_tmp[1:(cap_hi+1)]; reuse pb_dp as weighted suffix CDF pb_suf_wcdf
                @inbounds for c in 1:(cap_hi + 1)
                    pb_tmp[c] = 0.0
                end
                @inbounds pb_tmp[1] = 1.0

                W_tot_ex = 0.0
                @inbounds for j in n_act:-1:1
                    acc_f = 0.0
                    acc_g = 0.0
                    for c in 0:cap_hi
                        pc = pb_tmp[c + 1]
                        acc_f += pc
                        acc_g += c * pc
                        pb_suf_cdf[c + 1] = acc_f
                        pb_dp[c + 1] = acc_g
                    end

                    qs = pb_q[j]
                    qd = 1.0 - qs
                    lid = alllins[j]

                    # Helper to evaluate (sum_{c=L}^U P(L_{s,-j}=c), sum_{c=L}^U c*P(L_{s,-j}=c))
                    # 1) j stays in ks via off-tree migration: c in [max(0, c_lo_off - 1), min(cap_hi, ns_cap - 1)]
                    L1 = max(0, c_lo_off - 1)
                    U1 = min(cap_hi, ns_cap - 1)
                    p_os = 0.0; e_os = 0.0
                    if L1 <= U1
                        for a in 0:U1
                            pa = pb_pref[a + 1, j]
                            pa == 0.0 && continue
                            b_hi = U1 - a
                            b_lo = L1 - a
                            df = pb_suf_cdf[b_hi + 1] - (b_lo > 0 ? pb_suf_cdf[b_lo] : 0.0)
                            dg = pb_dp[b_hi + 1] - (b_lo > 0 ? pb_dp[b_lo] : 0.0)
                            p_os += pa * df
                            e_os += pa * (a * df + dg)
                        end
                    end
                    # 2) j stays in ks while another lineage k != j migrates: c in [max(1, c_lo_sw), min(cap_hi, ns_cap)]
                    L2 = max(1, c_lo_sw)
                    U2 = min(cap_hi, ns_cap)
                    e_sws = 0.0
                    if L2 <= U2 && ns_cap >= 1
                        for a in 0:U2
                            pa = pb_pref[a + 1, j]
                            pa == 0.0 && continue
                            b_hi = U2 - a
                            b_lo = L2 - a
                            df = pb_suf_cdf[b_hi + 1] - (b_lo > 0 ? pb_suf_cdf[b_lo] : 0.0)
                            dg = pb_dp[b_hi + 1] - (b_lo > 0 ? pb_dp[b_lo] : 0.0)
                            e_sws += pa * (a * df + dg)
                        end
                    end
                    new_s = ns_cap == 0 ? 0.0 : max(0.0, qs * (((nd - n_act + 1.0) * p_os + e_os) + e_sws) / nd)

                    # 3) j itself migrates to kd: c in [c_lo_sw, min(cap_hi, ns_cap)]
                    L3 = c_lo_sw
                    U3 = min(cap_hi, ns_cap)
                    p_self = 0.0
                    if L3 <= U3
                        for a in 0:U3
                            pa = pb_pref[a + 1, j]
                            pa == 0.0 && continue
                            b_hi = U3 - a
                            b_lo = L3 - a
                            p_self += pa * (pb_suf_cdf[b_hi + 1] - (b_lo > 0 ? pb_suf_cdf[b_lo] : 0.0))
                        end
                    end
                    # 4) j stays in kd via off-tree migration: c in [c_lo_off, min(cap_hi, ns_cap)]
                    L4 = c_lo_off
                    U4 = min(cap_hi, ns_cap)
                    p_od = 0.0; e_od = 0.0
                    if L4 <= U4
                        for a in 0:U4
                            pa = pb_pref[a + 1, j]
                            pa == 0.0 && continue
                            b_hi = U4 - a
                            b_lo = L4 - a
                            df = pb_suf_cdf[b_hi + 1] - (b_lo > 0 ? pb_suf_cdf[b_lo] : 0.0)
                            dg = pb_dp[b_hi + 1] - (b_lo > 0 ? pb_dp[b_lo] : 0.0)
                            p_od += pa * df
                            e_od += pa * (a * df + dg)
                        end
                    end
                    # 5) j stays in kd while another lineage k != j migrates: c in [max(1, c_lo_sw + 1), min(cap_hi, ns_cap + 1)]
                    L5 = max(1, c_lo_sw + 1)
                    U5 = min(cap_hi, ns_cap + 1)
                    e_swd = 0.0
                    if L5 <= U5
                        for a in 0:U5
                            pa = pb_pref[a + 1, j]
                            pa == 0.0 && continue
                            b_hi = U5 - a
                            b_lo = L5 - a
                            df = pb_suf_cdf[b_hi + 1] - (b_lo > 0 ? pb_suf_cdf[b_lo] : 0.0)
                            dg = pb_dp[b_hi + 1] - (b_lo > 0 ? pb_dp[b_lo] : 0.0)
                            e_swd += pa * (a * df + dg)
                        end
                    end
                    new_d = max(0.0, (qs * p_self + qd * ((nd - n_act) * p_od + e_od + e_swd)) / nd)

                    s_col = new_s + new_d
                    if j == n_act
                        W_tot_ex = s_col
                        W_tot_ex > 0.0 || return -Inf
                    end
                    if s_col > 0.0
                        inv_c = 1.0 / s_col
                        Q[ks, lid] = new_s * inv_c
                        Q[kd, lid] = new_d * inv_c
                    end

                    # Fold lineage j into suffix PMF pb_tmp
                    omq = 1.0 - qs
                    for c in (cap_hi + 1):-1:2
                        pb_tmp[c] = pb_tmp[c] * omq + pb_tmp[c - 1] * qs
                    end
                    pb_tmp[1] *= omq
                end
                return W_tot_ex > 0.0 ? log(W_tot_ex) : -Inf
            elseif m >= 3 && cap_binds_mig
                return _rb_trinomial_jump_mge3!(Q, false, ks, kd, ns, nd, alllins, m)
            end

            use_cap_dp = (ns_cap < n_act) && !_pb_tail_negligible(ns_cap - 1, ℓs, var_s, n_pos_s)
            p_off_feas = 1.0
            e_ls_feas = ℓs
            sum_swap = 0.0
            use_ps_mig = false

            if !use_cap_dp
                w_off = max(0.0, (nd - ℓd) / nd)
                sum_swap = ℓs / nd
            elseif ns_cap == 0
                @inbounds for j in 1:n_act
                    pb_q[j] = clamp(Q[ks, alllins[j]], 0.0, 1.0)
                end
                # Prefix/suffix products of (1 - q_j) for exact leave-one-out P(L_{s,-j} == 0)
                # Store prefix product in pb_dp[j], then fold suffix in-place into pb_pref[1, j]
                pref_prod = 1.0
                @inbounds for j in 1:n_act
                    pb_dp[j] = pref_prod
                    pref_prod *= (1.0 - pb_q[j])
                end
                p_off_feas = pref_prod
                e_ls_feas = 0.0
                suf_prod = 1.0
                use_ps_mig = !isnothing(pb_pref)
                @inbounds for j in n_act:-1:1
                    p_le_c = pb_dp[j] * suf_prod
                    if use_ps_mig
                        pb_pref[1, j] = p_le_c
                        pb_pref[2, j] = 0.0
                    end
                    sum_swap += (pb_q[j] / nd) * p_le_c
                    suf_prod *= (1.0 - pb_q[j])
                end
                w_off = if m == 2
                    max(0.0, (nd - n_act) / nd) * p_off_feas
                else
                    p_off_feas * max(0.0, (nd - ℓd) / nd)
                end
            else
                @inbounds for j in 1:n_act
                    pb_q[j] = clamp(Q[ks, alllins[j]], 0.0, 1.0)
                end
                @inbounds for c in 1:(ns_cap + 1)
                    pb_dp[c] = 0.0
                end
                @inbounds pb_dp[1] = 1.0
                use_ps_mig = !isnothing(pb_pref) && !isnothing(pb_suf_cdf)
                @inbounds for j in 1:n_act
                    if use_ps_mig
                        for c in 1:(ns_cap + 1)
                            pb_pref[c, j] = pb_dp[c]
                        end
                    end
                    q_j = pb_q[j]
                    omq = 1.0 - q_j
                    for c in (ns_cap + 1):-1:2
                        pb_dp[c] = pb_dp[c] * omq + pb_dp[c - 1] * q_j
                    end
                    pb_dp[1] *= omq
                end
                p_off_feas = 0.0
                e_ls_feas = 0.0
                @inbounds for c in 0:ns_cap
                    pc = pb_dp[c + 1]
                    p_off_feas += pc
                    e_ls_feas += c * pc
                end
                if use_ps_mig
                    @inbounds for c in 1:(ns_cap + 1)
                        pb_tmp[c] = 0.0
                    end
                    @inbounds pb_tmp[1] = 1.0
                    @inbounds for j in n_act:-1:1
                        acc_s = 0.0
                        for c in 1:(ns_cap + 1)
                            acc_s += pb_tmp[c]
                            pb_suf_cdf[c] = acc_s
                        end
                        s_le_cm1 = 0.0
                        s_le_c = 0.0
                        for a in 0:(ns_cap - 1)
                            pa = pb_pref[a + 1, j]
                            s_le_cm1 += pa * pb_suf_cdf[ns_cap - a]
                            s_le_c += pa * pb_suf_cdf[ns_cap + 1 - a]
                        end
                        s_le_c += pb_pref[ns_cap + 1, j] * pb_suf_cdf[1]
                        p_le_c = max(0.0, s_le_c)
                        p_le_cm1 = max(0.0, s_le_cm1)
                        # Column j of pb_pref is no longer needed in the backward pass; reuse rows 1-2
                        pb_pref[1, j] = p_le_c
                        pb_pref[2, j] = p_le_cm1
                        sum_swap += (pb_q[j] / nd) * p_le_c
                        q_j = pb_q[j]
                        omq = 1.0 - q_j
                        for c in (ns_cap + 1):-1:2
                            pb_tmp[c] = pb_tmp[c] * omq + pb_tmp[c - 1] * q_j
                        end
                        pb_tmp[1] *= omq
                    end
                else
                    sum_swap = (ℓs / nd) * p_off_feas
                end
                w_off = if m == 2
                    max(0.0, ((nd - n_act) * p_off_feas + e_ls_feas) / nd)
                else
                    p_off_feas * max(0.0, (nd - ℓd) / nd)
                end
            end

            W_tot = w_off + sum_swap
            W_tot > 0.0 || return -Inf

            @inbounds for j in 1:n_act
                lid = alllins[j]
                qs = Q[ks, lid]
                qd = Q[kd, lid]
                ℓd_other = max(0.0, ℓd - qd)
                p_not_s = use_cap_dp ? (use_ps_mig ? pb_pref[1, j] : p_off_feas) : 1.0
                p_s_stay = use_cap_dp ? (use_ps_mig ? pb_pref[2, j] : (ns_cap == 0 ? 0.0 : p_off_feas)) : 1.0

                w_sw_j = (qs / nd) * p_not_s
                w_other_sw = max(0.0, sum_swap - w_sw_j)
                stay_sw_fac = if !use_cap_dp
                    1.0
                elseif ns_cap == 0
                    0.0
                else
                    p_not_s > 1e-15 ? min(1.0, p_s_stay / p_not_s) : 0.0
                end

                fac_d_off = max(0.0, (nd - 1.0 - ℓd_other) / nd)
                fac_notd_off = max(0.0, (nd - ℓd_other) / nd)

                new_s = ns_cap == 0 ? 0.0 : qs * (p_s_stay * fac_notd_off + w_other_sw * stay_sw_fac)
                new_d = qd * (p_not_s * fac_d_off + w_other_sw) + w_sw_j
                s_col = new_s + new_d
                for d in 1:m
                    if d != ks && d != kd
                        val = Q[d, lid] * (p_not_s * fac_notd_off + w_other_sw)
                        Q[d, lid] = val
                        s_col += val
                    end
                end
                if s_col > 0.0
                    inv_c = 1.0 / s_col
                    Q[ks, lid] = new_s * inv_c
                    Q[kd, lid] = new_d * inv_c
                    for d in 1:m
                        if d != ks && d != kd
                            Q[d, lid] *= inv_c
                        end
                    end
                end
            end
            return log(W_tot)
        end
    end
    return 0.0
end

function _rb_cle_lineage_step!(
    Q::AbstractMatrix{Float64},
    A_buf::Matrix{Float64},
    u_buf::Vector{Float64},
    model::StochasticPhyloModel,
    X::AbstractVector{Float64},
    a_vec::Vector{Float64},
    pvec::AbstractVector{Float64},
    alllins::Vector{Int},
    h::Float64;
    sum_q_buf::Union{Nothing, Vector{Float64}}=nothing,
    sum_q2_buf::Union{Nothing, Vector{Float64}}=nothing,
    ell_out::Union{Nothing, Vector{Float64}}=nothing,
    pade_bufs::Union{Nothing, NTuple{8, Matrix{Float64}}}=nothing,
)::Float64
    m = model.n_demes
    inf_idx = model.infected_idx
    n_act = length(alllins)
    ll = 0.0

    @inbounds for k in 1:m
        ψk = model.ψ_param_idx[k] > 0 ? pvec[model.ψ_param_idx[k]] : 0.0
        χk = model.χ_param_idx[k] > 0 ? pvec[model.χ_param_idx[k]] : 0.0
        ll -= h * (ψk + χk) * max(0.0, X[inf_idx[k]])
    end

    if n_act == 0
        !isnothing(ell_out) && fill!(ell_out, 0.0)
        return ll
    end

    if m == 1
        nk = X[inf_idx[1]]
        nk >= n_act - 1e-6 || return -Inf
        !isnothing(ell_out) && (@inbounds ell_out[1] = Float64(n_act))
        if n_act >= 2
            @inbounds for (r_i, rx) in enumerate(model.reactions)
                if rx.role == ROLE_TRANSMISSION && rx.same_deme
                    ll -= h * a_vec[r_i] * (n_act * (n_act - 1.0)) / (nk * (nk + 1.0))
                end
            end
        end
        return ll
    end

    # Use pre-swept sum_q_buf / sum_q2_buf when provided; otherwise compute in one fused pass
    have_pre = !isnothing(sum_q_buf) && !isnothing(sum_q2_buf)
    if have_pre
        @inbounds for k in 1:m
            if X[inf_idx[k]] < sum_q_buf[k] - 0.5
                return -Inf
            end
        end
    else
        @inbounds for k in 1:m
            ℓk = 0.0
            for j in 1:n_act
                ℓk += Q[k, alllins[j]]
            end
            if X[inf_idx[k]] < ℓk - 0.5
                return -Inf
            end
        end
    end

    fill!(A_buf, 0.0)
    @inbounds for (r_i, rx) in enumerate(model.reactions)
        ar = a_vec[r_i]
        ar > 0.0 || continue
        if rx.role == ROLE_TRANSMISSION && !rx.same_deme
            ks = rx.src_deme
            kd = rx.dst_deme
            nd = max(1.0, X[inf_idx[kd]] + 1.0)
            ns = max(1.0, X[inf_idx[ks]])
            if have_pre
                sq = sum_q_buf[ks]; sq2 = sum_q2_buf[ks]
                pairs_s = max(0.0, sq * sq - sq2)
            else
                sq = 0.0; sq2 = 0.0
                for j in 1:n_act
                    qs = Q[ks, alllins[j]]
                    sq += qs; sq2 += qs * qs
                end
                pairs_s = max(0.0, sq * sq - sq2)
            end
            # Exact marginal non-coalescence operator: throttling A[kd, ks] by α_eff = 1 - pairs_s/(ℓ_s * n_s)
            # AND penalizing A[ks, ks] by -rate_d * (1 - α_eff) preserves the exact marginal (E, I) balance
            # (with eigenvector (1, 1) and zero artificial q_I inflation), while adding back +h*ar*pairs_s/(nd*ns)
            # prevents double-counting the pairwise non-coalescence hazard across both members of each pair.
            α_eff = sq > 1e-12 ? max(0.0, 1.0 - pairs_s / (sq * ns)) : 1.0
            rate_d = ar / nd
            A_buf[kd, kd] -= rate_d
            A_buf[kd, ks] += rate_d * α_eff
            A_buf[ks, ks] -= rate_d * (1.0 - α_eff)
            ll += h * ar * pairs_s / (nd * ns)
        elseif rx.role == ROLE_TRANSMISSION && rx.same_deme
            ks = rx.src_deme
            ns = max(1.0, X[inf_idx[ks]])
            if have_pre
                sq = sum_q_buf[ks]; sq2 = sum_q2_buf[ks]
                pairs_s = max(0.0, sq * sq - sq2)
            else
                sum_qs = 0.0; sum_qs2 = 0.0
                for j in 1:n_act
                    qs = Q[ks, alllins[j]]
                    sum_qs += qs; sum_qs2 += qs * qs
                end
                pairs_s = max(0.0, sum_qs * sum_qs - sum_qs2)
            end
            ll -= h * ar * pairs_s / (ns * (ns + 1.0))
        elseif rx.role == ROLE_MIGRATION
            ks = rx.src_deme
            kd = rx.dst_deme
            nd = max(1.0, X[inf_idx[kd]] + 1.0)
            rate_d = ar / nd
            A_buf[kd, ks] += rate_d
            A_buf[kd, kd] -= rate_d
        end
    end

    if m == 2
        a11 = h * A_buf[1, 1]
        a12 = h * A_buf[1, 2]
        a21 = h * A_buf[2, 1]
        a22 = h * A_buf[2, 2]
        tr = 0.5 * (a11 + a22)
        d11 = a11 - tr
        d22 = a22 - tr
        disc = d11 * d11 + a12 * a21
        etr = exp(tr)
        if disc > 1e-18
            s = sqrt(disc)
            ch = cosh(s)
            sh_s = sinh(s) / s
            p11 = etr * (ch + sh_s * d11)
            p12 = etr * (sh_s * a12)
            p21 = etr * (sh_s * a21)
            p22 = etr * (ch + sh_s * d22)
        elseif disc < -1e-18
            s = sqrt(-disc)
            cs = cos(s)
            sn_s = sin(s) / s
            p11 = etr * (cs + sn_s * d11)
            p12 = etr * (sn_s * a12)
            p21 = etr * (sn_s * a21)
            p22 = etr * (cs + sn_s * d22)
        else
            p11 = etr * (1.0 + d11)
            p12 = etr * a12
            p21 = etr * a21
            p22 = etr * (1.0 + d22)
        end
        e1 = 0.0
        e2 = 0.0
        @inbounds for j in 1:n_act
            lid = alllins[j]
            q1 = Q[1, lid]
            q2 = Q[2, lid]
            v1 = max(0.0, p11 * q1 + p12 * q2)
            v2 = max(0.0, p21 * q1 + p22 * q2)
            s_col = v1 + v2
            s_col > 0.0 || return -Inf
            ll += log(s_col)
            inv_s = 1.0 / s_col
            nq1 = v1 * inv_s
            nq2 = v2 * inv_s
            Q[1, lid] = nq1
            Q[2, lid] = nq2
            e1 += nq1
            e2 += nq2
        end
        if !isnothing(ell_out)
            @inbounds ell_out[1] = e1
            @inbounds ell_out[2] = e2
        end
    else
        P_step = if !isnothing(pade_bufs) && size(pade_bufs[1], 1) == m
            _exp_pade6_inplace!(pade_bufs[1], A_buf, h, pade_bufs[2], pade_bufs[3],
                                pade_bufs[4], pade_bufs[5], pade_bufs[6], pade_bufs[7], pade_bufs[8])
        else
            exp(h * A_buf)
        end
        !isnothing(ell_out) && fill!(ell_out, 0.0)
        @inbounds for j in 1:n_act
            lid = alllins[j]
            s_col = 0.0
            for d in 1:m
                acc = 0.0
                for d2 in 1:m
                    acc += P_step[d, d2] * Q[d2, lid]
                end
                val = max(0.0, acc)
                u_buf[d] = val
                s_col += val
            end
            s_col > 0.0 || return -Inf
            ll += log(s_col)
            inv_s = 1.0 / s_col
            if !isnothing(ell_out)
                for d in 1:m
                    nq = u_buf[d] * inv_s
                    Q[d, lid] = nq
                    ell_out[d] += nq
                end
            else
                for d in 1:m
                    Q[d, lid] = u_buf[d] * inv_s
                end
            end
        end
    end

    return ll
end

# ---------------------------------------------------------------------------
# Main Catalyst Marginal-Lineage Guided Particle Filter (`run_rb_pf`)
# ---------------------------------------------------------------------------

function _collect_extra_epoch_times(
    skyline::Union{Nothing, SkylineSchedule},
    rho_pulses::Union{Nothing, Vector{RhoSamplePulse}},
    case_data::Union{Nothing, CaseCountData},
)::Vector{Float64}
    times = Float64[]
    if !isnothing(skyline)
        append!(times, skyline.change_times)
    end
    if !isnothing(rho_pulses)
        for rp in rho_pulses
            push!(times, rp.time)
        end
    end
    if !isnothing(case_data)
        append!(times, case_data.t_edges)
    end
    return times
end

@inline function _rho_for_deme(rp::RhoSamplePulse, k::Int)::Float64
    return length(rp.rho) == 1 ? rp.rho[1] : rp.rho[k]
end

"""
    run_rb_pf(model::StochasticPhyloModel, tree::MGPTree, u0, params;
              Np=128, mode=:hybrid, lineage_mode=:marginal, hybrid_threshold=25.0,
              twist_strength=0.0, dt_max=0.1, n_cle_substeps=0, resample_threshold=0.5,
              sort_resample=false, parallel=false, skyline=nothing,
              rho_pulses=nothing, case_data=nothing, sc_guide=nothing,
              workspace=nothing, noise=nothing, rng=Random.default_rng()) -> PFResult

Run the forward-in-time stochastic phylodynamic particle filter on `tree` under compiled
`model`. Supports `:exact_jump`, `:cle`, and `:hybrid` (exact discrete Gillespie jumps
below `hybrid_threshold`, Esscher-tilted Chemical Langevin diffusion above), optional
Volz (2012) structured-coalescent bridge guiding (`sc_guide::SCBridgeGuide`),
piecewise-constant `skyline`, contemporaneous `rho_pulses`, epidemiological `case_data`,
correlated noise (`noise::PFNoise`), and multi-threaded particle chunks (`parallel=true`).

For multi-deme models (`model.n_demes > 1`), `lineage_mode` selects lineage-state tracking:
- `:marginal` (default): Rao–Blackwellizes each active lineage's deme distribution as an
  independent marginal column in `Q` (Boyen–Koller assumed-density marginalization with
  exact Poisson-binomial capacity conditioning) for lower particle variance; strictly exact
  for `n_demes == 1` or `ℓ ≤ 1`, with small finite-`N` correlation bias when `n_demes > 1`
  and `ℓ > 1`.
- `:discrete` (requires `mode = :exact_jump`): samples exact discrete one-hot deme
  assignments per lineage (King–Lin–Ionides MGP particle filter) with zero factorization
  across concurrent lineages, yielding a strictly unbiased likelihood estimator for all
  `n_demes ≥ 1` and `ℓ ≥ 1`.
"""
function run_rb_pf(
    model::StochasticPhyloModel,
    tree::MGPTree,
    u0,
    params=nothing;
    Np::Int=256,
    mode::Symbol=:hybrid,
    lineage_mode::Symbol=(mode === :hybrid ? :adaptive : :marginal),
    guide_mode::Symbol=:backward,
    rare_deme_threshold::Int=4,
    discrete_guide_strength::Float64=1.0,
    warn_bk::Bool=true,
    hybrid_threshold::Float64=25.0,
    twist_strength::Float64=0.0,
    dt_max::Float64=0.1,
    n_cle_substeps::Int=0,
    resample_threshold::Float64=0.5,
    resample_events::Union{Nothing, BitVector}=nothing,
    sort_resample::Bool=false,
    sort_mode::Symbol=:hilbert,
    sort_scale::Symbol=:minmax,
    parallel::Bool=false,
    record_ess::Bool=true,
    skyline::Union{Nothing, SkylineSchedule}=nothing,
    rho_pulses::Union{Nothing, Vector{RhoSamplePulse}}=nothing,
    case_data::Union{Nothing, CaseCountData}=nothing,
    _tree_prepared::Bool=false,
    allow_extra_substeps::Bool=false,
    noise::Union{Nothing, PFNoise}=nothing,
    workspace::Union{Nothing, RBParticleFilterWorkspace}=nothing,
    doob_guide::Union{Nothing, DoobGuide}=nothing,
    lineage_guide::Union{Nothing, FSMarkovGuide}=nothing,
    sc_guide::Union{Nothing, SCBridgeGuide}=nothing,
    ssa_crn::Union{Nothing, ExactJumpCRNNoise}=nothing,
    rng::AbstractRNG=Random.default_rng(),
    _event_seeds::Union{Nothing, Vector{UInt64}}=nothing,
    _restore_snap::Union{Nothing, PFEventSnapshot}=nothing,
    _save_ckpt::Union{Nothing, PFPrefixCheckpoint}=nothing,
)
    lineage_mode in (:marginal, :discrete, :adaptive) ||
        throw(ArgumentError("lineage_mode must be :marginal, :discrete, or :adaptive, got :$lineage_mode"))
    guide_mode in (:backward, :causal) ||
        throw(ArgumentError("guide_mode must be :backward or :causal, got :$guide_mode"))
    if lineage_mode === :discrete && mode !== :exact_jump
        throw(ArgumentError("lineage_mode = :discrete requires mode = :exact_jump (got mode = :$mode)"))
    end
    if lineage_mode === :adaptive && mode === :cle
        throw(ArgumentError("lineage_mode = :adaptive requires mode = :exact_jump or :hybrid (got mode = :cle)"))
    end
    t_start = time_ns()
    pvec = if isnothing(params)
        isnothing(skyline) && throw(ArgumentError("Either `params` or `skyline` must be provided to run_rb_pf"))
        skyline.epoch_params[1]
    elseif params isa Vector{Float64}
        params
    else
        pack_params(model, params)
    end
    u0_f = u0 isa Vector{Float64} ? u0 : (u0 isa AbstractVector ? Float64.(u0) : pack_state(model, u0))

    if !isnothing(rho_pulses)
        for rp in rho_pulses
            (length(rp.rho) == 1 || length(rp.rho) == model.n_demes) ||
                throw(DimensionMismatch("RhoSamplePulse rho length ($(length(rp.rho))) must be 1 or model.n_demes ($(model.n_demes))"))
            (tree.t0 - 1e-9 <= rp.time <= tree.tf + 1e-9) ||
                throw(ArgumentError("RhoSamplePulse time ($(rp.time)) lies outside tree span [$(tree.t0), $(tree.tf)]"))
        end
    end
    if !isnothing(case_data)
        (case_data.t_edges[1] >= tree.t0 - 1e-9 && case_data.t_edges[end] <= tree.tf + 1e-9) ||
            throw(ArgumentError("CaseCountData span [$(case_data.t_edges[1]), $(case_data.t_edges[end])] must lie within tree span [$(tree.t0), $(tree.tf)]"))
    end

    tree_eff = if _tree_prepared
        tree
    else
        extra_times = _collect_extra_epoch_times(skyline, rho_pulses, case_data)
        isempty(extra_times) ? tree : inject_epoch_events(tree, extra_times)
    end

    ws = isnothing(workspace) ? RBParticleFilterWorkspace(model, tree_eff, Np) : workspace
    ws.Np >= Np || throw(DimensionMismatch("Workspace Np=$(ws.Np) < requested Np=$Np"))
    ws.n_sp == model.n_species || throw(DimensionMismatch("Workspace n_sp=$(ws.n_sp) != model.n_species=$(model.n_species)"))
    ws.m == model.n_demes || throw(DimensionMismatch("Workspace m=$(ws.m) != model.n_demes=$(model.n_demes)"))
    ws.max_slots >= tree_eff.max_slots || throw(DimensionMismatch("Workspace max_slots=$(ws.max_slots) < tree.max_slots=$(tree_eff.max_slots)"))
    ws.n_ev >= length(tree_eff.events) || throw(DimensionMismatch("Workspace n_ev=$(ws.n_ev) < length(tree.events)=$(length(tree_eff.events))"))
    ws.n_rxns == length(model.reactions) || throw(DimensionMismatch("Workspace n_rxns=$(ws.n_rxns) != length(model.reactions)=$(length(model.reactions))"))
    length(u0_f) == model.n_species || throw(DimensionMismatch("length(u0)=$(length(u0_f)) != model.n_species=$(model.n_species)"))
    if !isnothing(resample_events)
        length(resample_events) == length(tree_eff.events) ||
            throw(DimensionMismatch("length(resample_events)=$(length(resample_events)) != length(tree.events)=$(length(tree_eff.events))"))
    end
    if !isnothing(noise)
        noise.Np >= Np || throw(DimensionMismatch("PFNoise Np=$(noise.Np) < requested Np=$Np"))
        noise.n_events >= length(tree_eff.events) || throw(DimensionMismatch("PFNoise n_events=$(noise.n_events) < length(tree.events)=$(length(tree_eff.events))"))
        noise.n_rxns >= length(model.reactions) || throw(DimensionMismatch("PFNoise n_rxns=$(noise.n_rxns) < length(model.reactions)=$(length(model.reactions))"))
        noise.n_substeps >= 1 || throw(DimensionMismatch("PFNoise n_substeps=$(noise.n_substeps) < 1"))
    end
    if !isnothing(ssa_crn)
        ssa_crn.Np >= Np || throw(DimensionMismatch("ExactJumpCRNNoise Np=$(ssa_crn.Np) < requested Np=$Np"))
        ssa_crn.n_events >= length(tree_eff.events) || throw(DimensionMismatch("ExactJumpCRNNoise n_events=$(ssa_crn.n_events) < length(tree.events)=$(length(tree_eff.events))"))
        ssa_crn.n_rxns >= length(model.reactions) || throw(DimensionMismatch("ExactJumpCRNNoise n_rxns=$(ssa_crn.n_rxns) < length(model.reactions)=$(length(model.reactions))"))
    end

    need_dg = (twist_strength > 0.0) || (sort_resample && sort_scale === :xref)
    dg = if need_dg
        isnothing(doob_guide) ? build_doob_guide!(ws.doob_guide, model, u0_f, pvec, tree_eff.t0, tree_eff.tf; skyline=skyline) : doob_guide
    else
        nothing
    end
    lg = if !isnothing(sc_guide)
        sc_guide
    elseif model.n_demes > 1
        pvec_lg = isnothing(skyline) ? pvec : skyline.epoch_params[1]
        if isnothing(lineage_guide)
            if size(ws.lg_probs_buf, 2) < tree_eff.n_lineages
                ws.lg_probs_buf = zeros(Float64, model.n_demes, tree_eff.n_lineages)
            end
            _ensure_fsmarkov_guide_shape!(ws.lineage_guide, tree_eff)
            if guide_mode === :causal
                update_model_causal_guide!(ws.lineage_guide, model, tree_eff, pvec_lg)
            else
                update_model_fsmarkov_guide!(ws.lineage_guide, ws.lg_probs_buf, model, tree_eff, pvec_lg)
            end
        else
            lineage_guide
        end
    else
        nothing
    end

    if !isnothing(sc_guide)
        sc_guide.n_ev == length(tree_eff.events) ||
            throw(DimensionMismatch("SCBridgeGuide n_ev=$(sc_guide.n_ev) != length(tree.events)=$(length(tree_eff.events))"))
    end

    return _run_rb_pf_core(
        model, tree_eff, u0_f, pvec, ws, dg, lg, sc_guide, noise, rng,
        Np, mode, hybrid_threshold, twist_strength, dt_max,
        n_cle_substeps, resample_threshold, resample_events,
        sort_resample, sort_mode, sort_scale, parallel, record_ess,
        skyline, rho_pulses, case_data, allow_extra_substeps, t_start,
        ssa_crn, _event_seeds, _restore_snap, _save_ckpt, lineage_mode, warn_bk,
        rare_deme_threshold, discrete_guide_strength,
    )
end

function _propagate_particle_chunk!(
    p_lo::Int,
    p_hi::Int,
    ev_i::Int,
    ev::MGPEvent,
    is_last_ev::Bool,
    model::StochasticPhyloModel,
    pvec_src::PV,
    X_arr::Matrix{Float64},
    Q_arr::Array{Float64, 3},
    logw::Vector{Float64},
    log_psi::Vector{Float64},
    was_cle::Vector{Bool},
    flux_arr::Vector{Float64},
    rho_sampled_k::Matrix{Float64},
    tr_rx_indices::Vector{Int},
    uninf_idx::Int,
    dg::DG,
    lg::LG,
    mg::MG,
    noise::NZ,
    has_z_branch::Bool,
    sc::_RBParticleScratch,
    rng::RNG,
    particle_rngs::PR,
    mode::Symbol,
    hybrid_threshold::Float64,
    twist_strength::Float64,
    dt_max::Float64,
    n_cle_substeps::Int,
    rho_pulses::RP,
    rho_idx::Int,
    rho_is_last::Bool,
    rho_end_idx::Int,
    case_data::CD,
    in_case::Bool,
    case_bin_end::Int,
    allow_extra_substeps::Bool,
    ssa_crn::CRN=nothing,
    lineage_mode::Symbol=:marginal,
    rare_deme_threshold::Int=4,
    discrete_guide_strength::Float64=1.0,
) where {PV<:Union{Vector{Float64}, Matrix{Float64}}, DG, LG, MG, NZ, RP, CD, PR, RNG<:AbstractRNG, CRN}
    n_sp = model.n_species
    m = model.n_demes
    inf_idx = model.infected_idx
    rxns = model.reactions
    n_rxns = length(rxns)
    n_tr_rx = length(tr_rx_indices)
    tr_rx_idx = n_tr_rx >= 1 ? tr_rx_indices[1] : 0
    has_tv = any(rx -> rx.is_time_varying, rxns)

    a_raw = sc.a_raw
    a_prop = sc.a_prop
    theta_vec = sc.theta_vec
    A_buf = sc.A_buf
    u_buf = sc.u_buf
    ell_buf = sc.ell_buf
    sum_q_buf = sc.sum_q_buf
    sum_q2_buf = sc.sum_q2_buf
    log_g_buf = sc.log_g_buf
    X_old = sc.X_old
    pb_dp = sc.pb_dp
    pb_tmp = sc.pb_tmp
    pb_q = sc.pb_q
    pb_pref = sc.pb_pref
    pb_suf_cdf = sc.pb_suf_cdf
    pb_suf_w2 = sc.pb_suf_w2
    pade_bufs = sc.pade_bufs
    br_rx = sc.br_rx
    br_d1 = sc.br_d1
    br_d2 = sc.br_d2
    br_wt = sc.br_wt
    br_prop = sc.br_prop
    g_score = sc.g_score
    eta_vec = sc.eta_vec
    use_mg_bridge = !isnothing(mg) && mg.bridge_mode !== :none && (mg.bridge_strength > 0.0 || mg.barrier_strength > 0.0)
    use_mg_twist = !isnothing(mg) && (mg.use_lineage_twist || mg.use_dem_twist)

    active_slots = ev.active_slots
    n_act = length(active_slots)
    dt = ev.tend - ev.tbeg

    total_deaths = 0
    n_deaths_root = 0
    n_deaths_branch = 0
    n_deaths_sample = 0
    n_deaths_interval = 0
    n_hybrid_handoffs = 0
    n_cle_clips = 0
    n_bk_binding_jumps = 0

    @inbounds for p in p_lo:p_hi
            if !isfinite(logw[p])
                continue
            end
            prng = isnothing(particle_rngs) ? rng : particle_rngs[p]
            pvec = pvec_src isa Matrix{Float64} ? (@view pvec_src[:, p]) : pvec_src
            X = @view X_arr[:, p]
            Q = @view Q_arr[:, :, p]
            live = true
            ll_inc = 0.0

            # ---------------------------------------------------------------
            # A. Singular event at ev.tbeg
            # ---------------------------------------------------------------
            if ev.type == MGP_ROOT
                ch = ev.child_slots[1]
                tot_r = 0.0
                n_prev = n_act - 1
                hint = ev.deme_hint
                for k in 1:m
                    if hint > 0 && hint <= m && k != hint
                        u_buf[k] = 0.0
                        continue
                    end
                    xk = X[inf_idx[k]]
                    cap_prev = floor(Int, xk - 1.0 + 1e-9)
                    if cap_prev < 0
                        feas = 0.0
                    elseif n_prev == 0 || cap_prev >= n_prev
                        feas = 1.0
                    else
                        mu_r = 0.0
                        var_r = 0.0
                        n_pos_r = 0
                        for sl in active_slots
                            sl == ch && continue
                            q = clamp(Q[k, sl], 0.0, 1.0)
                            if q > 0.0
                                n_pos_r += 1
                                mu_r += q
                                var_r += q * (1.0 - q)
                            end
                        end
                        if _pb_tail_negligible(cap_prev, mu_r, var_r, n_pos_r)
                            feas = 1.0
                        else
                            for c in 1:(cap_prev + 1)
                                pb_dp[c] = 0.0
                            end
                            pb_dp[1] = 1.0
                            for sl in active_slots
                                sl == ch && continue
                                q = clamp(Q[k, sl], 0.0, 1.0)
                                omq = 1.0 - q
                                for c in (cap_prev + 1):-1:2
                                    pb_dp[c] = pb_dp[c] * omq + pb_dp[c - 1] * q
                                end
                                pb_dp[1] *= omq
                            end
                            feas = 0.0
                            for c in 1:(cap_prev + 1)
                                feas += pb_dp[c]
                            end
                        end
                    end
                    u_buf[k] = feas
                    tot_r += feas
                end
                if tot_r > 0.0
                    root_use_disc = (m > 1) && (
                        lineage_mode === :discrete ||
                        (lineage_mode === :adaptive && any(k -> X[inf_idx[k]] <= Float64(rare_deme_threshold) + 1e-9, 1:m))
                    )
                    if root_use_disc
                        # Sample exact discrete root deme (guided by lg.present if available)
                        pres_r = (lg isa FSMarkovGuide) ? lg.present[ev_i] : nothing
                        Z_r = 0.0
                        for k in 1:m
                            if u_buf[k] > 0.0
                                gk = (!isnothing(pres_r) && size(pres_r, 2) >= 1) ? max(1e-3, pres_r[k, 1]) : 1.0
                                log_g_buf[k] = u_buf[k] * gk
                                Z_r += log_g_buf[k]
                            else
                                log_g_buf[k] = 0.0
                            end
                        end
                        u_r = rand(prng) * Z_r
                        chosen_d = 0
                        for k in 1:m
                            if log_g_buf[k] > 0.0
                                chosen_d = k
                                u_r -= log_g_buf[k]
                                u_r <= 0.0 && break
                            end
                        end
                        p_d = log_g_buf[chosen_d] / Z_r
                        ll_inc += log(u_buf[chosen_d] / p_d)
                        for k in 1:m
                            Q[k, ch] = (k == chosen_d ? 1.0 : 0.0)
                        end
                    else
                        ll_inc += log(tot_r)
                        inv_r = 1.0 / tot_r
                        for k in 1:m
                            Q[k, ch] = u_buf[k] * inv_r
                        end
                    end
                else
                    live = false
                    n_deaths_root += 1
                end

            elseif ev.type == MGP_BRANCH
                par = ev.par_slot
                c1, c2 = ev.child_slots[1], ev.child_slots[2]
                if n_tr_rx == 0
                    live = false
                elseif n_tr_rx == 1
                    tr_rx = rxns[tr_rx_idx]
                    ks = tr_rx.src_deme
                    kd = tr_rx.dst_deme
                    q_par = Q[ks, par]
                    rate = eval_propensity(tr_rx, X, pvec, ev.tbeg)
                    if q_par > 0.0 && rate > 0.0
                        ok_sp = true
                        for (si, st) in tr_rx.nz_stoich
                            nv = X[si] + st
                            if nv < -1e-9
                                ok_sp = false
                                break
                            end
                        end
                        if ok_sp
                            for (si, st) in tr_rx.nz_stoich
                                nv = X[si] + st
                                X[si] = nv < 0.0 ? 0.0 : nv
                            end
                            if tr_rx.same_deme
                                ns = X[inf_idx[ks]]
                                ℓ_other_ks = 0
                                if lineage_mode === :discrete && m > 1
                                    for sl in active_slots
                                        (sl == c1 || sl == c2) && continue
                                        Q[ks, sl] > 0.5 && (ℓ_other_ks += 1)
                                    end
                                end
                                if ns >= 2.0 && (m == 1 ? (ns >= n_act - 1e-6) : (lineage_mode !== :discrete || ns >= Float64(ℓ_other_ks + 2) - 1e-6))
                                    boost = 2.0 / (ns * (ns - 1.0))
                                    ll_inc += log(q_par * rate * boost)
                                    for d in 1:m
                                        Q[d, par] = 0.0
                                        Q[d, c1] = (d == ks ? 1.0 : 0.0)
                                        Q[d, c2] = (d == ks ? 1.0 : 0.0)
                                    end
                                    if lineage_mode !== :discrete && m > 1 && n_act > 2
                                        c_ll = _rb_condition_branch_others!(Q, active_slots, c1, c2, ks, ks, true, ns, ns, m, pb_dp, pb_tmp, pb_q, pb_pref, pb_suf_cdf)
                                        if isfinite(c_ll)
                                            ll_inc += c_ll
                                        else
                                            live = false
                                        end
                                    end
                                else
                                    live = false
                                end
                            else
                                nd = X[inf_idx[kd]]
                                ns = X[inf_idx[ks]]
                                ℓ_other_ks = 0
                                ℓ_other_kd = 0
                                if lineage_mode === :discrete && m > 1
                                    for sl in active_slots
                                        (sl == c1 || sl == c2) && continue
                                        Q[ks, sl] > 0.5 && (ℓ_other_ks += 1)
                                        Q[kd, sl] > 0.5 && (ℓ_other_kd += 1)
                                    end
                                end
                                if nd >= 1.0 && ns >= 1.0 && (lineage_mode !== :discrete || (ns >= Float64(ℓ_other_ks + 1) - 1e-6 && nd >= Float64(ℓ_other_kd + 1) - 1e-6))
                                    pres = lg.present[ev_i]
                                    if !isnothing(mg)
                                        fl_p = mg.min_prob_floor
                                        w1 = max(fl_p, pres[kd, 1]) * max(fl_p, pres[ks, 2])
                                        w2 = max(fl_p, pres[ks, 1]) * max(fl_p, pres[kd, 2])
                                    else
                                        w1 = max(1e-12, pres[kd, 1] * pres[ks, 2])
                                        w2 = max(1e-12, pres[ks, 1] * pres[kd, 2])
                                    end
                                    sw = w1 + w2
                                    p_opt1 = sw > 0.0 ? (w1 / sw) : 0.5
                                    u_br = has_z_branch ? min(_pf_normcdf(noise.Z_branch[ev_i, p]), 1.0 - 1e-15) : (!isnothing(ssa_crn) ? min(_pf_normcdf(ssa_crn.Z_branch[ev_i, p]), 1.0 - 1e-15) : rand(prng))
                                    if p_opt1 >= 1.0 || (p_opt1 > 0.0 && u_br < p_opt1)
                                        d1, d2, p_ch = kd, ks, p_opt1
                                    else
                                        d1, d2, p_ch = ks, kd, 1.0 - p_opt1
                                    end
                                    boost = (1.0 / nd) * (1.0 / ns)
                                    ll_inc += log(q_par * rate * boost / p_ch)
                                    for d in 1:m
                                        Q[d, par] = 0.0
                                        Q[d, c1] = (d == d1 ? 1.0 : 0.0)
                                        Q[d, c2] = (d == d2 ? 1.0 : 0.0)
                                    end
                                    if lineage_mode !== :discrete && m > 1 && n_act > 2
                                        c_ll = _rb_condition_branch_others!(Q, active_slots, c1, c2, ks, kd, false, ns, nd, m, pb_dp, pb_tmp, pb_q, pb_pref, pb_suf_cdf)
                                        if isfinite(c_ll)
                                            ll_inc += c_ll
                                        else
                                            live = false
                                        end
                                    end
                                else
                                    live = false
                                end
                            end
                        else
                            live = false
                        end
                    else
                        live = false
                    end
                else
                    n_opts = 0
                    sum_prop_br = 0.0
                    pres = isnothing(lg) ? nothing : lg.present[ev_i]
                    for ti in 1:n_tr_rx
                        r_i = tr_rx_indices[ti]
                        rx_t = rxns[r_i]
                        ks = rx_t.src_deme
                        kd = rx_t.dst_deme
                        q_par = Q[ks, par]
                        q_par > 0.0 || continue
                        rate = eval_propensity(rx_t, X, pvec, ev.tbeg)
                        rate > 0.0 || continue
                        ok_sp = true
                        for (si, st) in rx_t.nz_stoich
                            if X[si] + st < -1e-9
                                ok_sp = false
                                break
                            end
                        end
                        ok_sp || continue
                        ns_post = X[inf_idx[ks]] + rx_t.net_stoich[inf_idx[ks]]
                        nd_post = X[inf_idx[kd]] + rx_t.net_stoich[inf_idx[kd]]
                        if rx_t.same_deme
                            if lineage_mode === :discrete && m > 1
                                ℓ_oks = 0
                                for sl in active_slots
                                    (sl == c1 || sl == c2) && continue
                                    Q[ks, sl] > 0.5 && (ℓ_oks += 1)
                                end
                                (ns_post >= 2.0 && ns_post >= Float64(ℓ_oks + 2) - 1e-6) || continue
                            else
                                (ns_post >= 2.0 && (m > 1 || ns_post >= n_act - 1e-6)) || continue
                            end
                            w_t = q_par * rate * (2.0 / (ns_post * (ns_post - 1.0)))
                            g_t = isnothing(pres) ? 1.0 : max(1e-12, pres[ks, 1] * pres[ks, 2])
                            n_opts += 1
                            br_rx[n_opts] = r_i
                            br_d1[n_opts] = ks
                            br_d2[n_opts] = ks
                            br_wt[n_opts] = w_t
                            br_prop[n_opts] = w_t * g_t
                            sum_prop_br += w_t * g_t
                        else
                            if lineage_mode === :discrete && m > 1
                                ℓ_oks = 0; ℓ_okd = 0
                                for sl in active_slots
                                    (sl == c1 || sl == c2) && continue
                                    Q[ks, sl] > 0.5 && (ℓ_oks += 1)
                                    Q[kd, sl] > 0.5 && (ℓ_okd += 1)
                                end
                                (nd_post >= Float64(ℓ_okd + 1) - 1e-6 && ns_post >= Float64(ℓ_oks + 1) - 1e-6) || continue
                            else
                                (nd_post >= 1.0 && ns_post >= 1.0) || continue
                            end
                            w_t = q_par * rate * (1.0 / (nd_post * ns_post))
                            g1 = isnothing(pres) ? 0.5 : max(1e-12, pres[kd, 1] * pres[ks, 2])
                            g2 = isnothing(pres) ? 0.5 : max(1e-12, pres[ks, 1] * pres[kd, 2])
                            n_opts += 1
                            br_rx[n_opts] = r_i; br_d1[n_opts] = kd; br_d2[n_opts] = ks
                            br_wt[n_opts] = w_t; br_prop[n_opts] = w_t * g1
                            sum_prop_br += w_t * g1
                            n_opts += 1
                            br_rx[n_opts] = r_i; br_d1[n_opts] = ks; br_d2[n_opts] = kd
                            br_wt[n_opts] = w_t; br_prop[n_opts] = w_t * g2
                            sum_prop_br += w_t * g2
                        end
                    end
                    if n_opts > 0 && sum_prop_br > 0.0
                        u_br = has_z_branch ? min(_pf_normcdf(noise.Z_branch[ev_i, p]), 1.0 - 1e-15) : (!isnothing(ssa_crn) ? min(_pf_normcdf(ssa_crn.Z_branch[ev_i, p]), 1.0 - 1e-15) : rand(prng))
                        target_u = u_br * sum_prop_br
                        chosen = n_opts
                        for oi in 1:n_opts
                            if target_u <= br_prop[oi]
                                chosen = oi
                                break
                            end
                            target_u -= br_prop[oi]
                        end
                        p_ch = br_prop[chosen] / sum_prop_br
                        w_ch = br_wt[chosen]
                        rx_ch = rxns[br_rx[chosen]]
                        d1 = br_d1[chosen]
                        d2 = br_d2[chosen]
                        for (si, st) in rx_ch.nz_stoich
                            X[si] = max(0.0, X[si] + st)
                        end
                        ll_inc += log(w_ch / p_ch)
                        for d in 1:m
                            Q[d, par] = 0.0
                            Q[d, c1] = (d == d1 ? 1.0 : 0.0)
                            Q[d, c2] = (d == d2 ? 1.0 : 0.0)
                        end
                        if lineage_mode !== :discrete && m > 1 && n_act > 2
                            ks_ch = rx_ch.src_deme
                            kd_ch = rx_ch.dst_deme
                            c_ll = _rb_condition_branch_others!(
                                Q, active_slots, c1, c2, ks_ch, kd_ch, rx_ch.same_deme,
                                X[inf_idx[ks_ch]], X[inf_idx[kd_ch]], m,
                                pb_dp, pb_tmp, pb_q, pb_pref, pb_suf_cdf,
                            )
                            if isfinite(c_ll)
                                ll_inc += c_ll
                            else
                                live = false
                            end
                        end
                    else
                        live = false
                    end
                end
                if live && in_case && !isnothing(case_data) && case_data.count_role == ROLE_TRANSMISSION
                    flux_arr[p] += 1.0
                end
                !live && (n_deaths_branch += 1)

            elseif ev.type == MGP_EPOCH
                # Epoch change-point (skyline, case bin edge, or zero-tip rho-pulse)
                if rho_idx > 0 && rho_is_last && !isnothing(rho_pulses)
                    rp = rho_pulses[rho_idx]
                    for k in 1:m
                        ρk = _rho_for_deme(rp, k)
                        ρk > 0.0 || continue
                        n_unsamp = max(0.0, X[inf_idx[k]] - (rp.destructive ? 0.0 : rho_sampled_k[k, p]))
                        rho_sampled_k[k, p] = 0.0
                        if ρk >= 1.0
                            if n_unsamp > 1e-6
                                live = false
                                break
                            end
                        elseif n_unsamp > 0.0
                            ll_inc += n_unsamp * log1p(-ρk)
                        end
                    end
                    !live && (n_deaths_sample += 1)
                end

            elseif ev.type == MGP_INLINE_SAMPLE
                par = ev.par_slot
                ch = ev.child_slots[1]
                tot_s = 0.0
                hint = ev.deme_hint
                is_rho_ev = (rho_idx > 0 && !isnothing(rho_pulses))
                rp_cur = is_rho_ev ? rho_pulses[rho_idx] : nothing
                if is_rho_ev && rp_cur.destructive
                    live = false
                    n_deaths_sample += 1
                else
                    for k in 1:m
                        if hint > 0 && hint <= m && k != hint
                            u_buf[k] = 0.0
                            continue
                        end
                        rate_k = is_rho_ev ? _rho_for_deme(rp_cur, k) :
                                 (model.ψ_param_idx[k] > 0 ? pvec[model.ψ_param_idx[k]] : 0.0)
                        wk = (rate_k > 0.0 && X[inf_idx[k]] >= 1.0 - 1e-9) ? Q[k, par] * rate_k : 0.0
                        u_buf[k] = wk
                        tot_s += wk
                    end
                    if tot_s > 0.0
                        ll_inc += log(tot_s)
                        inv_s = 1.0 / tot_s
                        for k in 1:m
                            Q[k, par] = 0.0
                            qk_new = u_buf[k] * inv_s
                            Q[k, ch] = qk_new
                            if is_rho_ev
                                rho_sampled_k[k, p] += qk_new
                            end
                        end
                        if is_rho_ev && rho_is_last
                            for k in 1:m
                                ρk = _rho_for_deme(rp_cur, k)
                                n_unsamp = max(0.0, X[inf_idx[k]] - rho_sampled_k[k, p])
                                rho_sampled_k[k, p] = 0.0
                                if ρk >= 1.0
                                    if n_unsamp > 1e-6
                                        live = false
                                        break
                                    end
                                elseif ρk > 0.0 && n_unsamp > 0.0
                                    ll_inc += n_unsamp * log1p(-ρk)
                                end
                            end
                            !live && (n_deaths_sample += 1)
                        end
                    else
                        live = false
                        n_deaths_sample += 1
                    end
                end

            elseif ev.type == MGP_TERMINAL_SAMPLE
                par = ev.par_slot
                is_rho_ev = (rho_idx > 0 && !isnothing(rho_pulses))
                rp_cur = is_rho_ev ? rho_pulses[rho_idx] : nothing
                w_nd_tot = 0.0
                w_d_tot = 0.0
                fill!(ell_buf, 0.0)
                for sl in active_slots
                    for k in 1:m
                        ell_buf[k] += Q[k, sl]
                    end
                end
                hint = ev.deme_hint
                for k in 1:m
                    u_buf[k] = 0.0
                    log_g_buf[k] = 0.0
                    if hint > 0 && hint <= m && k != hint
                        continue
                    end
                    qk = Q[k, par]
                    qk > 0.0 || continue
                    nk = X[inf_idx[k]]
                    nk >= 1.0 - 1e-9 || continue
                    ℓk_post = ell_buf[k]
                    ψk = if is_rho_ev
                        rp_cur.destructive ? 0.0 : _rho_for_deme(rp_cur, k)
                    else
                        model.ψ_param_idx[k] > 0 ? pvec[model.ψ_param_idx[k]] : 0.0
                    end
                    χk = if is_rho_ev
                        rp_cur.destructive ? _rho_for_deme(rp_cur, k) : 0.0
                    else
                        model.χ_param_idx[k] > 0 ? pvec[model.χ_param_idx[k]] : 0.0
                    end
                    (ψk > 0.0 || χk > 0.0) || continue
                    cap_post = floor(Int, nk - 1.0 + 1e-9)
                    if cap_post < 0
                        feas_d = 0.0
                        exp_nd = 0.0
                    elseif n_act == 0 || cap_post >= n_act
                        feas_d = 1.0
                        exp_nd = max(0.0, nk - ℓk_post)
                    elseif m == 1
                        feas_d = (nk - 1.0 >= ℓk_post - 1e-6) ? 1.0 : 0.0
                        exp_nd = feas_d > 0.0 ? max(0.0, nk - ℓk_post) : 0.0
                    else
                        var_ts = 0.0
                        n_pos_ts = 0
                        for sl in active_slots
                            ql = clamp(Q[k, sl], 0.0, 1.0)
                            if ql > 0.0
                                n_pos_ts += 1
                                var_ts += ql * (1.0 - ql)
                            end
                        end
                        if _pb_tail_negligible(cap_post - 1, ℓk_post, var_ts, n_pos_ts)
                            feas_d = 1.0
                            exp_nd = max(0.0, nk - ℓk_post)
                        else
                            for c in 1:(cap_post + 1)
                                pb_dp[c] = 0.0
                            end
                            pb_dp[1] = 1.0
                            for sl in active_slots
                                ql = clamp(Q[k, sl], 0.0, 1.0)
                                omq = 1.0 - ql
                                for c in (cap_post + 1):-1:2
                                    pb_dp[c] = pb_dp[c] * omq + pb_dp[c - 1] * ql
                                end
                                pb_dp[1] *= omq
                            end
                            feas_d = 0.0
                            exp_nd = 0.0
                            for c in 0:cap_post
                                pc = pb_dp[c + 1]
                                feas_d += pc
                                exp_nd += (nk - Float64(c)) * pc
                            end
                        end
                    end
                    if ψk > 0.0 && exp_nd > 0.0
                        wk_nd = qk * ψk * exp_nd
                        log_g_buf[k] = wk_nd
                        w_nd_tot += wk_nd
                    end
                    if χk > 0.0 && feas_d > 0.0
                        wk_d = qk * χk * nk * feas_d
                        u_buf[k] = wk_d
                        w_d_tot += wk_d
                    end
                end
                tot_s = w_nd_tot + w_d_tot
                if tot_s > 0.0
                    ll_inc += log(tot_s)
                    took_destructive = false
                    p_dest_saved = 0.0
                    u_ts_saved = 0.0
                    if w_d_tot > 0.0
                        p_dest = w_d_tot / tot_s
                        p_dest_saved = p_dest
                        u_ts = if p_dest >= 1.0 && m == 1
                            0.0
                        elseif has_z_branch
                            min(_pf_normcdf(noise.Z_branch[ev_i, p]), 1.0 - 1e-15)
                        else
                            rand(prng)
                        end
                        u_ts_saved = u_ts
                        if u_ts < p_dest
                            took_destructive = true
                            r_d = (u_ts / p_dest) * w_d_tot
                            chosen_k = 0
                            for k in 1:m
                                wk = u_buf[k]
                                if wk > 0.0
                                    chosen_k = k
                                    r_d -= wk
                                    r_d <= 0.0 && break
                                end
                            end
                            if chosen_k > 0
                                X[inf_idx[chosen_k]] = max(0.0, X[inf_idx[chosen_k]] - 1.0)
                                di = model.destruct_target_idx[chosen_k]
                                if di > 0
                                    X[di] += 1.0
                                end
                                if in_case && !isnothing(case_data) && case_data.count_role == ROLE_REMOVAL
                                    flux_arr[p] += 1.0
                                end
                                if m > 1 && n_act > 0
                                    cap_after = floor(Int, X[inf_idx[chosen_k]] + 1e-9)
                                    if cap_after < n_act
                                        c_ll = _rb_condition_le_cap!(Q, chosen_k, active_slots, cap_after, m, pb_dp, pb_tmp, pb_q, pb_pref, pb_suf_cdf)
                                        isfinite(c_ll) || (live = false)
                                    end
                                end
                            end
                        end
                    end
                    if !took_destructive && w_nd_tot > 0.0
                        chosen_nd = 0
                        if m == 1
                            chosen_nd = 1
                        else
                            u_nd = if has_z_branch
                                if w_d_tot > 0.0
                                    clamp((u_ts_saved - p_dest_saved) / max(1.0 - p_dest_saved, 1e-15), 0.0, 1.0 - 1e-15)
                                else
                                    min(_pf_normcdf(noise.Z_branch[ev_i, p]), 1.0 - 1e-15)
                                end
                            else
                                rand(prng)
                            end
                            r_nd = u_nd * w_nd_tot
                            for k in 1:m
                                wk_k = log_g_buf[k]
                                if wk_k > 0.0
                                    chosen_nd = k
                                    r_nd -= wk_k
                                    r_nd <= 0.0 && break
                                end
                            end
                        end
                        if is_rho_ev && !rp_cur.destructive && chosen_nd > 0
                            rho_sampled_k[chosen_nd, p] += 1.0
                        end
                        # Condition remaining active lineage columns Q on L_{k,post} <= floor(nk) - 1
                        if live && m > 1 && n_act > 0 && chosen_nd > 0
                            nk_rem = X[inf_idx[chosen_nd]] - 1.0
                            cap_nd = floor(Int, nk_rem + 1e-9)
                            if cap_nd < n_act
                                c_ll = _rb_condition_le_cap!(Q, chosen_nd, active_slots, cap_nd, m, pb_dp, pb_tmp, pb_q, pb_pref, pb_suf_cdf)
                                isfinite(c_ll) || (live = false)
                            end
                        end
                    end
                    for k in 1:m
                        Q[k, par] = 0.0
                    end
                    if live && is_rho_ev && rho_is_last
                        for k in 1:m
                            ρk = _rho_for_deme(rp_cur, k)
                            n_unsamp = max(0.0, X[inf_idx[k]] - (rp_cur.destructive ? 0.0 : rho_sampled_k[k, p]))
                            rho_sampled_k[k, p] = 0.0
                            if ρk >= 1.0
                                if n_unsamp > 1e-6
                                    live = false
                                    break
                                end
                            elseif ρk > 0.0 && n_unsamp > 0.0
                                ll_inc += n_unsamp * log1p(-ρk)
                            end
                        end
                    end
                    !live && (n_deaths_sample += 1)
                else
                    live = false
                    n_deaths_sample += 1
                end
            end

            # ---------------------------------------------------------------
            # B. Regular interval propagation on [ev.tbeg, ev.tend)
            # ---------------------------------------------------------------
            if live && dt > 0.0
                t_cur = ev.tbeg
                tf_int = ev.tend

                use_cle = if mode == :cle
                    true
                elseif mode == :exact_jump
                    false
                else
                    min_inf = Inf
                    for k in 1:m
                        xk = X[inf_idx[k]]
                        if xk < min_inf
                            min_inf = xk
                        end
                    end
                    min_inf >= hybrid_threshold
                end

                n_handoffs_int = 0
                while live && t_cur < tf_int - 1e-15
                if !use_cle
                    if m == 1
                        ell_buf[1] = Float64(n_act)
                    else
                        fill!(ell_buf, 0.0)
                        for j in 1:n_act
                            sl = active_slots[j]
                            for k in 1:m
                                ell_buf[k] += Q[k, sl]
                            end
                        end
                    end
                    if was_cle[p]
                        n_hybrid_handoffs += 1
                        tot_pre = 0.0
                        for si in 1:n_sp
                            tot_pre += X[si]
                        end
                        for k in 1:m
                            if X[inf_idx[k]] + 0.5 < ell_buf[k] - 1e-9
                                live = false
                                break
                            end
                        end
                        if live
                            for si in 1:n_sp
                                X[si] = max(0.0, round(X[si]))
                            end
                            for k in 1:m
                                min_req = ceil(ell_buf[k] - 1e-9)
                                if X[inf_idx[k]] < min_req
                                    X[inf_idx[k]] = min_req
                                end
                            end
                            if uninf_idx > 0
                                tot_post = 0.0
                                for si in 1:n_sp
                                    tot_post += X[si]
                                end
                                delta_tot = round(tot_post - tot_pre)
                                if delta_tot != 0.0
                                    abs_idx = uninf_idx
                                    best_val = -1.0
                                    for si in 1:n_sp
                                        is_inf = false
                                        for k in 1:m
                                            if inf_idx[k] == si
                                                is_inf = true
                                                break
                                            end
                                        end
                                        if !is_inf && X[si] > best_val
                                            best_val = X[si]
                                            abs_idx = si
                                        end
                                    end
                                    X[abs_idx] = max(0.0, X[abs_idx] - delta_tot)
                                end
                            end
                        end
                        was_cle[p] = false
                    end
                    use_mnrm = !isnothing(ssa_crn) && !has_tv && mode === :exact_jump
                    mnrm_T = sc.mnrm_T
                    mnrm_P = sc.mnrm_P
                    mnrm_cnt = sc.mnrm_cnt
                    if use_mnrm
                        @inbounds for r_i in 1:n_rxns
                            mnrm_T[r_i] = 0.0
                            mnrm_cnt[r_i] = 1
                            mnrm_P[r_i] = -log(clamp(_pf_normcdf(ssa_crn.Z_ssa[r_i, 1, ev_i, p]), 1e-15, 1.0 - 1e-15))
                        end
                    end
                    while live && t_cur < tf_int - 1e-15
                        if mode == :hybrid && n_handoffs_int < 16
                            all_big = true
                            for k in 1:m
                                if X[inf_idx[k]] < hybrid_threshold
                                    all_big = false
                                    break
                                end
                            end
                            if all_big
                                use_cle = true
                                n_hybrid_handoffs += 1
                                n_handoffs_int += 1
                                break
                            end
                        end

                        ssa_mg_scale = 0.0
                        if use_mg_bridge
                            _mg_eval_score!(g_score, mg, model, X, ell_buf, t_cur)
                            tot_inf_ssa = 0.0
                            for k in 1:m
                                tot_inf_ssa += X[inf_idx[k]]
                            end
                            ssa_mg_scale = min(1.0, tot_inf_ssa / max(10.0, hybrid_threshold))
                        elseif twist_strength > 0.0 && !isnothing(dg)
                            for k in 1:m
                                log_g_buf[k] = _interp_log_g(dg, k, t_cur)
                            end
                        end

                        # Survival-guided Doob hazard boost for discrete / one-hot adaptive lineages
                        # approaching a mandatory deme-restricted event at tf_int (exact piecewise-constant
                        # Radon-Nikodym proposal propensity on [t_cur, t_sub_hi], zero bias).
                        use_disc_doob = (m > 1) && (n_act > 0) && (discrete_guide_strength > 0.0) &&
                                        !use_mnrm && !has_tv && (lg isa FSMarkovGuide) &&
                                        (lineage_mode === :discrete || (lineage_mode === :adaptive && !_has_fractional_Q(Q, active_slots, m)))
                        targ_doob = use_disc_doob ? lg.target[ev_i] : nothing
                        has_targ_doob = use_disc_doob && size(targ_doob, 1) >= m && size(targ_doob, 2) >= n_act
                        any_urg_doob = false
                        τ_rem_doob = max(tf_int - t_cur, 1e-4)

                        sum_raw = 0.0
                        t_slice_hi = has_tv ? min(tf_int, t_cur + dt_max) : tf_int
                        t_slice_q1 = t_cur + 0.25 * (t_slice_hi - t_cur)
                        t_slice_mid = 0.5 * (t_cur + t_slice_hi)
                        t_slice_q3 = t_cur + 0.75 * (t_slice_hi - t_cur)
                        sum_prop = 0.0
                        for r_i in 1:n_rxns
                            rx = rxns[r_i]
                            ar = if has_tv && rx.is_time_varying
                                # 5-point slice envelope with 1.5x margin (certified if tv_rate_bounds supplied)
                                ar0 = eval_propensity(rx, X, pvec, t_cur)
                                arq1 = eval_propensity(rx, X, pvec, t_slice_q1)
                                arm = eval_propensity(rx, X, pvec, t_slice_mid)
                                arq3 = eval_propensity(rx, X, pvec, t_slice_q3)
                                ar1 = eval_propensity(rx, X, pvec, t_slice_hi)
                                1.5 * max(ar0, arq1, arm, arq3, ar1)
                            else
                                eval_propensity(rx, X, pvec, t_cur)
                            end
                            a_raw[r_i] = ar
                            if ar <= 0.0
                                a_prop[r_i] = 0.0
                                theta_vec[r_i] = 0.0
                                continue
                            end
                            if !(has_tv && rx.is_time_varying)
                                sum_raw += ar
                            end
                            pi_feas = 1.0
                            if rx.role == ROLE_REMOVAL
                                k = rx.src_deme
                                nk = X[inf_idx[k]]
                                ℓk = ell_buf[k]
                                if m == 1
                                    pi_feas = (nk > ℓk) ? (1.0 - ℓk / nk) : 0.0
                                else
                                    n_cert = 0
                                    for j_l in 1:n_act
                                        if Q[k, active_slots[j_l]] >= 1.0 - 1e-12
                                            n_cert += 1
                                        end
                                    end
                                    if nk > n_cert
                                        pi_feas = (nk > ℓk) ? (1.0 - ℓk / nk) : max(0.15 / nk, 0.05)
                                    else
                                        pi_feas = 0.0
                                    end
                                end
                            elseif rx.role == ROLE_TRANSMISSION && rx.same_deme && m == 1
                                nk = X[inf_idx[rx.src_deme]]
                                pi_feas = nk > 0.0 ? max(0.0, 1.0 - n_act * (n_act - 1.0) / (nk * (nk + 1.0))) : 0.0
                            end

                            if pi_feas <= 0.0
                                a_prop[r_i] = 0.0
                                theta_vec[r_i] = 0.0
                                continue
                            end

                            th = 0.0
                            if use_mg_bridge
                                acc_th = 0.0
                                for (si, st) in rx.nz_stoich
                                    acc_th += st * g_score[si]
                                end
                                th = clamp(ssa_mg_scale * acc_th, -0.8, 0.8)
                            elseif twist_strength > 0.0 && !isnothing(dg)
                                for k in 1:m
                                    νk = rx.net_stoich[inf_idx[k]]
                                    if νk != 0
                                        xk = X[inf_idx[k]]
                                        ℓk = ell_buf[k]
                                        excess_frac = max(0.0, xk - ℓk) / (xk + 2.0)
                                        gap = max(0.5, xk - ℓk)
                                        barrier = (ℓk > 0.0 && gap < 6.0) ? (0.4 / (gap + 0.5)) : 0.0
                                        th += νk * (0.5 * excess_frac * log_g_buf[k] + barrier)
                                    end
                                end
                                th = clamp(twist_strength * th, -2.0, 2.0)
                            end
                            # Store pi_feas * exp(th) multiplier in theta_vec[r_i] for exact thinning acceptance
                            mult_r = pi_feas * exp(th)
                            if has_targ_doob && (rx.role == ROLE_MIGRATION || (rx.role == ROLE_TRANSMISSION && !rx.same_deme))
                                ks_u = rx.src_deme
                                kd_u = rx.dst_deme
                                n_urg = 0
                                for j_u in 1:n_act
                                    if Q[ks_u, active_slots[j_u]] > 0.5 && targ_doob[ks_u, j_u] < 0.02 && targ_doob[kd_u, j_u] > 0.5
                                        n_urg += 1
                                    end
                                end
                                if n_urg > 0
                                    any_urg_doob = true
                                    mult_urg = min(25.0, 1.0 + discrete_guide_strength * Float64(n_urg) / (ar * τ_rem_doob + 0.25))
                                    mult_r *= mult_urg
                                end
                            end
                            theta_vec[r_i] = mult_r
                            ap = ar * mult_r
                            a_prop[r_i] = ap
                            sum_prop += ap
                        end

                        r_samp = 0.0
                        for k in 1:m
                            ψk = model.ψ_param_idx[k] > 0 ? pvec[model.ψ_param_idx[k]] : 0.0
                            χk = model.χ_param_idx[k] > 0 ? pvec[model.χ_param_idx[k]] : 0.0
                            r_samp += (ψk + χk) * X[inf_idx[k]]
                        end

                        rk = 0
                        step = Inf
                        if use_mnrm
                            @inbounds for r_i in 1:n_rxns
                                ap = a_prop[r_i]
                                if ap > 0.0
                                    dt_r = (mnrm_P[r_i] - mnrm_T[r_i]) / ap
                                    if dt_r < step
                                        step = dt_r
                                        rk = r_i
                                    end
                                end
                            end
                        else
                            step = sum_prop > 0.0 ? -log(rand(prng)) / sum_prop : Inf
                        end

                        if !has_tv
                            decay = (sum_raw + r_samp) - sum_prop
                            t_sub_hi = any_urg_doob ? min(tf_int, t_cur + max(0.05 * dt, 0.25 * (tf_int - t_cur))) : tf_int
                            if t_cur + step < t_sub_hi
                                ll_inc -= decay * step
                                if use_mnrm
                                    @inbounds for r_i in 1:n_rxns
                                        mnrm_T[r_i] += a_prop[r_i] * step
                                    end
                                    cnt_k = mnrm_cnt[rk] + 1
                                    mnrm_cnt[rk] = cnt_k
                                    e_next = cnt_k <= ssa_crn.max_jumps ?
                                        -log(clamp(_pf_normcdf(ssa_crn.Z_ssa[rk, cnt_k, ev_i, p]), 1e-15, 1.0 - 1e-15)) :
                                        -log(rand(prng))
                                    mnrm_P[rk] += e_next
                                else
                                    u = rand(prng) * sum_prop
                                    for r_i in 1:n_rxns
                                        ap = a_prop[r_i]
                                        if ap > 0.0
                                            rk = r_i
                                            if u <= ap
                                                break
                                            end
                                            u -= ap
                                        end
                                    end
                                end
                                rx = rxns[rk]
                                ll_inc += log(a_raw[rk] / a_prop[rk])
                                if lineage_mode === :adaptive && m > 1
                                    for si in 1:n_sp
                                        X_old[si] = X[si]
                                    end
                                end
                                for (si, st) in rx.nz_stoich
                                    X[si] += st
                                end
                                if in_case && !isnothing(case_data) && rx.role == case_data.count_role
                                    flux_arr[p] += 1.0
                                end
                                j_ll = if lineage_mode === :discrete && m > 1
                                    targ_ev = (lg isa FSMarkovGuide) ? lg.target[ev_i] : nothing
                                    _discrete_apply_jump!(Q, rx, X, inf_idx, active_slots, m, prng, targ_ev)
                                elseif lineage_mode === :adaptive && m > 1
                                    in_rare = false
                                    for k in 1:m
                                        if X[inf_idx[k]] <= Float64(rare_deme_threshold) + 1e-9
                                            in_rare = true
                                            break
                                        end
                                    end
                                    if in_rare
                                        c_col = _has_fractional_Q(Q, active_slots, m) ?
                                            _collapse_Q_to_discrete!(Q, X_old, inf_idx, active_slots, m, prng, pb_dp, pb_q, pb_pref) : 0.0
                                        if isfinite(c_col)
                                            targ_ev = (lg isa FSMarkovGuide) ? lg.target[ev_i] : nothing
                                            c_col + _discrete_apply_jump!(Q, rx, X, inf_idx, active_slots, m, prng, targ_ev)
                                        else
                                            -Inf
                                        end
                                    else
                                        _rb_apply_discrete_jump!(Q, rx, X, inf_idx, active_slots, m, pb_dp, pb_tmp, pb_q, pb_pref, pb_suf_cdf, pb_suf_w2)
                                    end
                                else
                                    if m > 1 && n_act > 1
                                        if (rx.role == ROLE_TRANSMISSION && !rx.same_deme && X[inf_idx[rx.dst_deme]] <= 1.0 + 1e-9) ||
                                           (rx.role == ROLE_MIGRATION && X[inf_idx[rx.src_deme]] <= 1e-9)
                                            n_bk_binding_jumps += 1
                                        end
                                    end
                                    _rb_apply_discrete_jump!(Q, rx, X, inf_idx, active_slots, m, pb_dp, pb_tmp, pb_q, pb_pref, pb_suf_cdf, pb_suf_w2)
                                end
                                if isfinite(j_ll)
                                    ll_inc += j_ll
                                    if m > 1 && rx.role != ROLE_DEMOGRAPHIC
                                        fill!(ell_buf, 0.0)
                                        for j in 1:n_act
                                            sl = active_slots[j]
                                            for k in 1:m
                                                ell_buf[k] += Q[k, sl]
                                            end
                                        end
                                    end
                                else
                                    live = false
                                    break
                                end
                                t_cur += step
                            else
                                ll_inc -= decay * (t_sub_hi - t_cur)
                                t_cur = t_sub_hi
                                if t_cur >= tf_int - 1e-15
                                    t_cur = tf_int
                                    break
                                end
                            end
                        else
                            # Exact Lewis-Shedler thinning for time-varying rates with Simpson compensator quadrature
                            t_next = min(t_slice_hi, t_cur + step)
                            dt_s = t_next - t_cur
                            t_s_mid = 0.5 * (t_cur + t_next)
                            int_raw = sum_raw * dt_s
                            int_prop = 0.0
                            for r_i in 1:n_rxns
                                rx = rxns[r_i]
                                if rx.is_time_varying
                                    ar0 = eval_propensity(rx, X, pvec, t_cur)
                                    arm = eval_propensity(rx, X, pvec, t_s_mid)
                                    ar1 = eval_propensity(rx, X, pvec, t_next)
                                    ir = (dt_s / 6.0) * (ar0 + 4.0 * arm + ar1)
                                    int_raw += ir
                                    int_prop += ir * theta_vec[r_i]
                                else
                                    int_prop += a_prop[r_i] * dt_s
                                end
                            end
                            ll_inc -= (int_raw + r_samp * dt_s) - int_prop

                            if t_cur + step < t_slice_hi
                                u = rand(prng) * sum_prop
                                rk = 0
                                for r_i in 1:n_rxns
                                    ap = a_prop[r_i]
                                    if ap > 0.0
                                        rk = r_i
                                        if u <= ap
                                            break
                                        end
                                        u -= ap
                                    end
                                end
                                rx = rxns[rk]
                                accepted_jump = true
                                ar_acc = a_raw[rk]
                                ap_acc = a_prop[rk]
                                if rx.is_time_varying
                                    ar_acc = eval_propensity(rx, X, pvec, t_next)
                                    ap_acc = ar_acc * theta_vec[rk]
                                    if ap_acc > a_prop[rk] * (1.0 + 1e-12)
                                        @warn "Time-varying reaction propensity exceeded thinning envelope (ap_acc=$ap_acc > bound=$(a_prop[rk])); reduce dt_max for exact Lewis-Shedler thinning." maxlog = 3
                                    end
                                    if ap_acc <= 0.0 || rand(prng) * a_prop[rk] > ap_acc
                                        accepted_jump = false
                                    end
                                end
                                t_cur = t_next
                                if accepted_jump
                                    ll_inc += log(ar_acc / ap_acc)
                                    if lineage_mode === :adaptive && m > 1
                                        for si in 1:n_sp
                                            X_old[si] = X[si]
                                        end
                                    end
                                    for (si, st) in rx.nz_stoich
                                        X[si] += st
                                    end
                                    if in_case && !isnothing(case_data) && rx.role == case_data.count_role
                                        flux_arr[p] += 1.0
                                    end
                                    j_ll = if lineage_mode === :discrete && m > 1
                                        targ_ev = (lg isa FSMarkovGuide) ? lg.target[ev_i] : nothing
                                        _discrete_apply_jump!(Q, rx, X, inf_idx, active_slots, m, prng, targ_ev)
                                    elseif lineage_mode === :adaptive && m > 1
                                        in_rare = false
                                        for k in 1:m
                                            if X[inf_idx[k]] <= Float64(rare_deme_threshold) + 1e-9
                                                in_rare = true
                                                break
                                            end
                                        end
                                        if in_rare
                                            c_col = _has_fractional_Q(Q, active_slots, m) ?
                                                _collapse_Q_to_discrete!(Q, X_old, inf_idx, active_slots, m, prng, pb_dp, pb_q, pb_pref) : 0.0
                                            if isfinite(c_col)
                                                targ_ev = (lg isa FSMarkovGuide) ? lg.target[ev_i] : nothing
                                                c_col + _discrete_apply_jump!(Q, rx, X, inf_idx, active_slots, m, prng, targ_ev)
                                            else
                                                -Inf
                                            end
                                        else
                                            _rb_apply_discrete_jump!(Q, rx, X, inf_idx, active_slots, m, pb_dp, pb_tmp, pb_q, pb_pref, pb_suf_cdf, pb_suf_w2)
                                        end
                                    else
                                        if m > 1 && n_act > 1
                                            if (rx.role == ROLE_TRANSMISSION && !rx.same_deme && X[inf_idx[rx.dst_deme]] <= 1.0 + 1e-9) ||
                                               (rx.role == ROLE_MIGRATION && X[inf_idx[rx.src_deme]] <= 1e-9)
                                                n_bk_binding_jumps += 1
                                            end
                                        end
                                        _rb_apply_discrete_jump!(Q, rx, X, inf_idx, active_slots, m, pb_dp, pb_tmp, pb_q, pb_pref, pb_suf_cdf, pb_suf_w2)
                                    end
                                    if isfinite(j_ll)
                                        ll_inc += j_ll
                                        if m > 1 && rx.role != ROLE_DEMOGRAPHIC
                                            fill!(ell_buf, 0.0)
                                            for j in 1:n_act
                                                sl = active_slots[j]
                                                for k in 1:m
                                                    ell_buf[k] += Q[k, sl]
                                                end
                                            end
                                        end
                                    else
                                        live = false
                                        break
                                    end
                                end
                            else
                                t_cur = t_slice_hi
                                if t_cur >= tf_int - 1e-15
                                    break
                                end
                            end
                        end
                    end
                end

                if live && use_cle && t_cur < tf_int - 1e-15
                    was_cle[p] = true
                    dt_rem = tf_int - t_cur
                    n_sub = n_cle_substeps > 0 ? n_cle_substeps : max(1, ceil(Int, dt_rem / dt_max))
                    if !isnothing(noise) && !allow_extra_substeps
                        n_sub <= noise.n_substeps || throw(ArgumentError("PFNoise.n_substeps ($(noise.n_substeps)) < required CLE substeps ($n_sub) on event $ev_i"))
                    end
                    h = dt_rem / n_sub
                    sqh = sqrt(h)
                    eta_max = 2.5 / max(sqh, 0.25)
                    reentered_ssa = false
                    cle_reentry_thresh = 0.8 * hybrid_threshold

                    for s_i in 1:n_sub
                        t_mid = t_cur + (s_i - 0.5) * h
                        for si in 1:n_sp
                            X_old[si] = X[si]
                        end
                        for r_i in 1:n_rxns
                            a_raw[r_i] = eval_propensity(rxns[r_i], X_old, pvec, t_mid)
                        end

                        # Fused 1-pass sweep over active_slots accumulating sum_q_buf & sum_q2_buf once
                        if m > 1 && n_act > 0
                            for k in 1:m
                                sum_q_buf[k] = 0.0
                                sum_q2_buf[k] = 0.0
                            end
                            for j in 1:n_act
                                sl = active_slots[j]
                                for k in 1:m
                                    qk = Q[k, sl]
                                    sum_q_buf[k] += qk
                                    sum_q2_buf[k] += qk * qk
                                end
                            end
                        end

                        # Precompute substep-start exact Esscher-tilted rate multipliers W_r in O(1) per reaction:
                        #   same-deme transmission:  W_r = 1 - pairs_s / (n_s * (n_s + 1))
                        #   cross-deme transmission: W_r = 1 + (ℓ_s - ℓ_d) / (n_d + 1) - pairs_s / ((n_d + 1) * n_s)
                        #   migration:               W_r = 1 + (ℓ_s - ℓ_d) / (n_d + 1)
                        # Coupling ar_eff = ar * W_r matches the exact Poisson-tilted jump distribution
                        # P_raw(N_r) * W_r^{N_r} = Poisson(a_r * W_r * h) * exp(a_r * h * (W_r - 1)).
                        for r_i in 1:n_rxns
                            theta_vec[r_i] = 1.0
                            ar = a_raw[r_i]
                            ar > 0.0 || continue
                            rx = rxns[r_i]
                            if rx.role == ROLE_TRANSMISSION && rx.same_deme && n_act >= 2
                                ks = rx.src_deme
                                nk = X_old[inf_idx[ks]]
                                if m == 1
                                    p_c = nk > 0.0 ? min(1.0, (n_act * (n_act - 1.0)) / (nk * (nk + 1.0))) : 1.0
                                else
                                    sq = sum_q_buf[ks]; sq2 = sum_q2_buf[ks]
                                    p_c = nk > 0.0 ? min(1.0, max(0.0, sq * sq - sq2) / (nk * (nk + 1.0))) : 1.0
                                end
                                theta_vec[r_i] = max(0.0, 1.0 - p_c)
                            elseif rx.role == ROLE_TRANSMISSION && !rx.same_deme && n_act >= 1 && m > 1
                                ks = rx.src_deme
                                kd = rx.dst_deme
                                ns = max(1.0, X_old[inf_idx[ks]])
                                nd = max(1.0, X_old[inf_idx[kd]] + 1.0)
                                sq = sum_q_buf[ks]; sq2 = sum_q2_buf[ks]
                                pairs_s = max(0.0, sq * sq - sq2)
                                theta_vec[r_i] = max(0.0, 1.0 + (sq - sum_q_buf[kd]) / nd - pairs_s / (nd * ns))
                            elseif rx.role == ROLE_MIGRATION && n_act >= 1 && m > 1
                                ks = rx.src_deme
                                kd = rx.dst_deme
                                nd = max(1.0, X_old[inf_idx[kd]] + 1.0)
                                theta_vec[r_i] = max(0.0, 1.0 + (sum_q_buf[ks] - sum_q_buf[kd]) / nd)
                            end
                        end

                        sub_ll = _rb_cle_lineage_step!(
                            Q, A_buf, u_buf, model, X_old, a_raw, pvec, active_slots, h;
                            sum_q_buf = (m > 1 && n_act > 0) ? sum_q_buf : nothing,
                            sum_q2_buf = (m > 1 && n_act > 0) ? sum_q2_buf : nothing,
                            ell_out = ell_buf,
                            pade_bufs = m >= 3 ? pade_bufs : nothing,
                        )
                        if !isfinite(sub_ll)
                            live = false
                            break
                        end
                        ll_inc += sub_ll

                        if use_mg_bridge
                            _mg_eval_score!(g_score, mg, model, X_old, ell_buf, t_mid)
                            eta_norm2 = 0.0
                            for r_i in 1:n_rxns
                                ar = a_raw[r_i]
                                ar_eff = ar > 0.0 ? ar * theta_vec[r_i] : 0.0
                                if ar_eff > 0.0
                                    rx = rxns[r_i]
                                    dv = 0.0
                                    for (si, st) in rx.nz_stoich
                                        dv += st * g_score[si]
                                    end
                                    e_r = sqrt(ar_eff) * dv
                                    eta_vec[r_i] = e_r
                                    eta_norm2 += e_r * e_r
                                else
                                    eta_vec[r_i] = 0.0
                                end
                            end
                            cap_eff = min(mg.eta_cap, eta_max)
                            if eta_norm2 > cap_eff * cap_eff
                                sc_e = cap_eff / sqrt(eta_norm2)
                                for r_i in 1:n_rxns
                                    eta_vec[r_i] *= sc_e
                                end
                            end
                        elseif twist_strength > 0.0 && !isnothing(dg)
                            for k in 1:m
                                log_g_buf[k] = _interp_log_g(dg, k, t_mid)
                            end
                        end

                        for r_i in 1:n_rxns
                            ar = a_raw[r_i]
                            ar > 0.0 || continue
                            rx = rxns[r_i]
                            ar_eff = ar * theta_vec[r_i]
                            ar_eff > 0.0 || continue
                            sq_ar = sqrt(ar_eff)

                            η = 0.0
                            if use_mg_bridge
                                η = eta_vec[r_i]
                            elseif twist_strength > 0.0 && !isnothing(dg)
                                dv = 0.0
                                for k in 1:m
                                    νk = rx.net_stoich[inf_idx[k]]
                                    if νk != 0
                                        xk = X_old[inf_idx[k]]
                                        ℓk = ell_buf[k]
                                        excess_frac = max(0.0, xk - ℓk) / (xk + 2.0)
                                        gap = max(0.5, xk - ℓk)
                                        barrier = (ℓk > 0.0 && gap < 6.0) ? (0.4 / (gap + 0.5)) : 0.0
                                        dv += νk * (0.5 * excess_frac * log_g_buf[k] + barrier)
                                    end
                                end
                                η = clamp(twist_strength * sq_ar * dv, -eta_max, eta_max)
                            end

                            z = (isnothing(noise) || s_i > noise.n_substeps) ? randn(prng) : noise.Z_cle[r_i, s_i, ev_i, p]
                            if η != 0.0
                                ll_inc += -η * sqh * z - 0.5 * η * η * h
                            end
                            dN = ar_eff * h + sq_ar * (η * h + sqh * z)
                            for (si, st) in rx.nz_stoich
                                X[si] += st * dN
                            end
                            # Accumulate signed diffusion increment so E[flux] stays unbiased and
                            # convergent as h -> 0 (clamp nonnegativity once at end of bin, not per substep)
                            if in_case && !isnothing(case_data) && rx.role == case_data.count_role
                                flux_arr[p] += dN
                            end
                        end

                        for si in 1:n_sp
                            if X[si] < 0.0
                                X[si] = 0.0
                                n_cle_clips += 1
                            end
                        end
                        cle_floor_tol = (m == 1) ? 1e-6 : 0.5
                        for k in 1:m
                            if X[inf_idx[k]] < ell_buf[k] - cle_floor_tol
                                live = false
                                break
                            end
                        end
                        live || break
                        # Bidirectional mid-interval CLE -> exact_jump re-entry when a compartment drops
                        # below 0.8 * hybrid_threshold (hysteresis prevents boundary chattering)
                        if mode == :hybrid && s_i < n_sub && n_handoffs_int < 16 && (isnothing(noise) || allow_extra_substeps)
                            min_inf_cle = Inf
                            for k in 1:m
                                xk_c = X[inf_idx[k]]
                                xk_c < min_inf_cle && (min_inf_cle = xk_c)
                            end
                            if min_inf_cle < cle_reentry_thresh
                                t_cur = t_cur + s_i * h
                                use_cle = false
                                n_hybrid_handoffs += 1
                                n_handoffs_int += 1
                                reentered_ssa = true
                                break
                            end
                        end
                    end
                    if live && !reentered_ssa
                        t_cur = tf_int
                    end
                end
                end # while live && t_cur < tf_int - 1e-15
                !live && (n_deaths_interval += 1)
            end

            # End-of-interval zero-tip rho-pulse survival (e.g. pulse at tree.tf with 0 tips)
            if live && rho_end_idx > 0 && !isnothing(rho_pulses)
                rp_end = rho_pulses[rho_end_idx]
                for k in 1:m
                    ρk = _rho_for_deme(rp_end, k)
                    ρk > 0.0 || continue
                    n_unsamp = max(0.0, X[inf_idx[k]])
                    if ρk >= 1.0
                        if n_unsamp > 1e-6
                            live = false
                            break
                        end
                    elseif n_unsamp > 0.0
                        ll_inc += n_unsamp * log1p(-ρk)
                    end
                end
                !live && (n_deaths_sample += 1)
            end

            # End-of-bin epidemiological case-count observation likelihood
            if live && case_bin_end > 0 && !isnothing(case_data)
                p_rep = case_data.reporting_param_idx > 0 ? pvec[case_data.reporting_param_idx] : case_data.reporting_rate
                if !isfinite(p_rep) || p_rep < 0.0
                    live = false
                else
                    μ_c = p_rep * max(0.0, flux_arr[p])
                    y_c = case_data.counts[case_bin_end]
                    if μ_c <= 0.0
                        if y_c > 0
                            live = false
                        end
                    elseif case_data.obs_model === :poisson
                        ll_inc += logpdf(Poisson(μ_c), y_c)
                    else
                        r_nb = case_data.dispersion
                        p_nb = clamp(r_nb / (r_nb + μ_c), 1e-15, 1.0 - 1e-15)
                        ll_inc += logpdf(NegativeBinomial(r_nb, p_nb), y_c)
                    end
                end
                flux_arr[p] = 0.0
            end

            if live && isfinite(ll_inc)
                if use_mg_twist
                    new_lp = _mg_eval_log_psi(mg, model, ev_i, ev.tend, X, Q, active_slots, is_last_ev)
                    ll_inc += new_lp - log_psi[p]
                    log_psi[p] = new_lp
                end
                logw[p] += ll_inc
            else
                logw[p] = -Inf
                log_psi[p] = 0.0
                flux_arr[p] = 0.0
                for k in 1:m
                    rho_sampled_k[k, p] = 0.0
                end
                total_deaths += 1
            end
        end
    return (total_deaths, n_deaths_root, n_deaths_branch, n_deaths_sample, n_deaths_interval, n_hybrid_handoffs, n_cle_clips, n_bk_binding_jumps)
end

# Function barrier for threaded particle dispatch so X_arr/Q_arr/was_cle/flux_arr/rho_sampled_k
# are never captured and Core.Box'd inside _run_rb_pf_core across resampling buffer swaps.
function _dispatch_particle_chunks!(
    Np::Int,
    n_chunks::Int,
    chunk_stats::Vector{NTuple{8, Int}},
    chunk_scratches::Vector{_RBParticleScratch},
    ev_i::Int,
    ev::MGPEvent,
    is_last_ev::Bool,
    model::StochasticPhyloModel,
    pvec_ev::PV,
    X_arr::Matrix{Float64},
    Q_arr::Array{Float64, 3},
    logw::Vector{Float64},
    log_psi::Vector{Float64},
    was_cle::Vector{Bool},
    flux_arr::Vector{Float64},
    rho_sampled_k::Matrix{Float64},
    tr_rx_indices::Vector{Int},
    uninf_idx::Int,
    dg::DG,
    lg::LG,
    mg::MG,
    noise::NZ,
    has_z_branch::Bool,
    rng::RNG,
    part_rngs::PR,
    mode::Symbol,
    hybrid_threshold::Float64,
    twist_strength::Float64,
    dt_max::Float64,
    n_cle_substeps::Int,
    rho_pulses::RP,
    r_idx::Int,
    r_last::Bool,
    r_end::Int,
    case_data::CD,
    c_in::Bool,
    c_end::Int,
    allow_extra_substeps::Bool,
    ssa_crn::CRN=nothing,
    lineage_mode::Symbol=:marginal,
    rare_deme_threshold::Int=4,
    discrete_guide_strength::Float64=1.0,
) where {PV<:Union{Vector{Float64}, Matrix{Float64}}, DG, LG, MG, NZ, PR, RP, CD, RNG<:AbstractRNG, CRN}
    base_sz, rem_sz = divrem(Np, n_chunks)
    Threads.@threads :dynamic for ci in 1:n_chunks
        p_lo = (ci - 1) * base_sz + min(ci - 1, rem_sz) + 1
        p_hi = p_lo + base_sz + (ci <= rem_sz ? 1 : 0) - 1
        chunk_stats[ci] = _propagate_particle_chunk!(
            p_lo, p_hi, ev_i, ev, is_last_ev, model, pvec_ev, X_arr, Q_arr, logw, log_psi, was_cle,
            flux_arr, rho_sampled_k,
            tr_rx_indices, uninf_idx, dg, lg, mg, noise, has_z_branch,
            chunk_scratches[ci], rng, part_rngs,
            mode, hybrid_threshold, twist_strength, dt_max, n_cle_substeps,
            rho_pulses, r_idx, r_last, r_end, case_data, c_in, c_end, allow_extra_substeps,
            ssa_crn, lineage_mode, rare_deme_threshold, discrete_guide_strength,
        )
    end
    return nothing
end

function _run_rb_pf_core(
    model::StochasticPhyloModel,
    tree::MGPTree,
    u0_f::Vector{Float64},
    pvec::Vector{Float64},
    ws::RBParticleFilterWorkspace,
    dg::DG,
    lg::LG,
    mg::MG,
    noise::NZ,
    rng::RNG,
    Np::Int,
    mode::Symbol,
    hybrid_threshold::Float64,
    twist_strength::Float64,
    dt_max::Float64,
    n_cle_substeps::Int,
    resample_threshold::Float64,
    resample_events::RE,
    sort_resample::Bool,
    sort_mode::Symbol,
    sort_scale::Symbol,
    parallel::Bool,
    record_ess::Bool,
    skyline::SK,
    rho_pulses::RP,
    case_data::CD,
    allow_extra_substeps::Bool,
    t_start::UInt64,
    ssa_crn::CRN=nothing,
    event_seeds::Union{Nothing, Vector{UInt64}}=nothing,
    restore_snap::Union{Nothing, PFEventSnapshot}=nothing,
    save_ckpt::Union{Nothing, PFPrefixCheckpoint}=nothing,
    lineage_mode::Symbol=:marginal,
    warn_bk::Bool=true,
    rare_deme_threshold::Int=4,
    discrete_guide_strength::Float64=1.0,
) where {DG, LG, MG, NZ, RE, SK, RP, CD, RNG<:AbstractRNG, CRN}
    n_sp = model.n_species
    m = model.n_demes
    inf_idx = model.infected_idx
    n_ev = length(tree.events)
    tr_rx_indices = ws.tr_rx_indices

    X_arr = ws.X_arr
    X_new = ws.X_new
    Q_arr = ws.Q_arr
    Q_new = ws.Q_new
    logw = ws.logw
    w = ws.w
    w_sorted = ws.w_sorted
    anc = ws.anc
    ord = ws.ord
    sort_keys = ws.sort_keys
    sort_keys_u32 = ws.sort_keys_u32
    ess_trace = ws.ess_trace
    was_cle = ws.was_cle
    was_cle_new = ws.was_cle_new
    flux_arr = ws.flux_arr
    flux_new = ws.flux_new
    rho_sampled_k = ws.rho_sampled_k
    rho_sampled_new = ws.rho_sampled_new
    log_psi = ws.log_psi
    log_psi_new = ws.log_psi_new
    has_z_branch = !isnothing(noise) && !isempty(noise.Z_branch)

    uninf_idx = 0
    for si in 1:n_sp
        if !(si in inf_idx)
            uninf_idx = si
            break
        end
    end

    start_ev = 1
    init_total_ll = 0.0
    if !isnothing(restore_snap)
        start_ev = restore_snap.ev_i + 1
        init_total_ll = restore_snap.total_ll
        @inbounds for p in 1:Np
            for i in 1:n_sp
                X_arr[i, p] = restore_snap.X_arr[i, p]
            end
            logw[p] = restore_snap.logw[p]
            log_psi[p] = restore_snap.log_psi[p]
            was_cle[p] = restore_snap.was_cle[p]
            flux_arr[p] = restore_snap.flux_arr[p]
            for k in 1:m
                rho_sampled_k[k, p] = restore_snap.rho_sampled_k[k, p]
            end
        end
        if m > 1
            fill!(Q_arr, 0.0)
            n_sl_copy = min(size(Q_arr, 2), size(restore_snap.Q_arr, 2))
            copyto!(view(Q_arr, 1:m, 1:n_sl_copy, 1:Np), view(restore_snap.Q_arr, 1:m, 1:n_sl_copy, 1:Np))
        else
            fill!(Q_arr, 1.0)
        end
    else
        @inbounds for p in 1:Np
            for i in 1:n_sp
                X_arr[i, p] = u0_f[i]
            end
            logw[p] = 0.0
            log_psi[p] = 0.0
            was_cle[p] = false
            flux_arr[p] = 0.0
        end
        fill!(Q_arr, m == 1 ? 1.0 : 0.0)
        if !isnothing(rho_pulses)
            fill!(rho_sampled_k, 0.0)
        end
    end

    # Precompute event-level rho-pulse and case-count bin indices (zero alloc when unused)
    ev_rho_idx = nothing
    ev_rho_is_last = nothing
    ev_rho_end_idx = nothing
    if !isnothing(rho_pulses) && !isempty(rho_pulses)
        ev_rho_idx = zeros(Int, n_ev)
        ev_rho_is_last = falses(n_ev)
        ev_rho_end_idx = zeros(Int, n_ev)
        for (r_i, rp) in enumerate(rho_pulses)
            last_match = 0
            for (ei, ev) in enumerate(tree.events)
                if abs(ev.tbeg - rp.time) <= 1e-9 &&
                   (ev.type == MGP_TERMINAL_SAMPLE || ev.type == MGP_INLINE_SAMPLE || ev.type == MGP_EPOCH)
                    ev_rho_idx[ei] = r_i
                    last_match = ei
                end
            end
            if last_match > 0
                ev_rho_is_last[last_match] = true
            else
                # Zero-tip pulse landing on tree.tf (or interval endpoint with no event starting at rp.time)
                for ei in n_ev:-1:1
                    ev = tree.events[ei]
                    if abs(ev.tend - rp.time) <= 1e-9
                        ev_rho_end_idx[ei] = r_i
                        break
                    end
                end
            end
        end
    end

    ev_in_case = nothing
    ev_case_bin_end = nothing
    if !isnothing(case_data)
        ev_in_case = falses(n_ev)
        ev_case_bin_end = zeros(Int, n_ev)
        edges = case_data.t_edges
        n_bins = length(case_data.counts)
        for b in 1:n_bins
            eb0 = edges[b]
            eb1 = edges[b + 1]
            # Only score bins contained within [tree.t0, tree.tf]
            (eb0 >= tree.t0 - 1e-9 && eb1 <= tree.tf + 1e-9) || continue
            last_in_bin = 0
            for (ei, ev) in enumerate(tree.events)
                if ev.tbeg >= eb0 - 1e-9 && ev.tend <= eb1 + 1e-9 &&
                   (ev.tend > ev.tbeg + 1e-12 || ev.tbeg < eb1 - 1e-9 || (b == n_bins && abs(ev.tend - eb1) <= 1e-9))
                    ev_in_case[ei] = true
                    if abs(ev.tend - eb1) <= 1e-9
                        last_in_bin = ei
                    end
                end
            end
            if last_in_bin > 0
                ev_case_bin_end[last_in_bin] = b
            end
        end
    end

    # When parallel=true (and actually using multiple threads), use deterministic per-particle RNGs
    # so results are strictly thread-count-independent. Only allocate when use_par is true so single-threaded
    # runs never bypass event-local seed reconstruction.
    use_par = parallel && Threads.nthreads() > 1 && Np >= 8
    part_rngs = use_par ? _ensure_particle_rngs!(ws, Np, rand(rng, UInt64)) : nothing
    n_chunks = use_par ? min(Threads.nthreads(), Np) : 1
    chunk_scratches = use_par ? _ensure_thread_scratches!(ws, n_chunks) : nothing
    chunk_stats = use_par ? Vector{NTuple{8, Int}}(undef, n_chunks) : nothing

    total_ll = init_total_ll
    total_deaths = 0
    n_deaths_root = 0
    n_deaths_branch = 0
    n_deaths_sample = 0
    n_deaths_interval = 0
    n_hybrid_handoffs = 0
    n_cle_clips = 0
    n_bk_binding_jumps = 0
    n_resamples = 0
    n_ess_recorded = 0

    for ev_i in start_ev:n_ev
        ev = tree.events[ev_i]
        ev_rng = isnothing(event_seeds) ? rng : StableRNGs.StableRNG(event_seeds[ev_i])
        ev_part_rngs = (use_par && !isnothing(event_seeds)) ? _ensure_particle_rngs!(ws, Np, rand(ev_rng, UInt64)) : part_rngs
        active_slots = ev.active_slots
        n_act = length(active_slots)
        pvec_ev = isnothing(skyline) ? pvec : skyline_params_at(skyline, ev.tbeg)
        r_idx = isnothing(ev_rho_idx) ? 0 : ev_rho_idx[ev_i]
        r_last = isnothing(ev_rho_is_last) ? false : ev_rho_is_last[ev_i]
        r_end = isnothing(ev_rho_end_idx) ? 0 : ev_rho_end_idx[ev_i]
        c_in = isnothing(ev_in_case) ? false : ev_in_case[ev_i]
        c_end = isnothing(ev_case_bin_end) ? 0 : ev_case_bin_end[ev_i]

        is_last = (ev_i == n_ev)
        if use_par
            _dispatch_particle_chunks!(
                Np, n_chunks, chunk_stats, chunk_scratches,
                ev_i, ev, is_last, model, pvec_ev, X_arr, Q_arr, logw, log_psi, was_cle,
                flux_arr, rho_sampled_k,
                tr_rx_indices, uninf_idx, dg, lg, mg, noise, has_z_branch,
                ev_rng, ev_part_rngs,
                mode, hybrid_threshold, twist_strength, dt_max, n_cle_substeps,
                rho_pulses, r_idx, r_last, r_end, case_data, c_in, c_end, allow_extra_substeps,
                ssa_crn, lineage_mode, rare_deme_threshold, discrete_guide_strength,
            )
            for ci in 1:n_chunks
                d_t, d_r, d_b, d_s, d_i, n_ho, n_cl, n_bk = chunk_stats[ci]
                total_deaths += d_t
                n_deaths_root += d_r
                n_deaths_branch += d_b
                n_deaths_sample += d_s
                n_deaths_interval += d_i
                n_hybrid_handoffs += n_ho
                n_cle_clips += n_cl
                n_bk_binding_jumps += n_bk
            end
        else
            d_t, d_r, d_b, d_s, d_i, n_ho, n_cl, n_bk = _propagate_particle_chunk!(
                1, Np, ev_i, ev, is_last, model, pvec_ev, X_arr, Q_arr, logw, log_psi, was_cle,
                flux_arr, rho_sampled_k,
                tr_rx_indices, uninf_idx, dg, lg, mg, noise, has_z_branch,
                ws.serial_scratch, ev_rng, ev_part_rngs,
                mode, hybrid_threshold, twist_strength, dt_max, n_cle_substeps,
                rho_pulses, r_idx, r_last, r_end, case_data, c_in, c_end, allow_extra_substeps,
                ssa_crn, lineage_mode, rare_deme_threshold, discrete_guide_strength,
            )
            total_deaths += d_t
            n_deaths_root += d_r
            n_deaths_branch += d_b
            n_deaths_sample += d_s
            n_deaths_interval += d_i
            n_hybrid_handoffs += n_ho
            n_cle_clips += n_cl
            n_bk_binding_jumps += n_bk
        end

        lse = _pf_logsumexp(@view logw[1:Np])
        if !isfinite(lse)
            rt = (time_ns() - t_start) / 1e6
            et_dead = record_ess ? copy(view(ess_trace, 1:n_ess_recorded)) : Float64[]
            diag_dead = PFDiagnostics(n_deaths_root, n_deaths_branch, n_deaths_sample, n_deaths_interval,
                                      n_hybrid_handoffs, n_cle_clips, n_resamples / max(1, n_ev - 1),
                                      n_bk_binding_jumps)
            if warn_bk && lineage_mode === :discrete && m > 1
                @warn "Multi-deme `lineage_mode = :discrete` suffered total particle collapse (loglik = -Inf; branch deaths = $n_deaths_branch, sample deaths = $n_deaths_sample). Consider increasing `Np`, or for large/homochronous trees with well-populated compartments (fixed or tightly constrained stage-exit rates), use `lineage_mode = :marginal`. Pass `warn_bk = false` to silence." maxlog = 1
            end
            return PFResult(-Inf, et_dead, 0.0, 0.0, 0.0, total_deaths, n_resamples, rt, Np,
                            "Catalyst_RBPF_$(mode)_$(lineage_mode)", diag_dead)
        end

        sw2 = 0.0
        @inbounds for p in 1:Np
            wp = exp(logw[p] - lse)
            w[p] = wp
            sw2 += wp * wp
        end
        ess = 1.0 / sw2
        n_ess_recorded = ev_i
        ess_trace[ev_i] = ess

        in_mid_rho = (r_idx > 0 && !r_last)
        do_resamp = if is_last
            true
        elseif in_mid_rho
            false
        elseif !isnothing(resample_events)
            resample_events[ev_i]
        else
            ess < resample_threshold * Np
        end
        if do_resamp
            total_ll += lse - log(Np)
            if !is_last
                u0_r = !isnothing(noise) ? _pf_normcdf(noise.Z_resamp[ev_i]) : (!isnothing(ssa_crn) ? _pf_normcdf(ssa_crn.Z_resamp[ev_i]) : rand(ev_rng))
                if sort_resample
                    if m == 2 && sort_mode === :hilbert
                        i1, i2 = inf_idx[1], inf_idx[2]
                        if sort_scale === :xref && !isnothing(dg)
                            xr1 = max(1.0, _interp_x_ref(dg, i1, ev.tend))
                            xr2 = max(1.0, _interp_x_ref(dg, i2, ev.tend))
                            half1 = max(4.0, 4.0 * sqrt(xr1))
                            half2 = max(4.0, 4.0 * sqrt(xr2))
                            lo1 = max(0.0, xr1 - half1); hi1 = xr1 + half1
                            lo2 = max(0.0, xr2 - half2); hi2 = xr2 + half2
                        else
                            lo1 = Inf; hi1 = -Inf; lo2 = Inf; hi2 = -Inf
                            @inbounds for p in 1:Np
                                x1 = X_arr[i1, p]; x2 = X_arr[i2, p]
                                x1 < lo1 && (lo1 = x1); x1 > hi1 && (hi1 = x1)
                                x2 < lo2 && (lo2 = x2); x2 > hi2 && (hi2 = x2)
                            end
                        end
                        s1 = hi1 > lo1 ? 65535.0 / (hi1 - lo1) : 0.0
                        s2 = hi2 > lo2 ? 65535.0 / (hi2 - lo2) : 0.0
                        @inbounds for p in 1:Np
                            ix = clamp(round(Int, (X_arr[i1, p] - lo1) * s1), 0, 65535)
                            iy = clamp(round(Int, (X_arr[i2, p] - lo2) * s2), 0, 65535)
                            sort_keys_u32[p] = _hilbert_index_2d(ix, iy)
                            ord[p] = p
                        end
                        sortperm!(@view(ord[1:Np]), @view(sort_keys_u32[1:Np]))
                    else
                        @inbounds for p in 1:Np
                            sk = 0.0
                            for k in 1:m
                                sk += X_arr[inf_idx[k], p]
                            end
                            sort_keys[p] = sk
                            ord[p] = p
                        end
                        sortperm!(@view(ord[1:Np]), @view(sort_keys[1:Np]))
                    end
                    @inbounds for i in 1:Np
                        w_sorted[i] = w[ord[i]]
                    end
                    _pf_systematic_resample!(anc, w_sorted, u0_r, Np)
                    @inbounds for p in 1:Np
                        a = ord[anc[p]]
                        was_cle_new[p] = was_cle[a]
                        flux_new[p] = flux_arr[a]
                        log_psi_new[p] = log_psi[a]
                        for k in 1:m
                            rho_sampled_new[k, p] = rho_sampled_k[k, a]
                        end
                        for i in 1:n_sp
                            X_new[i, p] = X_arr[i, a]
                        end
                        if m > 1
                            for j in 1:n_act
                                sl = active_slots[j]
                                for k in 1:m
                                    Q_new[k, sl, p] = Q_arr[k, sl, a]
                                end
                            end
                        end
                    end
                else
                    _pf_systematic_resample!(anc, w, u0_r, Np)
                    @inbounds for p in 1:Np
                        a = anc[p]
                        was_cle_new[p] = was_cle[a]
                        flux_new[p] = flux_arr[a]
                        log_psi_new[p] = log_psi[a]
                        for k in 1:m
                            rho_sampled_new[k, p] = rho_sampled_k[k, a]
                        end
                        for i in 1:n_sp
                            X_new[i, p] = X_arr[i, a]
                        end
                        if m > 1
                            for j in 1:n_act
                                sl = active_slots[j]
                                for k in 1:m
                                    Q_new[k, sl, p] = Q_arr[k, sl, a]
                                end
                            end
                        end
                    end
                end
                X_arr, X_new = X_new, X_arr
                if m > 1
                    Q_arr, Q_new = Q_new, Q_arr
                end
                was_cle, was_cle_new = was_cle_new, was_cle
                flux_arr, flux_new = flux_new, flux_arr
                rho_sampled_k, rho_sampled_new = rho_sampled_new, rho_sampled_k
                log_psi, log_psi_new = log_psi_new, log_psi
                ws.X_arr, ws.X_new = X_arr, X_new
                if m > 1
                    ws.Q_arr, ws.Q_new = Q_arr, Q_new
                end
                ws.was_cle, ws.was_cle_new = was_cle, was_cle_new
                ws.flux_arr, ws.flux_new = flux_arr, flux_new
                ws.rho_sampled_k, ws.rho_sampled_new = rho_sampled_k, rho_sampled_new
                ws.log_psi, ws.log_psi_new = log_psi, log_psi_new
                @inbounds for p in 1:Np
                    logw[p] = 0.0
                end
                n_resamples += 1
            end
        end
        if !isnothing(save_ckpt) && ev_i < n_ev && (ev_i % save_ckpt.stride == 0)
            q_copy = m > 1 ? copy(view(Q_arr, 1:m, 1:tree.max_slots, 1:Np)) : zeros(Float64, 1, 1, 1)
            push!(save_ckpt.snapshots, PFEventSnapshot(
                ev_i,
                total_ll,
                copy(view(X_arr, 1:n_sp, 1:Np)),
                q_copy,
                copy(view(logw, 1:Np)),
                copy(view(log_psi, 1:Np)),
                copy(view(was_cle, 1:Np)),
                copy(view(flux_arr, 1:Np)),
                copy(view(rho_sampled_k, 1:m, 1:Np)),
            ))
        end
    end

    rt = (time_ns() - t_start) / 1e6
    surv = 1.0 - total_deaths / (Np * max(1, n_ev))
    mname = "Catalyst_RBPF_$(mode)_$(lineage_mode)" * (!isnothing(mg) ? "_sc_$(mg.bridge_mode)" : (twist_strength > 0.0 ? "_twisted" : "_untwisted"))
    min_e = Inf
    sum_e = 0.0
    @inbounds for i in 1:n_ess_recorded
        ei = ess_trace[i]
        ei < min_e && (min_e = ei)
        sum_e += ei
    end
    mean_e = n_ess_recorded > 0 ? sum_e / n_ess_recorded : 0.0
    min_e = n_ess_recorded > 0 ? min_e : 0.0
    et = record_ess ? copy(view(ess_trace, 1:n_ess_recorded)) : Float64[]
    diag = PFDiagnostics(n_deaths_root, n_deaths_branch, n_deaths_sample, n_deaths_interval,
                         n_hybrid_handoffs, n_cle_clips, n_resamples / max(1, n_ev - 1),
                         n_bk_binding_jumps)
    if warn_bk && lineage_mode === :marginal && m > 1 && n_bk_binding_jumps >= max(4, 2 * Np)
        avg_bk = round(n_bk_binding_jumps / max(1, Np); digits = 1)
        @warn "Multi-deme `lineage_mode = :marginal` encountered frequent low-compartment capacity-binding jumps ($(avg_bk)/particle with n_k ≤ 1 and ℓ ≥ 2), where Boyen–Koller assumed-density factorization can inflate log-likelihoods (e.g. stiff-σ / E → 0 cycles). For strictly exact multi-deme inference (especially with free stage-exit rates), use `mode = :exact_jump, lineage_mode = :discrete` (or constrain priors so infected compartments stay populated). Pass `warn_bk = false` to silence." maxlog = 1
    end
    return PFResult(total_ll, et, min_e, mean_e, surv, total_deaths, n_resamples, rt, Np, mname, diag)
end


"""
    run_rb_pf(model::StochasticPhyloModel, tree::PhyloTree, u0, params; t0=0.0, tf=nothing, kwargs...) -> PFResult

Convenience dispatch converting a native `Phylodynamics.PhyloTree` via `mgp_tree`
before running the Catalyst marginal-lineage guided particle filter.
"""
function run_rb_pf(
    model::StochasticPhyloModel,
    tree::PhyloTree,
    u0,
    params=nothing;
    t0::Real=0.0,
    tf::Union{Nothing, Real}=nothing,
    kwargs...,
)
    return run_rb_pf(model, mgp_tree(tree; t0=t0, tf=tf), u0, params; kwargs...)
end


"""
    pf_loglik_seeded!(ws, model::StochasticPhyloModel, tree::MGPTree, u0, params, seed::UInt64;
                      Np=256, mode=:exact_jump, extra_ev_cap=0, kwargs...) -> (loglik::Float64, ws)

Evaluate `run_rb_pf` deterministically from a `StableRNG(seed)` while rebinding `ws`
to `tree` (growing workspace capacity only if needed). Identical `(model, tree, u0, params, seed)`
inputs always produce bit-identical log-likelihood estimates, making this safe for
pseudo-marginal verification (`verify_cache`), checkpointing, and delayed-acceptance MCMC.
"""
function pf_loglik_seeded!(
    ws::Union{Nothing, RBParticleFilterWorkspace},
    model::StochasticPhyloModel,
    tree::MGPTree,
    u0,
    params,
    seed::UInt64;
    Np::Int=256,
    mode::Symbol=:exact_jump,
    extra_ev_cap::Int=0,
    skyline::Union{Nothing, SkylineSchedule}=nothing,
    rho_pulses::Union{Nothing, Vector{RhoSamplePulse}}=nothing,
    case_data::Union{Nothing, CaseCountData}=nothing,
    use_sc_bridge::Bool=false,
    sc_bridge_mode::Symbol=:riccati,
    sc_bridge_strength::Float64=(sc_bridge_mode === :none ? 0.0 : 0.6),
    sc_barrier_strength::Float64=(sc_bridge_mode === :none ? 0.0 : 0.5),
    sc_guide::Union{Nothing, SCBridgeGuide}=nothing,
    kwargs...,
)::Tuple{Float64, RBParticleFilterWorkspace}
    extra_times = _collect_extra_epoch_times(skyline, rho_pulses, case_data)
    tree_eff = isempty(extra_times) ? tree : inject_epoch_events(tree, extra_times)
    ws_use = if isnothing(ws) || ws.Np < Np
        RBParticleFilterWorkspace(
            model, tree_eff, Np;
            extra_ev_cap = max(extra_ev_cap, 8),
            max_slots_cap = max(tree_eff.max_slots, tree_eff.n_terminal + tree_eff.n_roots + 2),
        )
    else
        rebind_tree!(ws, model, tree_eff; extra_ev_cap = extra_ev_cap)
    end
    sc_use = if !isnothing(sc_guide)
        sc_guide
    elseif use_sc_bridge
        build_sc_bridge_guide(
            model, tree_eff, u0, params;
            skyline = skyline,
            bridge_mode = sc_bridge_mode,
            bridge_strength = sc_bridge_strength,
            barrier_strength = sc_barrier_strength,
        )
    else
        nothing
    end
    rng = StableRNGs.StableRNG(seed)
    res = run_rb_pf(
        model, tree_eff, u0, params;
        Np = Np,
        mode = mode,
        skyline = skyline,
        rho_pulses = rho_pulses,
        case_data = case_data,
        sc_guide = sc_use,
        workspace = ws_use,
        rng = rng,
        _tree_prepared = true,
        kwargs...,
    )
    ll = isfinite(res.loglik) ? res.loglik : -Inf
    return (ll, ws_use)
end


"""
    pf_loglik_prefix!(ws, prev_ckpt, model::StochasticPhyloModel, tree::MGPTree, u0, params,
                      seed::UInt64; Np=256, mode=:exact_jump, stride=0,
                      extra_ev_cap=0, skyline=nothing, rho_pulses=nothing,
                      case_data=nothing, kwargs...) -> (loglik::Float64, ws, new_ckpt, k_reused::Int)

Exact prefix-checkpointed particle filter evaluation using per-event independent RNG seeds.

Given a previous checkpoint `prev_ckpt` (from the accepted MCMC state `x`) and a proposed
`(tree, u0, params)` state `y`:
1. Computes the symmetric longest unchanged prefix `k_reused = pf_prefix_match_index(...)`.
2. Reuses `prev_ckpt.event_seeds[1:k_reused]` and the saved particle snapshot at `k_reused`,
   and draws fresh independent per-event seeds (deterministically from `seed`) for events
   `(k_reused + 1):n_ev` — a strictly reversible partial noise refresh!
3. Propagates particles ONLY from `ev_i = k_reused + 1` to `n_ev`, returning the bit-identical
   log-likelihood of a full PF run with the combined seed vector `new_ckpt.event_seeds`.
"""
function pf_loglik_prefix!(
    ws::Union{Nothing, RBParticleFilterWorkspace},
    prev_ckpt::Union{Nothing, PFPrefixCheckpoint},
    model::StochasticPhyloModel,
    tree::MGPTree,
    u0,
    params,
    seed::UInt64;
    Np::Int=256,
    mode::Symbol=:exact_jump,
    lineage_mode::Symbol=(mode === :hybrid ? :adaptive : :marginal),
    guide_mode::Symbol=:backward,
    stride::Int=0,
    extra_ev_cap::Int=0,
    skyline::Union{Nothing, SkylineSchedule}=nothing,
    rho_pulses::Union{Nothing, Vector{RhoSamplePulse}}=nothing,
    case_data::Union{Nothing, CaseCountData}=nothing,
    use_sc_bridge::Bool=false,
    sc_bridge_mode::Symbol=:riccati,
    sc_bridge_strength::Float64=(sc_bridge_mode === :none ? 0.0 : 0.6),
    sc_barrier_strength::Float64=(sc_bridge_mode === :none ? 0.0 : 0.5),
    sc_guide::Union{Nothing, SCBridgeGuide}=nothing,
    force_full_replay::Bool=false,
    override_event_seeds::Union{Nothing, Vector{UInt64}}=nothing,
    kwargs...,
)::Tuple{Float64, RBParticleFilterWorkspace, PFPrefixCheckpoint, Int}
    u0_f = u0 isa Vector{Float64} ? copy(u0) : (u0 isa AbstractVector ? Float64.(u0) : pack_state(model, u0))
    pv_f = isnothing(params) ? Float64[] : (params isa Vector{Float64} ? copy(params) : (params isa AbstractVector ? Float64.(params) : pack_params(model, params)))

    extra_times = _collect_extra_epoch_times(skyline, rho_pulses, case_data)
    tree_eff = isempty(extra_times) ? tree : inject_epoch_events(tree, extra_times)
    n_ev = length(tree_eff.events)

    ws_use = if isnothing(ws) || ws.Np < Np
        RBParticleFilterWorkspace(
            model, tree_eff, Np;
            extra_ev_cap = max(extra_ev_cap, 8),
            max_slots_cap = max(tree_eff.max_slots, tree_eff.n_terminal + tree_eff.n_roots + 2),
        )
    else
        rebind_tree!(ws, model, tree_eff; extra_ev_cap = extra_ev_cap)
    end

    sc_use = if !isnothing(sc_guide)
        sc_guide
    elseif use_sc_bridge
        build_sc_bridge_guide(
            model, tree_eff, u0_f, pv_f;
            skyline = skyline,
            bridge_mode = sc_bridge_mode,
            bridge_strength = sc_bridge_strength,
            barrier_strength = sc_barrier_strength,
        )
    else
        nothing
    end

    # SCBridgeGuide uses full backward-in-time information on [t0, tf], so prefix reuse is
    # disabled whenever either prev_ckpt or the current call uses sc_guide. Also validate
    # model identity, full PF kwargs, derived aux-event flags, and override_event_seeds.
    m_key = _pf_model_key(model)
    c_key = _pf_config_key(kwargs)
    k_reused = (force_full_replay || !isnothing(sc_use)) ? 0 : pf_prefix_match_index(
        prev_ckpt, tree_eff, u0_f, pv_f, Np, mode;
        lineage_mode = lineage_mode, guide_mode = guide_mode,
        skyline = skyline, rho_pulses = rho_pulses, case_data = case_data,
        model_key = m_key, config_key = c_key,
        override_event_seeds = override_event_seeds,
    )

    ev_seeds = if !isnothing(override_event_seeds)
        length(override_event_seeds) == n_ev || throw(DimensionMismatch("override_event_seeds length mismatch"))
        copy(override_event_seeds)
    else
        s_vec = Vector{UInt64}(undef, n_ev)
        if k_reused > 0
            @inbounds for i in 1:k_reused
                s_vec[i] = prev_ckpt.event_seeds[i]
            end
        end
        seed_rng = StableRNGs.StableRNG(seed)
        @inbounds for i in (k_reused + 1):n_ev
            s_vec[i] = rand(seed_rng, UInt64)
        end
        s_vec
    end

    ev_keys = _mgp_event_keys_full(tree_eff, rho_pulses, case_data)
    has_aux, aux_k = _aux_data_key(skyline, rho_pulses, case_data)
    st_use = stride > 0 ? stride : ((model.n_demes == 1 || guide_mode === :causal) && n_ev <= 160 ? 1 : max(1, ceil(Int, sqrt(n_ev))))

    snaps = PFEventSnapshot[]
    restore_snap = nothing
    if k_reused > 0 && !isnothing(prev_ckpt)
        for sp in prev_ckpt.snapshots
            if sp.ev_i <= k_reused
                push!(snaps, sp)
                if sp.ev_i == k_reused
                    restore_snap = sp
                end
            end
        end
    end

    new_ckpt = PFPrefixCheckpoint(
        model.n_species, model.n_demes, Np, mode, lineage_mode, guide_mode,
        !isnothing(sc_use), m_key, c_key,
        u0_f, pv_f, tree_eff.t0, tree_eff.tf,
        has_aux, aux_k, ev_keys, ev_seeds, st_use, snaps, -Inf,
    )

    res = run_rb_pf(
        model, tree_eff, u0_f, pv_f;
        Np = Np,
        mode = mode,
        lineage_mode = lineage_mode,
        guide_mode = guide_mode,
        skyline = skyline,
        rho_pulses = rho_pulses,
        case_data = case_data,
        sc_guide = sc_use,
        workspace = ws_use,
        rng = StableRNGs.StableRNG(seed),
        _tree_prepared = true,
        _event_seeds = ev_seeds,
        _restore_snap = restore_snap,
        _save_ckpt = new_ckpt,
        kwargs...,
    )
    ll = isfinite(res.loglik) ? res.loglik : -Inf
    new_ckpt.loglik = ll
    return (ll, ws_use, new_ckpt, k_reused)
end

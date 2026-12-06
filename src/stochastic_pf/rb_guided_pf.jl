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
        a = eval_propensity(rx, u, pvec)
        if a > 0.0
            for i in 1:n_sp
                s = rx.net_stoich[i]
                if s != 0
                    du[i] += s * a
                end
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
    pvec::Vector{Float64},
)::Float64
    rate = rx.rate_param_idx > 0 ? pvec[rx.rate_param_idx] * rx.rate_scale : rx.rate_scale
    if rx.div_pop
        pop = pvec[rx.pop_param_idx]
        rate = pop > 0.0 ? rate / pop : 0.0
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
            rate = _per_capita_rate(rx, inf_idx[k], u_t, pvec)
            dg[k] += rate * (g[k] * g[j] - g[k])
        elseif rx.role == ROLE_MIGRATION
            k = rx.src_deme
            j = rx.dst_deme
            rate = _per_capita_rate(rx, inf_idx[k], u_t, pvec)
            dg[k] += rate * (g[j] - g[k])
        elseif rx.role == ROLE_REMOVAL
            k = rx.src_deme
            rate = _per_capita_rate(rx, inf_idx[k], u_t, pvec)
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
    tf::Float64,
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

    # Estimate stiffness scale (accounting for div_pop and bimolecular reactant scale at u0)
    max_rate = 0.0
    tot_u0 = 0.0
    @inbounds for i in 1:n_sp
        tot_u0 += max(0.0, u0[i])
    end
    @inbounds for rx in model.reactions
        r = rx.rate_param_idx > 0 ? abs(pvec[rx.rate_param_idx] * rx.rate_scale) : abs(rx.rate_scale)
        if rx.div_pop
            pop_val = rx.pop_param_idx > 0 ? pvec[rx.pop_param_idx] : max(1.0, tot_u0)
            if pop_val > 0.0
                r /= pop_val
            end
        end
        if length(rx.reactant_idx) >= 2 || any(>(1), rx.reactant_stoich)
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
    @inbounds for k in 1:m
        ψk = model.ψ_param_idx[k] > 0 ? pvec[model.ψ_param_idx[k]] : 0.0
        χk = model.χ_param_idx[k] > 0 ? pvec[model.χ_param_idx[k]] : 0.0
        if ψk + χk > max_rate
            max_rate = ψk + χk
        end
    end
    n_sub = max(1, min(16, ceil(Int, max_rate * dt_grid / 0.30)))
    h = dt_grid / n_sub

    k1x, k2x, k3x, k4x, ut = dg.k1_x, dg.k2_x, dg.k3_x, dg.k4_x, dg.u_tmp
    k1g, k2g, k3g, k4g, gt, gs, um = dg.k1_g, dg.k2_g, dg.k3_g, dg.k4_g, dg.g_tmp, dg.g_stage, dg.u_mid

    # 1. Forward deterministic ODE via classic RK4
    @inbounds for j in 1:(n_grid - 1)
        for i in 1:n_sp
            ut[i] = dg.X_ref[i, j]
        end
        for _ in 1:n_sub
            _eval_det_rhs!(k1x, ut, model, pvec)
            for i in 1:n_sp; um[i] = max(0.0, ut[i] + 0.5 * h * k1x[i]); end
            _eval_det_rhs!(k2x, um, model, pvec)
            for i in 1:n_sp; um[i] = max(0.0, ut[i] + 0.5 * h * k2x[i]); end
            _eval_det_rhs!(k3x, um, model, pvec)
            for i in 1:n_sp; um[i] = max(0.0, ut[i] + h * k3x[i]); end
            _eval_det_rhs!(k4x, um, model, pvec)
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
        for k in 1:m
            gt[k] = dg.g_vals[k, j + 1]
        end
        for s_i in 1:n_sub
            α0 = (s_i - 1) / n_sub
            αm = (s_i - 0.5) / n_sub
            α1 = s_i / n_sub
            for i in 1:n_sp
                x_hi = dg.X_ref[i, j + 1]
                x_lo = dg.X_ref[i, j]
                ut[i] = (1.0 - α0) * x_hi + α0 * x_lo
                um[i] = (1.0 - αm) * x_hi + αm * x_lo
            end
            _eval_riccati_rhs!(k1g, gt, ut, model, pvec)
            for k in 1:m; gs[k] = clamp(gt[k] + 0.5 * h * k1g[k], 1e-12, 1.0); end
            _eval_riccati_rhs!(k2g, gs, um, model, pvec)
            for k in 1:m; gs[k] = clamp(gt[k] + 0.5 * h * k2g[k], 1e-12, 1.0); end
            _eval_riccati_rhs!(k3g, gs, um, model, pvec)
            for i in 1:n_sp
                ut[i] = (1.0 - α1) * dg.X_ref[i, j + 1] + α1 * dg.X_ref[i, j]
            end
            for k in 1:m; gs[k] = clamp(gt[k] + h * k3g[k], 1e-12, 1.0); end
            _eval_riccati_rhs!(k4g, gs, ut, model, pvec)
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

# ---------------------------------------------------------------------------
# Fast In-Place Backward Lineage Guide Updater (for m > 1 multi-deme models)
# ---------------------------------------------------------------------------

function update_model_fsmarkov_guide!(
    lg::FSMarkovGuide,
    probs_buf::Matrix{Float64},
    model::StochasticPhyloModel,
    tree::MGPTree,
    pvec::Vector{Float64},
)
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

function PFNoise(Np::Int, n_events::Int, n_rxns::Int, n_substeps::Int; rng::AbstractRNG=Random.default_rng())
    return PFNoise(
        Np, n_events, n_rxns, n_substeps,
        randn(rng, n_rxns, n_substeps, n_events, Np),
        randn(rng, n_events),
        randn(rng, n_events, Np),
    )
end

function Base.copy(n::PFNoise)
    return PFNoise(n.Np, n.n_events, n.n_rxns, n.n_substeps, copy(n.Z_cle), copy(n.Z_resamp), copy(n.Z_branch))
end

"""
    propose_correlated_noise!(dest::PFNoise, src::PFNoise, ρ::Float64, rng::AbstractRNG) -> PFNoise

Zero-allocation in-place Crank-Nicolson correlated Gaussian proposal preserving N(0, I).
"""
function propose_correlated_noise!(dest::PFNoise, src::PFNoise, ρ::Float64, rng::AbstractRNG)
    if ρ <= 0.0
        randn!(rng, dest.Z_cle)
        randn!(rng, dest.Z_resamp)
        randn!(rng, dest.Z_branch)
        return dest
    end
    s = sqrt(max(0.0, 1.0 - ρ * ρ))
    Zc_d, Zc_s = dest.Z_cle, src.Z_cle
    @inbounds for i in eachindex(Zc_d)
        Zc_d[i] = ρ * Zc_s[i] + s * randn(rng)
    end
    Zr_d, Zr_s = dest.Z_resamp, src.Z_resamp
    @inbounds for i in eachindex(Zr_d)
        Zr_d[i] = ρ * Zr_s[i] + s * randn(rng)
    end
    Zb_d, Zb_s = dest.Z_branch, src.Z_branch
    @inbounds for i in eachindex(Zb_d)
        Zb_d[i] = ρ * Zb_s[i] + s * randn(rng)
    end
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

# ---------------------------------------------------------------------------
# Pre-Allocated Contiguous Particle Filter Workspace (`RBParticleFilterWorkspace`)
# ---------------------------------------------------------------------------

"""
    RBParticleFilterWorkspace

Reusable zero-allocation workspace for `run_rb_pf`, storing contiguous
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
    n_ev::Int
    n_rxns::Int
    X_arr::Matrix{Float64}          # n_sp x Np
    X_new::Matrix{Float64}          # n_sp x Np
    Q_arr::Array{Float64, 3}        # m x n_lin x Np
    Q_new::Array{Float64, 3}        # m x n_lin x Np
    logw::Vector{Float64}
    w::Vector{Float64}
    w_sorted::Vector{Float64}
    anc::Vector{Int}
    ord::Vector{Int}
    sort_keys::Vector{Float64}
    a_raw::Vector{Float64}
    a_prop::Vector{Float64}
    theta_vec::Vector{Float64}
    A_buf::Matrix{Float64}
    u_buf::Vector{Float64}
    ell_buf::Vector{Float64}
    X_old::Vector{Float64}
    pb_dp::Vector{Float64}
    pb_tmp::Vector{Float64}
    pb_q::Vector{Float64}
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
end

function RBParticleFilterWorkspace(
    model::StochasticPhyloModel,
    tree::MGPTree,
    Np::Int;
    n_grid::Int=65,
)
    n_sp = model.n_species
    m = model.n_demes
    n_lin = tree.n_lineages
    n_ev = length(tree.events)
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
    return RBParticleFilterWorkspace(
        Np, n_sp, m, n_lin, n_ev, n_rxns,
        zeros(Float64, n_sp, Np),
        zeros(Float64, n_sp, Np),
        zeros(Float64, m, n_lin, Np),
        zeros(Float64, m, n_lin, Np),
        zeros(Float64, Np),
        zeros(Float64, Np),
        zeros(Float64, Np),
        Vector{Int}(undef, Np),
        collect(1:Np),
        zeros(Float64, Np),
        zeros(Float64, n_rxns),
        zeros(Float64, n_rxns),
        zeros(Float64, n_rxns),
        zeros(Float64, m, m),
        zeros(Float64, m),
        zeros(Float64, m),
        zeros(Float64, n_sp),
        zeros(Float64, n_lin + 1),
        zeros(Float64, n_lin + 1),
        zeros(Float64, n_lin),
        tr_rx_indices,
        zeros(Int, max_br_opts),
        zeros(Int, max_br_opts),
        zeros(Int, max_br_opts),
        zeros(Float64, max_br_opts),
        zeros(Float64, max_br_opts),
        zeros(Float64, n_ev),
        dg,
        lg,
        zeros(Float64, m, n_lin),
        fill(false, Np),
        fill(false, Np),
    )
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

    # Snapshot original q_j before in-place column updates
    @inbounds for j in 1:n_act
        pb_q[j] = clamp(Q[k, alllins[j]], 0.0, 1.0)
    end

    # Forward DP for P(L_k = c), c = 0..cap
    @inbounds for c in 1:(cap + 1)
        pb_dp[c] = 0.0
    end
    @inbounds pb_dp[1] = 1.0
    @inbounds for j in 1:n_act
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

    # Update each lineage j with 0 < q_j < 1 via exact leave-one-out probabilities
    @inbounds for j in 1:n_act
        lid = alllins[j]
        q = pb_q[j]
        if q <= 0.0 || q >= 1.0
            continue
        end
        if q <= 0.5
            # Stable O(cap) deconvolution since 1 - q >= 0.5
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
            # Cancellation-free skip-j DP in pb_tmp using snapshotted pb_q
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
    return log(z)
end

# ---------------------------------------------------------------------------
# Core Exact Marginal Lineage Operators (operating on contiguous views)
# ---------------------------------------------------------------------------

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
        return _rb_condition_le_cap!(Q, k, alllins, cap, m, pb_dp, pb_tmp, pb_q)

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
        @inbounds for j in 1:n_act
            lid = alllins[j]
            ℓd += Q[kd, lid]
            ℓs += Q[ks, lid]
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
            w_off = max(0.0, (nd - ℓd) / nd)
            sum_swap = 0.0
            @inbounds for j in 1:n_act
                qs = Q[ks, alllins[j]]
                ℓs_other = max(0.0, ℓs - qs)
                sum_swap += qs * max(0.0, ns - ℓs_other) / (nd * ns)
            end
            W_tot = w_off + sum_swap
            W_tot > 0.0 || return -Inf

            @inbounds for j in 1:n_act
                lid = alllins[j]
                qd = Q[kd, lid]
                qs = Q[ks, lid]
                ℓs_other = max(0.0, ℓs - qs)
                w_sw_j = qs * max(0.0, ns - ℓs_other) / (nd * ns)
                ℓd_other = max(0.0, ℓd - qd)
                fac_d = max(0.0, (nd - 1.0 - ℓd_other) / nd)
                fac_not_d = max(0.0, (nd - ℓd_other) / nd)
                w_other_swaps = max(0.0, sum_swap - w_sw_j)

                new_d = qd * (fac_d + w_other_swaps) + w_sw_j
                new_s = qs * (fac_not_d + w_other_swaps)
                s_col = new_d + new_s
                for d in 1:m
                    if d != kd && d != ks
                        val = Q[d, lid] * (fac_not_d + w_other_swaps)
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
        @inbounds for j in 1:n_act
            lid = alllins[j]
            ℓs += Q[ks, lid]
            ℓd += Q[kd, lid]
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
            p_off_feas = ns_cap >= n_act ? 1.0 : _rb_pb_prob_le(Q, ks, alllins, ns_cap, pb_dp)
            w_off = p_off_feas * max(0.0, (nd - ℓd) / nd)
            sum_swap = ℓs / nd
            W_tot = w_off + sum_swap
            W_tot > 0.0 || return -Inf

            @inbounds for j in 1:n_act
                lid = alllins[j]
                qs = Q[ks, lid]
                qd = Q[kd, lid]
                ℓs_other = max(0.0, ℓs - qs)
                ℓd_other = max(0.0, ℓd - qd)
                w_sw_j = qs / nd
                w_other_sw = max(0.0, sum_swap - w_sw_j)

                p_s_stay = (ns >= ℓs_other + 1.0) ? 1.0 : max(0.0, ns - ℓs_other)
                fac_d_off = max(0.0, (nd - 1.0 - ℓd_other) / nd)
                fac_notd_off = max(0.0, (nd - ℓd_other) / nd)

                new_s = qs * (p_s_stay * fac_notd_off + w_other_sw)
                new_d = qd * (p_off_feas * fac_d_off + w_other_sw) + w_sw_j
                s_col = new_s + new_d
                for d in 1:m
                    if d != ks && d != kd
                        val = Q[d, lid] * (p_off_feas * fac_notd_off + w_other_sw)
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
    pvec::Vector{Float64},
    alllins::Vector{Int},
    h::Float64,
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

    n_act == 0 && return ll

    if m == 1
        nk = X[inf_idx[1]]
        nk >= n_act - 1e-6 || return -Inf
        if n_act >= 2
            @inbounds for (r_i, rx) in enumerate(model.reactions)
                if rx.role == ROLE_TRANSMISSION && rx.same_deme
                    ll -= h * a_vec[r_i] * (n_act * (n_act - 1.0)) / (nk * (nk + 1.0))
                end
            end
        end
        return ll
    end

    @inbounds for k in 1:m
        ℓk = 0.0
        for j in 1:n_act
            ℓk += Q[k, alllins[j]]
        end
        if X[inf_idx[k]] < ℓk - 0.5
            return -Inf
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
            rate_d = ar / nd
            A_buf[kd, kd] -= rate_d
            A_buf[kd, ks] += rate_d
            # Exact forward-MGP product-measure non-coalescence hazard for cross-deme transmission
            # ks -> (kd, ks): summing off-tree (n_d+1 - ℓ_d)/(n_d+1) plus swaps ℓ_s(n_s - (ℓ_s - 1))/((n_d+1)n_s)
            # gives W = 1 + (ℓ_s - ℓ_d)/(n_d+1) - ℓ_s(ℓ_s - 1)/((n_d+1)n_s). Since A_buf integrates
            # (ℓ_s - ℓ_d)/(n_d+1), the remaining pair defect is E[ℓ_s(ℓ_s - 1)] = sum_{a != b} q_{a,ks} q_{b,ks}.
            sum_qs = 0.0
            sum_qs2 = 0.0
            for j in 1:n_act
                qs = Q[ks, alllins[j]]
                sum_qs += qs
                sum_qs2 += qs * qs
            end
            pairs_s = max(0.0, sum_qs * sum_qs - sum_qs2)
            ll -= h * ar * pairs_s / (nd * ns)
        elseif rx.role == ROLE_TRANSMISSION && rx.same_deme
            ks = rx.src_deme
            ns = max(1.0, X[inf_idx[ks]])
            sum_qs = 0.0
            sum_qs2 = 0.0
            for j in 1:n_act
                qs = Q[ks, alllins[j]]
                sum_qs += qs
                sum_qs2 += qs * qs
            end
            pairs_s = max(0.0, sum_qs * sum_qs - sum_qs2)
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
            Q[1, lid] = v1 * inv_s
            Q[2, lid] = v2 * inv_s
        end
    else
        P_step = exp(h * A_buf)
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
            for d in 1:m
                Q[d, lid] = u_buf[d] * inv_s
            end
        end
    end

    return ll
end

# ---------------------------------------------------------------------------
# Main Catalyst Marginal-Lineage Guided Particle Filter (`run_rb_pf`)
# ---------------------------------------------------------------------------

function run_rb_pf(
    model::StochasticPhyloModel,
    tree::MGPTree,
    u0,
    params;
    Np::Int=256,
    mode::Symbol=:hybrid,
    hybrid_threshold::Float64=25.0,
    twist_strength::Float64=0.0,
    dt_max::Float64=0.1,
    n_cle_substeps::Int=0,
    resample_threshold::Float64=0.5,
    resample_events::Union{Nothing, BitVector}=nothing,
    sort_resample::Bool=false,
    sort_mode::Symbol=:hilbert,
    record_ess::Bool=true,
    noise::Union{Nothing, PFNoise}=nothing,
    workspace::Union{Nothing, RBParticleFilterWorkspace}=nothing,
    doob_guide::Union{Nothing, DoobGuide}=nothing,
    lineage_guide::Union{Nothing, FSMarkovGuide}=nothing,
    rng::AbstractRNG=Random.default_rng(),
)
    t_start = time_ns()
    pvec = params isa Vector{Float64} ? params : pack_params(model, params)
    u0_f = u0 isa Vector{Float64} ? u0 : (u0 isa AbstractVector ? Float64.(u0) : pack_state(model, u0))

    ws = isnothing(workspace) ? RBParticleFilterWorkspace(model, tree, Np) : workspace
    ws.Np >= Np || throw(DimensionMismatch("Workspace Np=$(ws.Np) < requested Np=$Np"))
    ws.n_sp == model.n_species || throw(DimensionMismatch("Workspace n_sp=$(ws.n_sp) != model.n_species=$(model.n_species)"))
    ws.m == model.n_demes || throw(DimensionMismatch("Workspace m=$(ws.m) != model.n_demes=$(model.n_demes)"))
    ws.n_lin == tree.n_lineages || throw(DimensionMismatch("Workspace n_lin=$(ws.n_lin) != tree.n_lineages=$(tree.n_lineages)"))
    ws.n_ev == length(tree.events) || throw(DimensionMismatch("Workspace n_ev=$(ws.n_ev) != length(tree.events)=$(length(tree.events))"))
    ws.n_rxns == length(model.reactions) || throw(DimensionMismatch("Workspace n_rxns=$(ws.n_rxns) != length(model.reactions)=$(length(model.reactions))"))
    length(u0_f) == model.n_species || throw(DimensionMismatch("length(u0)=$(length(u0_f)) != model.n_species=$(model.n_species)"))
    if !isnothing(resample_events)
        length(resample_events) == length(tree.events) ||
            throw(DimensionMismatch("length(resample_events)=$(length(resample_events)) != length(tree.events)=$(length(tree.events))"))
    end
    if !isnothing(noise)
        noise.Np >= Np || throw(DimensionMismatch("PFNoise Np=$(noise.Np) < requested Np=$Np"))
        noise.n_events >= length(tree.events) || throw(DimensionMismatch("PFNoise n_events=$(noise.n_events) < length(tree.events)=$(length(tree.events))"))
        noise.n_rxns >= length(model.reactions) || throw(DimensionMismatch("PFNoise n_rxns=$(noise.n_rxns) < length(model.reactions)=$(length(model.reactions))"))
        noise.n_substeps >= 1 || throw(DimensionMismatch("PFNoise n_substeps=$(noise.n_substeps) < 1"))
    end

    dg = if twist_strength > 0.0
        isnothing(doob_guide) ? build_doob_guide!(ws.doob_guide, model, u0_f, pvec, tree.t0, tree.tf) : doob_guide
    else
        nothing
    end
    lg = if model.n_demes > 1
        isnothing(lineage_guide) ? update_model_fsmarkov_guide!(ws.lineage_guide, ws.lg_probs_buf, model, tree, pvec) : lineage_guide
    else
        nothing
    end

    return _run_rb_pf_core(
        model, tree, u0_f, pvec, ws, dg, lg, noise, rng,
        Np, mode, hybrid_threshold, twist_strength, dt_max,
        n_cle_substeps, resample_threshold, resample_events,
        sort_resample, sort_mode, record_ess, t_start,
    )
end

function _run_rb_pf_core(
    model::StochasticPhyloModel,
    tree::MGPTree,
    u0_f::Vector{Float64},
    pvec::Vector{Float64},
    ws::RBParticleFilterWorkspace,
    dg::DG,
    lg::LG,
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
    record_ess::Bool,
    t_start::UInt64,
) where {DG, LG, NZ, RE, RNG<:AbstractRNG}
    n_sp = model.n_species
    m = model.n_demes
    inf_idx = model.infected_idx
    rxns = model.reactions
    n_rxns = length(rxns)
    n_ev = length(tree.events)
    n_lin = tree.n_lineages

    tr_rx_indices = ws.tr_rx_indices
    n_tr_rx = length(tr_rx_indices)
    tr_rx_idx = n_tr_rx >= 1 ? tr_rx_indices[1] : 0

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
    a_raw = ws.a_raw
    a_prop = ws.a_prop
    theta_vec = ws.theta_vec
    A_buf = ws.A_buf
    u_buf = ws.u_buf
    ell_buf = ws.ell_buf
    X_old = ws.X_old
    pb_dp = ws.pb_dp
    pb_tmp = ws.pb_tmp
    pb_q = ws.pb_q
    br_rx = ws.br_rx
    br_d1 = ws.br_d1
    br_d2 = ws.br_d2
    br_wt = ws.br_wt
    br_prop = ws.br_prop
    ess_trace = ws.ess_trace
    was_cle = ws.was_cle
    was_cle_new = ws.was_cle_new
    uninf_idx = 0
    for si in 1:n_sp
        if !(si in inf_idx)
            uninf_idx = si
            break
        end
    end

    # Initialize particles in-place (zero allocations!)
    @inbounds for p in 1:Np
        for i in 1:n_sp
            X_arr[i, p] = u0_f[i]
        end
        logw[p] = 0.0
        was_cle[p] = false
    end
    fill!(Q_arr, 0.0)

    total_ll = 0.0
    total_deaths = 0
    n_resamples = 0
    n_ess_recorded = 0

    for (ev_i, ev) in enumerate(tree.events)
        alllins = ev.alllins
        n_act = length(alllins)
        dt = ev.tend - ev.tbeg

        @inbounds for p in 1:Np
            if !isfinite(logw[p])
                continue
            end
            X = @view X_arr[:, p]
            Q = @view Q_arr[:, :, p]
            live = true
            ll_inc = 0.0

            # ---------------------------------------------------------------
            # A. Singular event at ev.tbeg
            # ---------------------------------------------------------------
            if ev.type == MGP_ROOT
                ch = ev.chillins[1]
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
                        # Exact Poisson-binomial P(L_{k, prev} <= floor(xk) - 1) over alllins \ {ch}
                        for c in 1:(cap_prev + 1)
                            pb_dp[c] = 0.0
                        end
                        pb_dp[1] = 1.0
                        for lid in alllins
                            lid == ch && continue
                            q = clamp(Q[k, lid], 0.0, 1.0)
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
                    u_buf[k] = feas
                    tot_r += feas
                end
                if tot_r > 0.0
                    ll_inc += log(tot_r)
                    inv_r = 1.0 / tot_r
                    for k in 1:m
                        Q[k, ch] = u_buf[k] * inv_r
                    end
                else
                    live = false
                end

            elseif ev.type == MGP_BRANCH
                par = ev.parlin
                c1, c2 = ev.chillins[1], ev.chillins[2]
                if n_tr_rx == 0
                    live = false
                elseif n_tr_rx == 1
                    tr_rx = rxns[tr_rx_idx]
                    ks = tr_rx.src_deme
                    kd = tr_rx.dst_deme
                    q_par = Q[ks, par]
                    rate = eval_propensity(tr_rx, X, pvec)
                    if q_par > 0.0 && rate > 0.0
                        for si in 1:n_sp
                            X[si] += tr_rx.net_stoich[si]
                        end
                        ok_sp = true
                        for si in 1:n_sp
                            if X[si] < -1e-9
                                ok_sp = false
                                break
                            elseif X[si] < 0.0
                                X[si] = 0.0
                            end
                        end
                        if ok_sp
                            if tr_rx.same_deme
                                ns = X[inf_idx[ks]]
                                if ns >= 2.0 && (m > 1 || ns >= n_act - 1e-6)
                                    boost = 2.0 / (ns * (ns - 1.0))
                                    ll_inc += log(q_par * rate * boost)
                                    for d in 1:m
                                        Q[d, par] = 0.0
                                        Q[d, c1] = (d == ks ? 1.0 : 0.0)
                                        Q[d, c2] = (d == ks ? 1.0 : 0.0)
                                    end
                                else
                                    live = false
                                end
                            else
                                nd = X[inf_idx[kd]]
                                ns = X[inf_idx[ks]]
                                if nd >= 1.0 && ns >= 1.0
                                    pres = lg.present[ev_i]
                                    w1 = pres[kd, 1] * pres[ks, 2]
                                    w2 = pres[ks, 1] * pres[kd, 2]
                                    sw = w1 + w2
                                    p_opt1 = sw > 0.0 ? (w1 / sw) : 0.5
                                    u_br = isnothing(noise) ? rand(rng) : min(_pf_normcdf(noise.Z_branch[ev_i, p]), 1.0 - 1e-15)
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
                    # Multi-transmission-channel MGP_BRANCH: sum/sample over ALL compatible channels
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
                        rate = eval_propensity(rx_t, X, pvec)
                        rate > 0.0 || continue
                        # Check post-reaction state feasibility without mutating X
                        ok_sp = true
                        for si in 1:n_sp
                            if X[si] + rx_t.net_stoich[si] < -1e-9
                                ok_sp = false
                                break
                            end
                        end
                        ok_sp || continue
                        ns_post = X[inf_idx[ks]] + rx_t.net_stoich[inf_idx[ks]]
                        nd_post = X[inf_idx[kd]] + rx_t.net_stoich[inf_idx[kd]]
                        if rx_t.same_deme
                            (ns_post >= 2.0 && (m > 1 || ns_post >= n_act - 1e-6)) || continue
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
                            (nd_post >= 1.0 && ns_post >= 1.0) || continue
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
                        u_br = isnothing(noise) ? rand(rng) : min(_pf_normcdf(noise.Z_branch[ev_i, p]), 1.0 - 1e-15)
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
                        for si in 1:n_sp
                            X[si] = max(0.0, X[si] + rx_ch.net_stoich[si])
                        end
                        ll_inc += log(w_ch / p_ch)
                        for d in 1:m
                            Q[d, par] = 0.0
                            Q[d, c1] = (d == d1 ? 1.0 : 0.0)
                            Q[d, c2] = (d == d2 ? 1.0 : 0.0)
                        end
                    else
                        live = false
                    end
                end

            elseif ev.type == MGP_INLINE_SAMPLE
                par = ev.parlin
                ch = ev.chillins[1]
                tot_s = 0.0
                hint = ev.deme_hint
                for k in 1:m
                    if hint > 0 && hint <= m && k != hint
                        u_buf[k] = 0.0
                        continue
                    end
                    ψk = model.ψ_param_idx[k] > 0 ? pvec[model.ψ_param_idx[k]] : 0.0
                    wk = (ψk > 0.0 && X[inf_idx[k]] >= 1.0 - 1e-9) ? Q[k, par] * ψk : 0.0
                    u_buf[k] = wk
                    tot_s += wk
                end
                if tot_s > 0.0
                    ll_inc += log(tot_s)
                    inv_s = 1.0 / tot_s
                    for k in 1:m
                        Q[k, par] = 0.0
                        Q[k, ch] = u_buf[k] * inv_s
                    end
                else
                    live = false
                end

            elseif ev.type == MGP_TERMINAL_SAMPLE
                par = ev.parlin
                w_nd_tot = 0.0
                w_d_tot = 0.0
                fill!(ell_buf, 0.0)
                for lid in alllins
                    for k in 1:m
                        ell_buf[k] += Q[k, lid]
                    end
                end
                hint = ev.deme_hint
                for k in 1:m
                    u_buf[k] = 0.0
                    if hint > 0 && hint <= m && k != hint
                        continue
                    end
                    qk = Q[k, par]
                    qk > 0.0 || continue
                    nk = X[inf_idx[k]]
                    nk >= 1.0 - 1e-9 || continue
                    ℓk_post = ell_buf[k]
                    ψk = model.ψ_param_idx[k] > 0 ? pvec[model.ψ_param_idx[k]] : 0.0
                    χk = model.χ_param_idx[k] > 0 ? pvec[model.χ_param_idx[k]] : 0.0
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
                        # Exact Poisson-binomial distribution over L_{k, post} <= floor(nk) - 1
                        for c in 1:(cap_post + 1)
                            pb_dp[c] = 0.0
                        end
                        pb_dp[1] = 1.0
                        for lid in alllins
                            ql = clamp(Q[k, lid], 0.0, 1.0)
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
                    if ψk > 0.0 && exp_nd > 0.0
                        w_nd_tot += qk * ψk * exp_nd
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
                    if w_d_tot > 0.0
                        p_dest = w_d_tot / tot_s
                        u_ts = isnothing(noise) ? rand(rng) : min(_pf_normcdf(noise.Z_branch[ev_i, p]), 1.0 - 1e-15)
                        if u_ts < p_dest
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
                                if m > 1 && n_act > 0
                                    cap_after = floor(Int, X[inf_idx[chosen_k]] + 1e-9)
                                    if cap_after < n_act
                                        c_ll = _rb_condition_le_cap!(Q, chosen_k, alllins, cap_after, m, pb_dp, pb_tmp, pb_q)
                                        isfinite(c_ll) || (live = false)
                                    end
                                end
                            end
                        end
                    end
                    for k in 1:m
                        Q[k, par] = 0.0
                    end
                else
                    live = false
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

                if !use_cle
                    if m == 1
                        ell_buf[1] = Float64(n_act)
                    else
                        fill!(ell_buf, 0.0)
                        for j in 1:n_act
                            lid = alllins[j]
                            for k in 1:m
                                ell_buf[k] += Q[k, lid]
                            end
                        end
                    end
                    # Only apply rounding & feasibility guard on genuine hybrid CLE -> exact-jump re-entry;
                    # pure :exact_jump particles and SSA-resident hybrid particles are never mutated.
                    if was_cle[p]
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
                                    # Absorb residual into the largest uninfected compartment to preserve mass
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
                    while live && t_cur < tf_int
                        if mode == :hybrid
                            all_big = true
                            for k in 1:m
                                if X[inf_idx[k]] < hybrid_threshold
                                    all_big = false
                                    break
                                end
                            end
                            if all_big
                                use_cle = true
                                break
                            end
                        end

                        sum_raw = 0.0
                        sum_prop = 0.0
                        for r_i in 1:n_rxns
                            rx = rxns[r_i]
                            ar = eval_propensity(rx, X, pvec)
                            a_raw[r_i] = ar
                            if ar <= 0.0
                                a_prop[r_i] = 0.0
                                theta_vec[r_i] = 0.0
                                continue
                            end
                            sum_raw += ar
                            pi_feas = 1.0
                            if rx.role == ROLE_REMOVAL
                                k = rx.src_deme
                                nk = X[inf_idx[k]]
                                ℓk = ell_buf[k]
                                if m == 1
                                    pi_feas = (nk > ℓk) ? (1.0 - ℓk / nk) : 0.0
                                else
                                    # Zero support mismatch: removal has positive target mass whenever
                                    # nk exceeds the number of lineages strictly forced into deme k
                                    n_cert = 0
                                    for j_l in 1:n_act
                                        if Q[k, alllins[j_l]] >= 1.0 - 1e-12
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
                            if twist_strength > 0.0 && !isnothing(dg)
                                for k in 1:m
                                    νk = rx.net_stoich[inf_idx[k]]
                                    if νk != 0
                                        xk = X[inf_idx[k]]
                                        ℓk = ell_buf[k]
                                        excess_frac = max(0.0, xk - ℓk) / (xk + 2.0)
                                        gap = max(0.5, xk - ℓk)
                                        barrier = (ℓk > 0.0 && gap < 6.0) ? (0.4 / (gap + 0.5)) : 0.0
                                        th += νk * (0.5 * excess_frac * _interp_log_g(dg, k, t_cur) + barrier)
                                    end
                                end
                                th = clamp(twist_strength * th, -2.0, 2.0)
                            end
                            theta_vec[r_i] = th
                            ap = ar * pi_feas * exp(th)
                            a_prop[r_i] = ap
                            sum_prop += ap
                        end

                        r_samp = 0.0
                        for k in 1:m
                            ψk = model.ψ_param_idx[k] > 0 ? pvec[model.ψ_param_idx[k]] : 0.0
                            χk = model.χ_param_idx[k] > 0 ? pvec[model.χ_param_idx[k]] : 0.0
                            r_samp += (ψk + χk) * X[inf_idx[k]]
                        end

                        decay = (sum_raw + r_samp) - sum_prop
                        step = sum_prop > 0.0 ? -log(rand(rng)) / sum_prop : Inf

                        if t_cur + step < tf_int
                            ll_inc -= decay * step
                            u = rand(rng) * sum_prop
                            rk = n_rxns
                            for r_i in 1:n_rxns
                                ap = a_prop[r_i]
                                if u <= ap
                                    rk = r_i
                                    break
                                end
                                u -= ap
                            end
                            rx = rxns[rk]
                            ll_inc += log(a_raw[rk] / a_prop[rk])
                            for si in 1:n_sp
                                X[si] += rx.net_stoich[si]
                            end
                            j_ll = _rb_apply_discrete_jump!(Q, rx, X, inf_idx, alllins, m, pb_dp, pb_tmp, pb_q)
                            if isfinite(j_ll)
                                ll_inc += j_ll
                                if m > 1 && rx.role != ROLE_DEMOGRAPHIC
                                    fill!(ell_buf, 0.0)
                                    for j in 1:n_act
                                        lid = alllins[j]
                                        for k in 1:m
                                            ell_buf[k] += Q[k, lid]
                                        end
                                    end
                                end
                            else
                                live = false
                                break
                            end
                            t_cur += step
                        else
                            ll_inc -= decay * (tf_int - t_cur)
                            t_cur = tf_int
                            break
                        end
                    end
                end

                if live && use_cle && t_cur < tf_int
                    was_cle[p] = true
                    dt_rem = tf_int - t_cur
                    n_sub = n_cle_substeps > 0 ? n_cle_substeps : max(1, ceil(Int, dt_rem / dt_max))
                    if !isnothing(noise)
                        n_sub <= noise.n_substeps || throw(ArgumentError("PFNoise.n_substeps ($(noise.n_substeps)) < required CLE substeps ($n_sub) on event $ev_i"))
                    end
                    h = dt_rem / n_sub
                    sqh = sqrt(h)
                    eta_max = 2.5 / max(sqh, 0.25)

                    for s_i in 1:n_sub
                        t_mid = t_cur + (s_i - 0.5) * h
                        for si in 1:n_sp
                            X_old[si] = X[si]
                        end
                        for r_i in 1:n_rxns
                            a_raw[r_i] = eval_propensity(rxns[r_i], X_old, pvec)
                        end

                        # Precompute substep-start same-deme thinning probability p_coal from Q(t) before Q is updated
                        for r_i in 1:n_rxns
                            theta_vec[r_i] = 0.0
                            ar = a_raw[r_i]
                            ar > 0.0 || continue
                            rx = rxns[r_i]
                            if rx.role == ROLE_TRANSMISSION && rx.same_deme && n_act >= 2
                                ks = rx.src_deme
                                nk = X_old[inf_idx[ks]]
                                if m == 1
                                    theta_vec[r_i] = nk > 0.0 ? min(1.0, (n_act * (n_act - 1.0)) / (nk * (nk + 1.0))) : 1.0
                                else
                                    sq = 0.0; sq2 = 0.0
                                    for lid in alllins
                                        qk = Q[ks, lid]; sq += qk; sq2 += qk * qk
                                    end
                                    theta_vec[r_i] = nk > 0.0 ? min(1.0, max(0.0, sq * sq - sq2) / (nk * (nk + 1.0))) : 1.0
                                end
                            end
                        end

                        sub_ll = _rb_cle_lineage_step!(Q, A_buf, u_buf, model, X_old, a_raw, pvec, alllins, h)
                        if !isfinite(sub_ll)
                            live = false
                            break
                        end
                        ll_inc += sub_ll

                        if m == 1
                            ell_buf[1] = Float64(n_act)
                        else
                            fill!(ell_buf, 0.0)
                            for j in 1:n_act
                                lid = alllins[j]
                                for k in 1:m
                                    ell_buf[k] += Q[k, lid]
                                end
                            end
                        end

                        for r_i in 1:n_rxns
                            ar = a_raw[r_i]
                            ar > 0.0 || continue
                            rx = rxns[r_i]
                            ar_eff = ar
                            if rx.role == ROLE_TRANSMISSION && rx.same_deme && n_act >= 2
                                ar_eff = ar * (1.0 - theta_vec[r_i])
                                ar_eff > 0.0 || continue
                            end
                            sq_ar = sqrt(ar_eff)

                            η = 0.0
                            if twist_strength > 0.0 && !isnothing(dg)
                                dv = 0.0
                                for k in 1:m
                                    νk = rx.net_stoich[inf_idx[k]]
                                    if νk != 0
                                        xk = X_old[inf_idx[k]]
                                        ℓk = ell_buf[k]
                                        excess_frac = max(0.0, xk - ℓk) / (xk + 2.0)
                                        lg_k = _interp_log_g(dg, k, t_mid)
                                        gap = max(0.5, xk - ℓk)
                                        barrier = (ℓk > 0.0 && gap < 6.0) ? (0.4 / (gap + 0.5)) : 0.0
                                        dv += νk * (0.5 * excess_frac * lg_k + barrier)
                                    end
                                end
                                η = clamp(twist_strength * sq_ar * dv, -eta_max, eta_max)
                            end

                            z = isnothing(noise) ? randn(rng) : noise.Z_cle[r_i, s_i, ev_i, p]
                            if η != 0.0
                                ll_inc += -η * sqh * z - 0.5 * η * η * h
                            end
                            dN = ar_eff * h + sq_ar * (η * h + sqh * z)
                            for si in 1:n_sp
                                st = rx.net_stoich[si]
                                if st != 0
                                    X[si] += st * dN
                                end
                            end
                        end

                        for si in 1:n_sp
                            if X[si] < 0.0
                                X[si] = 0.0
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
                    end
                end
            end

            if live && isfinite(ll_inc)
                logw[p] += ll_inc
            else
                logw[p] = -Inf
                total_deaths += 1
            end
        end

        lse = _pf_logsumexp(logw)
        if !isfinite(lse)
            rt = (time_ns() - t_start) / 1e6
            et_dead = record_ess ? copy(view(ess_trace, 1:n_ess_recorded)) : Float64[]
            return PFResult(-Inf, et_dead, 0.0, 0.0, 0.0, total_deaths, n_resamples, rt, Np,
                            "Catalyst_RBPF_$(mode)")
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

        is_last = (ev_i == n_ev)
        do_resamp = if is_last
            true
        elseif !isnothing(resample_events)
            resample_events[ev_i]
        else
            ess < resample_threshold * Np
        end
        if do_resamp
            total_ll += lse - log(Np)
            if !is_last
                u0_r = isnothing(noise) ? rand(rng) : _pf_normcdf(noise.Z_resamp[ev_i])
                if sort_resample
                    if m == 2 && sort_mode === :hilbert
                        # 2D Hilbert curve sorting (Gerber & Chopin 2015) over infected compartments
                        i1, i2 = inf_idx[1], inf_idx[2]
                        lo1 = Inf; hi1 = -Inf; lo2 = Inf; hi2 = -Inf
                        @inbounds for p in 1:Np
                            x1 = X_arr[i1, p]; x2 = X_arr[i2, p]
                            x1 < lo1 && (lo1 = x1); x1 > hi1 && (hi1 = x1)
                            x2 < lo2 && (lo2 = x2); x2 > hi2 && (hi2 = x2)
                        end
                        s1 = hi1 > lo1 ? 65535.0 / (hi1 - lo1) : 0.0
                        s2 = hi2 > lo2 ? 65535.0 / (hi2 - lo2) : 0.0
                        @inbounds for p in 1:Np
                            ix = round(Int, (X_arr[i1, p] - lo1) * s1)
                            iy = round(Int, (X_arr[i2, p] - lo2) * s2)
                            sort_keys[p] = Float64(_hilbert_index_2d(ix, iy))
                            ord[p] = p
                        end
                    else
                        @inbounds for p in 1:Np
                            sk = 0.0
                            for k in 1:m
                                sk += X_arr[inf_idx[k], p]
                            end
                            sort_keys[p] = sk
                            ord[p] = p
                        end
                    end
                    sortperm!(ord, sort_keys)
                    @inbounds for i in 1:Np
                        w_sorted[i] = w[ord[i]]
                    end
                    _pf_systematic_resample!(anc, w_sorted, u0_r)
                    @inbounds for p in 1:Np
                        a = ord[anc[p]]
                        was_cle_new[p] = was_cle[a]
                        for i in 1:n_sp
                            X_new[i, p] = X_arr[i, a]
                        end
                        # Copy ONLY active lineage columns + future/current needed columns?
                        # Actually copying all active columns of Q_arr[:, :, a] is super fast!
                        for j in 1:n_act
                            lid = alllins[j]
                            for k in 1:m
                                Q_new[k, lid, p] = Q_arr[k, lid, a]
                            end
                        end
                    end
                else
                    _pf_systematic_resample!(anc, w, u0_r)
                    @inbounds for p in 1:Np
                        a = anc[p]
                        was_cle_new[p] = was_cle[a]
                        for i in 1:n_sp
                            X_new[i, p] = X_arr[i, a]
                        end
                        for j in 1:n_act
                            lid = alllins[j]
                            for k in 1:m
                                Q_new[k, lid, p] = Q_arr[k, lid, a]
                            end
                        end
                    end
                end
                X_arr, X_new = X_new, X_arr
                Q_arr, Q_new = Q_new, Q_arr
                was_cle, was_cle_new = was_cle_new, was_cle
                ws.X_arr, ws.X_new = X_arr, X_new
                ws.Q_arr, ws.Q_new = Q_arr, Q_new
                ws.was_cle, ws.was_cle_new = was_cle, was_cle_new
                fill!(logw, 0.0)
                n_resamples += 1
            end
        end
    end

    rt = (time_ns() - t_start) / 1e6
    surv = 1.0 - total_deaths / (Np * max(1, n_ev))
    mname = "Catalyst_RBPF_$(mode)" * (twist_strength > 0.0 ? "_twisted" : "_untwisted")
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
    return PFResult(total_ll, et, min_e, mean_e, surv, total_deaths, n_resamples, rt, Np, mname)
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
    params;
    t0::Real=0.0,
    tf::Union{Nothing, Real}=nothing,
    kwargs...,
)
    return run_rb_pf(model, mgp_tree(tree; t0=t0, tf=tf), u0, params; kwargs...)
end

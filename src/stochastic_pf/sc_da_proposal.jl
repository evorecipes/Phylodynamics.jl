"""
    sc_da_proposal.jl

Fast, model-agnostic deterministic Volz (2012) marginal structured coalescent (`SC`) + sequential
sampling-rate surrogate (`sc_mgp_surrogate_loglik`) and closure builders
(`build_sc_da_surrogate`, `sc_mgp_laplace_fit`) for outer parameter-level
Delayed-Acceptance PMMH / CPM-PMMH (`run_cpm_pmmh`).

Key features:
- Zero-allocation fixed-grid RK4 mean-field demographic ODE integration directly
  from any compiled `StochasticPhyloModel` (`Catalyst.ReactionSystem`), supporting
  arbitrary `m >= 1` infected stages, same-stage and cross-stage transmission,
  migration/progression, destructive sampling outflow, and `SkylineSchedule`.
- Backward Volz (2012) / Müller et al. (2018) marginal lineage-state integration
  along any `MGPTree` (both single-root trees and multi-root forests, with
  terminal and inline sampled ancestors) using unconditionally positive,
  simplex-preserving 2nd-order Strang splitting with closed-form 2×2 matrix
  exponentials (and zero-allocation scaling-and-squaring for `m >= 3`).
- Optional deterministic inhomogeneous-Poisson sequential sampling-rate
  log-likelihood (`include_sampling=true`) without double-counting tip stage weights.
"""

"""
    SCSurrogateWorkspace

Pre-allocated zero-allocation workspace for [`sc_mgp_surrogate_loglik`](@ref).
"""
mutable struct SCSurrogateWorkspace
    m::Int
    n_sp::Int
    n_grid::Int
    max_slots::Int
    # Forward ODE grid & precomputed demographic rate tensors
    t_grid::Vector{Float64}
    X_ref::Matrix{Float64}       # n_sp x n_grid
    F_grid::Array{Float64, 3}    # m x m x n_grid
    G_grid::Array{Float64, 3}    # m x m x n_grid
    Y_grid::Matrix{Float64}      # m x n_grid
    # Forward RK4 scratch
    k1_x::Vector{Float64}
    k2_x::Vector{Float64}
    k3_x::Vector{Float64}
    k4_x::Vector{Float64}
    u_tmp::Vector{Float64}
    u_mid::Vector{Float64}
    # Backward SC lineage state & scratch
    P::Matrix{Float64}           # m x max_slots
    F_t::Matrix{Float64}         # m x m
    G_t::Matrix{Float64}         # m x m
    F_off::Matrix{Float64}       # m x m
    G_off::Matrix{Float64}       # m x m
    R::Matrix{Float64}           # m x m
    phi_sym::Matrix{Float64}     # m x m
    M_half::Matrix{Float64}      # m x m (exp(0.5 * dh * R))
    M_tmp1::Matrix{Float64}      # m x m (scaling-and-squaring scratch for m >= 3)
    M_tmp2::Matrix{Float64}      # m x m
    Y_t::Vector{Float64}         # m
    A_vec::Vector{Float64}       # m
    c_vec::Vector{Float64}       # m
    p_tmp::Vector{Float64}       # m
    pu_buf::Vector{Float64}      # m
    pv_buf::Vector{Float64}      # m
    w_buf::Vector{Float64}       # m
end

function SCSurrogateWorkspace(model::StochasticPhyloModel, max_slots::Int; n_grid::Int=129)
    m = model.n_demes
    n_sp = model.n_species
    ms = max(1, max_slots)
    ng = max(3, n_grid)
    return SCSurrogateWorkspace(
        m, n_sp, ng, ms,
        zeros(Float64, ng),
        zeros(Float64, n_sp, ng),
        zeros(Float64, m, m, ng),
        zeros(Float64, m, m, ng),
        zeros(Float64, m, ng),
        zeros(Float64, n_sp), zeros(Float64, n_sp), zeros(Float64, n_sp),
        zeros(Float64, n_sp), zeros(Float64, n_sp), zeros(Float64, n_sp),
        zeros(Float64, m, ms),
        zeros(Float64, m, m), zeros(Float64, m, m),
        zeros(Float64, m, m), zeros(Float64, m, m),
        zeros(Float64, m, m), zeros(Float64, m, m),
        zeros(Float64, m, m), zeros(Float64, m, m), zeros(Float64, m, m),
        zeros(Float64, m), zeros(Float64, m), zeros(Float64, m),
        zeros(Float64, m), zeros(Float64, m), zeros(Float64, m), zeros(Float64, m),
    )
end

function SCSurrogateWorkspace(model::StochasticPhyloModel, tree::MGPTree; n_grid::Int=129)
    return SCSurrogateWorkspace(model, tree.max_slots; n_grid=n_grid)
end

@inline function _total_sampling_rate(
    u::AbstractVector{Float64},
    model::StochasticPhyloModel,
    pvec::Vector{Float64},
)::Float64
    m = model.n_demes
    inf_idx = model.infected_idx
    ψ_idx = model.ψ_param_idx
    χ_idx = model.χ_param_idx
    s = 0.0
    @inbounds for k in 1:m
        rk = (ψ_idx[k] > 0 ? pvec[ψ_idx[k]] : 0.0) + (χ_idx[k] > 0 ? pvec[χ_idx[k]] : 0.0)
        if rk > 0.0
            xk = u[inf_idx[k]]
            if xk > 0.0
                s += rk * xk
            end
        end
    end
    return s
end

# Zero-allocation forward RK4 demographic ODE + 4th-order sampling integral + (F, G, Y) grid
function _solve_sc_demography!(
    ws::SCSurrogateWorkspace,
    model::StochasticPhyloModel,
    u0::AbstractVector{Float64},
    pvec::Vector{Float64},
    t0::Float64,
    tf::Float64;
    skyline::Union{Nothing, SkylineSchedule}=nothing,
)::Tuple{Bool, Float64}
    n_grid = ws.n_grid
    n_sp = ws.n_sp
    m = ws.m
    dt_grid = (n_grid > 1 && tf > t0) ? (tf - t0) / (n_grid - 1) : 0.0

    @inbounds for j in 1:n_grid
        ws.t_grid[j] = t0 + (j - 1) * dt_grid
    end
    @inbounds for i in 1:n_sp
        ui = u0[i]
        isfinite(ui) || return (false, 0.0)
        ws.X_ref[i, 1] = ui > 0.0 ? ui : 0.0
    end

    Λ_samp = 0.0
    if dt_grid > 0.0
        # Estimate stiffness scale across reactions, sampling rates, and skyline epochs
        max_rate = 0.0
        tot_u0 = 0.0
        @inbounds for i in 1:n_sp
            tot_u0 += ws.X_ref[i, 1]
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
                        ui = ws.X_ref[ri, 1]
                        ui > max_u && (max_u = ui)
                    end
                    r *= max_u
                end
                r > max_rate && (max_rate = r)
            end
            for k in 1:m
                ψk = model.ψ_param_idx[k] > 0 ? pv_e[model.ψ_param_idx[k]] : 0.0
                χk = model.χ_param_idx[k] > 0 ? pv_e[model.χ_param_idx[k]] : 0.0
                (ψk + χk) > max_rate && (max_rate = ψk + χk)
            end
        end
        isfinite(max_rate) || return (false, 0.0)
        k1x, k2x, k3x, k4x, ut, um = ws.k1_x, ws.k2_x, ws.k3_x, ws.k4_x, ws.u_tmp, ws.u_mid

        @inline function _rk4_subsegment!(ta::Float64, tb::Float64, pv_seg::Vector{Float64})::Tuple{Bool, Float64}
            seg_dt = tb - ta
            seg_dt <= 0.0 && return (true, 0.0)
            raw_sub = max_rate * seg_dt / 0.30
            n_sub_seg = (!isfinite(raw_sub) || raw_sub >= 32.0) ? 32 : max(1, ceil(Int, raw_sub))
            h = seg_dt / n_sub_seg
            h6 = h / 6.0
            dΛ = 0.0
            @inbounds for s_i in 1:n_sub_seg
                ts0 = ta + (s_i - 1) * h
                tsm = ts0 + 0.5 * h
                ts1 = ts0 + h

                s1 = _total_sampling_rate(ut, model, pv_seg)
                _eval_det_rhs!(k1x, ut, model, pv_seg, ts0)
                for i in 1:n_sp
                    v = ut[i] + 0.5 * h * k1x[i]
                    um[i] = v > 0.0 ? v : 0.0
                end

                s2 = _total_sampling_rate(um, model, pv_seg)
                _eval_det_rhs!(k2x, um, model, pv_seg, tsm)
                for i in 1:n_sp
                    v = ut[i] + 0.5 * h * k2x[i]
                    um[i] = v > 0.0 ? v : 0.0
                end

                s3 = _total_sampling_rate(um, model, pv_seg)
                _eval_det_rhs!(k3x, um, model, pv_seg, tsm)
                for i in 1:n_sp
                    v = ut[i] + h * k3x[i]
                    um[i] = v > 0.0 ? v : 0.0
                end

                s4 = _total_sampling_rate(um, model, pv_seg)
                _eval_det_rhs!(k4x, um, model, pv_seg, ts1)

                for i in 1:n_sp
                    v = ut[i] + h6 * (k1x[i] + 2.0 * k2x[i] + 2.0 * k3x[i] + k4x[i])
                    (isfinite(v) && v < 1e100) || return (false, 0.0)
                    ut[i] = v > 0.0 ? v : 0.0
                end
                dΛ += h6 * (s1 + 2.0 * s2 + 2.0 * s3 + s4)
                (isfinite(dΛ) && dΛ < 1e100) || return (false, 0.0)
            end
            return (true, dΛ)
        end

        @inbounds for j in 1:(n_grid - 1)
            t_j = ws.t_grid[j]
            t_next = ws.t_grid[j + 1]
            for i in 1:n_sp
                ut[i] = ws.X_ref[i, j]
            end
            if isnothing(skyline) || isempty(skyline.change_times)
                ok_seg, dΛ = _rk4_subsegment!(t_j, t_next, isnothing(skyline) ? pvec : skyline.epoch_params[1])
                ok_seg || return (false, 0.0)
                Λ_samp += dΛ
                (isfinite(Λ_samp) && Λ_samp < 1e100) || return (false, 0.0)
            else
                ta = t_j
                for tc in skyline.change_times
                    if tc > ta && tc < t_next
                        pv_seg = skyline_params_at(skyline, 0.5 * (ta + tc))
                        ok_seg, dΛ = _rk4_subsegment!(ta, tc, pv_seg)
                        ok_seg || return (false, 0.0)
                        Λ_samp += dΛ
                        (isfinite(Λ_samp) && Λ_samp < 1e100) || return (false, 0.0)
                        ta = tc
                    end
                end
                pv_seg = skyline_params_at(skyline, 0.5 * (ta + t_next))
                ok_seg, dΛ = _rk4_subsegment!(ta, t_next, pv_seg)
                ok_seg || return (false, 0.0)
                Λ_samp += dΛ
                (isfinite(Λ_samp) && Λ_samp < 1e100) || return (false, 0.0)
            end
            for i in 1:n_sp
                ws.X_ref[i, j + 1] = ut[i]
            end
        end
    else
        @inbounds for j in 2:n_grid, i in 1:n_sp
            ws.X_ref[i, j] = ws.X_ref[i, 1]
        end
    end

    # Precompute F, G, Y at every grid point
    inf_idx = model.infected_idx
    rxns = model.reactions
    ut = ws.u_tmp
    @inbounds for j in 1:n_grid
        t_j = ws.t_grid[j]
        pv_j = isnothing(skyline) ? pvec : skyline_params_at(skyline, t_j)
        for i in 1:n_sp
            ut[i] = ws.X_ref[i, j]
        end
        for k in 1:m
            yk = ut[inf_idx[k]]
            ws.Y_grid[k, j] = yk > 0.0 ? yk : 0.0
            for l in 1:m
                ws.F_grid[k, l, j] = 0.0
                ws.G_grid[k, l, j] = 0.0
            end
        end
        for rx in rxns
            if rx.role == ROLE_TRANSMISSION || rx.role == ROLE_MIGRATION
                a = eval_propensity(rx, ut, pv_j, t_j)
                if a > 0.0
                    if rx.role == ROLE_TRANSMISSION
                        ws.F_grid[rx.src_deme, rx.dst_deme, j] += a
                    else
                        ws.G_grid[rx.src_deme, rx.dst_deme, j] += a
                    end
                end
            end
        end
    end
    return (isfinite(Λ_samp), Λ_samp)
end

# Zero-allocation linear interpolation of (F, G, Y) at time t from ws grid
@inline function _interp_fgy!(
    ws::SCSurrogateWorkspace,
    t::Float64,
    min_y::Float64,
)
    ng = ws.n_grid
    m = ws.m
    t0 = ws.t_grid[1]
    tf = ws.t_grid[ng]
    if ng <= 1 || tf <= t0 || t <= t0
        @inbounds for l in 1:m
            yl = ws.Y_grid[l, 1]
            ws.Y_t[l] = yl > min_y ? yl : min_y
            for k in 1:m
                ws.F_t[k, l] = ws.F_grid[k, l, 1]
                ws.G_t[k, l] = ws.G_grid[k, l, 1]
            end
        end
        return nothing
    elseif t >= tf
        @inbounds for l in 1:m
            yl = ws.Y_grid[l, ng]
            ws.Y_t[l] = yl > min_y ? yl : min_y
            for k in 1:m
                ws.F_t[k, l] = ws.F_grid[k, l, ng]
                ws.G_t[k, l] = ws.G_grid[k, l, ng]
            end
        end
        return nothing
    end
    frac = (t - t0) / (tf - t0) * (ng - 1)
    idx = clamp(floor(Int, frac) + 1, 1, ng - 1)
    w2 = frac - (idx - 1)
    w1 = 1.0 - w2
    @inbounds for l in 1:m
        yl = w1 * ws.Y_grid[l, idx] + w2 * ws.Y_grid[l, idx + 1]
        ws.Y_t[l] = yl > min_y ? yl : min_y
        for k in 1:m
            ws.F_t[k, l] = w1 * ws.F_grid[k, l, idx] + w2 * ws.F_grid[k, l, idx + 1]
            ws.G_t[k, l] = w1 * ws.G_grid[k, l, idx] + w2 * ws.G_grid[k, l, idx + 1]
        end
    end
    return nothing
end

# Zero-allocation raw Y_k(t) interpolation (without min_y clamping, for sampling rate)
@inline function _interp_Y_raw!(ws::SCSurrogateWorkspace, t::Float64)
    ng = ws.n_grid
    m = ws.m
    t0 = ws.t_grid[1]
    tf = ws.t_grid[ng]
    if ng <= 1 || tf <= t0 || t <= t0
        @inbounds for k in 1:m
            ws.Y_t[k] = ws.Y_grid[k, 1]
        end
        return nothing
    elseif t >= tf
        @inbounds for k in 1:m
            ws.Y_t[k] = ws.Y_grid[k, ng]
        end
        return nothing
    end
    frac = (t - t0) / (tf - t0) * (ng - 1)
    idx = clamp(floor(Int, frac) + 1, 1, ng - 1)
    w2 = frac - (idx - 1)
    w1 = 1.0 - w2
    @inbounds for k in 1:m
        ws.Y_t[k] = w1 * ws.Y_grid[k, idx] + w2 * ws.Y_grid[k, idx + 1]
    end
    return nothing
end

# Zero-allocation matrix exponential M_out = exp(dt * R) for column-stochastic generator R
# Exact analytical formula for m == 2; scaling-and-squaring 4th-order Taylor for m >= 3.
@inline function _exp_col_generator!(
    M_out::Matrix{Float64},
    R::Matrix{Float64},
    dt::Float64,
    m::Int,
    T1::Matrix{Float64},
    T2::Matrix{Float64},
)
    if m == 2
        @inbounds begin
            r12 = R[1, 2] > 0.0 ? R[1, 2] : 0.0
            r21 = R[2, 1] > 0.0 ? R[2, 1] : 0.0
            lam = r12 + r21
            if lam * dt <= 1e-15
                M_out[1, 1] = 1.0; M_out[1, 2] = 0.0
                M_out[2, 1] = 0.0; M_out[2, 2] = 1.0
            else
                inv_lam = 1.0 / lam
                π1 = r12 * inv_lam
                π2 = r21 * inv_lam
                e = exp(-lam * dt)
                om = 1.0 - e
                M_out[1, 1] = π1 + π2 * e
                M_out[2, 1] = π2 * om
                M_out[1, 2] = π1 * om
                M_out[2, 2] = π2 + π1 * e
            end
        end
        return nothing
    end

    # General m >= 3: scaling-and-squaring so ||A||_1 <= 0.5, preserving column-stochasticity
    max_diag = 0.0
    @inbounds for l in 1:m
        d = -R[l, l] * dt
        d > max_diag && (max_diag = d)
    end
    if max_diag <= 1e-15
        @inbounds for j in 1:m, i in 1:m
            M_out[i, j] = (i == j) ? 1.0 : 0.0
        end
        return nothing
    end
    s = 0
    scale = 1.0
    while max_diag * scale > 0.25 && s < 24
        s += 1
        scale *= 0.5
    end
    dt_s = dt * scale
    # T1 = dt_s * R
    @inbounds for j in 1:m, i in 1:m
        T1[i, j] = dt_s * R[i, j]
    end
    # M_out = I + T1 + T1^2/2 + T1^3/6 + T1^4/24
    # Horner form: M = I + T1 * (I + (T1/2) * (I + (T1/3) * (I + T1/4)))
    @inbounds for j in 1:m, i in 1:m
        M_out[i, j] = (i == j ? 1.0 : 0.0) + 0.25 * T1[i, j]
    end
    mul!(T2, T1, M_out)
    @inbounds for j in 1:m, i in 1:m
        M_out[i, j] = (i == j ? 1.0 : 0.0) + (1.0 / 3.0) * T2[i, j]
    end
    mul!(T2, T1, M_out)
    @inbounds for j in 1:m, i in 1:m
        M_out[i, j] = (i == j ? 1.0 : 0.0) + 0.5 * T2[i, j]
    end
    mul!(T2, T1, M_out)
    @inbounds for j in 1:m, i in 1:m
        M_out[i, j] = (i == j ? 1.0 : 0.0) + T2[i, j]
    end
    # Repeated squaring
    for _ in 1:s
        mul!(T2, M_out, M_out)
        copyto!(M_out, T2)
    end
    # Clamp tiny numerical negatives and normalize columns to 1
    @inbounds for j in 1:m
        cs = 0.0
        for i in 1:m
            v = M_out[i, j]
            v = v > 0.0 ? v : 0.0
            M_out[i, j] = v
            cs += v
        end
        if cs > 0.0
            inv_cs = 1.0 / cs
            for i in 1:m
                M_out[i, j] *= inv_cs
            end
        end
    end
    return nothing
end

@inline function _build_sc_R!(
    ws::SCSurrogateWorkspace,
    finite_sample_F::Bool,
    use_A::Bool,
)
    m = ws.m
    @inbounds for l in 1:m
        col_sum = 0.0
        for k in 1:m
            if k != l
                r = if finite_sample_F && use_A
                    Yk = ws.Y_t[k]
                    uk = clamp((Yk - ws.A_vec[k]) / Yk, 0.0, 1.0)
                    ws.F_off[k, l] * uk + ws.G_off[k, l]
                else
                    ws.F_off[k, l] + ws.G_off[k, l]
                end
                ws.R[k, l] = r
                col_sum += r
            end
        end
        ws.R[l, l] = -col_sum
    end
    return nothing
end

@inline function _apply_M_to_active!(
    P::Matrix{Float64},
    M::Matrix{Float64},
    active_slots::Vector{Int},
    p_tmp::Vector{Float64},
    m::Int,
)
    if m == 2
        @inbounds begin
            m11 = M[1, 1]; m12 = M[1, 2]
            m21 = M[2, 1]; m22 = M[2, 2]
            for sl in active_slots
                p1 = P[1, sl]; p2 = P[2, sl]
                n1 = m11 * p1 + m12 * p2
                n2 = m21 * p1 + m22 * p2
                n1 = n1 > 0.0 ? n1 : 0.0
                n2 = n2 > 0.0 ? n2 : 0.0
                s = n1 + n2
                if s > 0.0
                    inv_s = 1.0 / s
                    P[1, sl] = n1 * inv_s
                    P[2, sl] = n2 * inv_s
                end
            end
        end
    else
        @inbounds for sl in active_slots
            s = 0.0
            for k in 1:m
                acc = 0.0
                for l in 1:m
                    acc += M[k, l] * P[l, sl]
                end
                acc = acc > 0.0 ? acc : 0.0
                p_tmp[k] = acc
                s += acc
            end
            if s > 0.0
                inv_s = 1.0 / s
                for k in 1:m
                    P[k, sl] = p_tmp[k] * inv_s
                end
            end
        end
    end
    return nothing
end

# Integrate SC backward over [t_lo, t_hi] (dt = t_hi - t_lo > 0) for active_slots
function _propagate_sc_interval!(
    ws::SCSurrogateWorkspace,
    active_slots::Vector{Int},
    t_lo::Float64,
    t_hi::Float64,
    finite_sample_F::Bool,
    min_y::Float64,
)::Float64
    dt = t_hi - t_lo
    n_act = length(active_slots)
    (dt <= 0.0 || n_act == 0) && return 0.0
    m = ws.m
    dt_grid = ws.n_grid > 1 ? (ws.t_grid[ws.n_grid] - ws.t_grid[1]) / (ws.n_grid - 1) : dt

    # Fast exact path for 1-deme models (SIR, LBDP): pure Kingman/Volz coalescent integral
    if m == 1
        n_act < 2 && return 0.0
        raw_sub1 = dt / max(dt_grid, 1e-6)
        n_sub = (!isfinite(raw_sub1) || raw_sub1 >= 32.0) ? 32 : max(1, ceil(Int, raw_sub1))
        dh = dt / n_sub
        pair_fac = Float64(n_act * (n_act - 1)) # 2 * binom(n_act, 2)
        L_int = 0.0
        @inline function _haz1(t_eval::Float64)::Float64
            _interp_fgy!(ws, t_eval, min_y)
            y1 = ws.Y_t[1]
            return pair_fac * ws.F_t[1, 1] / (y1 * y1)
        end
        # Composite Simpson's rule (4th-order exact)
        h_prev = _haz1(t_hi)
        @inbounds for s in 1:n_sub
            t1 = t_hi - (s - 1) * dh
            tm = t1 - 0.5 * dh
            t2 = t1 - dh
            hm = _haz1(tm)
            h_next = _haz1(t2)
            L_int += (dh / 6.0) * (h_prev + 4.0 * hm + h_next)
            h_prev = h_next
        end
        return L_int
    end

    # Multi-deme (m >= 2): Strang-split SC ODE with midpoint coalescent check
    t_mid0 = 0.5 * (t_lo + t_hi)
    _interp_fgy!(ws, t_mid0, min_y)
    # Estimate max coalescent rate scale to choose adaptive substeps
    max_phi = 0.0
    @inbounds for l in 1:m
        inv_Yl = 1.0 / ws.Y_t[l]
        for k in 1:m
            ps = (k == l) ? (2.0 * ws.F_t[k, k] * inv_Yl * inv_Yl) :
                            ((ws.F_t[k, l] + ws.F_t[l, k]) / (ws.Y_t[k] * ws.Y_t[l]))
            ps > max_phi && (max_phi = ps)
        end
    end
    c_scale = (n_act > 1 ? (n_act - 1) * max_phi : 0.0)
    raw_grid = dt_grid > 0.0 ? dt / max(dt_grid, 0.25) : 1.0
    raw_coal = c_scale * dt / 0.25
    n_sub_grid = (!isfinite(raw_grid) || raw_grid >= 32.0) ? 32 : max(1, ceil(Int, raw_grid))
    n_sub_coal = (!isfinite(raw_coal) || raw_coal >= 32.0) ? 32 : max(1, ceil(Int, raw_coal))
    n_sub = max(1, min(32, max(n_sub_grid, n_sub_coal)))
    dh = dt / n_sub
    half_dh = 0.5 * dh

    L_total = 0.0
    P = ws.P
    A = ws.A_vec
    c_vec = ws.c_vec

    @inbounds for s in 1:n_sub
        t_mid = t_hi - (s - 0.5) * dh
        _interp_fgy!(ws, t_mid, min_y)

        # Populate F_off, G_off, phi_sym at t_mid
        is_diag_phi = true
        for l in 1:m
            inv_Yl = 1.0 / ws.Y_t[l]
            for k in 1:m
                if k != l
                    ws.F_off[k, l] = ws.F_t[k, l] * inv_Yl
                    ws.G_off[k, l] = ws.G_t[k, l] * inv_Yl
                    ps = (ws.F_t[k, l] + ws.F_t[l, k]) / (ws.Y_t[k] * ws.Y_t[l])
                    ws.phi_sym[k, l] = ps
                    ps > 0.0 && (is_diag_phi = false)
                else
                    ws.F_off[k, k] = 0.0
                    ws.G_off[k, k] = 0.0
                    ws.phi_sym[k, k] = 2.0 * ws.F_t[k, k] * (inv_Yl * inv_Yl)
                end
            end
        end

        use_fin = finite_sample_F && !is_diag_phi
        if use_fin
            for k in 1:m; A[k] = 0.0; end
            for sl in active_slots, k in 1:m
                A[k] += P[k, sl]
            end
        end
        _build_sc_R!(ws, use_fin, true)
        _exp_col_generator!(ws.M_half, ws.R, half_dh, m, ws.M_tmp1, ws.M_tmp2)

        # 1. Half migration/transmission step
        _apply_M_to_active!(P, ws.M_half, active_slots, ws.p_tmp, m)

        # 2. Full coalescent reweighting & exact non-coalescence log-prob accumulation
        if n_act >= 2
            for k in 1:m; A[k] = 0.0; end
            for sl in active_slots, k in 1:m
                A[k] += P[k, sl]
            end
            for sl in active_slots
                c_min = Inf
                if is_diag_phi
                    for k in 1:m
                        rem = A[k] - P[k, sl]
                        rem = rem > 0.0 ? rem : 0.0
                        ck = ws.phi_sym[k, k] * rem
                        c_vec[k] = ck
                        ck < c_min && (c_min = ck)
                    end
                else
                    for k in 1:m
                        ck = 0.0
                        for l in 1:m
                            rem = A[l] - P[l, sl]
                            if rem > 0.0
                                ck += ws.phi_sym[k, l] * rem
                            end
                        end
                        c_vec[k] = ck
                        ck < c_min && (c_min = ck)
                    end
                end
                Z_sh = 0.0
                for k in 1:m
                    v = P[k, sl] * exp(-dh * (c_vec[k] - c_min))
                    ws.p_tmp[k] = v
                    Z_sh += v
                end
                if Z_sh > 0.0
                    inv_Z = 1.0 / Z_sh
                    for k in 1:m
                        P[k, sl] = ws.p_tmp[k] * inv_Z
                    end
                    # Exact integral of 0.5 * cbar_z over [0, dh]: -0.5 * log(Z_z)
                    L_total += 0.5 * (dh * c_min - log(Z_sh))
                else
                    return Inf
                end
            end
            # Recompute R with updated A if finite-sample F depletion is active
            if use_fin
                for k in 1:m; A[k] = 0.0; end
                for sl in active_slots, k in 1:m
                    A[k] += P[k, sl]
                end
                _build_sc_R!(ws, true, true)
                _exp_col_generator!(ws.M_half, ws.R, half_dh, m, ws.M_tmp1, ws.M_tmp2)
            end
        end

        # 3. Second half migration/transmission step
        _apply_M_to_active!(P, ws.M_half, active_slots, ws.p_tmp, m)
    end
    return L_total
end

# Coalescent merge of two child slots (c1, c2) into parent slot (par) at time t
@inline function _sc_coalesce_pair!(
    ws::SCSurrogateWorkspace,
    c1::Int,
    c2::Int,
    par::Int,
    t::Float64,
    deme_hint::Int,
    min_y::Float64,
)::Float64
    _interp_fgy!(ws, t, min_y)
    m = ws.m
    P = ws.P
    pu = ws.pu_buf
    pv = ws.pv_buf
    w = ws.w_buf
    @inbounds for k in 1:m
        pu[k] = P[k, c1]
        pv[k] = P[k, c2]
    end

    corate = 0.0
    @inbounds for k in 1:m
        if deme_hint > 0 && deme_hint <= m && k != deme_hint
            w[k] = 0.0
            continue
        end
        inv_Yk = 1.0 / ws.Y_t[k]
        pu_k = pu[k] * inv_Yk
        pv_k = pv[k] * inv_Yk
        s_v = 0.0
        s_u = 0.0
        for l in 1:m
            fkl = ws.F_t[k, l]
            if fkl > 0.0
                inv_Yl = 1.0 / ws.Y_t[l]
                s_v += fkl * (pv[l] * inv_Yl)
                s_u += fkl * (pu[l] * inv_Yl)
            end
        end
        wk = pu_k * s_v + pv_k * s_u
        w[k] = wk
        corate += wk
    end

    (corate > 0.0 && isfinite(corate)) || return -Inf
    if par > 0
        inv_c = 1.0 / corate
        @inbounds for k in 1:m
            P[k, par] = w[k] * inv_c
        end
    end
    return log(corate)
end

"""
    sc_prepare_demography!(ws::SCSurrogateWorkspace, model::StochasticPhyloModel,
                           u0, pvec, t0::Float64, tf::Float64;
                           skyline=nothing) -> (ok::Bool, Λ_samp::Float64)

Solve the forward deterministic epidemic ODE + cumulative sampling hazard `Λ_samp`
into `ws` on `[t0, tf]`. Independent of the genealogy topology/branching times, so
tree-only MCMC moves can memoize `(u0, pvec, t0, tf)` and call
[`sc_mgp_surrogate_tree_pass`](@ref) directly without re-integrating the ODE.
"""
function sc_prepare_demography!(
    ws::SCSurrogateWorkspace,
    model::StochasticPhyloModel,
    u0_f::Vector{Float64},
    pv_f::Vector{Float64},
    t0::Float64,
    tf::Float64;
    skyline::Union{Nothing, SkylineSchedule}=nothing,
)::Tuple{Bool, Float64}
    return _solve_sc_demography!(ws, model, u0_f, pv_f, t0, tf; skyline=skyline)
end

"""
    sc_case_data_loglik(ws::SCSurrogateWorkspace, model::StochasticPhyloModel,
                        pv_f::Vector{Float64}, case_data::CaseCountData;
                        skyline=nothing, n_sub::Int=8) -> Float64

Evaluate the deterministic mean-field epidemiological case-count observation
log-likelihood over all bins in `case_data` using the forward ODE trajectory
stored in `ws.X_ref` (populated by [`sc_prepare_demography!`](@ref)).
"""
function sc_case_data_loglik(
    ws::SCSurrogateWorkspace,
    model::StochasticPhyloModel,
    pv_f::Vector{Float64},
    case_data::CaseCountData;
    skyline::Union{Nothing, SkylineSchedule}=nothing,
    n_sub::Int=8,
)::Float64
    t_grid = ws.t_grid
    X_ref = ws.X_ref
    n_grid = ws.n_grid
    n_sp = ws.n_sp
    t0 = t_grid[1]
    tf = t_grid[n_grid]
    dt_g = tf > t0 ? (tf - t0) / (n_grid - 1) : 1.0
    inv_dt_g = 1.0 / dt_g
    x_buf = ws.u_tmp
    rxns = model.reactions
    role = case_data.count_role

    ll_cases = 0.0
    n_bins = length(case_data.counts)
    @inbounds for b in 1:n_bins
        t_lo = case_data.t_edges[b]
        t_hi = case_data.t_edges[b + 1]
        h = (t_hi - t_lo) / n_sub
        flux_b = 0.0
        for s in 1:n_sub
            t_mid = t_lo + (s - 0.5) * h
            pos = clamp((t_mid - t0) * inv_dt_g + 1.0, 1.0, Float64(n_grid))
            idx0 = min(floor(Int, pos), n_grid - 1)
            frac = pos - idx0
            for si in 1:n_sp
                x_buf[si] = max(0.0, (1.0 - frac) * X_ref[si, idx0] + frac * X_ref[si, idx0 + 1])
            end
            pv_t = isnothing(skyline) ? pv_f : skyline_params_at(skyline, t_mid)
            rate_sum = 0.0
            for rx in rxns
                if rx.role == role
                    ar = eval_propensity(rx, x_buf, pv_t, t_mid)
                    if ar > 0.0 && isfinite(ar)
                        rate_sum += ar
                    end
                end
            end
            flux_b += h * rate_sum
        end
        pv_end = isnothing(skyline) ? pv_f : skyline_params_at(skyline, 0.5 * (t_lo + t_hi))
        p_rep = case_data.reporting_param_idx > 0 ? pv_end[case_data.reporting_param_idx] : case_data.reporting_rate
        (isfinite(p_rep) && p_rep >= 0.0) || return -Inf
        μ_c = p_rep * max(0.0, flux_b)
        y_c = case_data.counts[b]
        if μ_c <= 0.0
            y_c > 0 && return -Inf
        elseif case_data.obs_model === :poisson
            ll_cases += logpdf(Poisson(μ_c), y_c)
        else
            r_nb = case_data.dispersion
            p_nb = clamp(r_nb / (r_nb + μ_c), 1e-15, 1.0 - 1e-15)
            ll_cases += logpdf(NegativeBinomial(r_nb, p_nb), y_c)
        end
        isfinite(ll_cases) || return -Inf
    end
    return ll_cases
end

@inline function _find_rho_pulse_idx(
    rho_pulses::Union{Nothing, Vector{RhoSamplePulse}},
    t_ev::Float64
)::Int
    isnothing(rho_pulses) && return 0
    @inbounds for i in eachindex(rho_pulses)
        if abs(t_ev - rho_pulses[i].time) <= 1e-9
            return i
        end
    end
    return 0
end

"""
    sc_mgp_surrogate_tree_pass(ws::SCSurrogateWorkspace, model::StochasticPhyloModel,
                               tree::MGPTree, pv_f::Vector{Float64}, Λ_samp::Float64;
                               include_sampling=true, finite_sample_F=true,
                               min_y=1e-6, skyline=nothing) -> Float64

Run the backward structured-coalescent genealogy pass over `tree` using the pre-solved
demographic trajectory stored in `ws` (from [`sc_prepare_demography!`](@ref)).
"""
function sc_mgp_surrogate_tree_pass(
    ws::SCSurrogateWorkspace,
    model::StochasticPhyloModel,
    tree::MGPTree,
    pv_f::Vector{Float64},
    Λ_samp::Float64;
    include_sampling::Bool=true,
    finite_sample_F::Bool=true,
    min_y::Float64=1e-6,
    skyline::Union{Nothing, SkylineSchedule}=nothing,
    rho_pulses::Union{Nothing, Vector{RhoSamplePulse}}=nothing,
    case_data::Union{Nothing, CaseCountData}=nothing,
)::Float64
    ws.max_slots >= tree.max_slots ||
        throw(DimensionMismatch("SCSurrogateWorkspace max_slots=$(ws.max_slots) < tree.max_slots=$(tree.max_slots)"))
    m = model.n_demes
    ψ_idx = model.ψ_param_idx
    χ_idx = model.χ_param_idx
    P = ws.P
    w = ws.w_buf

    ll_coal = 0.0
    ll_samp = include_sampling ? -Λ_samp : 0.0
    has_rho = !isnothing(rho_pulses) && !isempty(rho_pulses)
    rho_sampled = has_rho ? zeros(Float64, m, length(rho_pulses)) : nothing

    n_ev = length(tree.events)
    @inbounds for idx in n_ev:-1:1
        ev = tree.events[idx]
        dt = ev.tend - ev.tbeg
        if dt > 0.0 && !isempty(ev.active_slots)
            L_int = _propagate_sc_interval!(ws, ev.active_slots, ev.tbeg, ev.tend, finite_sample_F, min_y)
            isfinite(L_int) || return -Inf
            ll_coal -= L_int
        end

        ev_type = ev.type
        if ev_type == MGP_EPOCH
            continue
        elseif ev_type == MGP_TERMINAL_SAMPLE
            par = ev.par_slot
            t_ev = ev.tbeg
            r_idx = has_rho ? _find_rho_pulse_idx(rho_pulses, t_ev) : 0
            pv_t = isnothing(skyline) ? pv_f : skyline_params_at(skyline, t_ev)
            _interp_Y_raw!(ws, t_ev)
            hint = ev.deme_hint
            Z = 0.0
            for k in 1:m
                if hint > 0 && hint <= m && k != hint
                    w[k] = 0.0
                else
                    rk = if r_idx > 0
                        _rho_for_deme(rho_pulses[r_idx], k)
                    else
                        (ψ_idx[k] > 0 ? pv_t[ψ_idx[k]] : 0.0) + (χ_idx[k] > 0 ? pv_t[χ_idx[k]] : 0.0)
                    end
                    yk = ws.Y_t[k] > 0.0 ? ws.Y_t[k] : 0.0
                    wk = rk * yk
                    w[k] = wk
                    Z += wk
                end
            end
            if Z > 0.0 && isfinite(Z)
                inv_Z = 1.0 / Z
                for k in 1:m
                    pk = w[k] * inv_Z
                    P[k, par] = pk
                    if r_idx > 0
                        rho_sampled[k, r_idx] += pk
                    end
                end
                if include_sampling
                    ll_samp += log(Z)
                end
            else
                include_sampling && return -Inf
                # Pure-coalescent fallback when ψ = χ = 0 (or Y_k == 0 with include_sampling=false)
                Z_fb = 0.0
                for k in 1:m
                    if hint > 0 && hint <= m
                        wk = (k == hint) ? 1.0 : 0.0
                    else
                        rk = (ψ_idx[k] > 0 ? pv_t[ψ_idx[k]] : 0.0) + (χ_idx[k] > 0 ? pv_t[χ_idx[k]] : 0.0)
                        wk = rk > 0.0 ? rk : (model.can_sample[k] ? max(ws.Y_t[k], min_y) : 0.0)
                    end
                    w[k] = wk
                    Z_fb += wk
                end
                if Z_fb <= 0.0
                    for k in 1:m
                        w[k] = max(ws.Y_t[k], min_y)
                        Z_fb += w[k]
                    end
                end
                inv_Z = 1.0 / Z_fb
                for k in 1:m
                    P[k, par] = w[k] * inv_Z
                end
            end
        elseif ev_type == MGP_INLINE_SAMPLE
            par = ev.par_slot
            ch = ev.child_slots[1]
            t_ev = ev.tbeg
            r_idx = has_rho ? _find_rho_pulse_idx(rho_pulses, t_ev) : 0
            if r_idx > 0 && rho_pulses[r_idx].destructive
                return -Inf
            end
            pv_t = isnothing(skyline) ? pv_f : skyline_params_at(skyline, t_ev)
            hint = ev.deme_hint
            Z = 0.0
            sum_ψ = 0.0
            for k in 1:m
                if hint > 0 && hint <= m && k != hint
                    w[k] = 0.0
                else
                    ψk = if r_idx > 0
                        _rho_for_deme(rho_pulses[r_idx], k)
                    else
                        ψ_idx[k] > 0 ? pv_t[ψ_idx[k]] : 0.0
                    end
                    sum_ψ += ψk
                    wk = ψk * P[k, ch]
                    w[k] = wk
                    Z += wk
                end
            end
            (Z > 0.0 && isfinite(Z)) || return -Inf
            inv_Z = 1.0 / Z
            for k in 1:m
                pk = w[k] * inv_Z
                P[k, par] = pk
                if r_idx > 0
                    rho_sampled[k, r_idx] += pk
                end
            end
            if include_sampling
                ll_samp += log(Z)
            elseif sum_ψ > 0.0
                ll_coal += log(Z / sum_ψ)
            end
        elseif ev_type == MGP_BRANCH
            c1 = ev.child_slots[1]
            c2 = ev.child_slots[2]
            inc = _sc_coalesce_pair!(ws, c1, c2, ev.par_slot, ev.tbeg, ev.deme_hint, min_y)
            isfinite(inc) || return -Inf
            ll_coal += inc
        elseif ev_type == MGP_ROOT
            if length(ev.child_slots) == 2
                # Bifurcating root without stem
                inc = _sc_coalesce_pair!(ws, ev.child_slots[1], ev.child_slots[2], 0, ev.tbeg, ev.deme_hint, min_y)
                isfinite(inc) || return -Inf
                ll_coal += inc
            elseif ev.deme_hint > 0 && ev.deme_hint <= m && !isempty(ev.child_slots)
                pr = P[ev.deme_hint, ev.child_slots[1]]
                pr > 0.0 || return -Inf
                ll_coal += log(pr)
            end
        end
    end

    # Unsampled infected penalty at contemporaneous rho-sampling pulses.
    # For ρk >= 1.0, use a smooth Poisson excess-prevalence log-factor (-n_unsamp) instead of
    # hard -Inf so the surrogate preserves positive support wherever the stochastic PF does.
    if include_sampling && has_rho
        @inbounds for r_i in eachindex(rho_pulses)
            rp = rho_pulses[r_i]
            _interp_Y_raw!(ws, rp.time)
            for k in 1:m
                ρk = _rho_for_deme(rp, k)
                ρk > 0.0 || continue
                n_unsamp = max(0.0, ws.Y_t[k] - rho_sampled[k, r_i])
                if ρk >= 1.0
                    n_unsamp > 0.0 && (ll_samp -= n_unsamp)
                elseif n_unsamp > 0.0
                    ll_samp += n_unsamp * log1p(-ρk)
                end
            end
        end
    end

    # Epidemiological case-count observation log-likelihood
    ll_cases = isnothing(case_data) ? 0.0 : sc_case_data_loglik(ws, model, pv_f, case_data; skyline = skyline)
    isfinite(ll_cases) || return -Inf

    tot = ll_coal + ll_samp + ll_cases
    return isfinite(tot) ? tot : -Inf
end

"""
    sc_mgp_surrogate_loglik(model::StochasticPhyloModel, tree::MGPTree, u0, pvec;
                                include_sampling=true, n_grid=129,
                                finite_sample_F=true, min_y=1e-6,
                                skyline=nothing, workspace=nothing) -> Float64

Fast, model-agnostic deterministic Volz (2012) marginal structured coalescent (`SC`) + optional
sequential sampling-rate surrogate log-likelihood evaluated directly on any
`StochasticPhyloModel` and `MGPTree` (single-root trees or multi-root forests,
with terminal and inline sampled ancestors, and arbitrary `m >= 1` infected stages).

When `include_sampling=true`, adds the deterministic inhomogeneous-Poisson
sampling-rate log-likelihood:
```
  sum_{terminal i} log(sum_k (ψ_k + χ_k) X_k(t_i))
+ sum_{inline j}   log(sum_k ψ_k p_{ch, k}(t_j))
- integral_{t0}^{tf} sum_k (ψ_k + χ_k) X_k(t) dt
```
while initializing each terminal tip's backward stage distribution to the
normalized conditional weights `p_b(t_i) ∝ (ψ_k + χ_k) X_k(t_i)` (so tip stage
weights are never double-counted).
"""
function sc_mgp_surrogate_loglik(
    model::StochasticPhyloModel,
    tree::MGPTree,
    u0,
    pvec;
    include_sampling::Bool=true,
    n_grid::Int=129,
    finite_sample_F::Bool=true,
    min_y::Float64=1e-6,
    skyline::Union{Nothing, SkylineSchedule}=nothing,
    rho_pulses::Union{Nothing, Vector{RhoSamplePulse}}=nothing,
    case_data::Union{Nothing, CaseCountData}=nothing,
    workspace::Union{Nothing, SCSurrogateWorkspace}=nothing,
)::Float64
    u0_f = u0 isa Vector{Float64} ? u0 : (u0 isa AbstractVector ? Float64.(u0) : pack_state(model, u0))
    pv_f = pvec isa Vector{Float64} ? pvec : (pvec isa AbstractVector ? Float64.(pvec) : pack_params(model, pvec))

    ws = if isnothing(workspace) || workspace.m != model.n_demes ||
            workspace.n_sp != model.n_species || workspace.n_grid != n_grid ||
            workspace.max_slots < tree.max_slots
        SCSurrogateWorkspace(model, tree.max_slots; n_grid=n_grid)
    else
        workspace
    end

    ok, Λ_samp = sc_prepare_demography!(ws, model, u0_f, pv_f, tree.t0, tree.tf; skyline=skyline)
    ok || return -Inf

    return sc_mgp_surrogate_tree_pass(
        ws, model, tree, pv_f, Λ_samp;
        include_sampling = include_sampling,
        finite_sample_F = finite_sample_F,
        min_y = min_y,
        skyline = skyline,
        rho_pulses = rho_pulses,
        case_data = case_data,
    )
end

function sc_mgp_surrogate_loglik(
    model::StochasticPhyloModel,
    tree::PhyloTree,
    u0,
    pvec;
    t0::Real=0.0,
    tf::Union{Nothing, Real}=nothing,
    kwargs...,
)::Float64
    return sc_mgp_surrogate_loglik(model, mgp_tree(tree; t0=t0, tf=tf), u0, pvec; kwargs...)
end

"""
    build_sc_da_surrogate(model::StochasticPhyloModel, tree, u0, fixed_params,
                              infer_params; include_sampling=true, n_grid=129,
                              finite_sample_F=true, min_y=1e-6,
                              skyline=nothing, skyline_infer_params=...,
                              u0_params=..., susceptible_species=nothing,
                              infer_t0=false, t0_ref=nothing) -> Function

Build a fast, thread-safe, pre-allocated closure `θlog -> Float64` evaluating
[`sc_mgp_surrogate_loglik`](@ref) in unconstrained log-parameter space, ready
to plug directly into `run_cpm_pmmh(...; da_loglik=...)`.
"""
function build_sc_da_surrogate(
    model::StochasticPhyloModel,
    tree::MGPTree,
    u0,
    fixed_params::NamedTuple,
    infer_params::Vector{Symbol};
    skyline_infer_params::Vector{Pair{Symbol, Int}}=Pair{Symbol, Int}[],
    u0_params::Vector{Symbol}=Symbol[],
    susceptible_species::Union{Nothing, Symbol}=nothing,
    infer_t0::Bool=false,
    t0_ref::Union{Nothing, Real}=nothing,
    skyline::Union{Nothing, SkylineSchedule}=nothing,
    include_sampling::Bool=true,
    n_grid::Int=129,
    finite_sample_F::Bool=true,
    min_y::Float64=1e-6,
)
    u0_f = u0 isa AbstractVector ? Float64.(u0) : pack_state(model, u0)
    sp_map = Dict{Symbol, Int}(nm => i for (i, nm) in enumerate(model.species_names))
    u0_idx = [haskey(sp_map, s) ? sp_map[s] : throw(ArgumentError("u0_param :$s not in model.species_names")) for s in u0_params]
    susc_idx = if isnothing(susceptible_species)
        0
    else
        haskey(sp_map, susceptible_species) || throw(ArgumentError("susceptible_species :$susceptible_species not in model.species_names"))
        sp_map[susceptible_species]
    end
    total_u0 = sum(u0_f)

    earliest_nonroot = tree.tf
    for ev in tree.events
        if ev.type != MGP_ROOT && ev.tbeg < earliest_nonroot
            earliest_nonroot = ev.tbeg
        end
    end
    max_t0_allowed = earliest_nonroot
    if !isnothing(skyline) && !isempty(skyline.change_times)
        max_t0_allowed = min(max_t0_allowed, minimum(skyline.change_times))
    end
    t0_ref_val = isnothing(t0_ref) ? max_t0_allowed : Float64(t0_ref)
    if infer_t0 && t0_ref_val > max_t0_allowed + 1e-12
        throw(ArgumentError("t0_ref ($t0_ref_val) cannot exceed earliest event/epoch time ($max_t0_allowed) when infer_t0=true"))
    end

    base_pv = pack_params(model, fixed_params)
    p_map = Dict{Symbol, Int}(nm => i for (i, nm) in enumerate(model.param_names))
    infer_idx = [p_map[s] for s in infer_params]
    sk_infer_idx = Tuple{Int, Int}[]
    if !isempty(skyline_infer_params)
        isnothing(skyline) && throw(ArgumentError("`skyline_infer_params` requires `skyline`"))
        n_ep = length(skyline.epoch_params)
        for (psym, ep_i) in skyline_infer_params
            haskey(p_map, psym) || throw(ArgumentError("skyline_infer_param :$psym not in model.param_names"))
            1 <= ep_i <= n_ep || throw(ArgumentError("skyline epoch index $ep_i out of range 1:$n_ep"))
            push!(sk_infer_idx, (p_map[psym], ep_i))
        end
    end

    n_p = length(infer_idx)
    n_sk = length(sk_infer_idx)
    n_u = length(u0_idx)
    expected_d = n_p + n_sk + n_u + (infer_t0 ? 1 : 0)

    # Per-thread pre-allocated buffers for zero-allocation AND thread-safe multi-chain evaluation
    n_slots = max(1, Threads.maxthreadid())
    ws_pool = [SCSurrogateWorkspace(model, tree.max_slots; n_grid=n_grid) for _ in 1:n_slots]
    pv_pool = [copy(base_pv) for _ in 1:n_slots]
    u0_pool = [copy(u0_f) for _ in 1:n_slots]
    sk_pool = isnothing(skyline) ? nothing :
              [SkylineSchedule(copy(skyline.change_times), [copy(ep) for ep in skyline.epoch_params]) for _ in 1:n_slots]
    pool_lock = ReentrantLock()

    function _surrogate_ll(θ_log::AbstractVector{<:Real})::Float64
        length(θ_log) == expected_d ||
            throw(DimensionMismatch("Expected θ_log of length $expected_d, got $(length(θ_log))"))
        tid = Threads.threadid()
        if tid > length(ws_pool)
            lock(pool_lock) do
                while length(ws_pool) < tid
                    push!(ws_pool, SCSurrogateWorkspace(model, tree.max_slots; n_grid=n_grid))
                    push!(pv_pool, copy(base_pv))
                    push!(u0_pool, copy(u0_f))
                    if !isnothing(sk_pool)
                        push!(sk_pool, SkylineSchedule(copy(skyline.change_times), [copy(ep) for ep in skyline.epoch_params]))
                    end
                end
            end
        end

        ws = @inbounds ws_pool[tid]
        pv_buf = @inbounds pv_pool[tid]
        u0_buf = @inbounds u0_pool[tid]
        sk_use = isnothing(sk_pool) ? nothing : (@inbounds sk_pool[tid])

        copyto!(pv_buf, base_pv)
        @inbounds for j in 1:n_p
            v = exp(Float64(θ_log[j]))
            isfinite(v) || return -Inf
            pv_buf[infer_idx[j]] = v
        end

        if !isnothing(skyline) && !isnothing(sk_use)
            for ei in eachindex(skyline.epoch_params)
                copyto!(sk_use.epoch_params[ei], skyline.epoch_params[ei])
                @inbounds for j in 1:n_p
                    sk_use.epoch_params[ei][infer_idx[j]] = pv_buf[infer_idx[j]]
                end
            end
            @inbounds for j in 1:n_sk
                pidx, ei = sk_infer_idx[j]
                v = exp(Float64(θ_log[n_p + j]))
                isfinite(v) || return -Inf
                sk_use.epoch_params[ei][pidx] = v
            end
        end

        copyto!(u0_buf, u0_f)
        if n_u > 0
            @inbounds for j in 1:n_u
                v = exp(Float64(θ_log[n_p + n_sk + j]))
                isfinite(v) || return -Inf
                u0_buf[u0_idx[j]] = v
            end
            if susc_idx > 0
                s_other = 0.0
                @inbounds for si in eachindex(u0_buf)
                    si == susc_idx && continue
                    s_other += u0_buf[si]
                end
                s_rem = total_u0 - s_other
                s_rem >= 0.0 || return -Inf
                u0_buf[susc_idx] = s_rem
            end
        end

        tree_use = if infer_t0
            dt0 = exp(Float64(θ_log[end]))
            new_t0 = t0_ref_val - dt0
            isfinite(new_t0) || return -Inf
            if !isnothing(skyline) && !isempty(skyline.change_times) && new_t0 > minimum(skyline.change_times) + 1e-12
                return -Inf
            end
            shift_tree_t0(tree, new_t0)
        else
            tree
        end

        return sc_mgp_surrogate_loglik(
            model, tree_use, u0_buf, pv_buf;
            include_sampling=include_sampling,
            n_grid=n_grid,
            finite_sample_F=finite_sample_F,
            min_y=min_y,
            skyline=sk_use,
            workspace=ws,
        )
    end

    return _surrogate_ll
end

function build_sc_da_surrogate(
    model::StochasticPhyloModel,
    tree::PhyloTree,
    u0,
    fixed_params::NamedTuple,
    infer_params::Vector{Symbol};
    t0::Real=0.0,
    tf::Union{Nothing, Real}=nothing,
    kwargs...,
)
    return build_sc_da_surrogate(model, mgp_tree(tree; t0=t0, tf=tf), u0, fixed_params, infer_params; kwargs...)
end

"""
    sc_mgp_laplace_fit(model::StochasticPhyloModel, tree::MGPTree, u0,
                           fixed_params, infer_params, init_vals, log_prior_fn;
                           include_sampling=true, n_grid=129, finite_sample_F=true,
                           min_y=1e-6, scale_factor=2.38, min_eig=1e-4,
                           cov_inflate=1.0, maxiters=200, fd_eps=1e-4,
                           kwargs...) -> NamedTuple

Fast Laplace approximation to the deterministic Volz (2012) marginal structured coalescent (`SC`) (+ sampling-rate)
surrogate posterior in unconstrained log-parameter space on ANY `MGPTree`
(single-root or multi-root forest).

Returns `(init_vals, log_map, laplace_cov, proposal_cov, neg_hessian,
logpost_map, converged, da_loglik)` ready to pass into `run_cpm_pmmh` for
SC-Laplace RW preconditioning (`proposal_cov`), independent/mixture
Student-t proposals (`indep_prop_mean=fit.log_map`,
`indep_prop_cov=fit.laplace_cov`), and Delayed Acceptance (`da_loglik=fit.da_loglik`).
"""
function sc_mgp_laplace_fit(
    model::StochasticPhyloModel,
    tree::MGPTree,
    u0,
    fixed_params::NamedTuple,
    infer_params::Vector{Symbol},
    init_vals::AbstractVector{<:Real},
    log_prior_fn::Function;
    include_sampling::Bool=true,
    n_grid::Int=129,
    finite_sample_F::Bool=true,
    min_y::Float64=1e-6,
    scale_factor::Float64=2.38,
    min_eig::Float64=1e-4,
    cov_inflate::Float64=1.0,
    maxiters::Int=200,
    fd_eps::Float64=1e-4,
    kwargs...,
)
    da_ll = build_sc_da_surrogate(
        model, tree, u0, fixed_params, infer_params;
        include_sampling=include_sampling, n_grid=n_grid,
        finite_sample_F=finite_sample_F, min_y=min_y, kwargs...,
    )
    d = length(init_vals)
    x0 = log.(Float64.(init_vals))

    function _neg_lpost(x::AbstractVector{Float64})::Float64
        all(isfinite, x) || return 1e12
        any(xi -> abs(xi) > 20.0, x) && return 1e12
        θ = exp.(x)
        lp = Float64(log_prior_fn(θ)) + sum(x)
        isfinite(lp) || return 1e12
        ll = da_ll(x)
        val = -(ll + lp)
        return isfinite(val) ? val : 1e12
    end

    # Stage 1: LBFGS with central finite-difference gradient (with NelderMead fallback)
    function _grad!(g, x)
        xh = copy(x)
        @inbounds for i in 1:d
            h = fd_eps * max(1.0, abs(x[i]))
            xh[i] = x[i] + h
            fp = _neg_lpost(xh)
            xh[i] = x[i] - h
            fm = _neg_lpost(xh)
            xh[i] = x[i]
            g[i] = (fp - fm) / (2.0 * h)
        end
        return nothing
    end

    opt = Optim.optimize(
        _neg_lpost, _grad!, x0, Optim.LBFGS(),
        Optim.Options(iterations=maxiters, g_tol=1e-5),
    )
    x_map = copy(Optim.minimizer(opt))
    f_map = Optim.minimum(opt)
    conv = Optim.converged(opt)

    if !conv || !isfinite(f_map) || f_map >= 1e11
        opt_nm = Optim.optimize(_neg_lpost, x0, Optim.NelderMead(), Optim.Options(iterations=maxiters * 4))
        if Optim.minimum(opt_nm) < f_map
            x_map = copy(Optim.minimizer(opt_nm))
            f_map = Optim.minimum(opt_nm)
            conv = Optim.converged(opt_nm)
        end
    end

    # Central finite-difference Hessian at x_map
    H = zeros(Float64, d, d)
    f0 = _neg_lpost(x_map)
    hs = [fd_eps * max(1.0, abs(x_map[i])) for i in 1:d]
    xp = copy(x_map)
    for i in 1:d
        hi = hs[i]
        xp[i] = x_map[i] + hi; fp = _neg_lpost(xp)
        xp[i] = x_map[i] - hi; fm = _neg_lpost(xp)
        xp[i] = x_map[i]
        H[i, i] = (fp - 2.0 * f0 + fm) / (hi * hi)
        for j in (i + 1):d
            hj = hs[j]
            xp[i] = x_map[i] + hi; xp[j] = x_map[j] + hj; fpp = _neg_lpost(xp)
            xp[i] = x_map[i] + hi; xp[j] = x_map[j] - hj; fpm = _neg_lpost(xp)
            xp[i] = x_map[i] - hi; xp[j] = x_map[j] + hj; fmp = _neg_lpost(xp)
            xp[i] = x_map[i] - hi; xp[j] = x_map[j] - hj; fmm = _neg_lpost(xp)
            xp[i] = x_map[i]; xp[j] = x_map[j]
            hij = (fpp - fpm - fmp + fmm) / (4.0 * hi * hj)
            H[i, j] = hij
            H[j, i] = hij
        end
    end

    H_sym = Symmetric(0.5 .* (H .+ H'))
    eig = eigen(H_sym)
    λ_safe = [isfinite(v) && v > min_eig ? v : min_eig for v in eig.values]
    Σ_lap = (cov_inflate) .* (eig.vectors * Diagonal(1.0 ./ λ_safe) * eig.vectors')
    Σ_lap = 0.5 .* (Σ_lap .+ Σ_lap')
    prop_cov = (scale_factor * scale_factor / d) .* Σ_lap

    return (
        init_vals = exp.(x_map),
        log_map = x_map,
        laplace_cov = Σ_lap,
        proposal_cov = prop_cov,
        neg_hessian = Matrix(H_sym),
        logpost_map = -f_map,
        converged = conv,
        da_loglik = da_ll,
    )
end

function sc_mgp_laplace_fit(
    model::StochasticPhyloModel,
    tree::PhyloTree,
    u0,
    fixed_params::NamedTuple,
    infer_params::Vector{Symbol},
    init_vals::AbstractVector{<:Real},
    log_prior_fn::Function;
    t0::Real=0.0,
    tf::Union{Nothing, Real}=nothing,
    kwargs...,
)
    return sc_mgp_laplace_fit(
        model, mgp_tree(tree; t0=t0, tf=tf), u0, fixed_params, infer_params, init_vals, log_prior_fn;
        kwargs...,
    )
end

# ---------------------------------------------------------------------------
# ForwardDiff.Dual-Generic Differentiable SC-MGP Surrogate (for Stage-1 HMC)
# ---------------------------------------------------------------------------

@inline function _det_rhs_ad!(
    du::Vector{T},
    u::AbstractVector{T},
    model::StochasticPhyloModel,
    pvec::AbstractVector{T},
    t::T,
) where {T<:Real}
    fill!(du, zero(T))
    @inbounds for rx in model.reactions
        a = eval_propensity(rx, u, pvec, t)
        if _primal_val(a) > 0.0
            for (si, st) in rx.nz_stoich
                du[si] += T(st) * a
            end
        end
    end
    inf_idx = model.infected_idx
    χ_idx = model.χ_param_idx
    dest_idx = model.destruct_target_idx
    @inbounds for k in 1:model.n_demes
        ci = χ_idx[k]
        if ci > 0 && _primal_val(pvec[ci]) > 0.0
            sp_i = inf_idx[k]
            uk = _primal_val(u[sp_i]) > 0.0 ? u[sp_i] : zero(T)
            rem = pvec[ci] * uk
            du[sp_i] -= rem
            di = dest_idx[k]
            if di > 0
                du[di] += rem
            end
        end
    end
    return nothing
end

@inline function _tot_samp_ad(u::AbstractVector{T}, model::StochasticPhyloModel, pvec::AbstractVector{T})::T where {T<:Real}
    s = zero(T)
    inf_idx = model.infected_idx
    ψ_idx = model.ψ_param_idx
    χ_idx = model.χ_param_idx
    @inbounds for k in 1:model.n_demes
        rk = (ψ_idx[k] > 0 ? pvec[ψ_idx[k]] : zero(T)) + (χ_idx[k] > 0 ? pvec[χ_idx[k]] : zero(T))
        if _primal_val(rk) > 0.0
            xk = u[inf_idx[k]]
            if _primal_val(xk) > 0.0
                s += rk * xk
            end
        end
    end
    return s
end

@inline function _exp_col_gen_ad!(M_out::Matrix{T}, R::Matrix{T}, dt::T, m::Int, T1::Matrix{T}, T2::Matrix{T}) where {T<:Real}
    if m == 2
        @inbounds begin
            r12 = _primal_val(R[1, 2]) > 0.0 ? R[1, 2] : zero(T)
            r21 = _primal_val(R[2, 1]) > 0.0 ? R[2, 1] : zero(T)
            lam = r12 + r21
            if _primal_val(lam * dt) <= 1e-15
                M_out[1, 1] = one(T); M_out[1, 2] = zero(T)
                M_out[2, 1] = zero(T); M_out[2, 2] = one(T)
            else
                inv_lam = one(T) / lam
                π1 = r12 * inv_lam
                π2 = r21 * inv_lam
                e = exp(-lam * dt)
                om = one(T) - e
                M_out[1, 1] = π1 + π2 * e
                M_out[2, 1] = π2 * om
                M_out[1, 2] = π1 * om
                M_out[2, 2] = π2 + π1 * e
            end
        end
        return nothing
    end
    max_diag = 0.0
    @inbounds for l in 1:m
        d = _primal_val(-R[l, l] * dt)
        d > max_diag && (max_diag = d)
    end
    if max_diag <= 1e-15
        @inbounds for j in 1:m, i in 1:m
            M_out[i, j] = (i == j) ? one(T) : zero(T)
        end
        return nothing
    end
    s = 0
    scale = 1.0
    while max_diag * scale > 0.25 && s < 24
        s += 1
        scale *= 0.5
    end
    dt_s = dt * T(scale)
    @inbounds for j in 1:m, i in 1:m
        T1[i, j] = dt_s * R[i, j]
    end
    @inbounds for j in 1:m, i in 1:m
        M_out[i, j] = (i == j ? one(T) : zero(T)) + T(0.25) * T1[i, j]
    end
    mul!(T2, T1, M_out)
    @inbounds for j in 1:m, i in 1:m
        M_out[i, j] = (i == j ? one(T) : zero(T)) + T(1.0 / 3.0) * T2[i, j]
    end
    mul!(T2, T1, M_out)
    @inbounds for j in 1:m, i in 1:m
        M_out[i, j] = (i == j ? one(T) : zero(T)) + T(0.5) * T2[i, j]
    end
    mul!(T2, T1, M_out)
    @inbounds for j in 1:m, i in 1:m
        M_out[i, j] = (i == j ? one(T) : zero(T)) + T2[i, j]
    end
    for _ in 1:s
        mul!(T2, M_out, M_out)
        copyto!(M_out, T2)
    end
    @inbounds for j in 1:m
        cs = zero(T)
        for i in 1:m
            v = _primal_val(M_out[i, j]) > 0.0 ? M_out[i, j] : zero(T)
            M_out[i, j] = v
            cs += v
        end
        if _primal_val(cs) > 0.0
            inv_cs = one(T) / cs
            for i in 1:m
                M_out[i, j] *= inv_cs
            end
        end
    end
    return nothing
end

"""
    sc_mgp_surrogate_loglik_ad(model::StochasticPhyloModel, tree::MGPTree, u0, params;
                               t0_override=nothing, event_tbeg=nothing, event_tend=nothing,
                               include_sampling=true, n_grid=129, finite_sample_F=true,
                               min_y=1e-6, skyline=nothing, rho_pulses=nothing,
                               case_data=nothing) -> T

`ForwardDiff.Dual`-generic deterministic Volz structured-coalescent MGP surrogate
log-likelihood. Accepts `ForwardDiff.Dual` numbers in `u0`, `params`, `t0_override`,
and optionally `event_tbeg` / `event_tend` (for reversible Stage-1 HMC over both
epidemiological parameters and tree node heights).
"""
function sc_mgp_surrogate_loglik_ad(
    model::StochasticPhyloModel,
    tree::MGPTree,
    u0,
    params;
    t0_override::Union{Nothing, Real}=nothing,
    event_tbeg::Union{Nothing, AbstractVector{<:Real}}=nothing,
    event_tend::Union{Nothing, AbstractVector{<:Real}}=nothing,
    include_sampling::Bool=true,
    n_grid::Int=129,
    finite_sample_F::Bool=true,
    min_y::Float64=1e-6,
    skyline::Union{Nothing, SkylineSchedule}=nothing,
    rho_pulses::Union{Nothing, Vector{RhoSamplePulse}}=nothing,
    case_data::Union{Nothing, CaseCountData}=nothing,
)
    u0_raw = u0 isa AbstractVector ? collect(u0) : pack_state(model, u0)
    pv_raw = params isa AbstractVector ? collect(params) : pack_params(model, params)
    T = promote_type(
        Float64, eltype(u0_raw), eltype(pv_raw),
        t0_override === nothing ? Float64 : typeof(t0_override),
        event_tbeg === nothing ? Float64 : eltype(event_tbeg),
        event_tend === nothing ? Float64 : eltype(event_tend),
    )
    if T === Float64 && t0_override === nothing && event_tbeg === nothing && event_tend === nothing
        return sc_mgp_surrogate_loglik(
            model, tree, Float64.(u0_raw), Float64.(pv_raw);
            include_sampling=include_sampling, n_grid=n_grid,
            finite_sample_F=finite_sample_F, min_y=min_y,
            skyline=skyline, rho_pulses=rho_pulses, case_data=case_data,
        )
    end
    u0_t = Vector{T}(u0_raw)
    pv_t = Vector{T}(pv_raw)
    t0_t = t0_override === nothing ? T(tree.t0) : T(t0_override)
    tf_t = T(tree.tf)
    (_primal_val(tf_t) >= _primal_val(t0_t)) || return T(-Inf)

    n_sp = model.n_species
    m = model.n_demes
    ng = max(3, n_grid)
    dt_grid = ng > 1 && _primal_val(tf_t - t0_t) > 0.0 ? (tf_t - t0_t) / T(ng - 1) : zero(T)
    t_grid = Vector{T}(undef, ng)
    @inbounds for j in 1:ng
        t_grid[j] = t0_t + T(j - 1) * dt_grid
    end
    X_ref = Matrix{T}(undef, n_sp, ng)
    @inbounds for i in 1:n_sp
        isfinite(_primal_val(u0_t[i])) || return T(-Inf)
        X_ref[i, 1] = _primal_val(u0_t[i]) > 0.0 ? u0_t[i] : zero(T)
    end

    # Forward RK4 demographic ODE
    Λ_samp = zero(T)
    k1x = zeros(T, n_sp); k2x = zeros(T, n_sp); k3x = zeros(T, n_sp); k4x = zeros(T, n_sp)
    ut = zeros(T, n_sp); um = zeros(T, n_sp)
    if _primal_val(dt_grid) > 0.0
        pv_primal = Float64[_primal_val(x) for x in pv_t]
        u0_primal = Float64[_primal_val(x) for x in u0_t]
        max_rate = 0.0
        tot_u0 = sum(max(0.0, x) for x in u0_primal)
        n_ep = isnothing(skyline) ? 1 : length(skyline.epoch_params)
        for ep_i in 1:n_ep
            pv_e = isnothing(skyline) ? pv_primal : skyline.epoch_params[ep_i]
            for rx in model.reactions
                r = if !rx.has_custom_rate
                    rv = rx.rate_param_idx > 0 ? abs(pv_e[rx.rate_param_idx] * rx.rate_scale) : abs(rx.rate_scale)
                    if rx.div_pop
                        pop_val = rx.pop_param_idx > 0 ? pv_e[rx.pop_param_idx] : max(1.0, tot_u0)
                        pop_val > 0.0 && (rv /= pop_val)
                    end
                    rv
                else
                    abs(_eval_custom_rate_f64(rx, u0_primal, pv_e, 0.5 * (_primal_val(t0_t) + _primal_val(tf_t))))
                end
                if !rx.only_use_rate && (length(rx.reactant_idx) >= 2 || any(>(1), rx.reactant_stoich))
                    max_u = 1.0
                    for ri in rx.reactant_idx
                        u0_primal[ri] > max_u && (max_u = u0_primal[ri])
                    end
                    r *= max_u
                end
                r > max_rate && (max_rate = r)
            end
            for k in 1:m
                ψk = model.ψ_param_idx[k] > 0 ? pv_e[model.ψ_param_idx[k]] : 0.0
                χk = model.χ_param_idx[k] > 0 ? pv_e[model.χ_param_idx[k]] : 0.0
                (ψk + χk) > max_rate && (max_rate = ψk + χk)
            end
        end
        isfinite(max_rate) || return T(-Inf)

        function _rk4_subseg_ad!(ta_s, tb_s, pv_seg)
            seg_dt = tb_s - ta_s
            _primal_val(seg_dt) <= 0.0 && return (true, zero(T))
            raw_sub = max_rate * _primal_val(seg_dt) / 0.30
            n_sub_seg = (!isfinite(raw_sub) || raw_sub >= 32.0) ? 32 : max(1, ceil(Int, raw_sub))
            h = seg_dt / T(n_sub_seg)
            h6 = h / T(6.0)
            dΛ = zero(T)
            for s_i in 1:n_sub_seg
                ts0 = ta_s + T(s_i - 1) * h
                tsm = ts0 + T(0.5) * h
                ts1 = ts0 + h
                s1 = _tot_samp_ad(ut, model, pv_seg)
                _det_rhs_ad!(k1x, ut, model, pv_seg, ts0)
                for i in 1:n_sp; v = ut[i] + T(0.5) * h * k1x[i]; um[i] = _primal_val(v) > 0.0 ? v : zero(T); end
                s2 = _tot_samp_ad(um, model, pv_seg)
                _det_rhs_ad!(k2x, um, model, pv_seg, tsm)
                for i in 1:n_sp; v = ut[i] + T(0.5) * h * k2x[i]; um[i] = _primal_val(v) > 0.0 ? v : zero(T); end
                s3 = _tot_samp_ad(um, model, pv_seg)
                _det_rhs_ad!(k3x, um, model, pv_seg, tsm)
                for i in 1:n_sp; v = ut[i] + h * k3x[i]; um[i] = _primal_val(v) > 0.0 ? v : zero(T); end
                s4 = _tot_samp_ad(um, model, pv_seg)
                _det_rhs_ad!(k4x, um, model, pv_seg, ts1)
                for i in 1:n_sp
                    v = ut[i] + h6 * (k1x[i] + T(2.0) * k2x[i] + T(2.0) * k3x[i] + k4x[i])
                    (isfinite(_primal_val(v)) && _primal_val(v) < 1e100) || return (false, zero(T))
                    ut[i] = _primal_val(v) > 0.0 ? v : zero(T)
                end
                dΛ += h6 * (s1 + T(2.0) * s2 + T(2.0) * s3 + s4)
                (isfinite(_primal_val(dΛ)) && _primal_val(dΛ) < 1e100) || return (false, zero(T))
            end
            return (true, dΛ)
        end

        for j in 1:(ng - 1)
            ta = t_grid[j]; tb = t_grid[j + 1]
            for i in 1:n_sp; ut[i] = X_ref[i, j]; end
            if isnothing(skyline) || isempty(skyline.change_times)
                pv_seg = isnothing(skyline) ? pv_t : Vector{T}(skyline.epoch_params[1])
                ok_s, dΛ = _rk4_subseg_ad!(ta, tb, pv_seg)
                ok_s || return T(-Inf)
                Λ_samp += dΛ
            else
                ta_cur = ta
                for tc in skyline.change_times
                    if tc > _primal_val(ta_cur) && tc < _primal_val(tb)
                        tc_t = T(tc)
                        pv_seg = Vector{T}(skyline_params_at(skyline, 0.5 * (_primal_val(ta_cur) + tc)))
                        ok_s, dΛ = _rk4_subseg_ad!(ta_cur, tc_t, pv_seg)
                        ok_s || return T(-Inf)
                        Λ_samp += dΛ
                        ta_cur = tc_t
                    end
                end
                pv_seg = Vector{T}(skyline_params_at(skyline, 0.5 * (_primal_val(ta_cur) + _primal_val(tb))))
                ok_s, dΛ = _rk4_subseg_ad!(ta_cur, tb, pv_seg)
                ok_s || return T(-Inf)
                Λ_samp += dΛ
            end
            (isfinite(_primal_val(Λ_samp)) && _primal_val(Λ_samp) < 1e100) || return T(-Inf)
            for i in 1:n_sp; X_ref[i, j + 1] = ut[i]; end
        end
    else
        for j in 2:ng, i in 1:n_sp; X_ref[i, j] = X_ref[i, 1]; end
    end

    # Precompute F_grid, G_grid, Y_grid
    F_grid = zeros(T, m, m, ng)
    G_grid = zeros(T, m, m, ng)
    Y_grid = zeros(T, m, ng)
    inf_idx = model.infected_idx
    for j in 1:ng
        tj = t_grid[j]
        pv_j = isnothing(skyline) ? pv_t : Vector{T}(skyline_params_at(skyline, _primal_val(tj)))
        for i in 1:n_sp; ut[i] = X_ref[i, j]; end
        for k in 1:m
            yk = ut[inf_idx[k]]
            Y_grid[k, j] = _primal_val(yk) > 0.0 ? yk : zero(T)
        end
        for rx in model.reactions
            if rx.role == ROLE_TRANSMISSION || rx.role == ROLE_MIGRATION
                a = eval_propensity(rx, ut, pv_j, tj)
                if _primal_val(a) > 0.0
                    if rx.role == ROLE_TRANSMISSION
                        F_grid[rx.src_deme, rx.dst_deme, j] += a
                    else
                        G_grid[rx.src_deme, rx.dst_deme, j] += a
                    end
                end
            end
        end
    end

    min_y_T = T(min_y)
    F_t = zeros(T, m, m); G_t = zeros(T, m, m); Y_t = zeros(T, m)
    F_off = zeros(T, m, m); G_off = zeros(T, m, m); Rmat = zeros(T, m, m); phi_sym = zeros(T, m, m)
    M_half = zeros(T, m, m); M_tmp1 = zeros(T, m, m); M_tmp2 = zeros(T, m, m)
    A_vec = zeros(T, m); c_vec = zeros(T, m); p_tmp = zeros(T, m); w_buf = zeros(T, m)
    pu_buf = zeros(T, m); pv_buf = zeros(T, m)
    P = zeros(T, m, max(1, tree.max_slots))

    @inline function _interp_fgy_ad!(t_eval, clamp_y::Bool)
        t0_v = _primal_val(t0_t); tf_v = _primal_val(tf_t); tv = _primal_val(t_eval)
        if ng <= 1 || tf_v <= t0_v || tv <= t0_v
            for l in 1:m
                yl = Y_grid[l, 1]
                Y_t[l] = (clamp_y && _primal_val(yl) <= min_y) ? min_y_T : yl
                for k in 1:m; F_t[k, l] = F_grid[k, l, 1]; G_t[k, l] = G_grid[k, l, 1]; end
            end
            return nothing
        elseif tv >= tf_v
            for l in 1:m
                yl = Y_grid[l, ng]
                Y_t[l] = (clamp_y && _primal_val(yl) <= min_y) ? min_y_T : yl
                for k in 1:m; F_t[k, l] = F_grid[k, l, ng]; G_t[k, l] = G_grid[k, l, ng]; end
            end
            return nothing
        end
        frac = (t_eval - t0_t) / (tf_t - t0_t) * T(ng - 1)
        idx = clamp(floor(Int, _primal_val(frac)) + 1, 1, ng - 1)
        w2 = frac - T(idx - 1)
        w1 = one(T) - w2
        for l in 1:m
            yl = w1 * Y_grid[l, idx] + w2 * Y_grid[l, idx + 1]
            Y_t[l] = (clamp_y && _primal_val(yl) <= min_y) ? min_y_T : yl
            for k in 1:m
                F_t[k, l] = w1 * F_grid[k, l, idx] + w2 * F_grid[k, l, idx + 1]
                G_t[k, l] = w1 * G_grid[k, l, idx] + w2 * G_grid[k, l, idx + 1]
            end
        end
        return nothing
    end

    ψ_idx = model.ψ_param_idx
    χ_idx = model.χ_param_idx
    ll_coal = zero(T)
    ll_samp = include_sampling ? -Λ_samp : zero(T)
    has_rho = !isnothing(rho_pulses) && !isempty(rho_pulses)
    rho_sampled = has_rho ? zeros(T, m, length(rho_pulses)) : nothing
    dt_grid_f = _primal_val(dt_grid)

    n_ev = length(tree.events)
    for idx in n_ev:-1:1
        ev = tree.events[idx]
        tb = event_tbeg === nothing ? (ev.type == MGP_ROOT && abs(ev.tbeg - tree.t0) <= 1e-12 ? t0_t : T(ev.tbeg)) : T(event_tbeg[idx])
        te = event_tend === nothing ? (idx < n_ev && tree.events[idx + 1].type == MGP_ROOT && abs(tree.events[idx + 1].tbeg - tree.t0) <= 1e-12 ? t0_t : T(ev.tend)) : T(event_tend[idx])
        dt = te - tb
        dt_v = _primal_val(dt)
        if dt_v > 0.0 && !isempty(ev.active_slots)
            n_act = length(ev.active_slots)
            if m == 1
                if n_act >= 2
                    raw_sub1 = dt_v / max(dt_grid_f, 1e-6)
                    n_sub = (!isfinite(raw_sub1) || raw_sub1 >= 32.0) ? 32 : max(1, ceil(Int, raw_sub1))
                    dh = dt / T(n_sub)
                    pair_fac = T(n_act * (n_act - 1))
                    _interp_fgy_ad!(te, true)
                    h_prev = pair_fac * F_t[1, 1] / (Y_t[1] * Y_t[1])
                    L_int = zero(T)
                    for s in 1:n_sub
                        t1 = te - T(s - 1) * dh
                        tm = t1 - T(0.5) * dh
                        t2 = t1 - dh
                        _interp_fgy_ad!(tm, true); hm = pair_fac * F_t[1, 1] / (Y_t[1] * Y_t[1])
                        _interp_fgy_ad!(t2, true); h_next = pair_fac * F_t[1, 1] / (Y_t[1] * Y_t[1])
                        L_int += (dh / T(6.0)) * (h_prev + T(4.0) * hm + h_next)
                        h_prev = h_next
                    end
                    isfinite(_primal_val(L_int)) || return T(-Inf)
                    ll_coal -= L_int
                end
            else
                _interp_fgy_ad!(T(0.5) * (tb + te), true)
                max_phi = 0.0
                for l in 1:m
                    iYl = 1.0 / _primal_val(Y_t[l])
                    for k in 1:m
                        ps = k == l ? (2.0 * _primal_val(F_t[k, k]) * iYl * iYl) :
                                      ((_primal_val(F_t[k, l]) + _primal_val(F_t[l, k])) / (_primal_val(Y_t[k]) * _primal_val(Y_t[l])))
                        ps > max_phi && (max_phi = ps)
                    end
                end
                c_scale = n_act > 1 ? (n_act - 1) * max_phi : 0.0
                raw_grid = dt_grid_f > 0.0 ? dt_v / max(dt_grid_f, 0.25) : 1.0
                raw_coal = c_scale * dt_v / 0.25
                n_sub = max(1, min(32, max(ceil(Int, min(32.0, raw_grid)), ceil(Int, min(32.0, raw_coal)))))
                dh = dt / T(n_sub); half_dh = T(0.5) * dh
                L_int = zero(T)
                for s in 1:n_sub
                    t_mid = te - (T(s) - T(0.5)) * dh
                    _interp_fgy_ad!(t_mid, true)
                    is_diag_phi = true
                    for l in 1:m
                        inv_Yl = one(T) / Y_t[l]
                        for k in 1:m
                            if k != l
                                F_off[k, l] = F_t[k, l] * inv_Yl
                                G_off[k, l] = G_t[k, l] * inv_Yl
                                ps = (F_t[k, l] + F_t[l, k]) / (Y_t[k] * Y_t[l])
                                phi_sym[k, l] = ps
                                _primal_val(ps) > 0.0 && (is_diag_phi = false)
                            else
                                F_off[k, k] = zero(T); G_off[k, k] = zero(T)
                                phi_sym[k, k] = T(2.0) * F_t[k, k] * (inv_Yl * inv_Yl)
                            end
                        end
                    end
                    use_fin = finite_sample_F && !is_diag_phi
                    if use_fin
                        fill!(A_vec, zero(T))
                        for sl in ev.active_slots, k in 1:m; A_vec[k] += P[k, sl]; end
                    end
                    for l in 1:m
                        cs = zero(T)
                        for k in 1:m
                            if k != l
                                r = if use_fin
                                    uk_r = (Y_t[k] - A_vec[k]) / Y_t[k]
                                    uk_p = _primal_val(uk_r)
                                    uk = uk_p <= 0.0 ? zero(T) : (uk_p >= 1.0 ? one(T) : uk_r)
                                    F_off[k, l] * uk + G_off[k, l]
                                else
                                    F_off[k, l] + G_off[k, l]
                                end
                                Rmat[k, l] = r; cs += r
                            end
                        end
                        Rmat[l, l] = -cs
                    end
                    _exp_col_gen_ad!(M_half, Rmat, half_dh, m, M_tmp1, M_tmp2)
                    for sl in ev.active_slots
                        ssum = zero(T)
                        for k in 1:m
                            acc = zero(T)
                            for l in 1:m; acc += M_half[k, l] * P[l, sl]; end
                            acc = _primal_val(acc) > 0.0 ? acc : zero(T)
                            p_tmp[k] = acc; ssum += acc
                        end
                        if _primal_val(ssum) > 0.0
                            inv_s = one(T) / ssum
                            for k in 1:m; P[k, sl] = p_tmp[k] * inv_s; end
                        end
                    end
                    if n_act >= 2
                        fill!(A_vec, zero(T))
                        for sl in ev.active_slots, k in 1:m; A_vec[k] += P[k, sl]; end
                        for sl in ev.active_slots
                            c_min_idx = 1; c_min_v = Inf
                            for k in 1:m
                                ck = zero(T)
                                if is_diag_phi
                                    rem = A_vec[k] - P[k, sl]
                                    ck = _primal_val(rem) > 0.0 ? phi_sym[k, k] * rem : zero(T)
                                else
                                    for l in 1:m
                                        rem = A_vec[l] - P[l, sl]
                                        _primal_val(rem) > 0.0 && (ck += phi_sym[k, l] * rem)
                                    end
                                end
                                c_vec[k] = ck
                                if _primal_val(ck) < c_min_v
                                    c_min_v = _primal_val(ck); c_min_idx = k
                                end
                            end
                            c_min = c_vec[c_min_idx]
                            Z_sh = zero(T)
                            for k in 1:m
                                v = P[k, sl] * exp(-dh * (c_vec[k] - c_min))
                                p_tmp[k] = v; Z_sh += v
                            end
                            _primal_val(Z_sh) > 0.0 || return T(-Inf)
                            inv_Z = one(T) / Z_sh
                            for k in 1:m; P[k, sl] = p_tmp[k] * inv_Z; end
                            L_int += T(0.5) * (dh * c_min - log(Z_sh))
                        end
                        if use_fin
                            fill!(A_vec, zero(T))
                            for sl in ev.active_slots, k in 1:m; A_vec[k] += P[k, sl]; end
                            for l in 1:m
                                cs = zero(T)
                                for k in 1:m
                                    if k != l
                                        uk_r = (Y_t[k] - A_vec[k]) / Y_t[k]
                                        uk_p = _primal_val(uk_r)
                                        uk = uk_p <= 0.0 ? zero(T) : (uk_p >= 1.0 ? one(T) : uk_r)
                                        r = F_off[k, l] * uk + G_off[k, l]
                                        Rmat[k, l] = r; cs += r
                                    end
                                end
                                Rmat[l, l] = -cs
                            end
                            _exp_col_gen_ad!(M_half, Rmat, half_dh, m, M_tmp1, M_tmp2)
                        end
                    end
                    for sl in ev.active_slots
                        ssum = zero(T)
                        for k in 1:m
                            acc = zero(T)
                            for l in 1:m; acc += M_half[k, l] * P[l, sl]; end
                            acc = _primal_val(acc) > 0.0 ? acc : zero(T)
                            p_tmp[k] = acc; ssum += acc
                        end
                        if _primal_val(ssum) > 0.0
                            inv_s = one(T) / ssum
                            for k in 1:m; P[k, sl] = p_tmp[k] * inv_s; end
                        end
                    end
                end
                isfinite(_primal_val(L_int)) || return T(-Inf)
                ll_coal -= L_int
            end
        end

        ev_type = ev.type
        if ev_type == MGP_EPOCH
            continue
        elseif ev_type == MGP_TERMINAL_SAMPLE
            par = ev.par_slot
            r_idx = has_rho ? _find_rho_pulse_idx(rho_pulses, _primal_val(tb)) : 0
            pv_ev = isnothing(skyline) ? pv_t : Vector{T}(skyline_params_at(skyline, _primal_val(tb)))
            _interp_fgy_ad!(tb, false)
            hint = ev.deme_hint
            Z = zero(T)
            for k in 1:m
                if hint > 0 && hint <= m && k != hint
                    w_buf[k] = zero(T)
                else
                    rk = if r_idx > 0
                        T(_rho_for_deme(rho_pulses[r_idx], k))
                    else
                        (ψ_idx[k] > 0 ? pv_ev[ψ_idx[k]] : zero(T)) + (χ_idx[k] > 0 ? pv_ev[χ_idx[k]] : zero(T))
                    end
                    yk = _primal_val(Y_t[k]) > 0.0 ? Y_t[k] : zero(T)
                    wk = rk * yk
                    w_buf[k] = wk; Z += wk
                end
            end
            if _primal_val(Z) > 0.0 && isfinite(_primal_val(Z))
                inv_Z = one(T) / Z
                for k in 1:m
                    pk = w_buf[k] * inv_Z
                    P[k, par] = pk
                    r_idx > 0 && (rho_sampled[k, r_idx] += pk)
                end
                include_sampling && (ll_samp += log(Z))
            else
                include_sampling && return T(-Inf)
                Z_fb = zero(T)
                for k in 1:m
                    if hint > 0 && hint <= m
                        wk = (k == hint) ? one(T) : zero(T)
                    else
                        rk = (ψ_idx[k] > 0 ? pv_ev[ψ_idx[k]] : zero(T)) + (χ_idx[k] > 0 ? pv_ev[χ_idx[k]] : zero(T))
                        yk_m = _primal_val(Y_t[k]) > min_y ? Y_t[k] : T(min_y)
                        wk = _primal_val(rk) > 0.0 ? rk : (model.can_sample[k] ? yk_m : zero(T))
                    end
                    w_buf[k] = wk; Z_fb += wk
                end
                if _primal_val(Z_fb) <= 0.0
                    for k in 1:m
                        yk_m = _primal_val(Y_t[k]) > min_y ? Y_t[k] : T(min_y)
                        w_buf[k] = yk_m; Z_fb += yk_m
                    end
                end
                inv_Z = one(T) / Z_fb
                for k in 1:m; P[k, par] = w_buf[k] * inv_Z; end
            end
        elseif ev_type == MGP_INLINE_SAMPLE
            par = ev.par_slot; ch = ev.child_slots[1]
            r_idx = has_rho ? _find_rho_pulse_idx(rho_pulses, _primal_val(tb)) : 0
            if r_idx > 0 && rho_pulses[r_idx].destructive
                return T(-Inf)
            end
            pv_ev = isnothing(skyline) ? pv_t : Vector{T}(skyline_params_at(skyline, _primal_val(tb)))
            _interp_fgy_ad!(tb, false)
            hint = ev.deme_hint
            Z = zero(T)
            sum_ψ = zero(T)
            for k in 1:m
                if hint > 0 && hint <= m && k != hint
                    w_buf[k] = zero(T)
                else
                    rk = r_idx > 0 ? T(_rho_for_deme(rho_pulses[r_idx], k)) : (ψ_idx[k] > 0 ? pv_ev[ψ_idx[k]] : zero(T))
                    sum_ψ += rk
                    wk = rk * P[k, ch]
                    w_buf[k] = wk; Z += wk
                end
            end
            (_primal_val(Z) > 0.0 && isfinite(_primal_val(Z))) || return T(-Inf)
            inv_Z = one(T) / Z
            for k in 1:m
                pk = w_buf[k] * inv_Z
                P[k, par] = pk
                r_idx > 0 && (rho_sampled[k, r_idx] += pk)
            end
            if include_sampling
                ll_samp += log(Z)
            elseif _primal_val(sum_ψ) > 0.0
                ll_coal += log(Z / sum_ψ)
            end
        elseif ev_type == MGP_BRANCH
            par = ev.par_slot
            c1 = ev.child_slots[1]; c2 = ev.child_slots[2]
            _interp_fgy_ad!(tb, true)
            for k in 1:m; pu_buf[k] = P[k, c1]; pv_buf[k] = P[k, c2]; end
            corate = zero(T)
            hint = ev.deme_hint
            for k in 1:m
                if hint > 0 && hint <= m && k != hint
                    w_buf[k] = zero(T); continue
                end
                inv_Yk = one(T) / Y_t[k]
                pu_k = pu_buf[k] * inv_Yk; pv_k = pv_buf[k] * inv_Yk
                s_v = zero(T); s_u = zero(T)
                for l in 1:m
                    fkl = F_t[k, l]
                    if _primal_val(fkl) > 0.0
                        inv_Yl = one(T) / Y_t[l]
                        s_v += fkl * (pv_buf[l] * inv_Yl)
                        s_u += fkl * (pu_buf[l] * inv_Yl)
                    end
                end
                wk = pu_k * s_v + pv_k * s_u
                w_buf[k] = wk; corate += wk
            end
            (_primal_val(corate) > 0.0 && isfinite(_primal_val(corate))) || return T(-Inf)
            if par > 0
                inv_c = one(T) / corate
                for k in 1:m; P[k, par] = w_buf[k] * inv_c; end
            end
            ll_coal += log(corate)
        elseif ev_type == MGP_ROOT
            if length(ev.child_slots) == 2
                c1 = ev.child_slots[1]; c2 = ev.child_slots[2]
                _interp_fgy_ad!(tb, true)
                for k in 1:m; pu_buf[k] = P[k, c1]; pv_buf[k] = P[k, c2]; end
                corate = zero(T)
                hint = ev.deme_hint
                for k in 1:m
                    if hint > 0 && hint <= m && k != hint
                        w_buf[k] = zero(T); continue
                    end
                    inv_Yk = one(T) / Y_t[k]
                    pu_k = pu_buf[k] * inv_Yk; pv_k = pv_buf[k] * inv_Yk
                    s_v = zero(T); s_u = zero(T)
                    for l in 1:m
                        fkl = F_t[k, l]
                        if _primal_val(fkl) > 0.0
                            inv_Yl = one(T) / Y_t[l]
                            s_v += fkl * (pv_buf[l] * inv_Yl)
                            s_u += fkl * (pu_buf[l] * inv_Yl)
                        end
                    end
                    wk = pu_k * s_v + pv_k * s_u
                    w_buf[k] = wk; corate += wk
                end
                (_primal_val(corate) > 0.0 && isfinite(_primal_val(corate))) || return T(-Inf)
                ll_coal += log(corate)
            elseif ev.deme_hint > 0 && ev.deme_hint <= m && !isempty(ev.child_slots)
                ph = P[ev.deme_hint, ev.child_slots[1]]
                _primal_val(ph) > 0.0 || return T(-Inf)
                ll_coal += log(ph)
            end
        end
    end

    # Deterministic rho-pulse survival (smooth Poisson survival at ρk >= 1.0 to preserve support)
    if include_sampling && has_rho
        for (r_i, rp) in enumerate(rho_pulses)
            _interp_fgy_ad!(T(rp.time), false)
            for k in 1:m
                ρk = _rho_for_deme(rp, k)
                ρk > 0.0 || continue
                yk = _primal_val(Y_t[k]) > 0.0 ? Y_t[k] : zero(T)
                unsamp = yk - rho_sampled[k, r_i]
                if ρk >= 1.0
                    _primal_val(unsamp) > 0.0 && (ll_samp -= unsamp)
                elseif _primal_val(unsamp) > 0.0
                    ll_samp += unsamp * T(log1p(-ρk))
                end
            end
        end
    end

    # Deterministic case-count observation likelihood (ForwardDiff-compatible!)
    ll_cases = zero(T)
    if !isnothing(case_data)
        n_sub_c = 8
        inv_dt_g = _primal_val(tf_t - t0_t) > 0.0 ? T(ng - 1) / (tf_t - t0_t) : one(T)
        role = case_data.count_role
        for b in 1:length(case_data.counts)
            t_lo = T(case_data.t_edges[b]); t_hi = T(case_data.t_edges[b + 1])
            hc = (t_hi - t_lo) / T(n_sub_c)
            flux_b = zero(T)
            for s in 1:n_sub_c
                t_mid = t_lo + (T(s) - T(0.5)) * hc
                pos = (t_mid - t0_t) * inv_dt_g + one(T)
                pos_v = clamp(_primal_val(pos), 1.0, Float64(ng))
                idx0 = min(floor(Int, pos_v), ng - 1)
                frac = pos - T(idx0)
                if _primal_val(pos) <= 1.0; frac = zero(T); elseif _primal_val(pos) >= ng; frac = one(T); end
                for si in 1:n_sp
                    v = (one(T) - frac) * X_ref[si, idx0] + frac * X_ref[si, idx0 + 1]
                    ut[si] = _primal_val(v) > 0.0 ? v : zero(T)
                end
                pv_c = isnothing(skyline) ? pv_t : Vector{T}(skyline_params_at(skyline, _primal_val(t_mid)))
                rsum = zero(T)
                for rx in model.reactions
                    if rx.role == role
                        ar = eval_propensity(rx, ut, pv_c, t_mid)
                        (_primal_val(ar) > 0.0 && isfinite(_primal_val(ar))) && (rsum += ar)
                    end
                end
                flux_b += hc * rsum
            end
            pv_end = isnothing(skyline) ? pv_t : Vector{T}(skyline_params_at(skyline, 0.5 * (_primal_val(t_lo) + _primal_val(t_hi))))
            p_rep = case_data.reporting_param_idx > 0 ? pv_end[case_data.reporting_param_idx] : T(case_data.reporting_rate)
            (isfinite(_primal_val(p_rep)) && _primal_val(p_rep) >= 0.0) || return T(-Inf)
            μ_c = p_rep * (_primal_val(flux_b) > 0.0 ? flux_b : zero(T))
            y_c = case_data.counts[b]
            if _primal_val(μ_c) <= 0.0
                y_c > 0 && return T(-Inf)
            elseif case_data.obs_model === :poisson
                ll_cases += T(y_c) * log(μ_c) - μ_c - T(Distributions.loggamma(y_c + 1.0))
            else
                r_nb = T(case_data.dispersion)
                p_nb_raw = r_nb / (r_nb + μ_c)
                p_nb = _primal_val(p_nb_raw) < 1e-12 ? T(1e-12) : (_primal_val(p_nb_raw) > 1.0 - 1e-12 ? T(1.0 - 1e-12) : p_nb_raw)
                ll_cases += T(Distributions.loggamma(y_c + case_data.dispersion) - Distributions.loggamma(case_data.dispersion) - Distributions.loggamma(y_c + 1.0)) +
                            r_nb * log(p_nb) + T(y_c) * log(one(T) - p_nb)
            end
        end
    end

    tot = ll_coal + ll_samp + ll_cases
    return isfinite(_primal_val(tot)) ? tot : T(-Inf)
end


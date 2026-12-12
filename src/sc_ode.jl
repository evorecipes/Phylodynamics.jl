# ==============================================================================
# sc_ode.jl
# Volz (2012) marginal structured coalescent ODE solver (:SC; see also Müller et al. 2018 Eq. 2)
# with adaptive Dormand-Prince RK45 (5(4) FSAL) step-size control, full
# ForwardDiff.Dual compatibility (T <: Real), exact xF-independence, and
# optional coalescent-conditioned backward kernel recording for `ace`.
# ==============================================================================

# Exact SC coalescent node update without finite-population A[k] clamping on Y[k]
function _update_alpha_sc(
    pu::AbstractVector{T1},
    pv::AbstractVector{T2},
    F::AbstractMatrix{T3},
    Y::AbstractVector{T4};
    min_y::Float64 = 1e-6
) where {T1<:Real, T2<:Real, T3<:Real, T4<:Real}
    T = promote_type(Float64, T1, T2, T3, T4)
    m = length(Y)
    pa = zeros(T, m)
    corate = zero(T)
    min_y_T = T(min_y)
    @inbounds for k in 1:m
        Yk = _primal_val(Y[k]) > min_y ? T(Y[k]) : min_y_T
        inv_Yk = one(T) / Yk
        pu_k = T(pu[k]) * inv_Yk
        pv_k = T(pv[k]) * inv_Yk
        s_v = zero(T)
        s_u = zero(T)
        for l in 1:m
            fkl = T(F[k, l])
            if _primal_val(fkl) != 0.0 || fkl != zero(T)
                Yl = _primal_val(Y[l]) > min_y ? T(Y[l]) : min_y_T
                inv_Yl = one(T) / Yl
                s_v += fkl * (T(pv[l]) * inv_Yl)
                s_u += fkl * (T(pu[l]) * inv_Yl)
            end
        end
        val = pu_k * s_v + pv_k * s_u
        pa[k] = val
        corate += val
    end
    cr_val = _primal_val(corate)
    if cr_val > 0.0 && isfinite(cr_val)
        inv_cr = one(T) / corate
        @inbounds for k in 1:m
            pa[k] *= inv_cr
        end
    else
        fill!(pa, T(1.0 / m))
        corate = zero(T)
    end
    return pa, corate
end

@inline function _load_sc_rates!(
    R::Matrix{T},
    phi_sym::Matrix{T},
    tfgy::TFGY{T},
    idx::Int,
    min_y::Float64;
    F_off::Union{Nothing,Matrix{T}} = nothing,
    G_off::Union{Nothing,Matrix{T}} = nothing,
    Y_cur::Union{Nothing,Vector{T}} = nothing
)::Bool where {T<:Real}
    F = tfgy.Fs[idx]
    G = tfgy.Gs[idx]
    Y = tfgy.Ys[idx]
    m = length(Y)
    min_y_T = T(min_y)
    is_diag = true
    @inbounds for l in 1:m
        Yl = _primal_val(Y[l]) > min_y ? Y[l] : min_y_T
        Y_cur !== nothing && (Y_cur[l] = Yl)
        inv_Yl = one(T) / Yl
        col_sum = zero(T)
        for k in 1:m
            if k != l
                fkl_y = F[k, l] * inv_Yl
                gkl_y = G[k, l] * inv_Yl
                F_off !== nothing && (F_off[k, l] = fkl_y)
                G_off !== nothing && (G_off[k, l] = gkl_y)
                r = fkl_y + gkl_y
                R[k, l] = r
                col_sum += r
                Yk = _primal_val(Y[k]) > min_y ? Y[k] : min_y_T
                ps = (F[k, l] + F[l, k]) / (Yk * Yl)
                phi_sym[k, l] = ps
                if _primal_val(ps) != 0.0
                    is_diag = false
                end
            else
                R[k, k] = zero(T)
                F_off !== nothing && (F_off[k, k] = zero(T))
                G_off !== nothing && (G_off[k, k] = zero(T))
                phi_sym[k, k] = (T(2.0) * F[k, k]) * (inv_Yl * inv_Yl)
            end
        end
        R[l, l] = -col_sum
    end
    return is_diag
end

# Zero-allocation linear interpolation of (F, G, Y) at tree height h_eval on decreasing tfgy.times.
# Eliminates piecewise-constant grid-cell jumps and systematic floor(hres*h/T) offset under :SC.
@inline function _load_sc_rates_at_height!(
    R::Matrix{T},
    phi_sym::Matrix{T},
    tfgy::TFGY{T},
    h_eval::Float64,
    min_y::Float64;
    F_off::Union{Nothing,Matrix{T}} = nothing,
    G_off::Union{Nothing,Matrix{T}} = nothing,
    Y_cur::Union{Nothing,Vector{T}} = nothing
)::Bool where {T<:Real}
    hres = length(tfgy.times)
    if hres <= 1
        return _load_sc_rates!(R, phi_sym, tfgy, 1, min_y; F_off = F_off, G_off = G_off, Y_cur = Y_cur)
    end
    t_eval = tfgy.times[1] - h_eval
    if t_eval >= tfgy.times[1]
        return _load_sc_rates!(R, phi_sym, tfgy, 1, min_y; F_off = F_off, G_off = G_off, Y_cur = Y_cur)
    elseif t_eval <= tfgy.times[hres]
        return _load_sc_rates!(R, phi_sym, tfgy, hres, min_y; F_off = F_off, G_off = G_off, Y_cur = Y_cur)
    end
    idx = clamp(searchsortedlast(tfgy.times, t_eval; rev = true), 1, hres - 1)
    t_hi = tfgy.times[idx]
    t_lo = tfgy.times[idx + 1]
    dt_cell = t_hi - t_lo
    w = dt_cell > 0.0 ? clamp((t_eval - t_lo) / dt_cell, 0.0, 1.0) : 1.0
    w1 = T(w)
    w2 = T(1.0 - w)

    F1 = tfgy.Fs[idx]; F2 = tfgy.Fs[idx + 1]
    G1 = tfgy.Gs[idx]; G2 = tfgy.Gs[idx + 1]
    Y1 = tfgy.Ys[idx]; Y2 = tfgy.Ys[idx + 1]
    m = length(Y1)
    min_y_T = T(min_y)
    is_diag = true
    @inbounds for l in 1:m
        Yl_raw = w1 * Y1[l] + w2 * Y2[l]
        Yl = _primal_val(Yl_raw) > min_y ? Yl_raw : min_y_T
        Y_cur !== nothing && (Y_cur[l] = Yl)
        inv_Yl = one(T) / Yl
        col_sum = zero(T)
        for k in 1:m
            if k != l
                fkl = w1 * F1[k, l] + w2 * F2[k, l]
                flk = w1 * F1[l, k] + w2 * F2[l, k]
                gkl = w1 * G1[k, l] + w2 * G2[k, l]
                fkl_y = fkl * inv_Yl
                gkl_y = gkl * inv_Yl
                F_off !== nothing && (F_off[k, l] = fkl_y)
                G_off !== nothing && (G_off[k, l] = gkl_y)
                r = fkl_y + gkl_y
                R[k, l] = r
                col_sum += r
                Yk_raw = w1 * Y1[k] + w2 * Y2[k]
                Yk = _primal_val(Yk_raw) > min_y ? Yk_raw : min_y_T
                ps = (fkl + flk) / (Yk * Yl)
                phi_sym[k, l] = ps
                if _primal_val(ps) != 0.0
                    is_diag = false
                end
            else
                R[k, k] = zero(T)
                F_off !== nothing && (F_off[k, k] = zero(T))
                G_off !== nothing && (G_off[k, k] = zero(T))
                fkk = w1 * F1[k, k] + w2 * F2[k, k]
                phi_sym[k, k] = (T(2.0) * fkk) * (inv_Yl * inv_Yl)
            end
        end
        R[l, l] = -col_sum
    end
    return is_diag
end

# Exact Müller et al. (2018) Eq. 2 RHS for general (possibly off-diagonal) phi_sym,
# with optional Volz (2012) finite-sample (1 - A[k]/Y[k]) depletion on off-diagonal F[k,l].
@inline function _sc_rhs_general!(
    dP::AbstractMatrix{T},
    P::AbstractMatrix{T},
    R::Matrix{T},
    phi_sym::Matrix{T},
    A::Vector{T},
    c_buf::Vector{T},
    is_diag_phi::Bool,
    m::Int,
    n::Int;
    finite_sample_F::Bool = false,
    F_off::Union{Nothing,Matrix{T}} = nothing,
    G_off::Union{Nothing,Matrix{T}} = nothing,
    Y_cur::Union{Nothing,Vector{T}} = nothing
)::T where {T<:Real}
    z_T = zero(T)
    one_T = one(T)
    half_T = T(0.5)
    @inbounds for k in 1:m
        s = z_T
        for z in 1:n
            s += P[k, z]
        end
        A[k] = s
    end
    if finite_sample_F && !is_diag_phi && F_off !== nothing && G_off !== nothing && Y_cur !== nothing
        @inbounds for l in 1:m
            col_sum = z_T
            for k in 1:m
                if k != l
                    Yk = Y_cur[k]
                    uk_raw = (Yk - A[k]) / Yk
                    uk_p = _primal_val(uk_raw)
                    uk = uk_p <= 0.0 ? z_T : (uk_p >= 1.0 ? one_T : uk_raw)
                    r = F_off[k, l] * uk + G_off[k, l]
                    R[k, l] = r
                    col_sum += r
                end
            end
            R[l, l] = -col_sum
        end
    end
    dL = z_T
    if is_diag_phi
        @inbounds for z in 1:n
            cbar = z_T
            for k in 1:m
                pkz = P[k, z]
                rem = A[k] - pkz
                rem = _primal_val(rem) > 0.0 ? rem : z_T
                ckz = phi_sym[k, k] * rem
                c_buf[k] = ckz
                cbar += pkz * ckz
            end
            dL += half_T * cbar
            for k in 1:m
                mig = z_T
                for l in 1:m
                    mig += R[k, l] * P[l, z]
                end
                dP[k, z] = mig - P[k, z] * (c_buf[k] - cbar)
            end
        end
    else
        @inbounds for z in 1:n
            cbar = z_T
            for k in 1:m
                ckz = z_T
                for l in 1:m
                    rem = A[l] - P[l, z]
                    rem = _primal_val(rem) > 0.0 ? rem : z_T
                    ckz += phi_sym[k, l] * rem
                end
                c_buf[k] = ckz
                cbar += P[k, z] * ckz
            end
            dL += half_T * cbar
            for k in 1:m
                mig = z_T
                for l in 1:m
                    mig += R[k, l] * P[l, z]
                end
                dP[k, z] = mig - P[k, z] * (c_buf[k] - cbar)
            end
        end
    end
    return dL
end

# Fast diagonal-coal_rate Müller et al. (2018) Eq. 2 RHS (zero allocations, ForwardDiff-compatible)
@inline function _sc_rhs_diag!(
    dP::AbstractMatrix{T},
    P::AbstractMatrix{T},
    R::Matrix{T},
    coal_rate::Vector{T},
    A::Vector{T},
    c_buf::Vector{T},
    m::Int,
    n::Int
)::T where {T<:Real}
    z_T = zero(T)
    half_T = T(0.5)
    @inbounds for k in 1:m
        s = z_T
        for z in 1:n
            s += P[k, z]
        end
        A[k] = s
    end
    dL = z_T
    @inbounds for z in 1:n
        cbar = z_T
        for k in 1:m
            pkz = P[k, z]
            rem = A[k] - pkz
            rem = _primal_val(rem) > 0.0 ? rem : z_T
            ckz = coal_rate[k] * rem
            c_buf[k] = ckz
            cbar += pkz * ckz
        end
        dL += half_T * cbar
        for k in 1:m
            mig = z_T
            for l in 1:m
                mig += R[k, l] * P[l, z]
            end
            dP[k, z] = mig - P[k, z] * (c_buf[k] - cbar)
        end
    end
    return dL
end

# Accumulate one coalescent-conditioned backward kernel step (Strang step matching accepted RK45 step)
@inline function _accumulate_sc_kernels!(
    B_mats::Vector{Matrix{Float64}},
    P_mid::AbstractMatrix{Float64},
    R::Matrix{Float64},
    phi_sym::Matrix{Float64},
    is_diag::Bool,
    dh::Float64,
    A_k::Vector{Float64},
    surv_vec::Vector{Float64},
    tmp_B1::Matrix{Float64},
    tmp_B2::Matrix{Float64},
    m::Int,
    n::Int
)
    P_half = exp((0.5 * dh) .* R)
    @inbounds for k in 1:m
        s = 0.0
        for z in 1:n
            s += P_mid[k, z]
        end
        A_k[k] = s
    end
    @inbounds for z in 1:n
        if is_diag
            for k in 1:m
                rem = max(0.0, A_k[k] - P_mid[k, z])
                surv_vec[k] = exp(-dh * phi_sym[k, k] * rem)
            end
        else
            for k in 1:m
                ckz = 0.0
                for l in 1:m
                    rem = max(0.0, A_k[l] - P_mid[l, z])
                    ckz += phi_sym[k, l] * rem
                end
                surv_vec[k] = exp(-dh * ckz)
            end
        end
        mul!(tmp_B1, P_half, B_mats[z])
        for j in 1:m, k in 1:m
            tmp_B1[k, j] *= surv_vec[k]
        end
        mul!(tmp_B2, P_half, tmp_B1)
        mx = maximum(tmp_B2)
        if mx > 0.0
            inv_mx = 1.0 / mx
            for j in 1:m, k in 1:m
                B_mats[z][k, j] = max(0.0, tmp_B2[k, j] * inv_mx)
            end
        else
            B_mats[z] .= max.(0.0, tmp_B2)
        end
    end
    return nothing
end

# Adaptive Dormand-Prince RK45 (5(4) FSAL) integrator for constant diagonal island SC ODE.
# Generic over T <: Real so ForwardDiff.Dual derivatives propagate through every stage cleanly.
# ForwardDiff-compatible column-stochastic matrix exponential exp(dt * R) for stiff SC intervals
function _sc_expm_col_gen(R::Matrix{T}, dt::Float64, m::Int)::Matrix{T} where {T<:Real}
    z_T = zero(T)
    o_T = one(T)
    M = Matrix{T}(undef, m, m)
    if m == 2
        @inbounds begin
            r12 = _primal_val(R[1, 2]) > 0.0 ? R[1, 2] : z_T
            r21 = _primal_val(R[2, 1]) > 0.0 ? R[2, 1] : z_T
            lam = r12 + r21
            if _primal_val(lam) * dt <= 1e-15
                M[1, 1] = o_T; M[1, 2] = z_T
                M[2, 1] = z_T; M[2, 2] = o_T
            else
                inv_lam = o_T / lam
                π1 = r12 * inv_lam
                π2 = r21 * inv_lam
                e = exp(-lam * dt)
                om = o_T - e
                M[1, 1] = π1 + π2 * e
                M[2, 1] = π2 * om
                M[1, 2] = π1 * om
                M[2, 2] = π2 + π1 * e
            end
        end
        return M
    end
    max_diag = 0.0
    @inbounds for l in 1:m
        d = -_primal_val(R[l, l]) * dt
        d > max_diag && (max_diag = d)
    end
    if max_diag <= 1e-15
        @inbounds for j in 1:m, i in 1:m
            M[i, j] = (i == j) ? o_T : z_T
        end
        return M
    end
    s = 0
    scale = 1.0
    while max_diag * scale > 0.125 && s < 45
        s += 1
        scale *= 0.5
    end
    T1 = (dt * scale) .* R
    I_m = Matrix{T}(I, m, m)
    M = I_m + T1 * (I_m + (T1 * T(0.5)) * (I_m + (T1 * T(1.0 / 3.0)) * (I_m + (T1 * T(0.25)) * (I_m + (T1 * T(0.2)) * (I_m + T1 * T(1.0 / 6.0))))))
    for _ in 1:s
        M = M * M
    end
    @inbounds for j in 1:m
        cs = z_T
        for i in 1:m
            v = _primal_val(M[i, j]) > 0.0 ? M[i, j] : z_T
            M[i, j] = v
            cs += v
        end
        if _primal_val(cs) > 0.0
            inv_cs = o_T / cs
            for i in 1:m
                M[i, j] *= inv_cs
            end
        end
    end
    return M
end

# Single 2nd-order Strang step: half exact migration -> coalescent hazard & survival -> half exact migration
@inline function _sc_strang_step_diag!(
    P::AbstractMatrix{T},
    M_half::Matrix{T},
    coal_rate::Vector{T},
    dh::Float64,
    A::Vector{T},
    P_tmp::AbstractMatrix{T},
)::T where {T<:Real}
    m, n = size(P)
    z_T = zero(T)
    o_T = one(T)

    # 1. Half-step exact migration (pins P to quasi-stationary state when migration is stiff)
    @inbounds for z in 1:n
        s = z_T
        for i in 1:m
            acc = z_T
            for j in 1:m
                acc += M_half[i, j] * P[j, z]
            end
            acc = _primal_val(acc) > 0.0 ? acc : z_T
            P_tmp[i, z] = acc
            s += acc
        end
        if _primal_val(s) > 0.0
            inv_s = o_T / s
            for i in 1:m
                P[i, z] = P_tmp[i, z] * inv_s
            end
        end
    end

    # 2. Coalescent hazard quadrature and conditioning survival step
    L_step = z_T
    if n >= 2
        @inbounds begin
            for k in 1:m
                A[k] = z_T
            end
            for z in 1:n, k in 1:m
                A[k] += P[k, z]
            end
            dL = z_T
            for k in 1:m
                sk2 = z_T
                for z in 1:n
                    pkz = P[k, z]
                    sk2 += pkz * pkz
                end
                pairs_k = T(0.5) * (A[k] * A[k] - sk2)
                if _primal_val(pairs_k) > 0.0
                    dL += coal_rate[k] * pairs_k
                end
            end
            L_step = dh * dL

            for z in 1:n
                s = z_T
                for k in 1:m
                    other_k = A[k] - P[k, z]
                    rk = _primal_val(other_k) > 0.0 ? (coal_rate[k] * other_k) : z_T
                    v = P[k, z] * exp(-dh * rk)
                    v = _primal_val(v) > 0.0 ? v : z_T
                    P_tmp[k, z] = v
                    s += v
                end
                if _primal_val(s) > 0.0
                    inv_s = o_T / s
                    for k in 1:m
                        P[k, z] = P_tmp[k, z] * inv_s
                    end
                end
            end
        end
    end

    # 3. Second half-step exact migration
    @inbounds for z in 1:n
        s = z_T
        for i in 1:m
            acc = z_T
            for j in 1:m
                acc += M_half[i, j] * P[j, z]
            end
            acc = _primal_val(acc) > 0.0 ? acc : z_T
            P_tmp[i, z] = acc
            s += acc
        end
        if _primal_val(s) > 0.0
            inv_s = o_T / s
            for i in 1:m
                P[i, z] = P_tmp[i, z] * inv_s
            end
        end
    end

    return L_step
end

# Unconditionally A-stable 2nd-order Strang splitting for stiff migration intervals in diagonal-coalescent SC.
# Includes a short graded boundary layer (4 geometric steps on the 1/max_mig timescale) to capture rapid
# initial lineage relaxation accurately before stepping across the quasi-stationary bulk of the interval.
function _sc_integrate_stiff_strang_diag!(
    P::AbstractMatrix{T},
    R::Matrix{T},
    coal_rate::Vector{T},
    dt_tot::Float64,
    max_mig::Float64,
    max_coal::Float64,
    A::Vector{T},
    P_tmp::AbstractMatrix{T},
)::T where {T<:Real}
    m, _ = size(P)
    L = zero(T)
    dt_rem = dt_tot

    if max_mig > 0.0 && isfinite(max_mig)
        tau = 1.0 / max_mig
        # 4 graded steps covering 8*tau (at most 25% of dt_tot) to resolve initial fast transient
        bl_total = 8.0 * tau
        if bl_total < 0.25 * dt_tot && bl_total > 0.0
            for mult in (0.25, 0.75, 2.0, 5.0)
                dh_bl = mult * tau
                M_bl = _sc_expm_col_gen(R, 0.5 * dh_bl, m)
                L += _sc_strang_step_diag!(P, M_bl, coal_rate, dh_bl, A, P_tmp)
            end
            dt_rem -= bl_total
        end
    end

    raw_sub = max(4.0, max_coal * dt_rem / 0.08)
    n_sub = (!isfinite(raw_sub) || raw_sub >= 128.0) ? 128 : max(4, ceil(Int, raw_sub))
    dh = dt_rem / n_sub
    M_half = _sc_expm_col_gen(R, 0.5 * dh, m)

    for _ in 1:n_sub
        L += _sc_strang_step_diag!(P, M_half, coal_rate, dh, A, P_tmp)
    end
    return L
end

function _dopri5_sc_diag!(
    P::AbstractMatrix{T},
    P_tmp::AbstractMatrix{T},
    P_new::AbstractMatrix{T},
    k1::AbstractMatrix{T},
    k2::AbstractMatrix{T},
    k3::AbstractMatrix{T},
    k4::AbstractMatrix{T},
    k5::AbstractMatrix{T},
    k6::AbstractMatrix{T},
    k7::AbstractMatrix{T},
    R::Matrix{T},
    coal_rate::Vector{T},
    A::Vector{T},
    c_buf::Vector{T},
    h0::Float64,
    h1::Float64,
    rtol::Float64,
    atol::Float64;
    B_mats::Union{Nothing,Vector{Matrix{Float64}}} = nothing
)::T where {T<:Real}
    m, n = size(P)
    dt_tot = h1 - h0
    z_T = zero(T)
    (dt_tot <= 0.0 || n == 0) && return z_T

    # Ensure initial columns are non-negative and normalized
    @inbounds for z in 1:n
        s = z_T
        for k in 1:m
            v = P[k, z]
            v = _primal_val(v) > 0.0 ? v : z_T
            P[k, z] = v
            s += v
        end
        if _primal_val(s) > 0.0
            inv_s = one(T) / s
            for k in 1:m
                P[k, z] *= inv_s
            end
        end
    end

    dL1 = _sc_rhs_diag!(k1, P, R, coal_rate, A, c_buf, m, n)

    # Initial step-size estimate strictly from primal values (smooth & deterministic under ForwardDiff)
    max_rate = 0.0
    @inbounds for k in 1:m
        tot = (-_primal_val(R[k, k])) + _primal_val(coal_rate[k]) * _primal_val(A[k])
        tot > max_rate && (max_rate = tot)
    end
    dh_min = max(1e-12, dt_tot * 1e-9)
    dh = max_rate > 0.0 ? min(dt_tot, 1.0 / max_rate) : dt_tot
    dh = max(dh, min(dh_min, dt_tot))
    neg_tol = -max(10.0 * atol, 1e-10)

    h = h0
    L = z_T
    steps = 0
    h_eps = 1e-14 * max(1.0, abs(h1))

    # Optional kernel-recording scratch buffers (only for Float64)
    rec_k = (B_mats !== nothing && T === Float64)
    max_steps = rec_k ? 50_000 : 10_000
    phi_diag_f = rec_k ? diagm(0 => Float64[_primal_val(coal_rate[k]) for k in 1:m]) : zeros(Float64, 0, 0)
    A_k_f = rec_k ? zeros(Float64, m) : Float64[]
    surv_f = rec_k ? zeros(Float64, m) : Float64[]
    tmp_B1 = rec_k ? zeros(Float64, m, m) : zeros(Float64, 0, 0)
    tmp_B2 = rec_k ? zeros(Float64, m, m) : zeros(Float64, 0, 0)

    # Stiff-migration fast path: unconditionally A-stable exact matrix-exponential Strang splitting
    # prevents DOPRI5 step-size collapse during extreme L-BFGS trial evaluations (e.g. rate_mode=:forward).
    max_mig = 0.0
    max_coal = 0.0
    @inbounds for k in 1:m
        mk = -_primal_val(R[k, k])
        ck = _primal_val(coal_rate[k]) * _primal_val(A[k])
        mk > max_mig && (max_mig = mk)
        ck > max_coal && (max_coal = ck)
    end
    if !rec_k && max_mig * dt_tot > 250.0
        return _sc_integrate_stiff_strang_diag!(P, R, coal_rate, dt_tot, max_mig, max_coal, A, P_tmp)
    end

    # Dormand-Prince 5(4) coefficients
    a21 = 1.0 / 5.0
    a31 = 3.0 / 40.0;        a32 = 9.0 / 40.0
    a41 = 44.0 / 45.0;       a42 = -56.0 / 15.0;       a43 = 32.0 / 9.0
    a51 = 19372.0 / 6561.0;  a52 = -25360.0 / 2187.0;  a53 = 64448.0 / 6561.0;  a54 = -212.0 / 729.0
    a61 = 9017.0 / 3168.0;   a62 = -355.0 / 33.0;      a63 = 46732.0 / 5247.0;  a64 = 49.0 / 176.0;    a65 = -5103.0 / 18656.0
    b1  = 35.0 / 384.0;      b3  = 500.0 / 1113.0;     b4  = 125.0 / 192.0;     b5  = -2187.0 / 6784.0; b6 = 11.0 / 84.0
    e1  = 71.0 / 57600.0;    e3  = -71.0 / 16695.0;    e4  = 71.0 / 1920.0;     e5  = -17253.0 / 339200.0; e6 = 22.0 / 525.0; e7 = -1.0 / 40.0

    while h < h1 - h_eps && steps < max_steps
        rem_h = h1 - h
        if dh > rem_h
            dh = rem_h
        end

        @inbounds for z in 1:n, k in 1:m
            P_tmp[k, z] = P[k, z] + dh * (a21 * k1[k, z])
        end
        dL2 = _sc_rhs_diag!(k2, P_tmp, R, coal_rate, A, c_buf, m, n)

        @inbounds for z in 1:n, k in 1:m
            P_tmp[k, z] = P[k, z] + dh * (a31 * k1[k, z] + a32 * k2[k, z])
        end
        dL3 = _sc_rhs_diag!(k3, P_tmp, R, coal_rate, A, c_buf, m, n)

        @inbounds for z in 1:n, k in 1:m
            P_tmp[k, z] = P[k, z] + dh * (a41 * k1[k, z] + a42 * k2[k, z] + a43 * k3[k, z])
        end
        dL4 = _sc_rhs_diag!(k4, P_tmp, R, coal_rate, A, c_buf, m, n)

        @inbounds for z in 1:n, k in 1:m
            P_tmp[k, z] = P[k, z] + dh * (a51 * k1[k, z] + a52 * k2[k, z] + a53 * k3[k, z] + a54 * k4[k, z])
        end
        dL5 = _sc_rhs_diag!(k5, P_tmp, R, coal_rate, A, c_buf, m, n)

        @inbounds for z in 1:n, k in 1:m
            P_tmp[k, z] = P[k, z] + dh * (a61 * k1[k, z] + a62 * k2[k, z] + a63 * k3[k, z] + a64 * k4[k, z] + a65 * k5[k, z])
        end
        dL6 = _sc_rhs_diag!(k6, P_tmp, R, coal_rate, A, c_buf, m, n)

        min_p = Inf
        bad = false
        @inbounds for z in 1:n, k in 1:m
            v = P[k, z] + dh * (b1 * k1[k, z] + b3 * k3[k, z] + b4 * k4[k, z] + b5 * k5[k, z] + b6 * k6[k, z])
            P_new[k, z] = v
            vp = _primal_val(v)
            if !isfinite(vp)
                bad = true
            elseif vp < min_p
                min_p = vp
            end
        end
        L_new = L + dh * (b1 * dL1 + b3 * dL3 + b4 * dL4 + b5 * dL5 + b6 * dL6)
        if !isfinite(_primal_val(L_new))
            bad = true
        end

        if (bad || min_p < neg_tol) && dh > dh_min
            dh = max(dh_min, 0.25 * dh)
            steps += 1
            continue
        end

        dL7 = _sc_rhs_diag!(k7, P_new, R, coal_rate, A, c_buf, m, n)

        err = 0.0
        @inbounds for z in 1:n, k in 1:m
            eij = dh * (e1 * _primal_val(k1[k, z]) + e3 * _primal_val(k3[k, z]) + e4 * _primal_val(k4[k, z]) +
                        e5 * _primal_val(k5[k, z]) + e6 * _primal_val(k6[k, z]) + e7 * _primal_val(k7[k, z]))
            sc = atol + rtol * max(abs(_primal_val(P[k, z])), abs(_primal_val(P_new[k, z])))
            r = abs(eij) / sc
            r > err && (err = r)
        end
        eL = dh * (e1 * _primal_val(dL1) + e3 * _primal_val(dL3) + e4 * _primal_val(dL4) +
                   e5 * _primal_val(dL5) + e6 * _primal_val(dL6) + e7 * _primal_val(dL7))
        scL = atol + rtol * min(0.1, max(abs(_primal_val(L)), abs(_primal_val(L_new))))
        rL = abs(eL) / scL
        rL > err && (err = rL)

        steps += 1
        if (isfinite(err) && err <= 1.0) || dh <= dh_min
            if rec_k
                @inbounds for z in 1:n, k in 1:m
                    P_tmp[k, z] = 0.5 * (P[k, z] + max(0.0, P_new[k, z]))
                end
                _accumulate_sc_kernels!(B_mats, P_tmp, R, phi_diag_f, true, dh, A_k_f, surv_f, tmp_B1, tmp_B2, m, n)
            end
            h += dh
            L = L_new
            max_corr = 0.0
            @inbounds for z in 1:n
                s = z_T
                for k in 1:m
                    v = P_new[k, z]
                    v = _primal_val(v) > 0.0 ? v : z_T
                    P[k, z] = v
                    s += v
                end
                if _primal_val(s) > 0.0
                    inv_s = one(T) / s
                    for k in 1:m
                        v = P[k, z] * inv_s
                        d = abs(_primal_val(v) - _primal_val(P_new[k, z]))
                        d > max_corr && (max_corr = d)
                        P[k, z] = v
                    end
                end
            end

            if h < h1 - h_eps
                if max_corr <= 1e-12
                    @inbounds for z in 1:n, k in 1:m
                        k1[k, z] = k7[k, z]
                    end
                    dL1 = dL7
                else
                    dL1 = _sc_rhs_diag!(k1, P, R, coal_rate, A, c_buf, m, n)
                end
                fac = err > 0.0 ? clamp(0.9 * err^(-0.2), 0.2, 5.0) : 5.0
                dh = max(dh_min, dh * fac)
            end
        else
            fac = isfinite(err) ? clamp(0.9 * err^(-0.2), 0.1, 0.5) : 0.25
            dh = max(dh_min, dh * fac)
        end
    end

    if h < h1 - h_eps
        if !rec_k
            rem_dt = h1 - h
            rem_coal = 0.0
            @inbounds for k in 1:m
                s_k = 0.0
                for z in 1:n
                    s_k += _primal_val(P[k, z])
                end
                ck = _primal_val(coal_rate[k]) * s_k
                ck > rem_coal && (rem_coal = ck)
            end
            L += _sc_integrate_stiff_strang_diag!(P, R, coal_rate, rem_dt, max_mig, rem_coal, A, P_tmp)
        else
            @warn "SC DOPRI5 integrator reached max_steps=$max_steps before target height" h h1
        end
    end

    return L
end

"""
    solvePikSC(tfgy::TFGY{T}, h0::Float64, h1::Float64, pik0::AbstractMatrix;
               rtol::Float64=1e-4, atol::Float64=1e-6, min_y::Float64=1e-6,
               record_kernels::Bool=false, finite_sample_F::Bool=false)

Integrate lineage state probabilities `Pik` and cumulative coalescent hazard `L` over `[h0, h1]`
under the Volz (2012) marginal structured coalescent ODE (see also Müller et al. 2017, 2018) with
an adaptive Dormand–Prince RK45 (5(4) FSAL) step-size controller and positivity/renormalisation
projection. 
Fully compatible with `ForwardDiff.Dual` (`T <: Real`) and exact `xF`-independence on equilibrium
and skyline island models. When `record_kernels = true` (`T === Float64`), also returns per-lineage
coalescent-conditioned backward transition kernels `B` for exact backward–forward smoothing in [`ace`](@ref).
"""
function solvePikSC(
    tfgy::TFGY{T},
    h0::Float64,
    h1::Float64,
    pik0::AbstractMatrix{<:Real};
    rtol::Float64 = 1e-4,
    atol::Float64 = 1e-6,
    min_y::Float64 = 1e-6,
    record_kernels::Bool = false,
    finite_sample_F::Bool = false
) where {T<:Real}
    m, n = size(pik0)
    dt_tot = h1 - h0
    z_T = zero(T)
    if dt_tot <= 0.0 || n == 0
        P0 = Matrix{T}(pik0)
        if record_kernels
            return (pik = P0, L = z_T, B = [Matrix{Float64}(I, m, m) for _ in 1:n])
        end
        return (pik = P0, L = z_T)
    end

    hres = length(tfgy.times)
    dt_grid = hres > 1 ? abs(tfgy.times[2] - tfgy.times[1]) : dt_tot

    lo_const = 1
    is_const = true
    if hres > 1
        t_start = tfgy.times[1] - h0
        t_end = tfgy.times[1] - h1
        i0 = clamp(searchsortedlast(tfgy.times, t_start; rev = true), 1, hres - 1)
        i1 = clamp(searchsortedlast(tfgy.times, t_end; rev = true), 1, hres - 1)
        lo_const = min(i0, i1)
        hi_const = min(hres, max(i0, i1) + 1)
        F0, G0, Y0 = tfgy.Fs[lo_const], tfgy.Gs[lo_const], tfgy.Ys[lo_const]
        for idx in (lo_const + 1):hi_const
            if tfgy.Fs[idx] != F0 || tfgy.Gs[idx] != G0 || tfgy.Ys[idx] != Y0
                is_const = false
                break
            end
        end
    end

    R = zeros(T, m, m)
    phi_sym = zeros(T, m, m)
    A = zeros(T, m)
    c_buf = zeros(T, m)
    F_off = finite_sample_F ? zeros(T, m, m) : nothing
    G_off = finite_sample_F ? zeros(T, m, m) : nothing
    Y_cur = finite_sample_F ? zeros(T, m) : nothing

    P = Matrix{T}(pik0)
    @inbounds for z in 1:n
        s = z_T
        for k in 1:m
            v = P[k, z]
            v = _primal_val(v) > 0.0 ? v : z_T
            P[k, z] = v
            s += v
        end
        if _primal_val(s) > 0.0
            inv_s = one(T) / s
            for k in 1:m
                P[k, z] *= inv_s
            end
        end
    end

    P_tmp = similar(P)
    P_new = similar(P)
    k1 = similar(P)
    k2 = similar(P)
    k3 = similar(P)
    k4 = similar(P)
    k5 = similar(P)
    k6 = similar(P)
    k7 = similar(P)

    B_mats = (record_kernels && T === Float64) ? [Matrix{Float64}(I, m, m) for _ in 1:n] : nothing

    is_diag = is_const ?
        _load_sc_rates!(R, phi_sym, tfgy, lo_const, min_y; F_off = F_off, G_off = G_off, Y_cur = Y_cur) :
        _load_sc_rates_at_height!(R, phi_sym, tfgy, h0, min_y; F_off = F_off, G_off = G_off, Y_cur = Y_cur)

    # Fast path: constant diagonal TFGY on [h0, h1]
    if is_const && is_diag
        coal_rate = T[phi_sym[k, k] for k in 1:m]
        L = _dopri5_sc_diag!(
            P, P_tmp, P_new, k1, k2, k3, k4, k5, k6, k7,
            R, coal_rate, A, c_buf, h0, h1, rtol, atol;
            B_mats = B_mats
        )
        return record_kernels ? (pik = P, L = L, B = B_mats === nothing ? [Matrix{Float64}(I, m, m) for _ in 1:n] : B_mats) : (pik = P, L = L)
    end

    dh_max = is_const ? dt_tot : max(1e-12, dt_grid)
    dh_min = max(1e-12, dt_tot * 1e-9)
    neg_tol = -max(10.0 * atol, 1e-10)

    dL1 = _sc_rhs_general!(k1, P, R, phi_sym, A, c_buf, is_diag, m, n;
                               finite_sample_F = finite_sample_F, F_off = F_off, G_off = G_off, Y_cur = Y_cur)

    max_rate = 0.0
    @inbounds for k in 1:m
        ck = 0.0
        for l in 1:m
            ck += _primal_val(phi_sym[k, l]) * _primal_val(A[l])
        end
        tot = (-_primal_val(R[k, k])) + ck
        tot > max_rate && (max_rate = tot)
    end
    dh = min(dh_max, dt_tot)
    if max_rate > 0.0
        dh = min(dh, 1.0 / max_rate)
    end
    dh = max(dh, min(dh_min, dt_tot))

    h = h0
    L = z_T
    steps = 0
    max_steps = 50_000
    h_eps = 1e-14 * max(1.0, abs(h1))

    rec_k = (B_mats !== nothing && T === Float64)
    A_k_f = rec_k ? zeros(Float64, m) : Float64[]
    surv_f = rec_k ? zeros(Float64, m) : Float64[]
    tmp_B1 = rec_k ? zeros(Float64, m, m) : zeros(Float64, 0, 0)
    tmp_B2 = rec_k ? zeros(Float64, m, m) : zeros(Float64, 0, 0)

    a21 = 1.0 / 5.0
    a31 = 3.0 / 40.0;        a32 = 9.0 / 40.0
    a41 = 44.0 / 45.0;       a42 = -56.0 / 15.0;       a43 = 32.0 / 9.0
    a51 = 19372.0 / 6561.0;  a52 = -25360.0 / 2187.0;  a53 = 64448.0 / 6561.0;  a54 = -212.0 / 729.0
    a61 = 9017.0 / 3168.0;   a62 = -355.0 / 33.0;      a63 = 46732.0 / 5247.0;  a64 = 49.0 / 176.0;    a65 = -5103.0 / 18656.0
    b1  = 35.0 / 384.0;      b3  = 500.0 / 1113.0;     b4  = 125.0 / 192.0;     b5  = -2187.0 / 6784.0; b6 = 11.0 / 84.0
    e1  = 71.0 / 57600.0;    e3  = -71.0 / 16695.0;    e4  = 71.0 / 1920.0;     e5  = -17253.0 / 339200.0; e6 = 22.0 / 525.0; e7 = -1.0 / 40.0

    is_diag_ref = Ref(is_diag)

    @inline function eval_at!(dst, state, h_eval)
        if !is_const
            is_diag_ref[] = _load_sc_rates_at_height!(R, phi_sym, tfgy, h_eval, min_y; F_off = F_off, G_off = G_off, Y_cur = Y_cur)
        end
        return _sc_rhs_general!(dst, state, R, phi_sym, A, c_buf, is_diag_ref[], m, n;
                                    finite_sample_F = finite_sample_F, F_off = F_off, G_off = G_off, Y_cur = Y_cur)
    end

    while h < h1 - h_eps && steps < max_steps
        rem_h = h1 - h
        if dh > rem_h
            dh = rem_h
        end

        @inbounds for z in 1:n, k in 1:m
            P_tmp[k, z] = P[k, z] + dh * (a21 * k1[k, z])
        end
        dL2 = eval_at!(k2, P_tmp, h + 0.2 * dh)

        @inbounds for z in 1:n, k in 1:m
            P_tmp[k, z] = P[k, z] + dh * (a31 * k1[k, z] + a32 * k2[k, z])
        end
        dL3 = eval_at!(k3, P_tmp, h + 0.3 * dh)

        @inbounds for z in 1:n, k in 1:m
            P_tmp[k, z] = P[k, z] + dh * (a41 * k1[k, z] + a42 * k2[k, z] + a43 * k3[k, z])
        end
        dL4 = eval_at!(k4, P_tmp, h + 0.8 * dh)

        @inbounds for z in 1:n, k in 1:m
            P_tmp[k, z] = P[k, z] + dh * (a51 * k1[k, z] + a52 * k2[k, z] + a53 * k3[k, z] + a54 * k4[k, z])
        end
        dL5 = eval_at!(k5, P_tmp, h + (8.0 / 9.0) * dh)

        @inbounds for z in 1:n, k in 1:m
            P_tmp[k, z] = P[k, z] + dh * (a61 * k1[k, z] + a62 * k2[k, z] + a63 * k3[k, z] + a64 * k4[k, z] + a65 * k5[k, z])
        end
        dL6 = eval_at!(k6, P_tmp, h + dh)

        min_p = Inf
        bad = false
        @inbounds for z in 1:n, k in 1:m
            v = P[k, z] + dh * (b1 * k1[k, z] + b3 * k3[k, z] + b4 * k4[k, z] + b5 * k5[k, z] + b6 * k6[k, z])
            P_new[k, z] = v
            vp = _primal_val(v)
            if !isfinite(vp)
                bad = true
            elseif vp < min_p
                min_p = vp
            end
        end
        L_new = L + dh * (b1 * dL1 + b3 * dL3 + b4 * dL4 + b5 * dL5 + b6 * dL6)
        if !isfinite(_primal_val(L_new))
            bad = true
        end

        if (bad || min_p < neg_tol) && dh > dh_min
            dh = max(dh_min, 0.25 * dh)
            steps += 1
            continue
        end

        dL7 = eval_at!(k7, P_new, h + dh)

        err = 0.0
        @inbounds for z in 1:n, k in 1:m
            eij = dh * (e1 * _primal_val(k1[k, z]) + e3 * _primal_val(k3[k, z]) + e4 * _primal_val(k4[k, z]) +
                        e5 * _primal_val(k5[k, z]) + e6 * _primal_val(k6[k, z]) + e7 * _primal_val(k7[k, z]))
            sc = atol + rtol * max(abs(_primal_val(P[k, z])), abs(_primal_val(P_new[k, z])))
            r = abs(eij) / sc
            r > err && (err = r)
        end
        eL = dh * (e1 * _primal_val(dL1) + e3 * _primal_val(dL3) + e4 * _primal_val(dL4) +
                   e5 * _primal_val(dL5) + e6 * _primal_val(dL6) + e7 * _primal_val(dL7))
        scL = atol + rtol * min(0.1, max(abs(_primal_val(L)), abs(_primal_val(L_new))))
        rL = abs(eL) / scL
        rL > err && (err = rL)

        steps += 1
        if (isfinite(err) && err <= 1.0) || dh <= dh_min
            if rec_k
                if !is_const
                    is_diag_ref[] = _load_sc_rates_at_height!(R, phi_sym, tfgy, h + 0.5 * dh, min_y; F_off = F_off, G_off = G_off, Y_cur = Y_cur)
                end
                @inbounds for z in 1:n, k in 1:m
                    P_tmp[k, z] = 0.5 * (P[k, z] + max(0.0, P_new[k, z]))
                end
                _accumulate_sc_kernels!(B_mats, P_tmp, R, phi_sym, is_diag_ref[], dh, A_k_f, surv_f, tmp_B1, tmp_B2, m, n)
            end
            h += dh
            L = L_new
            max_corr = 0.0
            clipped = false
            @inbounds for z in 1:n
                s = z_T
                for k in 1:m
                    v = P_new[k, z]
                    if _primal_val(v) > 0.0
                        P[k, z] = v
                    else
                        if _primal_val(v) < 0.0
                            clipped = true
                        end
                        P[k, z] = z_T
                    end
                    s += P[k, z]
                end
                if _primal_val(s) > 0.0
                    inv_s = one(T) / s
                    for k in 1:m
                        v = P[k, z] * inv_s
                        d = abs(_primal_val(v) - _primal_val(P_new[k, z]))
                        d > max_corr && (max_corr = d)
                        P[k, z] = v
                    end
                else
                    clipped = true
                end
            end

            if h < h1 - h_eps
                if !clipped && max_corr <= 1e-12 && !(rec_k && !is_const)
                    @inbounds for z in 1:n, k in 1:m
                        k1[k, z] = k7[k, z]
                    end
                    dL1 = dL7
                else
                    dL1 = eval_at!(k1, P, h)
                end
                fac = err > 0.0 ? clamp(0.9 * err^(-0.2), 0.2, 5.0) : 5.0
                dh = min(dh_max, max(dh_min, dh * fac))
            end
        else
            fac = isfinite(err) ? clamp(0.9 * err^(-0.2), 0.1, 0.5) : 0.25
            dh = max(dh_min, dh * fac)
        end
    end

    if h < h1 - h_eps
        @warn "solvePikSC reached max_steps=$max_steps before target height" h h1
    end

    if record_kernels
        return (pik = P, L = L, B = B_mats === nothing ? [Matrix{Float64}(I, m, m) for _ in 1:n] : B_mats)
    end
    return (pik = P, L = L)
end

"""
    sc_colik(bdt::DatedTree, Ne::AbstractVector{<:Real}, m_back::AbstractMatrix{<:Real};
             rtol::Float64=1e-4, atol::Float64=1e-6, maxHeight::Float64=Inf,
             returnTree::Bool=false)

Direct fast-path evaluation of the Volz (2012) marginal structured coalescent log-likelihood
for a constant equilibrium island model with effective population sizes `Ne[k]` and
backward-in-time migration rates `m_back[l, k]` (rate of a lineage moving backwards in time
from deme `l` to deme `k`, matching `theta["mu\$(l)\$(k)"]` in [`gen_island_model`](@ref)).

Bypasses `TFGY` construction and the `xF` scaling parameter altogether, preallocating Dormand–Prince
RK45 work buffers once across the entire tree, and supports `ForwardDiff.Dual` inputs seamlessly.
"""
function sc_colik(
    bdt_in::DatedTree,
    Ne::AbstractVector{T1},
    m_back::AbstractMatrix{T2};
    rtol::Float64 = 1e-4,
    atol::Float64 = 1e-6,
    maxHeight::Float64 = Inf,
    returnTree::Bool = false,
    eventTimes::Union{Nothing,Vector{Float64}} = nothing,
    extantAtEvent_list::Union{Nothing,Vector{Vector{Int}}} = nothing,
    nodesAtHeight::Union{Nothing,Vector{Vector{Int}}} = nothing
) where {T1<:Real, T2<:Real}
    T = promote_type(Float64, T1, T2)
    m = bdt_in.m
    length(Ne) == m || throw(DimensionMismatch("Expected Ne of length $m, got $(length(Ne))"))
    size(m_back) == (m, m) || throw(DimensionMismatch("Expected m_back of size ($m, $m), got $(size(m_back))"))
    if T !== Float64 && returnTree
        throw(ArgumentError("returnTree=true requires Float64 parameters, got $T"))
    end

    bdt = returnTree ? deepcopy(bdt_in) : bdt_in
    z_T = zero(T)

    coal_rate = Vector{T}(undef, m)
    @inbounds for k in 1:m
        nek = T(Ne[k])
        nek_p = _primal_val(nek)
        if nek_p <= 0.0 || !isfinite(nek_p)
            return returnTree ? (loglik = -Inf, tree = bdt) : T(-Inf)
        end
        coal_rate[k] = one(T) / nek
    end

    R = zeros(T, m, m)
    @inbounds for l in 1:m
        col_sum = z_T
        for k in 1:m
            if k != l
                r = T(m_back[l, k])
                rp = _primal_val(r)
                if rp < 0.0 || !isfinite(rp)
                    return returnTree ? (loglik = -Inf, tree = bdt) : T(-Inf)
                end
                R[k, l] = r
                col_sum += r
            end
        end
        R[l, l] = -col_sum
    end

    ntot = bdt.n + bdt.Nnode
    mstates = fill(T(NaN), m, ntot)
    @inbounds for j in 1:bdt.n, k in 1:m
        mstates[k, j] = T(bdt.sampleStates[j, k])
    end
    if returnTree
        fill!(bdt.lstates, NaN)
        bdt.lstates[:, 1:bdt.n] .= transpose(bdt.sampleStates)
        bdt.mstates .= bdt.lstates
        fill!(bdt.ustates, 0.0)
        empty!(bdt.lnS)
        empty!(bdt.lnr)
        empty!(bdt.ih)
    end

    if eventTimes === nothing || extantAtEvent_list === nothing || nodesAtHeight === nothing
        et = sort!(unique(bdt.heights))
        if isfinite(maxHeight)
            filter!(h -> h <= maxHeight, et)
        end
        ext_list, nah = eventTimes2extant(et, bdt.heights, bdt.parentheight)
    else
        et = eventTimes
        ext_list = extantAtEvent_list
        nah = nodesAtHeight
    end

    # Preallocate Dormand-Prince RK45 work buffers once across the entire tree
    max_ext = bdt.n
    P_buf  = zeros(T, m, max_ext)
    P_tmp  = zeros(T, m, max_ext)
    P_new  = zeros(T, m, max_ext)
    k1_buf = zeros(T, m, max_ext)
    k2_buf = zeros(T, m, max_ext)
    k3_buf = zeros(T, m, max_ext)
    k4_buf = zeros(T, m, max_ext)
    k5_buf = zeros(T, m, max_ext)
    k6_buf = zeros(T, m, max_ext)
    k7_buf = zeros(T, m, max_ext)
    A_buf  = zeros(T, m)
    c_buf  = zeros(T, m)
    pa_buf = zeros(T, m)
    A_trace = Vector{Float64}[]

    L = z_T
    loglik = z_T

    for ih in 1:(length(et) - 1)
        h0 = et[ih]
        h1 = et[ih + 1]
        extantLines = ext_list[ih]
        nextant = length(extantLines)
        nextant == 0 && continue

        @inbounds for j in 1:nextant
            u = extantLines[j]
            for k in 1:m
                P_buf[k, j] = mstates[k, u]
            end
        end

        L_int = _dopri5_sc_diag!(
            view(P_buf, :, 1:nextant),
            view(P_tmp, :, 1:nextant),
            view(P_new, :, 1:nextant),
            view(k1_buf, :, 1:nextant),
            view(k2_buf, :, 1:nextant),
            view(k3_buf, :, 1:nextant),
            view(k4_buf, :, 1:nextant),
            view(k5_buf, :, 1:nextant),
            view(k6_buf, :, 1:nextant),
            view(k7_buf, :, 1:nextant),
            R, coal_rate, A_buf, c_buf,
            h0, h1, rtol, atol
        )
        if !isfinite(_primal_val(L_int))
            return returnTree ? (loglik = -Inf, tree = bdt) : T(-Inf)
        end
        L += L_int

        @inbounds for j in 1:nextant
            u = extantLines[j]
            for k in 1:m
                mstates[k, u] = P_buf[k, j]
            end
        end

        newNodes = [u for u in nah[ih + 1] if u > bdt.n]
        isempty(newNodes) && continue

        for alpha in _new_nodes_order(newNodes, extantLines, bdt)
            u = bdt.daughters[alpha, 1]
            v = bdt.daughters[alpha, 2]
            corate = z_T
            @inbounds for k in 1:m
                val = mstates[k, u] * mstates[k, v] * coal_rate[k]
                pa_buf[k] = val
                corate += val
            end
            cr_p = _primal_val(corate)
            if cr_p <= 0.0 || !isfinite(cr_p) || !isfinite(_primal_val(L))
                return returnTree ? (loglik = -Inf, tree = bdt) : T(-Inf)
            end
            inv_cr = one(T) / corate
            @inbounds for k in 1:m
                pa_k = pa_buf[k] * inv_cr
                pa_buf[k] = pa_k
                mstates[k, alpha] = pa_k
            end

            loglik += log(corate) - L
            if !isfinite(_primal_val(loglik))
                return returnTree ? (loglik = -Inf, tree = bdt) : T(-Inf)
            end

            if returnTree
                bdt.coalescentRates[alpha] = Float64(corate)
                bdt.lstates[:, alpha] .= Float64.(pa_buf)
                bdt.mstates[:, alpha] .= Float64.(pa_buf)
                A_now = zeros(Float64, m)
                @inbounds for j in 1:nextant
                    for k in 1:m
                        A_now[k] += Float64(P_buf[k, j])
                    end
                end
                push!(A_trace, A_now)
                push!(bdt.lnS, -Float64(L))
                push!(bdt.lnr, log(Float64(corate)))
                push!(bdt.ih, h1)
            end
            L = z_T
        end
    end

    if returnTree
        bdt.mstates .= Float64.(mstates)
        if !isempty(A_trace)
            bdt.A = reduce(vcat, [transpose(a) for a in A_trace])
        end
        return (loglik = Float64(loglik), tree = bdt)
    end
    return loglik
end


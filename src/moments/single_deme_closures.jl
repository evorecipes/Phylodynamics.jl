# ==============================================================================
# moments/single_deme_closures.jl
# Typed moment-closure hierarchy and single-deme coalescent moment-closure ODEs
# for (A, L, C, B, B_ext) and Sackin's index (A, Q, K), plus TMRCA estimation.
# ==============================================================================

"""Abstract supertype for coalescent moment-closure schemes."""
abstract type MomentClosure end

"""Uncorrected 1st-order mean-field closure (Frost & Volz 2013; `A²`, `L²`)."""
struct MF1 <: MomentClosure end
"""Factorial-corrected 1st-order mean-field closure (`A(A-1)`, mean only)."""
struct MF1Corr <: MomentClosure end
"""Linear Noise Approximation (MF1Corr mean + linearized Lyapunov covariance)."""
struct LNA <: MomentClosure end
"""2nd-order Normal / zero-3rd-cumulant closure (exact factorial rates, two-way coupling)."""
struct NMC2 <: MomentClosure end
"""2nd-order shifted Gamma 3rd-cumulant closure."""
struct Gamma2 <: MomentClosure end
"""2nd-order shifted Log-Normal / derivative-matching 3rd-cumulant closure."""
struct LN2 <: MomentClosure end
"""2nd-order shifted Negative-Binomial / Binomial discrete 3rd-cumulant closure."""
struct NB2 <: MomentClosure end
"""2nd-order joint-floor Negative-Binomial heuristic closure smoothly interpolating between the single-deme `A >= 1` floor and the multi-deme near-MRCA Bernoulli limit."""
struct NB2Simplex <: MomentClosure end
"""3rd-order zero-4th-cumulant closure (tracks skewness dynamically)."""
struct NMC3 <: MomentClosure end

_closure_symbol(::MF1) = :MF1
_closure_symbol(::MF1Corr) = :MF1_corr
_closure_symbol(::LNA) = :LNA
_closure_symbol(::NMC2) = :NMC2
_closure_symbol(::Gamma2) = :Gamma2
_closure_symbol(::LN2) = :LN2
_closure_symbol(::NB2) = :NB2
_closure_symbol(::NB2Simplex) = :NB2_simplex
_closure_symbol(::NMC3) = :NMC3
_closure_symbol(s::Symbol) = s

function _normalize_closure(c::Union{Symbol,MomentClosure})::Symbol
    sym = _closure_symbol(c)
    sym in (:MF1, :MF1_corr, :LNA, :NMC2, :Gamma2, :LN2, :NB2, :NB2_simplex, :NMC3) ||
        throw(ArgumentError("Unsupported moment closure: $c"))
    return sym
end

function _moment_matched_shifted_discrete(mA::Float64, vAA::Float64, K_max::Int)::Vector{Float64}
    p = zeros(Float64, K_max)
    μz = max(0.0, mA - 1.0)
    vz = max(0.0, vAA)
    if μz <= 1e-12 || K_max <= 1
        p[1] = 1.0
        return p
    elseif vz > μz + 1e-9
        r = (μz * μz) / (vz - μz)
        p_nb = clamp(r / (r + μz), 1e-12, 1.0 - 1e-12)
        dist = NegativeBinomial(r, p_nb)
        @inbounds for k in 1:K_max
            p[k] = pdf(dist, k - 1)
        end
    elseif vz < μz - 1e-9
        # Mixture of Binomial(n_lo, μz/n_lo) and Binomial(n_hi, μz/n_hi) with shared mean μz
        # matches both mean and variance continuously without integer-rounding variance jumps.
        n_real = (μz * μz) / max(1e-12, μz - vz)
        n_min = max(1, ceil(Int, μz))
        if n_min >= K_max - 1
            nb = max(1, K_max - 1)
            pb = clamp(μz / nb, 0.0, 1.0)
            dist = Binomial(nb, pb)
            @inbounds for k in 1:min(K_max, nb + 1)
                p[k] = pdf(dist, k - 1)
            end
        else
            n_lo = clamp(floor(Int, n_real), n_min, K_max - 1)
            n_hi = min(K_max - 1, n_lo + 1)
            if n_lo == n_hi
                pb = clamp(μz / n_lo, 0.0, 1.0)
                dist = Binomial(n_lo, pb)
                @inbounds for k in 1:min(K_max, n_lo + 1)
                    p[k] = pdf(dist, k - 1)
                end
            else
                p_lo = clamp(μz / n_lo, 0.0, 1.0)
                p_hi = clamp(μz / n_hi, 0.0, 1.0)
                v_lo = μz * (1.0 - p_lo)
                v_hi = μz * (1.0 - p_hi)
                w_lo = abs(v_hi - v_lo) > 1e-12 ? clamp((v_hi - vz) / (v_hi - v_lo), 0.0, 1.0) : 0.5
                d_lo = Binomial(n_lo, p_lo)
                d_hi = Binomial(n_hi, p_hi)
                @inbounds for k in 1:min(K_max, n_hi + 1)
                    p[k] = w_lo * (k <= n_lo + 1 ? pdf(d_lo, k - 1) : 0.0) + (1.0 - w_lo) * pdf(d_hi, k - 1)
                end
            end
        end
    else
        dist = Poisson(μz)
        @inbounds for k in 1:K_max
            p[k] = pdf(dist, k - 1)
        end
    end
    s = sum(p)
    if s > 0.0 && isfinite(s)
        p ./= s
    else
        p .= 0.0
        p[clamp(round(Int, mA), 1, K_max)] = 1.0
    end
    return p
end

function _merge_exact_ab_psd!(Smat::Matrix{Float64}, va_in::Float64, vb_in::Float64, cab_in::Float64)
    va = max(0.0, va_in)
    vb = max(0.0, vb_in)
    max_cab = sqrt(va * vb)
    cab = clamp(cab_in, -max_cab, max_cab)

    old_va = Smat[1, 1]
    old_vb = Smat[4, 4]
    s_a = (old_va > 1e-12 && va > 0.0) ? sqrt(va / old_va) : 0.0
    s_b = (old_vb > 1e-12 && vb > 0.0) ? sqrt(vb / old_vb) : 0.0

    idx2 = (2, 3, 5)
    S11 = [va cab; cab vb]
    S22 = [Smat[i, j] for i in idx2, j in idx2]
    S22 .= 0.5 .* (S22 .+ S22')
    e22 = eigen(Symmetric(S22))
    if minimum(e22.values) < 0.0
        S22 = e22.vectors * Diagonal(max.(0.0, e22.values)) * e22.vectors'
        S22 .= 0.5 .* (S22 .+ S22')
    end

    S21 = Matrix{Float64}(undef, 3, 2)
    for (r, i) in enumerate(idx2)
        S21[r, 1] = Smat[i, 1] * s_a
        S21[r, 2] = Smat[i, 4] * s_b
    end

    # Generalized Schur-complement projection holding exact S11 strictly fixed:
    # 1) Project rows of S21 into range(S11) so ker(S11) ⊆ ker(S21)
    e11 = eigen(Symmetric(S11))
    tol11 = 1e-12 * max(1.0, va + vb)
    r_mask = [λ > tol11 ? 1.0 : 0.0 for λ in e11.values]
    inv_λ = [λ > tol11 ? 1.0 / λ : 0.0 for λ in e11.values]
    P_range = e11.vectors * Diagonal(r_mask) * e11.vectors'
    S11_pinv = e11.vectors * Diagonal(inv_λ) * e11.vectors'
    S21 = S21 * P_range

    # 2) Shrink S21 -> α * S21 until S22 - α^2 * S21 * S11^+ * S21' is PSD
    M = S21 * S11_pinv * S21'
    M .= 0.5 .* (M .+ M')
    schur_min = minimum(eigvals(Symmetric(S22 .- M)))
    if schur_min < 0.0
        lo_α, hi_α = 0.0, 1.0
        for _ in 1:48
            mid_α = 0.5 * (lo_α + hi_α)
            if minimum(eigvals(Symmetric(S22 .- (mid_α * mid_α) .* M))) >= 0.0
                lo_α = mid_α
            else
                hi_α = mid_α
            end
        end
        S21 .*= lo_α
    end

    Smat[1, 1] = va
    Smat[4, 4] = vb
    Smat[1, 4] = Smat[4, 1] = cab
    for (r, i) in enumerate(idx2)
        Smat[i, 1] = Smat[1, i] = S21[r, 1]
        Smat[i, 4] = Smat[4, i] = S21[r, 2]
        for (c, j) in enumerate(idx2)
            Smat[i, j] = S22[r, c]
        end
    end
    return nothing
end

function _find_root_switch_time(sol, sgrid_f::Vector{Float64}, A_star::Float64)::Union{Nothing,Float64}
    sol(last(sgrid_f))[1] <= A_star || return nothing
    sol(first(sgrid_f))[1] <= A_star && return first(sgrid_f)
    s_lo = first(sgrid_f)
    s_hi = last(sgrid_f)
    for i in 2:length(sgrid_f)
        if sol(sgrid_f[i])[1] <= A_star
            s_lo = sgrid_f[i - 1]
            s_hi = sgrid_f[i]
            break
        end
    end
    for _ in 1:40
        s_mid = 0.5 * (s_lo + s_hi)
        if sol(s_mid)[1] > A_star
            s_lo = s_mid
        else
            s_hi = s_mid
        end
    end
    return 0.5 * (s_lo + s_hi)
end

function _choose_moment_solver(solver, stiff_fallback::Bool, ::Type{T}) where {T<:Real}
    solver !== nothing && return solver
    if stiff_fallback
        rb = Rosenbrock23(autodiff = OrdinaryDiffEqCore.AutoFiniteDiff())
        return OrdinaryDiffEqCore.CompositeAlgorithm((Tsit5(), rb), OrdinaryDiffEqCore.AutoSwitch(Tsit5(), rb))
    end
    return Tsit5()
end

# Smooth positive inverse for shifted Gamma/LogNormal/NB 3rd-cumulant closures (AD-generic)
@inline function _mc_safe_inv(x::T, eps::Real = 1e-5) where {T<:Real}
    e = T(eps)
    return _primal_val(x) > 0.0 ? x / (x * x + e * e) : zero(T)
end

@inline function _mc_safe_sd(v::T, scale::T = one(T)) where {T<:Real}
    vp = _primal_val(v)
    sp = max(1.0, abs(_primal_val(scale)))
    vp < -1e-9 * sp * sp && return T(NaN)
    return vp > 0.0 ? sqrt(v) : zero(T)
end

_mc_is_neg_rel(v::AbstractVector{T}, m::AbstractVector{T}) where {T<:Real} =
    any(i -> _primal_val(v[i]) < -1e-9 * max(1.0, _primal_val(m[i])^2), eachindex(v))

"""
Compute the 3rd central moment closure ``\\kappa_3(Z_p, Z_u, Z_v)`` for shifted
positive variables ``Z_i = X_i - b_i \\ge 0`` given shifted means `z` and
covariance matrix `S`.
"""
@inline function _closure_kappa3(mode::Symbol, p::Int, u::Int, v::Int,
    z::NTuple{5,T}, S::AbstractMatrix{T}) where {T<:Real}
    if mode === :NMC2 || mode === :LNA || mode === :MF1 || mode === :MF1_corr
        return zero(T)
    elseif mode === :Gamma2
        ip = _mc_safe_inv(z[p], 1e-5); iu = _mc_safe_inv(z[u], 1e-5); iv = _mc_safe_inv(z[v], 1e-5)
        return (T(2) / T(3)) * (S[p, u] * S[p, v] * ip + S[p, u] * S[u, v] * iu + S[p, v] * S[u, v] * iv)
    elseif mode === :LN2
        ip = _mc_safe_inv(z[p], 1e-5); iu = _mc_safe_inv(z[u], 1e-5); iv = _mc_safe_inv(z[v], 1e-5)
        t1 = S[p, u] * S[p, v] * ip + S[p, u] * S[u, v] * iu + S[p, v] * S[u, v] * iv
        t2 = S[p, u] * S[p, v] * S[u, v] * ip * iu * iv
        return t1 + t2
    elseif mode === :NB2
        ip = _mc_safe_inv(z[p], 1e-5); iu = _mc_safe_inv(z[u], 1e-5); iv = _mc_safe_inv(z[v], 1e-5)
        gam = (T(2) / T(3)) * (S[p, u] * S[p, v] * ip + S[p, u] * S[u, v] * iu + S[p, v] * S[u, v] * iv)
        disc = zero(T)
        if u == v && u <= 2; disc += S[p, u]; end
        if p == u && p <= 2; disc += S[p, v]; end
        if p == v && p <= 2; disc += S[p, u]; end
        return gam - disc / T(3)
    else
        throw(ArgumentError("Unknown closure mode: $mode"))
    end
end

"""
    solve_single_deme_moments(n::Int, lambda_fn, sgrid; closure=:NMC2,
                              sample_times=nothing, sample_counts=nothing,
                              reltol=1e-9, abstol=1e-11, stiff_fallback=false, solver=nothing)

Integrate single-deme coalescent moment-closure ODEs for the 5-state vector
``\\mathbf{X}(s) = (A, L, C, B, B_{\\text{ext}})`` under per-pair rate
``2\\lambda(s)`` (total coalescence rate ``\\lambda(s) A(A-1)``).

Supports heterochronous (serial) sampling via `sample_times` (backward times `s_k > 0`)
and `sample_counts` (integer/real cohort sizes added deterministically via
`PresetTimeCallback`: `μ_A += n_k`, `μ_L += n_k`, with all covariances and 3rd
cumulants strictly continuous).

`closure` may be a `Symbol` (`:MF1`, `:MF1_corr`, `:LNA`, `:NMC2`, `:Gamma2`, `:LN2`,
`:NB2`, `:NMC3`) or a [`MomentClosure`](@ref) instance (`MF1()`, `NB2()`, etc.).
Supports `ForwardDiff` differentiation through `lambda_fn`.
"""
function solve_single_deme_moments(n::Int, lambda_fn, sgrid::AbstractVector{<:Real};
    closure::Union{Symbol,MomentClosure} = :NMC2,
    sample_times::Union{Nothing,AbstractVector{<:Real}} = nothing,
    sample_counts::Union{Nothing,AbstractVector{<:Real}} = nothing,
    exact_root_switch::Union{Nothing,Int} = nothing,
    reltol::Real = 1e-9, abstol::Real = 1e-11,
    stiff_fallback::Bool = false, solver = nothing)
    cmode_raw = _normalize_closure(closure)
    cmode = cmode_raw === :NB2_simplex ? :NB2 : cmode_raw
    sgrid_f = Float64.(sgrid)
    nt = length(sgrid_f)
    lam0 = lambda_fn(first(sgrid_f))
    T = promote_type(Float64, typeof(lam0), sample_counts === nothing ? Float64 : eltype(sample_counts))
    alg = _choose_moment_solver(solver, stiff_fallback, T)
    use_root_sw = exact_root_switch !== nothing
    if use_root_sw
        Int(exact_root_switch) >= 2 || throw(ArgumentError("exact_root_switch must be >= 2, got $exact_root_switch"))
        sample_times === nothing || throw(ArgumentError("exact_root_switch is only supported for isochronous sampling (sample_times === nothing)"))
        T === Float64 || throw(ArgumentError("exact_root_switch does not support Dual/non-Float64 differentiation"))
        cmode in (:LNA, :NMC2, :Gamma2, :LN2, :NB2) ||
            throw(ArgumentError("exact_root_switch is supported for 2nd-order closures (:LNA, :NMC2, :Gamma2, :LN2, :NB2), got :$cmode"))
    end

    # Prepare optional heterochronous PresetTimeCallback
    n_init = T(n)
    cb = nothing
    if sample_times !== nothing || sample_counts !== nothing
        (sample_times !== nothing && sample_counts !== nothing) ||
            throw(ArgumentError("Both `sample_times` and `sample_counts` must be provided together"))
        length(sample_times) == length(sample_counts) ||
            throw(ArgumentError("`sample_times` and `sample_counts` must have identical length"))
        s0, s1 = first(sgrid_f), last(sgrid_f)
        pulse_map = Dict{Float64,T}()
        for (st_raw, sc_raw) in zip(sample_times, sample_counts)
            st = Float64(st_raw)
            isfinite(st) || throw(ArgumentError("sample_times must be finite (got $st_raw)"))
            (st >= s0 - 1e-12 && st <= s1 + 1e-12) ||
                throw(ArgumentError("sample_time $st lies outside integration span [$s0, $s1]"))
            sc = T(sc_raw)
            _primal_val(sc) >= 0.0 || throw(ArgumentError("sample_counts must be nonnegative"))
            _primal_val(sc) == 0.0 && continue
            if st <= s0 + 1e-12
                n_init += sc
            else
                pulse_map[st] = get(pulse_map, st, zero(T)) + sc
            end
        end
        if !isempty(pulse_map)
            ts_cb = sort!(collect(keys(pulse_map)))
            dns_cb = T[pulse_map[t_k] for t_k in ts_cb]
            cb = PresetTimeCallback(ts_cb, integrator -> begin
                t_now = Float64(integrator.t)
                idx_cb = argmin(abs.(ts_cb .- t_now))
                dn = dns_cb[idx_cb]
                integrator.u[1] += dn
                integrator.u[2] += dn
            end; save_positions = (false, false))
        end
    end

    if cmode === :MF1 || cmode === :MF1_corr
        u0 = T[n_init, n_init, zero(T), zero(T), zero(T)]
        function rhs_mf!(du, u, _, s)
            lam = T(lambda_fn(s))
            A, L, C, B, Bext = u
            if cmode === :MF1
                du[1] = -lam * A * A
                du[2] = -2 * lam * A * L
                du[3] = lam * L * L
            else
                A_eff = max(A, one(T))
                L_eff = max(L, zero(T))
                du[1] = -lam * A_eff * (A_eff - one(T))
                du[2] = -2 * lam * L_eff * (A_eff - one(T))
                du[3] = lam * max(zero(T), L_eff * (L_eff - one(T)))
            end
            du[4] = A
            du[5] = L
            return nothing
        end
        prob = ODEProblem(rhs_mf!, u0, (first(sgrid_f), last(sgrid_f)))
        sol = solve(prob, alg; saveat = sgrid_f, callback = cb, reltol = reltol, abstol = abstol)
        SciMLBase.successful_retcode(sol) ||
            error("solve_single_deme_moments ($cmode) ODE solve failed with retcode $(sol.retcode)")
        zeros_v = zeros(T, nt)
        return (
            closure = cmode,
            s = sgrid_f,
            A_mean = [u[1] for u in sol.u], A_var = copy(zeros_v), A_std = copy(zeros_v), A_skew = copy(zeros_v),
            L_mean = [u[2] for u in sol.u], L_var = copy(zeros_v), L_std = copy(zeros_v), L_skew = copy(zeros_v),
            C_mean = [u[3] for u in sol.u], C_var = copy(zeros_v), C_std = copy(zeros_v), C_skew = copy(zeros_v),
            B_mean = [u[4] for u in sol.u], B_var = copy(zeros_v), B_std = copy(zeros_v), B_skew = copy(zeros_v),
            Bext_mean = [u[5] for u in sol.u], Bext_var = copy(zeros_v), Bext_std = copy(zeros_v), Bext_skew = copy(zeros_v),
            cov_AL = copy(zeros_v), cov_AB = copy(zeros_v),
            mu = hcat(sol.u...),
            Sigma = [zeros(T, 5, 5) for _ in 1:nt],
        )
    end

    if cmode in (:LNA, :NMC2, :Gamma2, :LN2, :NB2)
        pair_idx = [(p, q) for p in 1:5 for q in p:5]
        u0 = zeros(T, 20)
        u0[1] = n_init
        u0[2] = n_init

        S_buf = zeros(T, 5, 5)
        J_buf = zeros(T, 5, 5)
        D_buf = zeros(T, 5, 5)
        dS_buf = zeros(T, 5, 5)

        function rhs2!(du, u, _, s)
            lam = T(lambda_fn(s))
            A, L, C, B, Bext = u[1], u[2], u[3], u[4], u[5]
            @inbounds for (k, (p, q)) in enumerate(pair_idx)
                v = u[5 + k]
                S_buf[p, q] = v
                S_buf[q, p] = v
            end

            if cmode === :LNA
                AAm1 = max(zero(T), A * (A - one(T)))
                LAm1 = max(zero(T), L * (A - one(T)))
                LLm1 = max(zero(T), L * (L - one(T)))
                EL2pAL = max(zero(T), L * L + A * L - 2 * L)
            else
                AAm1 = max(zero(T), A * (A - one(T)) + S_buf[1, 1])
                LAm1 = max(zero(T), L * (A - one(T)) + S_buf[1, 2])
                LLm1 = max(zero(T), L * (L - one(T)) + S_buf[2, 2])
                EL2pAL = max(zero(T), L * L + S_buf[2, 2] + A * L + S_buf[1, 2] - 2 * L)
            end

            du[1] = -lam * AAm1
            du[2] = -2 * lam * LAm1
            du[3] = lam * LLm1
            du[4] = A
            du[5] = L

            fill!(J_buf, zero(T))
            J_buf[1, 1] = -lam * (2 * A - one(T))
            J_buf[2, 1] = -2 * lam * L
            J_buf[2, 2] = -2 * lam * (A - one(T))
            J_buf[3, 2] = lam * (2 * L - one(T))
            J_buf[4, 1] = one(T)
            J_buf[5, 2] = one(T)

            fill!(D_buf, zero(T))
            D_buf[1, 1] = lam * AAm1
            D_buf[1, 2] = D_buf[2, 1] = 2 * lam * LAm1
            D_buf[1, 3] = D_buf[3, 1] = -lam * LLm1
            D_buf[2, 2] = 2 * lam * EL2pAL
            D_buf[2, 3] = D_buf[3, 2] = -2 * lam * LLm1
            D_buf[3, 3] = lam * LLm1

            z = (A - one(T), L, C, B, Bext)
            @inbounds for p in 1:5, q in p:5
                val = D_buf[p, q]
                for u_i in 1:5
                    val += J_buf[p, u_i] * S_buf[u_i, q] + S_buf[p, u_i] * J_buf[q, u_i]
                end
                if cmode === :Gamma2 || cmode === :LN2 || cmode === :NB2
                    if q == 1
                        val += -lam * _closure_kappa3(cmode, p, 1, 1, z, S_buf)
                    elseif q == 2
                        val += -2 * lam * _closure_kappa3(cmode, p, 1, 2, z, S_buf)
                    elseif q == 3
                        val += lam * _closure_kappa3(cmode, p, 2, 2, z, S_buf)
                    end
                    if p == 1
                        val += -lam * _closure_kappa3(cmode, q, 1, 1, z, S_buf)
                    elseif p == 2
                        val += -2 * lam * _closure_kappa3(cmode, q, 1, 2, z, S_buf)
                    elseif p == 3
                        val += lam * _closure_kappa3(cmode, q, 2, 2, z, S_buf)
                    end
                end
                dS_buf[p, q] = val
            end

            @inbounds for (k, (p, q)) in enumerate(pair_idx)
                du[5 + k] = dS_buf[p, q]
            end
            return nothing
        end

        prob = ODEProblem(rhs2!, u0, (first(sgrid_f), last(sgrid_f)))
        sol = use_root_sw ?
              solve(prob, alg; callback = cb, reltol = reltol, abstol = abstol) :
              solve(prob, alg; saveat = sgrid_f, callback = cb, reltol = reltol, abstol = abstol)
        SciMLBase.successful_retcode(sol) ||
            error("solve_single_deme_moments ($cmode) ODE solve failed with retcode $(sol.retcode)")

        mu_mat = zeros(T, 5, nt)
        Sigmas = Vector{Matrix{T}}(undef, nt)
        A_skew = zeros(T, nt)
        L_skew = zeros(T, nt)
        C_skew = zeros(T, nt)
        B_skew = zeros(T, nt)
        Bext_skew = zeros(T, nt)

        for ti in 1:nt
            u = use_root_sw ? sol(sgrid_f[ti]) : sol.u[ti]
            mu_mat[:, ti] .= u[1:5]
            S = zeros(T, 5, 5)
            for (k, (p, q)) in enumerate(pair_idx)
                S[p, q] = S[q, p] = u[5 + k]
            end
            Sigmas[ti] = S
            z = (u[1] - one(T), u[2], u[3], u[4], u[5])
            if cmode === :Gamma2 || cmode === :LN2 || cmode === :NB2
                for (arr, idx) in ((A_skew, 1), (L_skew, 2), (C_skew, 3), (B_skew, 4), (Bext_skew, 5))
                    v = max(zero(T), S[idx, idx])
                    arr[ti] = _primal_val(v) > 1e-12 ? _closure_kappa3(cmode, idx, idx, idx, z, S) / (v^(3 / 2)) : zero(T)
                end
            end
        end

        if use_root_sw
            A_star = Float64(exact_root_switch)
            if n <= Int(exact_root_switch)
                ex_nl = solve_exact_nlft_master(n, lambda_fn, sgrid_f; reltol = reltol, abstol = abstol)
                for ti in 1:nt
                    mu_mat[1, ti] = ex_nl.A_mean[ti]
                    mu_mat[4, ti] = ex_nl.B_mean[ti]
                    _merge_exact_ab_psd!(Sigmas[ti], ex_nl.A_var[ti], ex_nl.B_var[ti], ex_nl.cov_AB[ti])
                    A_skew[ti] = ex_nl.A_skew[ti]
                end
            else
                s_sw = _find_root_switch_time(sol, sgrid_f, A_star)
                if s_sw !== nothing
                    u_sw = sol(s_sw)
                    mA_sw = u_sw[1]; mB_sw = u_sw[4]
                    # pair_idx indices: (1,1)=1, (1,4)=4, (4,4)=13
                    vAA_sw = max(0.0, u_sw[6])
                    cAB_sw = u_sw[9]
                    vBB_sw = max(0.0, u_sw[18])
                    K_max = min(n, max(2 * Int(exact_root_switch), ceil(Int, mA_sw + 6.0 * sqrt(vAA_sw)) + 2))
                    pk0 = _moment_matched_shifted_discrete(mA_sw, vAA_sw, K_max)
                    mu_p = sum(k * pk0[k] for k in 1:K_max)
                    var_p = sum((k - mu_p)^2 * pk0[k] for k in 1:K_max)
                    b_B = var_p > 1e-12 ? cAB_sw / var_p : 0.0
                    vB_cond = max(0.0, vBB_sw - b_B * b_B * var_p)
                    u_m0 = zeros(Float64, 3 * K_max)
                    @inbounds for k in 1:K_max
                        u_m0[k] = pk0[k]
                        mB_k = max(0.0, mB_sw + b_B * (k - mu_p))
                        u_m0[K_max + k] = pk0[k] * mB_k
                        u_m0[2 * K_max + k] = pk0[k] * (mB_k * mB_k + vB_cond)
                    end
                    function rhs_nl_sw!(du_m, u_m, _, s)
                        lam = Float64(lambda_fn(s))
                        @inbounds for k in 1:K_max
                            rk = lam * k * (k - 1)
                            in_p = k < K_max ? lam * (k + 1) * k * u_m[k + 1] : 0.0
                            in_m1 = k < K_max ? lam * (k + 1) * k * u_m[K_max + k + 1] : 0.0
                            in_m2 = k < K_max ? lam * (k + 1) * k * u_m[2 * K_max + k + 1] : 0.0
                            du_m[k] = in_p - rk * u_m[k]
                            du_m[K_max + k] = in_m1 - rk * u_m[K_max + k] + k * u_m[k]
                            du_m[2 * K_max + k] = in_m2 - rk * u_m[2 * K_max + k] + 2.0 * k * u_m[K_max + k]
                        end
                        return nothing
                    end
                    tail_idx = findall(t -> t >= s_sw - 1e-12, sgrid_f)
                    if !isempty(tail_idx)
                        tail_ts = sgrid_f[tail_idx]
                        tail_alg = solver === nothing ? (stiff_fallback ? _choose_moment_solver(nothing, true, Float64) : Vern7()) : solver
                        sol_m = solve(ODEProblem(rhs_nl_sw!, u_m0, (s_sw, last(sgrid_f))), tail_alg;
                                      saveat = tail_ts, reltol = reltol, abstol = abstol)
                        SciMLBase.successful_retcode(sol_m) ||
                            error("exact_root_switch tail master solve failed with retcode $(sol_m.retcode)")
                        for (j_t, ti) in enumerate(tail_idx)
                            um = sol_m.u[j_t]
                            pk = max.(0.0, @view um[1:K_max])
                            spk = sum(pk); spk > 0.0 && (pk ./= spk)
                            ma = sum(k * pk[k] for k in 1:K_max)
                            va = max(0.0, sum((k - ma)^2 * pk[k] for k in 1:K_max))
                            k3a = sum((k - ma)^3 * pk[k] for k in 1:K_max)
                            m1 = @view um[(K_max + 1):(2 * K_max)]
                            m2 = @view um[(2 * K_max + 1):(3 * K_max)]
                            mb = sum(m1)
                            vb = max(0.0, sum(m2) - mb * mb)
                            cab = sum(k * m1[k] for k in 1:K_max) - ma * mb
                            mu_mat[1, ti] = ma
                            mu_mat[4, ti] = mb
                            _merge_exact_ab_psd!(Sigmas[ti], va, vb, cab)
                            A_skew[ti] = va > 1e-12 ? k3a / (va^(3 / 2)) : 0.0
                        end
                    end
                end
            end
        end

        A_m = vec(mu_mat[1, :]); L_m = vec(mu_mat[2, :]); C_m = vec(mu_mat[3, :])
        B_m = vec(mu_mat[4, :]); Bext_m = vec(mu_mat[5, :])
        A_var_raw = [Sigmas[ti][1, 1] for ti in 1:nt]
        L_var_raw = [Sigmas[ti][2, 2] for ti in 1:nt]
        C_var_raw = [Sigmas[ti][3, 3] for ti in 1:nt]
        B_var_raw = [Sigmas[ti][4, 4] for ti in 1:nt]
        Bext_var_raw = [Sigmas[ti][5, 5] for ti in 1:nt]
        has_neg = _mc_is_neg_rel(A_var_raw, A_m) || _mc_is_neg_rel(L_var_raw, L_m) ||
                  _mc_is_neg_rel(C_var_raw, C_m) || _mc_is_neg_rel(B_var_raw, B_m) ||
                  _mc_is_neg_rel(Bext_var_raw, Bext_m)

        return (
            closure = cmode,
            s = sgrid_f,
            A_mean = A_m, A_var = A_var_raw, A_std = _mc_safe_sd.(A_var_raw, A_m), A_skew = A_skew,
            L_mean = L_m, L_var = L_var_raw, L_std = _mc_safe_sd.(L_var_raw, L_m), L_skew = L_skew,
            C_mean = C_m, C_var = C_var_raw, C_std = _mc_safe_sd.(C_var_raw, C_m), C_skew = C_skew,
            B_mean = B_m, B_var = B_var_raw, B_std = _mc_safe_sd.(B_var_raw, B_m), B_skew = B_skew,
            Bext_mean = Bext_m, Bext_var = Bext_var_raw, Bext_std = _mc_safe_sd.(Bext_var_raw, Bext_m), Bext_skew = Bext_skew,
            has_negative_variance = has_neg,
            cov_AL = [Sigmas[ti][1, 2] for ti in 1:nt],
            cov_AB = [Sigmas[ti][1, 4] for ti in 1:nt],
            mu = mu_mat,
            Sigma = Sigmas,
        )
    end

    if cmode === :NMC3
        pair_idx = [(p, q) for p in 1:5 for q in p:5]
        triple_idx = [(p, q, r) for p in 1:5 for q in p:5 for r in q:5]
        u0 = zeros(T, 5 + 15 + 35)
        u0[1] = n_init
        u0[2] = n_init

        S = zeros(T, 5, 5)
        K3 = zeros(T, 5, 5, 5)
        J = zeros(T, 5, 5)
        D = zeros(T, 5, 5)
        dD = zeros(T, 5, 5, 5)

        function eval_T_exp(p::Int, q::Int, r::Int, lam, AAm1, LAm1, LLm1, EL2pAL, E3L2pAL)
            (p > 3 || q > 3 || r > 3) && return zero(T)
            a, b, c = p, q, r
            if a > b; a, b = b, a; end
            if b > c; b, c = c, b; end
            if a > b; a, b = b, a; end
            if a == 1 && b == 1 && c == 1; return -lam * AAm1
            elseif a == 1 && b == 1 && c == 2; return -2 * lam * LAm1
            elseif a == 1 && b == 1 && c == 3; return lam * LLm1
            elseif a == 1 && b == 2 && c == 2; return -2 * lam * EL2pAL
            elseif a == 1 && b == 2 && c == 3; return 2 * lam * LLm1
            elseif a == 1 && b == 3 && c == 3; return -lam * LLm1
            elseif a == 2 && b == 2 && c == 2; return -2 * lam * E3L2pAL
            elseif a == 2 && b == 2 && c == 3; return 4 * lam * LLm1
            elseif a == 2 && b == 3 && c == 3; return -2 * lam * LLm1
            elseif a == 3 && b == 3 && c == 3; return lam * LLm1
            end
            return zero(T)
        end

        @inline function d2D_contract_K3(p::Int, q::Int, r::Int, lam, K3)
            (q > 3 || r > 3) && return zero(T)
            a, b = q <= r ? (q, r) : (r, q)
            if a == 1 && b == 1; return lam * K3[p, 1, 1]
            elseif a == 1 && b == 2; return 2 * lam * K3[p, 1, 2]
            elseif a == 1 && b == 3; return -lam * K3[p, 2, 2]
            elseif a == 2 && b == 2; return 2 * lam * (K3[p, 2, 2] + K3[p, 1, 2])
            elseif a == 2 && b == 3; return -2 * lam * K3[p, 2, 2]
            elseif a == 3 && b == 3; return lam * K3[p, 2, 2]
            end
            return zero(T)
        end

        @inline function H_contract_SS(p::Int, q::Int, r::Int, lam, S)
            if r == 1; return -2 * lam * S[p, 1] * S[q, 1]
            elseif r == 2; return -2 * lam * (S[p, 1] * S[q, 2] + S[p, 2] * S[q, 1])
            elseif r == 3; return 2 * lam * S[p, 2] * S[q, 2]
            else; return zero(T)
            end
        end

        function rhs3!(du, u, _, s)
            lam = T(lambda_fn(s))
            A, L, C, B, Bext = u[1], u[2], u[3], u[4], u[5]
            @inbounds for (k, (p, q)) in enumerate(pair_idx)
                v = u[5 + k]
                S[p, q] = v
                S[q, p] = v
            end
            @inbounds for (k, (p, q, r)) in enumerate(triple_idx)
                v = u[20 + k]
                K3[p, q, r] = v; K3[p, r, q] = v
                K3[q, p, r] = v; K3[q, r, p] = v
                K3[r, p, q] = v; K3[r, q, p] = v
            end

            AAm1 = A * (A - one(T)) + S[1, 1]
            LAm1 = L * (A - one(T)) + S[1, 2]
            LLm1 = L * (L - one(T)) + S[2, 2]
            EL2pAL = L * L + S[2, 2] + A * L + S[1, 2] - 2 * L
            E3L2pAL = 3 * (L * L + S[2, 2]) + (A * L + S[1, 2]) - 4 * L

            du[1] = -lam * AAm1
            du[2] = -2 * lam * LAm1
            du[3] = lam * LLm1
            du[4] = A
            du[5] = L

            fill!(J, zero(T))
            J[1, 1] = -lam * (2 * A - one(T))
            J[2, 1] = -2 * lam * L
            J[2, 2] = -2 * lam * (A - one(T))
            J[3, 2] = lam * (2 * L - one(T))
            J[4, 1] = one(T)
            J[5, 2] = one(T)

            fill!(D, zero(T))
            D[1, 1] = lam * AAm1
            D[1, 2] = D[2, 1] = 2 * lam * LAm1
            D[1, 3] = D[3, 1] = -lam * LLm1
            D[2, 2] = 2 * lam * EL2pAL
            D[2, 3] = D[3, 2] = -2 * lam * LLm1
            D[3, 3] = lam * LLm1

            fill!(dD, zero(T))
            dD[1, 1, 1] = lam * (2 * A - one(T))
            dD[1, 2, 1] = dD[2, 1, 1] = 2 * lam * L
            dD[1, 2, 2] = dD[2, 1, 2] = 2 * lam * (A - one(T))
            dD[1, 3, 2] = dD[3, 1, 2] = -lam * (2 * L - one(T))
            dD[2, 2, 1] = 2 * lam * L
            dD[2, 2, 2] = 2 * lam * (2 * L + A - 2 * one(T))
            dD[2, 3, 2] = dD[3, 2, 2] = -2 * lam * (2 * L - one(T))
            dD[3, 3, 2] = lam * (2 * L - one(T))

            @inbounds for (k, (p, q)) in enumerate(pair_idx)
                val = D[p, q]
                for u_i in 1:5
                    val += J[p, u_i] * S[u_i, q] + S[p, u_i] * J[q, u_i]
                end
                if q == 1; val += -lam * K3[p, 1, 1]
                elseif q == 2; val += -2 * lam * K3[p, 1, 2]
                elseif q == 3; val += lam * K3[p, 2, 2]
                end
                if p == 1; val += -lam * K3[q, 1, 1]
                elseif p == 2; val += -2 * lam * K3[q, 1, 2]
                elseif p == 3; val += lam * K3[q, 2, 2]
                end
                du[5 + k] = val
            end

            @inbounds for (k, (p, q, r)) in enumerate(triple_idx)
                val = eval_T_exp(p, q, r, lam, AAm1, LAm1, LLm1, EL2pAL, E3L2pAL)
                for (a, b, c) in ((p, q, r), (q, r, p), (r, p, q))
                    for u_i in 1:5
                        val += J[c, u_i] * K3[a, b, u_i]
                    end
                    val += H_contract_SS(a, b, c, lam, S)
                    for u_i in 1:5
                        val += dD[b, c, u_i] * S[a, u_i]
                    end
                    val += d2D_contract_K3(a, b, c, lam, K3)
                end
                du[20 + k] = val
            end
            return nothing
        end

        prob = ODEProblem(rhs3!, u0, (first(sgrid_f), last(sgrid_f)))
        sol = solve(prob, alg; saveat = sgrid_f, callback = cb, reltol = reltol, abstol = abstol)
        SciMLBase.successful_retcode(sol) ||
            error("solve_single_deme_moments ($cmode) ODE solve failed with retcode $(sol.retcode)")

        mu_mat = zeros(T, 5, nt)
        Sigmas = Vector{Matrix{T}}(undef, nt)
        A_skew = zeros(T, nt); L_skew = zeros(T, nt)
        C_skew = zeros(T, nt); B_skew = zeros(T, nt); Bext_skew = zeros(T, nt)

        idx_111 = findfirst(==((1, 1, 1)), triple_idx)
        idx_222 = findfirst(==((2, 2, 2)), triple_idx)
        idx_333 = findfirst(==((3, 3, 3)), triple_idx)
        idx_444 = findfirst(==((4, 4, 4)), triple_idx)
        idx_555 = findfirst(==((5, 5, 5)), triple_idx)

        for (ti, u) in enumerate(sol.u)
            mu_mat[:, ti] .= u[1:5]
            Smat = zeros(T, 5, 5)
            for (k, (p, q)) in enumerate(pair_idx)
                Smat[p, q] = Smat[q, p] = u[5 + k]
            end
            Sigmas[ti] = Smat
            for (arr, d_i, t_i) in ((A_skew, 1, idx_111), (L_skew, 2, idx_222),
                                    (C_skew, 3, idx_333), (B_skew, 4, idx_444), (Bext_skew, 5, idx_555))
                v = max(zero(T), Smat[d_i, d_i])
                arr[ti] = _primal_val(v) > 1e-12 ? u[20 + t_i] / (v^(3 / 2)) : zero(T)
            end
        end

        A_m = vec(mu_mat[1, :]); L_m = vec(mu_mat[2, :]); C_m = vec(mu_mat[3, :])
        B_m = vec(mu_mat[4, :]); Bext_m = vec(mu_mat[5, :])
        A_var_raw = [Sigmas[ti][1, 1] for ti in 1:nt]
        L_var_raw = [Sigmas[ti][2, 2] for ti in 1:nt]
        C_var_raw = [Sigmas[ti][3, 3] for ti in 1:nt]
        B_var_raw = [Sigmas[ti][4, 4] for ti in 1:nt]
        Bext_var_raw = [Sigmas[ti][5, 5] for ti in 1:nt]
        has_neg = _mc_is_neg_rel(A_var_raw, A_m) || _mc_is_neg_rel(L_var_raw, L_m) ||
                  _mc_is_neg_rel(C_var_raw, C_m) || _mc_is_neg_rel(B_var_raw, B_m) ||
                  _mc_is_neg_rel(Bext_var_raw, Bext_m)

        return (
            closure = cmode,
            s = sgrid_f,
            A_mean = A_m, A_var = A_var_raw, A_std = _mc_safe_sd.(A_var_raw, A_m), A_skew = A_skew,
            L_mean = L_m, L_var = L_var_raw, L_std = _mc_safe_sd.(L_var_raw, L_m), L_skew = L_skew,
            C_mean = C_m, C_var = C_var_raw, C_std = _mc_safe_sd.(C_var_raw, C_m), C_skew = C_skew,
            B_mean = B_m, B_var = B_var_raw, B_std = _mc_safe_sd.(B_var_raw, B_m), B_skew = B_skew,
            Bext_mean = Bext_m, Bext_var = Bext_var_raw, Bext_std = _mc_safe_sd.(Bext_var_raw, Bext_m), Bext_skew = Bext_skew,
            has_negative_variance = has_neg,
            cov_AL = [Sigmas[ti][1, 2] for ti in 1:nt],
            cov_AB = [Sigmas[ti][1, 4] for ti in 1:nt],
            mu = mu_mat,
            Sigma = Sigmas,
        )
    end

    throw(ArgumentError("Unsupported closure: $closure"))
end

"""
    solve_single_deme_sackin_moments(n::Int, lambda_fn, sgrid; closure=:NMC2, eps=nothing,
                                     reltol=1e-9, abstol=1e-11, stiff_fallback=false, solver=nothing)

Integrate the moment-closure ODE for single-deme `(A, Q, K)` where `Q = sum(d_l^2)`
is the sum of squared clade sizes and `K` is cumulative Sackin's index.
Supported `closure`: `:LNA`, `:NMC2`, `:Gamma2`, `:NB2`, `:NMC3` (or [`MomentClosure`](@ref) structs).
"""
function solve_single_deme_sackin_moments(n::Int, lambda_fn, sgrid::AbstractVector{<:Real};
    closure::Union{Symbol,MomentClosure} = :NMC2,
    eps::Union{Nothing,Float64} = nothing,
    exact_root_switch::Union{Nothing,Int} = nothing,
    reltol::Real = 1e-9, abstol::Real = 1e-11,
    stiff_fallback::Bool = false, solver = nothing)
    cmode_raw = _normalize_closure(closure)
    cmode = cmode_raw === :NB2_simplex ? :NB2 : cmode_raw
    eps_gam = eps === nothing ? 1e-4 : eps
    eps_nb2 = eps === nothing ? 1e-5 : eps
    sgrid_f = Float64.(sgrid)
    nt = length(sgrid_f)
    lam0 = lambda_fn(first(sgrid_f))
    T = promote_type(Float64, typeof(lam0))
    alg = _choose_moment_solver(solver, stiff_fallback, T)
    nf = T(n)
    n2 = nf * nf
    use_root_sw = exact_root_switch !== nothing
    if use_root_sw
        A_star_int = Int(exact_root_switch)
        A_star_int >= 2 || throw(ArgumentError("exact_root_switch must be >= 2, got $exact_root_switch"))
        T === Float64 || throw(ArgumentError("exact_root_switch does not support Dual/non-Float64 differentiation"))
        cmode in (:LNA, :NMC2, :Gamma2, :NB2) ||
            throw(ArgumentError("exact_root_switch is supported for 2nd-order closures (:LNA, :NMC2, :Gamma2, :NB2), got :$cmode"))
        if n <= A_star_int
            ex_sk = solve_exact_sackin_master(n, lambda_fn, sgrid_f; reltol = reltol, abstol = abstol)
            return (
                closure = cmode,
                s = sgrid_f,
                A_mean = ex_sk.A_mean,
                Q_mean = ex_sk.Q_mean,
                K_mean = ex_sk.K_mean,
                A_var = ex_sk.A_var,
                cov_AQ = ex_sk.cov_AQ,
                cov_AK = ex_sk.cov_AK,
                K_var = ex_sk.K_var,
                K_std = ex_sk.K_std,
                has_negative_variance = false,
            )
        end
    end

    if cmode in (:LNA, :NMC2, :Gamma2, :NB2)
        u0 = T[nf, nf, zero(T), zero(T), zero(T), zero(T), zero(T)]

        function rhs_sk!(du, u, _, s)
            lam = T(lambda_fn(s))
            mA, mQ, mK, vAA, cAQ, cAK, vKK = u
            if cmode === :LNA
                AAm1 = max(zero(T), mA * (mA - one(T)))
                k3_AAA = zero(T); k3_AAQ = zero(T); k3_AAK = zero(T)
                cAQ_eff = zero(T)
            elseif cmode === :NMC2
                AAm1 = max(zero(T), mA * (mA - one(T)) + vAA)
                k3_AAA = zero(T); k3_AAQ = zero(T); k3_AAK = zero(T)
                cAQ_eff = cAQ
            elseif cmode === :Gamma2
                AAm1 = max(zero(T), mA * (mA - one(T)) + vAA)
                izA = _mc_safe_inv(mA - one(T), eps_gam)
                k3_AAA = 2 * vAA * vAA * izA
                k3_AAQ = 2 * vAA * cAQ * izA
                k3_AAK = 2 * vAA * cAK * izA
                cAQ_eff = cAQ
            else # :NB2
                AAm1 = max(zero(T), mA * (mA - one(T)) + vAA)
                rA = 2 * max(zero(T), vAA) * _mc_safe_inv(max(zero(T), mA - one(T)), eps_nb2) - one(T)
                k3_AAA = vAA * rA
                k3_AAQ = cAQ * rA
                k3_AAK = cAK * rA
                cAQ_eff = cAQ
            end

            du[1] = -lam * AAm1
            du[2] = 2 * lam * (n2 - mQ)
            du[3] = 2 * lam * nf * (mA - one(T))

            du[4] = -2 * lam * (2 * mA - one(T)) * vAA - 2 * lam * k3_AAA + lam * AAm1
            du[5] = -lam * (2 * mA - one(T)) * cAQ - lam * k3_AAQ - 2 * lam * cAQ - 2 * lam * (n2 - mQ)
            du[6] = -lam * (2 * mA - one(T)) * cAK - lam * k3_AAK + 2 * lam * nf * vAA - 2 * lam * nf * (mA - one(T))
            du[7] = 4 * lam * nf * cAK + 2 * lam * (n2 + (mA - 2 * one(T)) * mQ + cAQ_eff)
            return nothing
        end

        prob = ODEProblem(rhs_sk!, u0, (first(sgrid_f), last(sgrid_f)))
        sol = use_root_sw ?
              solve(prob, alg; reltol = reltol, abstol = abstol) :
              solve(prob, alg; saveat = sgrid_f, reltol = reltol, abstol = abstol)
        SciMLBase.successful_retcode(sol) ||
            error("solve_single_deme_sackin_moments ($cmode) ODE solve failed with retcode $(sol.retcode)")
        vals = use_root_sw ? [sol(t) for t in sgrid_f] : sol.u
        A_m = [u[1] for u in vals]
        Q_m = [u[2] for u in vals]
        K_m = [u[3] for u in vals]
        vAA_raw = [u[4] for u in vals]
        cAQ_v = [u[5] for u in vals]
        cAK_v = [u[6] for u in vals]
        vKK_raw = [u[7] for u in vals]

        if use_root_sw
            s_sw = _find_root_switch_time(sol, sgrid_f, Float64(exact_root_switch))
            if s_sw !== nothing
                u_sw = sol(s_sw)
                mA_sw, mQ_sw, mK_sw, vAA_sw, cAQ_sw, cAK_sw, vKK_sw = u_sw[1], u_sw[2], u_sw[3], max(0.0, u_sw[4]), u_sw[5], u_sw[6], max(0.0, u_sw[7])
                K_max = min(n, max(2 * Int(exact_root_switch), ceil(Int, mA_sw + 6.0 * sqrt(vAA_sw)) + 2))
                pk0 = _moment_matched_shifted_discrete(mA_sw, vAA_sw, K_max)
                mu_p = sum(k * pk0[k] for k in 1:K_max)
                var_p = sum((k - mu_p)^2 * pk0[k] for k in 1:K_max)
                b_Q = var_p > 1e-12 ? cAQ_sw / var_p : 0.0
                b_K = var_p > 1e-12 ? cAK_sw / var_p : 0.0
                vK_cond = max(0.0, vKK_sw - b_K * b_K * var_p)
                u_m0 = zeros(Float64, 4 * K_max)
                @inbounds for k in 1:K_max
                    u_m0[k] = pk0[k]
                    u_m0[K_max + k] = pk0[k] * max(0.0, mQ_sw + b_Q * (k - mu_p))
                    mK_k = max(0.0, mK_sw + b_K * (k - mu_p))
                    u_m0[2 * K_max + k] = pk0[k] * mK_k
                    u_m0[3 * K_max + k] = pk0[k] * (mK_k * mK_k + vK_cond)
                end
                nf_f = Float64(n); n2_f = nf_f * nf_f
                function rhs_sk_sw!(du_m, u_m, _, s)
                    lam = Float64(lambda_fn(s))
                    @inbounds for k in 1:K_max
                        rk = lam * k * (k - 1)
                        in_p = 0.0; in_q = 0.0; in_m = 0.0; in_v = 0.0
                        if k < K_max
                            rkp1 = lam * (k + 1) * k
                            pkp1 = u_m[k + 1]
                            qkp1 = u_m[K_max + k + 1]
                            mkp1 = u_m[2 * K_max + k + 1]
                            vkp1 = u_m[3 * K_max + k + 1]
                            in_p = rkp1 * pkp1
                            in_q = rkp1 * qkp1 + 2.0 * lam * (n2_f * pkp1 - qkp1)
                            in_m = rkp1 * mkp1 + 2.0 * lam * nf_f * k * pkp1
                            in_v = rkp1 * vkp1 + 4.0 * lam * nf_f * k * mkp1 + 2.0 * lam * (n2_f * pkp1 + (k - 1) * qkp1)
                        end
                        du_m[k] = in_p - rk * u_m[k]
                        du_m[K_max + k] = in_q - rk * u_m[K_max + k]
                        du_m[2 * K_max + k] = in_m - rk * u_m[2 * K_max + k]
                        du_m[3 * K_max + k] = in_v - rk * u_m[3 * K_max + k]
                    end
                    return nothing
                end
                tail_idx = findall(t -> t >= s_sw - 1e-12, sgrid_f)
                if !isempty(tail_idx)
                    tail_ts = sgrid_f[tail_idx]
                    tail_alg = solver === nothing ? (stiff_fallback ? _choose_moment_solver(nothing, true, Float64) : Vern7()) : solver
                    sol_m = solve(ODEProblem(rhs_sk_sw!, u_m0, (s_sw, last(sgrid_f))), tail_alg;
                                  saveat = tail_ts, reltol = reltol, abstol = abstol)
                    SciMLBase.successful_retcode(sol_m) ||
                        error("exact_root_switch Sackin tail master solve failed with retcode $(sol_m.retcode)")
                    for (j_t, ti) in enumerate(tail_idx)
                        um = sol_m.u[j_t]
                        pk = max.(0.0, @view um[1:K_max])
                        spk = sum(pk); spk > 0.0 && (pk ./= spk)
                        qk = @view um[(K_max + 1):(2 * K_max)]
                        mk = @view um[(2 * K_max + 1):(3 * K_max)]
                        vk = @view um[(3 * K_max + 1):(4 * K_max)]
                        ma = sum(k * pk[k] for k in 1:K_max)
                        va = max(0.0, sum((k - ma)^2 * pk[k] for k in 1:K_max))
                        mq = sum(qk)
                        km = sum(mk)
                        kv = max(0.0, sum(vk) - km * km)
                        A_m[ti] = ma; Q_m[ti] = mq; K_m[ti] = km
                        vAA_raw[ti] = va; vKK_raw[ti] = kv
                        cAQ_v[ti] = sum(k * qk[k] for k in 1:K_max) - ma * mq
                        cAK_v[ti] = sum(k * mk[k] for k in 1:K_max) - ma * km
                    end
                end
            end
        end

        has_neg_sk = _mc_is_neg_rel(vAA_raw, A_m) || _mc_is_neg_rel(vKK_raw, K_m)
        return (
            closure = cmode,
            s = sgrid_f,
            A_mean = A_m,
            Q_mean = Q_m,
            K_mean = K_m,
            A_var = vAA_raw,
            cov_AQ = cAQ_v,
            cov_AK = cAK_v,
            K_var = vKK_raw,
            K_std = _mc_safe_sd.(vKK_raw, K_m),
            has_negative_variance = has_neg_sk,
        )
    elseif cmode === :NMC3
        u0 = zeros(T, 10)
        u0[1] = nf; u0[2] = nf

        function rhs_sk3!(du, u, _, s)
            lam = T(lambda_fn(s))
            mA, mQ, mK, vAA, cAQ, cAK, vKK, kAAA, kAAQ, kAAK = u
            AAm1 = mA * (mA - one(T)) + vAA
            J11 = -lam * (2 * mA - one(T))

            du[1] = -lam * AAm1
            du[2] = 2 * lam * (n2 - mQ)
            du[3] = 2 * lam * nf * (mA - one(T))

            du[4] = 2 * J11 * vAA - 2 * lam * kAAA + lam * AAm1
            du[5] = (J11 - 2 * lam) * cAQ - lam * kAAQ - 2 * lam * (n2 - mQ)
            du[6] = J11 * cAK - lam * kAAK + 2 * lam * nf * vAA - 2 * lam * nf * (mA - one(T))
            du[7] = 4 * lam * nf * cAK + 2 * lam * (n2 + (mA - 2 * one(T)) * mQ + cAQ)

            du[8] = lam * ((-6 * mA + 6 * one(T)) * kAAA - 6 * vAA * vAA + (6 * mA - 4 * one(T)) * vAA - mA * (mA - one(T)))
            du[9] = (2 * J11 - lam) * kAAQ - 4 * lam * vAA * cAQ +
                    (4 * lam + lam * (2 * mA - one(T))) * cAQ + 2 * lam * (n2 - mQ)
            du[10] = (2 * J11 + lam) * kAAK - 4 * lam * vAA * cAK +
                     2 * lam * nf * kAAA - 4 * lam * nf * vAA +
                     lam * (2 * mA - one(T)) * cAK + 2 * lam * nf * (mA - one(T))
            return nothing
        end

        prob = ODEProblem(rhs_sk3!, u0, (first(sgrid_f), last(sgrid_f)))
        sol = solve(prob, alg; saveat = sgrid_f, reltol = reltol, abstol = abstol)
        SciMLBase.successful_retcode(sol) ||
            error("solve_single_deme_sackin_moments ($cmode) ODE solve failed with retcode $(sol.retcode)")
        A_m = [u[1] for u in sol.u]
        K_m = [u[3] for u in sol.u]
        vAA_raw = [u[4] for u in sol.u]
        vKK_raw = [u[7] for u in sol.u]
        has_neg_sk = _mc_is_neg_rel(vAA_raw, A_m) || _mc_is_neg_rel(vKK_raw, K_m)
        return (
            closure = cmode,
            s = sgrid_f,
            A_mean = A_m,
            Q_mean = [u[2] for u in sol.u],
            K_mean = K_m,
            A_var = vAA_raw,
            cov_AQ = [u[5] for u in sol.u],
            cov_AK = [u[6] for u in sol.u],
            K_var = vKK_raw,
            K_std = _mc_safe_sd.(vKK_raw, K_m),
            has_negative_variance = has_neg_sk,
        )
    else
        throw(ArgumentError("Unsupported Sackin closure: $closure"))
    end
end

"""
    estimate_tmrca_from_moments(s, A_mean, A_var) -> (tmrca_mean, tmrca_var, tmrca_std, p_mrca)

Approximate the TMRCA CDF ``P(T_{\\text{MRCA}} \\le s) = P(A(s) = 1)`` from the
first two moments of ``Z(s) = A(s) - 1 \\in \\{0, 1, 2, \\dots\\}`` using a
moment-matched Negative-Binomial / zero-atom hurdle approximation.
"""
function estimate_tmrca_from_moments(s::AbstractVector{<:Real},
    A_mean::AbstractVector{<:Real}, A_var::AbstractVector{<:Real})
    nt = length(s)
    p1 = zeros(Float64, nt)
    for i in 1:nt
        mz = max(0.0, Float64(_primal_val(A_mean[i])) - 1.0)
        vz = max(0.0, Float64(_primal_val(A_var[i])))
        if mz <= 1e-12
            p1[i] = 1.0
        elseif vz > mz + 1e-10
            r = (mz * mz) / (vz - mz)
            p1[i] = (r / (r + mz))^r
        else
            p1[i] = exp(-mz)
        end
    end
    for i in 2:nt
        p1[i] = clamp(max(p1[i], p1[i - 1]), 0.0, 1.0)
    end
    S = 1.0 .- p1
    t_mean = 0.0
    t_m2 = 0.0
    for i in 1:(nt - 1)
        ds = Float64(s[i + 1] - s[i])
        t_mean += 0.5 * (S[i] + S[i + 1]) * ds
        t_m2 += 0.5 * (Float64(s[i]) * S[i] + Float64(s[i + 1]) * S[i + 1]) * ds * 2.0
    end
    t_var = max(0.0, t_m2 - t_mean^2)
    return (tmrca_mean = t_mean, tmrca_var = t_var, tmrca_std = sqrt(t_var), p_mrca = p1)
end

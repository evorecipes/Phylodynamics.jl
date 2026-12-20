# ==============================================================================
# infection_age_pde.jl
# Continuum McKendrick-von Foerster infection-age PDE / Volterra IDE solver
# using an exact-characteristic (CFL = 1) semi-Lagrangian cohort scheme with
# zero numerical diffusion for both forward epidemic dynamics and backward
# coalescent + tree-shape trajectories (A(s,a), L(s,a), X(s,a), C(s), K(s)).
# ==============================================================================

"""
    InfectionAgeKernel{FS, FB, PS}

Continuum infectious-period survival function `S_I(a) = P(T > a)` and relative
infectivity kernel `beta_rel(a)` (normalized so `∫_0^∞ beta_rel(a) S_I(a) da = mean_dur`).
Parametric on callable types `(FS, FB)` for type-stable, zero-dispatch grid evaluation.
When constructed from a [`PhaseTypeSpec`](@ref), stores `ph_spec` so uniform age grids
are evaluated via O(M m²) stepped matrix-vector products rather than O(M m³) repeated
matrix exponentials.
"""
struct InfectionAgeKernel{FS,FB,PS}
    name::String
    mean_dur::Float64
    cv2::Float64
    survival::FS
    beta_rel::FB
    a_max::Float64
    ph_spec::PS
end

function InfectionAgeKernel(name::String, mean_dur::Real, cv2::Real,
                            survival::FS, beta_rel::FB, a_max::Real;
                            ph_spec::PS = nothing) where {FS,FB,PS}
    return InfectionAgeKernel{FS,FB,PS}(name, Float64(_primal_val(mean_dur)), Float64(_primal_val(cv2)),
                                        survival, beta_rel, Float64(_primal_val(a_max)), ph_spec)
end

"""Fixed (Dirac delta) infectious period kernel (`CV^2 = 0`)."""
function kernel_fixed(mean_dur::Real; name::String = "Fixed(δ)")
    δ = Float64(_primal_val(mean_dur))
    return InfectionAgeKernel(name, δ, 0.0, a -> a < δ ? 1.0 : 0.0, _ -> 1.0, 1.25 * δ)
end

# Exact Dual-generic regularized upper incomplete gamma Q(k, z) = Γ(k, z) / Γ(k)
# Uses SpecialFunctions.gamma_inc for primal evaluation, exact closed-form ∂Q/∂z,
# and 4th-order Richardson central difference for ∂Q/∂k (machine precision across all k, z > 0).
function _gamma_upper_reg(k::Real, z::Real)
    T = promote_type(Float64, typeof(k), typeof(z))
    kp = Float64(_primal_val(k))
    zp = Float64(_primal_val(z))
    zp <= 0.0 && return one(T)
    q0 = Distributions.SpecialFunctions.gamma_inc(kp, zp)[2]
    T === Float64 && return q0
    # Exact ∂Q/∂z = -z^(k-1) exp(-z) / Γ(k)
    log_pdf = (kp - 1.0) * log(zp) - zp - Distributions.SpecialFunctions.loggamma(kp)
    dq_dz = log_pdf < -740.0 ? 0.0 : -exp(log_pdf)
    # 4th-order central Richardson difference for ∂Q/∂k (C^∞ in k > 0)
    hk = min(1e-4 * max(1.0, kp), 0.2 * kp)
    dq_dk = if kp > 2.5 * hk
        q_p1 = Distributions.SpecialFunctions.gamma_inc(kp + hk, zp)[2]
        q_m1 = Distributions.SpecialFunctions.gamma_inc(kp - hk, zp)[2]
        q_p2 = Distributions.SpecialFunctions.gamma_inc(kp + 2.0 * hk, zp)[2]
        q_m2 = Distributions.SpecialFunctions.gamma_inc(kp - 2.0 * hk, zp)[2]
        (-q_p2 + 8.0 * q_p1 - 8.0 * q_m1 + q_m2) / (12.0 * hk)
    else
        q_p1 = Distributions.SpecialFunctions.gamma_inc(kp + hk, zp)[2]
        q_m1 = Distributions.SpecialFunctions.gamma_inc(kp - hk, zp)[2]
        (q_p1 - q_m1) / (2.0 * hk)
    end
    kT = T(k)
    zT = T(z)
    return T(q0) + T(dq_dk) * (kT - T(kp)) + T(dq_dz) * (zT - T(zp))
end

"""Gamma infectious period kernel with mean `mean_dur > 0` and squared CV `cv2 > 0` (`ForwardDiff`-compatible)."""
function kernel_gamma(mean_dur::Real, cv2::Real; name::String = "Gamma(cv2=$(round(Float64(_primal_val(cv2)), digits=3)))")
    μ_v = Float64(_primal_val(mean_dur))
    c2_v = Float64(_primal_val(cv2))
    (isfinite(μ_v) && μ_v > 0.0) || throw(ArgumentError("mean_dur must be finite and > 0 (got $mean_dur)"))
    (isfinite(c2_v) && c2_v > 0.0) || throw(ArgumentError("cv2 must be finite and > 0 (got $cv2)"))
    T = promote_type(Float64, typeof(mean_dur), typeof(cv2))
    k = one(T) / T(cv2)
    θ = T(mean_dur) / k
    d_primal = Gamma(1.0 / c2_v, μ_v * c2_v)
    a_max = max(5.0 * μ_v, quantile(d_primal, 0.99995))
    surv_fn = function (a::Real)
        S = promote_type(T, typeof(a))
        _primal_val(a) <= 0.0 && return one(S)
        return _gamma_upper_reg(S(k), S(a) / S(θ))
    end
    return InfectionAgeKernel(name, μ_v, c2_v, surv_fn, _ -> one(T), a_max)
end

"""Weibull infectious period kernel with mean `mean_dur > 0` and squared CV `cv2 > 0` (`ForwardDiff`-compatible)."""
function kernel_weibull(mean_dur::Real, cv2::Real; name::String = "Weibull(cv2=$(round(Float64(_primal_val(cv2)), digits=3)))")
    μ_v = Float64(_primal_val(mean_dur))
    c2_v = Float64(_primal_val(cv2))
    (isfinite(μ_v) && μ_v > 0.0) || throw(ArgumentError("mean_dur must be finite and > 0 (got $mean_dur)"))
    (isfinite(c2_v) && c2_v > 0.0) || throw(ArgumentError("cv2 must be finite and > 0 (got $cv2)"))
    T = promote_type(Float64, typeof(mean_dur), typeof(cv2))
    target_v = c2_v + 1.0
    f(κ) = exp(Distributions.SpecialFunctions.loggamma(1.0 + 2.0 / κ) -
               2.0 * Distributions.SpecialFunctions.loggamma(1.0 + 1.0 / κ)) - target_v
    lo, hi = 0.25, 40.0
    while f(lo) < 0.0 && lo > 0.04; lo *= 0.5; end
    while f(hi) > 0.0 && hi < 1e4; hi *= 2.0; end
    (isfinite(f(lo)) && isfinite(f(hi)) && f(lo) >= 0.0 && f(hi) <= 0.0) ||
        throw(ArgumentError("cv2=$cv2 is outside the numerically representable Weibull shape bracket [$lo, $hi]"))
    for _ in 1:90
        mid = 0.5 * (lo + hi)
        if f(mid) > 0.0; lo = mid; else; hi = mid; end
    end
    κ_v = 0.5 * (lo + hi)
    # Implicit differentiation for κ(cv2) when cv2 is Dual via one Newton step
    κ = if T === Float64
        κ_v
    else
        g_fun(kv) = exp(Distributions.SpecialFunctions.loggamma(1.0 + 2.0 / kv) -
                        2.0 * Distributions.SpecialFunctions.loggamma(1.0 + 1.0 / kv)) - 1.0
        dg_dk = ForwardDiff.derivative(g_fun, κ_v)
        T(κ_v) + (T(cv2) - T(c2_v)) / T(dg_dk)
    end
    λ = T(mean_dur) / Distributions.SpecialFunctions.gamma(one(T) + one(T) / κ)
    d_primal = Weibull(κ_v, μ_v / Distributions.SpecialFunctions.gamma(1.0 + 1.0 / κ_v))
    a_max = max(5.0 * μ_v, quantile(d_primal, 0.99995))
    surv_fn = a -> _primal_val(a) <= 0.0 ? one(T) : exp(-(T(a) / λ)^κ)
    return InfectionAgeKernel(name, μ_v, c2_v, surv_fn, _ -> one(T), a_max)
end

"""Log-normal infectious period kernel with mean `mean_dur > 0` and squared CV `cv2 > 0` (`ForwardDiff`-compatible)."""
function kernel_lognormal(mean_dur::Real, cv2::Real; name::String = "LogNormal(cv2=$(round(Float64(_primal_val(cv2)), digits=3)))")
    μ_v = Float64(_primal_val(mean_dur))
    c2_v = Float64(_primal_val(cv2))
    (isfinite(μ_v) && μ_v > 0.0) || throw(ArgumentError("mean_dur must be finite and > 0 (got $mean_dur)"))
    (isfinite(c2_v) && c2_v > 0.0) || throw(ArgumentError("cv2 must be finite and > 0 (got $cv2)"))
    T = promote_type(Float64, typeof(mean_dur), typeof(cv2))
    σ2 = log(one(T) + T(cv2))
    σ = sqrt(σ2)
    m_ln = log(T(mean_dur)) - T(0.5) * σ2
    d_primal = LogNormal(log(μ_v) - 0.5 * log(1.0 + c2_v), sqrt(log(1.0 + c2_v)))
    a_max = max(6.0 * μ_v, quantile(d_primal, 0.99995))
    inv_s2 = one(T) / (T(sqrt(2.0)) * σ)
    surv_fn = a -> _primal_val(a) <= 0.0 ? one(T) : T(0.5) * Distributions.SpecialFunctions.erfc((log(T(a)) - m_ln) * inv_s2)
    return InfectionAgeKernel(name, μ_v, c2_v, surv_fn, _ -> one(T), a_max)
end

"""
    kernel_from_phasetype(spec::PhaseTypeSpec; a_max_mult=10.0) -> InfectionAgeKernel

Convert a [`PhaseTypeSpec`](@ref) into an [`InfectionAgeKernel`](@ref). Stores `spec`
so uniform age grids in [`solve_infection_age_pde`](@ref) and [`euler_lotka_beta0`](@ref)
use O(M m²) stepped `exp(A * da)` matrix-vector recursion instead of O(M m³) repeated
matrix exponentials.

Note: when `spec.beta_rel` varies across stages, collapsing to the population-average
`beta_eff(a)` preserves forward epidemic dynamics exactly, while backward in time
ancestral lineages are enriched in higher-infectivity stages at a given infection age;
this reduction is exact backward in time only when infectivity is a deterministic
function of infection age (e.g., constant `beta_rel` or deterministic age-structured profiles).
"""
function kernel_from_phasetype(spec::PhaseTypeSpec{T}; a_max_mult::Real = 10.0) where {T<:Real}
    spec_p = PhaseTypeSpec(spec.name, Float64.(_primal_val.(spec.alpha)),
                           Float64.(_primal_val.(spec.A));
                           beta_rel = Float64.(_primal_val.(spec.beta_rel)))
    mom_p = ph_moments(spec_p)
    function beta_eff(a::Real)
        S = promote_type(T, typeof(a), Float64)
        M = S.(spec.A) .* S(a)
        E = S === Float64 ? exp(M) : _mat_exp_generic(M)
        v = vec(transpose(S.(spec.alpha)) * E)
        s = sum(v)
        return _primal_val(s) > 1e-15 ? dot(v, S.(spec.beta_rel)) / s : one(S)
    end
    a_max = a_max_mult * mom_p.mean * (1.0 + sqrt(mom_p.cv2))
    return InfectionAgeKernel(spec.name * "_PDE", mom_p.mean, mom_p.cv2,
                              a -> ph_survival(spec, a), beta_eff, a_max;
                              ph_spec = spec)
end

# Evaluate (S_surv, beta_rel) at uniform midpoints a_k = (k - 0.5) * da, k = 1..M.
# Uses O(M m^2) stepped matrix-vector recursion when kernel wraps a PhaseTypeSpec.
function _eval_kernel_uniform_grid(kernel::InfectionAgeKernel{FS,FB,Nothing}, M::Int, da::Float64) where {FS,FB}
    s1 = kernel.survival(0.5 * da)
    b1 = kernel.beta_rel(0.5 * da)
    T = promote_type(Float64, typeof(s1), typeof(b1))
    S_surv = Vector{T}(undef, M)
    b_rel = Vector{T}(undef, M)
    S_surv[1] = T(s1)
    b_rel[1] = T(b1)
    @inbounds for k in 2:M
        a = (k - 0.5) * da
        S_surv[k] = T(kernel.survival(a))
        b_rel[k] = T(kernel.beta_rel(a))
    end
    return S_surv, b_rel
end

function _eval_kernel_uniform_grid(kernel::InfectionAgeKernel{FS,FB,PhaseTypeSpec{T}}, M::Int, da::Float64) where {FS,FB,T<:Real}
    spec = kernel.ph_spec
    m = nstages(spec)
    S = promote_type(Float64, T)
    AT = Matrix{S}(transpose(S.(spec.A)))
    E_half = S === Float64 ? exp(AT .* (0.5 * da)) : _mat_exp_generic(AT .* S(0.5 * da))
    E_step = S === Float64 ? exp(AT .* da) : _mat_exp_generic(AT .* S(da))
    v = E_half * S.(spec.alpha)
    v_tmp = Vector{S}(undef, m)
    br = S.(spec.beta_rel)
    S_surv = Vector{S}(undef, M)
    b_rel = Vector{S}(undef, M)
    @inbounds for k in 1:M
        s = zero(S)
        bdot = zero(S)
        for j in 1:m
            vj = v[j]
            s += vj
            bdot += vj * br[j]
        end
        S_surv[k] = _primal_val(s) > 0.0 ? s : zero(S)
        b_rel[k] = _primal_val(s) > 1e-15 ? (bdot / s) : one(S)
        if k < M
            mul!(v_tmp, E_step, v)
            v, v_tmp = v_tmp, v
        end
    end
    return S_surv, b_rel
end

"""
    euler_lotka_beta0(kernel::InfectionAgeKernel, r_target::Real; mu=0.0, S0_frac=1.0, da=0.005)

Compute `beta0` matching growth rate `r_target` via midpoint quadrature of the continuum
Euler–Lotka equation `1 = S0_frac * beta0 * ∫_0^∞ beta_rel(a) S_I(a) exp(-(r + mu) a) da`.
"""
function euler_lotka_beta0(kernel::InfectionAgeKernel, r_target::Real;
                           mu::Real = 0.0, S0_frac::Real = 1.0, da::Real = 0.005)
    da_f = Float64(da)
    M = max(10, ceil(Int, kernel.a_max / da_f))
    S_surv, b_rel = _eval_kernel_uniform_grid(kernel, M, da_f)
    T = promote_type(Float64, eltype(S_surv), eltype(b_rel), typeof(r_target), typeof(mu), typeof(S0_frac))
    decay = T(r_target) + T(mu)
    integral = zero(T)
    @inbounds for k in 1:M
        a = T((k - 0.5) * da_f)
        integral += T(b_rel[k]) * T(S_surv[k]) * exp(-decay * a) * T(da_f)
    end
    return one(T) / (T(S0_frac) * integral)
end

"""
    solve_infection_age_tfgy(kernel::InfectionAgeKernel, beta0::Real, N_pop::Real,
                             I0::Real, tspan::Tuple{<:Real, <:Real};
                             h = 0.02, n_age_bins = 1, res = 200,
                             mu_nat = 0.0, Lambda_dem = 0.0, sis = false,
                             seasonal_amp = 0.0, seasonal_omega = 2π / 365.0,
                             seed_mode = :equilibrium) -> TFGY{T}

`ForwardDiff.Dual`-generic CFL=1 semi-Lagrangian continuum McKendrick–von Foerster
infection-age PDE solver returning a [`TFGY`](@ref) demographic trajectory for direct
use inside structured coalescent likelihoods (`colik`, `InfectionAgeCoalescentPrior`)
with exact parameter AD w.r.t. `(beta0, N_pop, I0, mean_dur, cv2, mu_nat, seasonal_amp)`.

- `n_age_bins == 1` (default): 1-deme total incidence `F[1,1](t)` and prevalence `Y[1](t)`.
- `n_age_bins >= 2`: aggregates the `M` fine infection-age cohorts into `n_age_bins`
  age-structured demes `A1..A_K` with transmission `F[k, 1](t)` (from age bin `k` into
  newly infected bin `1`) and aging flux `G[k, k+1](t)` between adjacent bins.
"""
function solve_infection_age_tfgy(
    kernel::InfectionAgeKernel,
    beta0::Real,
    N_pop::Real,
    I0::Real,
    tspan::Tuple{<:Real, <:Real};
    h::Real = 0.02,
    n_age_bins::Int = 1,
    res::Int = 200,
    mu_nat::Real = 0.0,
    Lambda_dem::Real = 0.0,
    sis::Bool = false,
    seasonal_amp::Real = 0.0,
    seasonal_omega::Real = 2π / 365.0,
    seed_mode::Symbol = :equilibrium
)
    seed_mode in (:equilibrium, :first_cohort) ||
        throw(ArgumentError("seed_mode must be :equilibrium or :first_cohort, got :$seed_mode"))
    n_age_bins >= 1 || throw(ArgumentError("n_age_bins must be >= 1, got $n_age_bins"))
    t0_f = Float64(_primal_val(tspan[1]))
    t1_f = Float64(_primal_val(tspan[2]))
    t1_f > t0_f || throw(ArgumentError("tspan must satisfy t1 > t0, got $tspan"))
    dt = Float64(h)
    nt = max(1, round(Int, (t1_f - t0_f) / dt))
    dt_eff = (t1_f - t0_f) / nt
    M = max(max(10, n_age_bins), ceil(Int, kernel.a_max / dt_eff))

    S_surv, b_rel = _eval_kernel_uniform_grid(kernel, M, dt_eff)
    T = promote_type(
        Float64, eltype(S_surv), eltype(b_rel),
        typeof(beta0), typeof(N_pop), typeof(I0),
        typeof(mu_nat), typeof(Lambda_dem), typeof(seasonal_amp)
    )
    dtT = T(dt_eff)
    beta0T = T(beta0); NpopT = T(N_pop); I0T = T(I0)
    muT = T(mu_nat); LamT = T(Lambda_dem); sampT = T(seasonal_amp)
    β_vec = T[beta0T * T(b_rel[k]) for k in 1:M]
    S_vec = T[T(S_surv[k]) for k in 1:M]

    surv_step = zeros(T, M)
    rec_frac = zeros(T, M)
    surv_step[1] = S_vec[1] * exp(-muT * T(0.5) * dtT)
    rec1_raw = one(T) - S_vec[1]
    rec_frac[1] = (_primal_val(rec1_raw) > 0.0 ? rec1_raw : zero(T)) * exp(-muT * T(0.25) * dtT)
    @inbounds for k in 2:M
        s_prev = S_vec[k - 1]
        cond_dis = if _primal_val(s_prev) > 1e-15
            r = S_vec[k] / s_prev
            rv = _primal_val(r)
            rv <= 0.0 ? zero(T) : (rv >= 1.0 ? one(T) : r)
        else
            zero(T)
        end
        surv_step[k] = cond_dis * exp(-muT * dtT)
        rec_frac[k] = (one(T) - cond_dis) * exp(-T(0.5) * muT * dtT)
    end

    I_hist = zeros(T, M, nt + 1)
    S_hist = zeros(T, nt + 1)
    inc_hist = zeros(T, nt + 1)
    if seed_mode === :equilibrium
        w = T[S_vec[k] * exp(-muT * T((k - 0.5) * dt_eff)) for k in 1:M]
        sw = sum(w)
        _primal_val(sw) > 0.0 ||
            throw(ArgumentError("Equilibrium seeding weights sum to zero; check kernel survival or mu_nat"))
        for k in 1:M; I_hist[k, 1] = I0T * (w[k] / sw); end
    else
        I_hist[1, 1] = I0T
    end
    S_hist[1] = NpopT - sum(view(I_hist, :, 1))

    for n in 1:nt
        t_mid = t0_f + (n - 0.5) * dt_eff
        fm = (_primal_val(sampT) == 0.0 && sampT == zero(T)) ? one(T) : (one(T) + sampT * T(sin(seasonal_omega * t_mid)))
        I_cur = view(I_hist, :, n)
        foi_cur = zero(T)
        @inbounds for k in 1:M; foi_cur += β_vec[k] * I_cur[k]; end
        S_cur = S_hist[n]
        inc_cur = (S_cur / NpopT) * fm * foi_cur

        rec_cur = zero(T)
        @inbounds for k in 1:(M - 1)
            rec_cur += I_cur[k] * rec_frac[k + 1]
        end
        rec_cur += I_cur[M] * exp(-T(0.5) * muT * dtT)

        S_pred_raw = S_cur + T(0.5) * dtT * (LamT - inc_cur - muT * S_cur) +
                     (sis ? T(0.5) * (rec_cur + inc_cur * dtT * rec_frac[1]) : zero(T))
        S_pred = _primal_val(S_pred_raw) > 0.0 ? S_pred_raw : zero(T)
        foi_next = surv_step[1] * (inc_cur * dtT) * β_vec[1]
        @inbounds for k in 2:M
            foi_next += surv_step[k] * I_cur[k - 1] * β_vec[k]
        end
        inc_mid = (S_pred / NpopT) * fm * T(0.5) * (foi_cur + foi_next)
        inc_hist[n] = inc_mid

        I_hist[1, n + 1] = inc_mid * dtT * surv_step[1]
        @inbounds for k in 2:M
            I_hist[k, n + 1] = I_cur[k - 1] * surv_step[k]
        end
        S_next_raw = S_cur + dtT * (LamT - inc_mid - muT * S_pred) +
                     (sis ? (rec_cur + inc_mid * dtT * rec_frac[1]) : zero(T))
        S_hist[n + 1] = _primal_val(S_next_raw) > 0.0 ? S_next_raw : zero(T)
    end
    fm_end = (_primal_val(sampT) == 0.0 && sampT == zero(T)) ? one(T) : (one(T) + sampT * T(sin(seasonal_omega * t1_f)))
    foi_end = zero(T)
    @inbounds for k in 1:M; foi_end += β_vec[k] * I_hist[k, nt + 1]; end
    inc_hist[nt + 1] = (S_hist[nt + 1] / NpopT) * fm_end * foi_end

    # Subsample onto reverse-time TFGY grid of length <= res
    n_out = min(nt + 1, max(2, res))
    sample_idx = unique!(round.(Int, range(1, nt + 1; length = n_out)))
    n_pts = length(sample_idx)
    K = n_age_bins
    # Partition 1:M into K contiguous age bins
    bin_ends = [clamp(round(Int, b * M / K), b, M) for b in 1:K]
    bin_ends[end] = M
    bin_starts = [b == 1 ? 1 : (bin_ends[b - 1] + 1) for b in 1:K]

    times_rev = Vector{Float64}(undef, n_pts)
    Fs = Vector{Matrix{T}}(undef, n_pts)
    Gs = Vector{Matrix{T}}(undef, n_pts)
    Ys = Vector{Vector{T}}(undef, n_pts)
    deaths = Vector{Vector{T}}(undef, n_pts)
    inv_dt = one(T) / dtT

    for (oi, gi) in enumerate(reverse(sample_idx))
        t_val = t0_f + (gi - 1) * dt_eff
        times_rev[oi] = t_val
        fm_g = (_primal_val(sampT) == 0.0 && sampT == zero(T)) ? one(T) : (one(T) + sampT * T(sin(seasonal_omega * t_val)))
        S_frac = S_hist[gi] / NpopT
        F = zeros(T, K, K)
        G = zeros(T, K, K)
        Y = zeros(T, K)
        D = zeros(T, K)
        @inbounds for b in 1:K
            yb = zero(T)
            fb = zero(T)
            db = zero(T)
            for k in bin_starts[b]:bin_ends[b]
                ik = I_hist[k, gi]
                yb += ik
                fb += β_vec[k] * ik
                # Cohort-consistent total removal flux (disease recovery + natural mortality)
                db += (k < M ? ik * (one(T) - surv_step[k + 1]) : ik) * inv_dt
            end
            Y[b] = _primal_val(yb) > 0.0 ? yb : zero(T)
            F[b, 1] = S_frac * fm_g * fb
            D[b] = db
            if b < K
                # Aging flux crossing upper boundary of bin b into bin b+1
                k_edge = bin_ends[b]
                G[b, b + 1] = I_hist[k_edge, gi] * surv_step[min(M, k_edge + 1)] * inv_dt
            end
        end
        Fs[oi] = F
        Gs[oi] = G
        Ys[oi] = Y
        deaths[oi] = D
    end

    dnames = K == 1 ? ["I"] : String["Age$b" for b in 1:K]
    return TFGY{T}(times_rev, Fs, Gs, Ys, deaths, dnames)
end

"""
    solve_infection_age_pde(kernel::InfectionAgeKernel, beta0::Real, N_pop::Real,
                            I0::Real, T_sample::Real, n_samples::Real;
                            h=0.02, mu_nat=0.0, Lambda_dem=0.0,
                            sis=false, seasonal_amp=0.0,
                            seasonal_omega=2π/365.0, seed_mode=:equilibrium)

Solve the continuum Kermack–McKendrick forward infection-age PDE and coupled backward
coalescent + tree-shape PDE `(A(s,a), L(s,a), X(s,a), C(s), K(s))` on an exact-characteristic
`CFL = 1` grid (`dt = da = h`, zero artificial numerical diffusion).
"""
function solve_infection_age_pde(kernel::InfectionAgeKernel, beta0::Real, N_pop::Real,
                                 I0::Real, T_sample::Real, n_samples::Real;
                                 h::Real = 0.02, mu_nat::Real = 0.0, Lambda_dem::Real = 0.0,
                                 sis::Bool = false, seasonal_amp::Real = 0.0,
                                 seasonal_omega::Real = 2π / 365.0,
                                 seed_mode::Symbol = :equilibrium)
    seed_mode in (:equilibrium, :first_cohort) ||
        throw(ArgumentError("seed_mode must be :equilibrium or :first_cohort, got :$seed_mode"))
    dt = Float64(h)
    (isfinite(dt) && dt > 0.0) || throw(ArgumentError("h must be finite and > 0 (got $h)"))
    (isfinite(Float64(T_sample)) && Float64(T_sample) > 0.0) ||
        throw(ArgumentError("T_sample must be finite and > 0 (got $T_sample)"))
    (isfinite(Float64(N_pop)) && Float64(N_pop) > 0.0) || throw(ArgumentError("N_pop must be > 0"))
    (isfinite(Float64(I0)) && Float64(I0) > 0.0) || throw(ArgumentError("I0 must be > 0"))
    (isfinite(Float64(n_samples)) && Float64(n_samples) > 1.0) ||
        throw(ArgumentError("n_samples must be > 1 (got $n_samples)"))
    nt = round(Int, Float64(T_sample) / dt)
    nt >= 1 || throw(ArgumentError("T_sample / h must round to at least 1 time step (got T_sample=$T_sample, h=$h)"))
    T_eff = nt * dt
    M = max(10, ceil(Int, kernel.a_max / dt))

    a_mid = [(k - 0.5) * dt for k in 1:M]
    S_surv, b_rel = _eval_kernel_uniform_grid(kernel, M, dt)
    β_vec = Float64(beta0) .* b_rel

    # Exact cohort survival factor from a_{k-1} to a_k, separating disease recovery from natural death
    surv_step = zeros(Float64, M)
    rec_frac = zeros(Float64, M)
    surv_step[1] = S_surv[1] * exp(-mu_nat * 0.5 * dt)
    rec_frac[1] = max(0.0, 1.0 - S_surv[1]) * exp(-mu_nat * 0.25 * dt)
    @inbounds for k in 2:M
        s_prev = S_surv[k - 1]
        cond_dis = s_prev > 1e-15 ? clamp(S_surv[k] / s_prev, 0.0, 1.0) : 0.0
        surv_step[k] = cond_dis * exp(-mu_nat * dt)
        rec_frac[k] = (1.0 - cond_dis) * exp(-0.5 * mu_nat * dt)
    end

    I_hist = zeros(Float64, M, nt + 1)
    S_hist = zeros(Float64, nt + 1)
    inc_hist = zeros(Float64, nt + 1)

    if seed_mode === :equilibrium
        w = [S_surv[k] * exp(-mu_nat * a_mid[k]) for k in 1:M]
        w ./= sum(w)
        I_hist[:, 1] .= Float64(I0) .* w
    else
        I_hist[1, 1] = Float64(I0)
    end
    S_hist[1] = Float64(N_pop) - sum(view(I_hist, :, 1))

    # Forward integration (CFL = 1 exact characteristics + Heun midpoint on S & incidence)
    for n in 1:nt
        t_cur = (n - 1) * dt
        t_mid = t_cur + 0.5 * dt
        fm = iszero(seasonal_amp) ? 1.0 : (1.0 + seasonal_amp * sin(seasonal_omega * t_mid))

        I_cur = view(I_hist, :, n)
        foi_cur = dot(β_vec, I_cur)
        S_cur = S_hist[n]
        inc_cur = (S_cur / N_pop) * fm * foi_cur

        rec_cur = 0.0
        @inbounds for k in 1:(M - 1)
            rec_cur += I_cur[k] * rec_frac[k + 1]
        end
        rec_cur += I_cur[M] * exp(-0.5 * mu_nat * dt)

        S_pred = max(0.0, S_cur + 0.5 * dt * (Lambda_dem - inc_cur - mu_nat * S_cur) +
                     (sis ? 0.5 * (rec_cur + inc_cur * dt * rec_frac[1]) : 0.0))
        foi_next = surv_step[1] * (inc_cur * dt) * β_vec[1]
        @inbounds for k in 2:M
            foi_next += surv_step[k] * I_cur[k - 1] * β_vec[k]
        end
        inc_mid = (S_pred / N_pop) * fm * 0.5 * (foi_cur + foi_next)
        inc_hist[n] = inc_mid

        I_hist[1, n + 1] = inc_mid * dt * surv_step[1]
        @inbounds for k in 2:M
            I_hist[k, n + 1] = I_cur[k - 1] * surv_step[k]
        end
        S_hist[n + 1] = max(0.0, S_cur + dt * (Lambda_dem - inc_mid - mu_nat * S_pred) +
                            (sis ? (rec_cur + inc_mid * dt * rec_frac[1]) : 0.0))
    end
    inc_hist[nt + 1] = (S_hist[nt + 1] / N_pop) *
        (iszero(seasonal_amp) ? 1.0 : (1.0 + seasonal_amp * sin(seasonal_omega * T_eff))) *
        dot(β_vec, view(I_hist, :, nt + 1))

    # Backward integration for A(s, a), L(s, a), X(s, a), C(s), K(s)
    I_end = view(I_hist, :, nt + 1)
    I_end_tot = sum(I_end)
    (isfinite(I_end_tot) && I_end_tot > 1e-12) ||
        error("Epidemic prevalence at T_sample=$T_sample is non-positive (I_end_tot=$I_end_tot); cannot initialize backward coalescent PDE")
    n_samp = Float64(n_samples)
    n_samp <= I_end_tot + 1e-9 ||
        throw(ArgumentError("n_samples ($n_samples) exceeds infected prevalence at T_sample ($(round(I_end_tot, digits=4)))"))

    A_cur = n_samp .* (I_end ./ I_end_tot)
    L_cur = copy(A_cur)
    X_cur = copy(A_cur)
    C_cum = 0.0
    K_cum = 0.0

    s_vec = Float64[0.0]
    A_tot_vec = Float64[sum(A_cur)]
    L_tot_vec = Float64[sum(L_cur)]
    C_vec = Float64[0.0]
    K_vec = Float64[0.0]
    nu_eff_vec = Float64[]
    inc_bwd = Float64[inc_hist[nt + 1]]
    prev_bwd = Float64[I_end_tot]

    A_next = zeros(Float64, M)
    L_next = zeros(Float64, M)
    X_next = zeros(Float64, M)
    q = zeros(Float64, M)

    reached_mrca = false
    early_foi_break = false
    for step in 1:nt
        idx_prev = nt + 1 - step
        I_prev = view(I_hist, :, idx_prev)

        foi_tot = 0.0
        @inbounds for j in 1:M
            val = β_vec[j] * I_prev[j]
            q[j] = val
            foi_tot += val
        end
        if foi_tot <= 1e-18
            early_foi_break = true
            @warn "Backward infection-age PDE stopped early because total FOI <= 1e-18" step s=(step * dt)
            break
        end
        inv_foi = 1.0 / foi_tot
        @inbounds for j in 1:M
            q[j] *= inv_foi
        end

        a_birth = A_cur[1]
        l_birth = L_cur[1]
        x_birth = X_cur[1]
        xbar_birth = a_birth > 1e-15 ? (x_birth / a_birth) : 0.0

        @inbounds for k in 2:M
            A_next[k - 1] = A_cur[k]
            L_next[k - 1] = L_cur[k]
            X_next[k - 1] = X_cur[k]
        end
        A_next[M] = 0.0
        L_next[M] = 0.0
        X_next[M] = 0.0

        d_coal = 0.0
        d_cherry = 0.0
        d_sackin = 0.0
        @inbounds for j in 1:M
            qj = q[j]
            qj <= 0.0 && continue
            Ij = I_prev[j]
            Aj = A_next[j]
            Lj = L_next[j]
            Xj = X_next[j]
            pj = Ij > 1e-15 ? min(1.0, Aj / Ij) : 0.0
            plj = Ij > 1e-15 ? min(1.0, Lj / Ij) : 0.0
            xbar_j = Aj > 1e-15 ? (Xj / Aj) : 0.0

            coal_j = a_birth * qj * pj
            d_coal += coal_j
            d_cherry += l_birth * qj * plj
            d_sackin += coal_j * (xbar_birth + xbar_j)

            A_next[j] += a_birth * qj * (1.0 - pj)
            L_next[j] = max(0.0, Lj - a_birth * qj * plj) + l_birth * qj * (1.0 - pj)
            X_next[j] += x_birth * qj
        end

        A_before = sum(A_cur)
        coal_rate_step = d_coal / dt
        push!(nu_eff_vec, coal_rate_step > 1e-15 ? (A_before^2) / (2.0 * coal_rate_step) : NaN)

        A_after = sum(A_next)
        if A_after <= 1.0
            frac = A_before > 1.0 ? clamp((A_before - 1.0) / max(1e-15, A_before - A_after), 0.0, 1.0) : 0.0
            C_cum += frac * d_cherry
            K_cum += frac * d_sackin
            push!(s_vec, (step - 1 + frac) * dt)
            push!(A_tot_vec, 1.0)
            push!(L_tot_vec, (1.0 - frac) * sum(L_cur) + frac * sum(L_next))
            push!(C_vec, C_cum)
            push!(K_vec, K_cum)
            push!(inc_bwd, inc_hist[idx_prev])
            push!(prev_bwd, sum(I_prev))
            reached_mrca = true
            break
        end

        C_cum += d_cherry
        K_cum += d_sackin
        # Swap buffers in O(1) without copying
        A_cur, A_next = A_next, A_cur
        L_cur, L_next = L_next, L_cur
        X_cur, X_next = X_next, X_cur

        push!(s_vec, step * dt)
        push!(A_tot_vec, A_after)
        push!(L_tot_vec, sum(L_cur))
        push!(C_vec, C_cum)
        push!(K_vec, K_cum)
        push!(inc_bwd, inc_hist[idx_prev])
        push!(prev_bwd, sum(I_prev))
    end
    push!(nu_eff_vec, isempty(nu_eff_vec) ? NaN : last(nu_eff_vec))

    E_yule_sackin = 2.0 * n_samp * sum(1.0 / j for j in 2:round(Int, n_samp))
    K_ode_null = 2.0 * n_samp * log(n_samp)

    mean_tip_len = 0.0
    for i in 1:(length(s_vec) - 1)
        mean_tip_len += 0.5 * (L_tot_vec[i] + L_tot_vec[i + 1]) * (s_vec[i + 1] - s_vec[i])
    end
    mean_tip_len /= n_samp

    return (
        s = s_vec,
        t_fwd = T_eff .- s_vec,
        A = A_tot_vec,
        L = L_tot_vec,
        P_unclustered = L_tot_vec ./ n_samp,
        C_traj = C_vec,
        K_traj = K_vec,
        nu_eff = nu_eff_vec,
        incidence = inc_bwd,
        prevalence = prev_bwd,
        tmrca = last(s_vec),
        reached_mrca = reached_mrca,
        early_foi_break = early_foi_break,
        cherries = C_cum,
        cherries_norm = (C_cum - n_samp / 3.0) / (n_samp / 3.0),
        sackin = K_cum,
        sackin_norm_yule = (K_cum - E_yule_sackin) / E_yule_sackin,
        sackin_norm_ode = (K_cum - K_ode_null) / K_ode_null,
        mean_tip_length = mean_tip_len,
    )
end

# ==============================================================================
# glct.jl
# Generalized Linear Chain Trick (GLCT; Hurtado & Kirosingh 2019) phase-type
# dwell-time constructors, exact moments & Euler-Lotka matching, Catalyst.jl
# ReactionSystem builders, and ForwardDiff-compatible TFGY integration.
# ==============================================================================

"""
    PhaseTypeSpec

Continuous phase-type dwell-time specification `PH(alpha, A)` with optional
stage-specific relative infectivity profile `beta_rel`.

- `alpha`: entry probability vector (`sum(alpha) == 1`, `alpha >= 0`).
- `A`: `m × m` transient CTMC sub-generator matrix (`A[i,i] < 0`, `A[i,j] >= 0` for `i != j`).
- `b`: exit (recovery) rate vector `-A * ones(m)`.
- `beta_rel`: relative infectivity per stage, normalized so `sum(beta_rel .* e) == mean_dur`
  where `e = (-A') \\ alpha` is the vector of expected dwell times per stage.
"""
struct PhaseTypeSpec{T<:Real}
    name::String
    alpha::Vector{T}
    A::Matrix{T}
    b::Vector{T}
    beta_rel::Vector{T}
end

function PhaseTypeSpec(name::String, alpha::AbstractVector{<:Real},
                       A::AbstractMatrix{<:Real};
                       beta_rel::Union{Nothing,AbstractVector{<:Real}} = nothing)
    m = length(alpha)
    m >= 1 || throw(ArgumentError("alpha must be non-empty"))
    size(A) == (m, m) || throw(ArgumentError("A must be m × m matching length(alpha)"))
    T = promote_type(Float64, eltype(alpha), eltype(A),
                     beta_rel === nothing ? Float64 : eltype(beta_rel))
    α = Vector{T}(alpha)
    all(x -> isfinite(_primal_val(x)) && _primal_val(x) >= -1e-12, α) ||
        throw(ArgumentError("alpha entries must be finite and nonnegative"))
    s_α = sum(α)
    _primal_val(s_α) > 0 || throw(ArgumentError("alpha must have positive sum"))
    α ./= s_α
    Amat = Matrix{T}(A)
    all(x -> isfinite(_primal_val(x)), Amat) || throw(ArgumentError("sub-generator A entries must be finite"))
    for i in 1:m
        _primal_val(Amat[i, i]) < 0.0 || throw(ArgumentError("diagonal entries of sub-generator A must be strictly negative"))
        for j in 1:m
            i == j && continue
            _primal_val(Amat[i, j]) >= -1e-12 || throw(ArgumentError("off-diagonal entries of sub-generator A must be nonnegative"))
        end
    end
    b = -(Amat * ones(T, m))
    all(x -> _primal_val(x) >= -1e-12, b) || throw(ArgumentError("sub-generator row sums must be <= 0"))
    abs(det(Float64.(_primal_val.(Amat)))) > 1e-15 ||
        throw(ArgumentError("sub-generator A must be transient (invertible, with nonzero exit hazard)"))
    b = T[_primal_val(x) > 0.0 ? x : zero(T) for x in b]
    e = (-Amat') \ α
    mu = sum(e)
    br = beta_rel === nothing ? ones(T, m) : Vector{T}(beta_rel)
    length(br) == m || throw(ArgumentError("beta_rel length must equal m"))
    all(x -> _primal_val(x) >= -1e-12, br) || throw(ArgumentError("beta_rel entries must be nonnegative"))
    eff_area = dot(br, e)
    _primal_val(eff_area) > 0 || throw(ArgumentError("stage infectivity profile must have positive integral"))
    br = br .* (mu / eff_area)
    return PhaseTypeSpec{T}(name, α, Amat, b, br)
end

"""Return the number of transient stages in a [`PhaseTypeSpec`](@ref)."""
nstages(spec::PhaseTypeSpec) = length(spec.alpha)

"""
    ph_moments(spec::PhaseTypeSpec) -> NamedTuple

Return exact `(mean, var, sd, cv2, skewness, stage_means)` for `T ~ PH(alpha, A)`.
"""
function ph_moments(spec::PhaseTypeSpec{T}) where {T<:Real}
    m = nstages(spec)
    ones_m = ones(T, m)
    invA = inv(spec.A)
    e = -(spec.A') \ spec.alpha
    m1 = -dot(spec.alpha, invA * ones_m)
    m2 = 2 * dot(spec.alpha, (invA^2) * ones_m)
    m3 = -6 * dot(spec.alpha, (invA^3) * ones_m)
    v = m2 - m1^2
    sd = _primal_val(v) > 0.0 ? sqrt(v) : zero(T)
    cv2 = v / (m1 * m1)
    skew = _primal_val(sd) > 0.0 ? (m3 - 3 * m1 * v - m1^3) / (sd^3) : zero(T)
    return (mean = m1, var = v, sd = sd, cv2 = cv2, skewness = skew, stage_means = e)
end

"""Exact phase-type survival function `S_I(a) = alpha' * exp(A * a) * 1`."""
function ph_survival(spec::PhaseTypeSpec{T}, a::Real) where {T<:Real}
    S = promote_type(T, typeof(a), Float64)
    M = S.(spec.A) .* S(a)
    E = S === Float64 ? exp(M) : _mat_exp_generic(M)
    return dot(S.(spec.alpha), E * ones(S, nstages(spec)))
end

"""Exact phase-type density `f_I(a) = alpha' * exp(A * a) * b`."""
function ph_pdf(spec::PhaseTypeSpec{T}, a::Real) where {T<:Real}
    S = promote_type(T, typeof(a), Float64)
    M = S.(spec.A) .* S(a)
    E = S === Float64 ? exp(M) : _mat_exp_generic(M)
    return dot(S.(spec.alpha), E * S.(spec.b))
end

"""
    beta0_for_R0(spec::PhaseTypeSpec, R0::Real; mu=0.0, S0_frac=1.0)

Return baseline transmission scale `beta0` achieving exact basic reproduction number `R0`
under natural mortality rate `mu`. Preserves element type for `ForwardDiff` AD.
"""
function beta0_for_R0(spec::PhaseTypeSpec{T}, R0::Real; mu::Real = 0.0, S0_frac::Real = 1.0) where {T<:Real}
    S = promote_type(T, typeof(R0), typeof(mu), typeof(S0_frac), Float64)
    A_mu = S.(spec.A) - S(mu) * I
    e_mu = (-A_mu') \ S.(spec.alpha)
    return S(R0) / (S(S0_frac) * dot(S.(spec.beta_rel), e_mu))
end

"""
    beta0_for_growth_rate(spec::PhaseTypeSpec, r_target::Real; mu=0.0, S0_frac=1.0)

Return baseline transmission scale `beta0` matching exact Malthusian growth rate `r_target`
via the phase-type Euler–Lotka equation. Preserves element type for `ForwardDiff` AD.
"""
function beta0_for_growth_rate(spec::PhaseTypeSpec{T}, r_target::Real; mu::Real = 0.0, S0_frac::Real = 1.0) where {T<:Real}
    S = promote_type(T, typeof(r_target), typeof(mu), typeof(S0_frac), Float64)
    M = (S(r_target) + S(mu)) * I - S.(spec.A)
    laplace = dot(S.(spec.alpha), M \ S.(spec.beta_rel))
    return one(S) / (S(S0_frac) * laplace)
end

"""
    R0_euler_lotka(r::Real, cv2::Real, mean_gen::Real)

Wallinga–Lipsitch / Gamma **generation-interval** Euler–Lotka basic reproduction number
``R_0 = (1 + r \\, \\mathrm{CV}_G^2 \\, \\bar{G})^{1/\\mathrm{CV}_G^2}`` for a Gamma
generation-time distribution with mean `mean_gen` (``\\bar{G}``) and squared coefficient of
variation `cv2` (``\\mathrm{CV}_G^2``), with smooth limit ``\\exp(r \\bar{G})`` as
``\\mathrm{CV}_G^2 \\to 0``.

Note: For a constant-infectivity SIR infectious period with mean ``\\bar{D}`` and squared
CV ``\\mathrm{CV}_I^2``, the generation interval is the backward-recurrence / equilibrium
age distribution, whose mean is ``\\bar{G} = \\bar{D}(1 + \\mathrm{CV}_I^2)/2``; use
`beta0_for_growth_rate(spec, r) * ph_moments(spec).mean` for exact phase-type ``R_0(r)``.
"""
function R0_euler_lotka(r::Real, cv2::Real, mean_gen::Real)
    S = promote_type(Float64, typeof(r), typeof(cv2), typeof(mean_gen))
    rs = S(r); c2 = S(cv2); mg = S(mean_gen)
    _primal_val(c2) >= 0 || throw(ArgumentError("cv2 must be >= 0"))
    _primal_val(mg) > 0 || throw(ArgumentError("mean_gen must be > 0"))
    x = rs * mg
    if _primal_val(c2) < 1e-6
        # Smooth series log(1 + x*c2)/c2 = x - x^2*c2/2 + x^3*c2^2/3 - x^4*c2^3/4
        # preserves exact primal, 1st, and 2nd derivatives as cv2 -> 0+
        xc = x * c2
        log_r0 = x * (one(S) - xc * (S(0.5) - xc * (one(S) / S(3) - S(0.25) * xc)))
        return exp(log_r0)
    end
    base = one(S) + x * c2
    _primal_val(base) > 0 || throw(ArgumentError("1 + r * cv2 * mean_gen must be > 0"))
    return exp(log1p(x * c2) / c2)
end

"""
    exact_growth_rate(spec::PhaseTypeSpec, beta0::Real; mu=0.0, S0_frac=1.0)

Dominant real eigenvalue `r` of the linearized invasion Jacobian `A' - mu*I + S0_frac * alpha * beta'`.
When called with `ForwardDiff.Dual` arguments, applies two implicit-function Newton refinements
in the dual arithmetic (falling back to left/right eigenvector perturbation when `beta0 == 0` or
the resolvent is singular) so derivatives are exact.
"""
function exact_growth_rate(spec::PhaseTypeSpec{TS}, beta0::Real; mu::Real = 0.0, S0_frac::Real = 1.0) where {TS<:Real}
    S = promote_type(Float64, TS, typeof(beta0), typeof(mu), typeof(S0_frac))
    β_p = Float64(_primal_val(S0_frac)) * Float64(_primal_val(beta0)) .* Float64.(_primal_val.(spec.beta_rel))
    A_p = Float64.(_primal_val.(spec.A))
    α_p = Float64.(_primal_val.(spec.alpha))
    μ_p = Float64(_primal_val(mu))
    J = A_p' - μ_p * I + α_p * β_p'
    r_p = maximum(real.(eigvals(J)))
    if S === Float64
        return r_p
    end
    α = S.(spec.alpha)
    A = S.(spec.A)
    br = S.(spec.beta_rel)
    scale = S(S0_frac) * S(beta0)
    μ_s = S(mu)
    r = S(r_p)
    # Check resolvent invertibility (singular at beta0 == 0 where r_p is an eigenvalue of A' - mu*I)
    M_p = (r_p + μ_p) * I - A_p
    if abs(_primal_val(scale)) > 1e-12 && abs(det(M_p)) > 1e-12
        for _ in 1:2
            M = (r + μ_s) * I - A
            v1 = M \ br
            f_val = scale * dot(α, v1) - one(S)
            df_val = -scale * dot(α, M \ v1)
            if abs(_primal_val(df_val)) > 1e-14
                r = r - f_val / df_val
            end
        end
        return r
    else
        # First-order exact Rayleigh perturbation w' * J_dual * v for simple dominant eigenvalue
        J_dual = A' - μ_s * I + α * (scale .* br)'
        F_r = eigen(J)
        idx_r = argmax(real.(F_r.values))
        v = real.(F_r.vectors[:, idx_r])
        F_l = eigen(J')
        idx_l = argmin(abs.(F_l.values .- F_r.values[idx_r]))
        w = real.(F_l.vectors[:, idx_l])
        wv = dot(w, v)
        if abs(wv) > 1e-12
            w ./= wv
            return dot(w, J_dual * v)
        end
        return r
    end
end

"""
    stable_stage_distribution(spec::PhaseTypeSpec, r::Real; mu=0.0)

Normalized dominant right eigenvector `(rI - A' + mu*I)^(-1) * alpha` during exponential growth
(or decline) at rate `r` (or endemic equilibrium when `r = 0`). Preserves element type for `ForwardDiff` AD.
"""
function stable_stage_distribution(spec::PhaseTypeSpec{T}, r::Real; mu::Real = 0.0) where {T<:Real}
    S = promote_type(T, typeof(r), typeof(mu), Float64)
    M = (S(r) + S(mu)) * I - S.(spec.A)'
    M_p = Float64.(_primal_val.(M))
    if abs(det(M_p)) <= 1e-14
        # Degenerate zero-transmission boundary: fall back to dominant right eigenvector of A'
        F = eigen(Float64.(_primal_val.(spec.A))')
        idx = argmax(real.(F.values))
        v0 = abs.(real.(F.vectors[:, idx]))
        s0 = sum(v0)
        return s0 > 0.0 ? S.(v0 ./ s0) : S.(spec.alpha)
    end
    v = M \ S.(spec.alpha)
    v = S[_primal_val(x) > 0.0 ? x : zero(S) for x in v]
    sv = sum(v)
    return _primal_val(sv) > 0.0 ? (v ./ sv) : S.(spec.alpha)
end

"""Exponential baseline (`m = 1`, `CV^2 = 1`)."""
function ph_exponential(mean_dur::Real; name::String = "Exp")
    T = promote_type(Float64, typeof(mean_dur))
    γ = one(T) / T(mean_dur)
    return PhaseTypeSpec(name, T[one(T)], fill(-γ, 1, 1))
end

"""Serial Erlang(`m`) chain (`CV^2 = 1/m`)."""
function ph_erlang(m::Int, mean_dur::Real;
                   beta_rel::Union{Nothing,AbstractVector{<:Real}} = nothing,
                   name::String = "Erlang($m)")
    m >= 1 || throw(ArgumentError("m must be >= 1"))
    T = promote_type(Float64, typeof(mean_dur), beta_rel === nothing ? Float64 : eltype(beta_rel))
    rate = T(m) / T(mean_dur)
    A = zeros(T, m, m)
    for i in 1:m
        A[i, i] = -rate
        i < m && (A[i, i + 1] = rate)
    end
    α = zeros(T, m)
    α[1] = one(T)
    return PhaseTypeSpec(name, α, A; beta_rel = beta_rel)
end

"""
    ph_hyperexponential(mean_dur, cv2; balanced=true, p_fast=nothing)

Parallel 2-branch hyperexponential distribution with exact mean `mean_dur` and
squared coefficient of variation `cv2 > 1`. Preserves `ForwardDiff` dual types.
"""
function ph_hyperexponential(mean_dur::Real, cv2::Real;
                             balanced::Bool = true,
                             p_fast::Union{Nothing,Real} = nothing,
                             name::String = "HyperExp(cv2=$(round(_primal_val(cv2), digits=2)))")
    _primal_val(cv2) > 1.0 || throw(ArgumentError("hyperexponential requires cv2 > 1"))
    T = promote_type(Float64, typeof(mean_dur), typeof(cv2), p_fast === nothing ? Float64 : typeof(p_fast))
    μ = T(mean_dur)
    c2 = T(cv2)
    if balanced && p_fast === nothing
        p1 = T(0.5) * (one(T) + sqrt((c2 - one(T)) / (c2 + one(T))))
        p2 = one(T) - p1
        λ1 = T(2) * p1 / μ
        λ2 = T(2) * p2 / μ
    else
        p1_min = (c2 - one(T)) / (c2 + one(T))
        p1 = p_fast === nothing ? (T(0.5) * (one(T) + p1_min) + T(0.25) * (one(T) - p1_min)) : T(p_fast)
        _primal_val(p1_min) < _primal_val(p1) < 1.0 ||
            throw(ArgumentError("p_fast must lie in ($(_primal_val(p1_min)), 1) for cv2=$(_primal_val(c2))"))
        p2 = one(T) - p1
        δ = sqrt((c2 - one(T)) / (T(2) * p1 * p2))
        λ1 = one(T) / (μ * (one(T) - δ * p2))
        λ2 = one(T) / (μ * (one(T) + δ * p1))
    end
    A = T[-λ1 zero(T); zero(T) -λ2]
    return PhaseTypeSpec(name, T[p1, p2], A)
end

"""
    ph_erlang_mixture(mean_dur, cv2; k=3)

Parallel mixture of two `k`-stage Erlang chains matching `(mean_dur, cv2)` (`cv2 > 1/k`).
Preserves `ForwardDiff` dual types.
"""
function ph_erlang_mixture(mean_dur::Real, cv2::Real; k::Int = 3,
                           name::String = "ErlangMix(k=$k,cv2=$(round(_primal_val(cv2), digits=2)))")
    T = promote_type(Float64, typeof(mean_dur), typeof(cv2))
    μ = T(mean_dur)
    c2 = T(cv2)
    _primal_val(c2) > 1.0 / k || throw(ArgumentError("Erlang($k) mixture requires cv2 > 1/$k"))
    rhs = (T(k) * c2 - one(T)) / T(k + 1)
    p1 = T(0.5) * (one(T) + sqrt(rhs / (one(T) + rhs)))
    p2 = one(T) - p1
    δ = sqrt(rhs / (p1 * p2))
    r1 = T(k) / (μ * (one(T) - δ * p2))
    r2 = T(k) / (μ * (one(T) + δ * p1))
    m = 2 * k
    A = zeros(T, m, m)
    for i in 1:k
        A[i, i] = -r1
        i < k && (A[i, i + 1] = r1)
        A[k + i, k + i] = -r2
        i < k && (A[k + i, k + i + 1] = r2)
    end
    α = zeros(T, m)
    α[1] = p1
    α[k + 1] = p2
    return PhaseTypeSpec(name, α, A)
end

"""
    ph_seir(m_E, mean_E, m_I, mean_I)

Erlang-SEIR phase-type model (`m_E` latent stages with `beta_rel = 0` followed by `m_I` infectious stages).
Preserves `ForwardDiff` dual types.
"""
function ph_seir(m_E::Int, mean_E::Real, m_I::Int, mean_I::Real;
                 name::String = "SEIR(E=$m_E,I=$m_I)")
    m_E >= 1 || throw(ArgumentError("m_E must be >= 1"))
    m_I >= 1 || throw(ArgumentError("m_I must be >= 1"))
    _primal_val(mean_E) > 0 || throw(ArgumentError("mean_E must be > 0"))
    _primal_val(mean_I) > 0 || throw(ArgumentError("mean_I must be > 0"))
    T = promote_type(Float64, typeof(mean_E), typeof(mean_I))
    m = m_E + m_I
    rE = T(m_E) / T(mean_E)
    rI = T(m_I) / T(mean_I)
    A = zeros(T, m, m)
    for i in 1:m_E
        A[i, i] = -rE
        A[i, i + 1] = rE
    end
    for i in (m_E + 1):m
        A[i, i] = -rI
        i < m && (A[i, i + 1] = rI)
    end
    α = zeros(T, m)
    α[1] = one(T)
    br = vcat(zeros(T, m_E), ones(T, m_I))
    return PhaseTypeSpec(name, α, A; beta_rel = br)
end

"""
    ph_peaked_shedding(m, mean_dur; peak_frac=0.25, concentration=4.0)

`m`-stage Erlang dwell time with a smooth Beta-shaped infectivity profile across infection stages.
Preserves `ForwardDiff` dual types.
"""
function ph_peaked_shedding(m::Int, mean_dur::Real; peak_frac::Real = 0.25, concentration::Real = 4.0,
                            name::String = "Peaked($m)")
    T = promote_type(Float64, typeof(mean_dur), typeof(peak_frac), typeof(concentration))
    α_b = one(T) + T(concentration) * T(peak_frac)
    β_b = one(T) + T(concentration) * (one(T) - T(peak_frac))
    br = T[((k - 0.5) / m)^(α_b - one(T)) * (1.0 - (k - 0.5) / m)^(β_b - one(T)) for k in 1:m]
    return ph_erlang(m, mean_dur; beta_rel = br, name = name)
end

"""
    ph_step_shedding(m, mean_dur, stages, mult; base=1.0, name="StepShedding(\$m)")

`m`-stage Erlang dwell time with piecewise-constant relative infectivity `mult` on stage
indices `stages` (e.g., `1:2` for early-peaked, `(m-1):m` for late-peaked, or `[1, m]` for
U-shaped HIV-like shedding) and `base` on all remaining stages. Preserves `ForwardDiff` dual types.
"""
function ph_step_shedding(m::Int, mean_dur::Real, stages::AbstractVector{<:Integer},
                          mult::Real = 4.0; base::Real = 1.0,
                          name::String = "StepShedding($m)")
    m >= 1 || throw(ArgumentError("m must be >= 1"))
    all(s -> 1 <= s <= m, stages) || throw(ArgumentError("stage indices must lie in 1:$m"))
    T = promote_type(Float64, typeof(mean_dur), typeof(mult), typeof(base))
    br = fill(T(base), m)
    for s in stages
        br[s] = T(mult)
    end
    return ph_erlang(m, mean_dur; beta_rel = br, name = name)
end

"""
    build_glct_sir_system(spec::PhaseTypeSpec; open_demography=false, seasonal=false, sis=false)

Construct a `Catalyst.ReactionSystem` for a GLCT phase-type SIR/SIS epidemic compatible with
`classify_phylodynamic_reactions`, `TreeProblem`, `solve_coalescent_odes`, `CoalescentStepper`,
and `ReMASTERStepper`.
"""
function build_glct_sir_system(spec::PhaseTypeSpec;
                               open_demography::Bool = false,
                               seasonal::Bool = false,
                               sis::Bool = false)
    m = nstages(spec)
    t = ModelingToolkit.t_nounits
    @parameters beta0 N_pop mu_nat Lambda_dem amp omega
    @species S(t) R(t)
    Y_syms = [Symbol("Y", k) for k in 1:m]
    Y_vec = [only(@species ($sym)(t)) for sym in Y_syms]

    rxs = Catalyst.Reaction[]
    force_mult = seasonal ? (1 + amp * sin(omega * t)) : 1

    for k in 1:m
        spec.beta_rel[k] <= 0.0 && continue
        for l in 1:m
            spec.alpha[l] <= 0.0 && continue
            rate_kl = (beta0 * (spec.beta_rel[k] * spec.alpha[l]) / N_pop) * force_mult
            if k == l
                push!(rxs, Reaction(rate_kl, [S, Y_vec[k]], [Y_vec[k]], [1, 1], [2]))
            else
                push!(rxs, Reaction(rate_kl, [S, Y_vec[k]], [Y_vec[k], Y_vec[l]], [1, 1], [1, 1]))
            end
        end
    end
    for k in 1:m, l in 1:m
        k == l && continue
        spec.A[k, l] <= 0.0 && continue
        push!(rxs, Reaction(spec.A[k, l], [Y_vec[k]], [Y_vec[l]], [1], [1]))
    end
    for k in 1:m
        spec.b[k] <= 0.0 && continue
        if sis
            push!(rxs, Reaction(spec.b[k], [Y_vec[k]], [S], [1], [1]))
        else
            push!(rxs, Reaction(spec.b[k], [Y_vec[k]], [R], [1], [1]))
        end
    end
    if open_demography
        push!(rxs, Reaction(Lambda_dem, nothing, [S]))
        push!(rxs, Reaction(mu_nat, [S], nothing))
        for k in 1:m
            push!(rxs, Reaction(mu_nat, [Y_vec[k]], nothing))
        end
        if !sis
            push!(rxs, Reaction(mu_nat, [R], nothing))
        end
    end

    spcs = sis ? vcat([S], Y_vec) : vcat([S], Y_vec, [R])
    ps = Any[beta0, N_pop]
    open_demography && push!(ps, mu_nat, Lambda_dem)
    seasonal && push!(ps, amp, omega)

    @named rs = ReactionSystem(rxs, t, spcs, ps; combinatoric_ratelaws = false)
    rs = complete(rs)
    return (
        rs = rs, S = S, Y = Y_vec, R = sis ? nothing : R,
        params = (beta0 = beta0, N_pop = N_pop, mu_nat = mu_nat, Lambda_dem = Lambda_dem, amp = amp, omega = omega)
    )
end

"""
    solve_glct_tfgy(spec::PhaseTypeSpec, beta0, N_pop, u0_S, u0_Y, u0_R, tspan; kwargs...) -> TFGY{T}

Fast, `ForwardDiff`-compatible forward ODE solver returning `TFGY{T}` for any GLCT [`PhaseTypeSpec`](@ref).
"""
function solve_glct_tfgy(spec::PhaseTypeSpec{TS}, beta0::Real, N_pop::Real,
                         u0_S::Real, u0_Y::AbstractVector{<:Real}, u0_R::Real,
                         tspan::Tuple{<:Real,<:Real};
                         mu_nat::Real = 0.0, Lambda_dem::Real = 0.0,
                         seasonal_amp::Real = 0.0, seasonal_omega::Real = 2π / 365.0,
                         sis::Bool = false, res::Int = 1000, solver = Tsit5()) where {TS<:Real}
    m = nstages(spec)
    length(u0_Y) == m || throw(ArgumentError("length(u0_Y) ($(length(u0_Y))) must equal nstages(spec) ($m)"))
    res >= 2 || throw(ArgumentError("res must be >= 2 (got $res)"))
    Float64(tspan[2]) > Float64(tspan[1]) || throw(ArgumentError("tspan[2] must exceed tspan[1] (got $tspan)"))
    _primal_val(N_pop) > 0.0 || throw(ArgumentError("N_pop must be > 0"))
    T = promote_type(Float64, TS, typeof(beta0), typeof(N_pop), typeof(u0_S), eltype(u0_Y), typeof(u0_R),
                     typeof(mu_nat), typeof(Lambda_dem), typeof(seasonal_amp), typeof(seasonal_omega))
    α = T.(spec.alpha)
    A = T.(spec.A)
    b = T.(spec.b)
    β = T(beta0) .* T.(spec.beta_rel)
    invN = one(T) / T(N_pop)
    μ = T(mu_nat)
    Λd = T(Lambda_dem)
    amp = T(seasonal_amp)
    ω = T(seasonal_omega)

    u0 = Vector{T}(undef, sis ? m + 1 : m + 2)
    u0[1] = T(u0_S)
    @inbounds for k in 1:m
        u0[1 + k] = T(u0_Y[k])
    end
    !sis && (u0[m + 2] = T(u0_R))

    function rhs!(du, u, p, t)
        S = u[1]
        fm = iszero(amp) ? one(T) : (one(T) + amp * sin(ω * t))
        foi = zero(T)
        @inbounds for k in 1:m
            foi += β[k] * u[1 + k]
        end
        inc = S * invN * fm * foi
        rec_tot = zero(T)
        @inbounds for k in 1:m
            yk = u[1 + k]
            rec_tot += b[k] * yk
            dy = inc * α[k] - μ * yk
            for j in 1:m
                dy += A[j, k] * u[1 + j]
            end
            du[1 + k] = dy
        end
        du[1] = Λd - inc - μ * S + (sis ? rec_tot : zero(T))
        !sis && (du[m + 2] = rec_tot - μ * u[m + 2])
        return nothing
    end

    saveat = collect(range(Float64(tspan[1]), Float64(tspan[2]); length = res))
    sol = solve(ODEProblem(rhs!, u0, (Float64(tspan[1]), Float64(tspan[2]))), solver;
                saveat = saveat, reltol = 1e-10, abstol = 1e-12)
    SciMLBase.successful_retcode(sol) || error("GLCT forward ODE failed: $(sol.retcode)")

    times_rev = reverse(sol.t)
    nt = length(times_rev)
    Fs = Vector{Matrix{T}}(undef, nt)
    Gs = Vector{Matrix{T}}(undef, nt)
    Ys = Vector{Vector{T}}(undef, nt)
    deaths = Vector{Vector{T}}(undef, nt)
    demes = ["Y$k" for k in 1:m]

    for idx in 1:nt
        fwd_i = nt - idx + 1
        t_val = sol.t[fwd_i]
        u = sol.u[fwd_i]
        S = _primal_val(u[1]) > 0.0 ? u[1] : zero(T)
        fm = iszero(amp) ? one(T) : (one(T) + amp * sin(ω * t_val))
        Y = Vector{T}(undef, m)
        F = zeros(T, m, m)
        G = zeros(T, m, m)
        D = Vector{T}(undef, m)
        @inbounds for k in 1:m
            yk = _primal_val(u[1 + k]) > 0.0 ? u[1 + k] : zero(T)
            Y[k] = yk
            D[k] = (b[k] + μ) * yk
            fk_base = S * invN * fm * β[k] * yk
            for l in 1:m
                if !iszero(α[l]) && !iszero(β[k])
                    F[k, l] = fk_base * α[l]
                end
                if k != l && !iszero(A[k, l])
                    G[k, l] = A[k, l] * yk
                end
            end
        end
        Fs[idx] = F
        Gs[idx] = G
        Ys[idx] = Y
        deaths[idx] = D
    end

    return TFGY{T}(times_rev, Fs, Gs, Ys, deaths, demes)
end

"""
    endemic_glct_tfgy(spec::PhaseTypeSpec, R0::Real, N_pop::Real, mu_nat::Real;
                      tspan=(0.0, 100.0), res=50, sis=false) -> TFGY{T}

Analytic endemic-equilibrium [`TFGY`](@ref) trajectory for an open-demography GLCT SIR
(`sis = false`, birth inflow `Λ = mu_nat * N_pop`) or SIS (`sis = true`) epidemic with
basic reproduction number `R0 > 1`. No ODE solve is required; element type `T` is
preserved for `ForwardDiff` differentiation.
"""
function endemic_glct_tfgy(spec::PhaseTypeSpec{TS}, R0::Real, N_pop::Real, mu_nat::Real;
                           tspan::Tuple{<:Real,<:Real} = (0.0, 100.0),
                           res::Int = 50,
                           sis::Bool = false) where {TS<:Real}
    _primal_val(R0) > 1.0 || throw(ArgumentError("endemic equilibrium requires R0 > 1 (got $(_primal_val(R0)))"))
    (!sis && _primal_val(mu_nat) <= 0.0) &&
        throw(ArgumentError("endemic SIR equilibrium requires mu_nat > 0 (or pass sis=true)"))
    m = nstages(spec)
    T = promote_type(Float64, TS, typeof(R0), typeof(N_pop), typeof(mu_nat))
    α = T.(spec.alpha)
    A = T.(spec.A)
    b = T.(spec.b)
    br = T.(spec.beta_rel)
    R0_t = T(R0)
    N_t = T(N_pop)
    μ = T(mu_nat)

    e_mu = (μ * I - A') \ α
    β0 = R0_t / dot(br, e_mu)
    S_star = N_t / R0_t
    c_star = sis ? ((N_t - S_star) / sum(e_mu)) : (μ * (N_t - S_star))
    Y_star = c_star .* e_mu
    D_star = (b .+ μ) .* Y_star
    F_star = zeros(T, m, m)
    G_star = zeros(T, m, m)
    invN = one(T) / N_t
    @inbounds for k in 1:m
        fk_base = S_star * invN * β0 * br[k] * Y_star[k]
        for l in 1:m
            if !iszero(α[l]) && !iszero(br[k])
                F_star[k, l] = fk_base * α[l]
            end
            if k != l && !iszero(A[k, l])
                G_star[k, l] = A[k, l] * Y_star[k]
            end
        end
    end

    times_rev = collect(range(Float64(tspan[2]), Float64(tspan[1]); length = max(2, res)))
    nt = length(times_rev)
    Fs = [copy(F_star) for _ in 1:nt]
    Gs = [copy(G_star) for _ in 1:nt]
    Ys = [copy(Y_star) for _ in 1:nt]
    deaths = [copy(D_star) for _ in 1:nt]
    demes = ["Y$k" for k in 1:m]
    return TFGY{T}(times_rev, Fs, Gs, Ys, deaths, demes)
end

# Linearly interpolate normalized stage prevalence Y(t)/sum(Y(t)) at each tip sampling time
function _glct_tip_sample_states(tfgy::TFGY{T}, sample_times::AbstractVector{<:Real}) where {T<:Real}
    nt_grid = length(tfgy.times)
    m = length(tfgy.demes)
    n_tips = length(sample_times)
    ssts = Matrix{T}(undef, n_tips, m)
    times = tfgy.times  # descending: times[1] >= ... >= times[end]
    @inbounds for i in 1:n_tips
        t_i = Float64(sample_times[i])
        if t_i >= times[1]
            y = tfgy.Ys[1]
            s = sum(y)
            inv_s = _primal_val(s) > 0.0 ? one(T) / s : one(T) / T(m)
            for k in 1:m
                ssts[i, k] = _primal_val(s) > 0.0 ? y[k] * inv_s : inv_s
            end
        elseif t_i <= times[nt_grid]
            y = tfgy.Ys[nt_grid]
            s = sum(y)
            inv_s = _primal_val(s) > 0.0 ? one(T) / s : one(T) / T(m)
            for k in 1:m
                ssts[i, k] = _primal_val(s) > 0.0 ? y[k] * inv_s : inv_s
            end
        else
            h = clamp(searchsortedlast(times, t_i; rev = true), 1, nt_grid - 1)
            w = (t_i - times[h + 1]) / (times[h] - times[h + 1])
            yh = tfgy.Ys[h]
            yh1 = tfgy.Ys[h + 1]
            s = zero(T)
            for k in 1:m
                val = w * yh[k] + (1.0 - w) * yh1[k]
                ssts[i, k] = val
                s += val
            end
            if _primal_val(s) > 0.0
                inv_s = one(T) / s
                for k in 1:m
                    ssts[i, k] *= inv_s
                end
            else
                inv_m = one(T) / T(m)
                for k in 1:m
                    ssts[i, k] = inv_m
                end
            end
        end
    end
    return ssts
end

"""
    glct_mascot_loglik(tree_or_bdt, spec::PhaseTypeSpec, beta0::Real;
                       N_pop, I0=1.0, u0_S=nothing, u0_Y=nothing, u0_R=0.0,
                       t0=0.0, t_end=nothing, seed=:stable,
                       sampleStates=nothing, likelihood=:MASCOT,
                       finite_sample_F=true, res=400, solver=Tsit5(),
                       mu_nat=0.0, Lambda_dem=0.0, sis=false,
                       seasonal_amp=0.0, seasonal_omega=2π/365.0,
                       timeOfOriginBoundaryCondition=true,
                       rtol=1e-9, atol=1e-11,
                       eventTimes=nothing, extantAtEvent_list=nothing, nodesAtHeight=nothing)

One-call `ForwardDiff`-compatible structured coalescent log-likelihood for any GLCT
[`PhaseTypeSpec`](@ref). Automatically constructs `u0_Y` from the stable stage distribution
(or entry vector `spec.alpha` when `seed == :entry`), solves the forward GLCT epidemic via
[`solve_glct_tfgy`](@ref), builds unobserved-stage tip `sampleStates` proportional to
`Y(t_tip) / sum(Y(t_tip))` (unless supplied explicitly), and evaluates
[`colik_pik_fgy`](@ref) with `likelihood = :MASCOT` and `finite_sample_F = true`.

Also supports a closure convenience overload:
    glct_sc_loglik(bdt::DatedTree, spec::PhaseTypeSpec, beta0; N_pop, I0=1.0, ...) -> Real
    glct_sc_loglik(tree::PhyloTree, spec::PhaseTypeSpec, beta0; ...) -> Real
    glct_sc_loglik(tree_or_bdt, spec_fn, θ; ...) -> Real

End-to-end `ForwardDiff`-compatible Volz (2012) marginal structured coalescent (`:SC`)
log-likelihood for any GLCT [`PhaseTypeSpec`](@ref). Also exported under the
backwards-compatible alias `glct_mascot_loglik`.
"""
function glct_mascot_loglik(bdt::DatedTree, spec::PhaseTypeSpec{TS}, beta0::Real;
                            N_pop::Real,
                            I0::Real = 1.0,
                            u0_S::Union{Nothing,Real} = nothing,
                            u0_Y::Union{Nothing,AbstractVector{<:Real}} = nothing,
                            u0_R::Real = 0.0,
                            t0::Real = 0.0,
                            t_end::Union{Nothing,Real} = nothing,
                            seed::Symbol = :stable,
                            sampleStates::Union{Nothing,AbstractMatrix{<:Real}} = nothing,
                            likelihood::Symbol = :SC,
                            finite_sample_F::Bool = true,
                            res::Int = 400,
                            solver = Tsit5(),
                            mu_nat::Real = 0.0,
                            Lambda_dem::Real = 0.0,
                            sis::Bool = false,
                            seasonal_amp::Real = 0.0,
                            seasonal_omega::Real = 2π / 365.0,
                            timeOfOriginBoundaryCondition::Bool = true,
                            rtol::Real = 1e-9,
                            atol::Real = 1e-11,
                            eventTimes = nothing,
                            extantAtEvent_list = nothing,
                            nodesAtHeight = nothing) where {TS<:Real}
    T_end = t_end === nothing ? bdt.maxSampleTime : Float64(t_end)
    abs(T_end - bdt.maxSampleTime) <= 1e-9 ||
        throw(ArgumentError("t_end ($T_end) must match bdt.maxSampleTime ($(bdt.maxSampleTime)) so backward heights align with forward TFGY times"))
    m = nstages(spec)
    if u0_Y !== nothing
        length(u0_Y) == m || throw(ArgumentError("length(u0_Y) ($(length(u0_Y))) must equal nstages(spec) ($m)"))
    end
    T = promote_type(Float64, TS, typeof(beta0), typeof(N_pop), typeof(I0), typeof(u0_R),
                     typeof(mu_nat), typeof(Lambda_dem),
                     u0_S === nothing ? Float64 : typeof(u0_S),
                     u0_Y === nothing ? Float64 : eltype(u0_Y))
    y0 = if u0_Y !== nothing
        T.(u0_Y)
    elseif seed === :stable
        S0_frac_est = u0_S === nothing ? (T(N_pop) - T(I0) - T(u0_R)) / T(N_pop) : T(u0_S) / T(N_pop)
        r_est = exact_growth_rate(spec, beta0; mu = mu_nat, S0_frac = S0_frac_est)
        v = stable_stage_distribution(spec, r_est; mu = mu_nat)
        T(I0) .* T.(v)
    elseif seed === :entry
        T(I0) .* T.(spec.alpha)
    else
        throw(ArgumentError("seed must be :stable or :entry (got :$seed)"))
    end
    S0 = u0_S === nothing ? (T(N_pop) - sum(y0) - T(u0_R)) : T(u0_S)

    tf = solve_glct_tfgy(spec, beta0, N_pop, S0, y0, u0_R, (Float64(t0), T_end);
                         mu_nat = mu_nat, Lambda_dem = Lambda_dem,
                         seasonal_amp = seasonal_amp, seasonal_omega = seasonal_omega,
                         sis = sis, res = res, solver = solver)
    ssts = sampleStates === nothing ? _glct_tip_sample_states(tf, bdt.sampleTimes) : sampleStates
    return colik_pik_fgy(bdt, tf;
                         likelihood = likelihood,
                         sampleStates = ssts,
                         finite_sample_F = finite_sample_F,
                         timeOfOriginBoundaryCondition = timeOfOriginBoundaryCondition,
                         rtol = Float64(rtol), atol = Float64(atol),
                         eventTimes = eventTimes,
                         extantAtEvent_list = extantAtEvent_list,
                         nodesAtHeight = nodesAtHeight)
end

function glct_mascot_loglik(tree::PhyloTree, spec::PhaseTypeSpec, beta0::Real; kwargs...)
    m = nstages(spec)
    bdt = DatedTree(tree; demes = ["Y$k" for k in 1:m])
    return glct_mascot_loglik(bdt, spec, beta0; kwargs...)
end

function glct_mascot_loglik(tree_or_bdt::Union{DatedTree,PhyloTree}, spec_fn::Function,
                            θ::AbstractVector{<:Real}; kwargs...)
    res_fn = spec_fn(θ)
    if length(res_fn) == 2
        spec, beta0 = res_fn
        return glct_mascot_loglik(tree_or_bdt, spec, beta0; kwargs...)
    elseif length(res_fn) == 3
        spec, beta0, I0_val = res_fn
        return glct_mascot_loglik(tree_or_bdt, spec, beta0; kwargs..., I0 = I0_val)
    else
        throw(ArgumentError("spec_fn(θ) must return (spec, beta0) or (spec, beta0, I0)"))
    end
end

"""Primary alias for [`glct_mascot_loglik`](@ref) (Volz 2012 marginal structured coalescent log-likelihood for GLCT models)."""
const glct_sc_loglik = glct_mascot_loglik

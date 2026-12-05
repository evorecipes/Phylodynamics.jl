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
struct PhaseTypeSpec
    name::String
    alpha::Vector{Float64}
    A::Matrix{Float64}
    b::Vector{Float64}
    beta_rel::Vector{Float64}
end

function PhaseTypeSpec(name::String, alpha::AbstractVector{<:Real},
                       A::AbstractMatrix{<:Real};
                       beta_rel::Union{Nothing,AbstractVector{<:Real}} = nothing)
    m = length(alpha)
    size(A) == (m, m) || throw(ArgumentError("A must be m × m matching length(alpha)"))
    α = Float64.(alpha)
    sum(α) > 0 || throw(ArgumentError("alpha must have positive sum"))
    α ./= sum(α)
    Amat = Float64.(A)
    b = -(Amat * ones(m))
    all(>=(-1e-12), b) || throw(ArgumentError("sub-generator row sums must be <= 0"))
    b .= max.(0.0, b)
    e = (-Amat') \ α
    mu = sum(e)
    br = beta_rel === nothing ? ones(m) : Float64.(beta_rel)
    length(br) == m || throw(ArgumentError("beta_rel length must equal m"))
    eff_area = dot(br, e)
    eff_area > 0 || throw(ArgumentError("stage infectivity profile must have positive integral"))
    br = br .* (mu / eff_area)
    return PhaseTypeSpec(name, α, Amat, b, br)
end

"""Return the number of transient stages in a [`PhaseTypeSpec`](@ref)."""
nstages(spec::PhaseTypeSpec) = length(spec.alpha)

"""
    ph_moments(spec::PhaseTypeSpec) -> NamedTuple

Return exact `(mean, var, sd, cv2, skewness, stage_means)` for `T ~ PH(alpha, A)`.
"""
function ph_moments(spec::PhaseTypeSpec)
    m = nstages(spec)
    ones_m = ones(m)
    invA = inv(spec.A)
    e = -(spec.A') \ spec.alpha
    m1 = -dot(spec.alpha, invA * ones_m)
    m2 = 2.0 * dot(spec.alpha, (invA^2) * ones_m)
    m3 = -6.0 * dot(spec.alpha, (invA^3) * ones_m)
    v = m2 - m1^2
    sd = sqrt(max(0.0, v))
    cv2 = v / m1^2
    skew = sd > 0 ? (m3 - 3.0 * m1 * v - m1^3) / (sd^3) : 0.0
    return (mean = m1, var = v, sd = sd, cv2 = cv2, skewness = skew, stage_means = e)
end

"""Exact phase-type survival function `S_I(a) = alpha' * exp(A * a) * 1`."""
ph_survival(spec::PhaseTypeSpec, a::Real) =
    dot(spec.alpha, exp(spec.A .* Float64(a)) * ones(nstages(spec)))

"""Exact phase-type density `f_I(a) = alpha' * exp(A * a) * b`."""
ph_pdf(spec::PhaseTypeSpec, a::Real) =
    dot(spec.alpha, exp(spec.A .* Float64(a)) * spec.b)

"""
    beta0_for_R0(spec::PhaseTypeSpec, R0::Real; mu=0.0, S0_frac=1.0) -> Float64

Return baseline transmission scale `beta0` achieving exact basic reproduction number `R0`
under natural mortality rate `mu`.
"""
function beta0_for_R0(spec::PhaseTypeSpec, R0::Real; mu::Real = 0.0, S0_frac::Real = 1.0)
    A_mu = spec.A - Float64(mu) * I
    e_mu = (-A_mu') \ spec.alpha
    return Float64(R0) / (Float64(S0_frac) * dot(spec.beta_rel, e_mu))
end

"""
    beta0_for_growth_rate(spec::PhaseTypeSpec, r_target::Real; mu=0.0, S0_frac=1.0) -> Float64

Return baseline transmission scale `beta0` matching exact Malthusian growth rate `r_target`
via the phase-type Euler–Lotka equation.
"""
function beta0_for_growth_rate(spec::PhaseTypeSpec, r_target::Real; mu::Real = 0.0, S0_frac::Real = 1.0)
    M = (Float64(r_target) + Float64(mu)) * I - spec.A
    laplace = dot(spec.alpha, M \ spec.beta_rel)
    return 1.0 / (Float64(S0_frac) * laplace)
end

"""
    exact_growth_rate(spec::PhaseTypeSpec, beta0::Real; mu=0.0, S0_frac=1.0) -> Float64

Dominant real eigenvalue `r` of the linearized invasion Jacobian `A' - mu*I + S0_frac * alpha * beta'`.
"""
function exact_growth_rate(spec::PhaseTypeSpec, beta0::Real; mu::Real = 0.0, S0_frac::Real = 1.0)
    β = Float64(S0_frac) * Float64(beta0) .* spec.beta_rel
    J = spec.A' - Float64(mu) * I + spec.alpha * β'
    return maximum(real.(eigvals(J)))
end

"""
    stable_stage_distribution(spec::PhaseTypeSpec, r::Real; mu=0.0) -> Vector{Float64}

Normalized dominant right eigenvector `(rI - A' + mu*I)^(-1) * alpha` during exponential growth
at rate `r` (or endemic equilibrium when `r = 0`).
"""
function stable_stage_distribution(spec::PhaseTypeSpec, r::Real; mu::Real = 0.0)
    v = ((Float64(r) + Float64(mu)) * I - spec.A') \ spec.alpha
    v .= max.(0.0, v)
    return v ./ sum(v)
end

"""Exponential baseline (`m = 1`, `CV^2 = 1`)."""
function ph_exponential(mean_dur::Real; name::String = "Exp")
    γ = 1.0 / Float64(mean_dur)
    return PhaseTypeSpec(name, [1.0], fill(-γ, 1, 1))
end

"""Serial Erlang(`m`) chain (`CV^2 = 1/m`)."""
function ph_erlang(m::Int, mean_dur::Real;
                   beta_rel::Union{Nothing,AbstractVector{<:Real}} = nothing,
                   name::String = "Erlang($m)")
    m >= 1 || throw(ArgumentError("m must be >= 1"))
    rate = m / Float64(mean_dur)
    A = zeros(Float64, m, m)
    for i in 1:m
        A[i, i] = -rate
        i < m && (A[i, i + 1] = rate)
    end
    α = zeros(Float64, m)
    α[1] = 1.0
    return PhaseTypeSpec(name, α, A; beta_rel = beta_rel)
end

"""
    ph_hyperexponential(mean_dur, cv2; balanced=true, p_fast=nothing)

Parallel 2-branch hyperexponential distribution with exact mean `mean_dur` and
squared coefficient of variation `cv2 > 1`.
"""
function ph_hyperexponential(mean_dur::Real, cv2::Real;
                             balanced::Bool = true,
                             p_fast::Union{Nothing,Real} = nothing,
                             name::String = "HyperExp(cv2=$(round(cv2, digits=2)))")
    cv2 > 1.0 || throw(ArgumentError("hyperexponential requires cv2 > 1"))
    μ = Float64(mean_dur)
    c2 = Float64(cv2)
    if balanced && p_fast === nothing
        p1 = 0.5 * (1.0 + sqrt((c2 - 1.0) / (c2 + 1.0)))
        p2 = 1.0 - p1
        λ1 = 2.0 * p1 / μ
        λ2 = 2.0 * p2 / μ
    else
        p1_min = (c2 - 1.0) / (c2 + 1.0)
        p1 = p_fast === nothing ? (0.5 * (1.0 + p1_min) + 0.25 * (1.0 - p1_min)) : Float64(p_fast)
        p1_min < p1 < 1.0 || throw(ArgumentError("p_fast must lie in ($p1_min, 1) for cv2=$c2"))
        p2 = 1.0 - p1
        δ = sqrt((c2 - 1.0) / (2.0 * p1 * p2))
        λ1 = 1.0 / (μ * (1.0 - δ * p2))
        λ2 = 1.0 / (μ * (1.0 + δ * p1))
    end
    return PhaseTypeSpec(name, [p1, p2], [-λ1 0.0; 0.0 -λ2])
end

"""
    ph_erlang_mixture(mean_dur, cv2; k=3)

Parallel mixture of two `k`-stage Erlang chains matching `(mean_dur, cv2)` (`cv2 > 1/k`).
"""
function ph_erlang_mixture(mean_dur::Real, cv2::Real; k::Int = 3,
                           name::String = "ErlangMix(k=$k,cv2=$(round(cv2, digits=2)))")
    μ = Float64(mean_dur)
    c2 = Float64(cv2)
    c2 > 1.0 / k || throw(ArgumentError("Erlang($k) mixture requires cv2 > 1/$k"))
    rhs = (k * c2 - 1.0) / (k + 1.0)
    p1 = 0.5 * (1.0 + sqrt(rhs / (1.0 + rhs)))
    p2 = 1.0 - p1
    δ = sqrt(rhs / (p1 * p2))
    r1 = k / (μ * (1.0 - δ * p2))
    r2 = k / (μ * (1.0 + δ * p1))
    m = 2 * k
    A = zeros(Float64, m, m)
    for i in 1:k
        A[i, i] = -r1
        i < k && (A[i, i + 1] = r1)
        A[k + i, k + i] = -r2
        i < k && (A[k + i, k + i + 1] = r2)
    end
    α = zeros(Float64, m)
    α[1] = p1
    α[k + 1] = p2
    return PhaseTypeSpec(name, α, A)
end

"""
    ph_seir(m_E, mean_E, m_I, mean_I)

Erlang-SEIR phase-type model (`m_E` latent stages with `beta_rel = 0` followed by `m_I` infectious stages).
"""
function ph_seir(m_E::Int, mean_E::Real, m_I::Int, mean_I::Real;
                 name::String = "SEIR(E=$m_E,I=$m_I)")
    m = m_E + m_I
    rE = m_E / Float64(mean_E)
    rI = m_I / Float64(mean_I)
    A = zeros(Float64, m, m)
    for i in 1:m_E
        A[i, i] = -rE
        A[i, i + 1] = rE
    end
    for i in (m_E + 1):m
        A[i, i] = -rI
        i < m && (A[i, i + 1] = rI)
    end
    α = zeros(Float64, m)
    α[1] = 1.0
    br = vcat(zeros(Float64, m_E), ones(Float64, m_I))
    return PhaseTypeSpec(name, α, A; beta_rel = br)
end

"""
    ph_peaked_shedding(m, mean_dur; peak_frac=0.25, concentration=4.0)

`m`-stage Erlang dwell time with a smooth Beta-shaped infectivity profile across infection stages.
"""
function ph_peaked_shedding(m::Int, mean_dur::Real; peak_frac::Real = 0.25, concentration::Real = 4.0,
                            name::String = "Peaked($m)")
    x = [(k - 0.5) / m for k in 1:m]
    α_b = 1.0 + Float64(concentration) * Float64(peak_frac)
    β_b = 1.0 + Float64(concentration) * (1.0 - Float64(peak_frac))
    br = [xi^(α_b - 1.0) * (1.0 - xi)^(β_b - 1.0) for xi in x]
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
function solve_glct_tfgy(spec::PhaseTypeSpec, beta0::Real, N_pop::Real,
                         u0_S::Real, u0_Y::AbstractVector{<:Real}, u0_R::Real,
                         tspan::Tuple{<:Real,<:Real};
                         mu_nat::Real = 0.0, Lambda_dem::Real = 0.0,
                         seasonal_amp::Real = 0.0, seasonal_omega::Real = 2π / 365.0,
                         sis::Bool = false, res::Int = 1000, solver = Tsit5())
    m = nstages(spec)
    T = promote_type(Float64, typeof(beta0), typeof(N_pop), typeof(u0_S), eltype(u0_Y), typeof(u0_R),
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

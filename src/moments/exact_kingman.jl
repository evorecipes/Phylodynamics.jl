# ==============================================================================
# moments/exact_kingman.jl
# Exact analytical Kingman coalescent moments and Kolmogorov forward master
# equation solvers for single-deme (A, B, L, C, B_ext, Q, K) and 2-deme
# (a1, a2, l1, l2, c) structured coalescent observables.
# ==============================================================================

"""
    exact_kingman_analytical(n::Int)

Exact analytical final-tree (`s -> Inf`) moments for the standard unit-rate
Kingman coalescent (`lambda = 1/2`, i.e. coalescence rate `binomial(k, 2) = k(k-1)/2`):
- `tmrca_mean`, `tmrca_var`, `tmrca_skew`
- `total_length_mean`, `total_length_var`, `total_length_skew`
- `ext_length_mean`
- `cherries_mean`, `cherries_var` (McKenzie & Steel 2000)
- `sackin_mean`, `sackin_var` (Blum, François & Janson 2006)
"""
function exact_kingman_analytical(n::Int)
    n >= 2 || throw(ArgumentError("n must be >= 2"))
    t_means = [2.0 / (k * (k - 1)) for k in 2:n]
    tmrca_mean = sum(t_means)
    tmrca_var = sum(m^2 for m in t_means)
    tmrca_k3 = sum(2.0 * m^3 for m in t_means)
    tmrca_skew = tmrca_k3 / (tmrca_var^(3 / 2))

    b_means = [2.0 / (k - 1) for k in 2:n]
    b_mean = sum(b_means)
    b_var = sum(m^2 for m in b_means)
    b_k3 = sum(2.0 * m^3 for m in b_means)
    b_skew = b_k3 / (b_var^(3 / 2))

    c_mean = n == 2 ? 1.0 : n / 3.0
    c_var = n <= 3 ? 0.0 : (n == 4 ? 2.0 / 9.0 : 2.0 * n / 45.0)
    s_mean, s_var = exact_sackin_mean_var(n)

    return (
        n = n,
        tmrca_mean = tmrca_mean,
        tmrca_var = tmrca_var,
        tmrca_skew = tmrca_skew,
        total_length_mean = b_mean,
        total_length_var = b_var,
        total_length_skew = b_skew,
        ext_length_mean = 2.0,
        cherries_mean = c_mean,
        cherries_var = c_var,
        sackin_mean = s_mean,
        sackin_var = s_var,
    )
end

"""
    exact_sackin_mean_var(n::Int) -> (mean, var)

Exact expectation and variance of Sackin's index under the Yule / Kingman
coalescent model (Blum, François & Janson 2006; Cardona, Mir & Rosselló 2013):
- ``E[I_S(n)] = 2n (H_n - 1)``
- ``Var[I_S(n)] = 7 n^2 - 4 n^2 H_n^{(2)} - 2 n H_n - n``
"""
function exact_sackin_mean_var(n::Int)
    n >= 2 || return (0.0, 0.0)
    H1 = sum(1.0 / k for k in 1:n)
    H2 = sum(1.0 / (k^2) for k in 1:n)
    mean_s = 2.0 * n * (H1 - 1.0)
    var_s = 7.0 * n^2 - 4.0 * n^2 * H2 - 2.0 * n * H1 - Float64(n)
    return (mean_s, max(0.0, var_s))
end

"""
    solve_exact_sackin_master(n::Int, lambda_fn, sgrid::AbstractVector{<:Real}; reltol=1e-10, abstol=1e-12)

Solve the exact `4n`-state augmented Kolmogorov forward master equation for
``p_k(s) = P(A(s)=k)``, ``q_k(s) = \\mathbb{E}[Q(s)\\mathbf{1}_{A(s)=k}]``,
``m_k(s) = \\mathbb{E}[K(s)\\mathbf{1}_{A(s)=k}]``, and
``v_k(s) = \\mathbb{E}[K(s)^2\\mathbf{1}_{A(s)=k}]`` under arbitrary time-varying
coalescence rate ``r_k(s) = \\lambda(s) k(k-1)``.
"""
function solve_exact_sackin_master(n::Int, lambda_fn, sgrid::AbstractVector{<:Real};
    reltol::Real = 1e-10, abstol::Real = 1e-12)
    sgrid_f = Float64.(sgrid)
    nf = Float64(n)
    n2 = nf * nf
    u0 = zeros(Float64, 4 * n)
    u0[n] = 1.0
    u0[2 * n] = nf

    function rhs!(du, u, _, s)
        lam = Float64(lambda_fn(s))
        p = view(u, 1:n)
        q = view(u, (n + 1):(2 * n))
        m = view(u, (2 * n + 1):(3 * n))
        v = view(u, (3 * n + 1):(4 * n))

        dp = view(du, 1:n)
        dq = view(du, (n + 1):(2 * n))
        dm = view(du, (2 * n + 1):(3 * n))
        dv = view(du, (3 * n + 1):(4 * n))

        @inbounds for k in 1:n
            rk = lam * k * (k - 1)
            in_p = 0.0; in_q = 0.0; in_m = 0.0; in_v = 0.0
            if k < n
                rkp1 = lam * (k + 1) * k
                pkp1 = p[k + 1]
                qkp1 = q[k + 1]
                mkp1 = m[k + 1]
                vkp1 = v[k + 1]
                in_p = rkp1 * pkp1
                in_q = rkp1 * qkp1 + 2.0 * lam * (n2 * pkp1 - qkp1)
                in_m = rkp1 * mkp1 + 2.0 * lam * nf * k * pkp1
                in_v = rkp1 * vkp1 + 4.0 * lam * nf * k * mkp1 + 2.0 * lam * (n2 * pkp1 + (k - 1) * qkp1)
            end
            dp[k] = in_p - rk * p[k]
            dq[k] = in_q - rk * q[k]
            dm[k] = in_m - rk * m[k]
            dv[k] = in_v - rk * v[k]
        end
        return nothing
    end

    prob = ODEProblem(rhs!, u0, (first(sgrid_f), last(sgrid_f)))
    sol = solve(prob, Vern7(); saveat = sgrid_f, reltol = reltol, abstol = abstol)
    SciMLBase.successful_retcode(sol) || error("exact master ODE solve failed: $(sol.retcode)")

    nt = length(sgrid_f)
    A_mean = zeros(Float64, nt)
    A_var = zeros(Float64, nt)
    Q_mean = zeros(Float64, nt)
    K_mean = zeros(Float64, nt)
    K_var = zeros(Float64, nt)
    cov_AQ = zeros(Float64, nt)
    cov_AK = zeros(Float64, nt)
    for (ti, u) in enumerate(sol.u)
        pk = view(u, 1:n)
        qk = view(u, (n + 1):(2 * n))
        mk = view(u, (2 * n + 1):(3 * n))
        vk = view(u, (3 * n + 1):(4 * n))
        ma = sum(k * pk[k] for k in 1:n)
        m2a = sum(k * k * pk[k] for k in 1:n)
        A_mean[ti] = ma
        A_var[ti] = max(0.0, m2a - ma * ma)
        mq = sum(qk)
        Q_mean[ti] = mq
        km = sum(mk)
        km2 = sum(vk)
        K_mean[ti] = km
        K_var[ti] = max(0.0, km2 - km * km)
        cov_AQ[ti] = sum(k * qk[k] for k in 1:n) - ma * mq
        cov_AK[ti] = sum(k * mk[k] for k in 1:n) - ma * km
    end
    return (
        s = sgrid_f,
        A_mean = A_mean,
        A_var = A_var,
        Q_mean = Q_mean,
        K_mean = K_mean,
        K_var = K_var,
        K_std = sqrt.(K_var),
        cov_AQ = cov_AQ,
        cov_AK = cov_AK,
    )
end

"""
    solve_exact_nlft_master(n::Int, lambda_fn, sgrid::AbstractVector{<:Real}; reltol=1e-10, abstol=1e-12)

Solve the exact Kolmogorov forward master equation for ``P_k(s) = P(A(s) = k)``
(``k = 1, ..., n``) and augmented cumulative branch-length moments `(B_mean, B_var, cov_AB)`
under arbitrary time-varying coalescence rate ``r_k(s) = \\lambda(s) k(k-1)``.
"""
function solve_exact_nlft_master(n::Int, lambda_fn, sgrid::AbstractVector{<:Real};
    reltol::Real = 1e-10, abstol::Real = 1e-12)
    sgrid_f = Float64.(sgrid)
    u0 = zeros(Float64, 3 * n)
    u0[n] = 1.0

    function rhs!(du, u, _, s)
        lam = Float64(lambda_fn(s))
        p = view(u, 1:n)
        m1 = view(u, (n + 1):(2 * n))
        m2 = view(u, (2 * n + 1):(3 * n))
        dp = view(du, 1:n)
        dm1 = view(du, (n + 1):(2 * n))
        dm2 = view(du, (2 * n + 1):(3 * n))
        @inbounds for k in 1:n
            rk = lam * k * (k - 1)
            in_p = k < n ? lam * (k + 1) * k * p[k + 1] : 0.0
            in_m1 = k < n ? lam * (k + 1) * k * m1[k + 1] : 0.0
            in_m2 = k < n ? lam * (k + 1) * k * m2[k + 1] : 0.0
            dp[k] = in_p - rk * p[k]
            dm1[k] = in_m1 - rk * m1[k] + k * p[k]
            dm2[k] = in_m2 - rk * m2[k] + 2.0 * k * m1[k]
        end
        return nothing
    end

    prob = ODEProblem(rhs!, u0, (first(sgrid_f), last(sgrid_f)))
    sol = solve(prob, Vern7(); saveat = sgrid_f, reltol = reltol, abstol = abstol)
    SciMLBase.successful_retcode(sol) || error("exact master ODE solve failed: $(sol.retcode)")

    nt = length(sgrid_f)
    P = zeros(Float64, n, nt)
    mean_A = zeros(Float64, nt)
    var_A = zeros(Float64, nt)
    skew_A = zeros(Float64, nt)
    q025 = zeros(Float64, nt)
    q50 = zeros(Float64, nt)
    q975 = zeros(Float64, nt)
    mean_B = zeros(Float64, nt)
    var_B = zeros(Float64, nt)
    cov_AB = zeros(Float64, nt)

    ks = collect(1.0:Float64(n))
    for (ti, u) in enumerate(sol.u)
        pk = max.(0.0, u[1:n])
        pk ./= sum(pk)
        P[:, ti] .= pk
        mu = dot(ks, pk)
        v = sum(pk[k] * (k - mu)^2 for k in 1:n)
        k3 = sum(pk[k] * (k - mu)^3 for k in 1:n)
        mean_A[ti] = mu
        var_A[ti] = max(0.0, v)
        skew_A[ti] = v > 1e-12 ? k3 / (v^(3 / 2)) : 0.0

        cdf = cumsum(pk)
        q025[ti] = Float64(something(findfirst(>=(0.025), cdf), n))
        q50[ti] = Float64(something(findfirst(>=(0.50), cdf), n))
        q975[ti] = Float64(something(findfirst(>=(0.975), cdf), n))

        m1 = view(u, (n + 1):(2 * n))
        m2 = view(u, (2 * n + 1):(3 * n))
        mb = sum(m1)
        mb2 = sum(m2)
        mean_B[ti] = mb
        var_B[ti] = max(0.0, mb2 - mb^2)
        cov_AB[ti] = dot(ks, m1) - mu * mb
    end

    return (
        s = sgrid_f,
        P = P,
        A_mean = mean_A,
        A_var = var_A,
        A_std = sqrt.(var_A),
        A_skew = skew_A,
        A_q025 = q025,
        A_q50 = q50,
        A_q975 = q975,
        p_mrca = vec(P[1, :]),
        B_mean = mean_B,
        B_var = var_B,
        B_std = sqrt.(var_B),
        cov_AB = cov_AB,
    )
end

"""
    solve_exact_al_master(n::Int, lambda_fn, sgrid::AbstractVector{<:Real}; reltol=1e-9, abstol=1e-11)

Solve the exact joint Kolmogorov forward master equation on the discrete state
space ``(a, l)`` with ``1 \\le a \\le n``, ``0 \\le l \\le a`` (and augmented moments
for cherries ``C`` and external branch length ``B_{\\text{ext}}``).
"""
function solve_exact_al_master(n::Int, lambda_fn, sgrid::AbstractVector{<:Real};
    reltol::Real = 1e-9, abstol::Real = 1e-11)
    sgrid_f = Float64.(sgrid)
    idx_of = Dict{Tuple{Int,Int},Int}()
    states = Tuple{Int,Int}[]
    for a in 1:n, l in 0:a
        push!(states, (a, l))
        idx_of[(a, l)] = length(states)
    end
    S = length(states)

    out_coeff = zeros(Float64, S)
    in_trans = [Tuple{Int,Float64,Int}[] for _ in 1:S]
    for (i, (a, l)) in enumerate(states)
        a == 1 && continue
        out_coeff[i] = Float64(a * (a - 1))
        if l >= 2
            j = idx_of[(a - 1, l - 2)]
            push!(in_trans[j], (i, Float64(l * (l - 1)), 1))
        end
        if l >= 1 && a - l >= 1
            j = idx_of[(a - 1, l - 1)]
            push!(in_trans[j], (i, Float64(2 * l * (a - l)), 0))
        end
        if a - l >= 2
            j = idx_of[(a - 1, l)]
            push!(in_trans[j], (i, Float64((a - l) * (a - l - 1)), 0))
        end
    end

    u0 = zeros(Float64, 5 * S)
    u0[idx_of[(n, n)]] = 1.0

    function rhs!(du, u, _, s)
        lam = Float64(lambda_fn(s))
        p = view(u, 1:S)
        c1 = view(u, (S + 1):(2 * S))
        c2 = view(u, (2 * S + 1):(3 * S))
        be1 = view(u, (3 * S + 1):(4 * S))
        be2 = view(u, (4 * S + 1):(5 * S))

        dp = view(du, 1:S)
        dc1 = view(du, (S + 1):(2 * S))
        dc2 = view(du, (2 * S + 1):(3 * S))
        dbe1 = view(du, (3 * S + 1):(4 * S))
        dbe2 = view(du, (4 * S + 1):(5 * S))

        @inbounds for j in 1:S
            _, l = states[j]
            ro = lam * out_coeff[j]
            sp = -ro * p[j]
            sc1 = -ro * c1[j]
            sc2 = -ro * c2[j]
            sbe1 = -ro * be1[j] + l * p[j]
            sbe2 = -ro * be2[j] + 2.0 * l * be1[j]
            for (i, coeff, dC) in in_trans[j]
                r = lam * coeff
                sp += r * p[i]
                if dC == 1
                    sc1 += r * (c1[i] + p[i])
                    sc2 += r * (c2[i] + 2.0 * c1[i] + p[i])
                else
                    sc1 += r * c1[i]
                    sc2 += r * c2[i]
                end
                sbe1 += r * be1[i]
                sbe2 += r * be2[i]
            end
            dp[j] = sp
            dc1[j] = sc1
            dc2[j] = sc2
            dbe1[j] = sbe1
            dbe2[j] = sbe2
        end
        return nothing
    end

    prob = ODEProblem(rhs!, u0, (first(sgrid_f), last(sgrid_f)))
    sol = solve(prob, Vern7(); saveat = sgrid_f, reltol = reltol, abstol = abstol)
    SciMLBase.successful_retcode(sol) || error("exact master ODE solve failed: $(sol.retcode)")

    nt = length(sgrid_f)
    a_vals = Float64[st[1] for st in states]
    l_vals = Float64[st[2] for st in states]

    A_mean = zeros(nt); A_var = zeros(nt); A_skew = zeros(nt)
    L_mean = zeros(nt); L_var = zeros(nt); L_skew = zeros(nt)
    cov_AL = zeros(nt)
    C_mean = zeros(nt); C_var = zeros(nt)
    Bext_mean = zeros(nt); Bext_var = zeros(nt)

    for (ti, u) in enumerate(sol.u)
        p = max.(0.0, u[1:S])
        p ./= sum(p)
        muA = dot(a_vals, p)
        muL = dot(l_vals, p)
        vA = sum(p[i] * (a_vals[i] - muA)^2 for i in 1:S)
        vL = sum(p[i] * (l_vals[i] - muL)^2 for i in 1:S)
        k3A = sum(p[i] * (a_vals[i] - muA)^3 for i in 1:S)
        k3L = sum(p[i] * (l_vals[i] - muL)^3 for i in 1:S)
        cAL = sum(p[i] * (a_vals[i] - muA) * (l_vals[i] - muL) for i in 1:S)

        c1 = sum(view(u, (S + 1):(2 * S)))
        c2 = sum(view(u, (2 * S + 1):(3 * S)))
        be1 = sum(view(u, (3 * S + 1):(4 * S)))
        be2 = sum(view(u, (4 * S + 1):(5 * S)))

        A_mean[ti] = muA; A_var[ti] = max(0.0, vA)
        A_skew[ti] = vA > 1e-12 ? k3A / (vA^(3 / 2)) : 0.0
        L_mean[ti] = muL; L_var[ti] = max(0.0, vL)
        L_skew[ti] = vL > 1e-12 ? k3L / (vL^(3 / 2)) : 0.0
        cov_AL[ti] = cAL
        C_mean[ti] = c1; C_var[ti] = max(0.0, c2 - c1^2)
        Bext_mean[ti] = be1; Bext_var[ti] = max(0.0, be2 - be1^2)
    end

    return (
        s = sgrid_f,
        A_mean = A_mean, A_var = A_var, A_std = sqrt.(A_var), A_skew = A_skew,
        L_mean = L_mean, L_var = L_var, L_std = sqrt.(L_var), L_skew = L_skew,
        cov_AL = cov_AL,
        C_mean = C_mean, C_var = C_var, C_std = sqrt.(C_var),
        Bext_mean = Bext_mean, Bext_var = Bext_var, Bext_std = sqrt.(Bext_var),
    )
end

"""
    solve_exact_2deme_alc_master(n1_0::Int, n2_0::Int, F, G, Y, sgrid; reltol=1e-10, abstol=1e-12)

Solve the exact Kolmogorov forward master equation for a constant-rate 2-deme structured
coalescent tracking the full joint Markov state `(a1, a2, l1, l2, c)`.
"""
function solve_exact_2deme_alc_master(n1_0::Int, n2_0::Int,
    F::AbstractMatrix{<:Real}, G::AbstractMatrix{<:Real}, Y::AbstractVector{<:Real},
    sgrid::AbstractVector{<:Real}; reltol::Real = 1e-10, abstol::Real = 1e-12)

    sgrid_f = Float64.(sgrid)
    F_f = Float64.(F); G_f = Float64.(G); Y_f = Float64.(Y)
    w11 = F_f[1, 1] / (Y_f[1]^2)
    w22 = F_f[2, 2] / (Y_f[2]^2)
    w12 = F_f[1, 2] / (Y_f[1] * Y_f[2])
    w21 = F_f[2, 1] / (Y_f[2] * Y_f[1])
    tr1_12 = (F_f[1, 2] + G_f[1, 2]) / Y_f[2]
    tr1_21 = (F_f[2, 1] + G_f[2, 1]) / Y_f[1]

    start_st = (n1_0, n2_0, n1_0, n2_0, 0)
    states = NTuple{5,Int}[start_st]
    st_idx = Dict{NTuple{5,Int},Int}(start_st => 1)
    edges = Vector{Vector{Tuple{Int,Float64}}}()
    push!(edges, Tuple{Int,Float64}[])

    function get_idx!(st::NTuple{5,Int})
        idx = get(st_idx, st, 0)
        if idx == 0
            push!(states, st)
            idx = length(states)
            st_idx[st] = idx
            push!(edges, Tuple{Int,Float64}[])
        end
        return idx
    end

    head = 1
    while head <= length(states)
        a1, a2, l1, l2, c = states[head]
        e_list = edges[head]
        u1 = a1 - l1
        u2 = a2 - l2
        if a1 >= 2 && w11 > 0.0
            l1 >= 2 && push!(e_list, (get_idx!((a1 - 1, a2, l1 - 2, l2, c + 1)), w11 * l1 * (l1 - 1)))
            (l1 >= 1 && u1 >= 1) && push!(e_list, (get_idx!((a1 - 1, a2, l1 - 1, l2, c)), 2.0 * w11 * l1 * u1))
            u1 >= 2 && push!(e_list, (get_idx!((a1 - 1, a2, l1, l2, c)), w11 * u1 * (u1 - 1)))
        end
        if a2 >= 2 && w22 > 0.0
            l2 >= 2 && push!(e_list, (get_idx!((a1, a2 - 1, l1, l2 - 2, c + 1)), w22 * l2 * (l2 - 1)))
            (l2 >= 1 && u2 >= 1) && push!(e_list, (get_idx!((a1, a2 - 1, l1, l2 - 1, c)), 2.0 * w22 * l2 * u2))
            u2 >= 2 && push!(e_list, (get_idx!((a1, a2 - 1, l1, l2, c)), w22 * u2 * (u2 - 1)))
        end
        if a1 >= 1 && a2 >= 1 && w12 > 0.0
            (l1 >= 1 && l2 >= 1) && push!(e_list, (get_idx!((a1, a2 - 1, l1 - 1, l2 - 1, c + 1)), w12 * l1 * l2))
            (l1 >= 1 && u2 >= 1) && push!(e_list, (get_idx!((a1, a2 - 1, l1 - 1, l2, c)), w12 * l1 * u2))
            (u1 >= 1 && l2 >= 1) && push!(e_list, (get_idx!((a1, a2 - 1, l1, l2 - 1, c)), w12 * u1 * l2))
            (u1 >= 1 && u2 >= 1) && push!(e_list, (get_idx!((a1, a2 - 1, l1, l2, c)), w12 * u1 * u2))
        end
        if a2 >= 1 && a1 >= 1 && w21 > 0.0
            (l2 >= 1 && l1 >= 1) && push!(e_list, (get_idx!((a1 - 1, a2, l1 - 1, l2 - 1, c + 1)), w21 * l2 * l1))
            (l2 >= 1 && u1 >= 1) && push!(e_list, (get_idx!((a1 - 1, a2, l1, l2 - 1, c)), w21 * l2 * u1))
            (u2 >= 1 && l1 >= 1) && push!(e_list, (get_idx!((a1 - 1, a2, l1 - 1, l2, c)), w21 * u2 * l1))
            (u2 >= 1 && u1 >= 1) && push!(e_list, (get_idx!((a1 - 1, a2, l1, l2, c)), w21 * u2 * u1))
        end
        if a2 >= 1 && tr1_12 > 0.0
            rj = max(0.0, tr1_12 - w12 * a1)
            if rj > 0.0
                l2 >= 1 && push!(e_list, (get_idx!((a1 + 1, a2 - 1, l1 + 1, l2 - 1, c)), rj * l2))
                u2 >= 1 && push!(e_list, (get_idx!((a1 + 1, a2 - 1, l1, l2, c)), rj * u2))
            end
        end
        if a1 >= 1 && tr1_21 > 0.0
            rj = max(0.0, tr1_21 - w21 * a2)
            if rj > 0.0
                l1 >= 1 && push!(e_list, (get_idx!((a1 - 1, a2 + 1, l1 - 1, l2 + 1, c)), rj * l1))
                u1 >= 1 && push!(e_list, (get_idx!((a1 - 1, a2 + 1, l1, l2, c)), rj * u1))
            end
        end
        head += 1
    end

    ns = length(states)
    out_rate = [sum(r for (_, r) in edges[j]; init = 0.0) for j in 1:ns]
    u0 = zeros(Float64, ns)
    u0[1] = 1.0

    function rhs!(du, u, _, _)
        fill!(du, 0.0)
        @inbounds for j in 1:ns
            pj = u[j]
            pj == 0.0 && continue
            du[j] -= out_rate[j] * pj
            for (to, r) in edges[j]
                du[to] += r * pj
            end
        end
        return nothing
    end

    prob = ODEProblem(rhs!, u0, (first(sgrid_f), last(sgrid_f)))
    sol = solve(prob, Vern7(); saveat = sgrid_f, reltol = reltol, abstol = abstol)
    SciMLBase.successful_retcode(sol) || error("exact master ODE solve failed: $(sol.retcode)")

    nt = length(sgrid_f)
    A_mean = zeros(nt); A_var = zeros(nt)
    A1_mean = zeros(nt); A2_mean = zeros(nt)
    L_mean = zeros(nt); L_var = zeros(nt)
    C_mean = zeros(nt); C_var = zeros(nt)
    for (ti, p) in enumerate(sol.u)
        ma = 0.0; ma2 = 0.0; ma1 = 0.0; ma2_d = 0.0
        ml = 0.0; ml2 = 0.0; mc = 0.0; mc2 = 0.0
        @inbounds for j in 1:ns
            pj = p[j]
            a1, a2, l1, l2, c = states[j]
            at = a1 + a2; lt = l1 + l2
            ma += at * pj; ma2 += (at * at) * pj
            ma1 += a1 * pj; ma2_d += a2 * pj
            ml += lt * pj; ml2 += (lt * lt) * pj
            mc += c * pj; mc2 += (c * c) * pj
        end
        A_mean[ti] = ma; A_var[ti] = max(0.0, ma2 - ma^2)
        A1_mean[ti] = ma1; A2_mean[ti] = ma2_d
        L_mean[ti] = ml; L_var[ti] = max(0.0, ml2 - ml^2)
        C_mean[ti] = mc; C_var[ti] = max(0.0, mc2 - mc^2)
    end
    return (
        s = sgrid_f, nstates = ns,
        A_mean = A_mean, A_var = A_var, A1_mean = A1_mean, A2_mean = A2_mean,
        L_mean = L_mean, L_var = L_var,
        C_mean = C_mean, C_var = C_var,
    )
end

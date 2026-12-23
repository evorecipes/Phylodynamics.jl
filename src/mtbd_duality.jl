# ==============================================================================
# mtbd_duality.jl
# General Multi-Type Birth-Death-Migration-Sampling (MTBD), Nonlinear
# Reaction-Network MTBD/SAASI, and Exact Algebraic Verification of the
# Volz (2012) Structured Coalescent <-> SAASI/MTBD Duality Theorem.
# ==============================================================================

"""
    MTBDParams

Parameters for a general Multi-Type Birth-Death-Migration-Sampling (MTBD) process with
both within-deme (`lambda[i,i]`) and cross-deme (`lambda[i,j]`, `i != j`) transmission,
per-lineage migration `Q` (`Q[i,j]` = rate `i -> j`, row sums 0), natural removal `mu`,
continuous sampling-with-removal `psi`, contemporaneous sampling probabilities `rho` at
present (`s = 0`), and root prior `root_prior`.
"""
struct MTBDParams
    states::Vector{String}
    lambda::Matrix{Float64}
    Q::Matrix{Float64}
    mu::Vector{Float64}
    psi::Vector{Float64}
    rho::Vector{Float64}
    root_prior::Vector{Float64}
end

function MTBDParams(
    states::AbstractVector{<:AbstractString},
    lambda::AbstractMatrix{<:Real},
    Q::AbstractMatrix{<:Real},
    mu::AbstractVector{<:Real},
    psi::AbstractVector{<:Real};
    rho::AbstractVector{<:Real} = zeros(Float64, length(states)),
    root_prior::Union{Nothing,AbstractVector{<:Real}} = nothing
)
    m = length(states)
    size(lambda) == (m, m) || throw(DimensionMismatch("lambda must be $m × $m"))
    size(Q) == (m, m) || throw(DimensionMismatch("Q must be $m × $m"))
    length(mu) == m && length(psi) == m && length(rho) == m ||
        throw(DimensionMismatch("mu, psi, rho must have length $m"))
    any(x -> x < 0, lambda) && throw(ArgumentError("lambda entries must be non-negative"))
    any(x -> x < 0, mu) && throw(ArgumentError("mu entries must be non-negative"))
    any(x -> x < 0, psi) && throw(ArgumentError("psi entries must be non-negative"))
    any(x -> x < 0 || x > 1, rho) && throw(ArgumentError("rho entries must lie in [0, 1]"))
    Qm = Matrix{Float64}(Q)
    for i in 1:m
        Qm[i, i] = 0.0
        for j in 1:m
            i != j && Qm[i, j] < 0 && throw(ArgumentError("Off-diagonal Q entries must be non-negative"))
        end
        Qm[i, i] = -sum(Qm[i, :])
    end
    rp = root_prior === nothing ? fill(1.0 / m, m) : Float64.(collect(root_prior))
    (length(rp) == m && all(x -> x >= 0, rp) && abs(sum(rp) - 1.0) <= 1e-6) ||
        throw(ArgumentError("root_prior must be a probability vector of length $m"))
    return MTBDParams(String.(collect(states)), Matrix{Float64}(lambda), Qm,
                      Float64.(collect(mu)), Float64.(collect(psi)),
                      Float64.(collect(rho)), rp)
end

MTBDParams(p::SAASIParams, Q::AbstractMatrix{<:Real}; rho::AbstractVector{<:Real} = zeros(Float64, length(p.states))) =
    MTBDParams(p.states, Matrix(Diagonal(p.lambda)), Q, p.mu, p.psi; rho = rho, root_prior = p.root_prior)

# Solve backward extinction ODE E(s) on [0, t_max] for general constant-rate MTBD
function _mtbd_solve_E(
    lambda::AbstractMatrix{T},
    Q::AbstractMatrix{T},
    mu::AbstractVector{T},
    psi::AbstractVector{T},
    rho::AbstractVector{<:Real},
    t_max::Float64
) where {T<:Real}
    m = length(mu)
    E0 = T[one(T) - T(rho[i]) for i in 1:m]
    t_end = max(t_max, 1e-9)
    function rhs!(dE, E, _, _)
        @inbounds for i in 1:m
            Ei = E[i]
            lam_sum = zero(T)
            lam_prod = zero(T)
            q_mig = zero(T)
            for j in 1:m
                lij = lambda[i, j]
                lam_sum += lij
                lam_prod += lij * Ei * E[j]
                if j != i
                    q_mig += Q[i, j] * (E[j] - Ei)
                end
            end
            dE[i] = mu[i] - (lam_sum + mu[i] + psi[i]) * Ei + lam_prod + q_mig
        end
        return nothing
    end
    prob = ODEProblem(rhs!, E0, (0.0, t_end))
    return solve(prob, Tsit5(); reltol = 1e-12, abstol = 1e-13)
end

# General MTBD branch generator M(s) for dD/ds = M(s) * D
function _mtbd_branch_M!(
    M::Matrix{T},
    Et::AbstractVector{<:Real},
    lambda::AbstractMatrix{T},
    Q::AbstractMatrix{T},
    mu::AbstractVector{T},
    psi::AbstractVector{T}
) where {T<:Real}
    m = length(mu)
    @inbounds for i in 1:m
        Ei = T(Et[i])
        diag_val = -(mu[i] + psi[i])
        for j in 1:m
            lij = lambda[i, j]
            if j == i
                diag_val += (T(2) * Ei - one(T)) * lij
            else
                Ej = T(Et[j])
                qij = Q[i, j]
                M[i, j] = lij * Ei + qij
                diag_val += lij * (Ej - one(T)) - qij
            end
        end
        M[i, i] = diag_val
    end
    return M
end

# Adaptive boundary-layer subdivision monitoring the FULL MTBD branch generator M(E(t))
# (capturing both diagonal and off-diagonal cross-deme λ_ij E_j variation).
function _mtbd_adaptive_intervals(
    sol_E,
    lambda_p::Matrix{Float64},
    Q_p::Matrix{Float64},
    mu_p::Vector{Float64},
    psi_p::Vector{Float64},
    tc::Float64,
    tp::Float64,
    bds_scale::Float64;
    dM_tol::Float64 = 0.04,
    hdM_tol::Float64 = 0.01,
    curv_tol::Float64 = 2e-4,
    max_depth::Int = 16
)
    m = length(mu_p)
    Ma = Matrix{Float64}(undef, m, m)
    Mm = Matrix{Float64}(undef, m, m)
    Mb = Matrix{Float64}(undef, m, m)
    Mq = Matrix{Float64}(undef, m, m)
    Ea = Vector{Float64}(undef, m)
    Em = Vector{Float64}(undef, m)
    Eb = Vector{Float64}(undef, m)
    Eq = Vector{Float64}(undef, m)
    intervals = Tuple{Float64, Float64, Bool}[]
    stack = Tuple{Float64, Float64, Int}[(tc, tp, 0)]
    while !isempty(stack)
        a, b, depth = pop!(stack)
        h = b - a
        mid = 0.5 * (a + b)
        ea_r = sol_E(a); em_r = sol_E(mid); eb_r = sol_E(b)
        @inbounds for i in 1:m
            Ea[i] = Float64(_primal_val(ea_r[i]))
            Em[i] = Float64(_primal_val(em_r[i]))
            Eb[i] = Float64(_primal_val(eb_r[i]))
        end
        _mtbd_branch_M!(Ma, Ea, lambda_p, Q_p, mu_p, psi_p)
        _mtbd_branch_M!(Mm, Em, lambda_p, Q_p, mu_p, psi_p)
        _mtbd_branch_M!(Mb, Eb, lambda_p, Q_p, mu_p, psi_p)
        dM = 0.0
        curv = 0.0
        @inbounds for i in 1:m
            r_am = 0.0; r_mb = 0.0; r_ab = 0.0; r_cv = 0.0
            for j in 1:m
                r_am += abs(Mm[i, j] - Ma[i, j])
                r_mb += abs(Mb[i, j] - Mm[i, j])
                r_ab += abs(Mb[i, j] - Ma[i, j])
                r_cv += abs(Ma[i, j] - 2.0 * Mm[i, j] + Mb[i, j])
            end
            dm_i = max(r_am, r_mb, r_ab)
            dm_i > dM && (dM = dm_i)
            r_cv > curv && (curv = r_cv)
        end
        if dM < 1e-11 && depth == 0 && h * bds_scale > 1.0
            for tq in (a + 0.25 * h, a + 0.75 * h)
                eq_r = sol_E(tq)
                @inbounds for i in 1:m; Eq[i] = Float64(_primal_val(eq_r[i])); end
                _mtbd_branch_M!(Mq, Eq, lambda_p, Q_p, mu_p, psi_p)
                @inbounds for i in 1:m
                    rq = 0.0
                    for j in 1:m
                        rq += abs(Mq[i, j] - Mm[i, j])
                    end
                    rq > dM && (dM = rq)
                end
            end
        end
        if dM < 1e-11
            push!(intervals, (a, b, true))
        elseif depth >= max_depth || (dM <= dM_tol && h * dM <= hdM_tol && curv <= curv_tol)
            push!(intervals, (a, b, false))
        else
            push!(stack, (mid, b, depth + 1))
            push!(stack, (a, mid, depth + 1))
        end
    end
    return intervals
end

# Propagate general MTBD branch [tc, tp] using adaptive 4th-order Gauss-Legendre Magnus
function _mtbd_branch_propagator(
    sol_E,
    tc::Float64,
    tp::Float64,
    lambda::AbstractMatrix{T},
    Q::AbstractMatrix{T},
    mu::AbstractVector{T},
    psi::AbstractVector{T}
) where {T<:Real}
    m = length(mu)
    dt_total = tp - tc
    if dt_total <= 0.0
        return Matrix{T}(I, m, m), zero(T)
    end
    lam_p = Float64[_primal_val(lambda[i, j]) for i in 1:m, j in 1:m]
    Q_p = Float64[_primal_val(Q[i, j]) for i in 1:m, j in 1:m]
    mu_p = Float64[_primal_val(mu[i]) for i in 1:m]
    psi_p = Float64[_primal_val(psi[i]) for i in 1:m]
    lam_eff = Float64[sum(lam_p[i, j] for j in 1:m) for i in 1:m]
    bds_scale = maximum(lam_eff[i] + mu_p[i] + psi_p[i] for i in 1:m)
    intervals = _mtbd_adaptive_intervals(sol_E, lam_p, Q_p, mu_p, psi_p, tc, tp, bds_scale)
    c1 = 0.5 - sqrt(3.0) / 6.0
    c2 = 0.5 + sqrt(3.0) / 6.0
    a_comm = sqrt(3.0) / 12.0
    M1 = zeros(T, m, m)
    M2 = zeros(T, m, m)
    Omega = zeros(T, m, m)
    P_tot = Matrix{T}(I, m, m)
    log_shift = zero(T)
    for (ta, tb, is_flat) in intervals
        h = tb - ta
        if is_flat
            _mtbd_branch_M!(M1, sol_E(0.5 * (ta + tb)), lambda, Q, mu, psi)
            @. Omega = T(h) * M1
        else
            t1 = ta + c1 * h
            t2 = ta + c2 * h
            _mtbd_branch_M!(M1, sol_E(t1), lambda, Q, mu, psi)
            _mtbd_branch_M!(M2, sol_E(t2), lambda, Q, mu, psi)
            @. Omega = (T(0.5 * h)) * (M1 + M2)
            comm_scale = T(a_comm * h * h)
            Omega .+= comm_scale .* (M2 * M1 - M1 * M2)
        end
        Ek, ls_k = _saasi_expm_scaled(Omega, 1.0)
        P_tot = Ek * P_tot
        log_shift += ls_k
        mx = maximum(abs, P_tot)
        if mx > 0.0 && isfinite(mx) && (mx < 1e-100 || mx > 1e100)
            P_tot ./= mx
            log_shift += log(mx)
        end
    end
    return P_tot, log_shift
end

"""
    mtbd_ace(tree::PhyloTree, tip_states::AbstractVector{<:AbstractString}, params::MTBDParams;
             contemporaneous_tol=1e-9) -> NamedTuple

Exact post-order likelihood and adjoint pre-order marginal ancestral state reconstruction
under a general Multi-Type Birth-Death-Migration-Sampling (MTBD) model supporting both
within-deme (`lambda[i,i]`) and cross-deme (`lambda[i,j]`) transmission as well as migration `Q`
and continuous (`psi`) or contemporaneous (`rho`) sampling.
"""
function mtbd_ace(
    tree::PhyloTree,
    tip_states::AbstractVector{<:AbstractString},
    params::MTBDParams;
    contemporaneous_tol::Float64 = 1e-9
)
    m = length(params.states)
    state_idx = Dict(s => i for (i, s) in enumerate(params.states))
    ntip = ntips(tree)
    ntot = ntotal_nodes(tree)
    length(tip_states) == ntip || throw(DimensionMismatch("length(tip_states) != ntips"))
    tip_s = [state_idx[String(s)] for s in tip_states]

    # Node heights measured backward from most recent tip (s = 0 at present)
    n_times_root = compute_node_times_from_root(tree.edge, tree.edge_length, ntip, tree.nnode)
    max_t = maximum(n_times_root[1:ntip])
    heights = max_t .- n_times_root
    t_root = heights[root_node(tree)]

    sol_E = _mtbd_solve_E(params.lambda, params.Q, params.mu, params.psi, params.rho, t_root)

    # Build child adjacency & post-order traversal
    children = [Int[] for _ in 1:ntot]
    parent_of = zeros(Int, ntot)
    for e in 1:size(tree.edge, 1)
        p = tree.edge[e, 1]
        c = tree.edge[e, 2]
        push!(children[p], c)
        parent_of[c] = p
    end
    r = root_node(tree)
    order = Int[]
    stack = [r]
    while !isempty(stack)
        u = pop!(stack)
        push!(order, u)
        for c in children[u]
            push!(stack, c)
        end
    end
    post = reverse(order)

    # Post-order pass with log-scaling
    D_node = zeros(Float64, m, ntot)
    D_top = zeros(Float64, m, ntot)
    P_edge = Vector{Matrix{Float64}}(undef, ntot)
    log_scale = 0.0

    for u in post
        if isempty(children[u])
            st = tip_s[u]
            hu = heights[u]
            samp_wt = (hu <= contemporaneous_tol && params.rho[st] > 0.0) ? params.rho[st] : params.psi[st]
            D_node[st, u] = samp_wt
        else
            length(children[u]) == 2 || throw(ArgumentError("mtbd_ace requires a bifurcating tree"))
            c1, c2 = children[u][1], children[u][2]
            d1 = view(D_top, :, c1)
            d2 = view(D_top, :, c2)
            for i in 1:m
                acc = 2.0 * params.lambda[i, i] * d1[i] * d2[i]
                for j in 1:m
                    j == i && continue
                    lij = params.lambda[i, j]
                    if lij > 0.0
                        acc += lij * (d1[i] * d2[j] + d1[j] * d2[i])
                    end
                end
                D_node[i, u] = acc
            end
        end
        sc = sum(view(D_node, :, u))
        if sc > 0.0 && isfinite(sc)
            D_node[:, u] ./= sc
            log_scale += log(sc)
        end
        p = parent_of[u]
        if p != 0
            Pe, ls_e = _mtbd_branch_propagator(sol_E, heights[u], heights[p],
                                               params.lambda, params.Q, params.mu, params.psi)
            P_edge[u] = Pe
            log_scale += ls_e
            v = Pe * view(D_node, :, u)
            sc_e = sum(v)
            if sc_e > 0.0 && isfinite(sc_e)
                v ./= sc_e
                log_scale += log(sc_e)
            end
            D_top[:, u] = v
        end
    end

    root_wt = dot(params.root_prior, view(D_node, :, r))
    loglik = log_scale + (root_wt > 0.0 ? log(root_wt) : -Inf)

    # Exact adjoint pre-order downward pass
    U_node = zeros(Float64, m, ntot)
    U_node[:, r] = params.root_prior ./ max(sum(params.root_prior), 1e-300)
    for u in order
        isempty(children[u]) && continue
        c1, c2 = children[u][1], children[u][2]
        uu = view(U_node, :, u)
        d1 = view(D_top, :, c1)
        d2 = view(D_top, :, c2)
        # Exact derivative of merge D_node[i, u] wrt D_top[:, c1] and D_top[:, c2]
        v_to_c1 = zeros(Float64, m)
        v_to_c2 = zeros(Float64, m)
        for i in 1:m
            ui = uu[i]
            ui == 0.0 && continue
            v_to_c1[i] += ui * 2.0 * params.lambda[i, i] * d2[i]
            v_to_c2[i] += ui * 2.0 * params.lambda[i, i] * d1[i]
            for j in 1:m
                j == i && continue
                lij = params.lambda[i, j]
                lij == 0.0 && continue
                v_to_c1[i] += ui * lij * d2[j]
                v_to_c1[j] += ui * lij * d2[i]
                v_to_c2[j] += ui * lij * d1[i]
                v_to_c2[i] += ui * lij * d1[j]
            end
        end
        u1 = transpose(P_edge[c1]) * v_to_c1
        s1 = sum(u1)
        U_node[:, c1] = s1 > 0.0 ? (u1 ./ s1) : fill(1.0 / m, m)
        u2 = transpose(P_edge[c2]) * v_to_c2
        s2 = sum(u2)
        U_node[:, c2] = s2 > 0.0 ? (u2 ./ s2) : fill(1.0 / m, m)
    end

    node_probs = zeros(Float64, ntot, m)
    for u in 1:ntot
        post_u = view(U_node, :, u) .* view(D_node, :, u)
        su = sum(post_u)
        node_probs[u, :] = su > 0.0 ? (post_u ./ su) : fill(1.0 / m, m)
    end

    return (
        loglik = loglik,
        node_probs = node_probs,
        root_probs = vec(node_probs[r, :]),
        heights = heights,
        sol_E = sol_E,
        D_node = D_node,
        P_edge = P_edge,
    )
end

"""
    verify_volz_mtbd_duality(tree::PhyloTree, tip_states::AbstractVector{<:AbstractString},
                             params::MTBDParams, y0::AbstractVector{<:Real};
                             origin_pad=0.5, contemporaneous_tol=1e-9) -> NamedTuple

Numerically verify the exact algebraic Volz (2012) Structured Coalescent <-> SAASI/MTBD
Duality Theorem on `tree` for any linear multi-type birth-death-migration-sampling model:

1. **LTT Identity:** `Y_i(s) * (1 - E_i(s)) == A_i^MF(s)`, where `A^MF(s)` solves Volz's
   deterministic lineage-through-time ODE with continuous sampling flux `+psi_i * Y_i(s)`.
2. **Branch & Node Tilting Identity:** Tilting `p_tilde_u(s) = Y(s) .* D_u(s)` satisfies
   Volz's marginal structured coalescent branch ODE (with `1 - E_k(s)` replacing `A_k/Y_k`)
   and Volz's exact coalescent merge `sum_j (F_{ij}/(Y_i Y_j)) (p_{u,i} p_{v,j} + p_{u,j} p_{v,i})`.
3. **Exact Log-Likelihood Decomposition:** `ll_MTBD == ll_tilted_SC` to ODE tolerance,
   explicitly breaking out Volz node factors, mean-field survival integral, tip sampling
   terms `log(psi_k Y_k(s_v))`, and root prevalence weighting `pi_k / Y_k(s_root)`.
4. **Comparison to Empirical Volz `:SC`:** Evaluates `colik_pik_fgy` and `ace(..., likelihood=:SC)`
   on the exact deterministic `TFGY` of the same process to quantify the finite-tree coupling
   difference between `A_k(s)/Y_k(s)` and `1 - E_k(s)`.
"""
function verify_volz_mtbd_duality(
    tree::PhyloTree,
    tip_states::AbstractVector{<:AbstractString},
    params::MTBDParams,
    y0::AbstractVector{<:Real};
    origin_pad::Float64 = 0.5,
    contemporaneous_tol::Float64 = 1e-9,
    tfgy_res::Int = 400
)
    m = length(params.states)
    length(y0) == m || throw(DimensionMismatch("length(y0) != $m"))
    ntip = ntips(tree)
    ntot = ntotal_nodes(tree)
    state_idx = Dict(s => i for (i, s) in enumerate(params.states))
    tip_s = [state_idx[String(s)] for s in tip_states]

    # Run exact MTBD reference
    mtbd_res = mtbd_ace(tree, tip_states, params; contemporaneous_tol = contemporaneous_tol)
    heights = mtbd_res.heights
    r = root_node(tree)
    t_root = heights[r]
    T_horizon = t_root + origin_pad

    # 1. Forward deterministic prevalence Y(t) on [0, T_horizon]
    function y_rhs!(dY, Y, _, _)
        @inbounds for i in 1:m
            acc = (params.lambda[i, i] - params.mu[i] - params.psi[i]) * Y[i]
            for j in 1:m
                j == i && continue
                acc += params.lambda[j, i] * Y[j] + params.Q[j, i] * Y[j] - params.Q[i, j] * Y[i]
            end
            dY[i] = acc
        end
        return nothing
    end
    sol_Y = solve(ODEProblem(y_rhs!, Float64.(collect(y0)), (0.0, T_horizon)), Tsit5();
                  reltol = 1e-12, abstol = 1e-13)
    Y_at_s(s::Float64) = sol_Y(T_horizon - s)

    # 2. Volz deterministic LTT ODE A^MF(s) backward on [0, t_root]
    Y_present = Y_at_s(0.0)
    A0 = [params.rho[i] * Y_present[i] for i in 1:m]
    function volz_ltt_rhs!(dA, A, _, s)
        Ys = Y_at_s(s)
        p = [A[i] / max(Ys[i], 1e-30) for i in 1:m]
        @inbounds for i in 1:m
            acc = params.psi[i] * Ys[i]
            for j in 1:m
                Fji = params.lambda[j, i] * Ys[j]
                acc -= Fji * p[i] * p[j]
            end
            for j in 1:m
                j == i && continue
                Fij = params.lambda[i, j] * Ys[i]
                Fji = params.lambda[j, i] * Ys[j]
                Gij = params.Q[i, j] * Ys[i]
                Gji = params.Q[j, i] * Ys[j]
                acc += (Fij * (1.0 - p[i]) + Gij) * p[j] - (Fji * (1.0 - p[j]) + Gji) * p[i]
            end
            dA[i] = acc
        end
        return nothing
    end
    sol_AMF = solve(ODEProblem(volz_ltt_rhs!, A0, (0.0, max(t_root, 1e-9))), Tsit5();
                    reltol = 1e-12, abstol = 1e-13)

    # Check exact LTT identity: Y_i(s)*(1 - E_i(s)) == A_i^MF(s)
    s_grid = collect(range(0.0, t_root; length = 201))
    ltt_max_abs = 0.0
    ltt_max_rel = 0.0
    for s in s_grid
        Ys = Y_at_s(s)
        Es = mtbd_res.sol_E(s)
        As = sol_AMF(s)
        for i in 1:m
            lhs = Ys[i] * (1.0 - Es[i])
            err = abs(lhs - As[i])
            ltt_max_abs = max(ltt_max_abs, err)
            ltt_max_rel = max(ltt_max_rel, err / max(abs(lhs), 1.0))
        end
    end

    # 3. Direct Bayes-tilted Volz SC peeling:
    #    d(p_tilde_i)/ds = sum_{j!=i} [ ((F_{ij} E_i + G_{ij})/Y_j) p_tilde_j - ((F_{ji} E_j + G_{ji})/Y_i) p_tilde_i ]
    #                      - [ sum_j ((F_{ij} + F_{ji})/Y_i) (1 - E_j) ] p_tilde_i
    children = [Int[] for _ in 1:ntot]
    parent_of = zeros(Int, ntot)
    for e in 1:size(tree.edge, 1)
        p_n = tree.edge[e, 1]; c_n = tree.edge[e, 2]
        push!(children[p_n], c_n); parent_of[c_n] = p_n
    end
    order = Int[]; stack = [r]
    while !isempty(stack)
        u = pop!(stack); push!(order, u)
        for c in children[u]; push!(stack, c); end
    end
    post = reverse(order)

    p_node = zeros(Float64, m, ntot)
    p_top = zeros(Float64, m, ntot)
    node_merge_sum = 0.0
    survival_sum = 0.0
    tip_sampling_sum = 0.0

    function propagate_tilted_branch(p_start::Vector{Float64}, hc::Float64, hp::Float64)
        hp <= hc && return copy(p_start), 0.0
        function rhs_pt!(dp, p, _, s)
            Ys = Y_at_s(s)
            Es = mtbd_res.sol_E(s)
            @inbounds for i in 1:m
                Yi = Ys[i]
                Ei = Es[i]
                acc = 0.0
                haz = 0.0
                for j in 1:m
                    Yj = Ys[j]
                    Ej = Es[j]
                    Fij = params.lambda[i, j] * Yi
                    Fji = params.lambda[j, i] * Yj
                    haz += ((Fij + Fji) / Yi) * (1.0 - Ej)
                    if j != i
                        Gij = params.Q[i, j] * Yi
                        Gji = params.Q[j, i] * Yj
                        acc += ((Fij * Ei + Gij) / Yj) * p[j] - ((Fji * Ej + Gji) / Yi) * p[i]
                    end
                end
                dp[i] = acc - haz * p[i]
            end
            return nothing
        end
        sol_b = solve(ODEProblem(rhs_pt!, p_start, (hc, hp)), Tsit5();
                      reltol = 1e-12, abstol = 1e-13)
        v = sol_b(hp)
        sc = sum(v)
        return (sc > 0.0 ? v ./ sc : fill(1.0 / m, m)), (sc > 0.0 ? log(sc) : -Inf)
    end

    for u in post
        hu = heights[u]
        Yu = Y_at_s(hu)
        if isempty(children[u])
            st = tip_s[u]
            samp_wt = (hu <= contemporaneous_tol && params.rho[st] > 0.0) ? params.rho[st] : params.psi[st]
            p_node[st, u] = 1.0
            tip_sampling_sum += log(samp_wt * Yu[st])
        else
            c1, c2 = children[u][1], children[u][2]
            pu = view(p_top, :, c1)
            pv = view(p_top, :, c2)
            # Exact Volz (2012) coalescent node merge!
            pa = zeros(Float64, m)
            for i in 1:m
                Yi = Yu[i]
                acc = 0.0
                for j in 1:m
                    Fij = params.lambda[i, j] * Yi
                    Fij == 0.0 && continue
                    acc += (Fij / (Yi * Yu[j])) * (pu[i] * pv[j] + pu[j] * pv[i])
                end
                pa[i] = acc
            end
            corate = sum(pa)
            p_node[:, u] = pa ./ corate
            node_merge_sum += log(corate)
        end
        pn = parent_of[u]
        if pn != 0
            v_top, l_surv = propagate_tilted_branch(p_node[:, u], hu, heights[pn])
            p_top[:, u] = v_top
            survival_sum += l_surv
        end
    end

    Y_root = Y_at_s(t_root)
    root_term = log(sum(params.root_prior[k] * p_node[k, r] / Y_root[k] for k in 1:m))
    ll_tilted_sc = node_merge_sum + survival_sum + tip_sampling_sum + root_term

    # Compare tilted-SC vs MTBD normalized post-order probabilities at every node:
    # p_node[:, u] should equal (Y(h_u) .* D_node[:, u]) / sum(Y(h_u) .* D_node[:, u])
    post_tilted_max_err = 0.0
    for u in 1:ntot
        Yu = Y_at_s(heights[u])
        ref = Yu .* view(mtbd_res.D_node, :, u)
        ref ./= sum(ref)
        post_tilted_max_err = max(post_tilted_max_err, maximum(abs.(ref .- view(p_node, :, u))))
    end

    # 4. Also evaluate empirical Volz :SC on the exact same deterministic TFGY
    t_grid_dec = collect(range(T_horizon, 0.0; length = tfgy_res))
    Fs_vec = Vector{Matrix{Float64}}(undef, tfgy_res)
    Gs_vec = Vector{Matrix{Float64}}(undef, tfgy_res)
    Ys_vec = Vector{Vector{Float64}}(undef, tfgy_res)
    Ds_vec = Vector{Vector{Float64}}(undef, tfgy_res)
    for idx in 1:tfgy_res
        Yt = sol_Y(t_grid_dec[idx])
        F_m = zeros(Float64, m, m)
        G_m = zeros(Float64, m, m)
        for i in 1:m, j in 1:m
            F_m[i, j] = params.lambda[i, j] * Yt[i]
            if j != i
                G_m[i, j] = params.Q[i, j] * Yt[i]
            end
        end
        Fs_vec[idx] = F_m
        Gs_vec[idx] = G_m
        Ys_vec[idx] = collect(Yt)
        Ds_vec[idx] = [params.mu[i] * Yt[i] for i in 1:m]
    end
    tfgy = TFGY(t_grid_dec, Fs_vec, Gs_vec, Ys_vec, Ds_vec, copy(params.states))
    ssts = zeros(Float64, ntip, m)
    for i in 1:ntip
        ssts[i, tip_s[i]] = 1.0
    end
    stimes = [T_horizon - heights[i] for i in 1:ntip]
    bdt = DatedTree(tree; sampleTimes = stimes, sampleStates = ssts, demes = params.states)
    ll_volz_sc = colik_pik_fgy(bdt, tfgy; likelihood = :SC, finite_sample_F = true,
                               forgiveAgtY = 1.0, AgtY_penalty = 0.0)
    bdt_ace_sc = ace(bdt, tfgy; likelihood = :SC, conditioned = true,
                     forgiveAgtY = 1.0, AgtY_penalty = 0.0)

    return (
        ltt_max_abs_err = ltt_max_abs,
        ltt_max_rel_err = ltt_max_rel,
        post_tilted_max_err = post_tilted_max_err,
        ll_mtbd = mtbd_res.loglik,
        ll_tilted_sc = ll_tilted_sc,
        loglik_duality_err = abs(mtbd_res.loglik - ll_tilted_sc),
        decomposition = (
            node_merge_sum = node_merge_sum,
            mtbd_survival_sum = survival_sum,
            tip_sampling_sum = tip_sampling_sum,
            root_prevalence_term = root_term,
        ),
        ll_volz_sc = ll_volz_sc,
        mtbd_node_probs = mtbd_res.node_probs,
        volz_sc_node_probs = Matrix(transpose(bdt_ace_sc.acestates)),
        tfgy = tfgy,
    )
end

"""
    nonlinear_mtbd_ace(tree::PhyloTree, tip_states::AbstractVector{<:AbstractString},
                       tfgy::TFGY, mu::AbstractVector{<:Real}, psi::AbstractVector{<:Real};
                       rho=zeros(length(mu)), root_prior=nothing, min_y=1e-6,
                       contemporaneous_tol=1e-9) -> NamedTuple

Nonlinear reaction-network generalization of SAASI / MTBD derived from the Volz–MTBD
Bayes-tilting duality. Extracts time-varying per-lineage transmission rates
`lambda_{ij}(s) = F_{ij}(s)/Y_i(s)` and migration rates `q_{ij}(s) = G_{ij}(s)/Y_i(s)`
from any nonlinear compartmental `TFGY`, solves the non-autonomous Riccati extinction ODE
`E(s)`, propagates branches with 4th-order Gauss-Legendre Magnus integration, and returns
exact adjoint marginal ancestral posteriors and tree log-likelihood.
"""
function nonlinear_mtbd_ace(
    tree::PhyloTree,
    tip_states::AbstractVector{<:AbstractString},
    tfgy::TFGY,
    mu::AbstractVector{<:Real},
    psi::AbstractVector{<:Real};
    rho::AbstractVector{<:Real} = zeros(Float64, length(mu)),
    root_prior::Union{Nothing,AbstractVector{<:Real}} = nothing,
    min_y::Float64 = 1e-6,
    contemporaneous_tol::Float64 = 1e-9,
    n_sub::Int = 8
)
    m = length(tfgy.demes)
    state_idx = Dict(s => i for (i, s) in enumerate(tfgy.demes))
    ntip = ntips(tree)
    ntot = ntotal_nodes(tree)
    tip_s = [state_idx[String(s)] for s in tip_states]
    rp = root_prior === nothing ? fill(1.0 / m, m) : Float64.(collect(root_prior))
    mu_v = Float64.(collect(mu))
    psi_v = Float64.(collect(psi))
    rho_v = Float64.(collect(rho))

    n_times_root = compute_node_times_from_root(tree.edge, tree.edge_length, ntip, tree.nnode)
    max_t = maximum(n_times_root[1:ntip])
    heights = max_t .- n_times_root
    r = root_node(tree)
    t_root = heights[r]

    function rates_at_s(s::Float64)
        F, G, Y = _fgy_at_height_linear(tfgy, s)
        lam = zeros(Float64, m, m)
        Qm = zeros(Float64, m, m)
        @inbounds for i in 1:m
            Yi = max(Float64(Y[i]), min_y)
            qsum = 0.0
            for j in 1:m
                lam[i, j] = max(0.0, Float64(F[i, j]) / Yi)
                if j != i
                    qij = max(0.0, Float64(G[i, j]) / Yi)
                    Qm[i, j] = qij
                    qsum += qij
                end
            end
            Qm[i, i] = -qsum
        end
        return lam, Qm
    end

    # Non-autonomous Riccati extinction ODE E(s)
    E0 = [1.0 - rho_v[i] for i in 1:m]
    function e_rhs!(dE, E, _, s)
        lam, Qm = rates_at_s(s)
        @inbounds for i in 1:m
            Ei = E[i]
            ls = 0.0; lp = 0.0; qm = 0.0
            for j in 1:m
                lij = lam[i, j]
                ls += lij
                lp += lij * Ei * E[j]
                if j != i
                    qm += Qm[i, j] * (E[j] - Ei)
                end
            end
            dE[i] = mu_v[i] - (ls + mu_v[i] + psi_v[i]) * Ei + lp + qm
        end
        return nothing
    end
    sol_E = solve(ODEProblem(e_rhs!, E0, (0.0, max(t_root, 1e-9))), Tsit5();
                  reltol = 1e-10, abstol = 1e-11)

    gl_c1 = 0.5 - sqrt(3.0) / 6.0
    gl_c2 = 0.5 + sqrt(3.0) / 6.0
    a_comm = sqrt(3.0) / 12.0
    function branch_prop(hc::Float64, hp::Float64)
        hp <= hc && return Matrix{Float64}(I, m, m), 0.0
        K = max(1, n_sub)
        h = (hp - hc) / K
        M1 = zeros(Float64, m, m)
        M2 = zeros(Float64, m, m)
        P_tot = Matrix{Float64}(I, m, m)
        log_shift = 0.0
        for k in 1:K
            ta = hc + (k - 1) * h
            t1 = ta + gl_c1 * h
            t2 = ta + gl_c2 * h
            lam1, Q1 = rates_at_s(t1)
            lam2, Q2 = rates_at_s(t2)
            _mtbd_branch_M!(M1, sol_E(t1), lam1, Q1, mu_v, psi_v)
            _mtbd_branch_M!(M2, sol_E(t2), lam2, Q2, mu_v, psi_v)
            Omega = (0.5 * h) .* (M1 .+ M2) .+ (a_comm * h * h) .* (M2 * M1 - M1 * M2)
            Ek, ls_k = _saasi_expm_scaled(Omega, 1.0)
            P_tot = Ek * P_tot
            log_shift += ls_k
        end
        return P_tot, log_shift
    end

    children = [Int[] for _ in 1:ntot]
    parent_of = zeros(Int, ntot)
    for e in 1:size(tree.edge, 1)
        p_n = tree.edge[e, 1]; c_n = tree.edge[e, 2]
        push!(children[p_n], c_n); parent_of[c_n] = p_n
    end
    order = Int[]; stack = [r]
    while !isempty(stack)
        u = pop!(stack); push!(order, u)
        for c in children[u]; push!(stack, c); end
    end
    post = reverse(order)

    D_node = zeros(Float64, m, ntot)
    D_top = zeros(Float64, m, ntot)
    P_edge = Vector{Matrix{Float64}}(undef, ntot)
    lam_at_node = Vector{Matrix{Float64}}(undef, ntot)
    log_scale = 0.0

    for u in post
        hu = heights[u]
        if isempty(children[u])
            st = tip_s[u]
            samp_wt = (hu <= contemporaneous_tol && rho_v[st] > 0.0) ? rho_v[st] : psi_v[st]
            D_node[st, u] = samp_wt
        else
            lam_u, _ = rates_at_s(hu)
            lam_at_node[u] = lam_u
            c1, c2 = children[u][1], children[u][2]
            d1 = view(D_top, :, c1)
            d2 = view(D_top, :, c2)
            for i in 1:m
                acc = 2.0 * lam_u[i, i] * d1[i] * d2[i]
                for j in 1:m
                    j == i && continue
                    lij = lam_u[i, j]
                    lij > 0.0 && (acc += lij * (d1[i] * d2[j] + d1[j] * d2[i]))
                end
                D_node[i, u] = acc
            end
        end
        sc = sum(view(D_node, :, u))
        if sc > 0.0 && isfinite(sc)
            D_node[:, u] ./= sc
            log_scale += log(sc)
        end
        pn = parent_of[u]
        if pn != 0
            Pe, ls_e = branch_prop(hu, heights[pn])
            P_edge[u] = Pe
            log_scale += ls_e
            v = Pe * view(D_node, :, u)
            sc_e = sum(v)
            if sc_e > 0.0 && isfinite(sc_e)
                v ./= sc_e
                log_scale += log(sc_e)
            end
            D_top[:, u] = v
        end
    end

    root_wt = dot(rp, view(D_node, :, r))
    loglik = log_scale + (root_wt > 0.0 ? log(root_wt) : -Inf)

    # Exact adjoint pre-order downward pass
    U_node = zeros(Float64, m, ntot)
    U_node[:, r] = rp ./ max(sum(rp), 1e-300)
    for u in order
        isempty(children[u]) && continue
        lam_u = lam_at_node[u]
        c1, c2 = children[u][1], children[u][2]
        uu = view(U_node, :, u)
        d1 = view(D_top, :, c1)
        d2 = view(D_top, :, c2)
        v1 = zeros(Float64, m); v2 = zeros(Float64, m)
        for i in 1:m
            ui = uu[i]; ui == 0.0 && continue
            v1[i] += ui * 2.0 * lam_u[i, i] * d2[i]
            v2[i] += ui * 2.0 * lam_u[i, i] * d1[i]
            for j in 1:m
                j == i && continue
                lij = lam_u[i, j]; lij == 0.0 && continue
                v1[i] += ui * lij * d2[j]
                v1[j] += ui * lij * d2[i]
                v2[j] += ui * lij * d1[i]
                v2[i] += ui * lij * d1[j]
            end
        end
        u1 = transpose(P_edge[c1]) * v1; s1 = sum(u1)
        U_node[:, c1] = s1 > 0.0 ? (u1 ./ s1) : fill(1.0 / m, m)
        u2 = transpose(P_edge[c2]) * v2; s2 = sum(u2)
        U_node[:, c2] = s2 > 0.0 ? (u2 ./ s2) : fill(1.0 / m, m)
    end

    node_probs = zeros(Float64, ntot, m)
    for u in 1:ntot
        post_u = view(U_node, :, u) .* view(D_node, :, u)
        su = sum(post_u)
        node_probs[u, :] = su > 0.0 ? (post_u ./ su) : fill(1.0 / m, m)
    end

    return (
        loglik = loglik,
        node_probs = node_probs,
        root_probs = vec(node_probs[r, :]),
        heights = heights,
        sol_E = sol_E,
    )
end

# ------------------------------------------------------------------------------
# ForwardDiff-Generic MTBD Log-Likelihood & Exact O(N) Adjoint Height Gradients
# ------------------------------------------------------------------------------

@inline function _mtbd_E_rhs!(
    dE::AbstractVector{T},
    E::AbstractVector{T},
    lambda::AbstractMatrix{T},
    Q::AbstractMatrix{T},
    mu::AbstractVector{T},
    psi::AbstractVector{T}
) where {T<:Real}
    m = length(mu)
    @inbounds for i in 1:m
        Ei = E[i]
        lam_sum = zero(T)
        lam_prod = zero(T)
        q_mig = zero(T)
        for j in 1:m
            lij = lambda[i, j]
            lam_sum += lij
            lam_prod += lij * Ei * E[j]
            if j != i
                q_mig += Q[i, j] * (E[j] - Ei)
            end
        end
        dE[i] = mu[i] - (lam_sum + mu[i] + psi[i]) * Ei + lam_prod + q_mig
    end
    return dE
end

"""
    mtbd_loglik_arrays(parent, children, heights, tip_states, lambda, Q, mu, psi;
                       rho = nothing, root_prior = nothing,
                       oriented = false, condition_survival = false,
                       contemporaneous_tol = 1e-9,
                       use_rho_at_tips = true) -> T

Zero-conversion `ForwardDiff.Dual`-generic Multi-Type Birth-Death-Migration-Sampling
(MTBD / SAASI) log-likelihood directly on APE node arrays `(parent, children, heights)`.
Supports both diagonal (`SAASI`) and general cross-deme `lambda[i, j]`, continuous (`psi`)
and contemporaneous (`rho`) sampling, and `ForwardDiff.Dual` in all rate parameters.
"""
function mtbd_loglik_arrays(
    parent::AbstractVector{Int},
    children::AbstractVector{<:AbstractVector{Int}},
    heights::AbstractVector{<:Real},
    tip_states::AbstractVector{Int},
    lambda::AbstractMatrix{<:Real},
    Q::AbstractMatrix{<:Real},
    mu::AbstractVector{<:Real},
    psi::AbstractVector{<:Real};
    rho::Union{Nothing, AbstractVector{<:Real}} = nothing,
    root_prior::Union{Nothing, AbstractVector{<:Real}} = nothing,
    oriented::Bool = false,
    condition_survival::Bool = false,
    contemporaneous_tol::Float64 = 1e-9,
    use_rho_at_tips::Bool = true
)
    T = promote_type(
        Float64, eltype(lambda), eltype(Q), eltype(mu), eltype(psi),
        rho === nothing ? Float64 : eltype(rho),
        root_prior === nothing ? Float64 : eltype(root_prior)
    )
    m = length(mu)
    nt = length(tip_states)
    ntot = length(heights)
    lamT = Matrix{T}(lambda)
    QT = Matrix{T}(Q)
    muT = Vector{T}(mu)
    psiT = Vector{T}(psi)
    rhoT = rho === nothing ? zeros(T, m) : Vector{T}(rho)
    rpT = root_prior === nothing ? fill(T(1.0 / m), m) : Vector{T}(root_prior)

    r = findfirst(u -> parent[u] == 0 && !isempty(children[u]), 1:ntot)
    r === nothing && return T(-Inf)
    t_root = Float64(_primal_val(heights[r]))
    (isfinite(t_root) && t_root >= 0.0) || return T(-Inf)

    sol_E = _mtbd_solve_E(lamT, QT, muT, psiT, rhoT, t_root)

    # Pre-order / post-order traversal
    order = Int[]
    sizehint!(order, ntot)
    stack = Int[r]
    while !isempty(stack)
        u = pop!(stack)
        push!(order, u)
        for c in children[u]
            push!(stack, c)
        end
    end
    post = reverse(order)

    D_node = zeros(T, m, ntot)
    D_top = zeros(T, m, ntot)
    log_scale = zero(T)
    node_mult = oriented ? T(2.0) : one(T)

    for u in post
        if u <= nt
            st = tip_states[u]
            (1 <= st <= m) || return T(-Inf)
            hu = Float64(_primal_val(heights[u]))
            wt = (use_rho_at_tips && hu <= contemporaneous_tol && _primal_val(rhoT[st]) > 0.0) ? rhoT[st] : psiT[st]
            _primal_val(wt) > 0.0 || return T(-Inf)
            D_node[st, u] = one(T)
            log_scale += log(wt)
        else
            length(children[u]) == 2 || return T(-Inf)
            c1, c2 = children[u][1], children[u][2]
            d1 = view(D_top, :, c1)
            d2 = view(D_top, :, c2)
            s_sum = zero(T)
            @inbounds for i in 1:m
                acc = node_mult * lamT[i, i] * d1[i] * d2[i]
                for j in 1:m
                    j == i && continue
                    lij = lamT[i, j]
                    if _primal_val(lij) != 0.0 || lij != zero(T)
                        acc += (T(0.5) * node_mult) * lij * (d1[i] * d2[j] + d1[j] * d2[i])
                    end
                end
                D_node[i, u] = acc
                s_sum += acc
            end
            (_primal_val(s_sum) > 0.0 && isfinite(_primal_val(s_sum))) || return T(-Inf)
            inv_s = one(T) / s_sum
            @inbounds for i in 1:m
                D_node[i, u] *= inv_s
            end
            log_scale += log(s_sum)
        end

        p = parent[u]
        if p > 0
            tc = Float64(_primal_val(heights[u]))
            tp = Float64(_primal_val(heights[p]))
            tp > tc || return T(-Inf)
            Pu, lsu = _mtbd_branch_propagator(sol_E, tc, tp, lamT, QT, muT, psiT)
            du_top = Pu * view(D_node, :, u)
            s_top = sum(du_top)
            (_primal_val(s_top) > 0.0 && isfinite(_primal_val(s_top))) || return T(-Inf)
            inv_st = one(T) / s_top
            @inbounds for i in 1:m
                D_top[i, u] = du_top[i] * inv_st
            end
            log_scale += lsu + log(s_top)
        end
    end

    root_lik = zero(T)
    @inbounds for i in 1:m
        root_lik += rpT[i] * D_node[i, r]
    end
    (_primal_val(root_lik) > 0.0 && isfinite(_primal_val(root_lik))) || return T(-Inf)
    ll = log_scale + log(root_lik)

    if condition_survival
        E_root = sol_E(t_root)
        surv = zero(T)
        @inbounds for i in 1:m
            surv += rpT[i] * (one(T) - T(E_root[i]))
        end
        (_primal_val(surv) > 0.0 && isfinite(_primal_val(surv))) || return T(-Inf)
        ll -= log(surv)
    end
    return isfinite(_primal_val(ll)) ? ll : T(-Inf)
end

"""
    mtbd_loglik_and_height_grad!(grad_h, parent, children, heights, tip_states,
                                 lambda, Q, mu, psi; rho=nothing, root_prior=nothing,
                                 oriented=false, condition_survival=false,
                                 contemporaneous_tol=1e-9, use_rho_at_tips=true) -> Float64

Exact \$O(N)\$ analytical post-order + pre-order adjoint MTBD/SAASI log-likelihood
and internal-node height gradients accumulated into `grad_h[(nt+1):ntot]`.

Uses the exact Kolmogorov propagator derivatives `∂P(h_p, h_c)/∂h_p = M(h_p) P` and
`∂P(h_p, h_c)/∂h_c = -P M(h_c)` in scale-invariant bilinear adjoint form:
- Outgoing child edges `(u -> c)`: `+ (v_c' M(h_u) D_top[c]) / (v_c' D_top[c])`
- Incoming parent edge `(p -> u)`: `- (U_node[u]' M(h_u) D_node[u]) / (U_node[u]' D_node[u])`
- Root survival conditioning: `+ (π' E'(h_root)) / (π' (1 - E(h_root)))`
"""
function mtbd_loglik_and_height_grad!(
    grad_h::AbstractVector{Float64},
    parent::AbstractVector{Int},
    children::AbstractVector{<:AbstractVector{Int}},
    heights::AbstractVector{Float64},
    tip_states::AbstractVector{Int},
    lambda::AbstractMatrix{Float64},
    Q::AbstractMatrix{Float64},
    mu::AbstractVector{Float64},
    psi::AbstractVector{Float64};
    rho::Union{Nothing, AbstractVector{Float64}} = nothing,
    root_prior::Union{Nothing, AbstractVector{Float64}} = nothing,
    oriented::Bool = false,
    condition_survival::Bool = false,
    contemporaneous_tol::Float64 = 1e-9,
    use_rho_at_tips::Bool = true
)::Float64
    m = length(mu)
    nt = length(tip_states)
    ntot = length(heights)
    rho_f = rho === nothing ? zeros(Float64, m) : rho
    rp_f = root_prior === nothing ? fill(1.0 / m, m) : root_prior

    r = findfirst(u -> parent[u] == 0 && !isempty(children[u]), 1:ntot)
    r === nothing && return -Inf
    t_root = heights[r]
    (isfinite(t_root) && t_root >= 0.0) || return -Inf

    sol_E = _mtbd_solve_E(lambda, Q, mu, psi, rho_f, t_root)

    order = Int[]
    sizehint!(order, ntot)
    stack = Int[r]
    while !isempty(stack)
        u = pop!(stack)
        push!(order, u)
        for c in children[u]
            push!(stack, c)
        end
    end
    post = reverse(order)

    D_node = zeros(Float64, m, ntot)
    D_top = zeros(Float64, m, ntot)
    P_edge = Vector{Matrix{Float64}}(undef, ntot)
    log_scale = 0.0
    node_mult = oriented ? 2.0 : 1.0

    # 1. Post-order pass
    for u in post
        if u <= nt
            st = tip_states[u]
            (1 <= st <= m) || return -Inf
            hu = heights[u]
            wt = (use_rho_at_tips && hu <= contemporaneous_tol && rho_f[st] > 0.0) ? rho_f[st] : psi[st]
            wt > 0.0 || return -Inf
            D_node[st, u] = 1.0
            log_scale += log(wt)
        else
            length(children[u]) == 2 || return -Inf
            c1, c2 = children[u][1], children[u][2]
            d1 = view(D_top, :, c1)
            d2 = view(D_top, :, c2)
            s_sum = 0.0
            @inbounds for i in 1:m
                acc = node_mult * lambda[i, i] * d1[i] * d2[i]
                for j in 1:m
                    j == i && continue
                    lij = lambda[i, j]
                    lij != 0.0 && (acc += (0.5 * node_mult) * lij * (d1[i] * d2[j] + d1[j] * d2[i]))
                end
                D_node[i, u] = acc
                s_sum += acc
            end
            (s_sum > 0.0 && isfinite(s_sum)) || return -Inf
            inv_s = 1.0 / s_sum
            @inbounds for i in 1:m
                D_node[i, u] *= inv_s
            end
            log_scale += log(s_sum)
        end

        p = parent[u]
        if p > 0
            tc = heights[u]
            tp = heights[p]
            tp > tc || return -Inf
            Pu, lsu = _mtbd_branch_propagator(sol_E, tc, tp, lambda, Q, mu, psi)
            P_edge[u] = Pu
            du_top = Pu * view(D_node, :, u)
            s_top = sum(du_top)
            (s_top > 0.0 && isfinite(s_top)) || return -Inf
            inv_st = 1.0 / s_top
            @inbounds for i in 1:m
                D_top[i, u] = du_top[i] * inv_st
            end
            log_scale += lsu + log(s_top)
        end
    end

    root_lik = 0.0
    @inbounds for i in 1:m
        root_lik += rp_f[i] * D_node[i, r]
    end
    (root_lik > 0.0 && isfinite(root_lik)) || return -Inf
    ll = log_scale + log(root_lik)

    surv_root_grad = 0.0
    if condition_survival
        E_root = sol_E(t_root)
        surv = 0.0
        @inbounds for i in 1:m
            surv += rp_f[i] * (1.0 - E_root[i])
        end
        (surv > 0.0 && isfinite(surv)) || return -Inf
        ll -= log(surv)
        dE_root = zeros(Float64, m)
        _mtbd_E_rhs!(dE_root, E_root, lambda, Q, mu, psi)
        num_s = 0.0
        @inbounds for i in 1:m
            num_s += rp_f[i] * dE_root[i]
        end
        surv_root_grad = num_s / surv
    end

    # 2. Pre-order adjoint pass: exact O(N) height gradients for all internal nodes!
    U_node = zeros(Float64, m, ntot)
    s_rp = sum(rp_f)
    @inbounds for i in 1:m
        U_node[i, r] = s_rp > 0.0 ? rp_f[i] / s_rp : (1.0 / m)
    end
    M_u = zeros(Float64, m, m)
    v1 = zeros(Float64, m)
    v2 = zeros(Float64, m)
    tmp = zeros(Float64, m)
    h_buf = zeros(Float64, ntot)

    for u in order
        u <= nt && continue
        hu = heights[u]
        _mtbd_branch_M!(M_u, sol_E(hu), lambda, Q, mu, psi)
        c1, c2 = children[u][1], children[u][2]
        uu = view(U_node, :, u)
        d1 = view(D_top, :, c1)
        d2 = view(D_top, :, c2)
        fill!(v1, 0.0)
        fill!(v2, 0.0)
        @inbounds for i in 1:m
            ui = uu[i]
            ui == 0.0 && continue
            v1[i] += ui * node_mult * lambda[i, i] * d2[i]
            v2[i] += ui * node_mult * lambda[i, i] * d1[i]
            for j in 1:m
                j == i && continue
                lij = lambda[i, j]
                lij == 0.0 && continue
                hl = 0.5 * node_mult * lij
                v1[i] += ui * hl * d2[j]
                v1[j] += ui * hl * d2[i]
                v2[j] += ui * hl * d1[i]
                v2[i] += ui * hl * d1[j]
            end
        end

        # Outgoing child edges (u -> c1) and (u -> c2): + (v_c' M(h_u) D_top[c]) / (v_c' D_top[c])
        gu = 0.0
        denom1 = dot(v1, d1)
        denom1 > 0.0 || return -Inf
        mul!(tmp, M_u, d1)
        gu += dot(v1, tmp) / denom1
        denom2 = dot(v2, d2)
        denom2 > 0.0 || return -Inf
        mul!(tmp, M_u, d2)
        gu += dot(v2, tmp) / denom2

        # Incoming parent edge (p -> u): - (U_node[u]' M(h_u) D_node[u]) / (U_node[u]' D_node[u])
        if parent[u] > 0
            du = view(D_node, :, u)
            den_u = dot(uu, du)
            den_u > 0.0 || return -Inf
            mul!(tmp, M_u, du)
            gu -= dot(uu, tmp) / den_u
        elseif condition_survival
            gu += surv_root_grad
        end

        isfinite(gu) || return -Inf
        h_buf[u] = gu

        # Propagate adjoint U_node downward to children
        u1 = transpose(P_edge[c1]) * v1
        s1 = sum(u1)
        (s1 > 0.0 && isfinite(s1)) || return -Inf
        @inbounds for i in 1:m; U_node[i, c1] = u1[i] / s1; end
        u2 = transpose(P_edge[c2]) * v2
        s2 = sum(u2)
        (s2 > 0.0 && isfinite(s2)) || return -Inf
        @inbounds for i in 1:m; U_node[i, c2] = u2[i] / s2; end
    end

    @inbounds for u in (nt + 1):ntot
        grad_h[u] += h_buf[u]
    end
    return ll
end

# ------------------------------------------------------------------------------
# Piecewise-Constant (Skyline) MTBD Log-Likelihood & Exact O(N) Height Gradients
# ------------------------------------------------------------------------------

@inline function _mtbd_epoch_index(change_times::Vector{Float64}, s::Float64)::Int
    isempty(change_times) && return 1
    return searchsortedlast(change_times, s) + 1
end

struct _PiecewiseMTBDESol{S}
    breaks::Vector{Float64}   # [0.0, active change_times..., t_max]
    sols::Vector{S}           # length = length(breaks) - 1; sols[k] solves epoch k on [breaks[k], breaks[k+1]]
end

@inline function (ps::_PiecewiseMTBDESol)(s::Float64)
    nseg = length(ps.sols)
    nseg == 1 && return ps.sols[1](clamp(s, ps.breaks[1], ps.breaks[2]))
    k = searchsortedlast(ps.breaks, s)
    if k < 1
        k = 1
    elseif k > nseg
        k = nseg
    end
    return ps.sols[k](clamp(s, ps.breaks[k], ps.breaks[k + 1]))
end

function _mtbd_solve_E_skyline(
    lambdas::Vector{Matrix{T}},
    Qs::Vector{Matrix{T}},
    mus::Vector{Vector{T}},
    psis::Vector{Vector{T}},
    rho::AbstractVector{<:Real},
    change_times::Vector{Float64},
    t_max::Float64
) where {T<:Real}
    m = length(mus[1])
    E_cur = T[one(T) - T(rho[i]) for i in 1:m]
    t_end = max(t_max, 1e-9)

    breaks = Float64[0.0]
    for ct in change_times
        if ct > 0.0 && ct < t_end - 1e-12
            push!(breaks, ct)
        end
    end
    push!(breaks, t_end)

    nseg = length(breaks) - 1
    K_tot = length(lambdas)
    sols = Vector{Any}(undef, nseg)
    for seg in 1:nseg
        ta = breaks[seg]
        tb = breaks[seg + 1]
        k = min(seg, K_tot)
        lam_k = lambdas[k]
        Q_k = Qs[k]
        mu_k = mus[k]
        psi_k = psis[k]
        function rhs_k!(dE, E, _, _)
            _mtbd_E_rhs!(dE, E, lam_k, Q_k, mu_k, psi_k)
            return nothing
        end
        prob = ODEProblem(rhs_k!, E_cur, (ta, tb))
        sol_k = solve(prob, Tsit5(); reltol = 1e-12, abstol = 1e-13)
        sols[seg] = sol_k
        E_cur = T.(sol_k(tb))
    end
    # Narrow element type for fast dispatch
    S = typeof(sols[1])
    typed_sols = S[sols[i] for i in 1:nseg]
    return _PiecewiseMTBDESol{S}(breaks, typed_sols)
end

function _mtbd_branch_propagator_skyline(
    sol_E::_PiecewiseMTBDESol,
    tc::Float64,
    tp::Float64,
    lambdas::Vector{Matrix{T}},
    Qs::Vector{Matrix{T}},
    mus::Vector{Vector{T}},
    psis::Vector{Vector{T}},
    change_times::Vector{Float64}
) where {T<:Real}
    m = length(mus[1])
    if tp <= tc
        return Matrix{T}(I, m, m), zero(T)
    end
    if isempty(change_times)
        return _mtbd_branch_propagator(sol_E.sols[1], tc, tp, lambdas[1], Qs[1], mus[1], psis[1])
    end

    # Collect epoch breakpoints strictly inside (tc, tp)
    pts = Float64[tc]
    for ct in change_times
        if ct > tc + 1e-12 && ct < tp - 1e-12
            push!(pts, ct)
        end
    end
    push!(pts, tp)

    K_tot = length(lambdas)
    P_tot = Matrix{T}(I, m, m)
    log_shift = zero(T)
    for r_seg in 1:(length(pts) - 1)
        ta = pts[r_seg]
        tb = pts[r_seg + 1]
        tb <= ta && continue
        k = min(_mtbd_epoch_index(change_times, 0.5 * (ta + tb)), K_tot)
        sol_seg = sol_E.sols[min(k, length(sol_E.sols))]
        Pk, lsk = _mtbd_branch_propagator(sol_seg, ta, tb, lambdas[k], Qs[k], mus[k], psis[k])
        P_tot = Pk * P_tot
        log_shift += lsk
        mx = maximum(abs, P_tot)
        if mx > 0.0 && isfinite(_primal_val(mx)) && (_primal_val(mx) < 1e-100 || _primal_val(mx) > 1e100)
            P_tot ./= mx
            log_shift += log(mx)
        end
    end
    return P_tot, log_shift
end

"""
    mtbd_skyline_loglik_arrays(parent, children, heights, tip_states,
                               lambdas, Qs, mus, psis, change_times;
                               rho = nothing, root_prior = nothing,
                               origin = nothing, oriented = false,
                               condition_survival = false,
                               contemporaneous_tol = 1e-9,
                               use_rho_at_tips = true) -> T

`ForwardDiff.Dual`-generic piecewise-constant (Skyline) Multi-Type
Birth-Death-Migration-Sampling (MTBD / BDMM-Prime) log-likelihood directly on APE node
arrays `(parent, children, heights)`.

`change_times` specifies `K - 1` strictly increasing backward heights (`0 < s_1 < ... < s_{K-1}`)
partitioning `[0, ∞)` into `K` epochs (`[0, s_1), [s_1, s_2), ..., [s_{K-1}, ∞)`), where
`lambdas[k]`, `Qs[k]`, `mus[k]`, and `psis[k]` hold the rates in epoch `k`. When `origin !== nothing`
(`origin > heights[root]`), the root lineage is propagated along the stem `[heights[root], origin]`
and survival conditioning (if enabled) is evaluated at `origin`.
"""
function mtbd_skyline_loglik_arrays(
    parent::AbstractVector{Int},
    children::AbstractVector{<:AbstractVector{Int}},
    heights::AbstractVector{<:Real},
    tip_states::AbstractVector{Int},
    lambdas::AbstractVector{<:AbstractMatrix{<:Real}},
    Qs::AbstractVector{<:AbstractMatrix{<:Real}},
    mus::AbstractVector{<:AbstractVector{<:Real}},
    psis::AbstractVector{<:AbstractVector{<:Real}},
    change_times::AbstractVector{<:Real};
    rho::Union{Nothing, AbstractVector{<:Real}} = nothing,
    root_prior::Union{Nothing, AbstractVector{<:Real}} = nothing,
    origin::Union{Nothing, Real} = nothing,
    oriented::Bool = false,
    condition_survival::Bool = false,
    contemporaneous_tol::Float64 = 1e-9,
    use_rho_at_tips::Bool = true
)
    K = length(lambdas)
    (K >= 1 && length(Qs) == K && length(mus) == K && length(psis) == K) ||
        throw(DimensionMismatch("lambdas, Qs, mus, psis must all have the same epoch count K >= 1"))
    length(change_times) == K - 1 ||
        throw(DimensionMismatch("Expected $(K - 1) change_times for $K epochs, got $(length(change_times))"))
    ct_f = Float64[Float64(_primal_val(c)) for c in change_times]
    for i in eachindex(ct_f)
        ct_f[i] > 0.0 || throw(ArgumentError("change_times must be strictly positive"))
        i > 1 && !(ct_f[i] > ct_f[i - 1]) && throw(ArgumentError("change_times must be strictly increasing"))
    end

    T = Float64
    for k in 1:K
        T = promote_type(T, eltype(lambdas[k]), eltype(Qs[k]), eltype(mus[k]), eltype(psis[k]))
    end
    rho !== nothing && (T = promote_type(T, eltype(rho)))
    root_prior !== nothing && (T = promote_type(T, eltype(root_prior)))
    origin !== nothing && (T = promote_type(T, typeof(origin)))

    m = length(mus[1])
    nt = length(tip_states)
    ntot = length(heights)
    lamT = Matrix{T}[Matrix{T}(lambdas[k]) for k in 1:K]
    QT = Matrix{T}[Matrix{T}(Qs[k]) for k in 1:K]
    muT = Vector{T}[Vector{T}(mus[k]) for k in 1:K]
    psiT = Vector{T}[Vector{T}(psis[k]) for k in 1:K]
    rhoT = rho === nothing ? zeros(T, m) : Vector{T}(rho)
    rpT = root_prior === nothing ? fill(T(1.0 / m), m) : Vector{T}(root_prior)

    r = findfirst(u -> parent[u] == 0 && !isempty(children[u]), 1:ntot)
    r === nothing && return T(-Inf)
    t_root = Float64(_primal_val(heights[r]))
    (isfinite(t_root) && t_root >= 0.0) || return T(-Inf)

    t_top = if origin === nothing
        t_root
    else
        t_orig = Float64(_primal_val(origin))
        (isfinite(t_orig) && t_orig > t_root) || return T(-Inf)
        t_orig
    end

    sol_E = _mtbd_solve_E_skyline(lamT, QT, muT, psiT, rhoT, ct_f, t_top)

    order = Int[]
    sizehint!(order, ntot)
    stack = Int[r]
    while !isempty(stack)
        u = pop!(stack)
        push!(order, u)
        for c in children[u]
            push!(stack, c)
        end
    end
    post = reverse(order)

    D_node = zeros(T, m, ntot)
    D_top = zeros(T, m, ntot)
    log_scale = zero(T)
    node_mult = oriented ? T(2.0) : one(T)

    for u in post
        hu = Float64(_primal_val(heights[u]))
        ku = min(_mtbd_epoch_index(ct_f, hu), K)
        if u <= nt
            st = tip_states[u]
            (1 <= st <= m) || return T(-Inf)
            wt = (use_rho_at_tips && hu <= contemporaneous_tol && _primal_val(rhoT[st]) > 0.0) ? rhoT[st] : psiT[ku][st]
            _primal_val(wt) > 0.0 || return T(-Inf)
            D_node[st, u] = one(T)
            log_scale += log(wt)
        else
            length(children[u]) == 2 || return T(-Inf)
            c1, c2 = children[u][1], children[u][2]
            d1 = view(D_top, :, c1)
            d2 = view(D_top, :, c2)
            lam_u = lamT[ku]
            s_sum = zero(T)
            @inbounds for i in 1:m
                acc = node_mult * lam_u[i, i] * d1[i] * d2[i]
                for j in 1:m
                    j == i && continue
                    lij = lam_u[i, j]
                    if _primal_val(lij) != 0.0 || lij != zero(T)
                        acc += (T(0.5) * node_mult) * lij * (d1[i] * d2[j] + d1[j] * d2[i])
                    end
                end
                D_node[i, u] = acc
                s_sum += acc
            end
            (_primal_val(s_sum) > 0.0 && isfinite(_primal_val(s_sum))) || return T(-Inf)
            inv_s = one(T) / s_sum
            @inbounds for i in 1:m
                D_node[i, u] *= inv_s
            end
            log_scale += log(s_sum)
        end

        p = parent[u]
        if p > 0
            tp = Float64(_primal_val(heights[p]))
            tp > hu || return T(-Inf)
            Pu, lsu = _mtbd_branch_propagator_skyline(sol_E, hu, tp, lamT, QT, muT, psiT, ct_f)
            du_top = Pu * view(D_node, :, u)
            s_top = sum(du_top)
            (_primal_val(s_top) > 0.0 && isfinite(_primal_val(s_top))) || return T(-Inf)
            inv_st = one(T) / s_top
            @inbounds for i in 1:m
                D_top[i, u] = du_top[i] * inv_st
            end
            log_scale += lsu + log(s_top)
        end
    end

    root_vec = if origin === nothing
        view(D_node, :, r)
    else
        Pr, lsr = _mtbd_branch_propagator_skyline(sol_E, t_root, t_top, lamT, QT, muT, psiT, ct_f)
        dr = Pr * view(D_node, :, r)
        sr = sum(dr)
        (_primal_val(sr) > 0.0 && isfinite(_primal_val(sr))) || return T(-Inf)
        log_scale += lsr + log(sr)
        dr ./ sr
    end

    root_lik = zero(T)
    @inbounds for i in 1:m
        root_lik += rpT[i] * root_vec[i]
    end
    (_primal_val(root_lik) > 0.0 && isfinite(_primal_val(root_lik))) || return T(-Inf)
    ll = log_scale + log(root_lik)

    if condition_survival
        E_top = sol_E(t_top)
        surv = zero(T)
        @inbounds for i in 1:m
            surv += rpT[i] * (one(T) - T(E_top[i]))
        end
        (_primal_val(surv) > 0.0 && isfinite(_primal_val(surv))) || return T(-Inf)
        ll -= log(surv)
    end

    # Exact 1st-order ForwardDiff tangent with respect to `origin` when origin is a Dual
    if origin !== nothing && !(origin isa Float64) && T !== Float64
        d_orig = T(origin) - T(t_top)
        if d_orig != zero(T)
            k_orig = min(_mtbd_epoch_index(ct_f, t_top), K)
            E_top = sol_E(t_top)
            M_top = zeros(Float64, m, m)
            lam_p = Float64[_primal_val(x) for x in lamT[k_orig]]
            Q_p = Float64[_primal_val(x) for x in QT[k_orig]]
            mu_p = Float64[_primal_val(x) for x in muT[k_orig]]
            psi_p = Float64[_primal_val(x) for x in psiT[k_orig]]
            E_p = Float64[_primal_val(x) for x in E_top]
            _mtbd_branch_M!(M_top, E_p, lam_p, Q_p, mu_p, psi_p)
            rv_p = Float64[_primal_val(x) for x in root_vec]
            rp_p = Float64[_primal_val(x) for x in rpT]
            dll_dorig = dot(rp_p, M_top * rv_p) / dot(rp_p, rv_p)
            if condition_survival
                dE_top = zeros(Float64, m)
                _mtbd_E_rhs!(dE_top, E_p, lam_p, Q_p, mu_p, psi_p)
                surv_p = dot(rp_p, 1.0 .- E_p)
                dll_dorig += dot(rp_p, dE_top) / surv_p
            end
            ll += T(dll_dorig) * d_orig
        end
    end
    return isfinite(_primal_val(ll)) ? ll : T(-Inf)
end

"""
    mtbd_skyline_loglik_and_height_grad!(grad_h, parent, children, heights, tip_states,
                                         lambdas, Qs, mus, psis, change_times;
                                         rho = nothing, root_prior = nothing,
                                         origin = nothing, oriented = false,
                                         condition_survival = false,
                                         contemporaneous_tol = 1e-9,
                                         use_rho_at_tips = true) -> Float64

Exact \$O(N)\$ analytical post-order + pre-order adjoint piecewise-constant (Skyline)
MTBD/BDMM-Prime log-likelihood and internal-node height gradients accumulated into
`grad_h[(nt+1):ntot]`.
"""
function mtbd_skyline_loglik_and_height_grad!(
    grad_h::AbstractVector{Float64},
    parent::AbstractVector{Int},
    children::AbstractVector{<:AbstractVector{Int}},
    heights::AbstractVector{Float64},
    tip_states::AbstractVector{Int},
    lambdas::AbstractVector{Matrix{Float64}},
    Qs::AbstractVector{Matrix{Float64}},
    mus::AbstractVector{Vector{Float64}},
    psis::AbstractVector{Vector{Float64}},
    change_times::AbstractVector{Float64};
    rho::Union{Nothing, AbstractVector{Float64}} = nothing,
    root_prior::Union{Nothing, AbstractVector{Float64}} = nothing,
    origin::Union{Nothing, Float64} = nothing,
    oriented::Bool = false,
    condition_survival::Bool = false,
    contemporaneous_tol::Float64 = 1e-9,
    use_rho_at_tips::Bool = true
)::Float64
    K = length(lambdas)
    (K >= 1 && length(Qs) == K && length(mus) == K && length(psis) == K) ||
        throw(DimensionMismatch("lambdas, Qs, mus, psis must all have the same epoch count K >= 1"))
    length(change_times) == K - 1 ||
        throw(DimensionMismatch("Expected $(K - 1) change_times for $K epochs, got $(length(change_times))"))
    ct_f = Float64.(collect(change_times))
    for i in eachindex(ct_f)
        ct_f[i] > 0.0 || throw(ArgumentError("change_times must be strictly positive"))
        i > 1 && !(ct_f[i] > ct_f[i - 1]) && throw(ArgumentError("change_times must be strictly increasing"))
    end

    m = length(mus[1])
    nt = length(tip_states)
    ntot = length(heights)
    rho_f = rho === nothing ? zeros(Float64, m) : Float64.(collect(rho))
    rp_f = root_prior === nothing ? fill(1.0 / m, m) : Float64.(collect(root_prior))

    r = findfirst(u -> parent[u] == 0 && !isempty(children[u]), 1:ntot)
    r === nothing && return -Inf
    t_root = heights[r]
    (isfinite(t_root) && t_root >= 0.0) || return -Inf

    t_top = if origin === nothing
        t_root
    else
        (isfinite(origin) && origin > t_root) || return -Inf
        origin
    end

    lam_v = Matrix{Float64}[lambdas[k] for k in 1:K]
    Q_v = Matrix{Float64}[Qs[k] for k in 1:K]
    mu_v = Vector{Float64}[mus[k] for k in 1:K]
    psi_v = Vector{Float64}[psis[k] for k in 1:K]
    sol_E = _mtbd_solve_E_skyline(lam_v, Q_v, mu_v, psi_v, rho_f, ct_f, t_top)

    order = Int[]
    sizehint!(order, ntot)
    stack = Int[r]
    while !isempty(stack)
        u = pop!(stack)
        push!(order, u)
        for c in children[u]
            push!(stack, c)
        end
    end
    post = reverse(order)

    D_node = zeros(Float64, m, ntot)
    D_top = zeros(Float64, m, ntot)
    P_edge = Vector{Matrix{Float64}}(undef, ntot)
    log_scale = 0.0
    node_mult = oriented ? 2.0 : 1.0

    # 1. Post-order pass
    for u in post
        hu = heights[u]
        ku = min(_mtbd_epoch_index(ct_f, hu), K)
        if u <= nt
            st = tip_states[u]
            (1 <= st <= m) || return -Inf
            wt = (use_rho_at_tips && hu <= contemporaneous_tol && rho_f[st] > 0.0) ? rho_f[st] : psi_v[ku][st]
            wt > 0.0 || return -Inf
            D_node[st, u] = 1.0
            log_scale += log(wt)
        else
            length(children[u]) == 2 || return -Inf
            c1, c2 = children[u][1], children[u][2]
            d1 = view(D_top, :, c1)
            d2 = view(D_top, :, c2)
            lam_u = lam_v[ku]
            s_sum = 0.0
            @inbounds for i in 1:m
                acc = node_mult * lam_u[i, i] * d1[i] * d2[i]
                for j in 1:m
                    j == i && continue
                    lij = lam_u[i, j]
                    lij != 0.0 && (acc += (0.5 * node_mult) * lij * (d1[i] * d2[j] + d1[j] * d2[i]))
                end
                D_node[i, u] = acc
                s_sum += acc
            end
            (s_sum > 0.0 && isfinite(s_sum)) || return -Inf
            inv_s = 1.0 / s_sum
            @inbounds for i in 1:m
                D_node[i, u] *= inv_s
            end
            log_scale += log(s_sum)
        end

        p = parent[u]
        if p > 0
            tp = heights[p]
            tp > hu || return -Inf
            Pu, lsu = _mtbd_branch_propagator_skyline(sol_E, hu, tp, lam_v, Q_v, mu_v, psi_v, ct_f)
            P_edge[u] = Pu
            du_top = Pu * view(D_node, :, u)
            s_top = sum(du_top)
            (s_top > 0.0 && isfinite(s_top)) || return -Inf
            inv_st = 1.0 / s_top
            @inbounds for i in 1:m
                D_top[i, u] = du_top[i] * inv_st
            end
            log_scale += lsu + log(s_top)
        end
    end

    P_root_stem = nothing
    root_vec = if origin === nothing
        view(D_node, :, r)
    else
        Pr, lsr = _mtbd_branch_propagator_skyline(sol_E, t_root, t_top, lam_v, Q_v, mu_v, psi_v, ct_f)
        P_root_stem = Pr
        dr = Pr * view(D_node, :, r)
        sr = sum(dr)
        (sr > 0.0 && isfinite(sr)) || return -Inf
        log_scale += lsr + log(sr)
        dr ./ sr
    end

    root_lik = 0.0
    @inbounds for i in 1:m
        root_lik += rp_f[i] * root_vec[i]
    end
    (root_lik > 0.0 && isfinite(root_lik)) || return -Inf
    ll = log_scale + log(root_lik)

    surv_root_grad = 0.0
    if condition_survival
        E_top = sol_E(t_top)
        surv = 0.0
        @inbounds for i in 1:m
            surv += rp_f[i] * (1.0 - E_top[i])
        end
        (surv > 0.0 && isfinite(surv)) || return -Inf
        ll -= log(surv)
        # Only differentiate survival w.r.t. h_root when survival is evaluated at h_root (origin === nothing)
        if origin === nothing
            kr = min(_mtbd_epoch_index(ct_f, t_root), K)
            dE_root = zeros(Float64, m)
            _mtbd_E_rhs!(dE_root, E_top, lam_v[kr], Q_v[kr], mu_v[kr], psi_v[kr])
            num_s = 0.0
            @inbounds for i in 1:m
                num_s += rp_f[i] * dE_root[i]
            end
            surv_root_grad = num_s / surv
        end
    end

    # 2. Pre-order adjoint pass: exact O(N) height gradients for all internal nodes!
    U_node = zeros(Float64, m, ntot)
    if P_root_stem === nothing
        s_rp = sum(rp_f)
        @inbounds for i in 1:m
            U_node[i, r] = s_rp > 0.0 ? rp_f[i] / s_rp : (1.0 / m)
        end
    else
        ur = transpose(P_root_stem) * rp_f
        sur = sum(ur)
        (sur > 0.0 && isfinite(sur)) || return -Inf
        @inbounds for i in 1:m
            U_node[i, r] = ur[i] / sur
        end
    end

    M_u = zeros(Float64, m, m)
    v1 = zeros(Float64, m)
    v2 = zeros(Float64, m)
    tmp = zeros(Float64, m)
    h_buf = zeros(Float64, ntot)

    for u in order
        u <= nt && continue
        hu = heights[u]
        ku = min(_mtbd_epoch_index(ct_f, hu), K)
        lam_u = lam_v[ku]
        _mtbd_branch_M!(M_u, sol_E(hu), lam_u, Q_v[ku], mu_v[ku], psi_v[ku])
        c1, c2 = children[u][1], children[u][2]
        uu = view(U_node, :, u)
        d1 = view(D_top, :, c1)
        d2 = view(D_top, :, c2)
        fill!(v1, 0.0)
        fill!(v2, 0.0)
        @inbounds for i in 1:m
            ui = uu[i]
            ui == 0.0 && continue
            v1[i] += ui * node_mult * lam_u[i, i] * d2[i]
            v2[i] += ui * node_mult * lam_u[i, i] * d1[i]
            for j in 1:m
                j == i && continue
                lij = lam_u[i, j]
                lij == 0.0 && continue
                hl = 0.5 * node_mult * lij
                v1[i] += ui * hl * d2[j]
                v1[j] += ui * hl * d2[i]
                v2[j] += ui * hl * d1[i]
                v2[i] += ui * hl * d1[j]
            end
        end

        gu = 0.0
        denom1 = dot(v1, d1)
        denom1 > 0.0 || return -Inf
        mul!(tmp, M_u, d1)
        gu += dot(v1, tmp) / denom1
        denom2 = dot(v2, d2)
        denom2 > 0.0 || return -Inf
        mul!(tmp, M_u, d2)
        gu += dot(v2, tmp) / denom2

        # Incoming parent edge (or root stem when origin !== nothing)
        if parent[u] > 0 || P_root_stem !== nothing
            du = view(D_node, :, u)
            den_u = dot(uu, du)
            den_u > 0.0 || return -Inf
            mul!(tmp, M_u, du)
            gu -= dot(uu, tmp) / den_u
        elseif condition_survival
            gu += surv_root_grad
        end

        isfinite(gu) || return -Inf
        h_buf[u] = gu

        u1 = transpose(P_edge[c1]) * v1
        s1 = sum(u1)
        (s1 > 0.0 && isfinite(s1)) || return -Inf
        @inbounds for i in 1:m; U_node[i, c1] = u1[i] / s1; end
        u2 = transpose(P_edge[c2]) * v2
        s2 = sum(u2)
        (s2 > 0.0 && isfinite(s2)) || return -Inf
        @inbounds for i in 1:m; U_node[i, c2] = u2[i] / s2; end
    end

    @inbounds for u in (nt + 1):ntot
        grad_h[u] += h_buf[u]
    end
    return ll
end

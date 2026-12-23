# ==============================================================================
# saasi.jl
# Sampling-Aware Ancestral State Inference (SAASI; Song et al., Nature Comms
# 2026) under the Multi-Type Birth-Death-Sampling (MTBD) model.
#
# Provides:
#   - SAASIParams, SAASIResult, SAASIFit, BDSParamsEstimate
#   - saasi_loglik: exact ForwardDiff-compatible MTBD-SAASI tree log-likelihood
#   - saasi: exact marginal ancestral state reconstruction (backward-forward
#     adjoint peeling) + exact stochastic-mapping expected forward jumps
#     E[J_{a->b} | T], plus optional :saasi_r compatibility mode
#   - estimate_bds_parameters: single-type BDS (lambda, psi) estimator matching
#     MAGPIE-SFU/saasi (Stadler closed-form log_ge + trimmed LTT two-step)
#   - estimate_transition_rates: pure-Julia CTMC Q MLE (:ER, :SYM, :ARD)
#   - fit_saasi_ml: joint exact MTBD-SAASI maximum likelihood estimation of Q
#     (and optionally lambda, psi) via ForwardDiff + L-BFGS
# ==============================================================================

"""
    SAASIParams

Birth-death-sampling parameters for Multi-Type Birth-Death / SAASI inference.

Fields:
- `states::Vector{String}`: state labels (length `m`)
- `lambda::Vector{Float64}`: per-state transmission / speciation rates
- `mu::Vector{Float64}`: per-state natural removal / extinction rates
- `psi::Vector{Float64}`: per-state continuous sampling rates
- `root_prior::Vector{Float64}`: prior probabilities at the root (sums to 1)
"""
struct SAASIParams
    states::Vector{String}
    lambda::Vector{Float64}
    mu::Vector{Float64}
    psi::Vector{Float64}
    root_prior::Vector{Float64}
end

function SAASIParams(
    states::AbstractVector{<:AbstractString},
    lambda::AbstractVector{<:Real},
    mu::AbstractVector{<:Real},
    psi::AbstractVector{<:Real};
    root_prior::Union{Nothing,AbstractVector{<:Real}} = nothing
)
    m = length(states)
    length(lambda) == m && length(mu) == m && length(psi) == m ||
        throw(ArgumentError("states, lambda, mu, and psi must all have the same length ($m)"))
    any(x -> x < 0, lambda) && throw(ArgumentError("All birth rates (lambda) must be non-negative"))
    all(x -> x == 0, lambda) && throw(ArgumentError("At least one birth rate (lambda) must be positive"))
    any(x -> x < 0, mu) && throw(ArgumentError("All death rates (mu) must be non-negative"))
    any(x -> x < 0, psi) && throw(ArgumentError("All sampling rates (psi) must be non-negative"))
    rp = root_prior === nothing ? fill(1.0 / m, m) : Float64.(collect(root_prior))
    (length(rp) == m && all(x -> x >= 0, rp) && abs(sum(rp) - 1.0) <= 1e-6) ||
        throw(ArgumentError("root_prior must be a non-negative vector of length $m summing to 1"))
    return SAASIParams(String.(collect(states)), Float64.(collect(lambda)), Float64.(collect(mu)), Float64.(collect(psi)), rp)
end

"""
    SAASIResult

Output of `saasi(...)`.

Fields:
- `states::Vector{String}`: state labels
- `node_probs::Matrix{Float64}`: `ntotal × m` marginal posterior state probabilities
  (rows `1:ntips` are tips, rows `ntips+1:ntotal` are internal nodes)
- `internal_probs::Matrix{Float64}`: `nnode × m` internal node probabilities
- `root_probs::Vector{Float64}`: length-`m` posterior state probabilities at the root
- `loglik::Float64`: exact unordered MTBD tree log-likelihood
- `expected_jumps::Matrix{Float64}`: `m × m` exact expected forward transition counts
  `E[J_{a -> b} | tree]` integrated along all branches via adjoint stochastic mapping
- `modal_state_jumps::Matrix{Int}`: `m × m` parent-to-child modal-state transition counts
- `mode::Symbol`: `:exact` (exact adjoint MTBD-SAASI) or `:saasi_r` (R package pre-order compatibility)
- `sensitivity_diff::Float64`: mean modal-state differences under ±10% rate perturbation (`NaN` if not run)
"""
struct SAASIResult
    states::Vector{String}
    node_probs::Matrix{Float64}
    internal_probs::Matrix{Float64}
    root_probs::Vector{Float64}
    loglik::Float64
    expected_jumps::Matrix{Float64}
    modal_state_jumps::Matrix{Int}
    mode::Symbol
    sensitivity_diff::Float64
end

"""
    BDSParamsEstimate

Single-type birth-death-sampling parameter estimate returned by `estimate_bds_parameters`.
"""
struct BDSParamsEstimate
    lambda::Float64
    psi::Float64
    mu::Float64
    r0::Float64
    infectious_period::Float64
    net_diversification::Float64
    loglik::Float64
    method::Symbol
end

"""
    SAASIFit

Maximum likelihood fit returned by `fit_saasi_ml`.
"""
struct SAASIFit
    Q::Matrix{Float64}
    params::SAASIParams
    result::SAASIResult
    loglik::Float64
    model::Symbol
    converged::Bool
end

# ------------------------------------------------------------------------------
# ForwardDiff-compatible matrix exponential for general Metzler / real matrices
# ------------------------------------------------------------------------------

@inline function _sinhc(x::T) where {T<:Real}
    ax = abs(_primal_val(x))
    if ax < 1e-5
        x2 = x * x
        return one(T) + x2 * T(1.0 / 6.0) + (x2 * x2) * T(1.0 / 120.0)
    else
        return sinh(x) / x
    end
end

# Compute exp(dt * M) for a general m x m matrix M with ForwardDiff.Dual support.
# Returns (E_scaled, log_scale) such that exp(dt * M) = exp(log_scale) * E_scaled,
# preventing underflow/overflow on long or stiff branches.
function _saasi_expm_scaled(M::AbstractMatrix{T}, dt::Real) where {T<:Real}
    m = size(M, 1)
    dtT = T(dt)
    if _primal_val(dtT) <= 0.0
        return Matrix{T}(I, m, m), zero(T)
    end
    if m == 1
        val = M[1, 1] * dtT
        return fill(one(T), 1, 1), val
    end
    if m == 2
        @inbounds begin
            a = M[1, 1]; b = M[1, 2]; c = M[2, 1]; d = M[2, 2]
            tr_half = T(0.5) * (a + d)
            diff_half = T(0.5) * (a - d)
            disc = diff_half * diff_half + b * c
            if _primal_val(disc) >= 0.0
                delta = _primal_val(disc) > 0.0 ? sqrt(disc) : zero(T)
                h_delta = dtT * delta
                # Factor out exp(dt * (tr_half + delta)) so entries stay <= O(1)
                # cosh(x) = e^x * (1 + e^{-2x}) / 2; sinh(x)/x = e^x * (1 - e^{-2x}) / (2x)
                log_s = dtT * (tr_half + delta)
                if _primal_val(h_delta) < 1e-5
                    ch = cosh(h_delta) * exp(-h_delta)
                    sh_over_d = dtT * _sinhc(h_delta) * exp(-h_delta)
                else
                    e2 = exp(T(-2.0) * h_delta)
                    ch = T(0.5) * (one(T) + e2)
                    sh_over_d = T(0.5) * (one(T) - e2) / delta
                end
                E = Matrix{T}(undef, 2, 2)
                E[1, 1] = ch + diff_half * sh_over_d
                E[1, 2] = b * sh_over_d
                E[2, 1] = c * sh_over_d
                E[2, 2] = ch - diff_half * sh_over_d
                return E, log_s
            else
                # Complex eigenvalues (rare, e.g. non-Metzler perturbation): fall through
                omega = sqrt(-disc)
                h_om = dtT * omega
                log_s = dtT * tr_half
                cs = cos(h_om)
                sn_over_o = abs(_primal_val(h_om)) < 1e-5 ? dtT * (one(T) - h_om * h_om * T(1.0 / 6.0)) : sin(h_om) / omega
                E = Matrix{T}(undef, 2, 2)
                E[1, 1] = cs + diff_half * sn_over_o
                E[1, 2] = b * sn_over_o
                E[2, 1] = c * sn_over_o
                E[2, 2] = cs - diff_half * sn_over_o
                return E, log_s
            end
        end
    end

    # General m >= 3: shift diagonal by mean trace to improve conditioning, then
    # scaling-and-squaring with degree-8 Taylor (error < 0.125^9 / 9! < 2e-14).
    shift = zero(T)
    @inbounds for i in 1:m
        shift += M[i, i]
    end
    shift /= T(m)
    A = Matrix{T}(undef, m, m)
    @inbounds for j in 1:m, i in 1:m
        A[i, j] = dtT * (i == j ? (M[i, i] - shift) : M[i, j])
    end
    norm_inf = 0.0
    @inbounds for i in 1:m
        rs = 0.0
        for j in 1:m
            rs += abs(_primal_val(A[i, j]))
        end
        rs > norm_inf && (norm_inf = rs)
    end
    s = 0
    scale = 1.0
    while norm_inf * scale > 0.125 && s < 50
        s += 1
        scale *= 0.5
    end
    B = T(scale) .* A
    I_m = Matrix{T}(I, m, m)
    P = I_m + B * (I_m + (B * T(1.0 / 2.0)) * (I_m + (B * T(1.0 / 3.0)) *
        (I_m + (B * T(1.0 / 4.0)) * (I_m + (B * T(1.0 / 5.0)) *
        (I_m + (B * T(1.0 / 6.0)) * (I_m + (B * T(1.0 / 7.0)) *
        (I_m + B * T(1.0 / 8.0))))))))
    log_s = dtT * shift
    for _ in 1:s
        P = P * P
        mx = 0.0
        @inbounds for v in P
            av = abs(_primal_val(v))
            av > mx && (mx = av)
        end
        if mx > 1e50 || (mx > 0.0 && mx < 1e-50)
            inv_mx = T(1.0 / mx)
            P .*= inv_mx
            log_s += T(log(mx))
        end
    end
    return P, log_s
end

# ------------------------------------------------------------------------------
# Internal tree representation for SAASI (works for PhyloTree & DatedTree)
# ------------------------------------------------------------------------------

struct _SAASITree
    ntips::Int
    nnode::Int
    ntotal::Int
    root::Int
    t_back::Vector{Float64}             # backward time from most recent tip (>= 0)
    children::Vector{Vector{Int}}       # children[u] for each node u
    parent::Vector{Int}                 # parent[u] (0 for root)
    postorder_internal::Vector{Int}     # internal nodes in bottom-up postorder
    preorder_internal::Vector{Int}      # internal nodes in top-down preorder
    tip_state_lik::Matrix{Float64}      # ntips x m indicator/probability matrix
end

function _build_saasi_tree(tree::PhyloTree, m::Int)
    nt = ntips(tree)
    nn = tree.nnode
    ntotal = nt + nn
    children = [Int[] for _ in 1:ntotal]
    parent = zeros(Int, ntotal)
    for e in 1:size(tree.edge, 1)
        p = tree.edge[e, 1]
        c = tree.edge[e, 2]
        push!(children[p], c)
        parent[c] = p
    end
    r = findfirst(u -> parent[u] == 0 && !isempty(children[u]), 1:ntotal)
    r === nothing && throw(ArgumentError("Could not identify root node in PhyloTree"))

    # Verify binary internal nodes
    for u in (nt + 1):ntotal
        if length(children[u]) != 2
            throw(ArgumentError("SAASI requires a strictly binary rooted tree; node $u has $(length(children[u])) children"))
        end
    end

    # Compute node depths from root along edges
    depths = zeros(Float64, ntotal)
    el_map = Dict{Tuple{Int,Int},Float64}()
    for e in 1:size(tree.edge, 1)
        el_map[(tree.edge[e, 1], tree.edge[e, 2])] = max(0.0, tree.edge_length[e])
    end
    preorder_all = Int[]
    stack = [r]
    while !isempty(stack)
        u = pop!(stack)
        push!(preorder_all, u)
        for c in children[u]
            depths[c] = depths[u] + el_map[(u, c)]
            push!(stack, c)
        end
    end
    max_depth = maximum(depths)
    t_back = max.(0.0, max_depth .- depths)

    preorder_internal = [u for u in preorder_all if u > nt]
    postorder_internal = reverse(preorder_internal)

    tip_lik = zeros(Float64, nt, m)
    for i in 1:nt
        s = tree.tip_state[i]
        (1 <= s <= m) || throw(ArgumentError("Tip $i has state $s outside 1:$m"))
        tip_lik[i, s] = 1.0
    end

    return _SAASITree(nt, nn, ntotal, r, t_back, children, parent, postorder_internal, preorder_internal, tip_lik)
end

function _build_saasi_tree(bdt::DatedTree)
    st = _build_saasi_tree(bdt.tree, bdt.m)
    tip_lik = Float64.(bdt.sampleStates[1:bdt.n, 1:bdt.m])
    return _SAASITree(
        st.ntips, st.nnode, st.ntotal, st.root, st.t_back,
        st.children, st.parent, st.postorder_internal, st.preorder_internal,
        tip_lik
    )
end

# ------------------------------------------------------------------------------
# Step 1: Solve backward extinction/unsampled ODE E(t) ONCE on [0, t_max]
# ------------------------------------------------------------------------------

function _solve_saasi_E(
    Q::AbstractMatrix{T},
    lambda::AbstractVector{T},
    mu::AbstractVector{T},
    psi::AbstractVector{T},
    t_max::Float64;
    rho::Union{Nothing,AbstractVector{<:Real}} = nothing,
    reltol::Float64 = 1e-11,
    abstol::Float64 = 1e-13
) where {T<:Real}
    m = length(lambda)
    E0 = rho === nothing ? ones(T, m) : [one(T) - T(rho[i]) for i in 1:m]
    if t_max <= 0.0
        return t -> E0
    end
    tot_rate = [lambda[i] + mu[i] + psi[i] for i in 1:m]
    function rhs!(dE, E, p, t)
        @inbounds for i in 1:m
            Ei = E[i]
            qsum = zero(T)
            for j in 1:m
                qsum += Q[i, j] * E[j]
            end
            dE[i] = mu[i] - tot_rate[i] * Ei + lambda[i] * Ei * Ei + qsum
        end
        return nothing
    end
    prob = ODEProblem(rhs!, E0, (zero(T), T(t_max)))
    sol = solve(prob, Tsit5(); reltol = reltol, abstol = abstol, maxiters = 200_000)
    if sol.retcode != SciMLBase.ReturnCode.Success
        sol = solve(prob, Rodas5P(autodiff = false); reltol = reltol, abstol = abstol, maxiters = 200_000)
    end
    return sol
end

# Construct branch generator M(t) = Q + diag(2*lambda*E(t) - (lambda + mu + psi))
@inline function _saasi_branch_M!(
    M::Matrix{T},
    Q::AbstractMatrix{T},
    lambda::AbstractVector{T},
    mu::AbstractVector{T},
    psi::AbstractVector{T},
    Et::AbstractVector{<:Real}
) where {T<:Real}
    m = length(lambda)
    @inbounds for j in 1:m, i in 1:m
        M[i, j] = Q[i, j]
    end
    @inbounds for i in 1:m
        M[i, i] += T(2.0) * lambda[i] * T(Et[i]) - (lambda[i] + mu[i] + psi[i])
    end
    return M
end

# Build an adaptive boundary-layer partition of [tc, tp] driven solely by the
# primal variation and curvature of 2 * lambda .* E(t). Flat regions (where
# E(t) has already relaxed to its equilibrium E*) collapse to a single exact
# matrix exponential, while steep boundary layers near t = 0 refine automatically
# up to 2^max_depth subintervals without any hard global K cap.
function _saasi_adaptive_intervals(
    sol_E,
    lambda::AbstractVector{<:Real},
    tc::Float64,
    tp::Float64,
    bds_scale::Float64;
    dM_tol::Float64 = 0.04,
    hdM_tol::Float64 = 0.01,
    curv_tol::Float64 = 2e-4,
    max_depth::Int = 16
)
    m = length(lambda)
    lam_p = Float64[_primal_val(lambda[i]) for i in 1:m]
    scale_ref = max(1.0, 0.25 * bds_scale)
    dM_lim = dM_tol * scale_ref
    curv_lim = curv_tol * scale_ref
    flat_tol = 1e-11 * scale_ref
    # Each accepted interval is (a, b, is_flat)
    intervals = Tuple{Float64,Float64,Bool}[]
    # Explicit LIFO stack of (a, b, depth)
    stack = Tuple{Float64,Float64,Int}[(tc, tp, 0)]
    while !isempty(stack)
        a, b, depth = pop!(stack)
        h = b - a
        mid = 0.5 * (a + b)
        Ea = sol_E(a)
        Em = sol_E(mid)
        Eb = sol_E(b)
        dM = 0.0
        curv = 0.0
        @inbounds for i in 1:m
            ea = _primal_val(Ea[i])
            em = _primal_val(Em[i])
            eb = _primal_val(Eb[i])
            s2l = 2.0 * lam_p[i]
            dm_i = s2l * max(abs(em - ea), abs(eb - em), abs(eb - ea))
            dm_i > dM && (dM = dm_i)
            cv_i = s2l * abs(ea - 2.0 * em + eb)
            cv_i > curv && (curv = cv_i)
        end
        # On a long root-level interval near t = 0, also check quarter points before declaring flat
        if dM < flat_tol && depth == 0 && h * bds_scale > 1.0
            Eq1 = sol_E(a + 0.25 * h)
            Eq3 = sol_E(a + 0.75 * h)
            @inbounds for i in 1:m
                em = _primal_val(Em[i])
                s2l = 2.0 * lam_p[i]
                dm_q = s2l * max(abs(_primal_val(Eq1[i]) - em), abs(_primal_val(Eq3[i]) - em))
                dm_q > dM && (dM = dm_q)
            end
        end
        if dM < flat_tol
            push!(intervals, (a, b, true))
        elseif depth >= max_depth || (dM <= dM_lim && h * dM <= hdM_tol && curv <= curv_lim)
            push!(intervals, (a, b, false))
        else
            # Push right half first so left half [a, mid] is processed first (tc -> tp order)
            push!(stack, (mid, b, depth + 1))
            push!(stack, (a, mid, depth + 1))
        end
    end
    return intervals
end

# Compute exact fundamental transition matrix P(t_p, t_c) for dD/dt = M(t) D
# on [t_c, t_p] using adaptive boundary-layer 4th-order Gauss-Legendre Magnus
# (with exact single-step expm on constant-E(t) subintervals and Metzler safety
# fallback) and overflow-free scaling: P_exact = exp(log_scale) * P_scaled.
function _saasi_branch_propagator(
    sol_E,
    Q::AbstractMatrix{T},
    lambda::AbstractVector{T},
    mu::AbstractVector{T},
    psi::AbstractVector{T},
    tc::Float64,
    tp::Float64,
    rate_scale::Float64;
    dM_tol::Float64 = 0.04,
    hdM_tol::Float64 = 0.01,
    curv_tol::Float64 = 2e-4,
    max_depth::Int = 16
) where {T<:Real}
    m = length(lambda)
    dt_tot = tp - tc
    if dt_tot <= 0.0
        return Matrix{T}(I, m, m), zero(T), 0
    end
    intervals = _saasi_adaptive_intervals(
        sol_E, lambda, tc, tp, rate_scale;
        dM_tol = dM_tol, hdM_tol = hdM_tol, curv_tol = curv_tol, max_depth = max_depth
    )
    K = length(intervals)

    c1 = 0.5 - sqrt(3.0) / 6.0
    c2 = 0.5 + sqrt(3.0) / 6.0
    M1 = Matrix{T}(undef, m, m)
    M2 = Matrix{T}(undef, m, m)
    Om = Matrix{T}(undef, m, m)

    P = Matrix{T}(I, m, m)
    log_s = zero(T)

    for (a, b, is_flat) in intervals
        h = b - a
        if is_flat
            _saasi_branch_M!(M1, Q, lambda, mu, psi, sol_E(0.5 * (a + b)))
            Pk, ls_k = _saasi_expm_scaled(M1, h)
        else
            E1 = sol_E(a + c1 * h)
            E2 = sol_E(a + c2 * h)
            _saasi_branch_M!(M1, Q, lambda, mu, psi, E1)
            _saasi_branch_M!(M2, Q, lambda, mu, psi, E2)
            c_comm = -sqrt(3.0) / 12.0 * h
            comm = M1 * M2 - M2 * M1
            metzler_ok = true
            @inbounds for j in 1:m, i in 1:m
                v = T(0.5) * (M1[i, j] + M2[i, j]) + T(c_comm) * comm[i, j]
                Om[i, j] = v
                if i != j && _primal_val(v) < -1e-12
                    metzler_ok = false
                end
            end
            if !metzler_ok
                @inbounds for j in 1:m, i in 1:m
                    Om[i, j] = T(0.5) * (M1[i, j] + M2[i, j])
                end
            end
            Pk, ls_k = _saasi_expm_scaled(Om, h)
        end
        P = Pk * P
        log_s += ls_k
        # Periodic renormalization to prevent underflow/overflow
        mx = 0.0
        @inbounds for v in P
            av = abs(_primal_val(v))
            av > mx && (mx = av)
        end
        if mx > 0.0 && (mx > 1e30 || mx < 1e-30)
            inv_mx = T(1.0 / mx)
            P .*= inv_mx
            log_s += T(log(mx))
        end
    end
    return P, log_s, K
end

# Validate Q matrix
function _validate_saasi_Q(Q::AbstractMatrix{<:Real}, m::Int)
    size(Q) == (m, m) || throw(ArgumentError("Q must be an $m × $m square matrix, got $(size(Q))"))
    for i in 1:m
        rs = 0.0
        for j in 1:m
            v = _primal_val(Q[i, j])
            isfinite(v) || throw(ArgumentError("Q contains non-finite entries"))
            if i != j && v < -1e-12
                throw(ArgumentError("Off-diagonal Q[$i, $j] = $v must be non-negative"))
            end
            rs += v
        end
        abs(rs) <= 1e-8 || throw(ArgumentError("Row $i of Q must sum to 0 (got $rs)"))
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Exact ForwardDiff-compatible MTBD-SAASI tree log-likelihood
# ------------------------------------------------------------------------------

"""
    saasi_loglik(tree, Q, lambda, mu, psi; root_prior=nothing, rho=nothing,
                 oriented=false, condition_survival=false, reltol=1e-11, abstol=1e-13)

Compute the exact Multi-Type Birth-Death-Sampling (MTBD / SAASI) log-likelihood
of a rooted binary time-scaled `PhyloTree` or `DatedTree`. Fully compatible with
`ForwardDiff` automatic differentiation over `(Q, lambda, mu, psi)`.

When `oriented=false` (default), internal nodes contribute `lambda[i]` (matching
Stadler 2010 `log_ge` and BDMM unordered tree likelihoods). Setting `oriented=true`
adds `(ntips - 1) * log(2)`. Setting `condition_survival=true` conditions on the
root leaving at least one sampled descendant (`-log(sum(root_prior .* (1 .- E(t_root))))`).
"""
function saasi_loglik(
    tree::Union{PhyloTree,DatedTree},
    Q::AbstractMatrix{T1},
    lambda::AbstractVector{T2},
    mu::AbstractVector{T3},
    psi::AbstractVector{T4};
    root_prior::Union{Nothing,AbstractVector{<:Real}} = nothing,
    rho::Union{Nothing,AbstractVector{<:Real}} = nothing,
    oriented::Bool = false,
    condition_survival::Bool = false,
    reltol::Float64 = 1e-11,
    abstol::Float64 = 1e-13
) where {T1<:Real, T2<:Real, T3<:Real, T4<:Real}
    T = promote_type(
        Float64, T1, T2, T3, T4,
        root_prior === nothing ? Float64 : eltype(root_prior),
        rho === nothing ? Float64 : eltype(rho)
    )
    m = length(lambda)
    _validate_saasi_Q(Q, m)
    st = tree isa PhyloTree ? _build_saasi_tree(tree, m) : _build_saasi_tree(tree)
    QT = Matrix{T}(Q)
    lamT = Vector{T}(lambda)
    muT = Vector{T}(mu)
    psiT = Vector{T}(psi)
    rpT = root_prior === nothing ? fill(T(1.0 / m), m) : Vector{T}(root_prior)

    return _saasi_loglik_core(st, QT, lamT, muT, psiT, rpT;
                              rho = rho, oriented = oriented,
                              condition_survival = condition_survival,
                              reltol = reltol, abstol = abstol)
end

function _saasi_loglik_core(
    st::_SAASITree,
    QT::Matrix{T},
    lamT::Vector{T},
    muT::Vector{T},
    psiT::Vector{T},
    rpT::Vector{T};
    rho::Union{Nothing,AbstractVector{<:Real}} = nothing,
    oriented::Bool = false,
    condition_survival::Bool = false,
    reltol::Float64 = 1e-11,
    abstol::Float64 = 1e-13
) where {T<:Real}
    m = length(lamT)
    t_max = maximum(st.t_back)
    sol_E = _solve_saasi_E(QT, lamT, muT, psiT, t_max; rho = rho, reltol = reltol, abstol = abstol)

    rate_scale = 0.0
    @inbounds for i in 1:m
        r = _primal_val(lamT[i]) + _primal_val(muT[i]) + _primal_val(psiT[i]) + min(4.0, -_primal_val(QT[i, i]))
        r > rate_scale && (rate_scale = r)
    end

    D_bot = [zeros(T, m) for _ in 1:st.ntotal]
    log_scale = zero(T)

    # Tip initializations: D_{i,s} = psi_s * tip_lik[i, s]
    for i in 1:st.ntips
        s_sum = zero(T)
        @inbounds for k in 1:m
            w = T(st.tip_state_lik[i, k]) * psiT[k]
            D_bot[i][k] = w
            s_sum += w
        end
        if _primal_val(s_sum) <= 0.0
            return T(-Inf)
        end
        log_scale += log(s_sum)
        inv_s = one(T) / s_sum
        @inbounds for k in 1:m
            D_bot[i][k] *= inv_s
        end
    end

    node_mult = oriented ? T(2.0) : one(T)

    for u in st.postorder_internal
        c1, c2 = st.children[u][1], st.children[u][2]
        tp = st.t_back[u]
        P1, ls1, _ = _saasi_branch_propagator(sol_E, QT, lamT, muT, psiT, st.t_back[c1], tp, rate_scale)
        P2, ls2, _ = _saasi_branch_propagator(sol_E, QT, lamT, muT, psiT, st.t_back[c2], tp, rate_scale)
        D1_top = P1 * D_bot[c1]
        D2_top = P2 * D_bot[c2]
        log_scale += ls1 + ls2
        s_sum = zero(T)
        @inbounds for k in 1:m
            v = node_mult * lamT[k] * D1_top[k] * D2_top[k]
            D_bot[u][k] = v
            s_sum += v
        end
        if _primal_val(s_sum) <= 0.0 || !isfinite(_primal_val(s_sum))
            return T(-Inf)
        end
        log_scale += log(s_sum)
        inv_s = one(T) / s_sum
        @inbounds for k in 1:m
            D_bot[u][k] *= inv_s
        end
    end

    root_lik = zero(T)
    @inbounds for k in 1:m
        root_lik += rpT[k] * D_bot[st.root][k]
    end
    if _primal_val(root_lik) <= 0.0 || !isfinite(_primal_val(root_lik))
        return T(-Inf)
    end
    ll = log_scale + log(root_lik)

    if condition_survival
        E_root = sol_E(st.t_back[st.root])
        surv = zero(T)
        @inbounds for k in 1:m
            surv += rpT[k] * (one(T) - E_root[k])
        end
        if _primal_val(surv) <= 0.0
            return T(-Inf)
        end
        ll -= log(surv)
    end
    return ll
end

# ------------------------------------------------------------------------------
# Exact SAASI Ancestral State Inference + Adjoint Expected Branch Jumps
# ------------------------------------------------------------------------------

function _saasi_branch_expected_jumps(
    sol_E,
    Q::Matrix{Float64},
    lambda::Vector{Float64},
    mu::Vector{Float64},
    psi::Vector{Float64},
    tc::Float64,
    tp::Float64,
    D_bot_c::Vector{Float64},
    V_top_c::Vector{Float64},
    rate_scale::Float64
)
    m = length(lambda)
    J_e = zeros(Float64, m, m)
    dt_tot = tp - tc
    if dt_tot <= 0.0 || sum(V_top_c) <= 0.0 || sum(D_bot_c) <= 0.0
        return J_e
    end

    # Collect nonzero off-diagonal entries of Q
    pairs = Tuple{Int,Int}[]
    @inbounds for a in 1:m, b in 1:m
        if a != b && Q[a, b] > 0.0
            push!(pairs, (a, b))
        end
    end
    isempty(pairs) && return J_e

    # For small/moderate state spaces (m <= 8), differentiate the exact adaptive
    # branch propagator directly w.r.t. off-diagonal jump tilts alpha[k] (holding
    # E(t) and diagonal Q[i,i] fixed). This is exact to machine precision even on
    # arbitrarily long, stiff branches where E(t) is flat over long segments!
    if m <= 8
        function branch_logZ(alpha::AbstractVector{T}) where {T<:Real}
            QT = Matrix{T}(Q)
            @inbounds for (idx, (a, b)) in enumerate(pairs)
                QT[a, b] = alpha[idx] * T(Q[a, b])
            end
            lamT = T.(lambda); muT = T.(mu); psiT = T.(psi)
            P, ls, _ = _saasi_branch_propagator(sol_E, QT, lamT, muT, psiT, tc, tp, rate_scale)
            z = dot(T.(V_top_c), P * T.(D_bot_c))
            return (_primal_val(z) > 0.0 && isfinite(_primal_val(z))) ? (ls + log(z)) : zero(T)
        end
        g = ForwardDiff.gradient(branch_logZ, ones(Float64, length(pairs)))
        @inbounds for (idx, (a, b)) in enumerate(pairs)
            J_e[a, b] = max(0.0, g[idx])
        end
        return J_e
    end

    # For large state spaces (m > 8): O(m^2) composite Simpson quadrature on the
    # adaptive boundary-layer grid further refined so h * q_max <= 0.25 (no hard K cap).
    base_intervals = _saasi_adaptive_intervals(sol_E, lambda, tc, tp, rate_scale)
    q_max = maximum(-Q[i, i] for i in 1:m)
    grid_iv = Tuple{Float64,Float64}[]
    for (a, b, _) in base_intervals
        h = b - a
        n_sub = max(1, ceil(Int, h * max(1.0, q_max) / 0.25))
        hs = h / n_sub
        for j in 1:n_sub
            push!(grid_iv, (a + (j - 1) * hs, a + j * hs))
        end
    end
    K = length(grid_iv)
    P_half1 = Vector{Matrix{Float64}}(undef, K)
    P_half2 = Vector{Matrix{Float64}}(undef, K)
    ls_half1 = Vector{Float64}(undef, K)
    ls_half2 = Vector{Float64}(undef, K)
    M1 = Matrix{Float64}(undef, m, m)
    M2 = Matrix{Float64}(undef, m, m)
    Om = Matrix{Float64}(undef, m, m)
    gl1 = 0.5 - sqrt(3.0) / 6.0
    gl2 = 0.5 + sqrt(3.0) / 6.0

    for k in 1:K
        a, b = grid_iv[k]
        h_half = 0.5 * (b - a)
        c_comm_h = -sqrt(3.0) / 12.0 * h_half
        _saasi_branch_M!(M1, Q, lambda, mu, psi, sol_E(a + gl1 * h_half))
        _saasi_branch_M!(M2, Q, lambda, mu, psi, sol_E(a + gl2 * h_half))
        comm = M1 * M2 - M2 * M1
        @inbounds for j in 1:m, i in 1:m
            Om[i, j] = 0.5 * (M1[i, j] + M2[i, j]) + c_comm_h * comm[i, j]
        end
        P_half1[k], ls_half1[k] = _saasi_expm_scaled(Om, h_half)

        tm = a + h_half
        _saasi_branch_M!(M1, Q, lambda, mu, psi, sol_E(tm + gl1 * h_half))
        _saasi_branch_M!(M2, Q, lambda, mu, psi, sol_E(tm + gl2 * h_half))
        comm = M1 * M2 - M2 * M1
        @inbounds for j in 1:m, i in 1:m
            Om[i, j] = 0.5 * (M1[i, j] + M2[i, j]) + c_comm_h * comm[i, j]
        end
        P_half2[k], ls_half2[k] = _saasi_expm_scaled(Om, h_half)
    end

    D_grid = Vector{Vector{Float64}}(undef, K + 1)
    D_mid  = Vector{Vector{Float64}}(undef, K)
    logD_grid = Vector{Float64}(undef, K + 1)
    logD_mid  = Vector{Float64}(undef, K)
    d0_s = sum(D_bot_c)
    D_grid[1] = D_bot_c ./ d0_s
    logD_grid[1] = log(d0_s)
    for k in 1:K
        dm = P_half1[k] * D_grid[k]; sm = sum(abs, dm)
        D_mid[k] = sm > 0.0 ? (dm ./ sm) : dm
        logD_mid[k] = sm > 0.0 ? (logD_grid[k] + ls_half1[k] + log(sm)) : -Inf
        dn = P_half2[k] * D_mid[k]; sn = sum(abs, dn)
        D_grid[k + 1] = sn > 0.0 ? (dn ./ sn) : dn
        logD_grid[k + 1] = sn > 0.0 ? (logD_mid[k] + ls_half2[k] + log(sn)) : -Inf
    end

    U_grid = Vector{Vector{Float64}}(undef, K + 1)
    U_mid  = Vector{Vector{Float64}}(undef, K)
    logU_grid = Vector{Float64}(undef, K + 1)
    logU_mid  = Vector{Float64}(undef, K)
    uK_s = sum(V_top_c)
    U_grid[K + 1] = V_top_c ./ uK_s
    logU_grid[K + 1] = log(uK_s)
    for k in K:-1:1
        um = P_half2[k]' * U_grid[k + 1]; sm = sum(abs, um)
        U_mid[k] = sm > 0.0 ? (um ./ sm) : um
        logU_mid[k] = sm > 0.0 ? (logU_grid[k + 1] + ls_half2[k] + log(sm)) : -Inf
        un = P_half1[k]' * U_mid[k]; sn = sum(abs, un)
        U_grid[k] = sn > 0.0 ? (un ./ sn) : un
        logU_grid[k] = sn > 0.0 ? (logU_mid[k] + ls_half1[k] + log(sn)) : -Inf
    end

    z_top = dot(U_grid[K + 1], D_grid[K + 1])
    (z_top <= 0.0 || !isfinite(z_top)) && return J_e
    log_Z = logU_grid[K + 1] + logD_grid[K + 1] + log(z_top)

    for k in 1:K
        hk = grid_iv[k][2] - grid_iv[k][1]
        w_end = hk / 6.0; w_mid = 4.0 * hk / 6.0
        f0 = exp(logU_grid[k] + logD_grid[k] - log_Z)
        fm = exp(logU_mid[k]  + logD_mid[k]  - log_Z)
        f1 = exp(logU_grid[k + 1] + logD_grid[k + 1] - log_Z)
        u0 = U_grid[k];     d0 = D_grid[k]
        um = U_mid[k];      dm = D_mid[k]
        u1 = U_grid[k + 1]; d1 = D_grid[k + 1]
        @inbounds for (a, b) in pairs
            J_e[a, b] += Q[a, b] * (w_end * f0 * u0[a] * d0[b] +
                                    w_mid * fm * um[a] * dm[b] +
                                    w_end * f1 * u1[a] * d1[b])
        end
    end
    return J_e
end

"""
    saasi(tree, Q, pars::SAASIParams; mode=:exact, compute_jumps=true,
          rho=nothing, sensitivity_test=false, n_sensitivity=10,
          rng=StableRNG(42), reltol=1e-11, abstol=1e-13) -> SAASIResult

Run Sampling-Aware Ancestral State Inference (SAASI; Song et al., Nature
Communications 2026) on a rooted binary `PhyloTree` or `DatedTree`.

Modes:
- `mode = :exact` (default): exact Multi-Type Birth-Death-Sampling marginal
  ancestral state reconstruction using backward `(D, E)` peeling and exact
  adjoint pre-order message passing `U_c = P_e' * V_{p->c}` (including sibling
  subtrees and diagonal birth-death-sampling survival weights), plus exact
  adjoint stochastic-mapping expected forward jumps `E[J_{a -> b} | T]`.
- `mode = :saasi_r`: compatibility mode reproducing the pre-order heuristic in
  the `MAGPIE-SFU/saasi` R package (`Q'`-only forward pass) for direct comparison.
"""
function saasi(
    tree::Union{PhyloTree,DatedTree},
    Q::AbstractMatrix{<:Real},
    pars::SAASIParams;
    mode::Symbol = :exact,
    compute_jumps::Bool = true,
    rho::Union{Nothing,AbstractVector{<:Real}} = nothing,
    sensitivity_test::Bool = false,
    n_sensitivity::Int = 10,
    rng::AbstractRNG = StableRNG(42),
    reltol::Float64 = 1e-11,
    abstol::Float64 = 1e-13
)
    mode in (:exact, :saasi_r) || throw(ArgumentError("mode must be :exact or :saasi_r, got :$mode"))
    m = length(pars.states)
    QF = Float64.(Matrix(Q))
    _validate_saasi_Q(QF, m)
    st = tree isa PhyloTree ? _build_saasi_tree(tree, m) : _build_saasi_tree(tree)

    res = _saasi_core(st, QF, pars; mode = mode, compute_jumps = compute_jumps,
                      rho = rho, reltol = reltol, abstol = abstol)

    if !sensitivity_test
        return res
    end

    # ±10% uniform perturbation sensitivity test (matches MAGPIE-SFU/saasi)
    base_modes = [argmax(@view res.internal_probs[i, :]) for i in 1:st.nnode]
    diffs = Float64[]
    for _ in 1:n_sensitivity
        lam_p = [pars.lambda[i] * (0.9 + 0.2 * rand(rng)) for i in 1:m]
        mu_p  = [pars.mu[i]     * (0.9 + 0.2 * rand(rng)) for i in 1:m]
        psi_p = [pars.psi[i]    * (0.9 + 0.2 * rand(rng)) for i in 1:m]
        pars_p = SAASIParams(pars.states, lam_p, mu_p, psi_p; root_prior = pars.root_prior)
        rp = _saasi_core(st, QF, pars_p; mode = mode, compute_jumps = false,
                         rho = rho, reltol = reltol, abstol = abstol)
        p_modes = [argmax(@view rp.internal_probs[i, :]) for i in 1:st.nnode]
        push!(diffs, Float64(count(i -> p_modes[i] != base_modes[i], 1:st.nnode)))
    end

    return SAASIResult(
        res.states, res.node_probs, res.internal_probs, res.root_probs,
        res.loglik, res.expected_jumps, res.modal_state_jumps,
        res.mode, mean(diffs)
    )
end

function _saasi_core(
    st::_SAASITree,
    Q::Matrix{Float64},
    pars::SAASIParams;
    mode::Symbol = :exact,
    compute_jumps::Bool = true,
    rho::Union{Nothing,AbstractVector{<:Real}} = nothing,
    reltol::Float64 = 1e-11,
    abstol::Float64 = 1e-13
)
    m = length(pars.states)
    lam = pars.lambda
    mu  = pars.mu
    psi = pars.psi
    rp  = pars.root_prior

    t_max = maximum(st.t_back)
    sol_E = _solve_saasi_E(Q, lam, mu, psi, t_max; rho = rho, reltol = reltol, abstol = abstol)

    rate_scale = 0.0
    for i in 1:m
        r = lam[i] + mu[i] + psi[i] + min(4.0, -Q[i, i])
        r > rate_scale && (rate_scale = r)
    end

    # Post-order pass: store normalized D_bot[u], D_top[c], and branch propagators P_edge[c]
    D_bot = [zeros(Float64, m) for _ in 1:st.ntotal]
    D_top = [zeros(Float64, m) for _ in 1:st.ntotal]
    P_edge = Vector{Matrix{Float64}}(undef, st.ntotal)
    log_scale = 0.0

    for i in 1:st.ntips
        w = st.tip_state_lik[i, :] .* psi
        s = sum(w)
        s > 0.0 || throw(DomainError(psi, "Tip $i has zero likelihood under provided psi"))
        D_bot[i] = w ./ s
        log_scale += log(s)
    end

    for u in st.postorder_internal
        c1, c2 = st.children[u][1], st.children[u][2]
        tp = st.t_back[u]
        P1, ls1, _ = _saasi_branch_propagator(sol_E, Q, lam, mu, psi, st.t_back[c1], tp, rate_scale)
        P2, ls2, _ = _saasi_branch_propagator(sol_E, Q, lam, mu, psi, st.t_back[c2], tp, rate_scale)
        P_edge[c1] = P1
        P_edge[c2] = P2
        D1 = max.(0.0, P1 * D_bot[c1])
        D2 = max.(0.0, P2 * D_bot[c2])
        D_top[c1] = D1
        D_top[c2] = D2
        log_scale += ls1 + ls2

        # Unordered tree density (lambda_i * D1_i * D2_i); factor of 2 cancels in all posteriors
        v = lam .* D1 .* D2
        s = sum(v)
        if s > 0.0 && isfinite(s)
            D_bot[u] = v ./ s
            log_scale += log(s)
        else
            D_bot[u] = fill(1.0 / m, m)
            log_scale = -Inf
        end
    end

    root_unnorm = rp .* D_bot[st.root]
    rs = sum(root_unnorm)
    loglik = (rs > 0.0 && isfinite(log_scale)) ? (log_scale + log(rs)) : -Inf
    root_probs = rs > 0.0 ? (root_unnorm ./ rs) : copy(rp)

    node_probs = zeros(Float64, st.ntotal, m)
    for i in 1:st.ntips
        s = sum(st.tip_state_lik[i, :])
        node_probs[i, :] .= s > 0.0 ? (st.tip_state_lik[i, :] ./ s) : fill(1.0 / m, m)
    end
    node_probs[st.root, :] .= root_probs

    # Pre-order pass
    U_node = [zeros(Float64, m) for _ in 1:st.ntotal]
    V_top  = [zeros(Float64, m) for _ in 1:st.ntotal]
    U_node[st.root] = copy(rp)

    if mode == :exact
        for u in st.preorder_internal
            c1, c2 = st.children[u][1], st.children[u][2]
            for (c, sib) in ((c1, c2), (c2, c1))
                # Outside likelihood just below parent u on child c's branch (integrating sibling!)
                V = U_node[u] .* lam .* D_top[sib]
                vs = sum(V)
                V = vs > 0.0 ? (V ./ vs) : fill(1.0 / m, m)
                V_top[c] = V
                # Exact adjoint propagation forward in time from parent u down to child c
                Uc = max.(0.0, P_edge[c]' * V)
                us = sum(Uc)
                U_node[c] = us > 0.0 ? (Uc ./ us) : fill(1.0 / m, m)
                if c > st.ntips
                    post = U_node[c] .* D_bot[c]
                    ps = sum(post)
                    node_probs[c, :] .= ps > 0.0 ? (post ./ ps) : U_node[c]
                end
            end
        end
    else
        # :saasi_r compatibility mode: mirrors MAGPIE-SFU/saasi R/saasi.R pre-order heuristic
        # (Q'-only forward pass over branch length tp - tc without sibling conditioning)
        QT_mat = Matrix(Q')
        for u in st.preorder_internal
            c1, c2 = st.children[u][1], st.children[u][2]
            tp = st.t_back[u]
            for c in (c1, c2)
                c <= st.ntips && continue
                p_par = vec(node_probs[u, :])
                w = lam .* abs.(p_par .* D_bot[c])
                ws = sum(w)
                w = ws > 0.0 ? (w ./ ws) : p_par
                dt_e = max(0.0, tp - st.t_back[c])
                P_q, _ = _saasi_expm_scaled(QT_mat, dt_e)
                fwd = max.(0.0, P_q * w)
                post = D_bot[c] .* fwd
                ps = sum(post)
                node_probs[c, :] .= ps > 0.0 ? (post ./ ps) : D_bot[c]
            end
        end
    end

    # Exact expected forward jumps via adjoint stochastic mapping (for :exact mode)
    expected_jumps = zeros(Float64, m, m)
    if compute_jumps && mode == :exact
        for u in st.preorder_internal
            tp = st.t_back[u]
            for c in st.children[u]
                J_e = _saasi_branch_expected_jumps(
                    sol_E, Q, lam, mu, psi,
                    st.t_back[c], tp, D_bot[c], V_top[c], rate_scale
                )
                expected_jumps .+= J_e
            end
        end
    end

    # Modal-state parent -> child transition counts across all edges
    modal_jumps = zeros(Int, m, m)
    for u in st.preorder_internal
        su = argmax(@view node_probs[u, :])
        for c in st.children[u]
            sc = argmax(@view node_probs[c, :])
            if su != sc
                modal_jumps[su, sc] += 1
            end
        end
    end

    internal_probs = copy(node_probs[(st.ntips + 1):st.ntotal, :])
    return SAASIResult(
        copy(pars.states), node_probs, internal_probs, root_probs,
        loglik, expected_jumps, modal_jumps, mode, NaN
    )
end

# ------------------------------------------------------------------------------
# Single-type Birth-Death-Sampling parameter estimation (Stadler 2010 + LTT)
# Faithful Julia port of MAGPIE-SFU/saasi::estimate_bds_parameters
# ------------------------------------------------------------------------------

function _bds_log_q(t::Float64, lambda::Float64, mu::Float64, psi::Float64)
    c1 = sqrt((lambda - mu - psi)^2 + 4.0 * lambda * psi)
    c2 = (-lambda + mu + psi) / c1
    term = 2.0 * (1.0 - c2 * c2)
    term <= 0.0 && return -Inf
    A = log(term)
    B = -c1 * t + 2.0 * log(abs(1.0 - c2))
    C =  c1 * t + 2.0 * log(abs(1.0 + c2))
    mx = max(A, max(B, C))
    return mx + log(exp(A - mx) + exp(B - mx) + exp(C - mx))
end

"""
    bds_single_type_loglik(tree, lambda, mu, psi; include_root_q=true) -> Float64

Exact Stadler (2010) single-type birth-death-sampling crown-tree log-likelihood.
When `include_root_q=true` (default), includes the exact `-log q(t_root)` factor
from the two crown branches descending from the root (matching `saasi_loglik` for
1-state and symmetric multi-state models to machine precision). Setting
`include_root_q=false` reproduces `saasi:::log_ge` from `MAGPIE-SFU/saasi`.
"""
function bds_single_type_loglik(
    tree::Union{PhyloTree,DatedTree},
    lambda::Real,
    mu::Real,
    psi::Real;
    include_root_q::Bool = true
)
    (lambda > 0 && mu >= 0 && psi > 0) || return -Inf
    st = tree isa PhyloTree ? _build_saasi_tree(tree, max(1, maximum(tree.tip_state))) : _build_saasi_tree(tree)
    lamF, muF, psiF = Float64(lambda), Float64(mu), Float64(psi)
    ll = st.nnode * log(lamF) + st.ntips * log(psiF)
    for i in 1:st.ntips
        ll += _bds_log_q(st.t_back[i], lamF, muF, psiF)
    end
    for u in (st.ntips + 1):st.ntotal
        ll -= _bds_log_q(st.t_back[u], lamF, muF, psiF)
    end
    if include_root_q
        ll -= _bds_log_q(st.t_back[st.root], lamF, muF, psiF)
    end
    return ll
end

function _estimate_ltt_net_rate(st::_SAASITree, trim::Tuple{Float64,Float64})
    max_t = maximum(st.t_back)
    # Internal node depths from root (positive)
    bt = sort([max_t - st.t_back[u] for u in (st.ntips + 1):st.ntotal])
    bt = filter(x -> x > 0.0, bt)
    length(bt) < 3 && return NaN
    L = collect(2.0:(length(bt) + 1.0))
    tmin = quantile(bt, trim[1])
    tmax = quantile(bt, trim[2])
    idx = findall(i -> tmin <= bt[i] <= tmax, eachindex(bt))
    length(idx) < 2 && return NaN
    xs = bt[idx]
    ys = log.(L[idx])
    xm = mean(xs); ym = mean(ys)
    denom = sum((x - xm)^2 for x in xs)
    denom <= 1e-15 && return NaN
    return sum((xs[i] - xm) * (ys[i] - ym) for i in eachindex(xs)) / denom
end

"""
    estimate_bds_parameters(tree; mu, trim=(0.10, 0.50), n_starts=50,
                            force_two_step=false, psi_max=7.0,
                            r0_min=1.0, r0_max=5.0,
                            infectious_period_min=nothing,
                            infectious_period_max=nothing,
                            rng=StableRNG(123)) -> BDSParamsEstimate

Estimate single-type birth-death-sampling parameters `(lambda, psi)` given fixed
removal rate `mu` and epidemiological bounds, matching `MAGPIE-SFU/saasi::estimate_bds_parameters`.
"""
function estimate_bds_parameters(
    tree::Union{PhyloTree,DatedTree};
    mu::Real,
    trim::Tuple{Float64,Float64} = (0.10, 0.50),
    n_starts::Int = 50,
    force_two_step::Bool = false,
    psi_max::Real = 7.0,
    r0_min::Real = 1.0,
    r0_max::Real = 5.0,
    infectious_period_min::Union{Nothing,Real} = nothing,
    infectious_period_max::Union{Nothing,Real} = nothing,
    rng::AbstractRNG = StableRNG(123)
)
    muF = Float64(mu)
    muF >= 0.0 || throw(ArgumentError("mu must be non-negative"))
    st = tree isa PhyloTree ? _build_saasi_tree(tree, max(1, maximum(tree.tip_state))) : _build_saasi_tree(tree)

    rem_min = infectious_period_max === nothing ? 0.0 : 1.0 / Float64(infectious_period_max)
    rem_max = infectious_period_min === nothing ? Inf : 1.0 / Float64(infectious_period_min)
    psi_min = max(1e-6, rem_min - muF)
    psi_max_eff = min(Float64(psi_max), isfinite(rem_max) ? (rem_max - muF) : Inf)
    psi_max_eff >= psi_min || throw(ArgumentError("Infeasible psi range [$psi_min, $psi_max_eff] for mu=$muF"))

    lam_min = max(Float64(r0_min) * max(rem_min, muF + psi_min), rem_min + 1e-6)
    lam_max = isfinite(rem_max) ? Float64(r0_max) * rem_max : Float64(r0_max) * max(100.0, muF + psi_max_eff)
    lam_min < lam_max || throw(ArgumentError("Infeasible lambda range [$lam_min, $lam_max]"))

    function neg_obj(par)
        lam, ps = par[1], par[2]
        (lam <= 0.0 || ps <= 0.0) && return 1e12
        ll = bds_single_type_loglik(tree, lam, muF, ps)
        isfinite(ll) || return 1e12
        r0 = lam / (muF + ps)
        pen = 0.0
        if r0 < r0_min
            pen += 1000.0 * (r0_min - r0)^2
        elseif r0 > r0_max
            pen += 1000.0 * (r0 - r0_max)^2
        end
        return -ll + pen
    end

    lower = [lam_min, psi_min]
    upper = [lam_max, psi_max_eff]
    best_val = Inf
    best_par = [0.5 * (lam_min + lam_max), 0.5 * (psi_min + psi_max_eff)]

    starts = Vector{Vector{Float64}}()
    for _ in 1:(n_starts * 100)
        length(starts) >= n_starts && break
        ps0 = psi_min + rand(rng) * (psi_max_eff - psi_min)
        rem0 = muF + ps0
        (rem0 < rem_min || rem0 > rem_max) && continue
        l_lo = max(lam_min, Float64(r0_min) * rem0, rem0 + 1e-4)
        l_hi = min(lam_max, Float64(r0_max) * rem0)
        l_lo < l_hi || continue
        lam0 = l_lo + rand(rng) * (l_hi - l_lo)
        push!(starts, [lam0, ps0])
    end
    isempty(starts) && push!(starts, best_par)

    for s0 in starts
        try
            opt = optimize(neg_obj, lower, upper, s0, Fminbox(LBFGS()),
                           Optim.Options(iterations = 500, g_tol = 1e-8))
            v = Optim.minimum(opt)
            if isfinite(v) && v < best_val
                best_val = v
                best_par = copy(Optim.minimizer(opt))
            end
        catch
        end
    end

    mle_lam, mle_psi = best_par[1], best_par[2]
    mle_ll = bds_single_type_loglik(tree, mle_lam, muF, mle_psi)

    a = _estimate_ltt_net_rate(st, trim)
    b = mle_lam / (mle_psi + muF)

    final_lam = mle_lam
    final_psi = mle_psi
    meth = :mle_constrained

    if isfinite(a) && abs(b - 1.0) >= 0.02
        est_psi = (a + muF - b * muF) / (b - 1.0)
        est_lam = a + muF + est_psi
        ok = est_psi > 0.0 && est_lam > 0.0
        if ok
            rem = muF + est_psi
            r0 = est_lam / rem
            ip = 1.0 / rem
            ok = ok && (est_lam > rem) && (r0_min <= r0 <= r0_max) && (est_psi <= psi_max)
            infectious_period_min !== nothing && (ok = ok && ip >= infectious_period_min)
            infectious_period_max !== nothing && (ok = ok && ip <= infectious_period_max)
        end
        if ok || (force_two_step && est_psi > 0.0 && est_lam > 0.0)
            final_lam = est_lam
            final_psi = est_psi
            meth = ok ? :two_step_constrained : :two_step_forced
        end
    end

    r0_fin = final_lam / (muF + final_psi)
    ip_fin = 1.0 / (muF + final_psi)
    return BDSParamsEstimate(final_lam, final_psi, muF, r0_fin, ip_fin, a, mle_ll, meth)
end

# ------------------------------------------------------------------------------
# Native CTMC transition rate matrix estimator (:ER, :SYM, :ARD)
# ------------------------------------------------------------------------------

function _pack_Q_from_theta(theta::AbstractVector{T}, m::Int, model::Symbol) where {T<:Real}
    Q = zeros(T, m, m)
    if model == :ER
        r = exp(theta[1])
        @inbounds for i in 1:m, j in 1:m
            i != j && (Q[i, j] = r)
        end
    elseif model == :SYM
        idx = 1
        @inbounds for i in 1:m, j in (i + 1):m
            r = exp(theta[idx])
            Q[i, j] = r
            Q[j, i] = r
            idx += 1
        end
    elseif model == :ARD
        idx = 1
        @inbounds for i in 1:m, j in 1:m
            if i != j
                Q[i, j] = exp(theta[idx])
                idx += 1
            end
        end
    else
        throw(ArgumentError("model must be :ER, :SYM, or :ARD, got :$model"))
    end
    @inbounds for i in 1:m
        s = zero(T)
        for j in 1:m
            i != j && (s += Q[i, j])
        end
        Q[i, i] = -s
    end
    return Q
end

function _nparams_Q(m::Int, model::Symbol)
    model == :ER  && return 1
    model == :SYM && return div(m * (m - 1), 2)
    model == :ARD && return m * (m - 1)
    throw(ArgumentError("model must be :ER, :SYM, or :ARD, got :$model"))
end

function _ctmc_loglik(st::_SAASITree, Q::Matrix{T}, rp::Vector{T}) where {T<:Real}
    m = size(Q, 1)
    L = [zeros(T, m) for _ in 1:st.ntotal]
    log_s = zero(T)
    for i in 1:st.ntips
        L[i] = T.(st.tip_state_lik[i, :])
    end
    for u in st.postorder_internal
        c1, c2 = st.children[u][1], st.children[u][2]
        P1, ls1 = _saasi_expm_scaled(Q, max(0.0, st.t_back[u] - st.t_back[c1]))
        P2, ls2 = _saasi_expm_scaled(Q, max(0.0, st.t_back[u] - st.t_back[c2]))
        v = (P1 * L[c1]) .* (P2 * L[c2])
        s = sum(v)
        (_primal_val(s) <= 0.0 || !isfinite(_primal_val(s))) && return T(-Inf)
        L[u] = v ./ s
        log_s += ls1 + ls2 + log(s)
    end
    rl = dot(rp, L[st.root])
    (_primal_val(rl) <= 0.0 || !isfinite(_primal_val(rl))) && return T(-Inf)
    return log_s + log(rl)
end

"""
    estimate_transition_rates(tree; nstates=nothing, model=:ER, root_prior=:flat) -> Matrix{Float64}

Estimate the discrete-trait CTMC transition rate matrix `Q` by maximum likelihood
(matching `MAGPIE-SFU/saasi::estimate_transition_rates` without R dependencies).
Supports `model = :ER` (equal rates), `:SYM` (symmetric), or `:ARD` (all rates different).
"""
function estimate_transition_rates(
    tree::Union{PhyloTree,DatedTree};
    nstates::Union{Nothing,Int} = nothing,
    model::Symbol = :ER,
    root_prior::Symbol = :flat
)
    m = if tree isa DatedTree
        tree.m
    else
        nstates === nothing ? maximum(tree.tip_state) : nstates
    end
    st = tree isa PhyloTree ? _build_saasi_tree(tree, m) : _build_saasi_tree(tree)
    k = _nparams_Q(m, model)
    t_span = max(1e-3, maximum(st.t_back))
    r0 = log(1.0 / t_span)
    rp_flat = fill(1.0 / m, m)

    lower = fill(-14.0, k)
    upper = fill(6.0, k)

    function nll(theta)
        any(x -> _primal_val(x) < -16.0 || _primal_val(x) > 8.0, theta) && return eltype(theta)(1e12)
        Q = _pack_Q_from_theta(theta, m, model)
        rp = root_prior == :flat ? eltype(theta).(rp_flat) : begin
            # Stationary root prior for m=2 or flat fallback
            if m == 2
                q12, q21 = Q[1, 2], Q[2, 1]
                s = q12 + q21
                _primal_val(s) > 0.0 ? [q21 / s, q12 / s] : eltype(theta).(rp_flat)
            else
                eltype(theta).(rp_flat)
            end
        end
        ll = _ctmc_loglik(st, Q, rp)
        return isfinite(_primal_val(ll)) ? -ll : eltype(theta)(1e12)
    end

    starts = [fill(clamp(r0 + s, -12.0, 4.0), k) for s in (0.0, -2.0, 2.0)]
    if model == :ARD && k == 2
        push!(starts, [clamp(r0 - 3.0, -12.0, 4.0), clamp(r0 + 0.5, -12.0, 4.0)])
        push!(starts, [clamp(r0 + 0.5, -12.0, 4.0), clamp(r0 - 3.0, -12.0, 4.0)])
    end

    best_val = Inf
    best_th = copy(starts[1])
    for th0 in starts
        v0 = nll(th0)
        if v0 < best_val
            best_val = v0
            best_th = copy(th0)
        end
        try
            opt = optimize(nll, lower, upper, th0, Fminbox(LBFGS()),
                           Optim.Options(iterations = 300, g_tol = 1e-8); autodiff = :forward)
            if Optim.minimum(opt) < best_val
                best_val = Optim.minimum(opt)
                best_th = copy(Optim.minimizer(opt))
            end
        catch
            try
                opt_nm = optimize(nll, lower, upper, th0, Fminbox(NelderMead()),
                                  Optim.Options(iterations = 600))
                if Optim.minimum(opt_nm) < best_val
                    best_val = Optim.minimum(opt_nm)
                    best_th = copy(Optim.minimizer(opt_nm))
                end
            catch
            end
        end
    end
    return _pack_Q_from_theta(best_th, m, model)
end

# ------------------------------------------------------------------------------
# Joint exact MTBD-SAASI Maximum Likelihood Estimation (ForwardDiff + L-BFGS)
# ------------------------------------------------------------------------------

"""
    fit_saasi_ml(tree, pars::SAASIParams; model=:ARD, estimate_lambda=false,
                 estimate_psi_scale=false, condition_survival=false,
                 maxiters=200) -> SAASIFit

Jointly estimate the transition rate matrix `Q` (and optionally a global birth-rate
or sampling-rate scale multiplier) directly under the exact MTBD-SAASI log-likelihood
`saasi_loglik` using `ForwardDiff` + L-BFGS, then return the full `SAASIResult`
including marginal node posteriors and exact expected forward jumps.
"""
function fit_saasi_ml(
    tree::Union{PhyloTree,DatedTree},
    pars::SAASIParams;
    model::Symbol = :ARD,
    estimate_lambda::Bool = false,
    estimate_psi_scale::Bool = false,
    condition_survival::Bool = false,
    maxiters::Int = 200
)
    m = length(pars.states)
    st = tree isa PhyloTree ? _build_saasi_tree(tree, m) : _build_saasi_tree(tree)
    kQ = _nparams_Q(m, model)
    npar = kQ + (estimate_lambda ? 1 : 0) + (estimate_psi_scale ? 1 : 0)

    # Initialize Q from CTMC MLE (clamped strictly inside optimization box)
    Q_init = estimate_transition_rates(tree; nstates = m, model = model)
    th0 = zeros(Float64, npar)
    if model == :ER
        th0[1] = clamp(log(max(1e-5, Q_init[1, 2])), -10.0, 4.0)
    elseif model == :SYM
        idx = 1
        for i in 1:m, j in (i + 1):m
            th0[idx] = clamp(log(max(1e-5, Q_init[i, j])), -10.0, 4.0); idx += 1
        end
    else
        idx = 1
        for i in 1:m, j in 1:m
            if i != j
                th0[idx] = clamp(log(max(1e-5, Q_init[i, j])), -10.0, 4.0); idx += 1
            end
        end
    end

    function unpack(theta::AbstractVector{T}) where {T<:Real}
        Q = _pack_Q_from_theta(@view(theta[1:kQ]), m, model)
        pos = kQ
        lam_mult = estimate_lambda ? exp(theta[pos += 1]) : one(T)
        psi_mult = estimate_psi_scale ? exp(theta[pos += 1]) : one(T)
        lam = [T(pars.lambda[i]) * lam_mult for i in 1:m]
        mu  = [T(pars.mu[i]) for i in 1:m]
        psi = [T(pars.psi[i]) * psi_mult for i in 1:m]
        rp  = [T(pars.root_prior[i]) for i in 1:m]
        return Q, lam, mu, psi, rp
    end

    lower = fill(-14.0, npar)
    upper = fill(4.0, npar)

    function nll(theta::AbstractVector{T}) where {T<:Real}
        any(x -> _primal_val(x) < -16.0 || _primal_val(x) > 6.0, theta) && return T(1e12)
        Q, lam, mu, psi, rp = unpack(theta)
        ll = _saasi_loglik_core(st, Q, lam, mu, psi, rp;
                                condition_survival = condition_survival,
                                reltol = 1e-8, abstol = 1e-10)
        return isfinite(_primal_val(ll)) ? -ll : T(1e12)
    end

    # Multi-start: CTMC MLE + symmetric interior point
    t_span = max(0.1, maximum(st.t_back))
    r_sym = clamp(log(1.0 / t_span), -8.0, 2.5)
    starts = Vector{Vector{Float64}}()
    push!(starts, copy(th0))
    th_sym = zeros(Float64, npar)
    th_sym[1:kQ] .= r_sym
    push!(starts, th_sym)

    best_val = Inf
    best_th = copy(th_sym)
    conv = false
    for s0 in starts
        v0 = nll(s0)
        if v0 < best_val
            best_val = v0
            best_th = copy(s0)
        end
        try
            opt = optimize(nll, lower, upper, s0, Fminbox(LBFGS()),
                           Optim.Options(iterations = maxiters, g_tol = 1e-7);
                           autodiff = :forward)
            if Optim.minimum(opt) < best_val
                best_val = Optim.minimum(opt)
                best_th = copy(Optim.minimizer(opt))
                conv = Optim.converged(opt)
            end
        catch
            try
                opt_nm = optimize(nll, lower, upper, s0, Fminbox(NelderMead()),
                                  Optim.Options(iterations = maxiters * 3))
                if Optim.minimum(opt_nm) < best_val
                    best_val = Optim.minimum(opt_nm)
                    best_th = copy(Optim.minimizer(opt_nm))
                    conv = Optim.converged(opt_nm)
                end
            catch
            end
        end
    end

    Q_hat, lam_hat, mu_hat, psi_hat, _ = unpack(best_th)
    pars_hat = SAASIParams(pars.states, Float64.(lam_hat), Float64.(mu_hat), Float64.(psi_hat);
                           root_prior = pars.root_prior)
    res = saasi(tree, Q_hat, pars_hat; mode = :exact, compute_jumps = true)
    return SAASIFit(Q_hat, pars_hat, res, res.loglik, model, conv)
end

# ------------------------------------------------------------------------------
# Exact Multi-Type Birth-Death-Sampling Tree Simulator (sim_bds_tree)
# Matches MAGPIE-SFU/saasi & yexuansong/saasi_manuscript simulation process
# ------------------------------------------------------------------------------

"""
    sim_bds_tree(pars::SAASIParams, Q::AbstractMatrix{<:Real};
                 x0=1, max_taxa=200, max_t=10.0, min_tips=10,
                 sampled_only=true, max_attempts=200, rng=StableRNG(42))

Simulate a rooted binary tree under the Multi-Type Birth-Death-Sampling (MTBD)
process with per-state birth (`lambda`), death (`mu`), sampling (`psi`), and
anagenetic state transition matrix `Q` (matching `MAGPIE-SFU/saasi::sim_bds_tree`).

When `sampled_only=true` (default), only continuously sampled (`psi`) lineages
are retained in the pruned phylogeny (matching `E(0) = 1`, `rho = 0` in SAASI).
Returns a named tuple `(tree, internal_states, tip_states, node_states, t_end)`.
"""
function sim_bds_tree(
    pars::SAASIParams,
    Q::AbstractMatrix{<:Real};
    x0::Int = 1,
    max_taxa::Int = 200,
    max_t::Real = 10.0,
    min_tips::Int = 10,
    sampled_only::Bool = true,
    max_attempts::Int = 200,
    rng::AbstractRNG = StableRNG(42)
)
    m = length(pars.states)
    QF = Float64.(Matrix(Q))
    _validate_saasi_Q(QF, m)
    (1 <= x0 <= m) || throw(ArgumentError("x0 must be in 1:$m, got $x0"))
    max_tF = Float64(max_t)

    # Precompute per-state total event rates: lambda + mu + psi + sum_{j!=i} Q[i,j]
    r_state = [pars.lambda[i] + pars.mu[i] + pars.psi[i] - QF[i, i] for i in 1:m]

    for _ in 1:max_attempts
        # Edge/lineage table (1-based lineage IDs)
        parent_id = Int[0]
        left_id   = Int[0]
        right_id  = Int[0]
        t_start   = Float64[0.0]
        t_end_lin = Float64[0.0]
        cur_state = Int[x0]
        end_state = Int[x0]
        is_split  = Bool[false]
        is_ext    = Bool[false]
        is_samp   = Bool[false]

        active_by_state = [Int[] for _ in 1:m]
        push!(active_by_state[x0], 1)
        n_active = 1
        n_sampled = 0
        t = 0.0

        while n_active > 0 && n_active <= max_taxa
            # Total hazard across active lineages
            r_tot = 0.0
            @inbounds for s in 1:m
                r_tot += length(active_by_state[s]) * r_state[s]
            end
            r_tot <= 0.0 && break
            dt = -log(rand(rng)) / r_tot
            if t + dt > max_tF
                t = max_tF
                break
            end
            t += dt

            # Choose state proportional to n_s * r_state[s]
            u = rand(rng) * r_tot
            acc = 0.0
            s_pick = m
            @inbounds for s in 1:m
                acc += length(active_by_state[s]) * r_state[s]
                if u <= acc
                    s_pick = s
                    break
                end
            end

            # Choose a random active lineage in state s_pick
            pool = active_by_state[s_pick]
            pos = rand(rng, 1:length(pool))
            lin = pool[pos]

            # Choose event type
            ev_u = rand(rng) * r_state[s_pick]
            if ev_u < pars.lambda[s_pick]
                # Speciation
                if n_active >= max_taxa
                    break
                end
                # Remove lin from active pool
                pool[pos] = pool[end]; pop!(pool)
                is_split[lin] = true
                t_end_lin[lin] = t
                end_state[lin] = s_pick

                c1 = length(parent_id) + 1
                c2 = c1 + 1
                left_id[lin] = c1; right_id[lin] = c2
                for _ in 1:2
                    push!(parent_id, lin); push!(left_id, 0); push!(right_id, 0)
                    push!(t_start, t); push!(t_end_lin, t)
                    push!(cur_state, s_pick); push!(end_state, s_pick)
                    push!(is_split, false); push!(is_ext, false); push!(is_samp, false)
                end
                push!(pool, c1); push!(pool, c2)
                n_active += 1
            elseif ev_u < pars.lambda[s_pick] + pars.mu[s_pick]
                # Extinction
                pool[pos] = pool[end]; pop!(pool)
                is_ext[lin] = true
                t_end_lin[lin] = t
                end_state[lin] = s_pick
                n_active -= 1
            elseif ev_u < pars.lambda[s_pick] + pars.mu[s_pick] + pars.psi[s_pick]
                # Continuous sampling (removes lineage and creates a sampled tip)
                pool[pos] = pool[end]; pop!(pool)
                is_samp[lin] = true
                t_end_lin[lin] = t
                end_state[lin] = s_pick
                n_active -= 1
                n_sampled += 1
            else
                # Anagenetic state transition s_pick -> s_new
                rem_u = ev_u - (pars.lambda[s_pick] + pars.mu[s_pick] + pars.psi[s_pick])
                acc_q = 0.0
                s_new = s_pick
                @inbounds for j in 1:m
                    j == s_pick && continue
                    acc_q += QF[s_pick, j]
                    if rem_u <= acc_q
                        s_new = j
                        break
                    end
                end
                if s_new != s_pick
                    pool[pos] = pool[end]; pop!(pool)
                    push!(active_by_state[s_new], lin)
                    cur_state[lin] = s_new
                end
            end
        end

        # Finalize any surviving extant lineages at time t
        for s in 1:m
            for lin in active_by_state[s]
                t_end_lin[lin] = t
                end_state[lin] = s
            end
        end

        # Prune tree to retained tips (sampled_only -> is_samp; else is_samp || (!is_ext && !is_split))
        n_lin = length(parent_id)
        keep_tip = [sampled_only ? is_samp[i] : (is_samp[i] || (!is_ext[i] && !is_split[i])) for i in 1:n_lin]
        count(keep_tip) < min_tips && continue

        # Recursively prune and collapse degree-2 nodes; each returned node is
        # (is_leaf::Bool, lin_id::Int, t_node::Float64, state::Int, left_child, right_child)
        function prune_lin(id::Int)
            if !is_split[id]
                return keep_tip[id] ? (true, id, t_end_lin[id], end_state[id], nothing, nothing) : nothing
            end
            L = prune_lin(left_id[id])
            R = prune_lin(right_id[id])
            L === nothing && return R
            R === nothing && return L
            return (false, id, t_end_lin[id], end_state[id], L, R)
        end

        root_rec = prune_lin(1)
        (root_rec === nothing || root_rec[1]) && continue

        # Assign standard PhyloTree node IDs: 1:ntips tips, (ntips+1):(2*ntips-1) internal (root = ntips+1)
        leaves = Any[]
        internals = Any[]
        function collect_nodes(rec)
            if rec[1]
                push!(leaves, rec)
            else
                push!(internals, rec)
                collect_nodes(rec[5])
                collect_nodes(rec[6])
            end
        end
        collect_nodes(root_rec)
        nt = length(leaves)
        nt < min_tips && continue
        nn = length(internals)
        ntotal = nt + nn

        # Map original lineage id -> PhyloTree node id
        id_map = Dict{Int,Int}()
        tip_labels = Vector{String}(undef, nt)
        tip_states = Vector{Int}(undef, nt)
        node_states = Vector{Int}(undef, ntotal)
        for (i, rec) in enumerate(leaves)
            id_map[rec[2]] = i
            tip_labels[i] = "sp$(i)_$(pars.states[rec[4]])"
            tip_states[i] = rec[4]
            node_states[i] = rec[4]
        end
        internal_states = Vector{Int}(undef, nn)
        for (j, rec) in enumerate(internals)
            nid = nt + j
            id_map[rec[2]] = nid
            internal_states[j] = rec[4]
            node_states[nid] = rec[4]
        end

        edges = Matrix{Int}(undef, ntotal - 1, 2)
        bl = Vector{Float64}(undef, ntotal - 1)
        ecount = 0
        function build_edges!(rec)
            rec[1] && return
            p_nid = id_map[rec[2]]
            t_p = rec[3]
            for ch in (rec[5], rec[6])
                c_nid = id_map[ch[2]]
                ecount += 1
                edges[ecount, 1] = p_nid
                edges[ecount, 2] = c_nid
                bl[ecount] = max(1e-7, ch[3] - t_p)
                build_edges!(ch)
            end
        end
        build_edges!(root_rec)

        tr = PhyloTree(edges, bl, tip_labels, tip_states)
        return (tree = tr, internal_states = internal_states, tip_states = tip_states,
                node_states = node_states, t_end = t)
    end
    error("sim_bds_tree failed to generate a tree with at least $min_tips tips in $max_attempts attempts")
end

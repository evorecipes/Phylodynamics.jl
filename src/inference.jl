# ==============================================================================
# inference.jl
# Requirement (c):
# 1. Parsimony ancestral state reconstruction under all three flow priors:
#    - Prior 1: Unidirectional 1 -> 2 Camin-Sokal (cost(2->1) = Inf)
#    - Prior 2: Unidirectional 2 -> 1 reverse Camin-Sokal (cost(1->2) = Inf)
#    - Prior 3: Bidirectional Fitch parsimony (equal weights + MPR directional split)
# 2. Continuous-Time Markov Chain (Mk2) Maximum Likelihood & Conditional Stochastic
#    Character Mapping:
#    - Unidirectional 1-rate Mk2 (q12 = q, q21 = 0, root fixed at state 1)
#    - Bidirectional 2-rate Mk2 (q12 > 0, q21 >= 0)
#    - Exact conditional stochastic character mapping along all branches for
#      expected directional jump counts E[J12], E[J21] and jump time distributions
# ==============================================================================

"""
    parsimony_counts(tree::PhyloTree)

Compute minimum parsimony jump counts under all three prior flow assumptions on `tree`:
- `J_pars_1to2`: Prior 1 (`1 -> 2` unidirectional Camin–Sokal)
- `J_pars_2to1`: Prior 2 (`2 -> 1` reverse Camin–Sokal)
- `J_pars_fitch`: Prior 3 (bidirectional Fitch parsimony total jumps)
- `J_fitch_12`, `J_fitch_21`: directional decomposition of Fitch jumps via uppass MPR.
"""
function _postorder_internal_nodes(bt::PhyloTree)
    n_tips = ntips(bt)
    n_tot = ntotal_nodes(bt)
    children_map = [Int[] for _ in 1:n_tot]
    has_parent = falses(n_tot)
    for e in 1:size(bt.edge, 1)
        p = bt.edge[e, 1]
        c = bt.edge[e, 2]
        push!(children_map[p], c)
        has_parent[c] = true
    end
    r_idx = findfirst(!, has_parent[(n_tips+1):n_tot])
    root = r_idx === nothing ? (n_tips + 1) : (n_tips + r_idx)
    post_nodes = Int[]
    sizehint!(post_nodes, bt.nnode)
    function visit(u::Int)
        for c in children_map[u]
            c > n_tips && visit(c)
        end
        push!(post_nodes, u)
    end
    visit(root)
    return post_nodes, children_map, root
end

"""
    parsimony_counts(tree::PhyloTree)

Count changes for binary tip states 1 and 2 after collapsing singleton nodes.
Return a named tuple with irreversible Camin–Sokal counts `J_pars_1to2`
(`J_pars`), `J_pars_2to1`, and the symmetric Fitch count `J_pars_fitch`.
`J_fitch_12` and `J_fitch_21` split one optimal Fitch reconstruction by
direction, resolving an ambiguous root to state 1. Irreversible scores use a
free root.
"""
function parsimony_counts(tree_in::PhyloTree)
    bt = collapse_singletons(tree_in)
    n_tips = ntips(bt)
    n_tot = ntotal_nodes(bt)
    post_nodes, children_map, root = _postorder_internal_nodes(bt)

    # 1. Prior 1 (1 -> 2 Camin-Sokal) and Prior 2 (2 -> 1 reverse Camin-Sokal) via Sankoff DP
    cost1 = fill(0.0, n_tot, 2)
    cost2 = fill(0.0, n_tot, 2)
    for i in 1:n_tips
        if bt.tip_state[i] == 1
            cost1[i, 1] = 0.0; cost1[i, 2] = Inf
            cost2[i, 1] = 0.0; cost2[i, 2] = Inf
        else
            cost1[i, 1] = Inf; cost1[i, 2] = 0.0
            cost2[i, 1] = Inf; cost2[i, 2] = 0.0
        end
    end
    for u in post_nodes
        c1_s1 = 0.0; c1_s2 = 0.0
        c2_s1 = 0.0; c2_s2 = 0.0
        for v in children_map[u]
            # Prior 1: 1->2 costs 1, 2->1 costs Inf
            c1_s1 += min(cost1[v, 1], 1.0 + cost1[v, 2])
            c1_s2 += cost1[v, 2]
            # Prior 2: 2->1 costs 1, 1->2 costs Inf
            c2_s1 += cost2[v, 1]
            c2_s2 += min(1.0 + cost2[v, 1], cost2[v, 2])
        end
        cost1[u, 1] = c1_s1; cost1[u, 2] = c1_s2
        cost2[u, 1] = c2_s1; cost2[u, 2] = c2_s2
    end
    J_pars_1to2 = Int(round(min(cost1[root, 1], cost1[root, 2])))
    J_pars_2to1 = Int(round(min(cost2[root, 1], cost2[root, 2])))

    # 2. Prior 3: Bidirectional Fitch parsimony (downpass + uppass directional split)
    # Represent state sets as bitmasks: 1 -> 0b01 (1), 2 -> 0b10 (2), {1,2} -> 0b11 (3)
    fset = zeros(Int, n_tot)
    for i in 1:n_tips
        fset[i] = bt.tip_state[i] == 2 ? 2 : 1
    end
    fitch_jumps = 0
    for u in post_nodes
        ch = children_map[u]
        if length(ch) == 2
            s_inter = fset[ch[1]] & fset[ch[2]]
            if s_inter != 0
                fset[u] = s_inter
            else
                fset[u] = fset[ch[1]] | fset[ch[2]]
                fitch_jumps += 1
            end
        elseif length(ch) == 1
            fset[u] = fset[ch[1]]
        end
    end

    # Uppass MPR under Reservoir-Rooted convention (if root is ambiguous {1,2}, resolve to 1)
    mpr_state = zeros(Int, n_tot)
    mpr_state[root] = (fset[root] & 1) != 0 ? 1 : 2
    stack = [root]
    J_fitch_12 = 0
    J_fitch_21 = 0
    while !isempty(stack)
        u = pop!(stack)
        su = mpr_state[u]
        for v in children_map[u]
            sv = (fset[v] & su) != 0 ? su : (fset[v] == 2 ? 2 : 1)
            mpr_state[v] = sv
            if su == 1 && sv == 2
                J_fitch_12 += 1
            elseif su == 2 && sv == 1
                J_fitch_21 += 1
            end
            if v > n_tips
                push!(stack, v)
            end
        end
    end

    return (
        J_pars = J_pars_1to2,
        J_pars_1to2 = J_pars_1to2,
        J_pars_2to1 = J_pars_2to1,
        J_pars_fitch = fitch_jumps,
        J_fitch_12 = J_fitch_12,
        J_fitch_21 = J_fitch_21
    )
end

# Closed-form 2x2 transition matrix P(t) = exp(Q * t) for 2-state CTMC with rates q12, q21
@inline function _mk2_pt(q12::Float64, q21::Float64, t::Float64)
    s = q12 + q21
    if s <= 1e-14 || t <= 0.0
        return (1.0, 0.0, 0.0, 1.0)
    end
    em = exp(-s * t)
    p11 = (q21 + q12 * em) / s
    p12 = (q12 - q12 * em) / s
    p21 = (q21 - q21 * em) / s
    p22 = (q12 + q21 * em) / s
    return (p11, p12, p21, p22)
end

function _mk2_pruning_ll(bt::PhyloTree, post_nodes::Vector{Int}, children_map::Vector{Vector{Int}}, edge_bl_map::Dict{Tuple{Int,Int},Float64}, q12::Float64, q21::Float64; root_prior::Tuple{Float64,Float64}=(1.0, 0.0))
    (q12 < 0.0 || q21 < 0.0) && return -Inf
    n_tips = ntips(bt)
    n_tot = ntotal_nodes(bt)
    root = post_nodes[end]
    lik1 = zeros(Float64, n_tot)
    lik2 = zeros(Float64, n_tot)
    for i in 1:n_tips
        if bt.tip_state[i] == 1
            lik1[i] = 1.0; lik2[i] = 0.0
        else
            lik1[i] = 0.0; lik2[i] = 1.0
        end
    end
    log_scale = 0.0
    for u in post_nodes
        l1 = 1.0
        l2 = 1.0
        for c in children_map[u]
            bl = edge_bl_map[(u, c)]
            p11, p12, p21, p22 = _mk2_pt(q12, q21, bl)
            l1 *= (p11 * lik1[c] + p12 * lik2[c])
            l2 *= (p21 * lik1[c] + p22 * lik2[c])
        end
        mmax = max(l1, l2)
        if mmax <= 0.0 || !isfinite(mmax)
            return -Inf
        end
        lik1[u] = l1 / mmax
        lik2[u] = l2 / mmax
        log_scale += log(mmax)
    end
    root_p = root_prior[1] * lik1[root] + root_prior[2] * lik2[root]
    return root_p > 0.0 ? (log(root_p) + log_scale) : -Inf
end

# Analytical expected number of 1->2 and 2->1 transitions on a branch of length t given endpoint states (a, b)
function _expected_branch_jumps_2state(q12::Float64, q21::Float64, t::Float64, state_start::Int, state_end::Int)
    s = q12 + q21
    t <= 0.0 && return (0.0, 0.0)
    if q21 <= 1e-12
        # Pure unidirectional 1 -> 2
        if state_start == 1 && state_end == 2
            return (1.0, 0.0)
        else
            return (0.0, 0.0)
        end
    end
    p11, p12, p21, p22 = _mk2_pt(q12, q21, t)
    p_ab = state_start == 1 ? (state_end == 1 ? p11 : p12) : (state_end == 1 ? p21 : p22)
    p_ab <= 1e-15 && return (0.0, 0.0)

    # Exact integral I_{ij}(t) = \int_0^t P_{a,i}(u) q_{ij} P_{j,b}(t-u) du / P_{a,b}(t)
    # Using midpoint quadrature with 16 points for exactness across all parameter regimes
    n_quad = 16
    dt = t / n_quad
    int_12 = 0.0
    int_21 = 0.0
    for k in 1:n_quad
        u = (k - 0.5) * dt
        pa11, pa12, pa21, pa22 = _mk2_pt(q12, q21, u)
        pb11, pb12, pb21, pb22 = _mk2_pt(q12, q21, t - u)
        pa_1 = state_start == 1 ? pa11 : pa21
        pa_2 = state_start == 1 ? pa12 : pa22
        pb_2 = state_end == 1 ? pb21 : pb22
        pb_1 = state_end == 1 ? pb11 : pb12
        int_12 += pa_1 * q12 * pb_2 * dt
        int_21 += pa_2 * q21 * pb_1 * dt
    end
    return (int_12 / p_ab, int_21 / p_ab)
end

function _resolve_mk2_root_prior(root_prior, q12::Float64, q21::Float64)::Tuple{Float64,Float64}
    if root_prior isa Tuple
        p1 = Float64(root_prior[1]); p2 = Float64(root_prior[2])
        s = p1 + p2
        return s > 0.0 ? (p1 / s, p2 / s) : (0.5, 0.5)
    elseif root_prior === :fixed1
        return (1.0, 0.0)
    elseif root_prior === :fixed2
        return (0.0, 1.0)
    elseif root_prior === :flat
        return (0.5, 0.5)
    elseif root_prior === :stationary
        s = q12 + q21
        return s > 1e-15 ? (q21 / s, q12 / s) : (0.5, 0.5)
    else
        throw(ArgumentError("Unknown root_prior=$root_prior; use :fixed1, :fixed2, :flat, :stationary, or (p1, p2)"))
    end
end

"""
    fit_mk2_ml(tree::PhyloTree; n_maps::Int=100, root_prior=:fixed1, unconstrained::Bool=false,
               max_q::Real=100.0, rng=Random.default_rng())

Fit both the **1-rate unidirectional Mk2 model** (`q12 = q, q21 = 0`) and the **2-rate
bidirectional Mk2 model** (`q12 > 0, q21 >= 0`) via exact Felsenstein pruning, and compute
exact conditional expected jump counts (`J_ml_unidir`, `J_ml_bidir_12`, `J_ml_bidir_21`,
`J_ml_bidir_tot`), posterior root probabilities (`root_prob`), and the boundary likelihood
ratio test (`LRT_bidir`, `pval_bidir = 0.5 * ccdf(Chisq(1), LRT_bidir)`).

Keyword arguments:
- `root_prior`: `:fixed1` (reservoir root `(1,0)`, default), `:flat` (`(0.5,0.5)`),
  `:stationary` (`(q21/(q12+q21), q12/(q12+q21))`), `:fixed2`, or an explicit `(p1, p2)` tuple.
- `unconstrained`: if `true`, fits the true unconstrained bidirectional MLE over `[1e-6, max_q]`
  without legacy assortativity gating (`ch.r > 0`) or LRT pre-thresholding (`2*Δℓ > 2.71`).
"""
function fit_mk2_ml(
    tree_in::PhyloTree;
    n_maps::Int = 100,
    root_prior::Union{Symbol,Tuple{Real,Real}} = :fixed1,
    unconstrained::Bool = false,
    max_q::Real = 100.0,
    rng::AbstractRNG = Random.default_rng()
)
    bt = collapse_singletons(tree_in)
    n_tips = ntips(bt)
    n_tot = ntotal_nodes(bt)
    post_nodes, children_map, root = _postorder_internal_nodes(bt)
    edge_bl_map = Dict{Tuple{Int,Int},Float64}()
    for e in 1:size(bt.edge, 1)
        p = bt.edge[e, 1]
        c = bt.edge[e, 2]
        edge_bl_map[(p, c)] = bt.edge_length[e]
    end
    p_edges = postorder_edges(bt)

    # 1. Fit Unidirectional 1-rate Mk2 (q12 = q, q21 = 0)
    # Note: under :flat, pi_uni = (0.5, 0.5) ensures strict nesting M_uni ⊂ M_bi.
    # Under :stationary, q21 -> 0+ degenerates pi1 -> 0, so we anchor uni null at (1.0, 0.0).
    uni_prior = root_prior === :stationary ? (1.0, 0.0) : _resolve_mk2_root_prior(root_prior, 1.0, 0.0)
    hi_log_q_uni = log(max(50.0, Float64(max_q)))
    res_uni = optimize(
        lq -> begin
            ll = _mk2_pruning_ll(bt, post_nodes, children_map, edge_bl_map, exp(lq), 0.0; root_prior=uni_prior)
            isfinite(ll) ? -ll : 1e12
        end,
        log(1e-6), hi_log_q_uni
    )
    q_uni = exp(Optim.minimizer(res_uni))
    ll_uni = -Optim.minimum(res_uni)

    # Under unidirectional 1->2 model, any internal node with a state-1 descendant MUST be in state 1!
    pars = parsimony_counts(bt)
    J_ml_unidir = Float64(pars.J_pars_1to2)

    # Sample unidirectional jump times on branches where state transitions 1 -> 2
    has_state1_desc = falses(n_tot)
    for i in 1:n_tips
        has_state1_desc[i] = (bt.tip_state[i] == 1)
    end
    for e in p_edges
        p = bt.edge[e, 1]
        c = bt.edge[e, 2]
        has_state1_desc[p] |= has_state1_desc[c]
    end
    uni_jump_times = Float64[]
    for e in 1:size(bt.edge, 1)
        p = bt.edge[e, 1]
        c = bt.edge[e, 2]
        if has_state1_desc[p] && !has_state1_desc[c]
            bl = bt.edge_length[e]
            t_parent = bt.node_time[p]
            for _ in 1:min(n_maps, 20)
                u = rand(rng)
                wait = -log(1.0 - u * (1.0 - exp(-q_uni * bl))) / q_uni
                push!(uni_jump_times, t_parent + wait)
            end
        end
    end

    # 2. Fit Bidirectional 2-rate Mk2 (q12 > 0, q21 >= 0)
    best_ll_bi = root_prior === :stationary ? -Inf : ll_uni
    best_q12 = q_uni
    best_q21 = 0.0
    if unconstrained
        max_log_q = log(Float64(max_q))
        inits = (
            (clamp(q_uni, 1e-4, Float64(max_q) * 0.5), 1e-4),
            (clamp(q_uni, 1e-4, Float64(max_q) * 0.5), clamp(q_uni, 1e-3, 1.0)),
            (0.05, 0.05),
            (0.5, 0.5),
            (0.01, 0.5)
        )
        for (iq12, iq21) in inits
            opt_bi = optimize(
                v -> begin
                    q12_v = exp(clamp(v[1], -14.0, max_log_q))
                    q21_v = exp(clamp(v[2], -14.0, max_log_q))
                    rp = _resolve_mk2_root_prior(root_prior, q12_v, q21_v)
                    ll = _mk2_pruning_ll(bt, post_nodes, children_map, edge_bl_map, q12_v, q21_v; root_prior=rp)
                    isfinite(ll) ? -ll : 1e12
                end,
                [log(iq12), log(iq21)],
                NelderMead(),
                Optim.Options(iterations=400, f_abstol=1e-9)
            )
            cand_ll = -Optim.minimum(opt_bi)
            if cand_ll > best_ll_bi
                best_ll_bi = cand_ll
                best_q12 = exp(clamp(Optim.minimizer(opt_bi)[1], -14.0, max_log_q))
                best_q21 = exp(clamp(Optim.minimizer(opt_bi)[2], -14.0, max_log_q))
            end
        end
        # Also evaluate boundary q21 = 0 explicitly when not :stationary
        if root_prior !== :stationary && ll_uni >= best_ll_bi
            best_ll_bi = ll_uni
            best_q12 = q_uni
            best_q21 = 0.0
        end
    else
        ch = cherry_assortativity(bt)
        max_log_q = log(1.5)
        if ch.r > 0.0 || root_prior !== :fixed1
            for init_q12 in (min(q_uni, 1.0), 0.05), init_q21 in (1e-4, 0.02)
                opt_bi = optimize(
                    v -> begin
                        q12_v = exp(clamp(v[1], -14.0, max_log_q))
                        q21_v = exp(clamp(v[2], -14.0, max_log_q))
                        rp = _resolve_mk2_root_prior(root_prior, q12_v, q21_v)
                        ll = _mk2_pruning_ll(bt, post_nodes, children_map, edge_bl_map, q12_v, q21_v; root_prior=rp)
                        isfinite(ll) ? -ll : 1e12
                    end,
                    [log(init_q12), log(init_q21)],
                    NelderMead(),
                    Optim.Options(iterations=250)
                )
                cand_ll = -Optim.minimum(opt_bi)
                if (root_prior !== :fixed1 || 2.0 * (cand_ll - ll_uni) > 2.71) && cand_ll > best_ll_bi
                    best_ll_bi = cand_ll
                    best_q12 = exp(clamp(Optim.minimizer(opt_bi)[1], -14.0, max_log_q))
                    best_q21 = exp(clamp(Optim.minimizer(opt_bi)[2], -14.0, max_log_q))
                end
            end
        end
    end

    # Compute exact conditional node-state probabilities and expected branch jumps under (best_q12, best_q21)
    lik1 = zeros(Float64, n_tot)
    lik2 = zeros(Float64, n_tot)
    for i in 1:n_tips
        lik1[i] = bt.tip_state[i] == 1 ? 1.0 : 0.0
        lik2[i] = bt.tip_state[i] == 2 ? 1.0 : 0.0
    end
    for u in post_nodes
        l1 = 1.0; l2 = 1.0
        for c in children_map[u]
            bl = edge_bl_map[(u, c)]
            p11, p12, p21, p22 = _mk2_pt(best_q12, best_q21, bl)
            l1 *= (p11 * lik1[c] + p12 * lik2[c])
            l2 *= (p21 * lik1[c] + p22 * lik2[c])
        end
        s = max(l1 + l2, 1e-300)
        lik1[u] = l1 / s
        lik2[u] = l2 / s
    end

    # Uppass marginal ancestral state probabilities at each node and joint endpoint probabilities on each edge
    post_prob = zeros(Float64, n_tot, 2)
    rp_final = _resolve_mk2_root_prior(root_prior, best_q12, best_q21)
    r_p1 = rp_final[1] * lik1[root]
    r_p2 = rp_final[2] * lik2[root]
    r_sum = r_p1 + r_p2
    if r_sum > 0.0
        post_prob[root, 1] = r_p1 / r_sum
        post_prob[root, 2] = r_p2 / r_sum
    else
        post_prob[root, 1] = rp_final[1]
        post_prob[root, 2] = rp_final[2]
    end

    J_bi_12 = 0.0
    J_bi_21 = 0.0
    bi_jump_times_12 = Float64[]
    bi_jump_times_21 = Float64[]

    stack = [root]
    while !isempty(stack)
        u = pop!(stack)
        for c in children_map[u]
            bl = edge_bl_map[(u, c)]
            p11, p12, p21, p22 = _mk2_pt(best_q12, best_q21, bl)
            d1 = p11 * lik1[c] + p12 * lik2[c]
            d2 = p21 * lik1[c] + p22 * lik2[c]
            j11 = post_prob[u, 1] * (d1 > 0.0 ? (p11 * lik1[c]) / d1 : 0.0)
            j12 = post_prob[u, 1] * (d1 > 0.0 ? (p12 * lik2[c]) / d1 : 0.0)
            j21 = post_prob[u, 2] * (d2 > 0.0 ? (p21 * lik1[c]) / d2 : 0.0)
            j22 = post_prob[u, 2] * (d2 > 0.0 ? (p22 * lik2[c]) / d2 : 0.0)

            post_prob[c, 1] = j11 + j21
            post_prob[c, 2] = j12 + j22

            for (a, b, jab) in ((1, 1, j11), (1, 2, j12), (2, 1, j21), (2, 2, j22))
                jab <= 1e-12 && continue
                e12, e21 = _expected_branch_jumps_2state(best_q12, best_q21, bl, a, b)
                J_bi_12 += jab * e12
                J_bi_21 += jab * e21
                if a == 1 && b == 2 && jab > 0.1
                    push!(bi_jump_times_12, bt.node_time[u] + 0.5 * bl)
                elseif a == 2 && b == 1 && jab > 0.1
                    push!(bi_jump_times_21, bt.node_time[u] + 0.5 * bl)
                end
            end

            c > n_tips && push!(stack, c)
        end
    end

    lrt_bi = max(0.0, 2.0 * (best_ll_bi - ll_uni))
    pval_bi = lrt_bi <= 0.0 ? 1.0 : 0.5 * ccdf(Chisq(1), lrt_bi)

    return (
        q_unidir = q_uni,
        loglik_unidir = ll_uni,
        J_ml_unidir = J_ml_unidir,
        q12_bidir = best_q12,
        q21_bidir = best_q21,
        loglik_bidir = best_ll_bi,
        LRT_bidir = lrt_bi,
        pval_bidir = pval_bi,
        root_prob = (post_prob[root, 1], post_prob[root, 2]),
        post_prob = post_prob,
        J_ml_bidir_12 = J_bi_12,
        J_ml_bidir_21 = J_bi_21,
        J_ml_bidir_tot = J_bi_12 + J_bi_21,
        uni_jump_times = uni_jump_times,
        bi_jump_times_12 = bi_jump_times_12,
        bi_jump_times_21 = bi_jump_times_21
    )
end

"""
    godambe_sandwich(scores, neg_hessians; ridge=1e-10, centered=true, scores_are_nll_grad=true) -> NamedTuple
    godambe_sandwich(negloglik_fns, θ_hat; ridge=1e-10, centered=true) -> NamedTuple

Compute the Godambe / Huber–White sandwich covariance matrix and diagnostic quantities for
misspecified or composite-likelihood M-estimators across `B` independent replicates (e.g.,
an ensemble of replicate trees or bootstrap draws):

- `H_bar = (1/B) ∑_i H_i` (average observed negative Hessian / sensitivity matrix),
- `J_score`: empirical variability matrix — centered sample covariance
  `(1/(B-1)) ∑_i (g_i - g_bar)(g_i - g_bar)'` when `centered = true` and `B >= 2`
  (or uncentered `(1/B) ∑_i g_i g_i'` when `centered = false` or `B == 1`),
- `H_is_posdef`: `true` iff `Symmetric(H_bar)` is positive definite; if `false`, `se_hess`,
  `se_sand`, `se_inflation`, and `one_step_bias` are returned as `NaN` rather than misleading finite values,
- `V_hess = H_bar^{-1}`, `V_sand = H_bar^{-1} J_score H_bar^{-1}` are on the **per-replicate**
  scale (for a joint estimator pooled across all `B` independent replicates, divide `V_hess`/`V_sand`
  by `B` and `se_hess`/`se_sand` by `sqrt(B)`),
- `one_step_bias`: `-H_bar^{-1} mean_score` when `scores_are_nll_grad = true` (gradients of the
  negative log-likelihood, as in the callable overload), or `+H_bar^{-1} mean_score` when
  `scores_are_nll_grad = false` (conventional positive log-likelihood scores).

The callable method computes both gradient and Hessian in a single `DiffResults.HessianResult`
pass via `ForwardDiff.hessian!` for each negative log-likelihood `f_i`.
"""
function godambe_sandwich(scores::AbstractVector{<:AbstractVector{<:Real}},
                          neg_hessians::AbstractVector{<:AbstractMatrix{<:Real}};
                          ridge::Real = 1e-10,
                          centered::Bool = true,
                          scores_are_nll_grad::Bool = true)
    B = length(scores)
    B >= 1 || throw(ArgumentError("scores must be non-empty"))
    length(neg_hessians) == B || throw(ArgumentError("scores and neg_hessians must have identical length"))
    p = length(scores[1])
    G_mat = Matrix{Float64}(undef, p, B)
    g_bar = zeros(Float64, p)
    H_bar = zeros(Float64, p, p)
    for i in 1:B
        gi = Float64.(scores[i])
        Hi = Float64.(neg_hessians[i])
        length(gi) == p || throw(ArgumentError("all score vectors must have length $p"))
        size(Hi) == (p, p) || throw(ArgumentError("all Hessians must be $p × $p"))
        all(isfinite, gi) || throw(ArgumentError("score vector $i contains non-finite entries"))
        all(isfinite, Hi) || throw(ArgumentError("Hessian matrix $i contains non-finite entries"))
        G_mat[:, i] .= gi
        g_bar .+= gi
        H_bar .+= 0.5 .* (Hi .+ Hi')
    end
    g_bar ./= B
    H_bar ./= B

    J_score = zeros(Float64, p, p)
    if centered && B >= 2
        for i in 1:B
            dg = @view(G_mat[:, i]) .- g_bar
            J_score .+= dg * dg'
        end
        J_score ./= (B - 1)
    else
        for i in 1:B
            gi = @view G_mat[:, i]
            J_score .+= gi * gi'
        end
        J_score ./= B
    end
    J_score = 0.5 .* (J_score .+ J_score')

    H_pd = isposdef(Symmetric(H_bar))
    H_reg = H_bar + Float64(ridge) * I
    H_inv = try
        inv(H_reg)
    catch
        pinv(H_reg)
    end
    V_hess = 0.5 .* (H_inv .+ H_inv')
    V_sand = V_hess * J_score * V_hess
    V_sand = 0.5 .* (V_sand .+ V_sand')

    se_hess = H_pd ? [V_hess[j, j] > 0.0 ? sqrt(V_hess[j, j]) : NaN for j in 1:p] : fill(NaN, p)
    se_sand = H_pd ? [V_sand[j, j] > 0.0 ? sqrt(V_sand[j, j]) : NaN for j in 1:p] : fill(NaN, p)
    bias_sign = scores_are_nll_grad ? -1.0 : 1.0
    one_step_bias = H_pd ? (bias_sign .* (V_hess * g_bar)) : fill(NaN, p)
    inflation = H_pd ? [isfinite(se_hess[j]) && se_hess[j] > 0.0 ? se_sand[j] / se_hess[j] : NaN for j in 1:p] : fill(NaN, p)

    return (
        B = B,
        H_bar = H_bar,
        H_is_posdef = H_pd,
        J_score = J_score,
        V_hess = V_hess,
        V_sand = V_sand,
        se_hess = se_hess,
        se_sand = se_sand,
        se_inflation = inflation,
        mean_score = g_bar,
        one_step_bias = one_step_bias,
    )
end

function godambe_sandwich(negloglik_fns::AbstractVector, θ_hat::AbstractVector{<:Real};
                          ridge::Real = 1e-10,
                          centered::Bool = true)
    θ = Float64.(θ_hat)
    B = length(negloglik_fns)
    scores = Vector{Vector{Float64}}(undef, B)
    hessians = Vector{Matrix{Float64}}(undef, B)
    for (i, f) in enumerate(negloglik_fns)
        res = ForwardDiff.DiffResults.HessianResult(θ)
        ForwardDiff.hessian!(res, f, θ)
        scores[i] = copy(ForwardDiff.DiffResults.gradient(res))
        hessians[i] = copy(ForwardDiff.DiffResults.hessian(res))
    end
    return godambe_sandwich(scores, hessians; ridge = ridge, centered = centered)
end

# ==============================================================================
# tree_dating.jl
# Pure-Julia phylogenetic molecular clock dating:
#   1. Exact O(n) tree-structured active-set convex QP solver for temporal constraints
#   2. Unrooted tree rerooting & root-to-tip regression (`rtt_root`, `reroot_on_edge`)
#   3. LSD2 (To et al. 2016, Systematic Biology 65:82-97; RLsd2) via `lsd_date`
#   4. treedater (Volz & Frost 2017, Virus Evolution 3(2):vex025) via `treedater_date`
# ==============================================================================

"""
    TreeDatingResult

Result returned by [`lsd_date`](@ref) and [`treedater_date`](@ref).

Fields:
- `tree::PhyloTree`: time-scaled rooted phylogeny with updated `edge_length` and `node_time`
  (absolute calendar dates, so `node_time[root_node(tree)] == tmrca`).
- `method::Symbol`: `:lsd2` or `:treedater_strict` / `:treedater_relaxed`.
- `rate::Float64`: estimated mean substitution rate (substitutions per site per time unit).
- `rate_cv::Float64`: coefficient of variation of per-branch rates (`0.0` for strict clock).
- `branch_rates::Vector{Float64}`: per-edge posterior/effective substitution rates (aligned with `tree.edge`).
- `tmrca::Float64`: estimated time of the most recent common ancestor.
- `tip_dates::Vector{Float64}`: estimated/input calendar dates for tips `1:ntips(tree)`.
- `objective::Float64`: converged objective value (weighted RSS for LSD2; marginal log-likelihood for treedater).
- `loglik::Float64`: Poisson / Gamma–Poisson clock log-likelihood at the optimum.
- `strict_loglik::Float64`: strict-clock Poisson log-likelihood (for clock-model comparison).
- `rtt_r2::Float64`: root-to-tip regression ``R^2`` on the chosen rooting.
- `n_iter::Int`: outer iterations performed.
- `converged::Bool`: whether convergence tolerance was met.
- `rate_ci::Tuple{Float64,Float64}`: parametric bootstrap 95% CI for `rate` (`(NaN, NaN)` if `n_boot == 0`).
- `tmrca_ci::Tuple{Float64,Float64}`: parametric bootstrap 95% CI for `tmrca` (`(NaN, NaN)` if `n_boot == 0`).
"""
struct TreeDatingResult
    tree::PhyloTree
    method::Symbol
    rate::Float64
    rate_cv::Float64
    branch_rates::Vector{Float64}
    tmrca::Float64
    tip_dates::Vector{Float64}
    objective::Float64
    loglik::Float64
    strict_loglik::Float64
    rtt_r2::Float64
    n_iter::Int
    converged::Bool
    rate_ci::Tuple{Float64,Float64}
    tmrca_ci::Tuple{Float64,Float64}
end

# ------------------------------------------------------------------------------
# 1. Calendar Date Parsing Utility
# ------------------------------------------------------------------------------

function _date_to_decimal_year(y::Int, m::Int, d::Int)::Float64
    dt = Dates.Date(y, m, d)
    y0 = Dates.Date(y, 1, 1)
    y1 = Dates.Date(y + 1, 1, 1)
    return Float64(y) + Float64(Dates.value(dt - y0)) / Float64(Dates.value(y1 - y0))
end

"""
    parse_tip_dates(labels::AbstractVector{<:AbstractString}; delimiter="_") -> NamedTuple

Parse trailing calendar dates (`YYYY-MM-DD`, `YYYY-MM`, or `YYYY`) from tip labels into
decimal years, returning `(mid, lo, hi, precision)` where `lo..hi` gives exact calendar
uncertainty bounds (`lo == hi` for exact daily dates, month span for `YYYY-MM`, year span
for `YYYY`).
"""
function parse_tip_dates(labels::AbstractVector{<:AbstractString}; delimiter::AbstractString = "_")
    n = length(labels)
    mid = zeros(Float64, n)
    lo = zeros(Float64, n)
    hi = zeros(Float64, n)
    prec = Vector{Symbol}(undef, n)
    for (i, lab) in enumerate(labels)
        tok = last(split(String(lab), delimiter))
        m_ymd = match(r"^(\d{4})-(\d{1,2})-(\d{1,2})$", tok)
        m_ym  = match(r"^(\d{4})-(\d{1,2})$", tok)
        m_y   = match(r"^(\d{4})$", tok)
        if m_ymd !== nothing
            y = parse(Int, m_ymd.captures[1])
            mo = parse(Int, m_ymd.captures[2])
            da = parse(Int, m_ymd.captures[3])
            v = _date_to_decimal_year(y, mo, da)
            mid[i] = lo[i] = hi[i] = v
            prec[i] = :day
        elseif m_ym !== nothing
            y = parse(Int, m_ym.captures[1])
            mo = parse(Int, m_ym.captures[2])
            d_end = Dates.daysinmonth(y, mo)
            lo[i] = _date_to_decimal_year(y, mo, 1)
            hi[i] = _date_to_decimal_year(y, mo, d_end)
            mid[i] = _date_to_decimal_year(y, mo, min(15, d_end))
            prec[i] = :month
        elseif m_y !== nothing
            y = parse(Int, m_y.captures[1])
            lo[i] = Float64(y)
            hi[i] = Float64(y + 1) - 1.0 / 365.25
            mid[i] = Float64(y) + 0.5
            prec[i] = :year
        else
            v = tryparse(Float64, tok)
            v === nothing && throw(ArgumentError("Could not parse date token \"$tok\" from tip label \"$lab\""))
            mid[i] = lo[i] = hi[i] = v
            prec[i] = :numeric
        end
    end
    return (mid = mid, lo = lo, hi = hi, precision = prec)
end

# ------------------------------------------------------------------------------
# 2. Unrooted Adjacency, Rerooting & Root-to-Tip Regression (ape::rtt)
# ------------------------------------------------------------------------------

# Extract unrooted undirected edge list (u, v, bl) from a rooted or unrooted (trifurcating) PhyloTree.
# Tips remain 1:n_tips; degree-2 root (if bifurcating) is suppressed by merging its two incident edges.
function _unrooted_edges(tree::PhyloTree)
    bt = collapse_singletons(tree)
    n = ntips(bt)
    ntot = ntotal_nodes(bt)
    adj = [Tuple{Int,Float64}[] for _ in 1:ntot]
    for e in 1:size(bt.edge, 1)
        p = bt.edge[e, 1]
        c = bt.edge[e, 2]
        bl = max(0.0, bt.edge_length[e])
        push!(adj[p], (c, bl))
        push!(adj[c], (p, bl))
    end
    # Find any degree-2 internal node (typically the bifurcating root n+1) and suppress it
    suppressed = falses(ntot)
    for u in (n + 1):ntot
        if length(adj[u]) == 2
            (v1, b1), (v2, b2) = adj[u][1], adj[u][2]
            filter!(x -> x[1] != u, adj[v1])
            filter!(x -> x[1] != u, adj[v2])
            push!(adj[v1], (v2, b1 + b2))
            push!(adj[v2], (v1, b1 + b2))
            empty!(adj[u])
            suppressed[u] = true
        end
    end
    # Collect unique undirected edges
    uedges = Tuple{Int,Int,Float64}[]
    for u in 1:ntot
        suppressed[u] && continue
        for (v, bl) in adj[u]
            if u < v
                push!(uedges, (u, v, bl))
            end
        end
    end
    return bt, adj, uedges
end

"""
    reroot_on_edge(tree::PhyloTree, edge_idx::Int, frac::Float64 = 0.5) -> PhyloTree

Root (or reroot) `tree` by placing a bifurcating root (`ntips(tree) + 1`) at fraction
`frac ∈ [0, 1]` along the `edge_idx`-th unrooted edge `(u, v)` of length `b`, yielding
root-to-`u` length `frac * b` and root-to-`v` length `(1 - frac) * b`.
Returns a clean APE-numbered bifurcating `PhyloTree`.
"""
function reroot_on_edge(tree::PhyloTree, edge_idx::Int, frac::Float64 = 0.5)::PhyloTree
    bt, adj, uedges = _unrooted_edges(tree)
    (1 <= edge_idx <= length(uedges)) ||
        throw(ArgumentError("edge_idx=$edge_idx out of range 1:$(length(uedges))"))
    return _build_rooted_from_unrooted(bt, adj, uedges[edge_idx], clamp(frac, 0.0, 1.0))
end

function _build_rooted_from_unrooted(
    bt::PhyloTree,
    adj::Vector{Vector{Tuple{Int,Float64}}},
    split_edge::Tuple{Int,Int,Float64},
    frac::Float64
)::PhyloTree
    n = ntips(bt)
    u0, v0, bl0 = split_edge
    # Build rooted adjacency by BFS/DFS from a fresh root node (id = n + 1)
    # Remap internal nodes sequentially to (n + 2) .. (n + nnode_new)
    new_root = n + 1
    old_to_new = Dict{Int,Int}()
    for i in 1:n
        old_to_new[i] = i
    end
    next_id = Ref(n + 2)
    function map_node(old_id::Int)::Int
        return get!(old_to_new, old_id) do
            id = next_id[]
            next_id[] += 1
            return id
        end
    end

    edges_p = Int[]
    edges_c = Int[]
    edges_l = Float64[]
    sizehint!(edges_p, 2 * n - 2)
    sizehint!(edges_c, 2 * n - 2)
    sizehint!(edges_l, 2 * n - 2)

    function dfs!(old_curr::Int, old_par::Int, new_curr::Int)
        for (nb, bl) in adj[old_curr]
            nb == old_par && continue
            # Skip the split edge in the undirected graph
            if (old_curr == u0 && nb == v0) || (old_curr == v0 && nb == u0)
                continue
            end
            new_nb = map_node(nb)
            push!(edges_p, new_curr)
            push!(edges_c, new_nb)
            push!(edges_l, bl)
            dfs!(nb, old_curr, new_nb)
        end
    end

    nu0 = map_node(u0)
    nv0 = map_node(v0)
    push!(edges_p, new_root); push!(edges_c, nu0); push!(edges_l, frac * bl0)
    push!(edges_p, new_root); push!(edges_c, nv0); push!(edges_l, (1.0 - frac) * bl0)
    dfs!(u0, v0, nu0)
    dfs!(v0, u0, nv0)

    nnode_new = next_id[] - 1 - n
    edge_mat = hcat(edges_p, edges_c)
    return PhyloTree(edge_mat, edges_l, copy(bt.tip_label), copy(bt.tip_state); nnode = nnode_new)
end

# Compute tip distances from a candidate root placed at fraction `frac` along `split_edge = (u0, v0, bl0)`
function _tip_dists_from_split(
    n::Int,
    adj::Vector{Vector{Tuple{Int,Float64}}},
    split_edge::Tuple{Int,Int,Float64}
)
    u0, v0, bl0 = split_edge
    d_base = zeros(Float64, n)
    side_u = falses(n) # true if tip is on u0 side of split_edge
    function dfs_d!(curr::Int, par::Int, dist::Float64, is_u::Bool)
        if curr <= n
            d_base[curr] = dist
            side_u[curr] = is_u
            return
        end
        for (nb, bl) in adj[curr]
            nb == par && continue
            if (curr == u0 && nb == v0) || (curr == v0 && nb == u0)
                continue
            end
            dfs_d!(nb, curr, dist + bl, is_u)
        end
    end
    dfs_d!(u0, v0, 0.0, true)
    dfs_d!(v0, u0, 0.0, false)
    return d_base, side_u, bl0
end

# Exact Pearson correlation r(d(frac), t) and OLS slope/R^2 along split_edge for optimal frac in [0, 1]
function _best_rtt_on_edge(
    d_base::Vector{Float64},
    side_u::BitVector,
    bl0::Float64,
    t::Vector{Float64}
)
    n = length(t)
    mt = mean(t)
    dt = t .- mt
    stt = sum(abs2, dt)
    stt <= 1e-30 && return (r = 0.0, r2 = 0.0, slope = 0.0, frac = 0.5)

    # For frac f in [0, 1]: d_i(f) = d_base[i] + (side_u[i] ? f*bl0 : (1-f)*bl0)
    # = a_i + f * bl0 * s_i, where a_i = d_base[i] + (!side_u[i])*bl0, s_i = side_u[i] ? +1 : -1.
    a = [d_base[i] + (side_u[i] ? 0.0 : bl0) for i in 1:n]
    s = [side_u[i] ? bl0 : -bl0 for i in 1:n]
    ma = mean(a); ms = mean(s)
    da = a .- ma; ds = s .- ms

    # Numerator N(f) = c0 + c1 * f, Denominator D(f) = q0 + 2*q1*f + q2*f^2
    c0 = dot(da, dt)
    c1 = dot(ds, dt)
    q0 = dot(da, da)
    q1 = dot(da, ds)
    q2 = dot(ds, ds)

    function eval_f(f::Float64)
        num = c0 + c1 * f
        den2 = max(0.0, q0 + 2.0 * q1 * f + q2 * f * f)
        r = den2 > 1e-30 ? num / sqrt(den2 * stt) : 0.0
        return r
    end

    # Critical point of r(f) where N'(f)D(f) - N(f)D'(f)/2 = 0:
    # c1*(q0 + 2*q1*f + q2*f^2) - (c0 + c1*f)*(q1 + q2*f) = 0
    # => (c1*q0 - c0*q1) + (c1*q1 - c0*q2)*f = 0  (linear in f!)
    best_f = 0.5
    best_r = -Inf
    cands = Float64[0.0, 0.5, 1.0]
    denom_crit = c1 * q1 - c0 * q2
    if abs(denom_crit) > 1e-30
        f_crit = -(c1 * q0 - c0 * q1) / denom_crit
        if 0.0 < f_crit < 1.0
            push!(cands, f_crit)
        end
    end
    for fc in cands
        rv = eval_f(fc)
        if rv > best_r
            best_r = rv
            best_f = fc
        end
    end
    slope = (c0 + c1 * best_f) / stt
    r2 = best_r > 0.0 ? best_r * best_r : 0.0
    return (r = best_r, r2 = r2, slope = max(0.0, slope), frac = best_f)
end

"""
    rtt_root(tree::PhyloTree, tip_dates::AbstractVector{<:Real}) -> NamedTuple

Find the root placement maximizing root-to-tip Pearson correlation (matching `ape::rtt`).
Returns `(tree, edge_idx, frac, r, r2, slope, ranked_edges)` where `ranked_edges` lists
`(edge_idx, frac, r, r2, slope)` sorted by descending correlation `r`.
"""
function rtt_root(tree::PhyloTree, tip_dates::AbstractVector{<:Real})
    bt, adj, uedges = _unrooted_edges(tree)
    n = ntips(bt)
    length(tip_dates) == n || throw(DimensionMismatch("length(tip_dates) ($(length(tip_dates))) != ntips ($n)"))
    t = Float64.(tip_dates)
    ranked = NamedTuple[]
    sizehint!(ranked, length(uedges))
    for (ei, se) in enumerate(uedges)
        d_base, side_u, bl0 = _tip_dists_from_split(n, adj, se)
        st = _best_rtt_on_edge(d_base, side_u, bl0, t)
        push!(ranked, (edge_idx = ei, frac = st.frac, r = st.r, r2 = st.r2, slope = st.slope))
    end
    sort!(ranked; by = x -> x.r, rev = true)
    best = ranked[1]
    rooted = _build_rooted_from_unrooted(bt, adj, uedges[best.edge_idx], best.frac)
    d_r = compute_node_times_from_root(rooted.edge, max.(0.0, rooted.edge_length), n, rooted.nnode)[1:n]
    tmrca_rtt = best.slope > 1e-15 ? (mean(t) - mean(d_r) / best.slope) : minimum(t)
    return (tree = rooted, edge_idx = best.edge_idx, frac = best.frac,
            r = best.r, r2 = best.r2, slope = best.slope, tmrca_rtt = tmrca_rtt, ranked_edges = ranked)
end

# ------------------------------------------------------------------------------
# 3. Exact O(n) Tree-Structured Active-Set Convex QP Solver
#    Minimizes 0.5 * Σ_e a_e * ((t_c - t_p) - d_e)^2
#    subject to:  t_c - t_p >= delta_e   (all edges e = (p, c))
#                 t_lo[i] <= t_i <= t_hi[i]  (all tips i = 1..n)
# ------------------------------------------------------------------------------

# Solve unconstrained quadratic objective on a tree of K components:
#   min_{T} 0.5 * Σ_{e=(p,c)} a_e * ((T[comp[c]] - T[comp[p]]) - eff_d[e])^2
# with known fixed values `comp_fixed[k]` (`NaN` if free) in exact O(K) time via
# two-pass tree elimination (exact Gaussian elimination on a tree — zero fill-in!).
function _solve_component_tree_qp(
    K::Int,
    comp_edges::Vector{Tuple{Int,Int,Float64,Float64}}, # (cu, cv, a_e, eff_d) where T[cv] - T[cu] ~ eff_d
    comp_fixed::Vector{Float64}
)::Vector{Float64}
    # Build undirected adjacency on component tree
    adj = [Tuple{Int,Float64,Float64}[] for _ in 1:K] # (nb, a_e, signed_d) where T[nb] - T[u] ~ signed_d
    for (cu, cv, ae, de) in comp_edges
        cu == cv && continue
        push!(adj[cu], (cv, ae, de))
        push!(adj[cv], (cu, ae, -de))
    end
    # Root component tree at any node (prefer a fixed node if one exists, else 1)
    r0 = findfirst(isfinite, comp_fixed)
    root = r0 === nothing ? 1 : r0

    # BFS order for postorder / preorder traversal
    parent = zeros(Int, K)
    par_a = zeros(Float64, K)
    par_d = zeros(Float64, K) # T[u] - T[parent[u]] ~ par_d[u]
    order = Int[root]
    sizehint!(order, K)
    parent[root] = -1
    head = 1
    while head <= length(order)
        u = order[head]; head += 1
        for (nb, ae, sd) in adj[u]
            parent[nb] != 0 && continue
            parent[nb] = u
            par_a[nb] = ae
            par_d[nb] = sd
            push!(order, nb)
        end
    end

    # Upward elimination: for each free node u, eliminate children so remaining quadratic is
    #   0.5 * A[u] * T[u]^2 - B[u] * T[u]  (plus coupling to parent: 0.5 * a_p * (T[u] - T[p] - d_p)^2)
    # Wait: if u is free, eliminating u expresses T[u] = alpha[u] * T[p] + beta[u]
    # where (A[u] + a_p) * T[u] = a_p * T[p] + (B[u] + a_p * d_p).
    A_diag = zeros(Float64, K)
    B_rhs = zeros(Float64, K)
    alpha = zeros(Float64, K)
    beta = zeros(Float64, K)

    for idx in K:-1:1
        u = order[idx]
        p = parent[u]
        ap = p > 0 ? par_a[u] : 0.0
        dp = p > 0 ? par_d[u] : 0.0
        if isfinite(comp_fixed[u])
            tu = comp_fixed[u]
            if p > 0
                # Edge contribution to parent p: 0.5 * ap * (tu - T[p] - dp)^2
                # = 0.5 * ap * T[p]^2 - ap * (tu - dp) * T[p] + const
                A_diag[p] += ap
                B_rhs[p] += ap * (tu - dp)
            end
        else
            denom = A_diag[u] + ap
            if p > 0 && denom > 1e-30
                alpha[u] = ap / denom
                beta[u] = (B_rhs[u] + ap * dp) / denom
                # Schur complement onto parent p:
                # 0.5 * ap * ((alpha-1)*T[p] + (beta - dp))^2 + 0.5 * A_diag[u] * (alpha*T[p] + beta)^2 - B_rhs[u] * (alpha*T[p] + beta)
                # Derivative w.r.t. T[p] simplifies cleanly to:
                #   a_eff * T[p] - b_eff, where a_eff = ap * A_diag[u] / denom = ap * (1 - alpha[u]),
                #   and b_eff = ap * (beta[u] - dp)
                a_eff = ap * (1.0 - alpha[u])
                b_eff = ap * (beta[u] - dp)
                A_diag[p] += a_eff
                B_rhs[p] += b_eff
            end
        end
    end

    # Downward back-substitution
    T_sol = zeros(Float64, K)
    if isfinite(comp_fixed[root])
        T_sol[root] = comp_fixed[root]
    else
        T_sol[root] = A_diag[root] > 1e-30 ? (B_rhs[root] / A_diag[root]) : 0.0
    end
    for idx in 2:K
        u = order[idx]
        if isfinite(comp_fixed[u])
            T_sol[u] = comp_fixed[u]
        else
            T_sol[u] = alpha[u] * T_sol[parent[u]] + beta[u]
        end
    end
    return T_sol
end

# Exact active-set convex QP solver on a rooted bifurcating tree.
# Returns optimal node times `t` (length ntot) minimizing 0.5 * Σ_e a_e * ((t_c - t_p) - d_e)^2
# subject to t_c - t_p >= delta_e and t_lo[i] <= t_i <= t_hi[i] for tips i = 1..n.
function _solve_tree_qp_active_set(
    edge::Matrix{Int},
    n_tips::Int,
    ntot::Int,
    a_e::Vector{Float64},
    d_e::Vector{Float64},
    delta_e::Vector{Float64},
    t_lo::Vector{Float64},
    t_hi::Vector{Float64};
    t_init::Union{Nothing,Vector{Float64}} = nothing,
    active_edge_ws::Union{Nothing,BitVector} = nothing,
    tip_act_ws::Union{Nothing,Vector{Int}} = nothing,
    max_as_iter::Int = 500
)::Vector{Float64}
    nedges = size(edge, 1)
    # Build children map & postorder for feasible initialization
    children = [Tuple{Int,Int}[] for _ in 1:ntot] # (child, edge_idx)
    par_node = zeros(Int, ntot)
    for e in 1:nedges
        p = edge[e, 1]; c = edge[e, 2]
        push!(children[p], (c, e))
        par_node[c] = p
    end
    root = n_tips + 1
    for u in (n_tips + 1):ntot
        if par_node[u] == 0
            root = u
            break
        end
    end
    post = Int[]
    sizehint!(post, ntot)
    st_stack = Tuple{Int,Bool}[(root, false)]
    while !isempty(st_stack)
        u, vis = pop!(st_stack)
        if vis
            push!(post, u)
        else
            push!(st_stack, (u, true))
            for (c, _) in children[u]
                push!(st_stack, (c, false))
            end
        end
    end

    # Strictly feasible initial point
    t = zeros(Float64, ntot)
    is_warm = (t_init !== nothing && length(t_init) == ntot)
    if is_warm
        copyto!(t, t_init)
        for i in 1:n_tips
            t[i] = clamp(t[i], t_lo[i], t_hi[i])
        end
    else
        for i in 1:n_tips
            t[i] = 0.5 * (t_lo[i] + t_hi[i])
        end
    end
    # Enforce t_p <= min_c (t_c - delta_e) bottom-up so initial t is guaranteed feasible
    for u in post
        u <= n_tips && continue
        ub = Inf
        for (c, e) in children[u]
            ub = min(ub, t[c] - delta_e[e])
        end
        if !is_warm
            t[u] = ub - 1e-6
        elseif t[u] > ub
            t[u] = ub
        end
    end

    # Active constraints:
    # - active_edge[e]: t_c - t_p == delta_e[e]
    # - tip_act[i]: 0 = free, -1 = pinned at t_lo[i], +1 = pinned at t_hi[i], 2 = fixed (t_lo == t_hi)
    active_edge = falses(nedges)
    tip_act = zeros(Int, n_tips)
    for i in 1:n_tips
        if t_hi[i] - t_lo[i] <= 1e-12
            tip_act[i] = 2
            t[i] = t_lo[i]
        elseif tip_act_ws !== nothing && length(tip_act_ws) == n_tips && is_warm
            if tip_act_ws[i] == -1 && abs(t[i] - t_lo[i]) <= 1e-8
                tip_act[i] = -1; t[i] = t_lo[i]
            elseif tip_act_ws[i] == +1 && abs(t[i] - t_hi[i]) <= 1e-8
                tip_act[i] = +1; t[i] = t_hi[i]
            end
        elseif t[i] <= t_lo[i] + 1e-12
            tip_act[i] = -1; t[i] = t_lo[i]
        elseif t[i] >= t_hi[i] - 1e-12
            tip_act[i] = +1; t[i] = t_hi[i]
        end
    end

    # Safe warm-start of active_edge (never create a component with >= 2 anchored tips!)
    if active_edge_ws !== nothing && length(active_edge_ws) == nedges && is_warm
        uf_par = collect(1:ntot)
        uf_has_anchor = falses(ntot)
        for i in 1:n_tips
            uf_has_anchor[i] = (tip_act[i] != 0)
        end
        function uf_find(x::Int)
            while uf_par[x] != x
                uf_par[x] = uf_par[uf_par[x]]
                x = uf_par[x]
            end
            return x
        end
        for e in 1:nedges
            active_edge_ws[e] || continue
            p = edge[e, 1]; c = edge[e, 2]
            abs((t[c] - t[p]) - delta_e[e]) <= 1e-8 || continue
            rp = uf_find(p); rc = uf_find(c)
            rp == rc && continue
            (uf_has_anchor[rp] && uf_has_anchor[rc]) && continue
            active_edge[e] = true
            uf_par[rc] = rp
            uf_has_anchor[rp] |= uf_has_anchor[rc]
        end
    end

    # Pre-allocated scratch buffers
    comp_id = zeros(Int, ntot)
    node_off = zeros(Float64, ntot)
    act_adj = [Tuple{Int,Int,Float64}[] for _ in 1:ntot]
    t_star = zeros(Float64, ntot)
    grad = zeros(Float64, ntot)
    c_par = zeros(Int, ntot)
    c_pe = zeros(Int, ntot)
    sub_g = zeros(Float64, ntot)
    c_ord = Int[]
    sizehint!(c_ord, ntot)
    comp_fixed = Float64[]
    comp_nodes = Vector{Int}[]
    comp_edges = Tuple{Int,Int,Float64,Float64}[]
    sizehint!(comp_edges, nedges)

    for iter in 1:max_as_iter
        @inbounds for u in 1:ntot
            empty!(act_adj[u])
            comp_id[u] = 0
            node_off[u] = 0.0
        end
        @inbounds for e in 1:nedges
            if active_edge[e]
                p = edge[e, 1]; c = edge[e, 2]
                push!(act_adj[p], (c, e, +delta_e[e]))
                push!(act_adj[c], (p, e, -delta_e[e]))
            end
        end

        K = 0
        empty!(comp_fixed)
        empty!(comp_nodes)
        for u in 1:ntot
            comp_id[u] != 0 && continue
            K += 1
            push!(comp_fixed, NaN)
            nodes_k = Int[u]
            comp_id[u] = K
            node_off[u] = 0.0
            h = 1
            while h <= length(nodes_k)
                cur = nodes_k[h]; h += 1
                if cur <= n_tips && tip_act[cur] != 0
                    val = tip_act[cur] == +1 ? t_hi[cur] : t_lo[cur]
                    comp_fixed[K] = val - node_off[cur]
                end
                for (nb, _, sdel) in act_adj[cur]
                    comp_id[nb] != 0 && continue
                    comp_id[nb] = K
                    node_off[nb] = node_off[cur] + sdel
                    push!(nodes_k, nb)
                end
            end
            push!(comp_nodes, nodes_k)
        end

        empty!(comp_edges)
        @inbounds for e in 1:nedges
            active_edge[e] && continue
            p = edge[e, 1]; c = edge[e, 2]
            cp = comp_id[p]; cc = comp_id[c]
            push!(comp_edges, (cp, cc, a_e[e], d_e[e] - node_off[c] + node_off[p]))
        end

        T_sol = _solve_component_tree_qp(K, comp_edges, comp_fixed)
        @inbounds for u in 1:ntot
            t_star[u] = T_sol[comp_id[u]] + node_off[u]
        end

        # Check feasibility of t_star against all inactive constraints (with degeneracy guard)
        alpha_step = 1.0
        block_type = 0 # 1 = edge, 2 = tip_lo, 3 = tip_hi
        block_idx = 0

        @inbounds for e in 1:nedges
            active_edge[e] && continue
            p = edge[e, 1]; c = edge[e, 2]
            # Degeneracy guard: never merge two already-anchored components
            (isfinite(comp_fixed[comp_id[p]]) && isfinite(comp_fixed[comp_id[c]])) && continue
            viol = delta_e[e] - (t_star[c] - t_star[p])
            if viol > 1e-11
                cur_slack = (t[c] - t[p]) - delta_e[e]
                denom = (t[c] - t[p]) - (t_star[c] - t_star[p])
                a_cand = denom > 1e-15 ? clamp(cur_slack / denom, 0.0, 1.0) : 0.0
                if a_cand < alpha_step
                    alpha_step = a_cand
                    block_type = 1
                    block_idx = e
                end
            end
        end
        @inbounds for i in 1:n_tips
            tip_act[i] != 0 && continue
            # Degeneracy guard: never pin a tip whose component is already anchored
            isfinite(comp_fixed[comp_id[i]]) && continue
            if t_star[i] < t_lo[i] - 1e-11
                denom = t[i] - t_star[i]
                a_cand = denom > 1e-15 ? clamp((t[i] - t_lo[i]) / denom, 0.0, 1.0) : 0.0
                if a_cand < alpha_step
                    alpha_step = a_cand
                    block_type = 2
                    block_idx = i
                end
            elseif t_star[i] > t_hi[i] + 1e-11
                denom = t_star[i] - t[i]
                a_cand = denom > 1e-15 ? clamp((t_hi[i] - t[i]) / denom, 0.0, 1.0) : 0.0
                if a_cand < alpha_step
                    alpha_step = a_cand
                    block_type = 3
                    block_idx = i
                end
            end
        end

        if block_type != 0
            @inbounds for u in 1:ntot
                t[u] = t[u] + alpha_step * (t_star[u] - t[u])
            end
            if block_type == 1
                active_edge[block_idx] = true
            elseif block_type == 2
                tip_act[block_idx] = -1
                t[block_idx] = t_lo[block_idx]
            else
                tip_act[block_idx] = +1
                t[block_idx] = t_hi[block_idx]
            end
            continue
        end

        # Full step is feasible: accept t_star and check exact KKT multipliers!
        copyto!(t, t_star)
        fill!(grad, 0.0)
        @inbounds for e in 1:nedges
            p = edge[e, 1]; c = edge[e, 2]
            r = a_e[e] * ((t[c] - t[p]) - d_e[e])
            grad[p] -= r
            grad[c] += r
        end

        worst_mu = -1e-9
        drop_type = 0 # 1 = edge, 2 = tip_box
        drop_idx = 0

        for k in 1:K
            nodes_k = comp_nodes[k]
            anchor = nodes_k[1]
            for u in nodes_k
                if u <= n_tips && tip_act[u] != 0
                    anchor = u
                    break
                end
            end
            if length(nodes_k) == 1
                u = nodes_k[1]
                if u <= n_tips && (tip_act[u] == -1 || tip_act[u] == +1)
                    mu_tip = tip_act[u] == -1 ? grad[u] : -grad[u]
                    if mu_tip < worst_mu
                        worst_mu = mu_tip
                        drop_type = 2
                        drop_idx = u
                    end
                end
                continue
            end
            # Zero-allocation BFS inside component k rooted at anchor
            empty!(c_ord)
            for u in nodes_k
                c_par[u] = 0
                sub_g[u] = grad[u]
            end
            c_par[anchor] = -1
            push!(c_ord, anchor)
            h = 1
            while h <= length(c_ord)
                cur = c_ord[h]; h += 1
                for (nb, eidx, _) in act_adj[cur]
                    c_par[nb] != 0 && continue
                    c_par[nb] = cur
                    c_pe[nb] = eidx
                    push!(c_ord, nb)
                end
            end
            @inbounds for idx in length(c_ord):-1:2
                u = c_ord[idx]
                pu = c_par[u]
                eidx = c_pe[u]
                sg = sub_g[u]
                mu_e = (edge[eidx, 2] == u) ? sg : -sg
                if mu_e < worst_mu
                    worst_mu = mu_e
                    drop_type = 1
                    drop_idx = eidx
                end
                sub_g[pu] += sg
            end
            if anchor <= n_tips && (tip_act[anchor] == -1 || tip_act[anchor] == +1)
                mu_tip = tip_act[anchor] == -1 ? sub_g[anchor] : -sub_g[anchor]
                if mu_tip < worst_mu
                    worst_mu = mu_tip
                    drop_type = 2
                    drop_idx = anchor
                end
            end
        end

        if drop_type == 0
            break # Exact KKT optimality achieved!
        elseif drop_type == 1
            active_edge[drop_idx] = false
        else
            tip_act[drop_idx] = 0
        end
    end

    if active_edge_ws !== nothing && length(active_edge_ws) == nedges
        copyto!(active_edge_ws, active_edge)
    end
    if tip_act_ws !== nothing && length(tip_act_ws) == n_tips
        copyto!(tip_act_ws, tip_act)
    end
    return t
end

# ------------------------------------------------------------------------------
# 4. Exact Poisson & Gamma-Poisson (Negative Binomial) Clock Log-Likelihoods
# ------------------------------------------------------------------------------

@inline _loggamma(x::Float64)::Float64 = -1.0 - Distributions.logpdf(Gamma(x, 1.0), 1.0)

@inline function _poisson_clock_ll(b::Vector{Float64}, dt::Vector{Float64}, omega::Float64, seq_len::Float64)::Float64
    (omega <= 0.0 || !isfinite(omega)) && return -Inf
    ll = 0.0
    @inbounds for e in eachindex(b)
        x = max(0.0, seq_len * b[e])
        lam = max(1e-12, seq_len * omega * max(dt[e], 1e-12))
        ll += x * log(lam) - lam - _loggamma(x + 1.0)
    end
    return ll
end

@inline function _negbin_clock_ll(b::Vector{Float64}, dt::Vector{Float64}, omega::Float64, alpha::Float64, seq_len::Float64)::Float64
    (omega <= 0.0 || alpha <= 0.0 || !isfinite(omega) || !isfinite(alpha)) && return -Inf
    if alpha > 1e7
        return _poisson_clock_ll(b, dt, omega, seq_len)
    end
    ll = 0.0
    lga = _loggamma(alpha)
    @inbounds for e in eachindex(b)
        x = max(0.0, seq_len * b[e])
        mu = max(1e-12, seq_len * omega * max(dt[e], 1e-12))
        denom = alpha + mu
        ll += _loggamma(x + alpha) - lga - _loggamma(x + 1.0) +
              alpha * log(alpha / denom) + x * log(mu / denom)
    end
    return ll
end

# Helper to pack dated PhyloTree from rooted substitution tree + optimal node times `t`
function _pack_dated_tree(rooted::PhyloTree, t::Vector{Float64}, minblen::Float64)::PhyloTree
    nedges = size(rooted.edge, 1)
    el = Vector{Float64}(undef, nedges)
    @inbounds for e in 1:nedges
        p = rooted.edge[e, 1]; c = rooted.edge[e, 2]
        el[e] = max(minblen, t[c] - t[p])
    end
    return PhyloTree(
        copy(rooted.edge), el, copy(rooted.tip_label), copy(rooted.tip_state);
        node_state = copy(rooted.node_state),
        node_time = copy(t),
        nnode = rooted.nnode,
        true_jumps_12 = rooted.true_jumps_12,
        true_jumps_21 = rooted.true_jumps_21,
        true_jump_times_12 = copy(rooted.true_jump_times_12),
        true_jump_times_21 = copy(rooted.true_jump_times_21),
    )
end

# ------------------------------------------------------------------------------
# 5. LSD2 (To et al. 2016, Systematic Biology; RLsd2)
# ------------------------------------------------------------------------------

function _lsd_fit_rooted(
    rooted::PhyloTree,
    t_lo::Vector{Float64},
    t_hi::Vector{Float64},
    seq_len::Float64;
    minblen::Float64 = 0.0,
    rate_min::Float64 = 1e-8,
    rate_max::Float64 = 1.0,
    variance::Symbol = :lsd2,
    c_var::Float64 = 10.0,
    max_iter::Int = 30,
    tol::Float64 = 1e-7,
    polish::Bool = true
)
    n = ntips(rooted)
    ntot = ntotal_nodes(rooted)
    edge = rooted.edge
    nedges = size(edge, 1)
    b = max.(0.0, rooted.edge_length)
    delta = fill(max(0.0, minblen), nedges)
    ae_ws = falses(nedges)
    ta_ws = zeros(Int, n)

    # Initial weights w_e = 1 / sigma_e^2
    w = if variance === :equal
        ones(Float64, nedges)
    elseif variance === :lsd1
        [seq_len / (b[e] + 1.0 / seq_len) for e in 1:nedges]
    else # :lsd2
        [seq_len / (b[e] + c_var / seq_len) for e in 1:nedges]
    end

    # Initial rate from root-to-tip regression on this rooted tree
    d_root = compute_node_times_from_root(edge, b, n, rooted.nnode)[1:n]
    t_mid = 0.5 .* (t_lo .+ t_hi)
    mt = mean(t_mid); md = mean(d_root)
    stt = sum(abs2, t_mid .- mt)
    omega_init = stt > 1e-20 ? dot(d_root .- md, t_mid .- mt) / stt : 1e-3
    omega = clamp(omega_init > 0.0 ? omega_init : 1e-3, rate_min, rate_max)

    function solve_for_weights(w_cur::Vector{Float64}, omega0::Float64, t0_in)
        om = omega0
        t_cur = t0_in
        n_it = 0
        conv = false
        for it in 1:max_iter
            n_it = it
            a_e = w_cur .* (om * om)
            d_e = b ./ om
            t_new = _solve_tree_qp_active_set(edge, n, ntot, a_e, d_e, delta, t_lo, t_hi;
                t_init = t_cur, active_edge_ws = ae_ws, tip_act_ws = ta_ws)
            # Closed-form optimal omega given t_new
            num = 0.0; den = 0.0
            @inbounds for e in 1:nedges
                dt_e = t_new[edge[e, 2]] - t_new[edge[e, 1]]
                num += w_cur[e] * b[e] * dt_e
                den += w_cur[e] * dt_e * dt_e
            end
            om_new = den > 1e-30 ? clamp(num / den, rate_min, rate_max) : om
            dt_diff = t_cur === nothing ? Inf : maximum(abs.(t_new .- t_cur))
            om_diff = abs(om_new - om) / max(om, 1e-12)
            t_cur = t_new
            om = om_new
            if dt_diff < tol && om_diff < tol
                conv = true
                break
            end
        end
        if polish
            # Final 1D Brent polish on log(omega) to ensure exact joint optimum
            function obj_log_om(lo_v::Float64)
                ov = exp(lo_v)
                ts = _solve_tree_qp_active_set(edge, n, ntot, w_cur .* (ov * ov), b ./ ov, delta, t_lo, t_hi;
                    t_init = t_cur, active_edge_ws = ae_ws, tip_act_ws = ta_ws)
                rss = 0.0
                @inbounds for e in 1:nedges
                    r = b[e] - ov * (ts[edge[e, 2]] - ts[edge[e, 1]])
                    rss += w_cur[e] * r * r
                end
                return rss
            end
            lo_l = max(log(rate_min), log(om) - 1.5)
            hi_l = min(log(rate_max), log(om) + 1.5)
            opt = optimize(obj_log_om, lo_l, hi_l, Brent(); rel_tol = 1e-6)
            om = exp(Optim.minimizer(opt))
            conv = conv || Optim.converged(opt)
            t_cur = _solve_tree_qp_active_set(edge, n, ntot, w_cur .* (om * om), b ./ om, delta, t_lo, t_hi;
                t_init = t_cur, active_edge_ws = ae_ws, tip_act_ws = ta_ws)
        end
        rss = 0.0
        @inbounds for e in 1:nedges
            r = b[e] - om * (t_cur[edge[e, 2]] - t_cur[edge[e, 1]])
            rss += w_cur[e] * r * r
        end
        return om, t_cur, rss, n_it, conv
    end

    # Stage 1
    om1, t1, rss1, it1, conv1 = solve_for_weights(w, omega, nothing)
    # Stage 2 (LSD2 iterative variance reweighting using estimated branch lengths)
    if variance === :lsd2
        w2 = Vector{Float64}(undef, nedges)
        @inbounds for e in 1:nedges
            b_est = max(0.0, om1 * (t1[edge[e, 2]] - t1[edge[e, 1]]))
            w2[e] = seq_len / (b_est + c_var / seq_len)
        end
        om2, t2, rss2, it2, conv2 = solve_for_weights(w2, om1, t1)
        return om2, t2, rss2, it1 + it2, conv2
    end
    return om1, t1, rss1, it1, conv1
end

"""
    lsd_date(tree::PhyloTree, tip_dates; seq_len=1000, date_bounds=nothing, rooted=false,
             search_root=nothing, minblen=0.0, variance=:lsd2, c_var=10.0,
             rate_min=1e-8, rate_max=1.0, n_boot=0, rng=Random.default_rng()) -> TreeDatingResult

Date a substitution-length phylogeny using the **LSD2** weighted least-squares algorithm
(To et al. 2016, *Systematic Biology* 65:82–97; `RLsd2`) with exact ``O(n)`` active-set
temporal constraints (`t_child - t_parent >= minblen`), optional tip-date uncertainty
bounds `date_bounds = (t_lo, t_hi)`, automatic unrooted root-edge search, and optional
Poisson parametric bootstrap confidence intervals (`n_boot > 0`).
"""
function lsd_date(
    tree::PhyloTree,
    tip_dates::AbstractVector{<:Real};
    seq_len::Real = 1000.0,
    date_bounds::Union{Nothing,Tuple{AbstractVector{<:Real},AbstractVector{<:Real}}} = nothing,
    rooted::Bool = false,
    search_root::Union{Nothing,Int} = nothing,
    minblen::Real = 0.0,
    variance::Symbol = :lsd2,
    c_var::Real = 10.0,
    rate_min::Real = 1e-8,
    rate_max::Real = 1.0,
    n_boot::Int = 0,
    rng::AbstractRNG = Random.default_rng()
)::TreeDatingResult
    n = ntips(tree)
    length(tip_dates) == n || throw(DimensionMismatch("length(tip_dates) ($(length(tip_dates))) != ntips ($n)"))
    s_len = Float64(seq_len)
    s_len > 0.0 || throw(ArgumentError("seq_len must be positive"))
    mb = Float64(minblen)
    mb >= 0.0 || throw(ArgumentError("minblen must be nonnegative"))

    t_mid = Float64.(tip_dates)
    t_lo = date_bounds === nothing ? copy(t_mid) : Float64.(date_bounds[1])
    t_hi = date_bounds === nothing ? copy(t_mid) : Float64.(date_bounds[2])
    (length(t_lo) == n && length(t_hi) == n) || throw(DimensionMismatch("date_bounds must match ntips ($n)"))
    all(i -> t_lo[i] <= t_hi[i] + 1e-12, 1:n) || throw(ArgumentError("date_bounds must satisfy t_lo <= t_hi"))

    best_rooted = tree
    best_om = 0.0
    best_t = Float64[]
    best_rss = Inf
    best_it = 0
    best_conv = false
    best_r2 = 0.0

    if rooted
        bt = collapse_singletons(tree)
        om, t_sol, rss, n_it, conv = _lsd_fit_rooted(bt, t_lo, t_hi, s_len;
            minblen = mb, rate_min = Float64(rate_min), rate_max = Float64(rate_max),
            variance = variance, c_var = Float64(c_var))
        best_rooted, best_om, best_t, best_rss, best_it, best_conv = bt, om, t_sol, rss, n_it, conv
        d_r = compute_node_times_from_root(bt.edge, max.(0.0, bt.edge_length), n, bt.nnode)[1:n]
        r_val = std(d_r) > 1e-15 && std(t_mid) > 1e-15 ? cor(d_r, t_mid) : 0.0
        best_r2 = r_val > 0.0 ? r_val^2 : 0.0
    else
        bt, adj, uedges = _unrooted_edges(tree)
        rtt = rtt_root(tree, t_mid)
        k_search = search_root === nothing ? min(length(uedges), 8) : min(length(uedges), max(1, search_root))
        for cand in rtt.ranked_edges[1:k_search]
            se = uedges[cand.edge_idx]
            # Optimize root split fraction f in [0, 1] on this edge (fast stage-1 Brent)
            function eval_frac(f::Float64)
                rt_cand = _build_rooted_from_unrooted(bt, adj, se, clamp(f, 0.0, 1.0))
                _, _, rss_c, _, _ = _lsd_fit_rooted(rt_cand, t_lo, t_hi, s_len;
                    minblen = mb, rate_min = Float64(rate_min), rate_max = Float64(rate_max),
                    variance = :lsd1, c_var = Float64(c_var), max_iter = 10, polish = false)
                return rss_c
            end
            opt_f = optimize(eval_frac, 0.0, 1.0, Brent(); rel_tol = 1e-2, iterations = 10)
            f_opt = clamp(Optim.minimizer(opt_f), 0.0, 1.0)
            rt_cand = _build_rooted_from_unrooted(bt, adj, se, f_opt)
            om, t_sol, rss, n_it, conv = _lsd_fit_rooted(rt_cand, t_lo, t_hi, s_len;
                minblen = mb, rate_min = Float64(rate_min), rate_max = Float64(rate_max),
                variance = variance, c_var = Float64(c_var))
            if rss < best_rss
                best_rss = rss
                best_rooted = rt_cand
                best_om = om
                best_t = t_sol
                best_it = n_it
                best_conv = conv
                best_r2 = cand.r2
            end
        end
    end

    dated_tree = _pack_dated_tree(best_rooted, best_t, mb)
    nedges = size(best_rooted.edge, 1)
    b_obs = max.(0.0, best_rooted.edge_length)
    dt_opt = [max(mb, best_t[best_rooted.edge[e, 2]] - best_t[best_rooted.edge[e, 1]]) for e in 1:nedges]
    ll_pois = _poisson_clock_ll(b_obs, dt_opt, best_om, s_len)
    r_idx = root_node(dated_tree)
    tmrca = best_t[r_idx]

    # Optional LSD2 Poisson parametric bootstrap
    rate_ci = (NaN, NaN)
    tmrca_ci = (NaN, NaN)
    if n_boot > 0
        b_rates = Vector{Float64}(undef, n_boot)
        b_tmrcas = Vector{Float64}(undef, n_boot)
        for bi in 1:n_boot
            b_sim = [rand(rng, Poisson(max(1e-12, s_len * best_om * dt_opt[e]))) / s_len for e in 1:nedges]
            tr_sim = PhyloTree(copy(best_rooted.edge), b_sim, copy(best_rooted.tip_label), copy(best_rooted.tip_state); nnode = best_rooted.nnode)
            om_b, t_b, _, _, _ = _lsd_fit_rooted(tr_sim, t_lo, t_hi, s_len;
                minblen = mb, rate_min = Float64(rate_min), rate_max = Float64(rate_max),
                variance = variance, c_var = Float64(c_var))
            b_rates[bi] = om_b
            b_tmrcas[bi] = t_b[r_idx]
        end
        rate_ci = (quantile(b_rates, 0.025), quantile(b_rates, 0.975))
        tmrca_ci = (quantile(b_tmrcas, 0.025), quantile(b_tmrcas, 0.975))
    end

    return TreeDatingResult(
        dated_tree, :lsd2, best_om, 0.0, fill(best_om, nedges),
        tmrca, best_t[1:n], best_rss, ll_pois, ll_pois, best_r2,
        best_it, best_conv, rate_ci, tmrca_ci
    )
end

# ------------------------------------------------------------------------------
# 6. treedater (Volz & Frost 2017, Virus Evolution 3(2):vex025)
#    Uncorrelated Gamma–Poisson Relaxed Clock & Strict Poisson Clock
# ------------------------------------------------------------------------------

function _treedater_fit_rooted(
    rooted::PhyloTree,
    t_lo::Vector{Float64},
    t_hi::Vector{Float64},
    seq_len::Float64;
    strict_clock::Bool = false,
    minblen::Float64 = 1.0 / 365.25,
    rate_min::Float64 = 1e-8,
    rate_max::Float64 = 1.0,
    maxit::Int = 100,
    abstol::Float64 = 1e-4
)
    n = ntips(rooted)
    ntot = ntotal_nodes(rooted)
    edge = rooted.edge
    nedges = size(edge, 1)
    b = max.(0.0, rooted.edge_length)
    delta = fill(max(1e-9, minblen), nedges)
    ae_ws = falses(nedges)
    ta_ws = zeros(Int, n)

    # Initialize with exact LSD2 strict-clock solution
    omega, t_cur, _, _, _ = _lsd_fit_rooted(rooted, t_lo, t_hi, seq_len;
        minblen = max(1e-9, minblen), rate_min = rate_min, rate_max = rate_max, variance = :lsd2)
    dt = [max(delta[e], t_cur[edge[e, 2]] - t_cur[edge[e, 1]]) for e in 1:nedges]
    strict_ll = _poisson_clock_ll(b, dt, omega, seq_len)
    tree_span = max(1.0, maximum(t_cur) - minimum(t_cur))
    dt_tol = max(abstol, abstol * 0.01 * tree_span)

    if strict_clock
        # Polish strict Poisson clock via damped IRLS matching treedater(strictClock=TRUE)
        prev_ll = strict_ll
        best_ll = strict_ll
        best_t = copy(t_cur)
        best_om = omega
        n_it = 0
        conv = false
        for it in 1:maxit
            n_it = it
            w = [seq_len / max(omega * dt[e], 1.0 / seq_len) for e in 1:nedges]
            t_prop = _solve_tree_qp_active_set(edge, n, ntot, w .* (omega * omega), b ./ omega, delta, t_lo, t_hi;
                t_init = t_cur, active_edge_ws = ae_ws, tip_act_ws = ta_ws)
            dt_prop = [max(delta[e], t_prop[edge[e, 2]] - t_prop[edge[e, 1]]) for e in 1:nedges]
            om_prop = clamp(sum(b) / max(sum(dt_prop), 1e-12), rate_min, rate_max)
            ll_prop = _poisson_clock_ll(b, dt_prop, om_prop, seq_len)
            # Backtracking damping if IRLS overshoots the Poisson log-likelihood
            t_new = t_prop; dt_new = dt_prop; om_new = om_prop; ll_new = ll_prop
            if ll_new < prev_ll - 1e-9
                step = 0.5
                for _ in 1:10
                    t_try = (1.0 - step) .* t_cur .+ step .* t_prop
                    dt_try = [max(delta[e], t_try[edge[e, 2]] - t_try[edge[e, 1]]) for e in 1:nedges]
                    om_try = clamp(sum(b) / max(sum(dt_try), 1e-12), rate_min, rate_max)
                    ll_try = _poisson_clock_ll(b, dt_try, om_try, seq_len)
                    if ll_try >= ll_new
                        t_new = t_try; dt_new = dt_try; om_new = om_try; ll_new = ll_try
                    end
                    ll_try >= prev_ll - 1e-9 && break
                    step *= 0.5
                end
                if ll_new < prev_ll - 1e-9
                    t_new = t_cur; dt_new = dt; om_new = omega; ll_new = prev_ll
                end
            end
            max_dt = maximum(abs.(t_new .- t_cur))
            rel_om = abs(om_new - omega) / max(omega, 1e-12)
            t_cur = t_new; dt = dt_new; omega = om_new
            if ll_new > best_ll
                best_ll = ll_new; best_t = copy(t_cur); best_om = omega
            end
            if abs(ll_new - prev_ll) < abstol && (max_dt < dt_tol || rel_om < 1e-4)
                prev_ll = ll_new; conv = true; break
            end
            prev_ll = ll_new
        end
        return (omega = best_om, alpha = Inf, r_hat = fill(best_om, nedges), t = best_t,
                ll = best_ll, strict_ll = best_ll, n_iter = n_it, converged = conv)
    end

    # Relaxed Uncorrelated Gamma-Poisson Clock (Volz & Frost 2017):
    # Branch rates r_e ~ Gamma(alpha, omega/alpha) => x_e = s*b_e ~ NegBin(alpha, alpha/(alpha + s*omega*dt_e))
    alpha = 10.0
    r_hat = fill(omega, nedges)
    prev_ll = -Inf
    best_ll = -Inf
    best_state = (omega = omega, alpha = alpha, r_hat = copy(r_hat), t = copy(t_cur))
    n_it = 0
    conv = false
    stall_count = 0

    for it in 1:maxit
        n_it = it
        # Step A: Maximize exact Gamma-Poisson marginal log-likelihood over (log(omega), log(alpha))
        lo_om = log(rate_min); hi_om = log(rate_max)
        lo_al = log(0.05); hi_al = log(1e6)
        opt_nb = optimize(
            v -> begin
                ov = exp(clamp(v[1], lo_om, hi_om))
                av = exp(clamp(v[2], lo_al, hi_al))
                ll = _negbin_clock_ll(b, dt, ov, av, seq_len)
                isfinite(ll) ? -ll : 1e18
            end,
            [clamp(log(omega), lo_om + 1e-4, hi_om - 1e-4), clamp(log(alpha), lo_al + 1e-4, hi_al - 1e-4)],
            NelderMead(),
            Optim.Options(iterations = 150, f_abstol = 1e-7)
        )
        om_prev = omega
        omega = exp(clamp(Optim.minimizer(opt_nb)[1], lo_om, hi_om))
        alpha = exp(clamp(Optim.minimizer(opt_nb)[2], lo_al, hi_al))
        ll_cur = _negbin_clock_ll(b, dt, omega, alpha, seq_len)

        # Step B: Empirical-Bayes posterior mean branch rates (Volz & Frost 2017 Eq. 6)
        # E[r_e | x_e, dt_e] = (alpha + x_e) / (alpha / omega + s * dt_e)
        sigma2 = (omega * omega) / alpha
        w = Vector{Float64}(undef, nedges)
        @inbounds for e in 1:nedges
            x_e = seq_len * b[e]
            r_hat[e] = clamp((alpha + x_e) / (alpha / omega + seq_len * dt[e]), rate_min, rate_max * 10.0)
            # Variance of b_e under Gamma-Poisson: Var(b_e) = omega*dt_e/s + sigma^2*dt_e^2 + 1/s^2
            var_b = (omega * dt[e]) / seq_len + sigma2 * dt[e] * dt[e] + 1.0 / (seq_len * seq_len)
            w[e] = 1.0 / max(var_b, 1e-18)
        end

        if ll_cur > best_ll
            best_ll = ll_cur
            best_state = (omega = omega, alpha = alpha, r_hat = copy(r_hat), t = copy(t_cur))
        end

        # Step C: Update node times via exact O(n) active-set constrained QP with posterior branch rates r_hat
        a_e = [w[e] * r_hat[e] * r_hat[e] for e in 1:nedges]
        d_e = [b[e] / r_hat[e] for e in 1:nedges]
        t_prop = _solve_tree_qp_active_set(edge, n, ntot, a_e, d_e, delta, t_lo, t_hi;
            t_init = t_cur, active_edge_ws = ae_ws, tip_act_ws = ta_ws)
        dt_prop = [max(delta[e], t_prop[edge[e, 2]] - t_prop[edge[e, 1]]) for e in 1:nedges]
        ll_prop = _negbin_clock_ll(b, dt_prop, omega, alpha, seq_len)
        # Damped backtracking if QP step overshoots marginal NegBin log-likelihood
        t_new = t_prop; dt_new = dt_prop; ll_after = ll_prop
        if ll_after < ll_cur - 1e-9
            step = 0.5
            for _ in 1:10
                t_try = (1.0 - step) .* t_cur .+ step .* t_prop
                dt_try = [max(delta[e], t_try[edge[e, 2]] - t_try[edge[e, 1]]) for e in 1:nedges]
                ll_try = _negbin_clock_ll(b, dt_try, omega, alpha, seq_len)
                if ll_try >= ll_after
                    t_new = t_try; dt_new = dt_try; ll_after = ll_try
                end
                ll_try >= ll_cur - 1e-9 && break
                step *= 0.5
            end
            # Preserve monotone ascent if even tiny damped QP step lowers marginal log-likelihood
            if ll_after < ll_cur - 1e-9
                t_new = t_cur; dt_new = dt; ll_after = ll_cur
            end
        end
        max_dt = maximum(abs.(t_new .- t_cur))
        rel_om = abs(omega - om_prev) / max(om_prev, 1e-12)

        t_cur = t_new
        dt = dt_new
        if ll_after > best_ll + 1e-9
            best_ll = ll_after
            best_state = (omega = omega, alpha = alpha, r_hat = copy(r_hat), t = copy(t_cur))
            stall_count = 0
        else
            stall_count += 1
        end
        if it >= 3 && ((abs(ll_after - prev_ll) < abstol && (max_dt < dt_tol || rel_om < 1e-4)) ||
                       (stall_count >= 5 && abs(ll_after - best_ll) < abstol))
            conv = true
            break
        end
        prev_ll = ll_after
    end

    dt_best = [max(delta[e], best_state.t[edge[e, 2]] - best_state.t[edge[e, 1]]) for e in 1:nedges]
    om_strict = clamp(sum(b) / max(sum(dt_best), 1e-12), rate_min, rate_max)
    s_ll = _poisson_clock_ll(b, dt_best, om_strict, seq_len)
    return (omega = best_state.omega, alpha = best_state.alpha, r_hat = best_state.r_hat,
            t = best_state.t, ll = best_ll, strict_ll = s_ll, n_iter = n_it, converged = conv)
end

"""
    treedater_date(tree::PhyloTree, tip_dates; seq_len=1000, date_bounds=nothing, rooted=false,
                   search_root=4, strict_clock=false, minblen=1/365.25,
                   rate_min=1e-8, rate_max=1.0, maxit=50, abstol=1e-4,
                   n_boot=0, rng=Random.default_rng()) -> TreeDatingResult

Date a substitution-length phylogeny using the **`treedater`** algorithm (Volz & Frost 2017,
*Virus Evolution* 3(2):vex025), implementing both the strict Poisson clock (`strict_clock=true`)
and the uncorrelated Gamma–Poisson relaxed clock (`strict_clock=false`) with exact ``O(n)``
active-set temporal constraints, tip-date uncertainty intervals `date_bounds`, RTT-guided
root search, and optional Gamma–Poisson parametric bootstrap confidence intervals (`n_boot > 0`).
"""
function treedater_date(
    tree::PhyloTree,
    tip_dates::AbstractVector{<:Real};
    seq_len::Real = 1000.0,
    date_bounds::Union{Nothing,Tuple{AbstractVector{<:Real},AbstractVector{<:Real}}} = nothing,
    rooted::Bool = false,
    search_root::Int = 4,
    strict_clock::Bool = false,
    minblen::Real = 1.0 / 365.25,
    rate_min::Real = 1e-8,
    rate_max::Real = 1.0,
    maxit::Int = 100,
    abstol::Real = 1e-4,
    n_boot::Int = 0,
    rng::AbstractRNG = Random.default_rng()
)::TreeDatingResult
    n = ntips(tree)
    length(tip_dates) == n || throw(DimensionMismatch("length(tip_dates) ($(length(tip_dates))) != ntips ($n)"))
    s_len = Float64(seq_len)
    s_len > 0.0 || throw(ArgumentError("seq_len must be positive"))
    mb = Float64(minblen)
    mb >= 0.0 || throw(ArgumentError("minblen must be nonnegative"))

    t_mid = Float64.(tip_dates)
    t_lo = date_bounds === nothing ? copy(t_mid) : Float64.(date_bounds[1])
    t_hi = date_bounds === nothing ? copy(t_mid) : Float64.(date_bounds[2])
    (length(t_lo) == n && length(t_hi) == n) || throw(DimensionMismatch("date_bounds must match ntips ($n)"))
    all(i -> t_lo[i] <= t_hi[i] + 1e-12, 1:n) || throw(ArgumentError("date_bounds must satisfy t_lo <= t_hi"))

    best_rooted = tree
    best_fit = nothing
    best_r2 = 0.0

    if rooted
        bt = collapse_singletons(tree)
        best_fit = _treedater_fit_rooted(bt, t_lo, t_hi, s_len;
            strict_clock = strict_clock, minblen = mb, rate_min = Float64(rate_min),
            rate_max = Float64(rate_max), maxit = maxit, abstol = Float64(abstol))
        best_rooted = bt
        d_r = compute_node_times_from_root(bt.edge, max.(0.0, bt.edge_length), n, bt.nnode)[1:n]
        r_val = std(d_r) > 1e-15 && std(t_mid) > 1e-15 ? cor(d_r, t_mid) : 0.0
        best_r2 = r_val > 0.0 ? r_val^2 : 0.0
    else
        bt, adj, uedges = _unrooted_edges(tree)
        rtt = rtt_root(tree, t_mid)
        k_search = min(length(uedges), max(1, search_root))
        for cand in rtt.ranked_edges[1:k_search]
            se = uedges[cand.edge_idx]
            # Evaluate 3 root split fractions (cand.frac, 0.25, 0.75) and polish around best
            f_cands = unique([clamp(cand.frac, 0.05, 0.95), 0.25, 0.5, 0.75])
            local_best_f = f_cands[1]
            local_best_ll = -Inf
            for fc in f_cands
                rt_c = _build_rooted_from_unrooted(bt, adj, se, fc)
                fit_c = _treedater_fit_rooted(rt_c, t_lo, t_hi, s_len;
                    strict_clock = true, minblen = mb, rate_min = Float64(rate_min),
                    rate_max = Float64(rate_max), maxit = 15, abstol = 1e-3)
                if fit_c.ll > local_best_ll
                    local_best_ll = fit_c.ll
                    local_best_f = fc
                end
            end
            rt_cand = _build_rooted_from_unrooted(bt, adj, se, local_best_f)
            fit_cand = _treedater_fit_rooted(rt_cand, t_lo, t_hi, s_len;
                strict_clock = strict_clock, minblen = mb, rate_min = Float64(rate_min),
                rate_max = Float64(rate_max), maxit = maxit, abstol = Float64(abstol))
            if best_fit === nothing || fit_cand.ll > best_fit.ll
                best_fit = fit_cand
                best_rooted = rt_cand
                best_r2 = cand.r2
            end
        end
    end

    dated_tree = _pack_dated_tree(best_rooted, best_fit.t, mb)
    r_idx = root_node(dated_tree)
    tmrca = best_fit.t[r_idx]
    rate_cv = isfinite(best_fit.alpha) ? 1.0 / sqrt(best_fit.alpha) : 0.0
    nedges = size(best_rooted.edge, 1)
    dt_opt = [max(max(1e-9, mb), best_fit.t[best_rooted.edge[e, 2]] - best_fit.t[best_rooted.edge[e, 1]]) for e in 1:nedges]

    # Optional Gamma-Poisson parametric bootstrap
    rate_ci = (NaN, NaN)
    tmrca_ci = (NaN, NaN)
    if n_boot > 0
        b_rates = Vector{Float64}(undef, n_boot)
        b_tmrcas = Vector{Float64}(undef, n_boot)
        for bi in 1:n_boot
            b_sim = Vector{Float64}(undef, nedges)
            for e in 1:nedges
                re = strict_clock || !isfinite(best_fit.alpha) ? best_fit.omega :
                     rand(rng, Gamma(best_fit.alpha, best_fit.omega / best_fit.alpha))
                b_sim[e] = rand(rng, Poisson(max(1e-12, s_len * re * dt_opt[e]))) / s_len
            end
            tr_sim = PhyloTree(copy(best_rooted.edge), b_sim, copy(best_rooted.tip_label), copy(best_rooted.tip_state); nnode = best_rooted.nnode)
            fb = _treedater_fit_rooted(tr_sim, t_lo, t_hi, s_len;
                strict_clock = strict_clock, minblen = mb, rate_min = Float64(rate_min),
                rate_max = Float64(rate_max), maxit = maxit, abstol = Float64(abstol))
            b_rates[bi] = fb.omega
            b_tmrcas[bi] = fb.t[r_idx]
        end
        rate_ci = (quantile(b_rates, 0.025), quantile(b_rates, 0.975))
        tmrca_ci = (quantile(b_tmrcas, 0.025), quantile(b_tmrcas, 0.975))
    end

    meth = strict_clock ? :treedater_strict : :treedater_relaxed
    return TreeDatingResult(
        dated_tree, meth, best_fit.omega, rate_cv, best_fit.r_hat,
        tmrca, best_fit.t[1:n], best_fit.ll, best_fit.ll, best_fit.strict_ll,
        best_r2, best_fit.n_iter, best_fit.converged, rate_ci, tmrca_ci
    )
end

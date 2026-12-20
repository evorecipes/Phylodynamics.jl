"""
    mgp_tree.jl

Genealogy parser and event-sequence representation (`MGPTree`) for forward-in-time
Markovian Genealogical Process (MGP) particle filtering, compatible with:
- Standard plain Newick strings, multi-root forests (`;`-separated), and
  zero-length inline sampled-ancestor branches (`:0`),
- `PhyloPOMP.jl`-extended Newick metadata tags (`[&&PhyloPOMP type=...]`),
- Native `Phylodynamics.PhyloTree` objects (e.g., from `ReMASTERStepper`,
  `ForwardSSAStepper`, `CoalescentStepper`, or `read_newick`).

Also provides the exact analytical linear birth-death process (LBDP)
log-likelihood (`lbdp_exact`; King, Lin & Ionides).
"""

@enum MGPEventType begin
    MGP_ROOT = 1
    MGP_BRANCH = 2
    MGP_INLINE_SAMPLE = 3
    MGP_TERMINAL_SAMPLE = 4
    MGP_EPOCH = 5
end

"""
    MGPEvent

Single chronologically ordered genealogical event at the left endpoint `tbeg`
of interval `[tbeg, tend]` with active lineage set `alllins`.
"""
struct MGPEvent
    type::MGPEventType
    node_id::Int
    tbeg::Float64
    tend::Float64
    parlin::Int
    chillins::Vector{Int}
    alllins::Vector{Int}
    par_slot::Int
    child_slots::Vector{Int}
    active_slots::Vector{Int}
    deme_hint::Int
end

"""
    MGPTree <: AbstractTimeTree

Chronologically ordered event sequence representing a (possibly multi-root,
possibly sampled-ancestor) genealogy on `[t0, tf]`.

Subtypes `PhyloInterfaces.AbstractTimeTree` and supports round-trip conversion
to `PhyloTree` (and `PhyloInference.TimeTree`) via `PhyloTree(::MGPTree)` /
`TimeTree(::MGPTree)`.
"""
struct MGPTree <: AbstractTimeTree
    t0::Float64
    tf::Float64
    events::Vector{MGPEvent}
    n_roots::Int
    n_branches::Int
    n_inline::Int
    n_terminal::Int
    n_lineages::Int
    max_slots::Int
    tip_labels::Vector{String}
end

function MGPTree(
    t0::Float64,
    tf::Float64,
    events::Vector{MGPEvent},
    n_roots::Int,
    n_branches::Int,
    n_inline::Int,
    n_terminal::Int,
    n_lineages::Int,
    max_slots::Int,
)
    return MGPTree(
        t0, tf, events, n_roots, n_branches, n_inline, n_terminal, n_lineages, max_slots,
        String["tip_$i" for i in 1:n_terminal],
    )
end

mutable struct _MGPRawNode
    id::Int
    time::Float64
    parent::Int
    children::Vector{Int}
    is_sample::Bool
    is_root::Bool
    deme_hint::Int
    lineage::Int
end

@inline _mgp_logfactorial(n::Int) = Distributions.loggamma(n + 1.0)
@inline _mgp_logbinomial(n::Int, k::Int) = Distributions.loggamma(n + 1.0) - Distributions.loggamma(k + 1.0) - Distributions.loggamma(n - k + 1.0)

function _mgp_scan_length(s::AbstractString)::Float64
    m = match(r"^(?:\[.*?\])?([^\[\]]+?)(?:\[.*?\])?$", strip(s))
    isnothing(m) && return 0.0
    val = parse(Float64, strip(m.captures[1]))
    val >= 0.0 || throw(ArgumentError("Negative branch length detected: $val"))
    return val
end

function _mgp_scan_branch!(nodes::Vector{_MGPRawNode}, input::AbstractString, parent_id::Int, bl::Float64,
                           deme_map::Dict{String, Int})
    is_sample = false
    deme_hint = 0
    mt = match(r"\[&&PhyloPOMP[^\]]*type=(\w+)[^\]]*\]"i, input)
    if !isnothing(mt)
        if lowercase(mt.captures[1]) == "sample"
            is_sample = true
        end
    end
    md = match(r"\[&&PhyloPOMP[^\]]*deme=(\w+)[^\]]*\]"i, input)
    if !isnothing(md)
        d_raw = lowercase(md.captures[1])
        if !isempty(deme_map)
            haskey(deme_map, d_raw) ||
                throw(ArgumentError("Unrecognized deme annotation '$(md.captures[1])' (expected one of $(sort(collect(keys(deme_map)))))"))
            deme_hint = deme_map[d_raw]
        end
    end
    qid = length(nodes) + 1
    t = nodes[parent_id].time + bl
    nd = _MGPRawNode(qid, t, parent_id, Int[], is_sample, false, deme_hint, 0)
    push!(nodes[parent_id].children, qid)
    push!(nodes, nd)
    return qid
end

"""
    parse_mgp_newick(input; t0=0.0, time=nothing, deme_names=String[]) -> MGPTree

Parse a plain or `PhyloPOMP`-extended Newick string (including multi-root forests
and zero-length inline sample branches `:0`) into an `MGPTree`.
"""
function parse_mgp_newick(input::AbstractString; t0::Real=0.0, time::Union{Nothing, Real}=nothing,
                          deme_names::Vector{String}=String[])
    s = strip(replace(String(input), '\n' => "", '\r' => ""))
    !isempty(s) && s[end] == ';' || throw(ArgumentError("Invalid Newick: must end with ';'"))
    deme_map = Dict{String, Int}(lowercase(nm) => i for (i, nm) in enumerate(deme_names))

    nodes = _MGPRawNode[]
    t0f = Float64(t0)
    p = 0
    open = false
    stack = 0
    sqstack = 0
    f = firstindex(s)
    b = e = lastindex(s)
    bl = 0.0

    while b >= f
        c = s[b]
        c != '[' || throw(ArgumentError("Unbalanced square brackets in Newick"))
        if c == ';'
            stack == 0 || throw(ArgumentError("Unbalanced parentheses in Newick"))
            if open
                _mgp_scan_branch!(nodes, s[(b+1):e], p, bl, deme_map)
            end
            p = length(nodes) + 1
            push!(nodes, _MGPRawNode(p, t0f, 0, Int[], false, true, 0, 0))
            e = b = prevind(s, b)
            open = true
            bl = 0.0
        elseif c == ')'
            open || throw(ArgumentError("Missing comma or semicolon in Newick"))
            _mgp_scan_branch!(nodes, s[(b+1):e], p, bl, deme_map)
            p = length(nodes)
            stack += 1
            e = b = prevind(s, b)
            open = true
            bl = 0.0
        elseif c == '('
            if open
                _mgp_scan_branch!(nodes, s[(b+1):e], p, bl, deme_map)
            end
            p = nodes[p].parent
            e = b = prevind(s, b)
            stack -= 1
            open = false
        elseif c == ','
            stack > 0 || throw(ArgumentError("Misplaced comma in Newick"))
            if open
                _mgp_scan_branch!(nodes, s[(b+1):e], p, bl, deme_map)
            end
            e = b = prevind(s, b)
            open = true
            bl = 0.0
        elseif c == ']'
            sqstack += 1
            while b > f && sqstack > 0
                b = prevind(s, b)
                if s[b] == ']'
                    sqstack += 1
                elseif s[b] == '['
                    sqstack -= 1
                end
            end
            sqstack == 0 || throw(ArgumentError("Unbalanced square brackets in Newick"))
            b = prevind(s, b)
        elseif c == ':'
            open || throw(ArgumentError("Misplaced colon in Newick"))
            bl = _mgp_scan_length(s[(b+1):e])
            e = b = prevind(s, b)
        else
            b = prevind(s, b)
        end
    end
    stack == 0 || throw(ArgumentError("Unbalanced parentheses in Newick"))
    if open
        _mgp_scan_branch!(nodes, s[f:e], p, bl, deme_map)
    end

    for nd in nodes
        if isempty(nd.children) && !nd.is_root
            nd.is_sample = true
        end
    end

    alive = trues(length(nodes))
    for nd in nodes
        alive[nd.id] || continue
        if nd.parent != 0
            par = nodes[nd.parent]
            if abs(nd.time - par.time) <= 1e-14
                # Collapse zero-length branches without creating multifurcations (>2 children)
                # and without merging a sample into an already-sampled parent or into a root.
                new_nch = length(par.children) - 1 + length(nd.children)
                deme_compat = (par.deme_hint == 0) || (nd.deme_hint == 0) || (nd.deme_hint == par.deme_hint)
                if (par.is_root && !nd.is_sample && length(nd.children) == 1) ||
                   (!par.is_root && !par.is_sample && !(nd.is_sample && new_nch > 1) &&
                    deme_compat && (new_nch <= 2))
                    for ch in nd.children
                        nodes[ch].parent = par.id
                    end
                    filter!(x -> x != nd.id, par.children)
                    append!(par.children, nd.children)
                    empty!(nd.children)
                    nd.parent = 0
                    alive[nd.id] = false
                    if nd.is_sample
                        par.is_sample = true
                        if nd.deme_hint > 0
                            par.deme_hint = nd.deme_hint
                        end
                    end
                end
            end
        end
    end

    # Splice out any remaining degree-1 non-sample interior nodes (e.g. migration annotations)
    for nd in nodes
        alive[nd.id] || continue
        if !nd.is_root && !nd.is_sample && length(nd.children) == 1 && nd.parent != 0
            par = nodes[nd.parent]
            ch = nd.children[1]
            nodes[ch].parent = par.id
            filter!(x -> x != nd.id, par.children)
            push!(par.children, ch)
            empty!(nd.children)
            nd.parent = 0
            alive[nd.id] = false
        end
    end

    kept = [nd for nd in nodes if alive[nd.id]]
    type_rank(nd::_MGPRawNode) = nd.is_root ? 0 : (nd.is_sample ? 2 : 1)

    id_to_idx = Dict{Int, Int}(nd.id => i for (i, nd) in enumerate(kept))
    depth = zeros(Int, length(kept))
    for (i, nd) in enumerate(kept)
        d = 0
        cur = nd
        while cur.parent != 0
            d += 1
            cur = kept[id_to_idx[cur.parent]]
        end
        depth[i] = d
    end

    order = sortperm(1:length(kept), by = i -> (kept[i].time, depth[i], type_rank(kept[i]), kept[i].id))
    sorted = kept[order]
    old_to_new = Dict{Int, Int}(nd.id => new_i for (new_i, nd) in enumerate(sorted))

    for (i, nd) in enumerate(sorted)
        nd.id = i
        nd.parent = nd.parent == 0 ? 0 : old_to_new[nd.parent]
        nd.children = [old_to_new[ch] for ch in nd.children]
        nd.lineage = i
    end

    max_t = maximum(nd.time for nd in sorted)
    tf = isnothing(time) ? max_t : max(Float64(time), max_t)

    n_ev = length(sorted)
    events = Vector{MGPEvent}(undef, n_ev)
    n_roots = 0
    n_branches = 0
    n_inline = 0
    n_terminal = 0

    active = Int[]
    slot_of_lin = zeros(Int, n_ev)
    free_slots = Int[]
    max_slots = 0
    for i in 1:n_ev
        nd = sorted[i]
        tbeg = nd.time
        tend = (i < n_ev) ? sorted[i + 1].time : tf
        parlin = nd.lineage
        chillins = [sorted[ch].lineage for ch in nd.children]

        ev_type = if nd.is_root
            n_roots += 1
            MGP_ROOT
        elseif nd.is_sample
            if isempty(chillins)
                n_terminal += 1
                MGP_TERMINAL_SAMPLE
            elseif length(chillins) == 1
                n_inline += 1
                MGP_INLINE_SAMPLE
            else
                throw(ArgumentError("Unsupported inline sample node with $(length(chillins)) children at t=$tbeg"))
            end
        else
            length(chillins) == 2 || throw(ArgumentError(
                "Unsupported non-binary branch node with $(length(chillins)) children at t=$tbeg (polytomies are not supported)"))
            n_branches += 1
            MGP_BRANCH
        end

        par_slot = ev_type == MGP_ROOT ? 0 : slot_of_lin[parlin]
        # Allocate slots for children BEFORE returning par_slot so par_slot is never overwritten in-place
        child_slots = Vector{Int}(undef, length(chillins))
        for (ci, ch) in enumerate(chillins)
            sl = if isempty(free_slots)
                max_slots += 1
                max_slots
            else
                pop!(free_slots)
            end
            slot_of_lin[ch] = sl
            child_slots[ci] = sl
        end

        if ev_type != MGP_ROOT
            filter!(x -> x != parlin, active)
            par_slot > 0 && push!(free_slots, par_slot)
        end
        append!(active, chillins)
        sort!(active, by = lid -> slot_of_lin[lid])
        alllins = copy(active)
        active_slots = Int[slot_of_lin[lid] for lid in alllins]

        events[i] = MGPEvent(ev_type, i, tbeg, tend, parlin, chillins, alllins,
                             par_slot, child_slots, active_slots, nd.deme_hint)
    end

    return MGPTree(t0f, tf, events, n_roots, n_branches, n_inline, n_terminal, n_ev, max(1, max_slots))
end

"""
    mgp_tree_from_arrays(parent, children, node_times;
                         t0=0.0, tf=nothing, root_stem=true,
                         tip_demes=nothing, n_tips=0,
                         sa_tol=1e-10, strict_bounds=false) -> MGPTree

Build a forward-in-time [`MGPTree`](@ref) directly from indexed tree arrays
(`parent`, `children`, `node_times`) without constructing or parsing a Newick string.

- `tip_demes`: optional `AbstractVector{Int}` indexed by node id (`1:n_tips`), where `0`
  indicates an unobserved deme and `1..m` indicates an observed deme index.
- `sa_tol`: branch-length tolerance for collapsing zero-length sampled-ancestor tips
  into `MGP_INLINE_SAMPLE` events (default `1e-10`).
- `strict_bounds`: if `true`, throw `ArgumentError` if `tf` is earlier than the latest
  event time instead of silently extending `tf`.
"""
function mgp_tree_from_arrays(
    parent::AbstractVector{Int},
    children::AbstractVector{<:AbstractVector{Int}},
    node_times::AbstractVector{<:Real};
    t0::Real=0.0,
    tf::Union{Nothing, Real}=nothing,
    root_stem::Bool=true,
    tip_demes::Union{Nothing, AbstractVector{Int}}=nothing,
    n_tips::Int=0,
    sa_tol::Float64=1e-10,
    strict_bounds::Bool=false,
)::MGPTree
    n_in = length(node_times)
    n_in > 0 || throw(ArgumentError("Empty tree arrays"))
    length(parent) == n_in || throw(DimensionMismatch("length(parent)=$(length(parent)) != length(node_times)=$n_in"))
    length(children) == n_in || throw(DimensionMismatch("length(children)=$(length(children)) != length(node_times)=$n_in"))

    root_ids = Int[]
    @inbounds for i in 1:n_in
        if parent[i] == 0 && (!isempty(children[i]) || n_in == 1)
            push!(root_ids, i)
        end
    end
    if isempty(root_ids)
        @inbounds for i in 1:n_in
            parent[i] == 0 && push!(root_ids, i)
        end
    end
    isempty(root_ids) && throw(ArgumentError("Could not identify root node in tree arrays"))

    # Descend past any degree-1 root chain so root times reflect first branching or tip
    @inbounds for ri in eachindex(root_ids)
        r = root_ids[ri]
        while length(children[r]) == 1
            r = children[r][1]
        end
        root_ids[ri] = r
    end

    t0f = Float64(t0)
    min_root_t = Inf
    @inbounds for r in root_ids
        tr = Float64(node_times[r])
        if tr < min_root_t
            min_root_t = tr
        end
    end
    if root_stem && min_root_t < t0f - 1e-12
        throw(ArgumentError("Earliest root time $min_root_t is earlier than t0=$t0f"))
    end
    t0_eff = root_stem ? t0f : min_root_t

    n_tips_eff = n_tips > 0 ? n_tips : (isnothing(tip_demes) ? 0 : length(tip_demes))

    # Build raw node graph matching parse_mgp_newick semantics (synthetic MGP_ROOT per root)
    nodes = _MGPRawNode[]
    sizehint!(nodes, n_in + length(root_ids))

    function add_subtree!(u::Int, raw_par::Int, par_time::Float64)
        chs = children[u]
        while length(chs) == 1
            u = chs[1]
            chs = children[u]
        end
        tu = Float64(node_times[u])
        if tu < par_time - 1e-9
            throw(ArgumentError("Negative branch length detected at node $u: time=$tu < parent time=$par_time"))
        end
        tu_clamped = tu < par_time ? par_time : tu
        is_leaf = isempty(chs)
        dh = 0
        if is_leaf && !isnothing(tip_demes) && 1 <= u <= n_tips_eff && u <= length(tip_demes)
            dh = tip_demes[u]
        end
        qid = length(nodes) + 1
        nd = _MGPRawNode(qid, tu_clamped, raw_par, Int[], is_leaf, false, dh, 0)
        push!(nodes[raw_par].children, qid)
        push!(nodes, nd)
        if !is_leaf
            for c in chs
                add_subtree!(c, qid, tu_clamped)
            end
        end
        return qid
    end

    for r in root_ids
        rid = length(nodes) + 1
        push!(nodes, _MGPRawNode(rid, t0_eff, 0, Int[], false, true, 0, 0))
        add_subtree!(r, rid, t0_eff)
    end

    # Collapse zero-length branches (including zero-length sampled-ancestor tips -> MGP_INLINE_SAMPLE)
    alive = trues(length(nodes))
    for nd in nodes
        alive[nd.id] || continue
        if nd.parent != 0
            par = nodes[nd.parent]
            if abs(nd.time - par.time) <= sa_tol
                new_nch = length(par.children) - 1 + length(nd.children)
                deme_compat = (par.deme_hint == 0) || (nd.deme_hint == 0) || (nd.deme_hint == par.deme_hint)
                if (par.is_root && !nd.is_sample && length(nd.children) == 1) ||
                   (!par.is_root && !par.is_sample && !(nd.is_sample && new_nch > 1) &&
                    deme_compat && (new_nch <= 2))
                    for ch in nd.children
                        nodes[ch].parent = par.id
                    end
                    filter!(x -> x != nd.id, par.children)
                    append!(par.children, nd.children)
                    empty!(nd.children)
                    nd.parent = 0
                    alive[nd.id] = false
                    if nd.is_sample
                        par.is_sample = true
                        if nd.deme_hint > 0
                            par.deme_hint = nd.deme_hint
                        end
                    end
                end
            end
        end
    end

    # Splice out any remaining degree-1 non-sample interior nodes
    for nd in nodes
        alive[nd.id] || continue
        if !nd.is_root && !nd.is_sample && length(nd.children) == 1 && nd.parent != 0
            par = nodes[nd.parent]
            ch = nd.children[1]
            nodes[ch].parent = par.id
            filter!(x -> x != nd.id, par.children)
            push!(par.children, ch)
            empty!(nd.children)
            nd.parent = 0
            alive[nd.id] = false
        end
    end

    kept = _MGPRawNode[nd for nd in nodes if alive[nd.id]]
    n_ev = length(kept)
    id_to_idx = zeros(Int, length(nodes))
    @inbounds for i in 1:n_ev
        id_to_idx[kept[i].id] = i
    end

    # Compute depths via memoized parent traversal (O(n) instead of O(n*depth))
    depth = fill(-1, n_ev)
    @inbounds for i in 1:n_ev
        if depth[i] == -1
            cur = i
            chain_len = 0
            while cur > 0 && depth[cur] == -1
                p_id = kept[cur].parent
                cur = p_id == 0 ? 0 : id_to_idx[p_id]
                chain_len += 1
            end
            base_d = cur == 0 ? -1 : depth[cur]
            cur2 = i
            d_val = base_d + chain_len
            while cur2 > 0 && depth[cur2] == -1
                depth[cur2] = d_val
                d_val -= 1
                p_id = kept[cur2].parent
                cur2 = p_id == 0 ? 0 : id_to_idx[p_id]
            end
        end
    end

    @inline type_rank(nd::_MGPRawNode) = nd.is_root ? 0 : (nd.is_sample ? 2 : 1)
    order = sortperm(1:n_ev, by = i -> (kept[i].time, depth[i], type_rank(kept[i]), kept[i].id))
    sorted = Vector{_MGPRawNode}(undef, n_ev)
    old_to_new = zeros(Int, length(nodes))
    @inbounds for i in 1:n_ev
        nd = kept[order[i]]
        sorted[i] = nd
        old_to_new[nd.id] = i
    end

    max_t = -Inf
    @inbounds for i in 1:n_ev
        nd = sorted[i]
        nd.id = i
        nd.parent = nd.parent == 0 ? 0 : old_to_new[nd.parent]
        for ci in eachindex(nd.children)
            nd.children[ci] = old_to_new[nd.children[ci]]
        end
        nd.lineage = i
        if nd.time > max_t
            max_t = nd.time
        end
    end

    tf_val = if isnothing(tf)
        max_t
    else
        tff = Float64(tf)
        if strict_bounds && tff < max_t - 1e-12
            throw(ArgumentError("Fixed observation horizon tf=$tff is earlier than latest genealogy event $max_t"))
        end
        max(tff, max_t)
    end

    events = Vector{MGPEvent}(undef, n_ev)
    n_roots = 0
    n_branches = 0
    n_inline = 0
    n_terminal = 0

    active = Int[]
    sizehint!(active, n_ev)
    slot_of_lin = zeros(Int, n_ev)
    free_slots = Int[]
    max_slots = 0

    @inbounds for i in 1:n_ev
        nd = sorted[i]
        tbeg = nd.time
        tend = (i < n_ev) ? sorted[i + 1].time : tf_val
        parlin = nd.lineage
        chillins = Int[sorted[ch].lineage for ch in nd.children]

        ev_type = if nd.is_root
            n_roots += 1
            MGP_ROOT
        elseif nd.is_sample
            if isempty(chillins)
                n_terminal += 1
                MGP_TERMINAL_SAMPLE
            elseif length(chillins) == 1
                n_inline += 1
                MGP_INLINE_SAMPLE
            else
                throw(ArgumentError("Unsupported inline sample node with $(length(chillins)) children at t=$tbeg"))
            end
        else
            length(chillins) == 2 || throw(ArgumentError(
                "Unsupported non-binary branch node with $(length(chillins)) children at t=$tbeg (polytomies are not supported)"))
            n_branches += 1
            MGP_BRANCH
        end

        par_slot = ev_type == MGP_ROOT ? 0 : slot_of_lin[parlin]
        child_slots = Vector{Int}(undef, length(chillins))
        for ci in eachindex(chillins)
            ch = chillins[ci]
            sl = if isempty(free_slots)
                max_slots += 1
                max_slots
            else
                pop!(free_slots)
            end
            slot_of_lin[ch] = sl
            child_slots[ci] = sl
        end

        if ev_type != MGP_ROOT
            filter!(x -> x != parlin, active)
            par_slot > 0 && push!(free_slots, par_slot)
        end
        append!(active, chillins)
        sort!(active, by = lid -> slot_of_lin[lid])
        alllins = copy(active)
        active_slots = Vector{Int}(undef, length(alllins))
        for ai in eachindex(alllins)
            active_slots[ai] = slot_of_lin[alllins[ai]]
        end

        events[i] = MGPEvent(ev_type, i, tbeg, tend, parlin, chillins, alllins,
                             par_slot, child_slots, active_slots, nd.deme_hint)
    end

    return MGPTree(t0_eff, tf_val, events, n_roots, n_branches, n_inline, n_terminal, n_ev, max(1, max_slots))
end

"""
    mgp_tree(tree::PhyloTree; t0=0.0, tf=nothing, root_stem=true,
             use_tip_states=false, deme_names=String[]) -> MGPTree

Convert a native `Phylodynamics.PhyloTree` (e.g., from `ReMASTERStepper`,
`ForwardSSAStepper`, `CoalescentStepper`, or `read_newick`) into an `MGPTree`.

Pass `use_tip_states = true` (or a non-empty `deme_names` vector) to propagate
`tree.tip_state` into `MGPEvent.deme_hint` so the particle filter conditions
terminal samples on their observed demes.
"""
function mgp_tree(tree::PhyloTree; t0::Real=0.0, tf::Union{Nothing, Real}=nothing,
                  root_stem::Bool=true, use_tip_states::Bool=false,
                  deme_names::AbstractVector{<:AbstractString}=String[],
                  sa_tol::Float64=1e-10, strict_bounds::Bool=false)
    n_nodes = length(tree.node_time)
    n_tips = length(tree.tip_label)
    parent = zeros(Int, n_nodes)
    children = [Int[] for _ in 1:n_nodes]
    for row in axes(tree.edge, 1)
        p = tree.edge[row, 1]
        c = tree.edge[row, 2]
        push!(children[p], c)
        parent[c] = p
    end
    emit_demes = use_tip_states || !isempty(deme_names)
    tdemes = if emit_demes && !isempty(tree.tip_state)
        max_allowed = !isempty(deme_names) ? length(deme_names) : maximum(tree.tip_state)
        Int[(1 <= u <= length(tree.tip_state) && 1 <= tree.tip_state[u] <= max_allowed) ? Int(tree.tip_state[u]) : 0 for u in 1:n_tips]
    else
        nothing
    end
    return mgp_tree_from_arrays(
        parent, children, tree.node_time;
        t0 = t0, tf = tf, root_stem = root_stem,
        tip_demes = tdemes, n_tips = n_tips,
        sa_tol = sa_tol, strict_bounds = strict_bounds
    )
end

"""
    lbdp_exact(tree::MGPTree; λ, μ, ψ, χ, n0=nothing) -> (ll, nhat)

Exact analytical log-likelihood of genealogy `tree` under the linear birth-death
process (birth `λ`, death `μ`, non-destructive sampling `ψ`, destructive sampling `χ`,
initial count `n0`). Returns `(loglik, n0_mle)`.
"""
function lbdp_exact(tree::MGPTree; λ::Real, μ::Real, ψ::Real, χ::Real, n0::Union{Nothing, Int}=nothing)
    λf, μf, ψf, χf = Float64(λ), Float64(μ), Float64(ψ), Float64(χ)
    t0 = tree.t0
    tf = tree.tf

    tbr = Float64[]
    ttp = Float64[]
    nrt = 0
    nin = 0
    for ev in tree.events
        if ev.type == MGP_ROOT
            nrt += 1
        elseif ev.type == MGP_BRANCH
            push!(tbr, ev.tbeg)
        elseif ev.type == MGP_TERMINAL_SAMPLE
            push!(ttp, ev.tbeg)
        elseif ev.type == MGP_INLINE_SAMPLE
            nin += 1
        end
    end
    length(ttp) == length(tbr) + nrt || error("Genealogy inconsistency: tips=$(length(ttp)), branches=$(length(tbr)), roots=$nrt")

    a = λf - μf + ψf + χf
    b = λf - μf - ψf - χf
    d = sqrt(b * b + 4.0 * λf * (ψf + χf))

    G(t) = begin
        ω = 0.5 * d * (t - tf)
        C = d * cosh(ω)
        S = sinh(ω)
        (C + a * S) / (C + b * S)
    end
    H(t) = begin
        ω = 0.5 * d * (t - tf)
        g = cosh(ω) + (b / d) * sinh(ω)
        1.0 / (g * g)
    end

    nhat = floor(Int, nrt / (1.0 - G(t0)))
    n0_use = isnothing(n0) ? nhat : Int(n0)
    n0_use >= nrt || return (-Inf, nhat)

    ll = _mgp_logbinomial(n0_use, nrt) +
         _mgp_logfactorial(nrt) +
         (n0_use - nrt) * log(G(t0)) +
         nrt * log(H(t0)) +
         (nin > 0 ? nin * log(ψf) : 0.0) +
         sum(t -> log(2.0 * λf * H(t)), tbr; init=0.0) +
         sum(t -> log((ψf * G(t) + χf) / H(t)), ttp; init=0.0)

    return (ll, nhat)
end

"""
    lbdp_exact_loglik(tree::MGPTree; λ, μ, ψ, χ, n0::Int) -> Float64

Zero-allocation exact analytical log-likelihood of `tree` under the linear
birth-death-sampling MGP with an **explicit** integer initial population size `n0`.
Prefer this over `lbdp_exact(...; n0=nothing)` in Bayesian inference so `n0` is never
silently profiled to its plug-in MLE.
"""
function lbdp_exact_loglik(tree::MGPTree; λ::Real, μ::Real, ψ::Real, χ::Real, n0::Int)::Float64
    λf, μf, ψf, χf = Float64(λ), Float64(μ), Float64(ψ), Float64(χ)
    (λf > 0.0 && μf >= 0.0 && ψf >= 0.0 && χf >= 0.0 && (ψf + χf) > 0.0 && n0 >= 1) || return -Inf
    t0 = tree.t0
    tf = tree.tf
    tf >= t0 || return -Inf

    a = λf - μf + ψf + χf
    b = λf - μf - ψf - χf
    d = sqrt(b * b + 4.0 * λf * (ψf + χf))
    d > 0.0 || return -Inf

    @inline function _GH(t::Float64)
        ω = 0.5 * d * (t - tf)
        ch = cosh(ω)
        sh = sinh(ω)
        C = d * ch
        G = (C + a * sh) / (C + b * sh)
        g = ch + (b / d) * sh
        H = 1.0 / (g * g)
        return G, H
    end

    nrt = 0
    nbr = 0
    ntp = 0
    nin = 0
    sum_br = 0.0
    sum_tp = 0.0
    log2λ = log(2.0 * λf)

    @inbounds for ev in tree.events
        et = ev.type
        if et == MGP_ROOT
            nrt += 1
        elseif et == MGP_BRANCH
            nbr += 1
            _, Ht = _GH(ev.tbeg)
            (Ht > 0.0 && isfinite(Ht)) || return -Inf
            sum_br += log2λ + log(Ht)
        elseif et == MGP_TERMINAL_SAMPLE
            ntp += 1
            Gt, Ht = _GH(ev.tbeg)
            num = ψf * Gt + χf
            (num > 0.0 && Ht > 0.0 && isfinite(num) && isfinite(Ht)) || return -Inf
            sum_tp += log(num / Ht)
        elseif et == MGP_INLINE_SAMPLE
            nin += 1
        end
    end
    ntp == nbr + nrt || return -Inf
    n0 >= nrt || return -Inf
    if nin > 0 && ψf <= 0.0
        return -Inf
    end

    G0, H0 = _GH(t0)
    (H0 > 0.0 && isfinite(H0)) || return -Inf
    if n0 > nrt && (G0 <= 0.0 || !isfinite(G0))
        return -Inf
    end

    ll = _mgp_logbinomial(n0, nrt) +
         _mgp_logfactorial(nrt) +
         (n0 > nrt ? (n0 - nrt) * log(G0) : 0.0) +
         nrt * log(H0) +
         (nin > 0 ? nin * log(ψf) : 0.0) +
         sum_br +
         sum_tp
    return isfinite(ll) ? ll : -Inf
end

"""
    RhoSamplePulse(time, rho; destructive=false)

Contemporaneous mass-sampling pulse at time `time` where each infected individual in
deme `k` is independently sampled with probability `rho[k] ∈ [0, 1]`. Set
`destructive = true` if sampled individuals are removed from the infectious compartment.
"""
struct RhoSamplePulse
    time::Float64
    rho::Vector{Float64}
    destructive::Bool
end

function RhoSamplePulse(time::Real, rho::Real; destructive::Bool=false)
    r = Float64(rho)
    0.0 <= r <= 1.0 || throw(ArgumentError("rho must lie in [0, 1], got $r"))
    return RhoSamplePulse(Float64(time), [r], destructive)
end

function RhoSamplePulse(time::Real, rho::AbstractVector{<:Real}; destructive::Bool=false)
    rv = Float64.(rho)
    all(r -> 0.0 <= r <= 1.0, rv) || throw(ArgumentError("all rho entries must lie in [0, 1]"))
    return RhoSamplePulse(Float64(time), rv, destructive)
end

"""
    inject_epoch_events(tree::MGPTree, times::AbstractVector{<:Real}; tol=1e-10) -> MGPTree

Return a new [`MGPTree`](@ref) with `MGP_EPOCH` change-point events inserted at every
time `t ∈ times` strictly inside `(tree.t0, tree.tf)` that is not already an event
boundary. Preserves exact active lineage sets and compact slot assignments across splits.
"""
function inject_epoch_events(tree::MGPTree, times::AbstractVector{<:Real}; tol::Float64=1e-10)
    pts = sort!(unique(Float64[Float64(t) for t in times if tree.t0 + tol < Float64(t) < tree.tf - tol]))
    isempty(pts) && return tree

    new_events = MGPEvent[]
    sizehint!(new_events, length(tree.events) + length(pts))
    p_idx = 1
    n_pts = length(pts)
    next_node_id = 0

    for ev in tree.events
        t_cur = ev.tbeg
        t_end = ev.tend
        # Skip any points <= t_cur + tol (already landed on an earlier or current event boundary)
        while p_idx <= n_pts && pts[p_idx] <= t_cur + tol
            p_idx += 1
        end
        # Check if any change-points fall strictly inside (t_cur, t_end)
        if p_idx <= n_pts && pts[p_idx] < t_end - tol
            t_first = pts[p_idx]
            next_node_id += 1
            push!(new_events, MGPEvent(
                ev.type, next_node_id, t_cur, t_first,
                ev.parlin, ev.chillins, ev.alllins,
                ev.par_slot, ev.child_slots, ev.active_slots, ev.deme_hint,
            ))
            t_seg = t_first
            p_idx += 1
            while p_idx <= n_pts && pts[p_idx] < t_end - tol
                t_nxt = pts[p_idx]
                next_node_id += 1
                push!(new_events, MGPEvent(
                    MGP_EPOCH, next_node_id, t_seg, t_nxt,
                    0, Int[], ev.alllins, 0, Int[], ev.active_slots, 0,
                ))
                t_seg = t_nxt
                p_idx += 1
            end
            next_node_id += 1
            push!(new_events, MGPEvent(
                MGP_EPOCH, next_node_id, t_seg, t_end,
                0, Int[], ev.alllins, 0, Int[], ev.active_slots, 0,
            ))
        else
            next_node_id += 1
            push!(new_events, MGPEvent(
                ev.type, next_node_id, t_cur, t_end,
                ev.parlin, ev.chillins, ev.alllins,
                ev.par_slot, ev.child_slots, ev.active_slots, ev.deme_hint,
            ))
        end
    end

    return MGPTree(
        tree.t0, tree.tf, new_events,
        tree.n_roots, tree.n_branches, tree.n_inline, tree.n_terminal,
        tree.n_lineages, tree.max_slots, copy(tree.tip_labels),
    )
end

"""
    shift_tree_t0(tree::MGPTree, new_t0::Real) -> MGPTree

Return a copy of `tree` with origin time shifted to `new_t0` (updating all `MGP_ROOT`
events anchored at `tree.t0` while keeping all non-root event times fixed). Requires
`new_t0 <= earliest non-root event time`.
"""
function shift_tree_t0(tree::MGPTree, new_t0::Real)
    t0_new = Float64(new_t0)
    non_root_min = Inf
    for ev in tree.events
        if ev.type != MGP_ROOT && ev.tbeg < non_root_min
            non_root_min = ev.tbeg
        end
    end
    t0_new <= non_root_min + 1e-12 ||
        throw(ArgumentError("new_t0 ($t0_new) cannot exceed earliest non-root event time ($non_root_min)"))
    n_ev = length(tree.events)
    new_evs = Vector{MGPEvent}(undef, n_ev)
    for i in 1:n_ev
        ev = tree.events[i]
        is_orig_root = (ev.type == MGP_ROOT && abs(ev.tbeg - tree.t0) <= 1e-12)
        tb = is_orig_root ? t0_new : ev.tbeg
        next_is_orig_root = (i < n_ev) && (tree.events[i + 1].type == MGP_ROOT && abs(tree.events[i + 1].tbeg - tree.t0) <= 1e-12)
        te = next_is_orig_root ? t0_new : ev.tend
        new_evs[i] = MGPEvent(
            ev.type, ev.node_id, tb, te,
            ev.parlin, ev.chillins, ev.alllins,
            ev.par_slot, ev.child_slots, ev.active_slots, ev.deme_hint,
        )
    end
    return MGPTree(
        t0_new, tree.tf, new_evs,
        tree.n_roots, tree.n_branches, tree.n_inline, tree.n_terminal,
        tree.n_lineages, tree.max_slots, copy(tree.tip_labels),
    )
end

"""
    PhyloTree(mgp::MGPTree; default_state::Int = 1) -> PhyloTree

Convert a single-root [`MGPTree`](@ref) back into an APE-indexed [`PhyloTree`](@ref)
(tips `1:nt`, root `nt + 1`, internal nodes `(nt + 2):(nt + ninternal)`), preserving
forward calendar times `node_time`, tip deme hints (`tip_state`), and `tip_labels`.
Zero-length inline sampled ancestors (`MGP_INLINE_SAMPLE`) are represented as
zero-length tips attached to their parent branching node.
"""
function PhyloTree(mgp::MGPTree; default_state::Int = 1)
    mgp.n_roots == 1 || throw(ArgumentError("PhyloTree(::MGPTree) requires a single-root genealogy (got n_roots = $(mgp.n_roots))"))
    # Map each emitted lineage ID to the APE node index of its parent event
    term_evs = Int[]
    inline_evs = Int[]
    branch_evs = Int[]
    root_lin = 0
    for (i, ev) in enumerate(mgp.events)
        if ev.type == MGP_ROOT
            if !isempty(ev.chillins)
                root_lin = ev.chillins[1]
            end
        elseif ev.type == MGP_BRANCH
            push!(branch_evs, i)
        elseif ev.type == MGP_TERMINAL_SAMPLE
            push!(term_evs, i)
        elseif ev.type == MGP_INLINE_SAMPLE
            push!(inline_evs, i)
        end
    end
    nt = length(term_evs) + length(inline_evs)
    ni = length(branch_evs) + length(inline_evs)
    nt >= 1 || throw(ArgumentError("MGPTree has no sampled tips"))

    # Identify which event consumes `root_lin` so it gets APE root index `nt + 1`
    root_ev_idx = 0
    for i in branch_evs
        if mgp.events[i].parlin == root_lin
            root_ev_idx = i
            break
        end
    end
    if root_ev_idx == 0
        for i in inline_evs
            if mgp.events[i].parlin == root_lin
                root_ev_idx = i
                break
            end
        end
    end

    # Assign APE node IDs: tips 1:nt, root nt+1, remaining internals (nt+2):(nt+ni)
    ev_to_tip = Dict{Int, Int}()
    ev_to_int = Dict{Int, Int}()
    tip_lbls = Vector{String}(undef, nt)
    tip_st = Vector{Int}(undef, nt)
    ntot = nt + ni
    ntimes = Vector{Float64}(undef, ntot)

    tip_k = 0
    for (j, ei) in enumerate(term_evs)
        tip_k += 1
        ev = mgp.events[ei]
        ev_to_tip[ei] = tip_k
        tip_lbls[tip_k] = j <= length(mgp.tip_labels) ? mgp.tip_labels[j] : "tip_$tip_k"
        tip_st[tip_k] = ev.deme_hint > 0 ? ev.deme_hint : default_state
        ntimes[tip_k] = ev.tbeg
    end
    for (j, ei) in enumerate(inline_evs)
        tip_k += 1
        ev = mgp.events[ei]
        ev_to_tip[ei] = tip_k
        tip_lbls[tip_k] = "sa_$j"
        tip_st[tip_k] = ev.deme_hint > 0 ? ev.deme_hint : default_state
        ntimes[tip_k] = ev.tbeg
    end

    if ni == 0
        # Degenerate 1-tip tree
        return PhyloTree(zeros(Int, 0, 2), Float64[], tip_lbls, tip_st; node_time = ntimes, nnode = 0)
    end

    next_int = nt + 1
    if root_ev_idx > 0
        ev_to_int[root_ev_idx] = next_int
        ntimes[next_int] = mgp.events[root_ev_idx].tbeg
        next_int += 1
    end
    for ei in branch_evs
        haskey(ev_to_int, ei) && continue
        ev_to_int[ei] = next_int
        ntimes[next_int] = mgp.events[ei].tbeg
        next_int += 1
    end
    for ei in inline_evs
        haskey(ev_to_int, ei) && continue
        ev_to_int[ei] = next_int
        ntimes[next_int] = mgp.events[ei].tbeg
        next_int += 1
    end

    # Track producer APE node for each active lineage ID
    lin_parent = Dict{Int, Int}()
    edges_p = Int[]
    edges_c = Int[]
    elens = Float64[]
    sizehint!(edges_p, ntot - 1)
    sizehint!(edges_c, ntot - 1)
    sizehint!(elens, ntot - 1)

    for (ei, ev) in enumerate(mgp.events)
        if ev.type == MGP_BRANCH
            u = ev_to_int[ei]
            p = get(lin_parent, ev.parlin, 0)
            if p > 0
                push!(edges_p, p)
                push!(edges_c, u)
                push!(elens, max(0.0, ntimes[u] - ntimes[p]))
            end
            for ch in ev.chillins
                lin_parent[ch] = u
            end
        elseif ev.type == MGP_INLINE_SAMPLE
            u = ev_to_int[ei]
            p = get(lin_parent, ev.parlin, 0)
            if p > 0
                push!(edges_p, p)
                push!(edges_c, u)
                push!(elens, max(0.0, ntimes[u] - ntimes[p]))
            end
            # Attach zero-length sampled-ancestor tip
            t_id = ev_to_tip[ei]
            push!(edges_p, u)
            push!(edges_c, t_id)
            push!(elens, 0.0)
            for ch in ev.chillins
                lin_parent[ch] = u
            end
        elseif ev.type == MGP_TERMINAL_SAMPLE
            t_id = ev_to_tip[ei]
            p = get(lin_parent, ev.parlin, 0)
            if p > 0
                push!(edges_p, p)
                push!(edges_c, t_id)
                push!(elens, max(0.0, ntimes[t_id] - ntimes[p]))
            end
        end
    end

    ne = length(edges_p)
    edge = Matrix{Int}(undef, ne, 2)
    @inbounds for e in 1:ne
        edge[e, 1] = edges_p[e]
        edge[e, 2] = edges_c[e]
    end
    return PhyloTree(edge, elens, tip_lbls, tip_st; node_time = ntimes, nnode = ni)
end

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
    MGPTree

Chronologically ordered event sequence representing a (possibly multi-root,
possibly sampled-ancestor) genealogy on `[t0, tf]`.
"""
struct MGPTree
    t0::Float64
    tf::Float64
    events::Vector{MGPEvent}
    n_roots::Int
    n_branches::Int
    n_inline::Int
    n_terminal::Int
    n_lineages::Int
    max_slots::Int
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
                if (par.is_root && !nd.is_sample && length(nd.children) == 1) ||
                   (!par.is_root && !par.is_sample && !(nd.is_sample && new_nch > 1) &&
                    nd.deme_hint == par.deme_hint && (new_nch <= 2))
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
        sort!(active)
        alllins = copy(active)
        active_slots = Int[slot_of_lin[lid] for lid in alllins]

        events[i] = MGPEvent(ev_type, i, tbeg, tend, parlin, chillins, alllins,
                             par_slot, child_slots, active_slots, nd.deme_hint)
    end

    return MGPTree(t0f, tf, events, n_roots, n_branches, n_inline, n_terminal, n_ev, max(1, max_slots))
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
                  deme_names::AbstractVector{<:AbstractString}=String[])
    n_nodes = length(tree.node_time)
    n_tips = length(tree.tip_label)
    children = [Int[] for _ in 1:n_nodes]
    has_parent = falses(n_nodes)
    for row in axes(tree.edge, 1)
        p = tree.edge[row, 1]
        c = tree.edge[row, 2]
        push!(children[p], c)
        has_parent[c] = true
    end
    root_ids = [i for i in 1:n_nodes if !has_parent[i] && (!isempty(children[i]) || n_nodes == 1)]
    if isempty(root_ids)
        root_ids = findall(!, has_parent)
    end
    isempty(root_ids) && throw(ArgumentError("Could not identify root in PhyloTree"))

    # Descend past any degree-1 root chain so root times reflect first branching or tip
    root_ids = [begin
        r = r0
        while length(children[r]) == 1
            r = children[r][1]
        end
        r
    end for r0 in root_ids]

    t0f = Float64(t0)
    min_root_t = minimum(Float64(tree.node_time[r]) for r in root_ids)
    if root_stem && min_root_t < t0f - 1e-12
        throw(ArgumentError("Earliest root time $min_root_t is earlier than t0=$t0f"))
    end
    t0_eff = root_stem ? t0f : min_root_t

    emit_demes = use_tip_states || !isempty(deme_names)
    dnames_str = if !isempty(deme_names)
        String.(deme_names)
    elseif emit_demes
        max_st = isempty(tree.tip_state) ? 0 : maximum(tree.tip_state)
        ["deme$k" for k in 1:max_st]
    else
        String[]
    end

    function build_sub(u::Int, par_time::Float64)
        chs = children[u]
        # Skip any degree-1 interior singleton nodes (e.g. migration events along a branch)
        while length(chs) == 1
            u = chs[1]
            chs = children[u]
        end
        bl = max(0.0, Float64(tree.node_time[u]) - par_time)
        if isempty(chs)
            if emit_demes && 1 <= u <= n_tips && u <= length(tree.tip_state)
                st = tree.tip_state[u]
                if 1 <= st <= length(dnames_str)
                    return "[&&PhyloPOMP type=sample deme=$(dnames_str[st])]:$(repr(bl))"
                end
            end
            return "[&&PhyloPOMP type=sample]:$(repr(bl))"
        else
            inner = join([build_sub(c, Float64(tree.node_time[u])) for c in chs], ",")
            return "($inner)[&&PhyloPOMP type=node]:$(repr(bl))"
        end
    end

    nwk = join([build_sub(r, t0_eff) * ";" for r in root_ids], "")
    tf_val = isnothing(tf) ? maximum(Float64.(tree.node_time)) : Float64(tf)
    return parse_mgp_newick(nwk; t0 = t0_eff, time = tf_val, deme_names = dnames_str)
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
        tree.n_lineages, tree.max_slots,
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
        tree.n_lineages, tree.max_slots,
    )
end

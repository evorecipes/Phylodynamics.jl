"""
    mgp_simulator.jl

General-purpose forward-in-time Markov Genealogy Process (MGP) simulation and
exact small-population master-equation oracle for any compiled `StochasticPhyloModel`:

1. `simulate_mgp_tree(model, u0, params, tspan; ...)` — exact Gillespie SSA forward
   simulator supporting arbitrary multi-deme models (`m >= 1`), non-destructive (`ψ`)
   and destructive (`χ`) serial sampling, piecewise-constant `SkylineSchedule`s, and
   contemporaneous `RhoSamplePulse`s. Returns both a `Phylodynamics.MGPTree` and a
   native APE-numbered `Phylodynamics.PhyloTree` (directly convertible via
   `PhyloInference.TimeTree(sim.tree)`).
2. `mgp_exact_loglik(model, tree, u0, params; ...)` — exact matrix-exponential
   master-equation MGP log-likelihood oracle for small-population time-homogeneous
   models (`m >= 1`), matching the exact King–Lin–Ionides combinatorial generator.
"""

# ---------------------------------------------------------------------------
# 1. General Forward-in-Time MGP Genealogy Simulator (`simulate_mgp_tree`)
# ---------------------------------------------------------------------------

"""
    simulate_mgp_tree(model::StochasticPhyloModel, u0, params, tspan;
                      skyline=nothing, rho_pulses=nothing,
                      min_tips=2, max_tips=typemax(Int),
                      require_single_root=true, include_tip_demes=false,
                      max_attempts=500, rng=Random.default_rng())

Simulate an exact forward-in-time Markov Genealogy Process (MGP) tree from any
compiled [`StochasticPhyloModel`](@ref) over `tspan = (t0, tf)` via Gillespie SSA.

Supports:
- Any number of infected demes (`m >= 1`), including same-deme and cross-deme
  transmission, migration/progression, removal, and demographic reactions.
- Both non-destructive serial sampling (`ψ`, producing sampled ancestors as zero-length
  tips when a sampled host has sampled descendants) and destructive serial sampling (`χ`,
  respecting `destruct_target_idx`).
- Piecewise-constant [`SkylineSchedule`](@ref) epochs and contemporaneous
  [`RhoSamplePulse`](@ref) sampling events.

Returns a `NamedTuple` with fields:
- `mgp::MGPTree`: forward-in-time event-ordered genealogy ready for [`run_rb_pf`](@ref).
- `tree::PhyloTree`: APE-numbered rooted binary tree with exact `node_time` and tip
  demes (convertible directly to `PhyloInference.TimeTree(sim.tree)`).
- `n_tips::Int`, `n_inline::Int`, `root_time::Float64`, `max_tip_time::Float64`,
  `final_state::Vector{Int}`.
"""
function simulate_mgp_tree(
    model::StochasticPhyloModel,
    u0,
    params=nothing,
    tspan::Tuple{<:Real, <:Real}=(0.0, 10.0);
    skyline::Union{Nothing, SkylineSchedule}=nothing,
    rho_pulses::Union{Nothing, Vector{RhoSamplePulse}}=nothing,
    min_tips::Int=2,
    max_tips::Int=typemax(Int),
    require_single_root::Bool=true,
    include_tip_demes::Bool=false,
    max_attempts::Int=500,
    rng::AbstractRNG=Random.default_rng(),
)
    t0 = Float64(tspan[1])
    tf = Float64(tspan[2])
    tf > t0 || throw(ArgumentError("tspan must satisfy tspan[2] > tspan[1], got $tspan"))

    u0_f = u0 isa Vector{Float64} ? u0 : (u0 isa AbstractVector ? Float64.(u0) : pack_state(model, u0))
    length(u0_f) == model.n_species ||
        throw(DimensionMismatch("length(u0)=$(length(u0_f)) != model.n_species=$(model.n_species)"))
    u0_int = Int[round(Int, v) for v in u0_f]

    pvec0 = if isnothing(params)
        isnothing(skyline) && throw(ArgumentError("Either `params` or `skyline` must be provided to simulate_mgp_tree"))
        skyline.epoch_params[1]
    elseif params isa Vector{Float64}
        params
    else
        pack_params(model, params)
    end

    n_sp = model.n_species
    m = model.n_demes
    inf_idx = model.infected_idx
    rxns = model.reactions
    n_rxns = length(rxns)
    ψ_idx = model.ψ_param_idx
    χ_idx = model.χ_param_idx
    dtgt = model.destruct_target_idx

    # Segment boundaries from skyline changes and rho pulses
    seg_pts = Float64[tf]
    if !isnothing(skyline)
        for tc in skyline.change_times
            (t0 + 1e-12 < tc < tf - 1e-12) && push!(seg_pts, Float64(tc))
        end
    end
    pulses_sorted = isnothing(rho_pulses) ? RhoSamplePulse[] : sort(rho_pulses; by = rp -> rp.time)
    for rp in pulses_sorted
        (t0 - 1e-9 <= rp.time <= tf + 1e-9) ||
            throw(ArgumentError("RhoSamplePulse time $(rp.time) lies outside tspan ($t0, $tf)"))
        (t0 + 1e-12 < rp.time < tf - 1e-12) && push!(seg_pts, Float64(rp.time))
    end
    sort!(seg_pts)
    unique!(seg_pts)

    X_int = Vector{Int}(undef, n_sp)
    X_f = Vector{Float64}(undef, n_sp)
    rates = Vector{Float64}(undef, n_rxns + 2 * m)

    for _ in 1:max_attempts
        copyto!(X_int, u0_int)
        for si in 1:n_sp
            X_f[si] = Float64(X_int[si])
        end

        parent_of = Int[]
        time_of = Float64[]
        deme_of = Int[]
        is_sample = Bool[]
        sizehint!(parent_of, 128)
        sizehint!(time_of, 128)
        sizehint!(deme_of, 128)
        sizehint!(is_sample, 128)

        function _add_node!(par::Int, tv::Float64, dm::Int, samp::Bool)::Int
            push!(parent_of, par)
            push!(time_of, tv)
            push!(deme_of, dm)
            push!(is_sample, samp)
            return length(parent_of)
        end

        hosts = [Int[] for _ in 1:m]
        for k in 1:m
            cnt = X_int[inf_idx[k]]
            sizehint!(hosts[k], max(16, cnt))
            for _ in 1:cnt
                push!(hosts[k], _add_node!(0, t0, k, false))
            end
        end

        t = t0
        p_cursor = 1
        n_pulses = length(pulses_sorted)

        # Apply any rho pulse landing right at t0
        while p_cursor <= n_pulses && pulses_sorted[p_cursor].time <= t0 + 1e-9
            rp = pulses_sorted[p_cursor]
            for k in 1:m
                ρk = length(rp.rho) == 1 ? rp.rho[1] : rp.rho[k]
                ρk > 0.0 || continue
                hk = hosts[k]
                for idx in length(hk):-1:1
                    if rand(rng) < ρk
                        sn = _add_node!(hk[idx], t0, k, true)
                        if rp.destructive
                            hk[idx] = hk[end]
                            pop!(hk)
                            X_int[inf_idx[k]] -= 1
                            X_f[inf_idx[k]] = Float64(X_int[inf_idx[k]])
                            if dtgt[k] > 0
                                X_int[dtgt[k]] += 1
                                X_f[dtgt[k]] = Float64(X_int[dtgt[k]])
                            end
                        else
                            hk[idx] = sn
                        end
                    end
                end
            end
            p_cursor += 1
        end

        for t_seg_end in seg_pts
            pvec = isnothing(skyline) ? pvec0 : skyline_params_at(skyline, t)
            while t < t_seg_end
                tot_inf = 0
                @inbounds for k in 1:m
                    tot_inf += X_int[inf_idx[k]]
                end
                tot_inf > 0 || (t = t_seg_end; break)

                rtot = 0.0
                @inbounds for r_i in 1:n_rxns
                    ar = eval_propensity(rxns[r_i], X_f, pvec, t)
                    ar = ar > 0.0 ? ar : 0.0
                    rates[r_i] = ar
                    rtot += ar
                end
                @inbounds for k in 1:m
                    nk = X_f[inf_idx[k]]
                    r_psi = (ψ_idx[k] > 0 && nk > 0.0) ? max(0.0, pvec[ψ_idx[k]] * nk) : 0.0
                    r_chi = (χ_idx[k] > 0 && nk > 0.0) ? max(0.0, pvec[χ_idx[k]] * nk) : 0.0
                    rates[n_rxns + 2 * k - 1] = r_psi
                    rates[n_rxns + 2 * k] = r_chi
                    rtot += r_psi + r_chi
                end

                rtot > 0.0 || (t = t_seg_end; break)
                dt = randexp(rng) / rtot
                if t + dt >= t_seg_end
                    t = t_seg_end
                    break
                end
                t += dt

                u = rand(rng) * rtot
                ev_code = length(rates)
                @inbounds for i in eachindex(rates)
                    ri = rates[i]
                    if ri > 0.0
                        if u <= ri
                            ev_code = i
                            break
                        end
                        u -= ri
                    end
                end

                if ev_code <= n_rxns
                    rx = rxns[ev_code]
                    @inbounds for (si, st) in rx.nz_stoich
                        X_int[si] += st
                        X_f[si] = Float64(X_int[si])
                    end
                    if rx.role == ROLE_TRANSMISSION
                        ks = rx.src_deme
                        kd = rx.dst_deme
                        hk = hosts[ks]
                        idx = rand(rng, 1:length(hk))
                        br = _add_node!(hk[idx], t, ks, false)
                        hk[idx] = br
                        push!(hosts[kd], br)
                    elseif rx.role == ROLE_MIGRATION
                        ks = rx.src_deme
                        kd = rx.dst_deme
                        hk = hosts[ks]
                        idx = rand(rng, 1:length(hk))
                        nd = hk[idx]
                        hk[idx] = hk[end]
                        pop!(hk)
                        push!(hosts[kd], nd)
                    elseif rx.role == ROLE_REMOVAL
                        ks = rx.src_deme
                        hk = hosts[ks]
                        idx = rand(rng, 1:length(hk))
                        hk[idx] = hk[end]
                        pop!(hk)
                    end
                else
                    off = ev_code - n_rxns
                    k = (off + 1) >>> 1
                    is_dest = iseven(off)
                    hk = hosts[k]
                    idx = rand(rng, 1:length(hk))
                    sn = _add_node!(hk[idx], t, k, true)
                    if is_dest
                        hk[idx] = hk[end]
                        pop!(hk)
                        X_int[inf_idx[k]] -= 1
                        X_f[inf_idx[k]] = Float64(X_int[inf_idx[k]])
                        if dtgt[k] > 0
                            X_int[dtgt[k]] += 1
                            X_f[dtgt[k]] = Float64(X_int[dtgt[k]])
                        end
                    else
                        hk[idx] = sn
                    end
                end
            end

            # Apply any rho pulse landing at t_seg_end
            while p_cursor <= n_pulses && pulses_sorted[p_cursor].time <= t_seg_end + 1e-9
                rp = pulses_sorted[p_cursor]
                for k in 1:m
                    ρk = length(rp.rho) == 1 ? rp.rho[1] : rp.rho[k]
                    ρk > 0.0 || continue
                    hk = hosts[k]
                    for idx in length(hk):-1:1
                        if rand(rng) < ρk
                            sn = _add_node!(hk[idx], rp.time, k, true)
                            if rp.destructive
                                hk[idx] = hk[end]
                                pop!(hk)
                                X_int[inf_idx[k]] -= 1
                                X_f[inf_idx[k]] = Float64(X_int[inf_idx[k]])
                                if dtgt[k] > 0
                                    X_int[dtgt[k]] += 1
                                    X_f[dtgt[k]] = Float64(X_int[dtgt[k]])
                                end
                            else
                                hk[idx] = sn
                            end
                        end
                    end
                end
                p_cursor += 1
            end
        end

        samp_nodes = findall(is_sample)
        n_s = length(samp_nodes)
        (min_tips <= n_s <= max_tips) || continue

        n_tot_raw = length(parent_of)
        keep = falses(n_tot_raw)
        @inbounds for s in samp_nodes
            cur = s
            while cur > 0 && !keep[cur]
                keep[cur] = true
                cur = parent_of[cur]
            end
        end

        ch_raw = [Int[] for _ in 1:n_tot_raw]
        roots = Int[]
        @inbounds for v in 1:n_tot_raw
            keep[v] || continue
            p = parent_of[v]
            p == 0 ? push!(roots, v) : push!(ch_raw[p], v)
        end
        if require_single_root && length(roots) != 1
            continue
        end
        isempty(roots) && continue

        # Compress degree-1 non-sample nodes; represent inline sampled ancestors as
        # binary nodes with a zero-length tip child so both APE PhyloTree and MGPTree
        # (via mgp_tree_from_arrays sa_tol collapse) preserve exact topology & inline samples.
        function _compress(v::Int)
            while !is_sample[v] && length(ch_raw[v]) == 1
                v = ch_raw[v][1]
            end
            if is_sample[v]
                if isempty(ch_raw[v])
                    return (time_of[v], deme_of[v], true, Any[])
                else
                    # Inline sampled ancestor: zero-length leaf + continuing subtree
                    leaf = (time_of[v], deme_of[v], true, Any[])
                    cont = _compress(ch_raw[v][1])
                    return (time_of[v], deme_of[v], false, Any[leaf, cont])
                end
            else
                return (time_of[v], deme_of[v], false, Any[_compress(c) for c in ch_raw[v]])
            end
        end

        root_trees = Any[_compress(r) for r in roots]

        # Count tips & internals across all roots
        function _count_nodes(nd)
            _, _, is_lf, kids = nd
            is_lf && return (1, 0)
            ct = 0; ci = 1
            for kd in kids
                a, b = _count_nodes(kd)
                ct += a; ci += b
            end
            return (ct, ci)
        end

        nt = 0; ni = 0
        for rt in root_trees
            a, b = _count_nodes(rt)
            nt += a; ni += b
        end
        ntot = nt + ni

        par_arr = zeros(Int, ntot)
        ch_arr = [Int[] for _ in 1:ntot]
        t_arr = zeros(Float64, ntot)
        d_arr = zeros(Int, ntot)
        t_idx = Ref(0)
        i_idx = Ref(nt)

        function _fill!(nd, par_id::Int)
            tv, dm, is_lf, kids = nd
            if is_lf
                t_idx[] += 1
                id = t_idx[]
                t_arr[id] = tv
                d_arr[id] = dm
                par_arr[id] = par_id
                par_id > 0 && push!(ch_arr[par_id], id)
                return id
            else
                i_idx[] += 1
                id = i_idx[]
                t_arr[id] = tv
                d_arr[id] = dm
                par_arr[id] = par_id
                par_id > 0 && push!(ch_arr[par_id], id)
                for kd in kids
                    _fill!(kd, id)
                end
                return id
            end
        end

        for rt in root_trees
            _fill!(rt, 0)
        end

        tip_demes_vec = d_arr[1:nt]
        mt = mgp_tree_from_arrays(
            par_arr, ch_arr, t_arr;
            t0 = t0, tf = tf, n_tips = nt,
            tip_demes = include_tip_demes ? tip_demes_vec : nothing,
            root_stem = true,
        )

        # Build APE PhyloTree (valid whenever require_single_root or 1 root present)
        pt = if length(root_trees) == 1
            n_edges = ntot - 1
            edge = Matrix{Int}(undef, n_edges, 2)
            elen = Vector{Float64}(undef, n_edges)
            e_i = 0
            for u in 1:ntot
                p = par_arr[u]
                if p > 0
                    e_i += 1
                    edge[e_i, 1] = p
                    edge[e_i, 2] = u
                    elen[e_i] = max(0.0, t_arr[u] - t_arr[p])
                end
            end
            tlabels = ["T$i" for i in 1:nt]
            PhyloTree(edge, elen, tlabels, tip_demes_vec;
                      node_state = d_arr, node_time = t_arr, nnode = ni)
        else
            nothing
        end

        root_t = ni > 0 ? t_arr[nt + 1] : t_arr[1]
        return (
            mgp = mt,
            tree = pt,
            n_tips = nt,
            n_inline = mt.n_inline,
            root_time = root_t,
            max_tip_time = maximum(t_arr[1:nt]),
            final_state = copy(X_int),
        )
    end
    error("simulate_mgp_tree: failed to simulate a genealogy with $min_tips <= tips <= $max_tips within $max_attempts attempts")
end


# ---------------------------------------------------------------------------
# 2. General Exact Small-Population MGP Master-Equation Oracle (`mgp_exact_loglik`)
# ---------------------------------------------------------------------------

"""
    mgp_exact_loglik(model::StochasticPhyloModel, tree::MGPTree, u0, params;
                     max_pop=nothing, max_states=25_000) -> Float64

Compute the **exact** Markov Genealogy Process (MGP) log-likelihood for any
small-population time-homogeneous [`StochasticPhyloModel`](@ref) by direct matrix
exponentiation of the joint `(X, c_1, ..., c_ℓ)` King–Lin–Ionides master equation.

Intended as a ground-truth validation oracle for small populations (`N <= 10`,
`ℓ <= 3`), supporting arbitrary `m >= 1` infected demes, same-deme and cross-deme
transmission, migration, removal, non-destructive (`ψ`) and destructive (`χ`)
sampling, and `MGP_ROOT` / `MGP_BRANCH` / `MGP_INLINE_SAMPLE` / `MGP_TERMINAL_SAMPLE`
events.

- `max_pop`: upper bound on `sum(X)` for reachable population states. Defaults to
  `sum(round.(Int, u0))` for conserved models (e.g. SIR, SEIR, SEEIR) and must be
  supplied explicitly for open/unbounded models (e.g. LBDP).
- `max_states`: safety cap on the per-interval state-space dimension before raising an
  `ArgumentError` (default `25_000`).
"""
function mgp_exact_loglik(
    model::StochasticPhyloModel,
    tree::MGPTree,
    u0,
    params;
    max_pop::Union{Nothing, Int}=nothing,
    max_states::Int=25_000,
)::Float64
    u0_f = u0 isa Vector{Float64} ? u0 : (u0 isa AbstractVector ? Float64.(u0) : pack_state(model, u0))
    pvec = params isa Vector{Float64} ? params : pack_params(model, params)
    n_sp = model.n_species
    m = model.n_demes
    inf_idx = model.infected_idx
    rxns = model.reactions
    ψ_v = Float64[model.ψ_param_idx[k] > 0 ? pvec[model.ψ_param_idx[k]] : 0.0 for k in 1:m]
    χ_v = Float64[model.χ_param_idx[k] > 0 ? pvec[model.χ_param_idx[k]] : 0.0 for k in 1:m]
    dtgt = model.destruct_target_idx

    u0_int = Int[round(Int, v) for v in u0_f]
    pop_cap = isnothing(max_pop) ? sum(u0_int) : max_pop

    # Check whether any reaction increases total population beyond pop_cap without explicit max_pop
    if isnothing(max_pop)
        for rx in rxns
            net_sum = sum(st for (_, st) in rx.nz_stoich; init = 0)
            if net_sum > 0
                throw(ArgumentError(
                    "Model reaction $(rx.name) increases total population by $net_sum; " *
                    "pass an explicit `max_pop` truncation bound to mgp_exact_loglik."
                ))
            end
        end
    end

    # BFS over reachable population vectors X ∈ ℤ_{>=0}^{n_sp} with sum(X) <= pop_cap
    X0_key = Tuple(u0_int)
    X_list = Vector{Vector{Int}}([copy(u0_int)])
    X_idx = Dict{Tuple, Int}(X0_key => 1)
    q_head = 1
    X_tmp = Vector{Int}(undef, n_sp)
    while q_head <= length(X_list)
        xc = X_list[q_head]
        q_head += 1
        # Demographic/epidemic reactions
        for rx in rxns
            ok = true
            copyto!(X_tmp, xc)
            for (si, st) in rx.nz_stoich
                nv = X_tmp[si] + st
                if nv < 0
                    ok = false
                    break
                end
                X_tmp[si] = nv
            end
            ok || continue
            sum(X_tmp) <= pop_cap || continue
            tk = Tuple(X_tmp)
            if !haskey(X_idx, tk)
                push!(X_list, copy(X_tmp))
                X_idx[tk] = length(X_list)
            end
        end
        # Destructive sampling transitions
        for k in 1:m
            χ_v[k] > 0.0 || continue
            xc[inf_idx[k]] >= 1 || continue
            copyto!(X_tmp, xc)
            X_tmp[inf_idx[k]] -= 1
            if dtgt[k] > 0
                X_tmp[dtgt[k]] += 1
            end
            sum(X_tmp) <= pop_cap || continue
            tk = Tuple(X_tmp)
            if !haskey(X_idx, tk)
                push!(X_list, copy(X_tmp))
                X_idx[tk] = length(X_list)
            end
        end
    end

    # Precompute float vectors & reaction propensities per reachable X
    nX = length(X_list)
    Xf_list = [Float64.(xc) for xc in X_list]

    # Cache generator matrices M_k and state tables by active lineage count ℓ
    # Each state for a given ℓ is (x_id::Int, c_code::Int) where c_code encodes
    # (c_1, ..., c_ℓ) in base m (0-based digits).
    function _decode_c!(buf::Vector{Int}, code::Int, ℓ::Int)
        rem = code
        @inbounds for j in 1:ℓ
            buf[j] = (rem % m) + 1
            rem ÷= m
        end
        return buf
    end
    function _encode_c(buf::Vector{Int}, ℓ::Int)::Int
        code = 0
        mult = 1
        @inbounds for j in 1:ℓ
            code += (buf[j] - 1) * mult
            mult *= m
        end
        return code
    end

    gen_cache = Dict{Int, Tuple{Vector{Tuple{Int, Int}}, Dict{Tuple{Int, Int}, Int}, Matrix{Float64}}}()

    function _get_level(ℓ::Int)
        haskey(gen_cache, ℓ) && return gen_cache[ℓ]
        n_c = m^ℓ
        states = Tuple{Int, Int}[]
        st_idx = Dict{Tuple{Int, Int}, Int}()
        c_buf = Vector{Int}(undef, ℓ)
        ℓ_cnt = zeros(Int, m)
        for xi in 1:nX
            xc = X_list[xi]
            for cc in 0:(n_c - 1)
                _decode_c!(c_buf, cc, ℓ)
                fill!(ℓ_cnt, 0)
                for j in 1:ℓ
                    ℓ_cnt[c_buf[j]] += 1
                end
                feas = true
                for k in 1:m
                    if xc[inf_idx[k]] < ℓ_cnt[k]
                        feas = false
                        break
                    end
                end
                if feas
                    k_st = (xi, cc)
                    push!(states, k_st)
                    st_idx[k_st] = length(states)
                end
            end
        end
        nst = length(states)
        nst <= max_states || throw(ArgumentError(
            "mgp_exact_loglik state space ($nst states at ℓ=$ℓ) exceeds max_states=$max_states; " *
            "reduce population size N or raise max_states."
        ))

        M = zeros(Float64, nst, nst)
        c_new = Vector{Int}(undef, ℓ)
        for (i, (xi, cc)) in enumerate(states)
            xc = X_list[xi]
            xf = Xf_list[xi]
            _decode_c!(c_buf, cc, ℓ)
            fill!(ℓ_cnt, 0)
            for j in 1:ℓ
                ℓ_cnt[c_buf[j]] += 1
            end

            diag_out = 0.0
            for k in 1:m
                diag_out += (ψ_v[k] + χ_v[k]) * xf[inf_idx[k]]
            end

            for rx in rxns
                ar = eval_propensity(rx, xf, pvec, tree.t0)
                ar > 0.0 || continue
                diag_out += ar

                ok = true
                copyto!(X_tmp, xc)
                for (si, st) in rx.nz_stoich
                    nv = X_tmp[si] + st
                    if nv < 0
                        ok = false
                        break
                    end
                    X_tmp[si] = nv
                end
                ok || continue
                xj = get(X_idx, Tuple(X_tmp), 0)
                xj == 0 && continue

                if rx.role == ROLE_DEMOGRAPHIC || rx.role == ROLE_REMOVAL
                    j = get(st_idx, (xj, cc), 0)
                    j > 0 && (M[j, i] += ar)
                elseif rx.role == ROLE_TRANSMISSION && rx.same_deme
                    ks = rx.src_deme
                    ns_p = Float64(X_tmp[inf_idx[ks]])
                    ls = ℓ_cnt[ks]
                    j = get(st_idx, (xj, cc), 0)
                    if j > 0
                        fac = ls >= 2 ? (1.0 - (ls * (ls - 1.0)) / (ns_p * (ns_p - 1.0))) : 1.0
                        M[j, i] += ar * fac
                    end
                elseif rx.role == ROLE_TRANSMISSION && !rx.same_deme
                    ks = rx.src_deme
                    kd = rx.dst_deme
                    nd_p = Float64(X_tmp[inf_idx[kd]])
                    ns_p = Float64(X_tmp[inf_idx[ks]])
                    ls = ℓ_cnt[ks]
                    ld = ℓ_cnt[kd]
                    # Stay
                    j = get(st_idx, (xj, cc), 0)
                    if j > 0 && nd_p > ld
                        M[j, i] += ar * (nd_p - ld) / nd_p
                    end
                    # Switch one lineage j_l from ks -> kd
                    if ls >= 1 && ns_p >= 1.0
                        w_sw = ar * (ns_p - (ls - 1.0)) / (nd_p * ns_p)
                        for j_l in 1:ℓ
                            if c_buf[j_l] == ks
                                copyto!(c_new, c_buf)
                                c_new[j_l] = kd
                                j2 = get(st_idx, (xj, _encode_c(c_new, ℓ)), 0)
                                j2 > 0 && (M[j2, i] += w_sw)
                            end
                        end
                    end
                elseif rx.role == ROLE_MIGRATION
                    ks = rx.src_deme
                    kd = rx.dst_deme
                    nd_p = Float64(X_tmp[inf_idx[kd]])
                    ld = ℓ_cnt[kd]
                    # Stay
                    j = get(st_idx, (xj, cc), 0)
                    if j > 0 && nd_p > ld
                        M[j, i] += ar * (nd_p - ld) / nd_p
                    end
                    # Switch one lineage j_l from ks -> kd
                    if ℓ_cnt[ks] >= 1
                        w_sw = ar / nd_p
                        for j_l in 1:ℓ
                            if c_buf[j_l] == ks
                                copyto!(c_new, c_buf)
                                c_new[j_l] = kd
                                j2 = get(st_idx, (xj, _encode_c(c_new, ℓ)), 0)
                                j2 > 0 && (M[j2, i] += w_sw)
                            end
                        end
                    end
                end
            end
            M[i, i] -= diag_out
        end
        entry = (states, st_idx, M)
        gen_cache[ℓ] = entry
        return entry
    end

    # Propagate forward through tree events in exact v-space
    cur_slots = Int[]
    cur_states, cur_idx, _ = _get_level(0)
    v = zeros(Float64, length(cur_states))
    v[cur_idx[(1, 0)]] = 1.0

    c_old = Int[]
    c_new = Int[]
    ℓ_cnt = zeros(Int, m)

    for ev in tree.events
        next_slots = ev.active_slots
        ℓ_old = length(cur_slots)
        ℓ_new = length(next_slots)
        next_states, next_idx, M_next = _get_level(ℓ_new)
        v_next = zeros(Float64, length(next_states))

        # Slot index maps
        pos_old = Dict{Int, Int}(sl => j for (j, sl) in enumerate(cur_slots))
        pos_new = Dict{Int, Int}(sl => j for (j, sl) in enumerate(next_slots))
        resize!(c_old, ℓ_old)
        resize!(c_new, ℓ_new)

        if ev.type == MGP_EPOCH
            copyto!(v_next, v)
        elseif ev.type == MGP_ROOT
            ch = ev.child_slots[1]
            hint = ev.deme_hint
            for (i, (xi, cc)) in enumerate(cur_states)
                val = v[i]
                val == 0.0 && continue
                _decode_c!(c_old, cc, ℓ_old)
                for (sl, jn) in pos_new
                    sl == ch && continue
                    c_new[jn] = c_old[pos_old[sl]]
                end
                for k in 1:m
                    (hint > 0 && hint <= m && k != hint) && continue
                    c_new[pos_new[ch]] = k
                    j2 = get(next_idx, (xi, _encode_c(c_new, ℓ_new)), 0)
                    j2 > 0 && (v_next[j2] += val)
                end
            end
        elseif ev.type == MGP_BRANCH
            par = ev.par_slot
            c1, c2 = ev.child_slots[1], ev.child_slots[2]
            p_old_par = pos_old[par]
            p_new_c1 = pos_new[c1]
            p_new_c2 = pos_new[c2]
            for (i, (xi, cc)) in enumerate(cur_states)
                val = v[i]
                val == 0.0 && continue
                xc = X_list[xi]
                xf = Xf_list[xi]
                _decode_c!(c_old, cc, ℓ_old)
                d_par = c_old[p_old_par]
                for (sl, jn) in pos_new
                    (sl == c1 || sl == c2) && continue
                    c_new[jn] = c_old[pos_old[sl]]
                end
                for rx in rxns
                    (rx.role == ROLE_TRANSMISSION && rx.src_deme == d_par) || continue
                    ar = eval_propensity(rx, xf, pvec, ev.tbeg)
                    ar > 0.0 || continue
                    ok = true
                    copyto!(X_tmp, xc)
                    for (si, st) in rx.nz_stoich
                        nv = X_tmp[si] + st
                        if nv < 0
                            ok = false
                            break
                        end
                        X_tmp[si] = nv
                    end
                    ok || continue
                    xj = get(X_idx, Tuple(X_tmp), 0)
                    xj == 0 && continue
                    ks = rx.src_deme
                    kd = rx.dst_deme
                    if rx.same_deme
                        ns_p = Float64(X_tmp[inf_idx[ks]])
                        ns_p >= 2.0 || continue
                        w = val * ar * 2.0 / (ns_p * (ns_p - 1.0))
                        c_new[p_new_c1] = ks
                        c_new[p_new_c2] = ks
                        j2 = get(next_idx, (xj, _encode_c(c_new, ℓ_new)), 0)
                        j2 > 0 && (v_next[j2] += w)
                    else
                        ns_p = Float64(X_tmp[inf_idx[ks]])
                        nd_p = Float64(X_tmp[inf_idx[kd]])
                        (ns_p >= 1.0 && nd_p >= 1.0) || continue
                        w = val * ar / (nd_p * ns_p)
                        c_new[p_new_c1] = ks
                        c_new[p_new_c2] = kd
                        j2a = get(next_idx, (xj, _encode_c(c_new, ℓ_new)), 0)
                        j2a > 0 && (v_next[j2a] += w)
                        c_new[p_new_c1] = kd
                        c_new[p_new_c2] = ks
                        j2b = get(next_idx, (xj, _encode_c(c_new, ℓ_new)), 0)
                        j2b > 0 && (v_next[j2b] += w)
                    end
                end
            end
        elseif ev.type == MGP_INLINE_SAMPLE
            par = ev.par_slot
            ch = ev.child_slots[1]
            hint = ev.deme_hint
            p_old_par = pos_old[par]
            p_new_ch = pos_new[ch]
            for (i, (xi, cc)) in enumerate(cur_states)
                val = v[i]
                val == 0.0 && continue
                _decode_c!(c_old, cc, ℓ_old)
                k = c_old[p_old_par]
                (hint > 0 && hint <= m && k != hint) && continue
                ψ_v[k] > 0.0 || continue
                for (sl, jn) in pos_new
                    sl == ch && continue
                    c_new[jn] = c_old[pos_old[sl]]
                end
                c_new[p_new_ch] = k
                j2 = get(next_idx, (xi, _encode_c(c_new, ℓ_new)), 0)
                j2 > 0 && (v_next[j2] += val * ψ_v[k])
            end
        elseif ev.type == MGP_TERMINAL_SAMPLE
            par = ev.par_slot
            hint = ev.deme_hint
            p_old_par = pos_old[par]
            for (i, (xi, cc)) in enumerate(cur_states)
                val = v[i]
                val == 0.0 && continue
                xc = X_list[xi]
                _decode_c!(c_old, cc, ℓ_old)
                k = c_old[p_old_par]
                (hint > 0 && hint <= m && k != hint) && continue
                fill!(ℓ_cnt, 0)
                for (sl, jn) in pos_new
                    dk = c_old[pos_old[sl]]
                    c_new[jn] = dk
                    ℓ_cnt[dk] += 1
                end
                cc_new = _encode_c(c_new, ℓ_new)
                nk = xc[inf_idx[k]]
                # Non-destructive sampling ψ_k
                if ψ_v[k] > 0.0 && nk > ℓ_cnt[k]
                    j2 = get(next_idx, (xi, cc_new), 0)
                    j2 > 0 && (v_next[j2] += val * ψ_v[k] * Float64(nk - ℓ_cnt[k]))
                end
                # Destructive sampling χ_k
                if χ_v[k] > 0.0 && nk >= 1 && (nk - 1 >= ℓ_cnt[k])
                    copyto!(X_tmp, xc)
                    X_tmp[inf_idx[k]] -= 1
                    if dtgt[k] > 0
                        X_tmp[dtgt[k]] += 1
                    end
                    xj = get(X_idx, Tuple(X_tmp), 0)
                    if xj > 0
                        j2 = get(next_idx, (xj, cc_new), 0)
                        j2 > 0 && (v_next[j2] += val * χ_v[k] * Float64(nk))
                    end
                end
            end
        end

        dt = ev.tend - ev.tbeg
        if dt > 0.0 && !isempty(v_next)
            v = exp(dt * M_next) * v_next
        else
            v = v_next
        end
        cur_slots = next_slots
        cur_states = next_states
        cur_idx = next_idx
    end

    tot = sum(v)
    return tot > 0.0 ? log(tot) : -Inf
end

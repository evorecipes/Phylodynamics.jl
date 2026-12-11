# ==============================================================================
# stochastic_mapping.jl
# Exact CTMC Branch-Integrated Expected Jump Counts (Van Loan 1978 / Minin & Suchard 2008)
# & Continuous-Time Uniformisation Stochastic Mapping (Hobolth & Stone 2009)
# ==============================================================================

"""
    expected_ctmc_jumps(R::AbstractMatrix{Float64}, dt::Float64, joint_pc::AbstractMatrix{Float64}) -> Matrix{Float64}

Compute the exact expected number of ordered transitions `u -> v` (`u != v`) along a single
branch of duration `dt` under a continuous-time Markov chain with generator `R` (columns sum
to 0, `R[v, u]` is the rate `u -> v`, so `P(X(dt) = b | X(0) = a) = [exp(dt * R)]_{b, a}`),
averaged over the joint endpoint distribution `joint_pc[a, b] = P(X(0) = a, X(dt) = b)`.

Uses the Van Loan (1978) `2m × 2m` block-matrix exponential (Minin & Suchard 2008) to account
for arbitrarily many unobserved intermediate transitions (including round-trips when `a == b`).
"""
function expected_ctmc_jumps(
    R::AbstractMatrix{Float64},
    dt::Float64,
    joint_pc::AbstractMatrix{Float64}
)::Matrix{Float64}
    m = size(R, 1)
    jumps = zeros(Float64, m, m)
    if dt <= 0.0
        @inbounds for a in 1:m, b in 1:m
            a != b && (jumps[a, b] = max(0.0, joint_pc[a, b]))
        end
        return jumps
    end

    P = exp(dt .* R)
    W_ratio = zeros(Float64, m, m)
    has_active = false
    @inbounds for a in 1:m, b in 1:m
        w = joint_pc[a, b]
        w <= 0.0 && continue
        pba = P[b, a]
        if pba > 1e-300
            W_ratio[b, a] = w / pba
            has_active = true
        elseif a != b
            jumps[a, b] += w
        end
    end
    !has_active && return jumps

    block = zeros(Float64, 2 * m, 2 * m)
    @inbounds for j in 1:m, i in 1:m
        val = dt * R[i, j]
        block[i, j] = val
        block[m + i, m + j] = val
    end

    @inbounds for u in 1:m, v in 1:m
        u == v && continue
        ruv = R[v, u]
        ruv <= 0.0 && continue
        block[v, m + u] = dt * ruv
        E = exp(block)
        block[v, m + u] = 0.0
        acc = 0.0
        for a in 1:m, b in 1:m
            wr = W_ratio[b, a]
            wr <= 0.0 && continue
            mba = E[b, m + a]
            if mba > 0.0
                acc += wr * mba
            end
        end
        jumps[u, v] += acc
    end
    return jumps
end

# Extract per-branch CTMC generator R (columns sum to 0) from TFGY at branch midpoint height
function _branch_ctmc_generator(
    tfgy::TFGY,
    h_child::Float64,
    h_parent::Float64;
    direction::Symbol = :backward,
    min_y::Float64 = 1e-6
)::Matrix{Float64}
    m = length(tfgy.demes)
    hres = length(tfgy.times)
    treeT = abs(tfgy.times[1] - tfgy.times[end])
    idx = _fgy_index_at_height(0.5 * (h_child + h_parent), hres, treeT)
    F = tfgy.Fs[idx]
    G = tfgy.Gs[idx]
    Y = tfgy.Ys[idx]
    R = zeros(Float64, m, m)
    if direction === :backward
        # Backward-in-time lineage generator: R[k, l] = rate l -> k backward (forward jump k -> l)
        @inbounds for l in 1:m
            Yl = max(Float64(Y[l]), min_y)
            out_s = 0.0
            for k in 1:m
                if k != l
                    r = max(0.0, (Float64(F[k, l]) + Float64(G[k, l])) / Yl)
                    R[k, l] = r
                    out_s += r
                end
            end
            R[l, l] = -out_s
        end
    elseif direction === :forward
        # Forward-in-time CTMC generator: R[l, k] = rate k -> l forward
        @inbounds for k in 1:m
            Yk = max(Float64(Y[k]), min_y)
            out_s = 0.0
            for l in 1:m
                if l != k
                    r = max(0.0, (0.5 * Float64(F[k, l]) + Float64(G[k, l])) / Yk)
                    R[l, k] = r
                    out_s += r
                end
            end
            R[k, k] = -out_s
        end
    else
        throw(ArgumentError("direction must be :backward or :forward, got :$direction"))
    end
    return R
end

"""
    expected_branch_jumps(bdt_ace::DatedTree, tfgy::TFGY; direction=:backward, min_y=1e-6) -> Matrix{Float64}

Compute the exact branch-integrated expected forward-in-time migration jump count matrix
`J` (`m × m`, where `J[u, v]` is the expected number of `u -> v` forward transitions across
the entire tree) using the Van Loan block-matrix exponential ([`expected_ctmc_jumps`](@ref))
weighted by the coalescent-conditioned joint branch endpoint posteriors `bdt_ace.edge_joints`.

`direction = :backward` (default) uses the structured coalescent backward-in-time lineage
generator `R_back` (consistent with `solvePikL1`, `solvePikSC`, and Volz 2012);
`direction = :forward` uses the forward-in-time generator `R_fwd`.
"""
function expected_branch_jumps(
    bdt_ace::DatedTree,
    tfgy::TFGY;
    direction::Symbol = :backward,
    min_y::Float64 = 1e-6
)::Matrix{Float64}
    m = bdt_ace.m
    nedges = size(bdt_ace.tree.edge, 1)
    total_jumps = zeros(Float64, m, m)
    has_joints = length(bdt_ace.edge_joints) == nedges
    for e in 1:nedges
        p = bdt_ace.tree.edge[e, 1]
        c = bdt_ace.tree.edge[e, 2]
        hp = bdt_ace.heights[p]
        hc = bdt_ace.heights[c]
        dt = max(0.0, hp - hc)
        if has_joints && size(bdt_ace.edge_joints[e]) == (m, m)
            joint_pc = bdt_ace.edge_joints[e]
        else
            pp = view(bdt_ace.acestates, :, p)
            pc = view(bdt_ace.acestates, :, c)
            (any(isnan, pp) || any(isnan, pc)) && continue
            joint_pc = pp * transpose(pc)
        end
        R = _branch_ctmc_generator(tfgy, hc, hp; direction=direction, min_y=min_y)
        if direction === :backward
            # Backward jump v -> u equals forward jump u -> v; start=child, end=parent
            J_back = expected_ctmc_jumps(R, dt, transpose(joint_pc))
            total_jumps .+= transpose(J_back)
        else
            total_jumps .+= expected_ctmc_jumps(R, dt, joint_pc)
        end
    end
    return total_jumps
end

@inline function _sample_categorical(rng::AbstractRNG, w::AbstractVector{Float64})::Int
    s = 0.0
    @inbounds for i in eachindex(w)
        s += max(0.0, w[i])
    end
    if s <= 0.0
        return rand(rng, 1:length(w))
    end
    u = rand(rng) * s
    acc = 0.0
    @inbounds for i in eachindex(w)
        acc += max(0.0, w[i])
        if acc >= u
            return i
        end
    end
    return length(w)
end

function _simulate_ctmc_bridge_small!(
    counts::AbstractMatrix{Float64},
    R::AbstractMatrix{Float64},
    P::AbstractMatrix{Float64},
    B::AbstractMatrix{Float64},
    omega::Float64,
    dt::Float64,
    a::Int,
    b::Int,
    rng::AbstractRNG,
    reverse_dir::Bool
)
    m = size(R, 1)
    if dt <= 0.0 || omega <= 0.0
        if a != b
            if reverse_dir
                counts[b, a] += 1.0
            else
                counts[a, b] += 1.0
            end
        end
        return
    end
    pba = P[b, a]
    if pba <= 1e-300
        if a != b
            if reverse_dir
                counts[b, a] += 1.0
            else
                counts[a, b] += 1.0
            end
        end
        return
    end

    lambda = omega * dt
    u = rand(rng) * pba
    B_pows = Matrix{Float64}[Matrix{Float64}(I, m, m)]
    pois = exp(-lambda)
    acc = a == b ? pois : 0.0
    n_drawn = 0
    last_pos = a == b ? 0 : -1
    n_cap = max(200, ceil(Int, lambda + 14.0 * sqrt(max(lambda, 1.0)) + 50.0))

    while acc < u && n_drawn < n_cap
        n_drawn += 1
        pois *= lambda / n_drawn
        Bn = B * B_pows[end]
        push!(B_pows, Bn)
        prob_n = Bn[b, a]
        if prob_n > 0.0
            last_pos = n_drawn
            acc += pois * prob_n
        end
    end

    n = (n_drawn == n_cap && acc < u && last_pos >= 0) ? last_pos : n_drawn
    if n == 0
        return
    elseif n == 1
        if a != b
            if reverse_dir
                counts[b, a] += 1.0
            else
                counts[a, b] += 1.0
            end
        end
        return
    end

    w = zeros(Float64, m)
    cur = a
    @inbounds for r in 1:(n - 1)
        B_rem = B_pows[n - r + 1]
        for s in 1:m
            w[s] = max(0.0, B[s, cur] * B_rem[b, s])
        end
        nxt = _sample_categorical(rng, w)
        if nxt != cur
            if reverse_dir
                counts[nxt, cur] += 1.0
            else
                counts[cur, nxt] += 1.0
            end
        end
        cur = nxt
    end
    if b != cur
        if reverse_dir
            counts[b, cur] += 1.0
        else
            counts[cur, b] += 1.0
        end
    end
    return
end

function _simulate_ctmc_bridge!(
    counts::AbstractMatrix{Float64},
    R::AbstractMatrix{Float64},
    dt::Float64,
    a::Int,
    b::Int,
    rng::AbstractRNG,
    reverse_dir::Bool
)
    m = size(R, 1)
    omega = 0.0
    @inbounds for k in 1:m
        r = -R[k, k]
        r > omega && (omega = r)
    end
    if omega <= 0.0 || dt <= 0.0
        if a != b
            if reverse_dir
                counts[b, a] += 1.0
            else
                counts[a, b] += 1.0
            end
        end
        return
    end

    B = Matrix{Float64}(I, m, m) .+ (1.0 / omega) .* R
    B .= max.(0.0, B)
    lambda = omega * dt
    if lambda <= 40.0
        P = exp(dt .* R)
        _simulate_ctmc_bridge_small!(counts, R, P, B, omega, dt, a, b, rng, reverse_dir)
    else
        K = ceil(Int, lambda / 40.0)
        dt_sub = dt / K
        P_sub = exp(dt_sub .* R)
        P_pows = Vector{Matrix{Float64}}(undef, K + 1)
        P_pows[1] = Matrix{Float64}(I, m, m)
        for j in 1:K
            P_pows[j + 1] = P_sub * P_pows[j]
        end
        if P_pows[K + 1][b, a] <= 1e-300
            if a != b
                if reverse_dir
                    counts[b, a] += 1.0
                else
                    counts[a, b] += 1.0
                end
            end
            return
        end
        w = zeros(Float64, m)
        cur = a
        for j in 1:(K - 1)
            P_rem = P_pows[K - j + 1]
            @inbounds for s in 1:m
                w[s] = max(0.0, P_sub[s, cur] * P_rem[b, s])
            end
            nxt = _sample_categorical(rng, w)
            _simulate_ctmc_bridge_small!(counts, R, P_sub, B, omega, dt_sub, cur, nxt, rng, reverse_dir)
            cur = nxt
        end
        _simulate_ctmc_bridge_small!(counts, R, P_sub, B, omega, dt_sub, cur, b, rng, reverse_dir)
    end
    return
end

"""
    stochastic_map_jumps(bdt_ace::DatedTree, tfgy::TFGY; n_maps=50, rng=StableRNG(42), direction=:backward, min_y=1e-6)

Perform continuous-time stochastic mapping across a dated tree using exact endpoint-conditioned
CTMC uniformisation (Hobolth & Stone 2009) along every branch, jointly sampling ancestral node
states from the coalescent-conditioned posterior `bdt_ace.edge_joints`.

Returns a `NamedTuple` with `mean`, `q025`, `q975`, `sd`, `total_mean`, `total_q025`,
`total_q975`, and `maps`.
"""
function stochastic_map_jumps(
    bdt_ace::DatedTree,
    tfgy::TFGY;
    n_maps::Int = 50,
    rng::AbstractRNG = StableRNG(42),
    direction::Symbol = :backward,
    min_y::Float64 = 1e-6
)
    m = bdt_ace.m
    ntot = bdt_ace.n + bdt_ace.Nnode
    nedges = size(bdt_ace.tree.edge, 1)
    root = bdt_ace.n + 1
    has_joints = length(bdt_ace.edge_joints) == nedges
    reverse_dir = (direction === :backward)

    child_to_edge = zeros(Int, ntot)
    for e in 1:nedges
        child_to_edge[bdt_ace.tree.edge[e, 2]] = e
    end
    preorder_edges = Int[]
    stack = Int[root]
    while !isempty(stack)
        p = pop!(stack)
        for d_idx in (2, 1)
            c = bdt_ace.daughters[p, d_idx]
            if c > 0
                e_idx = child_to_edge[c]
                e_idx > 0 && push!(preorder_edges, e_idx)
                if c > bdt_ace.n
                    push!(stack, c)
                end
            end
        end
    end

    cond_child = Vector{Matrix{Float64}}(undef, nedges)
    edge_R = Vector{Matrix{Float64}}(undef, nedges)
    edge_dt = Vector{Float64}(undef, nedges)
    for e in 1:nedges
        p = bdt_ace.tree.edge[e, 1]
        c = bdt_ace.tree.edge[e, 2]
        hp = bdt_ace.heights[p]
        hc = bdt_ace.heights[c]
        edge_dt[e] = max(0.0, hp - hc)
        edge_R[e] = _branch_ctmc_generator(tfgy, hc, hp; direction=direction, min_y=min_y)
        joint_pc = (has_joints && size(bdt_ace.edge_joints[e]) == (m, m)) ?
            bdt_ace.edge_joints[e] :
            (bdt_ace.acestates[:, p] * transpose(bdt_ace.acestates[:, c]))
        cc = zeros(Float64, m, m)
        pc = view(bdt_ace.acestates, :, c)
        for a in 1:m
            rs = 0.0
            for b in 1:m
                v = max(0.0, joint_pc[a, b])
                cc[a, b] = v
                rs += v
            end
            if rs > 0.0
                cc[a, :] ./= rs
            else
                sc = sum(max.(0.0, pc))
                cc[a, :] .= sc > 0.0 ? (max.(0.0, pc) ./ sc) : fill(1.0 / m, m)
            end
        end
        cond_child[e] = cc
    end

    root_probs = max.(0.0, bdt_ace.acestates[:, root])
    map_jumps = zeros(Float64, m, m, n_maps)
    node_state = zeros(Int, ntot)
    total_per_map = zeros(Float64, n_maps)

    for k in 1:n_maps
        node_state[root] = _sample_categorical(rng, root_probs)
        counts_k = view(map_jumps, :, :, k)
        for e in preorder_edges
            p = bdt_ace.tree.edge[e, 1]
            c = bdt_ace.tree.edge[e, 2]
            a = node_state[p]
            b = _sample_categorical(rng, view(cond_child[e], a, :))
            node_state[c] = b
            if reverse_dir
                _simulate_ctmc_bridge!(counts_k, edge_R[e], edge_dt[e], b, a, rng, true)
            else
                _simulate_ctmc_bridge!(counts_k, edge_R[e], edge_dt[e], a, b, rng, false)
            end
        end
        total_per_map[k] = sum(counts_k)
    end

    mean_j = zeros(Float64, m, m)
    q025_j = zeros(Float64, m, m)
    q975_j = zeros(Float64, m, m)
    sd_j = zeros(Float64, m, m)
    for u in 1:m, v in 1:m
        vals = view(map_jumps, u, v, :)
        mean_j[u, v] = mean(vals)
        q025_j[u, v] = quantile(vals, 0.025)
        q975_j[u, v] = quantile(vals, 0.975)
        sd_j[u, v] = n_maps > 1 ? std(vals) : 0.0
    end

    return (
        mean = mean_j,
        q025 = q025_j,
        q975 = q975_j,
        sd = sd_j,
        total_mean = mean(total_per_map),
        total_q025 = quantile(total_per_map, 0.025),
        total_q975 = quantile(total_per_map, 0.975),
        maps = map_jumps
    )
end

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

# Linearly interpolate (F, G, Y) at tree height h_eval on decreasing tfgy.times,
# matching sc_ode.jl::_load_sc_rates_at_height! (no floor(hres*h/T) offset).
function _fgy_at_height_linear(tfgy::TFGY, h_eval::Float64)
    hres = length(tfgy.times)
    if hres <= 1
        return tfgy.Fs[1], tfgy.Gs[1], tfgy.Ys[1]
    end
    t_eval = tfgy.times[1] - h_eval
    if t_eval >= tfgy.times[1]
        return tfgy.Fs[1], tfgy.Gs[1], tfgy.Ys[1]
    elseif t_eval <= tfgy.times[hres]
        return tfgy.Fs[hres], tfgy.Gs[hres], tfgy.Ys[hres]
    end
    # Binary search on decreasing tfgy.times
    lo = 1
    hi = hres
    while hi - lo > 1
        mid = (lo + hi) >>> 1
        if tfgy.times[mid] >= t_eval
            lo = mid
        else
            hi = mid
        end
    end
    t0 = tfgy.times[lo]
    t1 = tfgy.times[hi]
    denom = t0 - t1
    w = denom > 0.0 ? clamp((t0 - t_eval) / denom, 0.0, 1.0) : 0.0
    w0 = 1.0 - w
    F = w0 .* tfgy.Fs[lo] .+ w .* tfgy.Fs[hi]
    G = w0 .* tfgy.Gs[lo] .+ w .* tfgy.Gs[hi]
    Y = w0 .* tfgy.Ys[lo] .+ w .* tfgy.Ys[hi]
    return F, G, Y
end

# Extract CTMC generator R (columns sum to 0) from linearly interpolated TFGY at height h_eval
function _branch_ctmc_generator_at_height(
    tfgy::TFGY,
    h_eval::Float64;
    direction::Symbol = :backward,
    min_y::Float64 = 1e-6
)::Matrix{Float64}
    m = length(tfgy.demes)
    F, G, Y = _fgy_at_height_linear(tfgy, h_eval)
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
                    r = max(0.0, (Float64(F[k, l]) + Float64(G[k, l])) / Yk)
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

# Backward-compatible midpoint wrapper
function _branch_ctmc_generator(
    tfgy::TFGY,
    h_child::Float64,
    h_parent::Float64;
    direction::Symbol = :backward,
    min_y::Float64 = 1e-6
)::Matrix{Float64}
    return _branch_ctmc_generator_at_height(tfgy, 0.5 * (h_child + h_parent); direction=direction, min_y=min_y)
end

# Time-ordered piecewise-homogeneous Van Loan block-matrix product over K subintervals
function _expected_ctmc_jumps_subdivided(
    Rs::Vector{Matrix{Float64}},
    dts::Vector{Float64},
    joint_pc::AbstractMatrix{Float64}
)::Matrix{Float64}
    K = length(Rs)
    if K == 1
        return expected_ctmc_jumps(Rs[1], dts[1], joint_pc)
    end
    m = size(Rs[1], 1)
    jumps = zeros(Float64, m, m)
    # Total transition matrix P_tot = P_K * ... * P_1
    Ps = [exp(dts[r] .* Rs[r]) for r in 1:K]
    P_tot = Matrix{Float64}(I, m, m)
    for r in 1:K
        P_tot = Ps[r] * P_tot
    end
    W_ratio = zeros(Float64, m, m)
    has_active = false
    @inbounds for a in 1:m, b in 1:m
        w = joint_pc[a, b]
        w <= 0.0 && continue
        pba = P_tot[b, a]
        if pba > 1e-300
            W_ratio[b, a] = w / pba
            has_active = true
        elseif a != b
            jumps[a, b] += w
        end
    end
    !has_active && return jumps

    # Precompute prefix (P_{r-1}...P_1) and suffix (P_K...P_{r+1}) products
    P_pre = Vector{Matrix{Float64}}(undef, K)
    P_pre[1] = Matrix{Float64}(I, m, m)
    for r in 2:K
        P_pre[r] = Ps[r - 1] * P_pre[r - 1]
    end
    P_suf = Vector{Matrix{Float64}}(undef, K)
    P_suf[K] = Matrix{Float64}(I, m, m)
    for r in (K - 1):-1:1
        P_suf[r] = P_suf[r + 1] * Ps[r + 1]
    end

    block = zeros(Float64, 2 * m, 2 * m)
    N_tot = zeros(Float64, m, m)
    @inbounds for u in 1:m, v in 1:m
        u == v && continue
        any_pos = false
        for r in 1:K
            if Rs[r][v, u] > 0.0
                any_pos = true
                break
            end
        end
        !any_pos && continue
        fill!(N_tot, 0.0)
        for r in 1:K
            ruv = Rs[r][v, u]
            ruv <= 0.0 && continue
            dt_r = dts[r]
            fill!(block, 0.0)
            for j in 1:m, i in 1:m
                val = dt_r * Rs[r][i, j]
                block[i, j] = val
                block[m + i, m + j] = val
            end
            block[v, m + u] = dt_r * ruv
            Er = exp(block)
            Nr = view(Er, 1:m, (m + 1):(2 * m))
            N_tot .+= P_suf[r] * Nr * P_pre[r]
        end
        acc = 0.0
        for a in 1:m, b in 1:m
            wr = W_ratio[b, a]
            wr <= 0.0 && continue
            mba = N_tot[b, a]
            if mba > 0.0
                acc += wr * mba
            end
        end
        jumps[u, v] += acc
    end
    return jumps
end

function _tfgy_is_constant(tfgy::TFGY)::Bool
    hres = length(tfgy.times)
    hres <= 1 && return true
    mid = clamp(hres >>> 1, 1, hres)
    return tfgy.Fs[1] == tfgy.Fs[hres] && tfgy.Fs[1] == tfgy.Fs[mid] &&
           tfgy.Gs[1] == tfgy.Gs[hres] && tfgy.Gs[1] == tfgy.Gs[mid] &&
           tfgy.Ys[1] == tfgy.Ys[hres] && tfgy.Ys[1] == tfgy.Ys[mid]
end

"""
    expected_branch_jumps(bdt_ace::DatedTree, tfgy::TFGY; direction=:backward, min_y=1e-6, n_sub=:auto) -> Matrix{Float64}

Compute branch-integrated expected forward-in-time transition jump counts `J` (`m × m`,
where `J[u, v]` is the expected number of `u -> v` forward transitions along branches across
the tree) using time-ordered piecewise-homogeneous Van Loan block-matrix exponentials
weighted by the coalescent-conditioned pairwise branch endpoint posteriors `bdt_ace.edge_joints`.

- `direction = :backward` (default) uses the structured coalescent backward-in-time lineage
  generator `R_back[k, l] = (F[k,l] + G[k,l]) / Y[l]`.
- `n_sub = :auto` (default) uses `1` step for constant-rate `TFGY`s (exact) and adaptively
  subdivides time-varying epidemic branches into up to `16` linearly interpolated subintervals.
  Pass an integer `n_sub >= 1` to force a specific subdivision count.
"""
function expected_branch_jumps(
    bdt_ace::DatedTree,
    tfgy::TFGY;
    direction::Symbol = :backward,
    min_y::Float64 = 1e-6,
    n_sub::Union{Int,Symbol} = :auto
)::Matrix{Float64}
    m = bdt_ace.m
    nedges = size(bdt_ace.tree.edge, 1)
    total_jumps = zeros(Float64, m, m)
    has_joints = length(bdt_ace.edge_joints) == nedges
    is_const = _tfgy_is_constant(tfgy)
    hres = max(1, length(tfgy.times) - 1)
    treeT = max(abs(tfgy.times[1] - tfgy.times[end]), 1e-9)
    dh_ref = treeT / max(hres, 1)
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
        K = if n_sub isa Int
            max(1, n_sub)
        elseif is_const || dt <= 0.0
            1
        else
            clamp(ceil(Int, dt / max(dh_ref, 1e-6)), 1, 16)
        end
        if K == 1
            R = _branch_ctmc_generator_at_height(tfgy, 0.5 * (hc + hp); direction=direction, min_y=min_y)
            if direction === :backward
                J_back = expected_ctmc_jumps(R, dt, transpose(joint_pc))
                total_jumps .+= transpose(J_back)
            else
                total_jumps .+= expected_ctmc_jumps(R, dt, joint_pc)
            end
        else
            dt_sub = dt / K
            dts = fill(dt_sub, K)
            Rs = Vector{Matrix{Float64}}(undef, K)
            if direction === :backward
                for r in 1:K
                    h_mid = hc + (r - 0.5) * dt_sub
                    Rs[r] = _branch_ctmc_generator_at_height(tfgy, h_mid; direction=:backward, min_y=min_y)
                end
                J_back = _expected_ctmc_jumps_subdivided(Rs, dts, transpose(joint_pc))
                total_jumps .+= transpose(J_back)
            else
                for r in 1:K
                    h_mid = hp - (r - 0.5) * dt_sub
                    Rs[r] = _branch_ctmc_generator_at_height(tfgy, h_mid; direction=:forward, min_y=min_y)
                end
                total_jumps .+= _expected_ctmc_jumps_subdivided(Rs, dts, joint_pc)
            end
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

function _simulate_ctmc_bridge_subdivided!(
    counts::AbstractMatrix{Float64},
    Rs::Vector{Matrix{Float64}},
    dt_sub::Float64,
    P_subs::Vector{Matrix{Float64}},
    P_rems::Vector{Matrix{Float64}},
    a::Int,
    b::Int,
    rng::AbstractRNG,
    reverse_dir::Bool
)
    K = length(Rs)
    m = size(Rs[1], 1)
    if K == 1
        _simulate_ctmc_bridge!(counts, Rs[1], dt_sub, a, b, rng, reverse_dir)
        return
    end
    if P_rems[1][b, a] <= 1e-300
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
    for r in 1:(K - 1)
        P_r = P_subs[r]
        P_rem = P_rems[r + 1]
        @inbounds for s in 1:m
            w[s] = max(0.0, P_r[s, cur] * P_rem[b, s])
        end
        nxt = _sample_categorical(rng, w)
        _simulate_ctmc_bridge!(counts, Rs[r], dt_sub, cur, nxt, rng, reverse_dir)
        cur = nxt
    end
    _simulate_ctmc_bridge!(counts, Rs[K], dt_sub, cur, b, rng, reverse_dir)
    return
end

"""
    stochastic_map_jumps(bdt_ace::DatedTree, tfgy::TFGY; n_maps=50, rng=StableRNG(42),
                         direction=:backward, min_y=1e-6, n_sub=:auto)

Perform continuous-time stochastic mapping across a dated tree using exact endpoint-conditioned
CTMC uniformisation (Hobolth & Stone 2009) along every branch, jointly sampling ancestral node
states from the coalescent-conditioned posterior `bdt_ace.edge_joints`.

When `n_sub = :auto` (default) and `tfgy` is time-varying, uses the exact same piecewise-constant
branch subdivision (`K <= 16`) as [`expected_branch_jumps`](@ref) with Chapman–Kolmogorov
intermediate endpoint sampling, ensuring exact expectation parity between expected jumps and
stochastic maps.

Returns a `NamedTuple` with `mean`, `q025`, `q975`, `sd`, `total_mean`, `total_q025`,
`total_q975`, and `maps`.
"""
function stochastic_map_jumps(
    bdt_ace::DatedTree,
    tfgy::TFGY;
    n_maps::Int = 50,
    rng::AbstractRNG = StableRNG(42),
    direction::Symbol = :backward,
    min_y::Float64 = 1e-6,
    n_sub::Union{Int, Symbol} = :auto
)
    m = bdt_ace.m
    ntot = bdt_ace.n + bdt_ace.Nnode
    nedges = size(bdt_ace.tree.edge, 1)
    root = bdt_ace.n + 1
    has_joints = length(bdt_ace.edge_joints) == nedges
    reverse_dir = (direction === :backward)
    is_const = _tfgy_is_constant(tfgy)
    hres = max(1, length(tfgy.times) - 1)
    treeT = max(abs(tfgy.times[1] - tfgy.times[end]), 1e-9)
    dh_ref = treeT / max(hres, 1)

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
    edge_Rs = Vector{Vector{Matrix{Float64}}}(undef, nedges)
    edge_dt_sub = Vector{Float64}(undef, nedges)
    edge_P_subs = Vector{Vector{Matrix{Float64}}}(undef, nedges)
    edge_P_rems = Vector{Vector{Matrix{Float64}}}(undef, nedges)
    for e in 1:nedges
        p = bdt_ace.tree.edge[e, 1]
        c = bdt_ace.tree.edge[e, 2]
        hp = bdt_ace.heights[p]
        hc = bdt_ace.heights[c]
        dt = max(0.0, hp - hc)
        K = if n_sub isa Int
            max(1, n_sub)
        elseif is_const || dt <= 0.0
            1
        else
            clamp(ceil(Int, dt / max(dh_ref, 1e-6)), 1, 16)
        end
        dt_sub = dt / K
        edge_dt_sub[e] = dt_sub
        Rs = Vector{Matrix{Float64}}(undef, K)
        if K == 1
            Rs[1] = _branch_ctmc_generator_at_height(tfgy, 0.5 * (hc + hp); direction=direction, min_y=min_y)
            edge_Rs[e] = Rs
            edge_P_subs[e] = Matrix{Float64}[]
            edge_P_rems[e] = Matrix{Float64}[]
        else
            P_subs = Vector{Matrix{Float64}}(undef, K)
            for r in 1:K
                h_mid = reverse_dir ? (hc + (r - 0.5) * dt_sub) : (hp - (r - 0.5) * dt_sub)
                Rs[r] = _branch_ctmc_generator_at_height(tfgy, h_mid; direction=direction, min_y=min_y)
                P_subs[r] = exp(Rs[r] .* dt_sub)
            end
            P_rems = Vector{Matrix{Float64}}(undef, K)
            P_rems[K] = P_subs[K]
            for r in (K - 1):-1:1
                P_rems[r] = P_rems[r + 1] * P_subs[r]
            end
            edge_Rs[e] = Rs
            edge_P_subs[e] = P_subs
            edge_P_rems[e] = P_rems
        end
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
                _simulate_ctmc_bridge_subdivided!(counts_k, edge_Rs[e], edge_dt_sub[e], edge_P_subs[e], edge_P_rems[e], b, a, rng, true)
            else
                _simulate_ctmc_bridge_subdivided!(counts_k, edge_Rs[e], edge_dt_sub[e], edge_P_subs[e], edge_P_rems[e], a, b, rng, false)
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

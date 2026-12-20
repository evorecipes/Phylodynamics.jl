# ==============================================================================
# phydynr_phyland.jl
# Complete Julia implementation of phydynR (https://github.com/emvolz-phylodynamics/phydynR)
# and phyland (https://github.com/emvolz-phylodynamics/phyland):
# - DatedTree, TFGY, build_demographic_process
# - eventTimes2extant, update_alpha0, rco_finite_size_correction2!
# - solvePikL0 (PL1), solvePikL1 (PL2), solveQAL (QL), solveQfwd0
# - colik / colik_pik / colik_pik_fgy
# - ace (forward-backward Ancestral Character Estimation under structured coalescent)
# - gen_island_model, tips2states, phylandml, confint_phylandml, boot_phylandml
# ==============================================================================

"""
    TFGY{T<:Real}

Reverse-time trajectory of demographic matrices `(times, Fs, Gs, Ys, deaths, demes)`
used by `phydynR` (`colik_pik_fgy` and `ace`).
`times` is ordered in decreasing forward time from `t1` (`maxSampleTime`) down to `t0`.
Parameterised by element type `T <: Real` to support automatic differentiation
(e.g., `ForwardDiff.Dual`).
"""
struct TFGY{T<:Real} <: AbstractDemographicTrajectory
    times::Vector{Float64}
    Fs::Vector{Matrix{T}}
    Gs::Vector{Matrix{T}}
    Ys::Vector{Vector{T}}
    deaths::Vector{Vector{T}}
    demes::Vector{String}
end

function TFGY(
    times::AbstractVector{<:Real},
    Fs::AbstractVector{<:AbstractMatrix{T1}},
    Gs::AbstractVector{<:AbstractMatrix{T2}},
    Ys::AbstractVector{<:AbstractVector{T3}},
    deaths::AbstractVector{<:AbstractVector{T4}},
    demes::AbstractVector{<:AbstractString}
) where {T1<:Real, T2<:Real, T3<:Real, T4<:Real}
    T = promote_type(T1, T2, T3, T4)
    return TFGY{T}(
        Vector{Float64}(Float64.(times)),
        [Matrix{T}(F) for F in Fs],
        [Matrix{T}(G) for G in Gs],
        [Vector{T}(Y) for Y in Ys],
        [Vector{T}(d) for d in deaths],
        String.(demes)
    )
end

@inline _primal_val(x::Real) = Float64(x)
@inline _primal_val(x::ForwardDiff.Dual) = _primal_val(ForwardDiff.value(x))

@inline _mat_exp_generic(A::AbstractMatrix{Float64}) = exp(A)

"""
    _mat_exp_generic(A::AbstractMatrix{T}) where {T<:Real}

Scaling-and-squaring diagonal Padé(6,6) matrix exponential (Higham 2005, θ₆ = 0.25).
Fully compatible with `ForwardDiff.Dual` (including nested Duals for Hessians) and
matches `LinearAlgebra.exp` to `< 1e-13`. Dispatches directly to `LinearAlgebra.exp`
for `AbstractMatrix{Float64}`.
"""
function _mat_exp_generic(A::AbstractMatrix{T}) where {T<:Real}
    m = size(A, 1)
    m == 0 && return Matrix{T}(undef, 0, 0)
    if m == 1
        return fill(exp(A[1, 1]), 1, 1)
    end
    nrm = opnorm(_primal_val.(A), 1)
    s = (isfinite(nrm) && nrm > 0.25) ? min(30, ceil(Int, log2(nrm / 0.25))) : 0
    B = s > 0 ? A .* ldexp(1.0, -s) : Matrix{T}(A)
    B2 = B * B
    B4 = B2 * B2
    B6 = B4 * B2
    Im = Matrix{T}(I, m, m)
    U = B * (42.0 .* B4 .+ 10080.0 .* B2 .+ 332640.0 .* Im)
    V = B6 .+ 840.0 .* B4 .+ 75600.0 .* B2 .+ 665280.0 .* Im
    R = (V - U) \ (V + U)
    for _ in 1:s
        R = R * R
    end
    return R
end

"""
    DatedTree

Dated phylogenetic tree with tip sample times and tip deme state probabilities (`phydynR::DatedTree`).
"""
mutable struct DatedTree <: AbstractTimeTree
    tree::PhyloTree
    n::Int
    m::Int
    Nnode::Int
    demes::Vector{String}
    sampleTimes::Vector{Float64}
    sampleStates::Matrix{Float64}
    maxSampleTime::Float64
    heights::Vector{Float64}
    parentheight::Vector{Float64}
    maxHeight::Float64
    daughters::Matrix{Int}
    parent::Vector{Int}
    lstates::Matrix{Float64}
    mstates::Matrix{Float64}
    ustates::Matrix{Float64}
    acestates::Matrix{Float64}
    coalescentRates::Vector{Float64}
    A::Matrix{Float64}
    lnS::Vector{Float64}
    lnr::Vector{Float64}
    ih::Vector{Float64}
    edge_joints::Vector{Matrix{Float64}}
end

function Base.show(io::IO, bdt::DatedTree)
    print(io, "DatedTree(n=$(bdt.n) tips, m=$(bdt.m) demes $(bdt.demes), maxSampleTime=$(round(bdt.maxSampleTime, digits=3)), maxHeight=$(round(bdt.maxHeight, digits=3)))")
end

"""
    DatedTree(tree::PhyloTree; sampleTimes=nothing, sampleStates=nothing, demes=["Y1", "Y2"], minEdgeLength=1e-6) -> DatedTree

Construct a `phydynR`-compatible `DatedTree` from a `PhyloTree`.
"""
function DatedTree(
    tree_in::PhyloTree;
    sampleTimes::Union{Nothing,AbstractVector{<:Real}} = nothing,
    sampleStates::Union{Nothing,AbstractMatrix{<:Real}} = nothing,
    demes::Vector{String} = ["Y1", "Y2"],
    minEdgeLength::Float64 = 1e-6
)
    bt = collapse_singletons(tree_in)
    bt.edge_length .= max.(bt.edge_length, minEdgeLength)
    n = ntips(bt)
    Nnode = bt.nnode
    ntot = n + Nnode

    dists_from_root = root_distances(bt)
    if sampleTimes === nothing
        if !isempty(bt.node_time) && all(!isnan, bt.node_time[1:n]) && maximum(bt.node_time[1:n]) > 0.0
            sts = Float64.(bt.node_time[1:n])
        else
            sts = Float64.(dists_from_root[1:n])
        end
    else
        sts = Float64.(sampleTimes)
    end

    if sampleStates === nothing
        m = length(demes)
        ssts = zeros(Float64, n, m)
        for i in 1:n
            st = clamp(bt.tip_state[i], 1, m)
            ssts[i, st] = 1.0
        end
    else
        ssts = Float64.(sampleStates)
        m = size(ssts, 2)
        if length(demes) != m
            demes = ["deme_$k" for k in 1:m]
        end
    end

    max_st = maximum(sts)
    max_root_dist = maximum(dists_from_root[1:n])
    heights = [max(0.0, max_root_dist - dists_from_root[u]) for u in 1:ntot]
    # Round tiny tip heights for homochronous tips
    for i in 1:n
        if abs(heights[i]) < 1e-5
            heights[i] = 0.0
        end
    end
    max_h = maximum(heights)

    daughters = fill(0, ntot, 2)
    parent = fill(0, ntot)
    parentheight = fill(NaN, ntot)
    child_count = zeros(Int, ntot)
    for e in 1:size(bt.edge, 1)
        p = bt.edge[e, 1]
        c = bt.edge[e, 2]
        parent[c] = p
        parentheight[c] = heights[p]
        child_count[p] += 1
        if child_count[p] <= 2
            daughters[p, child_count[p]] = c
        end
    end

    lstates = fill(NaN, m, ntot)
    lstates[:, 1:n] .= transpose(ssts)
    mstates = copy(lstates)
    ustates = zeros(Float64, m, ntot)
    acestates = fill(NaN, m, ntot)
    coalescentRates = zeros(Float64, ntot)

    return DatedTree(
        bt, n, m, Nnode, demes, sts, ssts, max_st,
        heights, parentheight, max_h, daughters, parent,
        lstates, mstates, ustates, acestates, coalescentRates,
        zeros(Float64, 0, m), Float64[], Float64[], Float64[],
        Matrix{Float64}[]
    )
end

DatedTree(st::SimTree; kwargs...) = DatedTree(simtree_to_phylotree(st); kwargs...)

"""
    eventTimes2extant(eventTimes, nodeheights, parentheights) -> (extant, nodesAtHeight)

Identify extant lineages and nodes at each event height (ported from `phydynR/src/colikModular0.cpp`).
"""
function eventTimes2extant(
    eventTimes::AbstractVector{Float64},
    nodeheights::AbstractVector{Float64},
    parentheights::AbstractVector{Float64}
)
    nev = length(eventTimes)
    nnodes = length(nodeheights)
    extant = [Int[] for _ in 1:nev]
    nodesAtHeight = [Int[] for _ in 1:nev]
    for i in 1:nev
        h = eventTimes[i]
        ext_i = extant[i]
        nah_i = nodesAtHeight[i]
        for u in 1:nnodes
            nh = nodeheights[u]
            ph = parentheights[u]
            if nh == h
                push!(nah_i, u)
            end
            if !isnan(ph)
                if nh <= h && ph > h
                    push!(ext_i, u)
                end
            else
                if nh <= h
                    push!(ext_i, u)
                end
            end
        end
    end
    return extant, nodesAtHeight
end

"""
    update_alpha0(pu, pv, F, Y, A; min_y=1e-6) -> (pa, corate)

Compute ancestral node state distribution `pa` and instantaneous coalescence rate `corate`
at a coalescent node with daughters `(u, v)` (ported from `phydynR/src/colikModular0.cpp`).
"""
function update_alpha0(
    pu::AbstractVector{<:Real},
    pv::AbstractVector{<:Real},
    F::AbstractMatrix{<:Real},
    Y::AbstractVector{<:Real},
    A::AbstractVector{<:Real};
    min_y::Float64 = 1e-6
)
    T = promote_type(eltype(pu), eltype(pv), eltype(F), eltype(Y), eltype(A), Float64)
    m = length(Y)
    min_y_T = T(min_y)
    Y_eff = [max(max(T(Y[k]), T(A[k])), min_y_T) for k in 1:m]
    pu_Y = pu ./ Y_eff
    pv_Y = pv ./ Y_eff
    pa = pu_Y .* (F * pv_Y) .+ pv_Y .* (F * pu_Y)
    corate = sum(pa)
    if corate > zero(T) && isfinite(corate)
        pa = pa ./ corate
    else
        pa = fill(one(T) / m, m)
        corate = zero(T)
    end
    return pa, corate
end

"""
    rco_finite_size_correction2!(alpha, p_a, A, extantLines, mstates)

Apply Volz (2012) finite-size correction to non-coalescing extant lineages
(ported from `phydynR/src/colikModular0.cpp`).
"""
function rco_finite_size_correction2!(
    alpha::Int,
    p_a::AbstractVector{<:Real},
    A::AbstractVector{<:Real},
    extantLines::AbstractVector{Int},
    mstates::AbstractMatrix{T}
) where {T<:Real}
    m = size(mstates, 1)
    eps_T = T(1e-12)
    z_T = zero(T)
    for u in extantLines
        if u != alpha
            p_u = view(mstates, :, u)
            denom = [max(T(A[k]) - p_u[k], eps_T) for k in 1:m]
            rterm = p_a ./ denom
            rho = A ./ denom
            lterm = dot(rho, p_a)
            for k in 1:m
                p_u[k] = p_u[k] * max(lterm - rterm[k], z_T)
            end
            s = sum(p_u)
            if s > z_T
                p_u ./= s
            end
        end
    end
    return mstates
end

@inline function _fgy_index_at_height(h::Float64, hres::Int, treeT::Float64)
    idx = floor(Int, hres * h / max(treeT, 1e-12)) + 1
    return clamp(idx, 1, hres)
end

"""
    solvePikL0(tfgy::TFGY, h0::Float64, h1::Float64, pik0::AbstractMatrix{<:Real}, step_size_res::Real=10)

Integrate lineage state probabilities `Pik` and cumulative hazard `L` over `[h0, h1]`
under the `PL1` likelihood approximation (ported from `phydynR/src/dPikL0.cpp`).
"""
function solvePikL0(
    tfgy::TFGY{TF},
    h0::Float64,
    h1::Float64,
    pik0::AbstractMatrix{TP},
    step_size_res::Real = 10;
    min_y::Float64 = 1.0,
    record_kernels::Bool = false
) where {TF<:Real, TP<:Real}
    T = promote_type(TF, TP, Float64)
    m, nextant = size(pik0)
    if h1 <= h0 || nextant == 0
        if record_kernels
            return (pik = Matrix{T}(pik0), L = zero(T), B = [Matrix{Float64}(I, m, m) for _ in 1:nextant])
        end
        return (pik = Matrix{T}(pik0), L = zero(T))
    end
    hres = length(tfgy.times)
    treeT = abs(tfgy.times[1] - tfgy.times[end])
    dt_grid = hres > 1 ? abs(tfgy.times[2] - tfgy.times[1]) : (h1 - h0)
    # Also ensure substep resolves the fastest coalescent hazard across extant lineages
    idx0 = _fgy_index_at_height(0.5 * (h0 + h1), hres, treeT)
    max_coal = 0.0
    @inbounds for k in 1:m
        yk = max(_primal_val(tfgy.Ys[idx0][k]), min_y)
        r_k = 2.0 * _primal_val(tfgy.Fs[idx0][k, k]) / (yk * yk)
        r_k > max_coal && (max_coal = r_k)
    end
    nsteps_coal = clamp(ceil(Int, (h1 - h0) * max_coal * nextant * 2.0), 2, 200)
    nsteps = max(2, nsteps_coal, ceil(Int, (h1 - h0) / min(dt_grid / max(1.0, Float64(step_size_res)), (h1 - h0) / max(1.0, Float64(step_size_res)))))
    dh = (h1 - h0) / nsteps

    Pik = Matrix{T}(pik0)
    dPik = zeros(T, m, nextant)
    R = zeros(T, m, m)
    A = zeros(T, m)
    L = zero(T)
    z_T = zero(T)
    min_y_T = T(min_y)
    rec_k = (record_kernels && T === Float64)
    B_mats = rec_k ? [Matrix{Float64}(I, m, m) for _ in 1:nextant] : Matrix{Float64}[]
    surv_vec = rec_k ? zeros(Float64, m) : Float64[]
    tmp_B1 = rec_k ? zeros(Float64, m, m) : zeros(Float64, 0, 0)
    tmp_B2 = rec_k ? zeros(Float64, m, m) : zeros(Float64, 0, 0)

    for step in 1:nsteps
        h_mid = h0 + (step - 0.5) * dh
        idx = _fgy_index_at_height(h_mid, hres, treeT)
        F = tfgy.Fs[idx]
        G = tfgy.Gs[idx]
        Y = tfgy.Ys[idx]
        @inbounds for l in 1:m
            Yl = max(T(Y[l]), min_y_T)
            for k in 1:m
                R[k, l] = k == l ? z_T : (F[k, l] + G[k, l]) / Yl
            end
        end
        @inbounds for k in 1:m
            s = z_T
            for l in 1:m
                l != k && (s += R[l, k])
            end
            R[k, k] = -s
        end

        # Exact matrix exponential migration + exponential coalescent non-occurrence conditioning (unconditionally stable)
        P_half = _mat_exp_generic((0.5 * dh) .* R)
        mul!(dPik, P_half, Pik)
        @inbounds for k in 1:m
            A[k] = z_T
            for z in 1:nextant
                A[k] += dPik[k, z]
            end
        end
        dL = z_T
        @inbounds for z in 1:nextant
            sc = z_T
            for k in 1:m
                Yk = max(T(Y[k]), min_y_T)
                ckz = z_T
                for l in 1:m
                    Yl = max(T(Y[l]), min_y_T)
                    phi_sym = (F[k, l] + F[l, k]) / (Yk * Yl)
                    rem_l = max(A[l] - dPik[l, z], z_T)
                    ckz += phi_sym * rem_l
                end
                dL += 0.5 * dPik[k, z] * ckz
                sw = exp(-dh * ckz)
                rec_k && (surv_vec[k] = Float64(sw))
                v = dPik[k, z] * sw
                dPik[k, z] = v
                sc += v
            end
            if sc > z_T
                inv_sc = one(T) / sc
                for k in 1:m
                    dPik[k, z] *= inv_sc
                end
            end
            if rec_k
                mul!(tmp_B1, P_half, B_mats[z])
                for j in 1:m, k in 1:m
                    tmp_B1[k, j] *= surv_vec[k]
                end
                mul!(tmp_B2, P_half, tmp_B1)
                mx = maximum(tmp_B2)
                if mx > 0.0
                    inv_mx = 1.0 / mx
                    for j in 1:m, k in 1:m
                        B_mats[z][k, j] = max(0.0, tmp_B2[k, j] * inv_mx)
                    end
                else
                    B_mats[z] .= max.(0.0, tmp_B2)
                end
            end
        end
        mul!(Pik, P_half, dPik)
        Pik .= max.(Pik, z_T)
        L += dh * dL
    end
    return record_kernels ? (pik = Pik, L = L, B = B_mats) : (pik = Pik, L = L)
end

"""
    solvePikL1(tfgy::TFGY, h0::Float64, h1::Float64, pik0::AbstractMatrix{<:Real}, step_size_res::Real=10)

Integrate lineage state probabilities `Pik` and cumulative hazard `L` over `[h0, h1]`
under the `PL2` likelihood approximation (ported from `phydynR/src/dPikL1.cpp`).
"""
function solvePikL1(
    tfgy::TFGY{TF},
    h0::Float64,
    h1::Float64,
    pik0::AbstractMatrix{TP},
    step_size_res::Real = 10;
    min_y::Float64 = 1e-6,
    record_kernels::Bool = false
) where {TF<:Real, TP<:Real}
    T = promote_type(TF, TP, Float64)
    m, nextant = size(pik0)
    if h1 <= h0 || nextant == 0
        if record_kernels
            return (pik = Matrix{T}(pik0), L = zero(T), B = [Matrix{Float64}(I, m, m) for _ in 1:nextant])
        end
        return (pik = Matrix{T}(pik0), L = zero(T))
    end
    hres = length(tfgy.times)
    treeT = abs(tfgy.times[1] - tfgy.times[end])
    dt_grid = hres > 1 ? abs(tfgy.times[2] - tfgy.times[1]) : (h1 - h0)
    # Also ensure substep resolves the fastest coalescent hazard across extant lineages
    idx0 = _fgy_index_at_height(0.5 * (h0 + h1), hres, treeT)
    max_coal = 0.0
    @inbounds for k in 1:m
        yk = max(_primal_val(tfgy.Ys[idx0][k]), min_y)
        r_k = 2.0 * _primal_val(tfgy.Fs[idx0][k, k]) / (yk * yk)
        r_k > max_coal && (max_coal = r_k)
    end
    nsteps_coal = clamp(ceil(Int, (h1 - h0) * max_coal * nextant * 2.0), 2, 200)
    nsteps = max(2, nsteps_coal, ceil(Int, (h1 - h0) / min(dt_grid / max(1.0, Float64(step_size_res)), (h1 - h0) / max(1.0, Float64(step_size_res)))))
    dh = (h1 - h0) / nsteps

    Pik = Matrix{T}(pik0)
    nPik = zeros(T, m, nextant)
    dPik = zeros(T, m, nextant)
    R = zeros(T, m, m)
    phi = zeros(T, m, m)
    nA = zeros(T, m)
    u_vec = zeros(T, m)
    L = zero(T)
    z_T = zero(T)
    one_T = one(T)
    min_y_T = T(min_y)
    rec_k = (record_kernels && T === Float64)
    B_mats = rec_k ? [Matrix{Float64}(I, m, m) for _ in 1:nextant] : Matrix{Float64}[]
    surv_vec = rec_k ? zeros(Float64, m) : Float64[]
    tmp_B1 = rec_k ? zeros(Float64, m, m) : zeros(Float64, 0, 0)
    tmp_B2 = rec_k ? zeros(Float64, m, m) : zeros(Float64, 0, 0)

    for step in 1:nsteps
        h_mid = h0 + (step - 0.5) * dh
        idx = _fgy_index_at_height(h_mid, hres, treeT)
        F = tfgy.Fs[idx]
        G = tfgy.Gs[idx]
        Y = tfgy.Ys[idx]

        fill!(nA, z_T)
        @inbounds for z in 1:nextant
            s = z_T
            for k in 1:m
                s += max(Pik[k, z], z_T)
            end
            if s > z_T
                for k in 1:m
                    v = max(Pik[k, z], z_T) / s
                    nPik[k, z] = v
                    nA[k] += v
                end
            else
                for k in 1:m
                    nPik[k, z] = z_T
                end
            end
        end

        @inbounds for k in 1:m
            Yk = max(T(Y[k]), min_y_T)
            u_vec[k] = Y[k] > nA[k] ? clamp((Y[k] - nA[k]) / max(Yk, one_T), z_T, one_T) : z_T
        end

        @inbounds for l in 1:m
            Yl = max(max(T(Y[l]), nA[l]), min_y_T)
            for k in 1:m
                Yk = max(max(T(Y[k]), nA[k]), min_y_T)
                phi[k, l] = F[k, l] / (Yk * Yl)
                if k == l
                    R[k, l] = z_T
                else
                    raw_r = (F[k, l] * u_vec[k] + G[k, l]) / Yl
                    cap_r = nA[l] > 1e-12 ? max(Y[k] - nA[k], z_T) / (dh * nA[l]) : raw_r
                    R[k, l] = min(raw_r, cap_r)
                end
            end
        end
        @inbounds for k in 1:m
            s = z_T
            for l in 1:m
                l != k && (s += R[l, k])
            end
            R[k, k] = -s
        end

        # Strang splitting: half-step migration -> coalescent hazard & non-occurrence conditioning -> half-step migration
        # Unconditionally positive, probability-conserving, and consistent with Volz (2012) / Mueller et al. (2018) Eq. 2.
        P_half = _mat_exp_generic((0.5 * dh) .* R)
        mul!(dPik, P_half, nPik)

        fill!(nA, z_T)
        @inbounds for z in 1:nextant
            for k in 1:m
                nA[k] += dPik[k, z]
            end
        end

        dL = z_T
        @inbounds for z in 1:nextant
            s_col = sum(view(Pik, :, z))
            s_col <= z_T && continue
            sc_new = z_T
            for k in 1:m
                ckz = z_T
                for l in 1:m
                    phi_sym = phi[k, l] + phi[l, k]
                    rem_l = max(nA[l] - dPik[l, z], z_T)
                    ckz += phi_sym * rem_l
                end
                dL += 0.5 * dPik[k, z] * ckz
                # Coalescent non-occurrence conditioning: lineage survival weights state k by exp(-dh * c_{k,z})
                sw = exp(-dh * ckz)
                rec_k && (surv_vec[k] = Float64(sw))
                v = dPik[k, z] * sw
                dPik[k, z] = v
                sc_new += v
            end
            if sc_new > z_T
                inv_sc = one_T / sc_new
                for k in 1:m
                    dPik[k, z] *= inv_sc
                end
            end
            if rec_k
                mul!(tmp_B1, P_half, B_mats[z])
                for j in 1:m, k in 1:m
                    tmp_B1[k, j] *= surv_vec[k]
                end
                mul!(tmp_B2, P_half, tmp_B1)
                mx = maximum(tmp_B2)
                if mx > 0.0
                    inv_mx = 1.0 / mx
                    for j in 1:m, k in 1:m
                        B_mats[z][k, j] = max(0.0, tmp_B2[k, j] * inv_mx)
                    end
                else
                    B_mats[z] .= max.(0.0, tmp_B2)
                end
            end
        end

        mul!(Pik, P_half, dPik)
        Pik .= max.(Pik, z_T)
        L += dh * dL
    end
    return record_kernels ? (pik = Pik, L = L, B = B_mats) : (pik = Pik, L = L)
end

"""
    solveQAL(tfgy::TFGY, h0::Float64, h1::Float64, A0::AbstractVector{<:Real}, L0::Real=0.0; step_size_res::Real=10)

Solve transition matrix `Q(h0, h1)`, aggregate lineage counts `A(h1)`, and cumulative hazard `L`
under the `QL` approximation (ported from `phydynR/src/solveQALboost0.cpp` and fixed `dQAL-6.3.c`).
"""
function solveQAL(
    tfgy::TFGY{TF},
    h0::Float64,
    h1::Float64,
    A0::AbstractVector{TA},
    L0::Real = 0.0;
    step_size_res::Real = 10,
    min_y::Float64 = 1e-6
) where {TF<:Real, TA<:Real}
    T = promote_type(TF, TA, typeof(L0), Float64)
    m = length(A0)
    Q = Matrix{T}(I, m, m)
    A = Vector{T}(A0)
    Atotal = sum(A)
    L = T(L0)
    z_T = zero(T)
    one_T = one(T)
    min_y_T = T(min_y)
    if h1 <= h0 || Atotal <= z_T
        return (Q = Q, A = A, L = L)
    end
    hres = length(tfgy.times)
    treeT = abs(tfgy.times[1] - tfgy.times[end])
    dt_grid = hres > 1 ? abs(tfgy.times[2] - tfgy.times[1]) : (h1 - h0)
    # Also ensure substep resolves the fastest coalescent hazard across extant lineages
    idx0 = _fgy_index_at_height(0.5 * (h0 + h1), hres, treeT)
    max_coal = 0.0
    @inbounds for k in 1:m
        yk = max(_primal_val(tfgy.Ys[idx0][k]), min_y)
        r_k = 2.0 * _primal_val(tfgy.Fs[idx0][k, k]) / (yk * yk)
        r_k > max_coal && (max_coal = r_k)
    end
    nsteps_coal = clamp(ceil(Int, (h1 - h0) * max_coal * _primal_val(Atotal) * 2.0), 2, 200)
    nsteps = max(2, nsteps_coal, ceil(Int, (h1 - h0) / min(dt_grid / max(1.0, Float64(step_size_res)), (h1 - h0) / max(1.0, Float64(step_size_res)))))
    dh = (h1 - h0) / nsteps

    dQ = zeros(T, m, m)
    dA = zeros(T, m)
    pair_factor = Atotal > one_T ? ((Atotal - one_T) / Atotal) : z_T
    for step in 1:nsteps
        h_mid = h0 + (step - 0.5) * dh
        idx = _fgy_index_at_height(h_mid, hres, treeT)
        F = tfgy.Fs[idx]
        G = tfgy.Gs[idx]
        Y = tfgy.Ys[idx]

        sumA = sum(A)
        r = sumA > 1e-12 ? (Atotal / sumA) : one_T
        fill!(dA, z_T)
        fill!(dQ, z_T)
        dL = z_T
        @inbounds for k in 1:m
            Yk = max(T(Y[k]), min_y_T)
            ak = clamp(r * A[k] / Yk, z_T, one_T)
            for l in 1:m
                Yl = max(T(Y[l]), min_y_T)
                al = clamp(r * A[l] / Yl, z_T, one_T)
                if l != k
                    dA[k] += ((one_T - ak) * F[k, l] + G[k, l]) * al - ((one_T - al) * F[l, k] + G[l, k]) * ak
                    for z in 1:m
                        dQ[k, z] += (F[k, l] * (one_T - ak) + G[k, l]) * (Q[l, z] / Yl) - (F[l, k] * (one_T - al) + G[l, k]) * (Q[k, z] / Yk)
                    end
                    dL += max(ak * al * F[k, l], z_T)
                else
                    dL += max(pair_factor * ((r * A[k]) / Yk)^2 * F[k, k], z_T)
                end
            end
        end
        A .= max.(A .+ dh .* dA, z_T)
        Q .= max.(Q .+ dh .* dQ, z_T)
        for z in 1:m
            cs = sum(view(Q, :, z))
            if cs > z_T
                Q[:, z] ./= cs
            end
        end
        L += dh * dL
    end
    return (Q = Q, A = A, L = L)
end

"""
    solveQfwd0(tfgy::TFGY, m::Int, h1::Float64, h0::Float64; min_y::Float64=1.0) -> Matrix{Float64}

Solve forward-in-time transition matrix `Q` from height `h1` down to height `h0` (`h1 > h0`)
for ancestral character estimation `ace` (ported from `phydynR/src/dQfwd.cpp`).
"""
function solveQfwd0(
    tfgy::TFGY,
    m::Int,
    h1::Float64,
    h0::Float64;
    min_y::Float64 = 1.0
)::Matrix{Float64}
    Q = Matrix{Float64}(I, m, m)
    h1 <= h0 && return Q
    hres = length(tfgy.times)
    treeT = abs(tfgy.times[1] - tfgy.times[end])
    t0 = treeT - h1
    t1 = treeT - h0
    nsteps = max(10, min(100, ceil(Int, (t1 - t0) * 5.0)))
    dt = (t1 - t0) / nsteps
    R_fwd = zeros(Float64, m, m)

    for step in 1:nsteps
        t_mid = t0 + (step - 0.5) * dt
        h_mid = treeT - t_mid
        idx = _fgy_index_at_height(h_mid, hres, treeT)
        F = tfgy.Fs[idx]
        G = tfgy.Gs[idx]
        Y = tfgy.Ys[idx]
        death = tfgy.deaths[idx]
        fill!(R_fwd, 0.0)
        @inbounds for l in 1:m
            Yl = max(Y[l], min_y)
            out_sum = death[l] / Yl
            for k in 1:m
                if k != l
                    r_lk = (0.5 * F[l, k] + G[l, k]) / Yl
                    R_fwd[k, l] = r_lk
                    out_sum += r_lk
                end
            end
            R_fwd[l, l] = -out_sum
        end
        Q = exp(dt .* R_fwd) * Q
        Q .= max.(0.0, Q)
    end
    for z in 1:m
        cs = sum(view(Q, :, z))
        if cs > 0.0
            Q[:, z] ./= cs
        end
    end
    return Q
end

# Order concurrent internal nodes so daughters are processed before parents
function _new_nodes_order(nn::Vector{Int}, extantLines::Vector{Int}, bdt::DatedTree)
    length(nn) <= 1 && return nn
    o = Int[]
    nrep = 0
    avail = union(collect(1:bdt.n), extantLines)
    while length(o) < length(nn)
        for a in setdiff(nn, o)
            d1 = bdt.daughters[a, 1]
            d2 = bdt.daughters[a, 2]
            if (d1 in avail || d1 in o) && (d2 in avail || d2 in o)
                push!(o, a)
            end
        end
        nrep += 1
        if nrep > 1 + length(nn)
            o = copy(nn)
            break
        end
    end
    return o
end


@inline function _validate_sc_likelihood(likelihood::Symbol)
    if likelihood === :SC || likelihood === :PL2 || likelihood === :PL1 || likelihood === :QL
        return nothing
    end
    throw(ArgumentError("Unsupported structured coalescent likelihood=:$(likelihood). Expected one of :SC, :PL2, :PL1, or :QL."))
end

# Generic ForwardDiff-compatible structured coalescent log-likelihood evaluator (no mutation of bdt)
function _colik_pik_fgy_typed(
    bdt_in::DatedTree,
    tfgy::TFGY{T};
    timeOfOriginBoundaryCondition::Bool = true,
    maxHeight::Float64 = Inf,
    forgiveAgtY::Float64 = 1.0,
    AgtY_penalty::Float64 = 0.0,
    step_size_res::Real = 10,
    likelihood::Symbol = :PL2,
    finiteSizeCorrection::Bool = false,
    finite_sample_F::Bool = false,
    sampleStates::Union{Nothing,AbstractMatrix{<:Real}} = nothing,
    rtol::Float64 = 1e-4,
    atol::Float64 = 1e-6,
    min_y::Float64 = 1e-6,
    eventTimes::Union{Nothing,Vector{Float64}} = nothing,
    extantAtEvent_list::Union{Nothing,Vector{Vector{Int}}} = nothing,
    nodesAtHeight::Union{Nothing,Vector{Vector{Int}}} = nothing
) where {T<:Real}
    _validate_sc_likelihood(likelihood)
    t0 = tfgy.times[end]
    if min(bdt_in.maxHeight, maxHeight) > (bdt_in.maxSampleTime - t0) && timeOfOriginBoundaryCondition
        return T(-Inf)
    end

    hres = length(tfgy.times)
    treeT = abs(tfgy.times[1] - tfgy.times[end])
    get_fgy(h) = begin
        if (likelihood === :SC) && hres > 1
            t_eval = tfgy.times[1] - h
            if t_eval >= tfgy.times[1]
                return (F = tfgy.Fs[1], G = tfgy.Gs[1], Y = tfgy.Ys[1])
            elseif t_eval <= tfgy.times[hres]
                return (F = tfgy.Fs[hres], G = tfgy.Gs[hres], Y = tfgy.Ys[hres])
            end
            idx = clamp(searchsortedlast(tfgy.times, t_eval; rev = true), 1, hres - 1)
            t_hi = tfgy.times[idx]
            t_lo = tfgy.times[idx + 1]
            dt_cell = t_hi - t_lo
            w = dt_cell > 0.0 ? clamp((t_eval - t_lo) / dt_cell, 0.0, 1.0) : 1.0
            w1 = w
            w2 = 1.0 - w
            return (
                F = w1 .* tfgy.Fs[idx] .+ w2 .* tfgy.Fs[idx + 1],
                G = w1 .* tfgy.Gs[idx] .+ w2 .* tfgy.Gs[idx + 1],
                Y = w1 .* tfgy.Ys[idx] .+ w2 .* tfgy.Ys[idx + 1]
            )
        end
        ih = _fgy_index_at_height(h, hres, treeT)
        (F = tfgy.Fs[ih], G = tfgy.Gs[ih], Y = tfgy.Ys[ih])
    end

    ssts = sampleStates === nothing ? bdt_in.sampleStates : sampleStates
    size(ssts) == (bdt_in.n, bdt_in.m) ||
        throw(ArgumentError("sampleStates must have size ($(bdt_in.n), $(bdt_in.m)), got $(size(ssts))"))

    ntot = bdt_in.n + bdt_in.Nnode
    mstates = fill(T(NaN), bdt_in.m, ntot)
    @inbounds for j in 1:bdt_in.n, k in 1:bdt_in.m
        mstates[k, j] = T(ssts[j, k])
    end

    if eventTimes === nothing || extantAtEvent_list === nothing || nodesAtHeight === nothing
        et = sort!(unique(bdt_in.heights))
        if isfinite(maxHeight)
            filter!(h -> h <= maxHeight, et)
        end
        ext_list, nah = eventTimes2extant(et, bdt_in.heights, bdt_in.parentheight)
    else
        if isfinite(maxHeight) && !isempty(eventTimes) && eventTimes[end] > maxHeight + 1e-12
            throw(ArgumentError("Precomputed eventTimes exceed finite maxHeight ($maxHeight); recompute or omit eventTimes."))
        end
        et = eventTimes
        ext_list = extantAtEvent_list
        nah = nodesAtHeight
    end

    z_T = zero(T)
    one_T = one(T)
    L = z_T
    loglik = z_T

    for ih in 1:(length(et) - 1)
        h0 = et[ih]
        h1 = et[ih + 1]
        fgy = get_fgy(h1)
        extantLines = ext_list[ih]
        isempty(extantLines) && continue

        if likelihood === :QL
            A0 = vec(sum(view(mstates, :, extantLines); dims=2))
            qal = solveQAL(tfgy, h0, h1, A0, z_T; step_size_res=step_size_res)
            Q = qal.Q
            L += qal.L
            for u in extantLines
                col = Q * view(mstates, :, u)
                col = clamp.(col, z_T, one_T)
                s = sum(col)
                if s > z_T
                    mstates[:, u] .= col ./ s
                end
            end
        elseif (likelihood === :SC)
            pik0 = Matrix{T}(view(mstates, :, extantLines))
            pikl = solvePikSC(tfgy, h0, h1, pik0; rtol=rtol, atol=atol, min_y=min_y, finite_sample_F=finite_sample_F)
            mstates[:, extantLines] .= pikl.pik
            L += pikl.L
        else
            pik0 = hcat(view(mstates, :, extantLines), zeros(T, bdt_in.m))
            pikl = likelihood === :PL2 ?
                solvePikL1(tfgy, h0, h1, pik0, step_size_res) :
                solvePikL0(tfgy, h0, h1, pik0, step_size_res)
            pik1 = max.(pikl.pik[:, 1:length(extantLines)], z_T)
            for j in 1:length(extantLines)
                s = sum(view(pik1, :, j))
                if s > z_T
                    pik1[:, j] ./= s
                else
                    pik1[:, j] .= one_T / bdt_in.m
                end
            end
            mstates[:, extantLines] .= pik1
            L += pikl.L
        end

        newNodes = [u for u in nah[ih + 1] if u > bdt_in.n]
        A = vec(sum(view(mstates, :, extantLines); dims=2))
        if !(likelihood === :SC)
            YmA = sum(fgy.Y) - length(extantLines)
            if YmA < z_T
                if (length(extantLines) / bdt_in.n) > forgiveAgtY
                    L = T(Inf)
                else
                    L += L * abs(YmA) * AgtY_penalty
                end
            end
        end

        for alpha in _new_nodes_order(newNodes, extantLines, bdt_in)
            u = bdt_in.daughters[alpha, 1]
            v = bdt_in.daughters[alpha, 2]
            pa, corate = (likelihood === :SC) ?
                _update_alpha_sc(view(mstates, :, u), view(mstates, :, v), fgy.F, fgy.Y; min_y=min_y) :
                update_alpha0(view(mstates, :, u), view(mstates, :, v), fgy.F, fgy.Y, A)
            if isnan(L)
                L = T(Inf)
            end
            mstates[:, alpha] .= pa

            if corate <= z_T || !isfinite(corate) || !isfinite(L)
                return T(-Inf)
            end
            loglik += log(corate) - L
            if !isfinite(loglik)
                return T(-Inf)
            end
            if finiteSizeCorrection
                rco_finite_size_correction2!(alpha, pa, A, extantLines, mstates)
            end
            L = z_T
        end

        if !isempty(newNodes)
            L = z_T
        end
    end

    return loglik
end

"""
    colik_pik_fgy(bdt_in::DatedTree, tfgy::TFGY; kwargs...)

Compute the structured coalescent log-likelihood given a `DatedTree` and a `TFGY` demographic history
(ported from `phydynR/R/colik.pik0.R` and `colikModular.R`).
Supports `likelihood = :SC` (Volz 2012 marginal structured coalescent adaptive ODE),
`:PL2` (default), `:PL1`, and `:QL`, and generic element types
`TFGY{T}` (including `ForwardDiff.Dual`).
"""
function colik_pik_fgy(
    bdt_in::DatedTree,
    tfgy::TFGY{T};
    timeOfOriginBoundaryCondition::Bool = true,
    maxHeight::Float64 = Inf,
    forgiveAgtY::Float64 = 1.0,
    AgtY_penalty::Float64 = 0.0,
    returnTree::Bool = false,
    step_size_res::Real = 10,
    likelihood::Symbol = :PL2,
    finiteSizeCorrection::Bool = false,
    finite_sample_F::Bool = false,
    sampleStates::Union{Nothing,AbstractMatrix{<:Real}} = nothing,
    rtol::Float64 = 1e-4,
    atol::Float64 = 1e-6,
    min_y::Float64 = 1e-6,
    record_branch_kernels::Bool = false,
    eventTimes::Union{Nothing,Vector{Float64}} = nothing,
    extantAtEvent_list::Union{Nothing,Vector{Vector{Int}}} = nothing,
    nodesAtHeight::Union{Nothing,Vector{Vector{Int}}} = nothing
) where {T<:Real}
    _validate_sc_likelihood(likelihood)
    T_eff = sampleStates === nothing ? T : promote_type(T, eltype(sampleStates))
    if T_eff !== Float64
        returnTree && throw(ArgumentError("returnTree=true requires Float64 TFGY and sampleStates, got $T_eff"))
        tfgy_eff = T_eff === T ? tfgy : TFGY{T_eff}(
            tfgy.times,
            [Matrix{T_eff}(F) for F in tfgy.Fs],
            [Matrix{T_eff}(G) for G in tfgy.Gs],
            [Vector{T_eff}(Y) for Y in tfgy.Ys],
            [Vector{T_eff}(d) for d in tfgy.deaths],
            tfgy.demes
        )
        return _colik_pik_fgy_typed(
            bdt_in, tfgy_eff;
            timeOfOriginBoundaryCondition=timeOfOriginBoundaryCondition,
            maxHeight=maxHeight,
            forgiveAgtY=forgiveAgtY,
            AgtY_penalty=AgtY_penalty,
            step_size_res=step_size_res,
            likelihood=likelihood,
            finiteSizeCorrection=finiteSizeCorrection,
            finite_sample_F=finite_sample_F,
            sampleStates=sampleStates,
            rtol=rtol,
            atol=atol,
            min_y=min_y,
            eventTimes=eventTimes,
            extantAtEvent_list=extantAtEvent_list,
            nodesAtHeight=nodesAtHeight
        )
    end

    bdt = deepcopy(bdt_in)
    t0 = tfgy.times[end]
    ntot = bdt.n + bdt.Nnode
    B_branch = record_branch_kernels ? [Matrix{Float64}(I, bdt.m, bdt.m) for _ in 1:ntot] : Matrix{Float64}[]
    if min(bdt.maxHeight, maxHeight) > (bdt.maxSampleTime - t0) && timeOfOriginBoundaryCondition
        if returnTree
            return record_branch_kernels ? (loglik = -Inf, tree = bdt, B_branch = B_branch) : (loglik = -Inf, tree = bdt)
        end
        return -Inf
    end

    hres = length(tfgy.times)
    treeT = abs(tfgy.times[1] - tfgy.times[end])
    get_fgy(h) = begin
        if (likelihood === :SC) && hres > 1
            t_eval = tfgy.times[1] - h
            if t_eval >= tfgy.times[1]
                return (F = tfgy.Fs[1], G = tfgy.Gs[1], Y = tfgy.Ys[1])
            elseif t_eval <= tfgy.times[hres]
                return (F = tfgy.Fs[hres], G = tfgy.Gs[hres], Y = tfgy.Ys[hres])
            end
            idx = clamp(searchsortedlast(tfgy.times, t_eval; rev = true), 1, hres - 1)
            t_hi = tfgy.times[idx]
            t_lo = tfgy.times[idx + 1]
            dt_cell = t_hi - t_lo
            w = dt_cell > 0.0 ? clamp((t_eval - t_lo) / dt_cell, 0.0, 1.0) : 1.0
            w1 = w
            w2 = 1.0 - w
            return (
                F = w1 .* tfgy.Fs[idx] .+ w2 .* tfgy.Fs[idx + 1],
                G = w1 .* tfgy.Gs[idx] .+ w2 .* tfgy.Gs[idx + 1],
                Y = w1 .* tfgy.Ys[idx] .+ w2 .* tfgy.Ys[idx + 1]
            )
        end
        ih = _fgy_index_at_height(h, hres, treeT)
        (F = tfgy.Fs[ih], G = tfgy.Gs[ih], Y = tfgy.Ys[ih])
    end

    ssts_f = sampleStates === nothing ? bdt.sampleStates : Float64.(sampleStates)
    size(ssts_f) == (bdt.n, bdt.m) ||
        throw(ArgumentError("sampleStates must have size ($(bdt.n), $(bdt.m)), got $(size(ssts_f))"))
    fill!(bdt.lstates, NaN)
    bdt.lstates[:, 1:bdt.n] .= transpose(ssts_f)
    bdt.mstates .= bdt.lstates
    fill!(bdt.ustates, 0.0)

    if eventTimes === nothing || extantAtEvent_list === nothing || nodesAtHeight === nothing
        eventTimes = sort!(unique(bdt.heights))
        if isfinite(maxHeight)
            filter!(h -> h <= maxHeight, eventTimes)
        end
        extantAtEvent_list, nodesAtHeight = eventTimes2extant(eventTimes, bdt.heights, bdt.parentheight)
    elseif isfinite(maxHeight) && !isempty(eventTimes) && eventTimes[end] > maxHeight + 1e-12
        throw(ArgumentError("Precomputed eventTimes exceed finite maxHeight ($maxHeight); recompute or omit eventTimes."))
    end

    A_trace = Vector{Float64}[]
    empty!(bdt.lnS)
    empty!(bdt.lnr)
    empty!(bdt.ih)

    L = 0.0
    loglik = 0.0

    for ih in 1:(length(eventTimes) - 1)
        h0 = eventTimes[ih]
        h1 = eventTimes[ih + 1]
        fgy = get_fgy(h1)
        extantLines = extantAtEvent_list[ih]
        isempty(extantLines) && continue

        if likelihood === :QL
            A0 = vec(sum(view(bdt.mstates, :, extantLines); dims=2))
            qal = solveQAL(tfgy, h0, h1, A0, 0.0; step_size_res=step_size_res)
            Q = qal.Q
            L += qal.L
            for u in extantLines
                col = Q * view(bdt.mstates, :, u)
                col .= clamp.(col, 0.0, 1.0)
                s = sum(col)
                if s > 0.0
                    bdt.mstates[:, u] .= col ./ s
                end
                if record_branch_kernels
                    Bu = Q * B_branch[u]
                    mx = maximum(Bu)
                    B_branch[u] = mx > 0.0 ? max.(0.0, Bu ./ mx) : max.(0.0, Bu)
                end
            end
        elseif (likelihood === :SC)
            pik0 = Matrix{Float64}(view(bdt.mstates, :, extantLines))
            pikl = solvePikSC(tfgy, h0, h1, pik0; rtol=rtol, atol=atol, min_y=min_y,
                                  record_kernels=record_branch_kernels, finite_sample_F=finite_sample_F)
            bdt.mstates[:, extantLines] .= pikl.pik
            if record_branch_kernels
                for j in 1:length(extantLines)
                    u = extantLines[j]
                    Bu = pikl.B[j] * B_branch[u]
                    mx = maximum(Bu)
                    B_branch[u] = mx > 0.0 ? max.(0.0, Bu ./ mx) : max.(0.0, Bu)
                end
            end
            L += pikl.L
        else
            # PL2 or PL1 (append dummy column of zeros like phydynR's cbind(mstates[,extantLines], 0))
            pik0 = hcat(view(bdt.mstates, :, extantLines), zeros(Float64, bdt.m))
            pikl = likelihood === :PL2 ?
                solvePikL1(tfgy, h0, h1, pik0, step_size_res; record_kernels=record_branch_kernels) :
                solvePikL0(tfgy, h0, h1, pik0, step_size_res; record_kernels=record_branch_kernels)
            pik1 = max.(pikl.pik[:, 1:length(extantLines)], 0.0)
            for j in 1:length(extantLines)
                s = sum(view(pik1, :, j))
                if s > 0.0
                    pik1[:, j] ./= s
                else
                    pik1[:, j] .= 1.0 / bdt.m
                end
                if record_branch_kernels
                    u = extantLines[j]
                    Bu = pikl.B[j] * B_branch[u]
                    mx = maximum(Bu)
                    B_branch[u] = mx > 0.0 ? max.(0.0, Bu ./ mx) : max.(0.0, Bu)
                end
            end
            bdt.mstates[:, extantLines] .= pik1
            L += pikl.L
        end

        newNodes = [u for u in nodesAtHeight[ih + 1] if u > bdt.n]
        A = vec(sum(view(bdt.mstates, :, extantLines); dims=2))
        if !(likelihood === :SC)
            YmA = sum(fgy.Y) - length(extantLines)
            if YmA < 0.0
                if (length(extantLines) / bdt.n) > forgiveAgtY
                    L = Inf
                else
                    L += L * abs(YmA) * AgtY_penalty
                end
            end
        end

        for alpha in _new_nodes_order(newNodes, extantLines, bdt)
            u = bdt.daughters[alpha, 1]
            v = bdt.daughters[alpha, 2]
            pa, corate = (likelihood === :SC) ?
                _update_alpha_sc(view(bdt.mstates, :, u), view(bdt.mstates, :, v), fgy.F, fgy.Y; min_y=min_y) :
                update_alpha0(view(bdt.mstates, :, u), view(bdt.mstates, :, v), fgy.F, fgy.Y, A)
            bdt.coalescentRates[alpha] = corate
            if isnan(L)
                L = Inf
            end
            bdt.lstates[:, alpha] .= pa
            bdt.mstates[:, alpha] .= pa

            push!(A_trace, copy(A))
            push!(bdt.lnS, -L)
            push!(bdt.lnr, corate > 0.0 ? log(corate) : -Inf)
            push!(bdt.ih, h1)

            if corate <= 0.0 || !isfinite(corate) || !isfinite(L)
                if returnTree
                    return record_branch_kernels ? (loglik = -Inf, tree = bdt, B_branch = B_branch) : (loglik = -Inf, tree = bdt)
                end
                return -Inf
            end
            loglik += log(corate) - L
            if !isfinite(loglik)
                if returnTree
                    return record_branch_kernels ? (loglik = -Inf, tree = bdt, B_branch = B_branch) : (loglik = -Inf, tree = bdt)
                end
                return -Inf
            end
            if finiteSizeCorrection
                rco_finite_size_correction2!(alpha, pa, A, extantLines, bdt.mstates)
            end
            L = 0.0
        end

        if !isempty(newNodes)
            L = 0.0
        end
    end

    if !isempty(A_trace)
        bdt.A = reduce(vcat, [transpose(a) for a in A_trace])
    end

    if returnTree
        return record_branch_kernels ? (loglik = loglik, tree = bdt, B_branch = B_branch) : (loglik = loglik, tree = bdt)
    end
    return loglik
end

"""
    build_demographic_process(model::ModelFGY) -> Function

Build a `phydynR`-style demographic process callable `dm(theta, x0, t0, t1; res=1000)`
from a `Coalescent.jl` `ModelFGY`.
"""
function build_demographic_process(base_model::ModelFGY)
    function dm(
        theta::AbstractDict = Dict{String,Float64}(),
        x0::Union{Nothing,AbstractDict} = nothing,
        t0::Real = base_model.t0,
        t1::Real = base_model.tfin;
        res::Int = 1000,
        solver = Tsit5()
    )::TFGY
        T = Float64
        for (_, v) in theta
            T = promote_type(T, typeof(v))
        end
        if x0 !== nothing
            for (_, v) in x0
                T = promote_type(T, typeof(v))
            end
        end

        str_params = Dict{String, T}(k => T(v) for (k, v) in base_model.parameters)
        for (k, v) in theta
            str_params[String(k)] = T(v)
        end
        init_vals = Dict{String, T}(k => T(v) for (k, v) in base_model.initial)
        if x0 !== nothing
            for (k, v) in x0
                init_vals[String(k)] = T(v)
            end
        end

        sol = if T === Float64
            mod = deepcopy(base_model)
            mod.t0 = Float64(t0)
            mod.tfin = Float64(t1)
            for (k, v) in str_params
                mod.parameters[k] = v
            end
            for (k, v) in init_vals
                mod.initial[k] = v
            end
            solveodes(mod; solver=solver, res=res)
        else
            _solveodes_generic(base_model, str_params, init_vals, Float64(t0), Float64(t1); solver=solver, res=res)
        end

        all_vars = vcat(base_model.demes, base_model.nondemes)
        var_index = Dict(v => i for (i, v) in enumerate(all_vars))
        deme_index = Dict(d => i for (i, d) in enumerate(base_model.demes))
        sym_params = NamedTuple{Tuple(Symbol.(keys(str_params)))}(Tuple(values(str_params)))
        m = base_model.numberdemes

        times_rev = Float64[_primal_val(t) for t in reverse(sol.t)]
        nt = length(times_rev)
        Fs = Vector{Matrix{T}}(undef, nt)
        Gs = Vector{Matrix{T}}(undef, nt)
        Ys = Vector{Vector{T}}(undef, nt)
        deaths = Vector{Vector{T}}(undef, nt)
        z_T = zero(T)

        for (idx, t_val) in enumerate(times_rev)
            u = sol.u[nt - idx + 1]
            F = zeros(T, m, m)
            G = zeros(T, m, m)
            Y = T[_primal_val(u[i]) > 0.0 ? T(u[i]) : z_T for i in 1:m]
            D = zeros(T, m)
            for rxn in base_model.birthrxn
                r = T(_eval_rxn_rate(rxn, u, var_index, sym_params, str_params, t_val))
                _primal_val(r) > 0.0 && (F[deme_index[rxn.source], deme_index[rxn.recipient]] += r)
            end
            for rxn in base_model.migrationrxn
                r = T(_eval_rxn_rate(rxn, u, var_index, sym_params, str_params, t_val))
                _primal_val(r) > 0.0 && (G[deme_index[rxn.source], deme_index[rxn.recipient]] += r)
            end
            for rxn in base_model.deathrxn
                r = T(_eval_rxn_rate(rxn, u, var_index, sym_params, str_params, t_val))
                _primal_val(r) > 0.0 && (D[deme_index[rxn.source]] += r)
            end
            Fs[idx] = F
            Gs[idx] = G
            Ys[idx] = Y
            deaths[idx] = D
        end

        return TFGY{T}(times_rev, Fs, Gs, Ys, deaths, copy(base_model.demes))
    end
    return dm
end

"""
    colik(bdt::DatedTree, theta, dm::Function; x0=nothing, t0=0.0, res=1000, likelihood=:PL2, kwargs...)

Compute the `phydynR` structured coalescent log-likelihood (alias `colik_pik`).
"""
function colik(
    bdt::DatedTree,
    theta::AbstractDict,
    dm::Function;
    x0::Union{Nothing,AbstractDict} = nothing,
    t0::Real = 0.0,
    res::Int = 1000,
    timeOfOriginBoundaryCondition::Bool = true,
    maxHeight::Float64 = Inf,
    forgiveAgtY::Float64 = 1.0,
    AgtY_penalty::Float64 = 0.0,
    returnTree::Bool = false,
    step_size_res::Real = 10,
    likelihood::Symbol = :PL2,
    finiteSizeCorrection::Bool = false,
    rtol::Float64 = 1e-4,
    atol::Float64 = 1e-6,
    min_y::Float64 = 1e-6
)
    tfgy = dm(theta, x0, Float64(t0), bdt.maxSampleTime; res=res)
    return colik_pik_fgy(
        bdt, tfgy;
        timeOfOriginBoundaryCondition=timeOfOriginBoundaryCondition,
        maxHeight=maxHeight,
        forgiveAgtY=forgiveAgtY,
        AgtY_penalty=AgtY_penalty,
        returnTree=returnTree,
        step_size_res=step_size_res,
        likelihood=likelihood,
        finiteSizeCorrection=finiteSizeCorrection,
        rtol=rtol,
        atol=atol,
        min_y=min_y
    )
end

"""Alias for [`colik`](@ref), the demographic-process structured coalescent log-likelihood."""
const colik_pik = colik

"""
    ace(bdt::DatedTree, tfgy::TFGY; conditioned=true, likelihood=:PL2, kwargs...) -> DatedTree
    ace(bdt::DatedTree, theta::AbstractDict, dm::Function; x0=nothing, t0=0.0, res=1000, conditioned=true, likelihood=:PL2, kwargs...) -> DatedTree

Forward-backward Ancestral Character Estimation (`phydynR::ace`) under a structured
coalescent demographic model. Populates `bdt.acestates` (`m × (n + Nnode)`) with posterior
ancestral state probabilities at all nodes and `bdt.edge_joints` with exact per-branch
joint endpoint posteriors `P(X_p = k, X_c = l | data)`.

When `conditioned = true` (default), records coalescent-conditioned backward lineage
transition kernels `B_{c -> p}` during the bottom-up pass (`:SC`, `:PL2`, `:PL1`, or `:QL`)
and performs exact Pearl / Felsenstein backward–forward smoothing on the tree. When
`conditioned = false`, uses the legacy unconditioned `solveQfwd0` top-down pass.
"""
function ace(
    bdt_in::DatedTree,
    tfgy::TFGY;
    timeOfOriginBoundaryCondition::Bool = true,
    maxHeight::Float64 = Inf,
    forgiveAgtY::Float64 = 1.0,
    AgtY_penalty::Float64 = 1.0,
    step_size_res::Real = 10,
    likelihood::Symbol = :PL2,
    conditioned::Bool = true,
    finite_sample_F::Bool = false,
    rtol::Float64 = 1e-4,
    atol::Float64 = 1e-6,
    min_y::Float64 = 1e-6
)::DatedTree
    _validate_sc_likelihood(likelihood)
    m = bdt_in.m
    ntot = bdt_in.n + bdt_in.Nnode
    res_colik = colik_pik_fgy(
        bdt_in, tfgy;
        timeOfOriginBoundaryCondition=timeOfOriginBoundaryCondition,
        maxHeight=maxHeight,
        forgiveAgtY=forgiveAgtY,
        AgtY_penalty=AgtY_penalty,
        returnTree=true,
        step_size_res=step_size_res,
        likelihood=likelihood,
        finite_sample_F=finite_sample_F,
        rtol=rtol,
        atol=atol,
        min_y=min_y,
        record_branch_kernels=conditioned
    )
    bdt = res_colik.tree

    hres = length(tfgy.times)
    treeT = abs(tfgy.times[1] - tfgy.times[end])
    get_fgy(h) = begin
        if (likelihood === :SC) && hres > 1
            t_eval = tfgy.times[1] - h
            if t_eval >= tfgy.times[1]
                return (F = tfgy.Fs[1], G = tfgy.Gs[1], Y = tfgy.Ys[1])
            elseif t_eval <= tfgy.times[hres]
                return (F = tfgy.Fs[hres], G = tfgy.Gs[hres], Y = tfgy.Ys[hres])
            end
            idx = clamp(searchsortedlast(tfgy.times, t_eval; rev = true), 1, hres - 1)
            t_hi = tfgy.times[idx]
            t_lo = tfgy.times[idx + 1]
            dt_cell = t_hi - t_lo
            w = dt_cell > 0.0 ? clamp((t_eval - t_lo) / dt_cell, 0.0, 1.0) : 1.0
            w1 = w
            w2 = 1.0 - w
            return (
                F = w1 .* tfgy.Fs[idx] .+ w2 .* tfgy.Fs[idx + 1],
                G = w1 .* tfgy.Gs[idx] .+ w2 .* tfgy.Gs[idx + 1],
                Y = w1 .* tfgy.Ys[idx] .+ w2 .* tfgy.Ys[idx + 1]
            )
        end
        ih = _fgy_index_at_height(h, hres, treeT)
        (F = tfgy.Fs[ih], G = tfgy.Gs[ih], Y = tfgy.Ys[ih])
    end

    nedges = size(bdt.tree.edge, 1)
    edge_joints = [zeros(Float64, m, m) for _ in 1:nedges]
    child_to_edge = zeros(Int, ntot)
    for e in 1:nedges
        child_to_edge[bdt.tree.edge[e, 2]] = e
    end

    lstates = bdt.lstates
    acestates = fill(NaN, size(lstates))
    root = bdt.n + 1

    if conditioned
        B_branch = res_colik.B_branch
        p_root = copy(view(lstates, :, root))
        sr = sum(p_root)
        if sr > 0.0 && isfinite(sr)
            p_root .= max.(0.0, p_root) ./ sr
        else
            fill!(p_root, 1.0 / m)
        end
        acestates[:, root] .= p_root

        stack = Int[root]
        T_coal = zeros(Float64, m, m)
        S_mat = zeros(Float64, m, m)
        while !isempty(stack)
            p = pop!(stack)
            pp = view(acestates, :, p)
            fgy = get_fgy(bdt.heights[p])
            F = fgy.F
            Y = fgy.Y
            is_diag_F = true
            @inbounds for j in 1:m, i in 1:m
                if i != j && F[i, j] > 0.0
                    is_diag_F = false
                    break
                end
            end

            d1 = bdt.daughters[p, 1]
            d2 = bdt.daughters[p, 2]
            for d_idx in 1:2
                c = d_idx == 1 ? d1 : d2
                c <= 0 && continue
                sib = d_idx == 1 ? d2 : d1

                if !is_diag_F && sib > 0
                    pc_top = view(bdt.mstates, :, c)
                    ps_top = view(bdt.mstates, :, sib)
                    fill!(T_coal, 0.0)
                    @inbounds for k in 1:m
                        Yk = max(Y[k], 1e-6)
                        sib_rec = 0.0
                        for l in 1:m
                            Yl = max(Y[l], 1e-6)
                            sib_rec += F[k, l] * (ps_top[l] / Yl)
                        end
                        w_sum = 0.0
                        for j in 1:m
                            Yj = max(Y[j], 1e-6)
                            wj = (j == k ? (pc_top[k] / Yk) * sib_rec : 0.0) +
                                 (ps_top[k] / Yk) * F[k, j] * (pc_top[j] / Yj)
                            wj = max(0.0, wj)
                            T_coal[j, k] = wj
                            w_sum += wj
                        end
                        if w_sum > 0.0 && isfinite(w_sum)
                            inv_ws = 1.0 / w_sum
                            for j in 1:m
                                T_coal[j, k] *= inv_ws
                            end
                        else
                            T_coal[k, k] = 1.0
                        end
                    end
                end

                B = B_branch[c]
                mc = view(lstates, :, c)
                mc_valid = !any(isnan, mc) && sum(mc) > 0.0
                @inbounds for j in 1:m
                    denom = 0.0
                    for l in 1:m
                        v = mc_valid ? max(0.0, B[j, l] * max(0.0, mc[l])) : max(0.0, B[j, l])
                        S_mat[j, l] = v
                        denom += v
                    end
                    if denom > 0.0 && isfinite(denom)
                        inv_d = 1.0 / denom
                        for l in 1:m
                            S_mat[j, l] *= inv_d
                        end
                    elseif mc_valid
                        sm = sum(mc)
                        for l in 1:m
                            S_mat[j, l] = max(0.0, mc[l]) / sm
                        end
                    else
                        for l in 1:m
                            S_mat[j, l] = 1.0 / m
                        end
                    end
                end

                joint_pc = zeros(Float64, m, m)
                if is_diag_F || sib <= 0
                    @inbounds for k in 1:m
                        pk = pp[k]
                        pk <= 0.0 && continue
                        for l in 1:m
                            joint_pc[k, l] = pk * S_mat[k, l]
                        end
                    end
                else
                    @inbounds for k in 1:m
                        pk = pp[k]
                        pk <= 0.0 && continue
                        for l in 1:m
                            acc = 0.0
                            for j in 1:m
                                acc += T_coal[j, k] * S_mat[j, l]
                            end
                            joint_pc[k, l] = pk * acc
                        end
                    end
                end
                sj = sum(joint_pc)
                if sj > 0.0 && isfinite(sj)
                    joint_pc ./= sj
                end
                e_idx = child_to_edge[c]
                if e_idx > 0
                    edge_joints[e_idx] = joint_pc
                end

                @inbounds for l in 1:m
                    s_col = 0.0
                    for k in 1:m
                        s_col += joint_pc[k, l]
                    end
                    acestates[l, c] = max(0.0, s_col)
                end
                sc = sum(view(acestates, :, c))
                if sc > 0.0 && isfinite(sc)
                    acestates[:, c] ./= sc
                elseif mc_valid
                    acestates[:, c] .= mc ./ sum(mc)
                else
                    acestates[:, c] .= 1.0 / m
                end

                if c > bdt.n
                    push!(stack, c)
                end
            end
        end

        bdt.acestates = acestates
        bdt.edge_joints = edge_joints
        return bdt
    end

    # Legacy unconditioned forward-pass ACE using solveQfwd0
    eventTimes = sort!(unique(bdt.heights))
    if isfinite(maxHeight)
        filter!(h -> h <= maxHeight, eventTimes)
    end
    extantAtEvent_list, nodesAtHeight = eventTimes2extant(eventTimes, bdt.heights, bdt.parentheight)

    function _daughter_transmission_prior(F_mat::AbstractMatrix{Float64}, p_parent::AbstractVector{Float64})
        x_rec = zeros(Float64, m)
        for k in 1:m
            pk = p_parent[k]
            pk <= 0.0 && continue
            row_sum = 0.0
            for l in 1:m
                row_sum += F_mat[k, l]
            end
            if row_sum > 0.0
                inv_rs = pk / row_sum
                for l in 1:m
                    x_rec[l] += F_mat[k, l] * inv_rs
                end
            else
                x_rec[k] += pk
            end
        end
        sx = sum(x_rec)
        x_rec = sx > 0.0 ? (x_rec ./ sx) : copy(p_parent)
        return 0.5 .* (x_rec .+ p_parent)
    end

    acestates[:, root] .= lstates[:, root]
    fgy_root = get_fgy(maximum(bdt.heights))
    x = _daughter_transmission_prior(fgy_root.F, acestates[:, root])
    for d_idx in 1:2
        c = bdt.daughters[root, d_idx]
        if c > 0
            acestates[:, c] .= x
        end
    end

    for ih in length(eventTimes):-1:2
        h1 = eventTimes[ih]
        h0 = eventTimes[ih - 1]
        extantLines = extantAtEvent_list[ih - 1]
        nodes_h0 = nodesAtHeight[ih - 1]

        if h1 > h0 && !isempty(extantLines)
            QQ = solveQfwd0(tfgy, m, h1, h0; min_y = ((likelihood === :SC) ? min_y : 1.0))
            acestates[:, extantLines] .= QQ * view(acestates, :, extantLines)
        end

        fgy = get_fgy(h0)
        for u in nodes_h0
            xu = acestates[:, u] .* lstates[:, u]
            sxu = sum(xu)
            if sxu > 0.0 && isfinite(sxu)
                acestates[:, u] .= xu ./ sxu
            elseif !any(isnan, view(lstates, :, u))
                acestates[:, u] .= lstates[:, u]
            end
            v0 = bdt.daughters[u, 1]
            v1 = bdt.daughters[u, 2]
            xd = _daughter_transmission_prior(fgy.F, acestates[:, u])
            v0 > 0 && (acestates[:, v0] .= xd)
            v1 > 0 && (acestates[:, v1] .= xd)
        end
    end

    for e in 1:nedges
        p = bdt.tree.edge[e, 1]
        c = bdt.tree.edge[e, 2]
        pp = acestates[:, p]
        pc = acestates[:, c]
        if all(!isnan, pp) && all(!isnan, pc)
            edge_joints[e] = pp * transpose(pc)
        end
    end

    bdt.acestates = acestates
    bdt.edge_joints = edge_joints
    return bdt
end

function ace(
    bdt_in::DatedTree,
    theta::AbstractDict,
    dm::Function;
    x0::Union{Nothing,AbstractDict} = nothing,
    t0::Real = 0.0,
    res::Int = 1000,
    timeOfOriginBoundaryCondition::Bool = true,
    maxHeight::Float64 = Inf,
    forgiveAgtY::Float64 = 1.0,
    AgtY_penalty::Float64 = 1.0,
    step_size_res::Real = 10,
    likelihood::Symbol = :PL2,
    conditioned::Bool = true,
    rtol::Float64 = 1e-4,
    atol::Float64 = 1e-6,
    min_y::Float64 = 1e-6
)::DatedTree
    tfgy = dm(theta, x0, Float64(t0), bdt_in.maxSampleTime; res=res)
    return ace(
        bdt_in, tfgy;
        timeOfOriginBoundaryCondition=timeOfOriginBoundaryCondition,
        maxHeight=maxHeight,
        forgiveAgtY=forgiveAgtY,
        AgtY_penalty=AgtY_penalty,
        step_size_res=step_size_res,
        likelihood=likelihood,
        conditioned=conditioned,
        rtol=rtol,
        atol=atol,
        min_y=min_y
    )
end

# ==============================================================================
# phyland: Equilibrium Structured Island Coalescent ML & Ancestral Reconstruction
# (ported from https://github.com/emvolz-phylodynamics/phyland/blob/master/R/pgy.R)
# ==============================================================================

"""
    gen_island_model(demes::Vector{String}; xF::Float64=1e4, rate_mode::Symbol=:backward) -> Function

Generate an equilibrium structured island demographic process `dm(theta, x0, t0, t1; res=10)`
(ported from `phyland::.gen.island.model`).
- `rate_mode = :backward` (default): `theta` contains `"Ne1".."Nem"` and backward migration rates
  `"mu{l}{k}"` (`k != l`, backward `l -> k` = forward `k -> l`), mapping to `g[k, l] = y[l] * mu_{l->k}`.
- `rate_mode = :forward`: `theta` contains `"Ne1".."Nem"` and forward per-source migration rates
  `"f{a}{b}"` (`a != b`, forward `a -> b`), mapping to `g[a, b] = y[a] * f_{a->b}`
  (so backward rate `g[a, b] / y[b] = f_{a->b} * Ne_a / Ne_b`).
Supports generic `Real` values in `theta` (including `ForwardDiff.Dual`).
"""
function gen_island_model(
    demes::Vector{String};
    xF::Float64 = 1e4,
    rate_mode::Symbol = :backward
)
    rate_mode in (:backward, :forward) || throw(ArgumentError("Unsupported rate_mode: $rate_mode (expected :backward or :forward)"))
    m = length(demes)
    function dm_island(
        theta::AbstractDict,
        x0 = nothing,
        t0::Real = 0.0,
        t1::Real = 1.0;
        res::Int = 10
    )::TFGY
        T = Float64
        for v in values(theta)
            T = promote_type(T, typeof(v))
        end
        z_T = zero(T)
        ne_floor = T(1e-8)
        times = collect(reverse(range(Float64(t0), Float64(t1); length=res)))
        b = zeros(T, m, m)
        y = zeros(T, m)
        for k in 1:m
            nek = max(T(theta["Ne$k"]), ne_floor)
            b[k, k] = nek * (xF * xF / 2.0)
            y[k] = nek * xF
        end
        g = zeros(T, m, m)
        if rate_mode === :backward
            for k in 1:m, l in 1:m
                if k != l
                    mukl = T(get(theta, "mu$(l)$(k)", z_T))
                    g[k, l] = y[l] * max(mukl, z_T)
                end
            end
        else
            for a in 1:m, b_idx in 1:m
                if a != b_idx
                    fab = T(get(theta, "f$(a)$(b_idx)", z_T))
                    g[a, b_idx] = y[a] * max(fab, z_T)
                end
            end
        end
        Fs = [copy(b) for _ in 1:res]
        Gs = [copy(g) for _ in 1:res]
        Ys = [copy(y) for _ in 1:res]
        deaths = [zeros(T, m) for _ in 1:res]
        return TFGY{T}(times, Fs, Gs, Ys, deaths, copy(demes))
    end
    return dm_island
end

"""
    tips2states(tips::Vector{String}; delimiter::String="_", index::Union{Nothing,Int}=nothing, regex::Union{Nothing,Regex}=nothing)

Extract deme names and sample-state indicator matrix `ssts` (`n × m`) from tip labels
(ported from `phyland::.tips2states`).
"""
function tips2states(
    tips::Vector{String};
    delimiter::String = "_",
    index::Union{Nothing,Int} = nothing,
    regex::Union{Nothing,Regex} = nothing
)
    tipstates = String[]
    for t in tips
        if regex !== nothing
            m = match(regex, t)
            m === nothing && error("Regex did not match tip label: $t")
            push!(tipstates, String(m.match))
        else
            parts = split(t, delimiter)
            idx = index === nothing ? length(parts) : index
            push!(tipstates, String(parts[clamp(idx, 1, length(parts))]))
        end
    end
    demes = sort!(unique(tipstates))
    m = length(demes)
    ssts = zeros(Float64, length(tips), m)
    for (i, ts) in enumerate(tipstates)
        k = findfirst(==(ts), demes)
        ssts[i, k] = 1.0
    end
    return (ssts = ssts, demes = demes, m = m, tipstates = tipstates)
end

"""
    PhylandFit

Island-model inference result from [`phylandml`](@ref). Contains natural-scale
`coef`, fitted `logcoef` and `param_names`, `loglik` (log-likelihood, or log-posterior
when `prior` is provided), `demes`, migration `design`, an ancestral-state table `ace`,
the reconstructed `bdt`, and `expected_jumps` (sums of endpoint posterior products,
not stochastic-mapping jump counts).
"""
struct PhylandFit
    coef::Dict{String,Float64}
    logcoef::Vector{Float64}
    param_names::Vector{String}
    loglik::Float64
    demes::Vector{String}
    design::Matrix{Int}
    ace::DataFrame
    bdt::DatedTree
    expected_jumps::Matrix{Float64}
    rate_mode::Symbol
    converged::Bool
end

PhylandFit(coef, logcoef, param_names, loglik, demes, design, ace, bdt, expected_jumps) =
    PhylandFit(coef, logcoef, param_names, loglik, demes, design, ace, bdt, expected_jumps, :backward, true)

"""
    PhylandProfile

Result from [`confint_phylandml`](@ref): parameter name `param`, natural-scale
interval `ci`, log-parameter `grid`, log-likelihoods `ll`, and table `sumdat`.
"""
struct PhylandProfile
    param::String
    ci::Tuple{Float64,Float64}
    grid::Vector{Float64}
    ll::Vector{Float64}
    sumdat::DataFrame
end

# Weakly informative Gaussian log-prior on log(Ne) and log(migration rates)
function _phyland_logprior(
    log_par::AbstractVector{T},
    m::Int,
    prior::Union{Nothing,NamedTuple}
) where {T<:Real}
    prior === nothing && return zero(T)
    lp = zero(T)
    ne_mean = Float64(get(prior, :log_ne_mean, 1.0))
    ne_sd = Float64(get(prior, :log_ne_sd, 2.0))
    rate_mean = Float64(get(prior, :log_rate_mean, -2.3))
    rate_sd = Float64(get(prior, :log_rate_sd, 1.25))
    if isfinite(ne_sd) && ne_sd > 0.0
        c_ne = -0.5 * log(2.0 * pi) - log(ne_sd)
        inv_var_ne = 1.0 / (ne_sd * ne_sd)
        for k in 1:m
            d = log_par[k] - ne_mean
            lp += c_ne - 0.5 * d * d * inv_var_ne
        end
    end
    if isfinite(rate_sd) && rate_sd > 0.0
        c_rate = -0.5 * log(2.0 * pi) - log(rate_sd)
        inv_var_rate = 1.0 / (rate_sd * rate_sd)
        for j in (m + 1):length(log_par)
            d = log_par[j] - rate_mean
            lp += c_rate - 0.5 * d * d * inv_var_rate
        end
    end
    return lp
end

# Unpack log-scale parameter vector into theta Dict{String,T} for gen_island_model
function _phyland_unpack_theta(
    log_par::AbstractVector{T},
    m::Int,
    design::Matrix{Int},
    id_to_pos::Dict{Int,Int},
    rate_mode::Symbol
) where {T<:Real}
    d = Dict{String,T}()
    ne_lo = T(-15.0)
    ne_hi = T(15.0)
    r_lo = T(-15.0)
    r_hi = T(10.0)
    z_T = zero(T)
    for k in 1:m
        d["Ne$k"] = exp(clamp(log_par[k], ne_lo, ne_hi))
    end
    if rate_mode === :backward
        for k in 1:m, l in 1:m
            if k != l
                id = design[k, l]
                if id <= 0
                    d["mu$(k)$(l)"] = z_T
                else
                    pos = id_to_pos[id]
                    d["mu$(k)$(l)"] = exp(clamp(log_par[m + pos], r_lo, r_hi))
                end
            end
        end
    else
        for a in 1:m, b in 1:m
            if a != b
                id = design[a, b]
                if id <= 0
                    d["f$(a)$(b)"] = z_T
                else
                    pos = id_to_pos[id]
                    d["f$(a)$(b)"] = exp(clamp(log_par[m + pos], r_lo, r_hi))
                end
            end
        end
    end
    return d
end

function _phyland_precompute_events(bdt::DatedTree; maxHeight::Float64 = Inf)
    et = sort!(unique(bdt.heights))
    if isfinite(maxHeight)
        filter!(h -> h <= maxHeight, et)
    end
    ext_list, nah = eventTimes2extant(et, bdt.heights, bdt.parentheight)
    return (eventTimes = et, extantAtEvent_list = ext_list, nodesAtHeight = nah)
end

# Fast unified island log-likelihood evaluator supporting ForwardDiff.Dual and exact :SC fast path
function _phyland_eval_island_ll(
    bdt::DatedTree,
    log_par::AbstractVector{T},
    m::Int,
    design::Matrix{Int},
    id_to_pos::Dict{Int,Int},
    rate_mode::Symbol,
    dm::Function,
    t0::Float64,
    t1::Float64,
    precomp::NamedTuple;
    likelihood::Symbol = :PL2,
    step_size_res::Real = 10
) where {T<:Real}
    if (likelihood === :SC)
        ne_lo, ne_hi = T(-15.0), T(15.0)
        r_lo, r_hi = T(-15.0), T(10.0)
        Ne_vec = [exp(clamp(log_par[k], ne_lo, ne_hi)) for k in 1:m]
        m_back = zeros(T, m, m)
        if rate_mode === :backward
            for k in 1:m, l in 1:m
                if k != l
                    id = design[k, l]
                    if id > 0
                        m_back[k, l] = exp(clamp(log_par[m + id_to_pos[id]], r_lo, r_hi))
                    end
                end
            end
        else
            for a in 1:m, b in 1:m
                if a != b
                    id = design[a, b]
                    if id > 0
                        fab = exp(clamp(log_par[m + id_to_pos[id]], r_lo, r_hi))
                        m_back[b, a] = fab * (Ne_vec[a] / Ne_vec[b])
                    end
                end
            end
        end
        return sc_colik(
            bdt, Ne_vec, m_back;
            eventTimes = precomp.eventTimes,
            extantAtEvent_list = precomp.extantAtEvent_list,
            nodesAtHeight = precomp.nodesAtHeight
        )
    end
    th = _phyland_unpack_theta(log_par, m, design, id_to_pos, rate_mode)
    tfgy = dm(th, nothing, t0, t1; res=10)
    return _colik_pik_fgy_typed(
        bdt, tfgy;
        timeOfOriginBoundaryCondition=true,
        maxHeight=Inf,
        forgiveAgtY=1.0,
        AgtY_penalty=0.0,
        step_size_res=step_size_res,
        likelihood=likelihood,
        eventTimes=precomp.eventTimes,
        extantAtEvent_list=precomp.extantAtEvent_list,
        nodesAtHeight=precomp.nodesAtHeight
    )
end

function _phyland_optimize_stage(
    bdt::DatedTree,
    dm::Function,
    design::Matrix{Int},
    mig_ids::Vector{Int},
    x0_in::Vector{Float64},
    t0::Float64,
    t1::Float64,
    precomp::NamedTuple;
    likelihood::Symbol = :PL2,
    rate_mode::Symbol = :backward,
    prior::Union{Nothing,NamedTuple} = nothing,
    optimizer::Symbol = :lbfgs,
    use_autodiff::Bool = true,
    maxiters::Int = 300,
    step_size_res::Real = 10
)
    m = bdt.m
    n_mig = length(mig_ids)
    npar = m + n_mig
    id_to_pos = Dict(id => i for (i, id) in enumerate(mig_ids))

    function neg_lpost(log_par::AbstractVector{T}) where {T<:Real}
        ll = _phyland_eval_island_ll(
            bdt, log_par, m, design, id_to_pos, rate_mode, dm, t0, t1, precomp;
            likelihood=likelihood, step_size_res=step_size_res
        )
        lp = _phyland_logprior(log_par, m, prior)
        val = -(ll + lp)
        return isfinite(_primal_val(val)) ? val : T(1e12)
    end

    if optimizer === :neldermead
        opt = optimize(x -> Float64(neg_lpost(x)), x0_in, NelderMead(), Optim.Options(iterations=maxiters))
        return (best_log = copy(Optim.minimizer(opt)), best_val = -Optim.minimum(opt), converged = Optim.converged(opt))
    elseif optimizer !== :lbfgs
        throw(ArgumentError("Unsupported optimizer: $optimizer (expected :lbfgs or :neldermead)"))
    end

    lower = vcat(fill(-10.0, m), fill(-12.0, n_mig))
    upper = vcat(fill(10.0, m), fill(6.0, n_mig))
    for i in 1:npar
        if x0_in[i] <= lower[i] + 0.05
            lower[i] = max(i <= m ? -14.5 : -14.5, x0_in[i] - 0.5)
        end
        if x0_in[i] >= upper[i] - 0.05
            upper[i] = min(i <= m ? 14.5 : 9.5, x0_in[i] + 0.5)
        end
    end
    x0 = clamp.(x0_in, lower .+ 1e-3, upper .- 1e-3)
    f0 = Float64(neg_lpost(x0))

    chunk_sz = min(npar, 10)
    ad_cfg = use_autodiff ? ForwardDiff.GradientConfig(neg_lpost, x0, ForwardDiff.Chunk{chunk_sz}()) : nothing
    ad_res = use_autodiff ? ForwardDiff.DiffResults.GradientResult(x0) : nothing

    function fd_grad!(G::AbstractVector{Float64}, x::AbstractVector{Float64})
        h = 1e-5
        xp = copy(x)
        xm = copy(x)
        for i in 1:npar
            step_i = min(h, 0.5 * (upper[i] - x[i]), 0.5 * (x[i] - lower[i]))
            step_i = max(step_i, 1e-7)
            xp[i] = x[i] + step_i
            xm[i] = x[i] - step_i
            fp = Float64(neg_lpost(xp))
            fm = Float64(neg_lpost(xm))
            g_i = (fp - fm) / (2.0 * step_i)
            G[i] = isfinite(g_i) ? g_i : 0.0
            xp[i] = x[i]
            xm[i] = x[i]
        end
        return G
    end

    function fg!(F, G, x)
        if G !== nothing
            if use_autodiff
                try
                    ForwardDiff.gradient!(ad_res, neg_lpost, x, ad_cfg)
                    val = Float64(ForwardDiff.DiffResults.value(ad_res))
                    grad = ForwardDiff.DiffResults.gradient(ad_res)
                    if isfinite(val) && all(isfinite, grad)
                        G .= grad
                        return F !== nothing ? val : nothing
                    end
                catch
                    # Fall through to finite differences
                end
            end
            val = Float64(neg_lpost(x))
            fd_grad!(G, x)
            return F !== nothing ? (isfinite(val) ? val : 1e12) : nothing
        end
        if F !== nothing
            val = Float64(neg_lpost(x))
            return isfinite(val) ? val : 1e12
        end
        return nothing
    end

    best_log = copy(x0)
    best_neg = f0
    conv = false
    try
        opt = optimize(
            Optim.NLSolversBase.only_fg!(fg!),
            lower,
            upper,
            x0,
            Fminbox(LBFGS()),
            Optim.Options(
                iterations = maxiters,
                outer_iterations = 10,
                g_tol = 1e-5,
                f_reltol = 1e-8
            )
        )
        cand_log = copy(Optim.minimizer(opt))
        cand_neg = Float64(neg_lpost(cand_log))
        if isfinite(cand_neg) && cand_neg <= best_neg
            best_log = cand_log
            best_neg = cand_neg
            conv = Optim.converged(opt)
        end
    catch
        opt_fb = optimize(x -> Float64(neg_lpost(x)), x0, NelderMead(), Optim.Options(iterations=maxiters))
        cand_log = copy(Optim.minimizer(opt_fb))
        cand_neg = Float64(neg_lpost(cand_log))
        if isfinite(cand_neg) && cand_neg <= best_neg
            best_log = cand_log
            best_neg = cand_neg
            conv = Optim.converged(opt_fb)
        end
    end
    return (best_log = best_log, best_val = -best_neg, converged = conv)
end

"""
    phylandml(tree::PhyloTree; delimiter="_", index=nothing, regex=nothing, design=nothing,
              start_migrate=NaN, start_Ne=NaN, minBL=1e-6, likelihood=:PL2, maxiters=300,
              rate_mode=:backward, prior=nothing, optimizer=:lbfgs,
              hierarchical_init=true, use_autodiff=true) -> PhylandFit

Maximum likelihood or MAP inference of effective population sizes `Ne_k` and migration rates
between demes, plus ancestral character estimation (`ace`) (ported and extended from `phyland::phylandml`).

Keywords:
- `rate_mode`: `:backward` (default, backward per-destination rates `mu_{l->k}`) or `:forward`
  (forward per-source rates `f_{a->b}`, mapping to `g[a,b] = y[a] * f_{a->b}`).
- `prior`: `nothing` (pure MLE) or a `NamedTuple` specifying Gaussian priors on log-parameters, e.g.
  `(log_ne_mean=1.0, log_ne_sd=2.0, log_rate_mean=-2.3, log_rate_sd=1.25)`.
- `optimizer`: `:lbfgs` (default, box-constrained `Fminbox(LBFGS())` with exact `ForwardDiff` gradients)
  or `:neldermead` (legacy derivative-free simplex).
- `hierarchical_init`: when `true` (default) and `design` has multiple free migration rates,
  warm-starts progressively from equal -> symmetric -> target `design`.
- `use_autodiff`: when `true` (default), computes exact `ForwardDiff` gradients for `:lbfgs`.
"""
function phylandml(
    tree_in::PhyloTree;
    delimiter::String = "_",
    index::Union{Nothing,Int} = nothing,
    regex::Union{Nothing,Regex} = nothing,
    design::Union{Nothing,Matrix{Int}} = nothing,
    start_migrate::Float64 = NaN,
    start_Ne::Float64 = NaN,
    minBL::Float64 = 1e-6,
    likelihood::Symbol = :PL2,
    maxiters::Int = 300,
    rate_mode::Symbol = :backward,
    prior::Union{Nothing,NamedTuple} = nothing,
    optimizer::Symbol = :lbfgs,
    hierarchical_init::Bool = true,
    use_autodiff::Bool = true,
    conditioned_ace::Bool = true,
    jump_method::Symbol = :vanloan,
    n_restarts::Int = 1
)::PhylandFit
    jump_method in (:vanloan, :endpoint) ||
        throw(ArgumentError("jump_method must be :vanloan or :endpoint, got :$jump_method"))
    bt = collapse_singletons(tree_in)
    tts = tips2states(bt.tip_label; delimiter=delimiter, index=index, regex=regex)
    demes = tts.demes
    m = tts.m
    bdt = DatedTree(bt; sampleStates=tts.ssts, demes=demes, minEdgeLength=minBL)
    dm = gen_island_model(demes; rate_mode=rate_mode)

    if design === nothing
        design = reshape(collect(1:(m * m)), m, m)
    else
        design = copy(design)
    end
    for k in 1:m
        design[k, k] = 0
    end

    mig_ids = sort!(unique([design[k, l] for k in 1:m for l in 1:m if k != l && design[k, l] > 0]))
    id_to_pos = Dict(id => i for (i, id) in enumerate(mig_ids))
    ne_names = ["Ne$k" for k in 1:m]
    mig_names = ["migrate$id" for id in mig_ids]
    pnames = vcat(ne_names, mig_names)

    Ne0 = isnan(start_Ne) ? max(0.1, bdt.maxHeight / (2.0 * m)) : start_Ne
    mig0 = isnan(start_migrate) ? max(0.01, (bdt.maxHeight / 100.0) / m) : start_migrate
    theta0_log = vcat(fill(log(Ne0), m), fill(log(mig0), length(mig_ids)))

    t1 = bdt.maxSampleTime
    t0 = t1 - bdt.maxHeight - 1.0
    precomp = _phyland_precompute_events(bdt)

    start_log = copy(theta0_log)
    used_asym_warmstart = false
    if hierarchical_init && length(mig_ids) > 1 && m >= 2
        # Stage 1: Equal-rates warm start
        design_eq = zeros(Int, m, m)
        for a in 1:m, b in 1:m
            if a != b && design[a, b] > 0
                design_eq[a, b] = 1
            end
        end
        x0_eq = vcat(fill(log(Ne0), m), [log(mig0)])
        iters_eq = optimizer === :lbfgs ? min(maxiters, 60) : min(maxiters, 150)
        res_eq = _phyland_optimize_stage(
            bdt, dm, design_eq, [1], x0_eq, t0, t1, precomp;
            likelihood=likelihood, rate_mode=rate_mode, prior=prior,
            optimizer=optimizer, use_autodiff=use_autodiff, maxiters=iters_eq
        )
        cur_ne = res_eq.best_log[1:m]
        cur_r_eq = res_eq.best_log[m + 1]

        # Stage 2: Symmetric-rates warm start (if target design is asymmetric with >1 symmetric pairs)
        has_asym = any(design[a, b] != design[b, a] for a in 1:m for b in (a + 1):m)
        cand_start = vcat(cur_ne, fill(cur_r_eq, length(mig_ids)))
        if has_asym
            used_asym_warmstart = true
            design_sym = zeros(Int, m, m)
            sym_id = 0
            for a in 1:m, b in (a + 1):m
                if design[a, b] > 0 || design[b, a] > 0
                    sym_id += 1
                    design_sym[a, b] = sym_id
                    design_sym[b, a] = sym_id
                end
            end
            if 1 < sym_id < length(mig_ids)
                x0_sym = vcat(cur_ne, fill(cur_r_eq, sym_id))
                iters_sym = optimizer === :lbfgs ? min(maxiters, 80) : min(maxiters, 200)
                res_sym = _phyland_optimize_stage(
                    bdt, dm, design_sym, collect(1:sym_id), x0_sym, t0, t1, precomp;
                    likelihood=likelihood, rate_mode=rate_mode, prior=prior,
                    optimizer=optimizer, use_autodiff=use_autodiff, maxiters=iters_sym
                )
                sym_ne = res_sym.best_log[1:m]
                proj_r = fill(cur_r_eq, length(mig_ids))
                for (pos, id) in enumerate(mig_ids)
                    vals = Float64[]
                    for a in 1:m, b in 1:m
                        if a != b && design[a, b] == id && design_sym[a, b] > 0
                            push!(vals, res_sym.best_log[m + design_sym[a, b]])
                        end
                    end
                    if !isempty(vals)
                        proj_r[pos] = mean(vals)
                    end
                end
                cand_start = vcat(sym_ne, proj_r)
            end
        end

        # Verify warm start does not start worse than raw theta0_log
        eval_obj(lp_vec) = begin
            ll = _phyland_eval_island_ll(
                bdt, lp_vec, m, design, id_to_pos, rate_mode, dm, t0, t1, precomp;
                likelihood=likelihood, step_size_res=10
            )
            Float64(ll + _phyland_logprior(lp_vec, m, prior))
        end
        v_raw = eval_obj(theta0_log)
        v_warm = eval_obj(cand_start)
        if isfinite(v_warm) && (!isfinite(v_raw) || v_warm >= v_raw)
            start_log = cand_start
        end
    end

    # Stage 3: Full target design optimization
    res_full = _phyland_optimize_stage(
        bdt, dm, design, mig_ids, start_log, t0, t1, precomp;
        likelihood=likelihood, rate_mode=rate_mode, prior=prior,
        optimizer=optimizer, use_autodiff=use_autodiff, maxiters=maxiters
    )
    # Guard against equal/symmetric warm-start trapping asymmetric models in a distorted-Ne basin
    if (used_asym_warmstart || n_restarts > 1) && optimizer === :lbfgs
        candidates = Vector{Vector{Float64}}()
        used_asym_warmstart && push!(candidates, theta0_log)
        if n_restarts > 1 && m == 2 && length(mig_ids) == 2
            # Complementary asymmetric Ne & directional rate starts
            push!(candidates, [log(Ne0) + 1.5, log(Ne0) - 1.5, log(mig0) + 1.0, log(mig0) - 2.0])
            push!(candidates, [log(Ne0) - 1.5, log(Ne0) + 1.5, log(mig0) - 2.0, log(mig0) + 1.0])
            if n_restarts > 3
                for k_r in 4:n_restarts
                    shift = 0.75 * (k_r - 3)
                    push!(candidates, vcat(fill(log(Ne0) + (isodd(k_r) ? shift : -shift), m),
                                           fill(log(mig0) - shift, length(mig_ids))))
                end
            end
        elseif n_restarts > 1
            for k_r in 2:n_restarts
                shift = 0.7 * (k_r - 1) * (isodd(k_r) ? 1.0 : -1.0)
                push!(candidates, vcat(fill(log(Ne0) + shift, m), fill(log(mig0) - abs(shift), length(mig_ids))))
            end
        end
        for cand_x0 in candidates
            res_cand = _phyland_optimize_stage(
                bdt, dm, design, mig_ids, cand_x0, t0, t1, precomp;
                likelihood=likelihood, rate_mode=rate_mode, prior=prior,
                optimizer=optimizer, use_autodiff=use_autodiff, maxiters=maxiters
            )
            if isfinite(res_cand.best_val) && res_cand.best_val > res_full.best_val
                res_full = res_cand
            end
        end
    end
    best_log = res_full.best_log
    best_ll = res_full.best_val
    best_conv = res_full.converged
    best_theta = _phyland_unpack_theta(best_log, m, design, id_to_pos, rate_mode)

    # Ancestral state reconstruction via phydynR::ace (coalescent-conditioned by default)
    tfgy_ace = dm(best_theta, nothing, t0, t1; res=100)
    bdt_ace = ace(
        bdt, tfgy_ace;
        forgiveAgtY=1.0, AgtY_penalty=0.0, step_size_res=10,
        likelihood=likelihood, conditioned=conditioned_ace
    )
    ace_df = DataFrame(transpose(bdt_ace.acestates), Symbol.(demes))

    # Expected directional lineage transitions across edges
    if jump_method === :vanloan
        exp_jumps = expected_branch_jumps(bdt_ace, tfgy_ace; direction=:backward)
    else
        exp_jumps = zeros(Float64, m, m)
        for e in 1:size(bdt_ace.tree.edge, 1)
            p = bdt_ace.tree.edge[e, 1]
            c = bdt_ace.tree.edge[e, 2]
            pp = bdt_ace.acestates[:, p]
            pc = bdt_ace.acestates[:, c]
            if all(!isnan, pp) && all(!isnan, pc)
                for k in 1:m, l in 1:m
                    k != l && (exp_jumps[k, l] += pp[k] * pc[l])
                end
            end
        end
    end

    nice_coef = Dict{String,Float64}()
    for k in 1:m
        nice_coef[demes[k]] = best_theta["Ne$k"]
    end
    if rate_mode === :backward
        for k in 1:m, l in 1:m
            if k != l
                nice_coef["$(demes[l])->$(demes[k])"] = best_theta["mu$(k)$(l)"]
            end
        end
    else
        for a in 1:m, b in 1:m
            if a != b
                nice_coef["$(demes[a])->$(demes[b])"] = best_theta["f$(a)$(b)"]
            end
        end
    end

    return PhylandFit(nice_coef, best_log, pnames, best_ll, demes, design, ace_df, bdt_ace, exp_jumps, rate_mode, best_conv)
end

"""
    confint_phylandml(fit::PhylandFit, whichparm::Int; guess_se::Float64=1.5, np::Int=13,
                      rate_mode::Symbol=:backward, prior::Union{Nothing,NamedTuple}=nothing,
                      likelihood::Symbol=:PL2) -> PhylandProfile

Compute profile likelihood (or profile log-posterior when `prior` is given) and 95% confidence
interval for parameter index `whichparm` in `fit::PhylandFit` (ported from `phyland::confint.phylandml`).
"""
function confint_phylandml(
    fit::PhylandFit,
    whichparm::Int;
    guess_se::Float64 = 1.5,
    np::Int = 13,
    rate_mode::Symbol = fit.rate_mode,
    prior::Union{Nothing,NamedTuple} = nothing,
    likelihood::Symbol = :PL2
)::PhylandProfile
    pname = fit.param_names[whichparm]
    center = fit.logcoef[whichparm]
    grid = sort!(unique(vcat(collect(range(center - guess_se, center + guess_se; length=np)), center)))
    dm = gen_island_model(fit.demes; rate_mode=rate_mode)
    m = length(fit.demes)
    mig_ids = sort!(unique([fit.design[k, l] for k in 1:m for l in 1:m if k != l && fit.design[k, l] > 0]))
    id_to_pos = Dict(id => i for (i, id) in enumerate(mig_ids))
    t1 = fit.bdt.maxSampleTime
    t0 = t1 - fit.bdt.maxHeight - 1.0
    precomp = _phyland_precompute_events(fit.bdt)

    function eval_at(val::Float64)
        log_par = copy(fit.logcoef)
        log_par[whichparm] = val
        ll = _phyland_eval_island_ll(
            fit.bdt, log_par, m, fit.design, id_to_pos, rate_mode, dm, t0, t1, precomp;
            likelihood=likelihood, step_size_res=10
        )
        return Float64(ll + _phyland_logprior(log_par, m, prior))
    end

    ll = [eval_at(g) for g in grid]
    thresh = maximum(ll) - 1.92
    above = findall(x -> x >= thresh, ll)
    ci_lb = isempty(above) ? NaN : exp(grid[first(above)])
    ci_ub = isempty(above) ? NaN : exp(grid[last(above)])
    sumdat = DataFrame(Parameter_value = exp.(grid), Profile_log_likelihood = ll)
    return PhylandProfile(pname, (ci_lb, ci_ub), grid, ll, sumdat)
end

"""
    laplace_confint_phylandml(fit::PhylandFit; prior=nothing, rate_mode=:backward,
                              likelihood=:PL2, step_size_res=10, level=0.95,
                              use_autodiff=true)

Compute Laplace (Hessian-based) confidence / credible intervals for all parameters of a
`PhylandFit` on the log-parameter scale using `ForwardDiff.hessian` at the MAP/MLE,
falling back gracefully to finite differences if needed.

Returns a `NamedTuple` with fields:
- `table::DataFrame`: columns `param`, `label`, `estimate`, `ci_lower`, `ci_upper`,
  `log_estimate`, `log_se`
- `hessian::Matrix{Float64}`: symmetric Hessian of the negative log-posterior / log-likelihood
- `cov::Matrix{Float64}`: Laplace covariance matrix on log-parameter scale
- `log_se::Vector{Float64}`: standard errors on log-parameter scale
- `method::Symbol`: `:forwarddiff`, `:forwarddiff_fd`, or `:finite_difference`
- `hessian_pd::Bool`: whether the raw Hessian was strictly positive definite
"""
function laplace_confint_phylandml(
    fit::PhylandFit;
    prior::Union{Nothing,NamedTuple} = nothing,
    rate_mode::Symbol = fit.rate_mode,
    likelihood::Symbol = :PL2,
    step_size_res::Real = 10,
    level::Float64 = 0.95,
    use_autodiff::Bool = true
)
    m = length(fit.demes)
    mig_ids = sort!(unique([fit.design[k, l] for k in 1:m for l in 1:m if k != l && fit.design[k, l] > 0]))
    id_to_pos = Dict(id => i for (i, id) in enumerate(mig_ids))
    dm = gen_island_model(fit.demes; rate_mode=rate_mode)
    t1 = fit.bdt.maxSampleTime
    t0 = t1 - fit.bdt.maxHeight - 1.0
    precomp = _phyland_precompute_events(fit.bdt)

    x_hat = copy(fit.logcoef)
    p = length(x_hat)

    function neg_lpost(log_par::AbstractVector{T}) where {T<:Real}
        ll = _phyland_eval_island_ll(
            fit.bdt, log_par, m, fit.design, id_to_pos, rate_mode, dm, t0, t1, precomp;
            likelihood=likelihood, step_size_res=step_size_res
        )
        lp = _phyland_logprior(log_par, m, prior)
        return -(ll + lp)
    end

    H = fill(NaN, p, p)
    method = :finite_difference

    if use_autodiff
        try
            chunk_sz = min(p, 5)
            hcfg = ForwardDiff.HessianConfig(neg_lpost, x_hat, ForwardDiff.Chunk{chunk_sz}())
            H_ad = ForwardDiff.hessian(neg_lpost, x_hat, hcfg)
            if all(isfinite, H_ad)
                H = Matrix{Float64}(H_ad)
                method = :forwarddiff
            end
        catch
            # Fall through to gradient-based or function-based finite differences
        end

        if !all(isfinite, H)
            try
                gcfg = ForwardDiff.GradientConfig(neg_lpost, x_hat, ForwardDiff.Chunk{min(p, 10)}())
                h = 1e-4
                H_gfd = zeros(Float64, p, p)
                xp = copy(x_hat)
                xm = copy(x_hat)
                for j in 1:p
                    xp[j] = x_hat[j] + h
                    xm[j] = x_hat[j] - h
                    gp = ForwardDiff.gradient(neg_lpost, xp, gcfg)
                    gm = ForwardDiff.gradient(neg_lpost, xm, gcfg)
                    H_gfd[:, j] .= (gp .- gm) ./ (2.0 * h)
                    xp[j] = x_hat[j]
                    xm[j] = x_hat[j]
                end
                if all(isfinite, H_gfd)
                    H = H_gfd
                    method = :forwarddiff_fd
                end
            catch
                # Fall through to pure finite differences
            end
        end
    end

    if !all(isfinite, H)
        h = 1e-3
        H_fd = zeros(Float64, p, p)
        f0 = Float64(neg_lpost(x_hat))
        xtmp = copy(x_hat)
        for i in 1:p
            xtmp[i] = x_hat[i] + h
            fp = Float64(neg_lpost(xtmp))
            xtmp[i] = x_hat[i] - h
            fm = Float64(neg_lpost(xtmp))
            xtmp[i] = x_hat[i]
            H_fd[i, i] = (fp - 2.0 * f0 + fm) / (h * h)
            for j in (i + 1):p
                xtmp[i] = x_hat[i] + h; xtmp[j] = x_hat[j] + h; fpp = Float64(neg_lpost(xtmp))
                xtmp[i] = x_hat[i] + h; xtmp[j] = x_hat[j] - h; fpm = Float64(neg_lpost(xtmp))
                xtmp[i] = x_hat[i] - h; xtmp[j] = x_hat[j] + h; fmp = Float64(neg_lpost(xtmp))
                xtmp[i] = x_hat[i] - h; xtmp[j] = x_hat[j] - h; fmm = Float64(neg_lpost(xtmp))
                xtmp[i] = x_hat[i]; xtmp[j] = x_hat[j]
                hij = (fpp - fpm - fmp + fmm) / (4.0 * h * h)
                H_fd[i, j] = hij
                H_fd[j, i] = hij
            end
        end
        H = H_fd
        method = :finite_difference
    end

    H = 0.5 .* (H .+ transpose(H))
    eig = eigen(Symmetric(H))
    hessian_pd = all(v -> isfinite(v) && v > 1e-8, eig.values)
    eig_safe = [isfinite(v) && v > 1e-4 ? v : 1e-4 for v in eig.values]
    cov = eig.vectors * Diagonal(1.0 ./ eig_safe) * transpose(eig.vectors)
    cov = 0.5 .* (cov .+ transpose(cov))

    z = quantile(Normal(), 0.5 + level / 2.0)
    log_se = [sqrt(max(cov[i, i], 0.0)) for i in 1:p]
    est = exp.(x_hat)
    ci_lo = [exp(x_hat[i] - z * log_se[i]) for i in 1:p]
    ci_hi = [exp(x_hat[i] + z * log_se[i]) for i in 1:p]

    labels = Vector{String}(undef, p)
    for k in 1:m
        labels[k] = fit.demes[k]
    end
    for (pos, id) in enumerate(mig_ids)
        pairs = Tuple{Int,Int}[]
        for a in 1:m, b in 1:m
            if a != b && fit.design[a, b] == id
                push!(pairs, (a, b))
            end
        end
        if length(pairs) == 1
            a, b = pairs[1]
            labels[m + pos] = rate_mode === :forward ?
                "$(fit.demes[a])->$(fit.demes[b])" :
                "$(fit.demes[b])->$(fit.demes[a])"
        else
            labels[m + pos] = fit.param_names[m + pos]
        end
    end

    tbl = DataFrame(
        param = copy(fit.param_names),
        label = labels,
        estimate = est,
        ci_lower = ci_lo,
        ci_upper = ci_hi,
        log_estimate = x_hat,
        log_se = log_se
    )
    return (
        table = tbl,
        hessian = H,
        cov = cov,
        log_se = log_se,
        method = method,
        hessian_pd = hessian_pd
    )
end

function _phyland_param_labels(fit::PhylandFit, rate_mode::Symbol)
    m = length(fit.demes)
    mig_ids = sort!(unique([fit.design[k, l] for k in 1:m for l in 1:m if k != l && fit.design[k, l] > 0]))
    p = length(fit.logcoef)
    labels = Vector{String}(undef, p)
    for k in 1:m
        labels[k] = fit.demes[k]
    end
    for (pos, id) in enumerate(mig_ids)
        pairs = Tuple{Int,Int}[]
        for a in 1:m, b in 1:m
            if a != b && fit.design[a, b] == id
                push!(pairs, (a, b))
            end
        end
        if length(pairs) == 1
            a, b = pairs[1]
            labels[m + pos] = rate_mode === :forward ?
                "$(fit.demes[a])->$(fit.demes[b])" :
                "$(fit.demes[b])->$(fit.demes[a])"
        else
            labels[m + pos] = fit.param_names[m + pos]
        end
    end
    return labels
end

function _phyland_ensemble_root_and_jumps(fits::Vector{PhylandFit})
    B = length(fits)
    demes = copy(fits[1].demes)
    m = length(demes)
    rp_mat = zeros(Float64, m, B)
    jumps_arr = zeros(Float64, m, m, B)

    for b in 1:B
        f = fits[b]
        f.demes == demes || throw(ArgumentError("All trees in an ensemble must share identical sorted demes; tree $b has $(f.demes) vs $(demes)"))
        r_idx = f.bdt.n + 1
        p_root = [Float64(f.bdt.acestates[k, r_idx]) for k in 1:m]
        s = sum(p_root)
        if isfinite(s) && s > 0.0
            p_root .= max.(p_root, 0.0)
            s2 = sum(p_root)
            if s2 > 0.0
                p_root ./= s2
            else
                p_root .= 1.0 / m
            end
        else
            p_root .= 1.0 / m
        end
        rp_mat[:, b] .= p_root
        jumps_arr[:, :, b] .= f.expected_jumps
    end

    root_probs = Dict{String,Float64}()
    root_probs_sd = Dict{String,Float64}()
    root_probs_q025 = Dict{String,Float64}()
    root_probs_q975 = Dict{String,Float64}()
    for k in 1:m
        vals = view(rp_mat, k, :)
        root_probs[demes[k]] = mean(vals)
        root_probs_sd[demes[k]] = B > 1 ? std(vals) : 0.0
        root_probs_q025[demes[k]] = quantile(vals, 0.025)
        root_probs_q975[demes[k]] = quantile(vals, 0.975)
    end
    # Ensure exact simplex sum despite floating-point rounding
    rp_sum = sum(values(root_probs))
    if isfinite(rp_sum) && rp_sum > 0.0
        for d in demes
            root_probs[d] /= rp_sum
        end
    end

    mean_jumps = zeros(Float64, m, m)
    jumps_q025 = zeros(Float64, m, m)
    jumps_q975 = zeros(Float64, m, m)
    for a in 1:m, b_idx in 1:m
        vals = view(jumps_arr, a, b_idx, :)
        mean_jumps[a, b_idx] = mean(vals)
        jumps_q025[a, b_idx] = quantile(vals, 0.025)
        jumps_q975[a, b_idx] = quantile(vals, 0.975)
    end

    return (
        demes = demes,
        root_probs = root_probs,
        root_probs_sd = root_probs_sd,
        root_probs_q025 = root_probs_q025,
        root_probs_q975 = root_probs_q975,
        mean_jumps = mean_jumps,
        jumps_q025 = jumps_q025,
        jumps_q975 = jumps_q975
    )
end

function _phyland_rubin_pool(
    fits::Vector{PhylandFit},
    laplaces::Union{Nothing,Vector{Any}},
    rate_mode::Symbol,
    level::Float64
)
    B = length(fits)
    pnames = copy(fits[1].param_names)
    labels = _phyland_param_labels(fits[1], rate_mode)
    p = length(pnames)
    for b in 2:B
        fits[b].param_names == pnames || throw(ArgumentError("Parameter mismatch in tree $b: $(fits[b].param_names) vs $(pnames)"))
    end

    theta_mat = Matrix{Float64}(undef, p, B)
    for b in 1:B
        theta_mat[:, b] .= fits[b].logcoef
    end
    nat_mat = exp.(theta_mat)

    log_mean = [mean(view(theta_mat, i, :)) for i in 1:p]
    var_between = [B > 1 ? var(view(theta_mat, i, :); corrected=true) : 0.0 for i in 1:p]
    var_within = zeros(Float64, p)
    if laplaces !== nothing
        for i in 1:p
            var_within[i] = mean(max(Float64(laplaces[b].cov[i, i]), 0.0) for b in 1:B)
        end
    end
    between_inflated = (1.0 + 1.0 / B) .* var_between
    var_total = var_within .+ between_inflated
    f_tree_var = [var_total[i] > 0.0 ? clamp(between_inflated[i] / var_total[i], 0.0, 1.0) : 0.0 for i in 1:p]
    log_se = [sqrt(max(var_total[i], 0.0)) for i in 1:p]

    z = quantile(Normal(), 0.5 + level / 2.0)
    est = exp.(log_mean)
    ci_lo = [exp(log_mean[i] - z * log_se[i]) for i in 1:p]
    ci_hi = [exp(log_mean[i] + z * log_se[i]) for i in 1:p]
    emp_med = [median(view(nat_mat, i, :)) for i in 1:p]
    emp_q025 = [quantile(view(nat_mat, i, :), 0.025) for i in 1:p]
    emp_q975 = [quantile(view(nat_mat, i, :), 0.975) for i in 1:p]
    emp_mean = [mean(view(nat_mat, i, :)) for i in 1:p]

    summary_df = DataFrame(
        param = pnames,
        label = labels,
        estimate = est,
        ci_lower = ci_lo,
        ci_upper = ci_hi,
        median = emp_med,
        q025 = emp_q025,
        q975 = emp_q975,
        mean = emp_mean,
        log_mean = log_mean,
        var_within = var_within,
        var_between = var_between,
        var_total = var_total,
        log_se = log_se,
        f_tree_var = f_tree_var
    )

    return (
        summary = summary_df,
        param_names = pnames,
        param_labels = labels,
        log_mean = log_mean,
        var_within = var_within,
        var_between = var_between,
        var_total = var_total,
        f_tree_var = f_tree_var
    )
end

"""
    IslandEnsembleFit

Result from [`ensemble_island_coalescent`](@ref) pooling island-model fits across a
collection of phylogenetic trees using Rubin's rules (`Var_total = mean(Var_within) + (1 + 1/B) * Var_between`).

Fields:
- `summary::DataFrame`: pooled estimates (`estimate`, `ci_lower`, `ci_upper`), empirical ensemble
  summaries (`median`, `q025`, `q975`, `mean`), log-scale Rubin variance decomposition
  (`log_mean`, `var_within`, `var_between`, `var_total`, `log_se`), and fraction of variance due to
  phylogenetic uncertainty (`f_tree_var`).
- `demes`, `param_names`, `param_labels`, `rate_mode`, `n_trees`, `level`, `compute_laplace`
- `fits::Vector{PhylandFit}`: individual per-tree fits
- `laplace::Union{Nothing,Vector{Any}}`: per-tree Laplace covariance results (when `compute_laplace=true`)
- `logliks::Vector{Float64}`: per-tree fitted log-likelihood / log-posterior values
- `root_probs`, `root_probs_sd`, `root_probs_q025`, `root_probs_q975`: ensemble root state probabilities
- `mean_jumps`, `jumps_q025`, `jumps_q975`: ensemble expected migration jump matrices
- `rubin_log_mean`, `rubin_var_within`, `rubin_var_between`, `rubin_var_total`, `f_tree_var`
"""
struct IslandEnsembleFit
    summary::DataFrame
    demes::Vector{String}
    param_names::Vector{String}
    param_labels::Vector{String}
    rate_mode::Symbol
    n_trees::Int
    level::Float64
    compute_laplace::Bool
    fits::Vector{PhylandFit}
    laplace::Union{Nothing,Vector{Any}}
    logliks::Vector{Float64}
    root_probs::Dict{String,Float64}
    root_probs_sd::Dict{String,Float64}
    root_probs_q025::Dict{String,Float64}
    root_probs_q975::Dict{String,Float64}
    mean_jumps::Matrix{Float64}
    jumps_q025::Matrix{Float64}
    jumps_q975::Matrix{Float64}
    rubin_log_mean::Vector{Float64}
    rubin_var_within::Vector{Float64}
    rubin_var_between::Vector{Float64}
    rubin_var_total::Vector{Float64}
    f_tree_var::Vector{Float64}
end

function Base.show(io::IO, ens::IslandEnsembleFit)
    print(
        io,
        "IslandEnsembleFit(n_trees=$(ens.n_trees), demes=$(ens.demes), rate_mode=:$(ens.rate_mode), ",
        "mean_loglik=$(round(mean(ens.logliks), digits=3)), mean_f_tree_var=$(round(mean(ens.f_tree_var), digits=3)))"
    )
end

"""
    ensemble_island_coalescent(trees::Vector{PhyloTree}; parallel=true, compute_laplace=true,
                               rate_mode=:forward,
                               prior=(log_ne_mean=1.0, log_ne_sd=2.0, log_rate_mean=-2.3, log_rate_sd=1.25),
                               likelihood=:PL2, level=0.95, step_size_res=10, use_autodiff=true,
                               kwargs...) -> IslandEnsembleFit

Fit equilibrium structured island-coalescent models across an ensemble of phylogenetic trees
(e.g., thinned posterior or bootstrap trees) in parallel using `Threads.@threads`, and pool
within-tree Laplace variance and between-tree phylogenetic variance on the log-parameter scale
via Rubin's rules:

- Pooled log-mean: ``\\bar{\\theta} = \\frac{1}{B} \\sum_{b=1}^B \\hat{\\theta}_b``
- Within-tree variance: ``\\bar{W} = \\frac{1}{B} \\sum_{b=1}^B \\widehat{\\mathrm{Var}}(\\hat{\\theta}_b)``
- Between-tree variance: ``V_B = \\frac{1}{B-1} \\sum_{b=1}^B (\\hat{\\theta}_b - \\bar{\\theta})^2``
- Total variance: ``T = \\bar{W} + (1 + 1/B) V_B``
- Fraction of variance from phylogenetic uncertainty: ``f_{\\text{tree}} = (1 + 1/B) V_B / T``

Also aggregates ensemble empirical quantiles (`median`, `q025`, `q975`), ensemble-averaged root
state probabilities (`root_probs`), and expected migration jump matrices (`mean_jumps`,
`jumps_q025`, `jumps_q975`).
"""
function ensemble_island_coalescent(
    trees::Vector{PhyloTree};
    parallel::Bool = true,
    compute_laplace::Bool = true,
    rate_mode::Symbol = :forward,
    prior::Union{Nothing,NamedTuple} = (
        log_ne_mean = 1.0,
        log_ne_sd = 2.0,
        log_rate_mean = -2.3,
        log_rate_sd = 1.25
    ),
    likelihood::Symbol = :PL2,
    level::Float64 = 0.95,
    step_size_res::Real = 10,
    use_autodiff::Bool = true,
    kwargs...
)::IslandEnsembleFit
    B = length(trees)
    B >= 1 || throw(ArgumentError("trees must contain at least one PhyloTree"))

    fits = Vector{PhylandFit}(undef, B)
    laplaces = compute_laplace ? Vector{Any}(undef, B) : nothing

    function _run_tree(b::Int)
        fit_b = phylandml(
            trees[b];
            likelihood = likelihood,
            rate_mode = rate_mode,
            prior = prior,
            use_autodiff = use_autodiff,
            kwargs...
        )
        fits[b] = fit_b
        if compute_laplace
            laplaces[b] = laplace_confint_phylandml(
                fit_b;
                prior = prior,
                rate_mode = rate_mode,
                likelihood = likelihood,
                step_size_res = step_size_res,
                level = level,
                use_autodiff = use_autodiff
            )
        end
        return nothing
    end

    if parallel && Threads.nthreads() > 1 && B > 1
        Threads.@threads for b in 1:B
            _run_tree(b)
        end
    else
        for b in 1:B
            _run_tree(b)
        end
    end

    rj = _phyland_ensemble_root_and_jumps(fits)
    rubin = _phyland_rubin_pool(fits, laplaces, rate_mode, level)
    logliks = [f.loglik for f in fits]

    return IslandEnsembleFit(
        rubin.summary,
        rj.demes,
        rubin.param_names,
        rubin.param_labels,
        rate_mode,
        B,
        level,
        compute_laplace,
        fits,
        laplaces,
        logliks,
        rj.root_probs,
        rj.root_probs_sd,
        rj.root_probs_q025,
        rj.root_probs_q975,
        rj.mean_jumps,
        rj.jumps_q025,
        rj.jumps_q975,
        rubin.log_mean,
        rubin.var_within,
        rubin.var_between,
        rubin.var_total,
        rubin.f_tree_var
    )
end

"""
    boot_phylandml(trees::Vector{PhyloTree}; parallel=true, compute_rubin=false,
                   level=0.95, step_size_res=10, kwargs...)

Fit `phylandml` across a collection of trees (ported and extended from `phyland::boot.phylandml`).
Uses `Threads.@threads` when `parallel=true` and `Threads.nthreads() > 1`.

Returns a `NamedTuple` containing:
- `ci::DataFrame`: per-parameter `mean`, `median`, `q025`, `q975` across trees
- `fits::Vector{PhylandFit}`: individual tree fits
- `demes::Vector{String}`: sorted deme names
- `root_probs::Dict{String,Float64}`: ensemble-averaged root state probabilities
- `mean_jumps::Matrix{Float64}`, `jumps_q025::Matrix{Float64}`, `jumps_q975::Matrix{Float64}`
- `rubin::Union{Nothing,DataFrame}`: Rubin-pooled summary table when `compute_rubin=true`
"""
function boot_phylandml(
    trees::Vector{PhyloTree};
    parallel::Bool = true,
    compute_rubin::Bool = false,
    level::Float64 = 0.95,
    step_size_res::Real = 10,
    kwargs...
)
    B = length(trees)
    B >= 1 || throw(ArgumentError("trees must contain at least one PhyloTree"))

    kw = Dict{Symbol,Any}(kwargs)
    rate_mode = get(kw, :rate_mode, :backward)
    prior = get(kw, :prior, nothing)
    likelihood = get(kw, :likelihood, :PL2)
    use_autodiff = get(kw, :use_autodiff, true)

    fits = Vector{PhylandFit}(undef, B)
    laplaces = compute_rubin ? Vector{Any}(undef, B) : nothing

    function _run_tree(b::Int)
        fit_b = phylandml(trees[b]; kwargs...)
        fits[b] = fit_b
        if compute_rubin
            laplaces[b] = laplace_confint_phylandml(
                fit_b;
                prior = prior,
                rate_mode = rate_mode,
                likelihood = likelihood,
                step_size_res = step_size_res,
                level = level,
                use_autodiff = use_autodiff
            )
        end
        return nothing
    end

    if parallel && Threads.nthreads() > 1 && B > 1
        Threads.@threads for b in 1:B
            _run_tree(b)
        end
    else
        for b in 1:B
            _run_tree(b)
        end
    end

    keys_sorted = sort!(collect(keys(fits[1].coef)))
    rows = NamedTuple[]
    for k in keys_sorted
        vals = [f.coef[k] for f in fits]
        push!(rows, (
            parameter = k,
            mean = mean(vals),
            median = median(vals),
            q025 = quantile(vals, 0.025),
            q975 = quantile(vals, 0.975)
        ))
    end

    rj = _phyland_ensemble_root_and_jumps(fits)
    rubin_tbl = compute_rubin ? _phyland_rubin_pool(fits, laplaces, rate_mode, level).summary : nothing

    return (
        ci = DataFrame(rows),
        fits = fits,
        demes = rj.demes,
        root_probs = rj.root_probs,
        mean_jumps = rj.mean_jumps,
        jumps_q025 = rj.jumps_q025,
        jumps_q975 = rj.jumps_q975,
        rubin = rubin_tbl
    )
end

"""Alias for [`phylandml`](@ref), maximum-likelihood island-model inference."""
const island_coalescent_ml = phylandml
"""Alias for [`confint_phylandml`](@ref), an island-model likelihood interval."""
const confint_island_coalescent = confint_phylandml
"""Alias for [`boot_phylandml`](@ref), island-model inference across replicate trees."""
const boot_island_coalescent = boot_phylandml

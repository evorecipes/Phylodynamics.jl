# ==============================================================================
# moments/structured_closures.jl
# General multi-deme structured coalescent moment-closure ODEs for arbitrary
# TFGY trajectories, supporting ForwardDiff AD, zero-allocation FGY interpolation,
# typed MomentClosure dispatch, marginal observable extraction, and k-state
# Newman assortativity delta-method moments.
# ==============================================================================

struct StructuredMomentLayout
    m::Int
    k::Int
    character_states::Vector{Int}
    cherry_pairs::Vector{Tuple{Int,Int}}
    cherry_idx::Matrix{Int}
    jump_pairs::Vector{Tuple{Int,Int}}
    groups::Dict{Symbol,UnitRange{Int}}
    discrete_mask::BitVector
    shift_floor::Vector{Float64}
    nstates::Int
end

function _build_structured_layout(m::Int, states, character_states::Vector{Int})
    selected = states isa Symbol ? [states] : collect(states)
    allowed = (:lineages, :branch_lengths, :cherries, :ext_branch_lengths,
               :jumps, :coalescences, :sackin)
    all(s -> s in allowed, selected) ||
        throw(ArgumentError("Unknown state group; choose from $allowed"))
    length(unique(selected)) == length(selected) ||
        throw(ArgumentError("Duplicate state groups in `states`: $selected"))
    length(character_states) == m ||
        throw(ArgumentError("`character_states` length ($(length(character_states))) must equal number of demes ($m)"))
    isempty(character_states) &&
        throw(ArgumentError("`character_states` cannot be empty"))
    u_chars = sort(unique(character_states))
    k = last(u_chars)
    u_chars == collect(1:k) ||
        throw(ArgumentError("`character_states` must be contiguous integers 1:k (got unique values $u_chars)"))
    groups = Dict{Symbol,UnitRange{Int}}()
    n = 0
    disc = Bool[]
    floors = Float64[]
    function alloc!(name::Symbol, len::Int, is_disc::Bool, floor_val::Float64 = 0.0)
        groups[name] = (n + 1):(n + len)
        n += len
        append!(disc, fill(is_disc, len))
        append!(floors, fill(floor_val, len))
    end

    alloc!(:lineages, m, true, m == 1 ? 1.0 : 0.0)

    cherry_pairs = Tuple{Int,Int}[]
    cherry_idx = zeros(Int, k, k)
    jump_pairs = Tuple{Int,Int}[]

    if :branch_lengths in selected
        alloc!(:branch_lengths, m, false, 0.0)
    end
    if :cherries in selected || :ext_branch_lengths in selected
        alloc!(:external, m * k, true, 0.0)
        cherry_pairs = [(a, b) for a in 1:k for b in a:k]
        for (idx, (a, b)) in enumerate(cherry_pairs)
            cherry_idx[a, b] = cherry_idx[b, a] = idx
        end
        alloc!(:cherries, length(cherry_pairs), false, 0.0)
    end
    if :ext_branch_lengths in selected
        alloc!(:ext_branch_lengths, k, false, 0.0)
    end
    if :jumps in selected
        jump_pairs = [(i, j) for i in 1:m for j in 1:m if i != j]
        alloc!(:jumps, length(jump_pairs), false, 0.0)
    end
    if :coalescences in selected
        alloc!(:coalescences, m * m, false, 0.0)
    end
    if :sackin in selected
        alloc!(:descendants, m, false, 0.0)
        alloc!(:descendants_sq, m, false, 0.0)
        alloc!(:sackin, 1, false, 0.0)
    end

    return StructuredMomentLayout(
        m, k, copy(character_states), cherry_pairs, cherry_idx, jump_pairs,
        groups, BitVector(disc), floors, n
    )
end

@inline _ext_idx(layout::StructuredMomentLayout, i::Int, a::Int) =
    first(layout.groups[:external]) + (i - 1) + (a - 1) * layout.m

@inline _coal_idx(layout::StructuredMomentLayout, i::Int, j::Int) =
    first(layout.groups[:coalescences]) + (i - 1) + (j - 1) * layout.m

# Zero-allocation in-place linear interpolation of TFGY at forward time t (AD-generic)
function _fgy_interp!(F_buf::Matrix{T}, G_buf::Matrix{T}, Y_buf::Vector{T},
                      tfgy::TFGY, t::Float64) where {T<:Real}
    times = tfgy.times
    h = clamp(searchsortedlast(times, t; rev = true), 1, length(times) - 1)
    w = (t - times[h + 1]) / (times[h] - times[h + 1])
    omw = 1.0 - w
    Fh = tfgy.Fs[h]; Fh1 = tfgy.Fs[h + 1]
    Gh = tfgy.Gs[h]; Gh1 = tfgy.Gs[h + 1]
    Yh = tfgy.Ys[h]; Yh1 = tfgy.Ys[h + 1]
    m = length(Y_buf)
    @inbounds for j in 1:m
        Y_buf[j] = w * Yh[j] + omw * Yh1[j]
        for i in 1:m
            F_buf[i, j] = w * Fh[i, j] + omw * Fh1[i, j]
            G_buf[i, j] = w * Gh[i, j] + omw * Gh1[i, j]
        end
    end
    return nothing
end

@inline function _struct_k3(closure::Symbol, p::Int, u::Int, v::Int,
    z::Vector{T}, S::Matrix{T}, disc::BitVector, sackin_mask::BitVector) where {T<:Real}
    if closure === :NMC2 || closure === :LNA
        return zero(T)
    end
    is_nb = (closure === :NB2 || closure === :NB2_simplex)
    if u == v && sackin_mask[p] && !sackin_mask[u]
        d = (is_nb && disc[u]) ? one(T) : zero(T)
        return S[p, u] * (2 * max(zero(T), S[u, u]) * _mc_safe_inv(z[u], 1e-5) - d)
    elseif p == v && sackin_mask[u] && !sackin_mask[p]
        d = (is_nb && disc[p]) ? one(T) : zero(T)
        return S[u, p] * (2 * max(zero(T), S[p, p]) * _mc_safe_inv(z[p], 1e-5) - d)
    elseif p == u && sackin_mask[v] && !sackin_mask[p]
        d = (is_nb && disc[p]) ? one(T) : zero(T)
        return S[v, p] * (2 * max(zero(T), S[p, p]) * _mc_safe_inv(z[p], 1e-5) - d)
    end
    ip = _mc_safe_inv(z[p], 1e-5); iu = _mc_safe_inv(z[u], 1e-5); iv = _mc_safe_inv(z[v], 1e-5)
    gam = (T(2) / T(3)) * (S[p, u] * S[p, v] * ip + S[p, u] * S[u, v] * iu + S[p, v] * S[u, v] * iv)
    if closure === :Gamma2
        return gam
    elseif is_nb
        dterm = zero(T)
        if u == v && disc[u]; dterm += S[p, u]; end
        if p == u && disc[p]; dterm += S[p, v]; end
        if p == v && disc[p]; dterm += S[p, u]; end
        return gam - dterm / T(3)
    else
        return zero(T)
    end
end

"""
    solve_structured_moments(tfgy::TFGY, samples; states=(:lineages, :cherries, :branch_lengths),
                             character_states=collect(1:length(tfgy.demes)),
                             closure=:NB2, T_sample=nothing, t0=nothing, sgrid=nothing,
                             npoints=201, reltol=1e-7, abstol=1e-9,
                             stiff_fallback=false, solver=nothing)

Integrate general multi-deme structured coalescent moment-closure ODEs backwards
from `T_sample` to `t0` for arbitrary [`TFGY`](@ref) trajectories.

- `closure` may be a `Symbol` (`:MF1`, `:MF1_corr`, `:LNA`, `:NMC2`, `:Gamma2`, `:NB2`)
  or a [`MomentClosure`](@ref) instance.
- Uses zero-allocation in-place `_fgy_interp!` buffers and preserves `eltype` through the
  ODE solve so `ForwardDiff.gradient` works directly through `solve_structured_moments`.
- Pass `stiff_fallback = true` to auto-switch from `Tsit5()` to `Rosenbrock23()` on stiff regimes.
"""
function solve_structured_moments(tfgy::TFGY, samples::AbstractVector{<:Real};
    states = (:lineages, :cherries, :branch_lengths),
    character_states::AbstractVector{<:Integer} = collect(1:length(tfgy.demes)),
    closure::Union{Symbol,MomentClosure} = :NB2,
    T_sample::Union{Nothing,Real} = nothing,
    t0::Union{Nothing,Real} = nothing,
    sgrid::Union{Nothing,AbstractVector{<:Real}} = nothing,
    npoints::Int = 201,
    sample_times::Union{Nothing,AbstractVector{<:Real}} = nothing,
    sample_times_fwd::Union{Nothing,AbstractVector{<:Real}} = nothing,
    sample_counts = nothing,
    save_jacobians::Bool = false,
    reltol::Real = 1e-7,
    abstol::Real = 1e-9,
    stiff_fallback::Bool = false,
    solver = nothing)

    cmode = _normalize_closure(closure)
    cmode in (:MF1, :MF1_corr, :LNA, :NMC2, :Gamma2, :NB2, :NB2_simplex) ||
        throw(ArgumentError("Unsupported structured closure: $closure (expected one of :MF1, :MF1_corr, :LNA, :NMC2, :Gamma2, :NB2, :NB2_simplex)"))
    length(tfgy.times) >= 2 ||
        throw(ArgumentError("`tfgy.times` must have at least 2 time points (got $(length(tfgy.times)))"))
    m = length(tfgy.demes)
    length(samples) == m ||
        throw(ArgumentError("`samples` length ($(length(samples))) must equal number of demes ($m)"))
    T_s = T_sample === nothing ? Float64(first(tfgy.times)) : Float64(T_sample)
    t_0 = t0 === nothing ? Float64(last(tfgy.times)) : Float64(t0)
    duration = T_s - t_0
    sgrid_f = sgrid === nothing ? collect(range(0.0, duration; length = npoints)) : Float64.(sgrid)

    sc_eltype = if sample_counts === nothing
        Float64
    elseif sample_counts isa AbstractMatrix
        eltype(sample_counts)
    else
        isempty(sample_counts) ? Float64 : eltype(first(sample_counts))
    end
    T = promote_type(Float64, eltype(tfgy.Ys[1]), eltype(tfgy.Fs[1]), eltype(tfgy.Gs[1]), eltype(samples), sc_eltype)
    alg = _choose_moment_solver(solver, stiff_fallback, T)

    layout = _build_structured_layout(m, states, Int.(character_states))
    d = layout.nstates
    k = layout.k
    g = layout.groups

    mu0 = zeros(T, d)
    mu0[g[:lineages]] .= T.(samples)
    if haskey(g, :external)
        for i in 1:m
            mu0[_ext_idx(layout, i, layout.character_states[i])] = T(samples[i])
        end
    end
    if haskey(g, :descendants)
        mu0[g[:descendants]] .= T.(samples)
        mu0[g[:descendants_sq]] .= T.(samples)
        mu0[only(g[:sackin])] = zero(T)
    end

    has_ext = haskey(g, :external)
    has_jumps = haskey(g, :jumps)
    has_coal = haskey(g, :coalescences)
    has_bl = haskey(g, :branch_lengths)
    has_bext = haskey(g, :ext_branch_lengths)
    has_sackin = haskey(g, :sackin)

    # Optional heterochronous sampling impulses via PresetTimeCallback
    cb = nothing
    pulse_ts = Float64[]
    pulse_u_pre = Vector{Vector{T}}()
    pulse_u_post = Vector{Vector{T}}()
    if sample_times !== nothing || sample_times_fwd !== nothing || sample_counts !== nothing
        (sample_times !== nothing && sample_times_fwd !== nothing) &&
            throw(ArgumentError("Specify only one of `sample_times` (backward) or `sample_times_fwd` (forward)"))
        st_bwd = sample_times !== nothing ? Float64.(sample_times) :
                 (sample_times_fwd !== nothing ? (T_s .- Float64.(sample_times_fwd)) :
                  throw(ArgumentError("`sample_counts` requires `sample_times` or `sample_times_fwd`")))
        sample_counts !== nothing || throw(ArgumentError("`sample_times` requires `sample_counts`"))
        n_pulses = length(st_bwd)
        counts_vecs = if sample_counts isa AbstractMatrix
            size(sample_counts) == (m, n_pulses) ||
                throw(ArgumentError("Matrix `sample_counts` must have size ($m, $n_pulses)"))
            [Vector{T}(sample_counts[:, j]) for j in 1:n_pulses]
        else
            length(sample_counts) == n_pulses ||
                throw(ArgumentError("`sample_counts` length must equal `sample_times` length ($n_pulses)"))
            [begin
                length(v) == m || throw(ArgumentError("Each sample count vector must have length $m"))
                Vector{T}(v)
            end for v in sample_counts]
        end
        s0_g, s1_g = first(sgrid_f), last(sgrid_f)
        pulse_map = Dict{Float64,Vector{T}}()
        for j in 1:n_pulses
            st = st_bwd[j]
            isfinite(st) || throw(ArgumentError("`sample_times` must be finite (got $st)"))
            (st >= s0_g - 1e-12 && st <= s1_g + 1e-12) ||
                throw(ArgumentError("sample pulse time $st lies outside integration span [$s0_g, $s1_g]"))
            cv = counts_vecs[j]
            all(x -> _primal_val(x) >= 0.0, cv) || throw(ArgumentError("`sample_counts` must be nonnegative"))
            if st <= s0_g + 1e-12
                mu0[g[:lineages]] .+= cv
                if has_ext
                    for i in 1:m
                        mu0[_ext_idx(layout, i, layout.character_states[i])] += cv[i]
                    end
                end
                if has_sackin
                    mu0[g[:descendants]] .+= cv
                    mu0[g[:descendants_sq]] .+= cv
                end
            else
                if haskey(pulse_map, st)
                    pulse_map[st] .+= cv
                else
                    pulse_map[st] = copy(cv)
                end
            end
        end
        if !isempty(pulse_map)
            ts_cb = sort!(collect(keys(pulse_map)))
            dns_cb = Vector{Vector{T}}([pulse_map[t_k] for t_k in ts_cb])
            pulse_ts = ts_cb
            pulse_u_pre = Vector{Vector{T}}(undef, length(ts_cb))
            pulse_u_post = Vector{Vector{T}}(undef, length(ts_cb))
            lin_r = g[:lineages]
            cb = PresetTimeCallback(ts_cb, integrator -> begin
                t_now = Float64(integrator.t)
                idx_cb = argmin(abs.(ts_cb .- t_now))
                dn = dns_cb[idx_cb]
                u_int = integrator.u
                pulse_u_pre[idx_cb] = copy(u_int)
                @inbounds for i in 1:m
                    u_int[lin_r[i]] += dn[i]
                end
                if has_ext
                    @inbounds for i in 1:m
                        u_int[_ext_idx(layout, i, layout.character_states[i])] += dn[i]
                    end
                end
                if has_sackin
                    xr = g[:descendants]; qr = g[:descendants_sq]
                    @inbounds for i in 1:m
                        u_int[xr[i]] += dn[i]
                        u_int[qr[i]] += dn[i]
                    end
                end
                pulse_u_post[idx_cb] = copy(u_int)
            end; save_positions = (false, false))
        end
    end

    jump_map = Dict{Tuple{Int,Int},Int}()
    if has_jumps
        for (idx, pair) in enumerate(layout.jump_pairs)
            jump_map[pair] = first(g[:jumps]) + idx - 1
        end
    end

    F_buf = zeros(T, m, m)
    G_buf = zeros(T, m, m)
    Y_buf = zeros(T, m)
    epsY = T(1e-12)

    if cmode === :MF1 || cmode === :MF1_corr
        function rhs_mf!(du, u, _, s)
            fill!(du, zero(T))
            t_fwd = clamp(T_s - Float64(s), t_0, T_s)
            _fgy_interp!(F_buf, G_buf, Y_buf, tfgy, t_fwd)
            F = F_buf; G = G_buf; Y = Y_buf
            A = view(u, g[:lineages])
            dA = view(du, g[:lineages])
            for i in 1:m, j in 1:m
                Yi = max(Y[i], epsY); Yj = max(Y[j], epsY)
                w = F[i, j] / (Yi * Yj)
                if i == j
                    coal = cmode === :MF1 ? w * A[i] * A[i] : w * max(zero(T), A[i] * (A[i] - one(T)))
                else
                    coal = w * max(zero(T), A[i] * A[j])
                end
                dA[j] -= coal
                has_coal && (du[_coal_idx(layout, i, j)] += coal)
                if i != j
                    tr = (F[i, j] * max(zero(T), one(T) - A[i] / Yi) + G[i, j]) * max(zero(T), A[j]) / Yj
                    dA[i] += tr; dA[j] -= tr
                    has_jumps && (du[jump_map[(i, j)]] += tr + coal)
                end
            end
            has_bl && (du[g[:branch_lengths]] .= A)
            if has_ext
                for i in 1:m, j in 1:m
                    Yi = max(Y[i], epsY); Yj = max(Y[j], epsY)
                    w = F[i, j] / (Yi * Yj)
                    for a in 1:k
                        Lia = u[_ext_idx(layout, i, a)]
                        Lja = u[_ext_idx(layout, j, a)]
                        if i == j
                            fac = cmode === :MF1 ? A[i] : max(zero(T), A[i] - one(T))
                            du[_ext_idx(layout, i, a)] -= 2 * w * Lia * fac
                        else
                            du[_ext_idx(layout, i, a)] -= w * Lia * A[j]
                            du[_ext_idx(layout, j, a)] -= w * A[i] * Lja
                            tr = (F[i, j] * max(zero(T), one(T) - A[i] / Yi) + G[i, j]) * Lja / Yj
                            du[_ext_idx(layout, i, a)] += tr
                            du[_ext_idx(layout, j, a)] -= tr
                        end
                    end
                    for (cidx, (a, b)) in enumerate(layout.cherry_pairs)
                        Lia = u[_ext_idx(layout, i, a)]
                        Ljb = u[_ext_idx(layout, j, b)]
                        if i == j && a == b
                            rate = cmode === :MF1 ? Lia * Lia : max(zero(T), Lia * (Lia - one(T)))
                        elseif a == b
                            rate = max(zero(T), Lia * Ljb)
                        else
                            Lib = u[_ext_idx(layout, i, b)]
                            Lja = u[_ext_idx(layout, j, a)]
                            rate = max(zero(T), Lia * Ljb + Lib * Lja)
                        end
                        du[first(g[:cherries]) + cidx - 1] += w * rate
                    end
                end
                if has_bext
                    for a in 1:k
                        sL = zero(T)
                        for i in 1:m; sL += u[_ext_idx(layout, i, a)]; end
                        du[first(g[:ext_branch_lengths]) + a - 1] = sL
                    end
                end
            end
            if has_sackin
                X = view(u, g[:descendants])
                Q = view(u, g[:descendants_sq])
                dX = view(du, g[:descendants])
                dQ = view(du, g[:descendants_sq])
                kidx = only(g[:sackin])
                for i in 1:m, j in 1:m
                    Yi = max(Y[i], epsY); Yj = max(Y[j], epsY)
                    w = F[i, j] / (Yi * Yj)
                    if i == j
                        fac = cmode === :MF1 ? A[i] : max(zero(T), A[i] - one(T))
                        dQ[i] += 2 * w * max(zero(T), X[i]^2 - Q[i])
                        du[kidx] += 2 * w * fac * X[i]
                    else
                        tr1 = (F[i, j] + G[i, j]) / Yj
                        dX[i] += tr1 * X[j]; dX[j] -= tr1 * X[j]
                        dQ[i] += tr1 * Q[j] + 2 * w * X[i] * X[j]
                        dQ[j] -= tr1 * Q[j]
                        du[kidx] += w * (A[j] * X[i] + A[i] * X[j])
                    end
                end
            end
            return nothing
        end
        prob = ODEProblem(rhs_mf!, mu0, (first(sgrid_f), last(sgrid_f)))
        sol = solve(prob, alg; saveat = sgrid_f, callback = cb, reltol = reltol, abstol = abstol)
        SciMLBase.successful_retcode(sol) ||
            error("solve_structured_moments ($cmode) ODE solve failed with retcode $(sol.retcode)")
        nt = length(sgrid_f)
        mu_mat = hcat(sol.u...)
        Sigmas = [zeros(T, d, d) for _ in 1:nt]
        pulse_data = if !isempty(pulse_ts) && all(i -> isassigned(pulse_u_pre, i) && isassigned(pulse_u_post, i), eachindex(pulse_ts))
            np = length(pulse_ts)
            (
                times = pulse_ts,
                mu_pre = [Vector{T}(pulse_u_pre[i][1:d]) for i in 1:np],
                mu_post = [Vector{T}(pulse_u_post[i][1:d]) for i in 1:np],
                Sigma_pre = [zeros(T, d, d) for _ in 1:np],
                Sigma_post = [zeros(T, d, d) for _ in 1:np],
                J_pre = nothing,
                J_post = nothing,
            )
        else
            nothing
        end
        return _pack_structured_result(cmode, layout, sgrid_f, T_s, mu_mat, Sigmas, nothing, pulse_data)
    end

    pair_idx = [(p, q) for p in 1:d for q in p:d]
    npairs = length(pair_idx)
    u0 = zeros(T, d + npairs)
    u0[1:d] .= mu0

    use_cov = cmode !== :LNA
    use_k3 = cmode === :Gamma2 || cmode === :NB2 || cmode === :NB2_simplex

    S = zeros(T, d, d)
    f_exp = zeros(T, d)
    J = zeros(T, d, d)
    D_exp = zeros(T, d, d)
    H_u = [Int[] for _ in 1:d]
    H_v = [Int[] for _ in 1:d]
    H_c = [T[] for _ in 1:d]
    z_buf = zeros(T, d)

    sackin_mask = falses(d)
    if has_sackin
        sackin_mask[g[:descendants]] .= true
        sackin_mask[g[:descendants_sq]] .= true
        sackin_mask[only(g[:sackin])] = true
    end

    function rhs2!(du, u, _, s)
        t_fwd = clamp(T_s - Float64(s), t_0, T_s)
        _fgy_interp!(F_buf, G_buf, Y_buf, tfgy, t_fwd)
        F = F_buf; G = G_buf; Y = Y_buf
        mu = view(u, 1:d)
        @inbounds for (idx, (p, q)) in enumerate(pair_idx)
            v = u[d + idx]
            S[p, q] = v
            S[q, p] = v
        end

        fill!(f_exp, zero(T))
        fill!(J, zero(T))
        fill!(D_exp, zero(T))
        if use_k3
            @inbounds for q in 1:d
                empty!(H_u[q]); empty!(H_v[q]); empty!(H_c[q])
            end
        end

        @inline ex2(u_i::Int, v_i::Int) = mu[u_i] * mu[v_i] + (use_cov ? S[u_i, v_i] : zero(T))
        @inline function add_quad!(idx::Int, u_i::Int, v_i::Int, c)
            J[idx, u_i] += c * mu[v_i]
            J[idx, v_i] += c * mu[u_i]
            if use_k3
                push!(H_u[idx], u_i); push!(H_v[idx], v_i); push!(H_c[idx], c)
            end
        end
        @inline function add_lin!(idx::Int, u_i::Int, c)
            J[idx, u_i] += c
        end
        @inline function add_D!(p::Int, q::Int, val)
            D_exp[p, q] += val
            p != q && (D_exp[q, p] += val)
        end

        lin_base = first(g[:lineages])
        c_base = has_ext ? first(g[:cherries]) : 0

        for i in 1:m, j in 1:m
            Yi = max(Y[i], epsY); Yj = max(Y[j], epsY)
            w = F[i, j] / (Yi * Yj)
            w_pos = _primal_val(w) > 0.0
            Ai = lin_base + i - 1
            Aj = lin_base + j - 1

            if i == j
                if w_pos
                    AAm1 = max(zero(T), ex2(Ai, Ai) - mu[Ai])
                    f_exp[Ai] -= w * AAm1
                    add_quad!(Ai, Ai, Ai, -w); add_lin!(Ai, Ai, +w)
                    add_D!(Ai, Ai, w * AAm1)

                    if has_coal
                        ci = _coal_idx(layout, i, i)
                        f_exp[ci] += w * AAm1
                        add_quad!(ci, Ai, Ai, +w); add_lin!(ci, Ai, -w)
                        add_D!(ci, ci, w * AAm1)
                        add_D!(Ai, ci, -w * AAm1)
                    end

                    if has_ext
                        for a in 1:k
                            Lia = _ext_idx(layout, i, a)
                            LAm1 = max(zero(T), ex2(Lia, Ai) - mu[Lia])
                            f_exp[Lia] -= 2 * w * LAm1
                            add_quad!(Lia, Lia, Ai, -2 * w); add_lin!(Lia, Lia, +2 * w)
                            add_D!(Ai, Lia, 2 * w * LAm1)
                            has_coal && add_D!(_coal_idx(layout, i, i), Lia, -2 * w * LAm1)

                            LLm1 = max(zero(T), ex2(Lia, Lia) - mu[Lia])
                            EL2pAL = max(zero(T), ex2(Lia, Lia) + ex2(Lia, Ai) - 2 * mu[Lia])
                            add_D!(Lia, Lia, 2 * w * EL2pAL)

                            caa = c_base + layout.cherry_idx[a, a] - 1
                            f_exp[caa] += w * LLm1
                            add_quad!(caa, Lia, Lia, +w); add_lin!(caa, Lia, -w)
                            add_D!(caa, caa, w * LLm1)
                            add_D!(Ai, caa, -w * LLm1)
                            add_D!(Lia, caa, -2 * w * LLm1)
                            has_coal && add_D!(_coal_idx(layout, i, i), caa, +w * LLm1)

                            for b in (a + 1):k
                                Lib = _ext_idx(layout, i, b)
                                cab = c_base + layout.cherry_idx[a, b] - 1
                                Lab = max(zero(T), ex2(Lia, Lib))
                                f_exp[cab] += 2 * w * Lab
                                add_quad!(cab, Lia, Lib, +2 * w)
                                add_D!(cab, cab, 2 * w * Lab)
                                add_D!(Ai, cab, -2 * w * Lab)
                                add_D!(Lia, cab, -2 * w * Lab)
                                add_D!(Lib, cab, -2 * w * Lab)
                                add_D!(Lia, Lib, +2 * w * Lab)
                                has_coal && add_D!(_coal_idx(layout, i, i), cab, +2 * w * Lab)
                            end
                        end
                    end
                end
            else
                tr1 = (F[i, j] + G[i, j]) / Yj
                tr2 = w
                tr1_pos = _primal_val(tr1) > 0.0
                j_idx = has_jumps ? jump_map[(i, j)] : 0

                if w_pos
                    AiAj = max(zero(T), ex2(Ai, Aj))
                    f_exp[Aj] -= w * AiAj
                    add_quad!(Aj, Ai, Aj, -w)
                    add_D!(Aj, Aj, w * AiAj)
                    if has_coal
                        cij = _coal_idx(layout, i, j)
                        f_exp[cij] += w * AiAj
                        add_quad!(cij, Ai, Aj, +w)
                        add_D!(cij, cij, w * AiAj)
                        add_D!(Aj, cij, -w * AiAj)
                        has_jumps && add_D!(cij, j_idx, +w * AiAj)
                    end
                    if has_jumps
                        f_exp[j_idx] += w * AiAj
                        add_quad!(j_idx, Ai, Aj, +w)
                        add_D!(j_idx, j_idx, w * AiAj)
                        add_D!(Aj, j_idx, -w * AiAj)
                    end

                    if has_ext
                        for a in 1:k
                            Lia = _ext_idx(layout, i, a)
                            Lja = _ext_idx(layout, j, a)
                            LiaAj = max(zero(T), ex2(Lia, Aj))
                            f_exp[Lia] -= w * LiaAj
                            add_quad!(Lia, Lia, Aj, -w)
                            add_D!(Lia, Lia, w * LiaAj)
                            add_D!(Aj, Lia, +w * LiaAj)
                            has_coal && add_D!(_coal_idx(layout, i, j), Lia, -w * LiaAj)
                            has_jumps && add_D!(j_idx, Lia, -w * LiaAj)

                            AiLja = max(zero(T), ex2(Ai, Lja))
                            f_exp[Lja] -= w * AiLja
                            add_quad!(Lja, Ai, Lja, -w)
                            add_D!(Lja, Lja, w * AiLja)
                            add_D!(Aj, Lja, +w * AiLja)
                            has_coal && add_D!(_coal_idx(layout, i, j), Lja, -w * AiLja)
                            has_jumps && add_D!(j_idx, Lja, -w * AiLja)

                            for b in 1:k
                                Ljb = _ext_idx(layout, j, b)
                                cab = c_base + layout.cherry_idx[a, b] - 1
                                LiaLjb = max(zero(T), ex2(Lia, Ljb))
                                f_exp[cab] += w * LiaLjb
                                add_quad!(cab, Lia, Ljb, +w)
                                add_D!(cab, cab, w * LiaLjb)
                                add_D!(Aj, cab, -w * LiaLjb)
                                add_D!(Lia, cab, -w * LiaLjb)
                                add_D!(Ljb, cab, -w * LiaLjb)
                                add_D!(Lia, Ljb, +w * LiaLjb)
                                has_coal && add_D!(_coal_idx(layout, i, j), cab, +w * LiaLjb)
                                has_jumps && add_D!(j_idx, cab, +w * LiaLjb)
                            end
                        end
                    end
                end

                if tr1_pos
                    jmp_A = max(zero(T), tr1 * mu[Aj] - tr2 * ex2(Ai, Aj))
                    f_exp[Ai] += jmp_A; f_exp[Aj] -= jmp_A
                    add_lin!(Ai, Aj, +tr1); add_lin!(Aj, Aj, -tr1)
                    if w_pos
                        add_quad!(Ai, Ai, Aj, -tr2); add_quad!(Aj, Ai, Aj, +tr2)
                    end
                    add_D!(Ai, Ai, jmp_A); add_D!(Aj, Aj, jmp_A); add_D!(Ai, Aj, -jmp_A)
                    if has_jumps
                        f_exp[j_idx] += jmp_A
                        add_lin!(j_idx, Aj, +tr1)
                        w_pos && add_quad!(j_idx, Ai, Aj, -tr2)
                        add_D!(j_idx, j_idx, jmp_A)
                        add_D!(Ai, j_idx, +jmp_A); add_D!(Aj, j_idx, -jmp_A)
                    end
                    if has_ext
                        for a in 1:k
                            Lia = _ext_idx(layout, i, a)
                            Lja = _ext_idx(layout, j, a)
                            jmp_L = max(zero(T), tr1 * mu[Lja] - tr2 * ex2(Ai, Lja))
                            f_exp[Lia] += jmp_L; f_exp[Lja] -= jmp_L
                            add_lin!(Lia, Lja, +tr1); add_lin!(Lja, Lja, -tr1)
                            if w_pos
                                add_quad!(Lia, Ai, Lja, -tr2); add_quad!(Lja, Ai, Lja, +tr2)
                            end
                            add_D!(Lia, Lia, jmp_L); add_D!(Lja, Lja, jmp_L); add_D!(Lia, Lja, -jmp_L)
                            add_D!(Ai, Lia, +jmp_L); add_D!(Ai, Lja, -jmp_L)
                            add_D!(Aj, Lia, -jmp_L); add_D!(Aj, Lja, +jmp_L)
                            if has_jumps
                                add_D!(j_idx, Lia, +jmp_L); add_D!(j_idx, Lja, -jmp_L)
                            end
                        end
                    end
                end
            end
        end

        if has_bl
            bl_base = first(g[:branch_lengths])
            @inbounds for i in 1:m
                bi = bl_base + i - 1
                ai = lin_base + i - 1
                f_exp[bi] += mu[ai]
                J[bi, ai] += one(T)
            end
        end
        if has_bext
            be_base = first(g[:ext_branch_lengths])
            @inbounds for a in 1:k
                ba = be_base + a - 1
                for i in 1:m
                    lia = _ext_idx(layout, i, a)
                    f_exp[ba] += mu[lia]
                    J[ba, lia] += one(T)
                end
            end
        end

        if has_sackin
            x_base = first(g[:descendants])
            q_base = first(g[:descendants_sq])
            k_idx = only(g[:sackin])

            for i in 1:m, j in 1:m
                Yi = max(Y[i], epsY); Yj = max(Y[j], epsY)
                w = F[i, j] / (Yi * Yj)
                w_pos = _primal_val(w) > 0.0
                Ai = lin_base + i - 1; Aj = lin_base + j - 1
                Xi = x_base + i - 1; Xj = x_base + j - 1
                Qi = q_base + i - 1; Qj = q_base + j - 1

                if i == j && w_pos
                    f_exp[Qi] += 2 * w * (ex2(Xi, Xi) - mu[Qi])
                    add_quad!(Qi, Xi, Xi, 2 * w); add_lin!(Qi, Qi, -2 * w)

                    f_exp[k_idx] += 2 * w * (ex2(Ai, Xi) - mu[Xi])
                    add_quad!(k_idx, Ai, Xi, 2 * w); add_lin!(k_idx, Xi, -2 * w)

                    ax_m_x = max(zero(T), ex2(Ai, Xi) - mu[Xi])
                    add_D!(Ai, k_idx, -2 * w * ax_m_x)
                    add_D!(Ai, Qi, -2 * w * max(zero(T), ex2(Xi, Xi) - mu[Qi]))
                    add_D!(k_idx, k_idx, 2 * w * max(zero(T), ex2(Xi, Xi) + ex2(Ai, Qi) - 2 * mu[Qi]))

                    if has_coal
                        cii = _coal_idx(layout, i, i)
                        add_D!(cii, k_idx, +2 * w * ax_m_x)
                        add_D!(cii, Qi, +2 * w * max(zero(T), ex2(Xi, Xi) - mu[Qi]))
                    end
                    if has_ext
                        for a in 1:k
                            Lia = _ext_idx(layout, i, a)
                            add_D!(Lia, k_idx, -2 * w * max(zero(T), ex2(Ai, Lia) + ex2(Lia, Xi) - 2 * mu[Lia]))
                            add_D!(Lia, Qi, -4 * w * max(zero(T), ex2(Lia, Xi) - mu[Lia]))
                            LLm1 = max(zero(T), ex2(Lia, Lia) - mu[Lia])
                            caa = c_base + layout.cherry_idx[a, a] - 1
                            add_D!(caa, k_idx, +2 * w * LLm1)
                            add_D!(caa, Qi, +2 * w * LLm1)
                            for b in (a + 1):k
                                Lib = _ext_idx(layout, i, b)
                                cab = c_base + layout.cherry_idx[a, b] - 1
                                Lab = max(zero(T), ex2(Lia, Lib))
                                add_D!(cab, k_idx, +4 * w * Lab)
                                add_D!(cab, Qi, +4 * w * Lab)
                            end
                        end
                    end

                    if m > 1 && _primal_val(mu[Ai]) > 1e-6 && _primal_val(mu[Xi]) > 1e-6
                        dbar = mu[Xi] / mu[Ai]
                        sd2 = max(zero(T), mu[Qi] / mu[Ai] - dbar * dbar)
                        d_safe = max(dbar, T(1e-8))
                        R_i = mu[Ai] * (dbar^3 + 3 * dbar * sd2 + 2 * sd2 * sd2 / d_safe)
                        add_D!(Qi, k_idx, 4 * w * max(zero(T), ex2(Xi, Qi) - R_i))
                        S4_i = mu[Ai] * (dbar^4 + 6 * dbar^2 * sd2 + 8 * dbar * sd2^2 / d_safe +
                                         3 * sd2^2 + 6 * sd2^3 / (d_safe * d_safe))
                        add_D!(Qi, Qi, 4 * w * max(zero(T), ex2(Qi, Qi) - S4_i))
                    end
                elseif i != j
                    tr1 = (F[i, j] + G[i, j]) / Yj
                    tr2 = w
                    f_exp[Xi] += tr1 * mu[Xj]; f_exp[Xj] -= tr1 * mu[Xj]
                    add_lin!(Xi, Xj, +tr1); add_lin!(Xj, Xj, -tr1)

                    f_exp[Qi] += tr1 * mu[Qj]; f_exp[Qj] -= tr1 * mu[Qj]
                    add_lin!(Qi, Qj, +tr1); add_lin!(Qj, Qj, -tr1)

                    if w_pos
                        f_exp[Qi] += 2 * w * ex2(Xi, Xj)
                        add_quad!(Qi, Xi, Xj, 2 * w)

                        f_exp[k_idx] += w * (ex2(Aj, Xi) + ex2(Ai, Xj))
                        add_quad!(k_idx, Aj, Xi, w); add_quad!(k_idx, Ai, Xj, w)

                        add_D!(Aj, k_idx, -w * (ex2(Aj, Xi) + ex2(Ai, Xj)))
                        add_D!(Aj, Xi, -w * ex2(Ai, Xj))
                        add_D!(Aj, Xj, +w * ex2(Ai, Xj))
                        add_D!(Aj, Qi, -w * (2 * ex2(Xi, Xj) + ex2(Ai, Qj)))
                        add_D!(Aj, Qj, +w * ex2(Ai, Qj))
                        xk_val = w * (ex2(Ai, Qj) + ex2(Xi, Xj))
                        add_D!(Xi, k_idx, +xk_val); add_D!(Xj, k_idx, -xk_val)
                        add_D!(k_idx, k_idx, w * max(zero(T), ex2(Aj, Qi) + ex2(Ai, Qj) + 2 * ex2(Xi, Xj)))

                        if has_coal
                            cij = _coal_idx(layout, i, j)
                            add_D!(cij, k_idx, +w * (ex2(Aj, Xi) + ex2(Ai, Xj)))
                            add_D!(cij, Xi, +w * ex2(Ai, Xj)); add_D!(cij, Xj, -w * ex2(Ai, Xj))
                            add_D!(cij, Qi, +w * (2 * ex2(Xi, Xj) + ex2(Ai, Qj)))
                            add_D!(cij, Qj, -w * ex2(Ai, Qj))
                        end
                        if has_jumps
                            j_idx = jump_map[(i, j)]
                            add_D!(j_idx, k_idx, +w * (ex2(Aj, Xi) + ex2(Ai, Xj)))
                            add_D!(j_idx, Xi, +w * ex2(Ai, Xj)); add_D!(j_idx, Xj, -w * ex2(Ai, Xj))
                            add_D!(j_idx, Qi, +w * (2 * ex2(Xi, Xj) + ex2(Ai, Qj)))
                            add_D!(j_idx, Qj, -w * ex2(Ai, Qj))
                        end
                        if has_ext
                            for a in 1:k
                                Lia = _ext_idx(layout, i, a)
                                Lja = _ext_idx(layout, j, a)
                                add_D!(Lia, k_idx, -w * max(zero(T), ex2(Lia, Aj) + ex2(Lia, Xj)))
                                add_D!(Lia, Xi, -w * max(zero(T), ex2(Lia, Xj)))
                                add_D!(Lia, Xj, +w * max(zero(T), ex2(Lia, Xj)))
                                add_D!(Lia, Qi, -w * max(zero(T), 2 * ex2(Lia, Xj) + ex2(Lia, Qj)))
                                add_D!(Lia, Qj, +w * max(zero(T), ex2(Lia, Qj)))
                                add_D!(Lja, k_idx, -w * max(zero(T), ex2(Xi, Lja) + ex2(Ai, Lja)))
                                add_D!(Lja, Xi, -w * max(zero(T), ex2(Ai, Lja)))
                                add_D!(Lja, Xj, +w * max(zero(T), ex2(Ai, Lja)))
                                add_D!(Lja, Qi, -w * max(zero(T), 2 * ex2(Xi, Lja) + ex2(Ai, Lja)))
                                add_D!(Lja, Qj, +w * max(zero(T), ex2(Ai, Lja)))
                                for b in 1:k
                                    Ljb = _ext_idx(layout, j, b)
                                    cab = c_base + layout.cherry_idx[a, b] - 1
                                    LiaLjb = max(zero(T), ex2(Lia, Ljb))
                                    add_D!(cab, k_idx, +2 * w * LiaLjb)
                                    add_D!(cab, Xi, +w * LiaLjb); add_D!(cab, Xj, -w * LiaLjb)
                                    add_D!(cab, Qi, +3 * w * LiaLjb); add_D!(cab, Qj, -w * LiaLjb)
                                end
                            end
                        end
                    end
                    xq_val = tr1 * max(zero(T), mu[Qj])
                    add_D!(Xi, Xi, xq_val); add_D!(Xj, Xj, xq_val); add_D!(Xi, Xj, -xq_val)

                    ax_jmp = max(zero(T), tr1 * mu[Xj] - tr2 * ex2(Ai, Xj))
                    add_D!(Ai, Xi, +ax_jmp); add_D!(Ai, Xj, -ax_jmp)
                    add_D!(Aj, Xi, -ax_jmp); add_D!(Aj, Xj, +ax_jmp)

                    aq_jmp = max(zero(T), tr1 * mu[Qj] - tr2 * ex2(Ai, Qj))
                    add_D!(Ai, Qi, +aq_jmp); add_D!(Ai, Qj, -aq_jmp)
                    add_D!(Aj, Qi, -aq_jmp); add_D!(Aj, Qj, +aq_jmp)

                    if has_jumps
                        j_idx = jump_map[(i, j)]
                        add_D!(j_idx, Xi, +ax_jmp); add_D!(j_idx, Xj, -ax_jmp)
                        add_D!(j_idx, Qi, +aq_jmp); add_D!(j_idx, Qj, -aq_jmp)
                    end
                    if has_ext && _primal_val(tr1) > 0.0
                        for a in 1:k
                            Lia = _ext_idx(layout, i, a)
                            Lja = _ext_idx(layout, j, a)
                            jmp_L = max(zero(T), tr1 * mu[Lja] - tr2 * ex2(Ai, Lja))
                            add_D!(Lia, Xi, +jmp_L); add_D!(Lia, Xj, -jmp_L)
                            add_D!(Lja, Xi, -jmp_L); add_D!(Lja, Xj, +jmp_L)
                            add_D!(Lia, Qi, +jmp_L); add_D!(Lia, Qj, -jmp_L)
                            add_D!(Lja, Qi, -jmp_L); add_D!(Lja, Qj, +jmp_L)
                        end
                    end
                end
            end
        end

        @inbounds for q in 1:d
            du[q] = f_exp[q]
        end

        if use_k3
            if cmode === :NB2_simplex
                A_tot = zero(T)
                @inbounds for i in 1:m
                    A_tot += max(zero(T), mu[lin_base + i - 1])
                end
                excess = A_tot - one(T)
                @inbounds for q in 1:d
                    if q >= lin_base && q < lin_base + m
                        mq = max(zero(T), mu[q])
                        if _primal_val(A_tot) > 1.0 && _primal_val(mq) > 0.0
                            πq = mq / A_tot
                            # Smoothly approaches b = 1 for m = 1 (πq = 1) and b -> 0 as A_tot -> 1+
                            # for m >= 2 (preserving exact Bernoulli limit z_q = μ_q without variance blow-up)
                            omπ = max(zero(T), one(T) - πq)
                            att = _primal_val(omπ) <= 1e-14 ? one(T) :
                                  (_primal_val(excess) > 1e-6 ? exp(-omπ / excess) : zero(T))
                            z_buf[q] = max(zero(T), mq - πq * att)
                        else
                            z_buf[q] = m == 1 ? zero(T) : mq
                        end
                    else
                        z_buf[q] = max(zero(T), mu[q] - T(layout.shift_floor[q]))
                    end
                end
            else
                @inbounds for q in 1:d
                    z_buf[q] = max(zero(T), mu[q] - T(layout.shift_floor[q]))
                end
            end
        end

        @inbounds for (idx, (p, q)) in enumerate(pair_idx)
            val = D_exp[p, q]
            for u_i in 1:d
                val += J[p, u_i] * S[u_i, q] + S[p, u_i] * J[q, u_i]
            end
            if use_k3
                hu_q = H_u[q]; hv_q = H_v[q]; hc_q = H_c[q]
                for r in eachindex(hc_q)
                    val += hc_q[r] * _struct_k3(cmode, p, hu_q[r], hv_q[r], z_buf, S, layout.discrete_mask, sackin_mask)
                end
                hu_p = H_u[p]; hv_p = H_v[p]; hc_p = H_c[p]
                for r in eachindex(hc_p)
                    val += hc_p[r] * _struct_k3(cmode, q, hu_p[r], hv_p[r], z_buf, S, layout.discrete_mask, sackin_mask)
                end
            end
            du[d + idx] = val
        end
        return nothing
    end

    prob = ODEProblem(rhs2!, u0, (first(sgrid_f), last(sgrid_f)))
    sol = solve(prob, alg; saveat = sgrid_f, callback = cb, reltol = reltol, abstol = abstol)
    SciMLBase.successful_retcode(sol) ||
        error("solve_structured_moments ($cmode) ODE solve failed with retcode $(sol.retcode)")

    function _unpack_sigma(u_vec)
        Smat = zeros(T, d, d)
        @inbounds for (idx, (p, q)) in enumerate(pair_idx)
            Smat[p, q] = Smat[q, p] = u_vec[d + idx]
        end
        return Smat
    end

    du_tmp = save_jacobians ? similar(u0) : nothing
    function _eval_jeff(u_vec, t_s::Float64)
        rhs2!(du_tmp, u_vec, nothing, t_s)
        J_eff = copy(J)
        if use_k3
            is_nb = (cmode === :NB2 || cmode === :NB2_simplex)
            @inbounds for q in 1:d
                hu_q = H_u[q]; hv_q = H_v[q]; hc_q = H_c[q]
                for r in eachindex(hc_q)
                    u_r = hu_q[r]; v_r = hv_q[r]; c_r = hc_q[r]
                    if u_r == v_r
                        iu = _mc_safe_inv(z_buf[u_r], 1e-5)
                        d_u = (is_nb && layout.discrete_mask[u_r]) ? one(T) : zero(T)
                        J_eff[q, u_r] += c_r * (T(2) * max(zero(T), S[u_r, u_r]) * iu - d_u)
                    elseif !sackin_mask[u_r] && sackin_mask[v_r]
                        # Matches _struct_k3 regression branch for mixed non-Sackin/Sackin pairs
                        if _primal_val(S[u_r, u_r]) > 0.0
                            iu = _mc_safe_inv(z_buf[u_r], 1e-5)
                            d_u = (is_nb && layout.discrete_mask[u_r]) ? one(T) : zero(T)
                            J_eff[q, v_r] += c_r * (T(2) * max(zero(T), S[u_r, u_r]) * iu - d_u)
                        end
                    elseif sackin_mask[u_r] && !sackin_mask[v_r]
                        if _primal_val(S[v_r, v_r]) > 0.0
                            iv = _mc_safe_inv(z_buf[v_r], 1e-5)
                            d_v = (is_nb && layout.discrete_mask[v_r]) ? one(T) : zero(T)
                            J_eff[q, u_r] += c_r * (T(2) * max(zero(T), S[v_r, v_r]) * iv - d_v)
                        end
                    else
                        iu = _mc_safe_inv(z_buf[u_r], 1e-5)
                        iv = _mc_safe_inv(z_buf[v_r], 1e-5)
                        J_eff[q, u_r] += c_r * (T(2) / T(3)) * S[u_r, v_r] * iu
                        J_eff[q, v_r] += c_r * (T(2) / T(3)) * S[u_r, v_r] * iv
                    end
                end
            end
        end
        return J_eff
    end

    nt = length(sgrid_f)
    mu_mat = zeros(T, d, nt)
    Sigmas = Vector{Matrix{T}}(undef, nt)
    J_traj = save_jacobians ? Vector{Matrix{T}}(undef, nt) : nothing
    for (ti, u) in enumerate(sol.u)
        mu_mat[:, ti] .= u[1:d]
        Sigmas[ti] = _unpack_sigma(u)
        if save_jacobians
            J_traj[ti] = _eval_jeff(u, sgrid_f[ti])
        end
    end

    pulse_data = if !isempty(pulse_ts) && all(i -> isassigned(pulse_u_pre, i) && isassigned(pulse_u_post, i), eachindex(pulse_ts))
        np = length(pulse_ts)
        (
            times = pulse_ts,
            mu_pre = [Vector{T}(pulse_u_pre[i][1:d]) for i in 1:np],
            mu_post = [Vector{T}(pulse_u_post[i][1:d]) for i in 1:np],
            Sigma_pre = [_unpack_sigma(pulse_u_pre[i]) for i in 1:np],
            Sigma_post = [_unpack_sigma(pulse_u_post[i]) for i in 1:np],
            J_pre = save_jacobians ? [_eval_jeff(pulse_u_pre[i], pulse_ts[i]) for i in 1:np] : nothing,
            J_post = save_jacobians ? [_eval_jeff(pulse_u_post[i], pulse_ts[i]) for i in 1:np] : nothing,
        )
    else
        nothing
    end

    return _pack_structured_result(cmode, layout, sgrid_f, T_s, mu_mat, Sigmas, J_traj, pulse_data)
end

function _pack_structured_result(closure::Symbol, layout::StructuredMomentLayout,
    sgrid::Vector{Float64}, T_sample::Float64,
    mu_mat::Matrix{T}, Sigmas::Vector{Matrix{T}},
    J_traj::Union{Nothing,Vector{Matrix{T}}} = nothing,
    pulse_data = nothing) where {T<:Real}
    nt = length(sgrid)
    g = layout.groups
    m = layout.m
    lin_r = g[:lineages]

    q_r = (m > 1 && haskey(g, :descendants_sq)) ? g[:descendants_sq] : (1:0)
    has_neg = false
    for ti in 1:nt
        S = Sigmas[ti]
        for i in 1:size(S, 1)
            (i in q_r) && continue
            sc = max(1.0, abs(_primal_val(mu_mat[i, ti])))
            if _primal_val(S[i, i]) < -1e-9 * sc * sc
                has_neg = true
                break
            end
        end
        has_neg && break
    end

    A_tot_mean = [sum(view(mu_mat, lin_r, ti)) for ti in 1:nt]
    A_tot_var = [sum(view(Sigmas[ti], lin_r, lin_r)) for ti in 1:nt]

    out = Dict{Symbol,Any}(
        :closure => closure,
        :layout => layout,
        :s => sgrid,
        :t_fwd => T_sample .- sgrid,
        :mu => mu_mat,
        :Sigma => Sigmas,
        :has_negative_variance => has_neg,
        :A_mean => mu_mat[lin_r, :],
        :A_var => hcat([[Sigmas[ti][lin_r[i], lin_r[i]] for i in 1:m] for ti in 1:nt]...),
        :A_tot_mean => A_tot_mean,
        :A_tot_var => A_tot_var,
        :A_tot_std => _mc_safe_sd.(A_tot_var, A_tot_mean),
    )

    if haskey(g, :branch_lengths)
        br = g[:branch_lengths]
        out[:B_mean] = mu_mat[br, :]
        out[:B_var] = hcat([[Sigmas[ti][br[i], br[i]] for i in eachindex(br)] for ti in 1:nt]...)
        out[:B_std] = _mc_safe_sd.(out[:B_var], out[:B_mean])
        out[:B_tot_mean] = [sum(view(mu_mat, br, ti)) for ti in 1:nt]
        out[:B_tot_var] = [sum(view(Sigmas[ti], br, br)) for ti in 1:nt]
        out[:B_tot_std] = _mc_safe_sd.(out[:B_tot_var], out[:B_tot_mean])
    end

    if haskey(g, :external)
        er = g[:external]
        cr = g[:cherries]
        out[:L_tot_mean] = [sum(view(mu_mat, er, ti)) for ti in 1:nt]
        out[:L_tot_var] = [sum(view(Sigmas[ti], er, er)) for ti in 1:nt]
        out[:L_tot_std] = _mc_safe_sd.(out[:L_tot_var], out[:L_tot_mean])
        out[:C_mean] = mu_mat[cr, :]
        out[:C_var] = hcat([[Sigmas[ti][cr[i], cr[i]] for i in eachindex(cr)] for ti in 1:nt]...)
        out[:C_tot_mean] = [sum(view(mu_mat, cr, ti)) for ti in 1:nt]
        out[:C_tot_var] = [sum(view(Sigmas[ti], cr, cr)) for ti in 1:nt]
        out[:C_tot_std] = _mc_safe_sd.(out[:C_tot_var], out[:C_tot_mean])
    end

    if haskey(g, :ext_branch_lengths)
        ber = g[:ext_branch_lengths]
        out[:Bext_tot_mean] = [sum(view(mu_mat, ber, ti)) for ti in 1:nt]
        out[:Bext_tot_var] = [sum(view(Sigmas[ti], ber, ber)) for ti in 1:nt]
        out[:Bext_tot_std] = _mc_safe_sd.(out[:Bext_tot_var], out[:Bext_tot_mean])
    end

    if haskey(g, :jumps)
        jr = g[:jumps]
        out[:J_mean] = mu_mat[jr, :]
        out[:J_var] = hcat([[Sigmas[ti][jr[i], jr[i]] for i in eachindex(jr)] for ti in 1:nt]...)
        out[:J_std] = _mc_safe_sd.(out[:J_var], out[:J_mean])
        out[:J_tot_mean] = [sum(view(mu_mat, jr, ti)) for ti in 1:nt]
        out[:J_tot_var] = [sum(view(Sigmas[ti], jr, jr)) for ti in 1:nt]
        out[:J_tot_std] = _mc_safe_sd.(out[:J_tot_var], out[:J_tot_mean])
    end

    if haskey(g, :coalescences)
        nr = g[:coalescences]
        out[:N_mean] = mu_mat[nr, :]
        out[:N_var] = hcat([[Sigmas[ti][nr[i], nr[i]] for i in eachindex(nr)] for ti in 1:nt]...)
        out[:N_std] = _mc_safe_sd.(out[:N_var], out[:N_mean])
        out[:N_tot_mean] = [sum(view(mu_mat, nr, ti)) for ti in 1:nt]
        out[:N_tot_var] = [sum(view(Sigmas[ti], nr, nr)) for ti in 1:nt]
        out[:N_tot_std] = _mc_safe_sd.(out[:N_tot_var], out[:N_tot_mean])
    end

    if haskey(g, :sackin)
        ki = only(g[:sackin])
        out[:K_mean] = vec(mu_mat[ki, :])
        out[:K_var] = [Sigmas[ti][ki, ki] for ti in 1:nt]
        out[:K_std] = _mc_safe_sd.(out[:K_var], out[:K_mean])
    end

    if J_traj !== nothing
        out[:J] = J_traj
    end
    if pulse_data !== nothing
        out[:pulse_data] = pulse_data
    end

    return (; out...)
end

function _build_marginal_projection(layout::StructuredMomentLayout, vars)
    g = layout.groups
    d = layout.nstates
    var_list = (vars isa Symbol || vars isa Integer) ? [vars] : collect(vars)
    rows = Vector{Vector{Float64}}()
    labels = String[]
    total_aliases = Dict(
        :A_tot => :lineages,
        :B_tot => :branch_lengths,
        :C_tot => :cherries,
        :L_tot => :external,
        :Bext_tot => :ext_branch_lengths,
        :J_tot => :jumps,
        :N_tot => :coalescences,
        :K => :sackin,
    )
    for v in var_list
        if v isa Integer
            1 <= v <= d || throw(BoundsError(1:d, v))
            r = zeros(Float64, d); r[v] = 1.0
            push!(rows, r); push!(labels, "x[$v]")
        elseif v isa Symbol && haskey(total_aliases, v)
            grp = total_aliases[v]
            haskey(g, grp) || throw(ArgumentError("Observable :$v requires state group :$grp in `states`"))
            r = zeros(Float64, d)
            for idx in g[grp]; r[idx] = 1.0; end
            push!(rows, r); push!(labels, String(v))
        elseif v isa Symbol && haskey(g, v)
            rng = g[v]
            for (k_i, idx) in enumerate(rng)
                r = zeros(Float64, d); r[idx] = 1.0
                push!(rows, r)
                push!(labels, length(rng) == 1 ? String(v) : "$(v)[$k_i]")
            end
        else
            throw(ArgumentError("Unknown marginal observable: $v"))
        end
    end
    P = zeros(Float64, length(rows), d)
    for (i, r) in enumerate(rows)
        P[i, :] .= r
    end
    return P, labels
end

"""
    marginal(res, vars; s=nothing) -> NamedTuple

Extract marginal `(mean, cov, sd, names, s)` for any subset of observables from a
[`solve_structured_moments`](@ref) result.

- `vars`: a single `Symbol` or `Integer`, or a tuple/vector mixing group names
  (`:lineages`, `:branch_lengths`, `:cherries`, `:ext_branch_lengths`, `:jumps`,
  `:coalescences`, `:sackin`), summary totals (`:A_tot`, `:B_tot`, `:C_tot`,
  `:L_tot`, `:Bext_tot`, `:J_tot`, `:N_tot`, `:K`), and raw state indices.
- `s`: backward time at which to evaluate (`nothing` selects the terminal grid point
  `last(res.s)`; a real scalar linearly interpolates `(mu, Sigma)` along `res.s`;
  `s = :all` returns trajectories across all grid points).
"""
function marginal(res, vars; s = nothing)
    P, labels = _build_marginal_projection(res.layout, vars)
    sgrid = res.s
    nt = length(sgrid)
    T = eltype(res.mu)
    if s === :all
        means = [P * view(res.mu, :, ti) for ti in 1:nt]
        covs = [P * res.Sigma[ti] * P' for ti in 1:nt]
        sds = [[_mc_safe_sd(covs[ti][i, i], means[ti][i]) for i in eachindex(labels)] for ti in 1:nt]
        return (s = sgrid, names = labels, mean = means, cov = covs, sd = sds)
    end
    if s === nothing
        mu_s = Vector{T}(view(res.mu, :, nt))
        S_s = res.Sigma[nt]
        s_eval = last(sgrid)
    else
        s_val = Float64(s)
        if s_val <= first(sgrid)
            mu_s = Vector{T}(view(res.mu, :, 1))
            S_s = res.Sigma[1]
        elseif s_val >= last(sgrid)
            mu_s = Vector{T}(view(res.mu, :, nt))
            S_s = res.Sigma[nt]
        else
            idx = clamp(searchsortedlast(sgrid, s_val), 1, nt - 1)
            w = (s_val - sgrid[idx]) / (sgrid[idx + 1] - sgrid[idx])
            mu_s = (1.0 - w) .* view(res.mu, :, idx) .+ w .* view(res.mu, :, idx + 1)
            S_s = (1.0 - w) .* res.Sigma[idx] .+ w .* res.Sigma[idx + 1]
        end
        s_eval = s_val
    end
    m_sub = P * mu_s
    C_sub = P * S_s * P'
    C_sub = T(0.5) .* (C_sub .+ C_sub')
    sd_sub = [_mc_safe_sd(C_sub[i, i], m_sub[i]) for i in eachindex(labels)]
    return (s = s_eval, names = labels, mean = m_sub, cov = C_sub, sd = sd_sub)
end

"""
    newman_assortativity_moments(res; min_cherries=2.0) -> NamedTuple

Compute 2nd-order delta-method mean, variance, and standard deviation of Newman's
cherry assortativity coefficient ``r`` for arbitrary ``k \\ge 2`` character states:
``r = (\\operatorname{tr}(e) - \\sum_i a_i^2) / (1 - \\sum_i a_i^2)``, where
``e_{aa} = 2 C_{aa} / M``, ``e_{ab} = C_{ab} / M`` (``a \\ne b``), ``M = 2 \\sum_{a \\le b} C_{ab}``,
and ``a_i = \\sum_j e_{ij}``. Reduces identically to ``(4 C_{11} C_{22} - C_{12}^2) / (d_1 d_2)``
for ``k = 2``.
"""
function newman_assortativity_moments(res; min_cherries::Float64 = 2.0)
    layout = res.layout
    k = layout.k
    k >= 2 || throw(ArgumentError("newman_assortativity_moments requires k >= 2 character states"))
    haskey(layout.groups, :cherries) ||
        throw(ArgumentError("newman_assortativity_moments requires :cherries in `states`"))
    cr = layout.groups[:cherries]
    c_pairs = layout.cherry_pairs
    nt = length(res.s)

    function _r_fn(c)
        S_t = eltype(c)
        M = 2 * sum(c)
        invM = one(S_t) / M
        a = zeros(S_t, k)
        tr_e = zero(S_t)
        @inbounds for (idx, (u, v)) in enumerate(c_pairs)
            cuv = c[idx]
            if u == v
                e_uu = 2 * cuv * invM
                tr_e += e_uu
                a[u] += e_uu
            else
                e_uv = cuv * invM
                a[u] += e_uv
                a[v] += e_uv
            end
        end
        sum_a2 = zero(S_t)
        @inbounds for i in 1:k
            sum_a2 += a[i] * a[i]
        end
        return (tr_e - sum_a2) / (one(S_t) - sum_a2)
    end

    r_plugin = fill(NaN, nt)
    r_mean = fill(NaN, nt)
    r_var = fill(NaN, nt)
    r_std = fill(NaN, nt)

    for ti in 1:nt
        c_mu = Float64[_primal_val(res.mu[i, ti]) for i in cr]
        tot_c = sum(c_mu)
        if tot_c < min_cherries
            continue
        end
        # Check non-degenerate denominator (1 - sum a_i^2 > 1e-8)
        M = 2.0 * tot_c
        a_chk = zeros(Float64, k)
        for (idx, (u, v)) in enumerate(c_pairs)
            if u == v
                a_chk[u] += 2.0 * c_mu[idx] / M
            else
                a_chk[u] += c_mu[idx] / M
                a_chk[v] += c_mu[idx] / M
            end
        end
        denom = 1.0 - sum(abs2, a_chk)
        if denom < 1e-8
            continue
        end
        S_c = Float64[_primal_val(res.Sigma[ti][i, j]) for i in cr, j in cr]
        val = _r_fn(c_mu)
        gr = ForwardDiff.gradient(_r_fn, c_mu)
        H = ForwardDiff.hessian(_r_fn, c_mu)
        v = max(0.0, dot(gr, S_c * gr))
        r_plugin[ti] = val
        r_mean[ti] = clamp(val + 0.5 * sum(H .* S_c), -1.0, 1.0)
        r_var[ti] = v
        r_std[ti] = sqrt(v)
    end

    return (s = res.s, r_plugin = r_plugin, r_mean = r_mean, r_var = r_var, r_std = r_std)
end

function normalized_cherry_moments(res, n::Int)
    e_c = n / 3.0
    sd_c = sqrt(2.0 * n / 45.0)
    return (
        s = res.s,
        C_norm_mean = (res.C_tot_mean .- e_c) ./ sd_c,
        C_norm_std = res.C_tot_std ./ sd_c,
    )
end

function normalized_sackin_moments(res, n::Int)
    H1 = sum(1.0 / j for j in 1:n)
    H2 = sum(1.0 / (j^2) for j in 1:n)
    e_k = 2.0 * n * (H1 - 1.0)
    sd_k = sqrt(max(1e-12, 7.0 * n^2 - 4.0 * n^2 * H2 - 2.0 * n * H1 - Float64(n)))
    return (
        s = res.s,
        K_norm_mean = (res.K_mean .- e_k) ./ sd_k,
        K_norm_std = res.K_std ./ sd_k,
    )
end

# Interpolate Jacobian J(s) linearly along saved grid res.s (AD-generic), respecting any pulse discontinuities.
# `side` is :right (default, right-continuous at pulse times) or :left (left limit approaching a pulse from below).
function _interp_jac(J_traj::Vector{Matrix{T}}, sgrid::Vector{Float64}, s_val::Float64;
                     pulse_data = nothing, side::Symbol = :right) where {T<:Real}
    nt = length(sgrid)
    if pulse_data === nothing || pulse_data.J_pre === nothing || isempty(pulse_data.times)
        s_val <= first(sgrid) && return J_traj[1]
        s_val >= last(sgrid) && return J_traj[nt]
        idx = clamp(searchsortedlast(sgrid, s_val), 1, nt - 1)
        w = (s_val - sgrid[idx]) / (sgrid[idx + 1] - sgrid[idx])
        return (1.0 - w) .* J_traj[idx] .+ w .* J_traj[idx + 1]
    end
    pts = pulse_data.times
    for (pi, tp) in enumerate(pts)
        if abs(s_val - tp) <= 1e-12
            return side === :left ? pulse_data.J_pre[pi] : pulse_data.J_post[pi]
        end
    end
    s_val <= first(sgrid) && return J_traj[1]
    s_val >= last(sgrid) && return J_traj[nt]
    idx = clamp(searchsortedlast(sgrid, s_val), 1, nt - 1)
    t_lo = sgrid[idx]; J_lo = J_traj[idx]
    t_hi = sgrid[idx + 1]; J_hi = J_traj[idx + 1]
    # Narrow [t_lo, t_hi] to the continuous sub-interval between adjacent pulses
    for (pi, tp) in enumerate(pts)
        if tp > t_lo + 1e-12 && tp < t_hi - 1e-12
            if tp < s_val
                t_lo = tp; J_lo = pulse_data.J_post[pi]
            else
                t_hi = tp; J_hi = pulse_data.J_pre[pi]
                break
            end
        elseif abs(tp - t_lo) <= 1e-12
            J_lo = pulse_data.J_post[pi]
        elseif abs(tp - t_hi) <= 1e-12
            J_hi = pulse_data.J_pre[pi]
        end
    end
    w = (s_val - t_lo) / max(t_hi - t_lo, 1e-15)
    return (1.0 - w) .* J_lo .+ w .* J_hi
end

# Propagate fundamental transition matrix Φ from s_a to s_b along dΦ/ds = J(s) Φ via
# stability-controlled RK4 (adapting substeps so h * ||J||_1 <= 0.25; AD-generic)
function _propagate_phi(J_traj::Vector{Matrix{T}}, sgrid::Vector{Float64},
                        s_a::Float64, s_b::Float64; n_sub_per_grid::Int = 2,
                        pulse_data = nothing) where {T<:Real}
    d = size(J_traj[1], 1)
    Phi = Matrix{T}(I, d, d)
    s_b <= s_a + 1e-14 && return Phi
    # Collect grid knots and pulse times strictly between s_a and s_b so J(s) is smooth on every sub-interval
    knots = Float64[s_a]
    for sg in sgrid
        if sg > s_a + 1e-12 && sg < s_b - 1e-12
            push!(knots, sg)
        end
    end
    if pulse_data !== nothing && !isempty(pulse_data.times)
        for tp in pulse_data.times
            if tp > s_a + 1e-12 && tp < s_b - 1e-12
                push!(knots, tp)
            end
        end
    end
    push!(knots, s_b)
    sort!(knots)
    # Deduplicate near-identical knots
    uknots = Float64[knots[1]]
    for kv in knots[2:end]
        if kv > last(uknots) + 1e-12
            push!(uknots, kv)
        end
    end
    for ki in 1:(length(uknots) - 1)
        ta = uknots[ki]; tb = uknots[ki + 1]
        dt_k = tb - ta
        J_a = _interp_jac(J_traj, sgrid, ta; pulse_data = pulse_data, side = :right)
        J_b = _interp_jac(J_traj, sgrid, tb; pulse_data = pulse_data, side = :left)
        # 1-norm upper bound on J over [ta, tb] for RK4 stability (h * ||J||_1 <= 0.25 << 2.785)
        norm_J = 0.0
        @inbounds for col in 1:d
            s_a_col = 0.0
            s_b_col = 0.0
            for row in 1:d
                s_a_col += abs(_primal_val(J_a[row, col]))
                s_b_col += abs(_primal_val(J_b[row, col]))
            end
            norm_J = max(norm_J, s_a_col, s_b_col)
        end
        n_sub = max(n_sub_per_grid, min(4096, ceil(Int, 8.0 * norm_J * dt_k)))
        h = dt_k / n_sub
        for sub in 1:n_sub
            t0 = ta + (sub - 1) * h
            tm = t0 + 0.5 * h
            t1 = t0 + h
            J0 = sub == 1 ? J_a : _interp_jac(J_traj, sgrid, t0; pulse_data = pulse_data, side = :right)
            Jm = _interp_jac(J_traj, sgrid, tm; pulse_data = pulse_data, side = :right)
            J1 = sub == n_sub ? J_b : _interp_jac(J_traj, sgrid, t1; pulse_data = pulse_data, side = :left)
            k1 = J0 * Phi
            k2 = Jm * (Phi .+ (0.5 * h) .* k1)
            k3 = Jm * (Phi .+ (0.5 * h) .* k2)
            k4 = J1 * (Phi .+ h .* k3)
            Phi = Phi .+ (h / 6.0) .* (k1 .+ 2.0 .* k2 .+ 2.0 .* k3 .+ k4)
        end
    end
    return Phi
end

# Element-type-generic lower-triangular Cholesky decomposition + quadratic form r' C^{-1} r and logdet(C)
# Works seamlessly with Float64 and nested ForwardDiff.Dual numbers (gradient & Hessian).
function _generic_cholesky_quad_logdet(r::AbstractVector{T}, C::AbstractMatrix{T}, ridge::Float64) where {T<:Real}
    n = length(r)
    L = zeros(T, n, n)
    logdet_val = zero(T)
    @inbounds for j in 1:n
        s = C[j, j] + T(ridge)
        for k in 1:(j - 1)
            s -= L[j, k] * L[j, k]
        end
        _primal_val(s) > 0.0 || return (T(Inf), T(Inf), false)
        ljj = sqrt(s)
        L[j, j] = ljj
        logdet_val += T(2) * log(ljj)
        inv_ljj = one(T) / ljj
        for i in (j + 1):n
            sij = C[i, j]
            for k in 1:(j - 1)
                sij -= L[i, k] * L[j, k]
            end
            L[i, j] = sij * inv_ljj
        end
    end
    # Forward solve L * y = r -> quad = y' * y
    y = zeros(T, n)
    quad = zero(T)
    @inbounds for i in 1:n
        s = r[i]
        for k in 1:(i - 1)
            s -= L[i, k] * y[k]
        end
        yi = s / L[i, i]
        y[i] = yi
        quad += yi * yi
    end
    return (quad, logdet_val, true)
end

"""
    multi_time_moments(res, vars, s_times) -> NamedTuple

Compute joint multi-time mean vector and cross-time covariance matrix across an
increasing vector of backward times `s_times` using the linear-noise two-time
propagator ``\\mathrm{Cov}(\\mathbf{X}(s_b), \\mathbf{X}(s_a)) = \\boldsymbol{\\Phi}(s_b, s_a) \\boldsymbol{\\Sigma}(s_a)``
for ``s_b \\ge s_a``. Requires `res` computed with `save_jacobians = true` when
`length(s_times) > 1`. Fully `ForwardDiff`-compatible.
"""
function multi_time_moments(res, vars, s_times::AbstractVector{<:Real})
    s_vec = Float64.(s_times)
    nt_q = length(s_vec)
    nt_q >= 1 || throw(ArgumentError("s_times must be non-empty"))
    all(isfinite, s_vec) || throw(ArgumentError("s_times must contain only finite values"))
    issorted(s_vec; lt = <=) || throw(ArgumentError("s_times must be strictly increasing (duplicate times yield a singular joint covariance)"))
    sgrid = res.s
    (first(s_vec) >= first(sgrid) - 1e-12 && last(s_vec) <= last(sgrid) + 1e-12) ||
        throw(ArgumentError("s_times [$(first(s_vec)), $(last(s_vec))] must lie within solved grid [$(first(sgrid)), $(last(sgrid))]"))
    if nt_q > 1 && !hasproperty(res, :J)
        throw(ArgumentError("multi_time_moments with multiple times requires `solve_structured_moments(...; save_jacobians = true)`"))
    end
    P, base_labels = _build_marginal_projection(res.layout, vars)
    q = length(base_labels)
    T = eltype(res.mu)
    d = res.layout.nstates

    # Extract piecewise-continuous (mu, Sigma) at each requested time without smearing across pulses
    nt_g = length(sgrid)
    pulse_data = hasproperty(res, :pulse_data) ? res.pulse_data : nothing
    mus = Vector{Vector{T}}(undef, nt_q)
    Sigs = Vector{Matrix{T}}(undef, nt_q)
    for (ti, sv) in enumerate(s_vec)
        matched_pulse = false
        if pulse_data !== nothing && !isempty(pulse_data.times)
            for (pi, tp) in enumerate(pulse_data.times)
                if abs(sv - tp) <= 1e-12
                    mus[ti] = pulse_data.mu_post[pi]
                    Sigs[ti] = pulse_data.Sigma_post[pi]
                    matched_pulse = true
                    break
                end
            end
        end
        matched_pulse && continue
        if sv <= first(sgrid)
            mus[ti] = Vector{T}(view(res.mu, :, 1))
            Sigs[ti] = res.Sigma[1]
        elseif sv >= last(sgrid)
            mus[ti] = Vector{T}(view(res.mu, :, nt_g))
            Sigs[ti] = res.Sigma[nt_g]
        else
            idx = clamp(searchsortedlast(sgrid, sv), 1, nt_g - 1)
            t_lo = sgrid[idx]; mu_lo = Vector{T}(view(res.mu, :, idx)); S_lo = res.Sigma[idx]
            t_hi = sgrid[idx + 1]; mu_hi = Vector{T}(view(res.mu, :, idx + 1)); S_hi = res.Sigma[idx + 1]
            if pulse_data !== nothing && !isempty(pulse_data.times)
                for (pi, tp) in enumerate(pulse_data.times)
                    if tp > t_lo + 1e-12 && tp < t_hi - 1e-12
                        if tp < sv
                            t_lo = tp; mu_lo = pulse_data.mu_post[pi]; S_lo = pulse_data.Sigma_post[pi]
                        else
                            t_hi = tp; mu_hi = pulse_data.mu_pre[pi]; S_hi = pulse_data.Sigma_pre[pi]
                            break
                        end
                    elseif abs(tp - t_lo) <= 1e-12
                        mu_lo = pulse_data.mu_post[pi]; S_lo = pulse_data.Sigma_post[pi]
                    elseif abs(tp - t_hi) <= 1e-12
                        mu_hi = pulse_data.mu_pre[pi]; S_hi = pulse_data.Sigma_pre[pi]
                    end
                end
            end
            w = (sv - t_lo) / max(t_hi - t_lo, 1e-15)
            mus[ti] = (1.0 - w) .* mu_lo .+ w .* mu_hi
            Sigs[ti] = (1.0 - w) .* S_lo .+ w .* S_hi
        end
    end

    # Precompute adjacent step propagators Φ(s_{a+1}, s_a) and enforce Markov innovation PSD
    # (Σ_{a+1} - Φ_a Σ_a Φ_a' ⪰ 0) whenever marginal covariances are PSD on the active subspace.
    # Exclude inert `descendants_sq` (Q_i) states from the PSD check when Q_i is not queried,
    # since Q_i never enters non-Q drifts (J[non_Q, Q] == 0) and Q_i diagonal variances are approximate.
    q_r = haskey(res.layout.groups, :descendants_sq) ? res.layout.groups[:descendants_sq] : (1:0)
    exclude_q = !isempty(q_r) && all(iszero, view(P, :, q_r))
    keep_idx = exclude_q ? [i for i in 1:d if !(i in q_r)] : collect(1:d)
    all_marg_psd = all(S -> minimum(eigvals(Symmetric(Float64.(_primal_val.(view(S, keep_idx, keep_idx)))))) >= -1e-9, Sigs)
    step_phis = Vector{Matrix{T}}(undef, max(0, nt_q - 1))
    for a in 1:(nt_q - 1)
        Phi_a = _propagate_phi(res.J, sgrid, s_vec[a], s_vec[a + 1]; pulse_data = pulse_data)
        if all_marg_psd
            S_next = Float64.(_primal_val.(view(Sigs[a + 1], keep_idx, keep_idx)))
            S_next .= 0.5 .* (S_next .+ S_next')
            Phi_p = Float64.(_primal_val.(view(Phi_a, keep_idx, keep_idx)))
            S_cur = Float64.(_primal_val.(view(Sigs[a], keep_idx, keep_idx)))
            S_cur .= 0.5 .* (S_cur .+ S_cur')
            M_prop = Phi_p * S_cur * Phi_p'
            M_prop .= 0.5 .* (M_prop .+ M_prop')
            if minimum(eigvals(Symmetric(S_next .- M_prop))) < -1e-11
                lo_α, hi_α = 0.0, 1.0
                for _ in 1:40
                    mid_α = 0.5 * (lo_α + hi_α)
                    if minimum(eigvals(Symmetric(S_next .- (mid_α * mid_α) .* M_prop))) >= 0.0
                        lo_α = mid_α
                    else
                        hi_α = mid_α
                    end
                end
                Phi_a = T(lo_α) .* Phi_a
            end
        end
        step_phis[a] = Phi_a
    end

    joint_mu = Vector{T}(undef, nt_q * q)
    joint_cov = zeros(T, nt_q * q, nt_q * q)
    joint_names = String[]
    for a in 1:nt_q
        ra = ((a - 1) * q + 1):(a * q)
        joint_mu[ra] .= P * mus[a]
        Caa = P * Sigs[a] * P'
        joint_cov[ra, ra] .= T(0.5) .* (Caa .+ Caa')
        for nm in base_labels
            push!(joint_names, "$(nm)@s=$(round(s_vec[a], digits=3))")
        end
        Phi_ab = Matrix{T}(I, d, d)
        for b in (a + 1):nt_q
            Phi_ab = step_phis[b - 1] * Phi_ab
            rb = ((b - 1) * q + 1):(b * q)
            C_ba = P * (Phi_ab * Sigs[a]) * P'
            joint_cov[rb, ra] .= C_ba
            joint_cov[ra, rb] .= C_ba'
        end
    end
    joint_sd = [_mc_safe_sd(joint_cov[i, i], joint_mu[i]) for i in 1:(nt_q * q)]
    return (s_times = s_vec, names = joint_names, mean = joint_mu, cov = joint_cov, sd = joint_sd)
end

"""
    multi_time_mahalanobis(obs, res, vars, s_times; ridge=1e-8) -> NamedTuple

Joint multi-time Mahalanobis goodness-of-fit test comparing observed trajectory summary
vector `obs` (ordered matching `multi_time_moments(res, vars, s_times).names`) against
the structured coalescent moment-closure distribution.

Returns `(stat, df, pvalue, z_scores, mean, cov, names)` where `pvalue = ccdf(Chisq(df), stat)`.
"""
function multi_time_mahalanobis(obs::AbstractVector{<:Real}, res, vars,
                                s_times::AbstractVector{<:Real}; ridge::Real = 1e-8)
    mt = multi_time_moments(res, vars, s_times)
    p = length(mt.mean)
    length(obs) == p || throw(DimensionMismatch("length(obs)=$(length(obs)) != expected $(p)"))
    T = promote_type(eltype(mt.mean), eltype(obs))
    r = T.(obs) .- T.(mt.mean)
    quad, _, ok = _generic_cholesky_quad_logdet(r, Matrix{T}(mt.cov), Float64(ridge))
    stat = ok ? quad : T(NaN)
    pval = (ok && isfinite(_primal_val(stat))) ? ccdf(Chisq(p), max(0.0, _primal_val(stat))) : NaN
    z_scores = [isnan(_primal_val(mt.sd[i])) ? T(NaN) : (_primal_val(mt.sd[i]) > 0.0 ? r[i] / mt.sd[i] : zero(T)) for i in 1:p]
    return (
        stat = stat,
        df = p,
        pvalue = pval,
        cholesky_ok = ok,
        z_scores = z_scores,
        mean = mt.mean,
        cov = mt.cov,
        names = mt.names,
    )
end

"""
    gaussian_synthetic_loglik(obs, res, vars; s=nothing, ridge=1e-8)

`ForwardDiff`-compatible Gaussian Synthetic Log-Likelihood (Price et al. 2018) evaluated
from a [`solve_structured_moments`](@ref) result `res` for observable subset `vars` at
either a single backward time (`s = nothing` for terminal time, or `s::Real`) or a
multi-time trajectory (`s::AbstractVector{<:Real}`, requiring `save_jacobians = true`).
"""
function gaussian_synthetic_loglik(obs::AbstractVector{<:Real}, res, vars;
                                   s = nothing, ridge::Real = 1e-8)
    mom = s isa AbstractVector ? multi_time_moments(res, vars, s) : marginal(res, vars; s = s)
    p = length(mom.mean)
    length(obs) == p || throw(DimensionMismatch("length(obs)=$(length(obs)) != expected $(p)"))
    T = promote_type(eltype(mom.mean), eltype(obs))
    r = T.(obs) .- T.(mom.mean)
    quad, logdet_c, ok = _generic_cholesky_quad_logdet(r, Matrix{T}(mom.cov), Float64(ridge))
    ok || return T(-Inf)
    return T(-0.5) * (T(p) * log(T(2π)) + logdet_c + quad)
end

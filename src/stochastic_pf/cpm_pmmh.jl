"""
    cpm_pmmh.jl

Correlated Pseudo-Marginal Metropolis-Hastings (CPM-PMMH; Deligiannidis, Doucet
& Pitt 2018) on top of the Catalyst Marginal-Lineage Guided Particle Filter,
using:
- Persistent pre-allocated `RBParticleFilterWorkspace` (zero per-iteration ODE
  or matrix allocations),
- Double-buffered in-place `PFNoise` (`propose_correlated_noise!` with pointer
  swap on accept),
- `StochasticPhyloLogLik` callable wrapper (`(θ_log) -> Float64`) compatible with
  `Optim.jl`, `Turing.jl` (`@addlogprob!`), and custom MCMC / SMC samplers.

Setting `ρ = 0.0` recovers standard uncorrelated PMMH (Andrieu, Doucet &
Holenstein 2010).
"""

"""
    PMMHResult

Posterior sample chain and mixing diagnostics returned by `run_cpm_pmmh`:
natural-scale `chain`, unconstrained `log_chain`, `loglik_trace`, `logpost_trace`,
acceptance rate, Geyer IPS `iat`, `ess`, and `ess_per_sec`.
"""
struct PMMHResult
    chain::Matrix{Float64}
    log_chain::Matrix{Float64}
    loglik_trace::Vector{Float64}
    logpost_trace::Vector{Float64}
    accepted::BitVector
    accept_rate::Float64
    iat::Vector{Float64}
    ess::Vector{Float64}
    ess_per_sec::Vector{Float64}
    runtime_sec::Float64
    param_names::Vector{Symbol}
    ρ::Float64
    Np::Int
    da_stage2_evals::Int
    n_stage1_accepts::Int
    stage1_accept_rate::Float64
    stage2_accept_rate::Float64
    pf_evals_saved::Float64
end

function PMMHResult(chain, log_chain, loglik_trace, logpost_trace, accepted,
                    accept_rate, iat, ess, ess_per_sec, runtime_sec, param_names, ρ, Np)
    n_it = size(chain, 1)
    return PMMHResult(chain, log_chain, loglik_trace, logpost_trace, accepted,
                      accept_rate, iat, ess, ess_per_sec, runtime_sec, param_names, ρ, Np,
                      n_it, n_it, 1.0, accept_rate, 0.0)
end

function PMMHResult(chain, log_chain, loglik_trace, logpost_trace, accepted,
                    accept_rate, iat, ess, ess_per_sec, runtime_sec, param_names, ρ, Np,
                    da_stage2_evals::Int)
    n_it = max(1, size(chain, 1))
    s1_rate = da_stage2_evals / n_it
    s2_rate = s1_rate > 0.0 ? min(1.0, accept_rate / s1_rate) : 0.0
    saved = 1.0 - s1_rate
    return PMMHResult(chain, log_chain, loglik_trace, logpost_trace, accepted,
                      accept_rate, iat, ess, ess_per_sec, runtime_sec, param_names, ρ, Np,
                      da_stage2_evals, da_stage2_evals, s1_rate, s2_rate, saved)
end

# Zero-allocation multivariate Student-t proposal helpers (in unconstrained log-parameter space)
@inline function _mvt_log_norm(L::LowerTriangular{Float64, Matrix{Float64}}, df::Float64)::Float64
    d = size(L, 1)
    log_det_L = 0.0
    @inbounds for j in 1:d
        log_det_L += log(L[j, j])
    end
    return Distributions.loggamma(0.5 * (df + d)) - Distributions.loggamma(0.5 * df) -
           0.5 * d * log(df * Float64(π)) - log_det_L
end

@inline function _sample_mvt!(
    out::Vector{Float64},
    μ::Vector{Float64},
    L::LowerTriangular{Float64, Matrix{Float64}},
    df::Float64,
    z_buf::Vector{Float64},
    step_buf::Vector{Float64},
    rng::AbstractRNG,
)
    randn!(rng, z_buf)
    w = rand(rng, Chisq(df))
    scale = sqrt(df / w)
    mul!(step_buf, L, z_buf)
    @inbounds for j in eachindex(out)
        out[j] = μ[j] + scale * step_buf[j]
    end
    return out
end

@inline function _logpdf_mvt(
    x::Vector{Float64},
    μ::Vector{Float64},
    L::LowerTriangular{Float64, Matrix{Float64}},
    df::Float64,
    log_norm::Float64,
    diff_buf::Vector{Float64},
)::Float64
    d = length(x)
    @inbounds for j in 1:d
        diff_buf[j] = x[j] - μ[j]
    end
    ldiv!(L, diff_buf)
    q = dot(diff_buf, diff_buf)
    return log_norm - 0.5 * (df + d) * log1p(q / df)
end

"""
    StochasticPhyloLogLik

Reusable, pre-allocated log-likelihood callable for forward-in-time stochastic
epidemic phylodynamics (`(logθ::AbstractVector) -> Float64`). Accepts either an
`MGPTree` or a native `Phylodynamics.PhyloTree`, and plugs cleanly into
`Optim.jl`, `Turing.jl` (`@addlogprob!`), or custom pseudo-marginal samplers.
"""
mutable struct StochasticPhyloLogLik{RNG<:AbstractRNG}
    model::StochasticPhyloModel
    tree::MGPTree
    u0::Vector{Float64}
    u0_buf::Vector{Float64}
    u0_idx::Vector{Int}
    susceptible_idx::Int
    total_u0::Float64
    infer_t0::Bool
    t0_ref::Float64
    base_pvec::Vector{Float64}
    infer_idx::Vector{Int}
    skyline_infer_idx::Vector{Tuple{Int, Int}}  # (param_idx, epoch_idx)
    pvec_buf::Vector{Float64}
    skyline::Union{Nothing, SkylineSchedule}
    skyline_buf::Union{Nothing, SkylineSchedule}
    rho_pulses::Union{Nothing, Vector{RhoSamplePulse}}
    case_data::Union{Nothing, CaseCountData}
    workspace::RBParticleFilterWorkspace
    noise::Union{Nothing, PFNoise}
    Np::Int
    mode::Symbol
    hybrid_threshold::Float64
    twist_strength::Float64
    dt_max::Float64
    n_cle_substeps::Int
    resample_threshold::Float64
    resample_events::Union{Nothing, BitVector}
    sort_resample::Bool
    sort_mode::Symbol
    sort_scale::Symbol
    parallel::Bool
    use_mascot_bridge::Bool
    mascot_bridge_mode::Symbol
    mascot_bridge_strength::Float64
    mascot_use_lineage_twist::Bool
    mascot_use_dem_twist::Bool
    rng::RNG
end

function StochasticPhyloLogLik(
    model::StochasticPhyloModel,
    tree::MGPTree,
    u0,
    fixed_params::NamedTuple,
    infer_params::Vector{Symbol};
    skyline_infer_params::Vector{Pair{Symbol, Int}}=Pair{Symbol, Int}[],
    u0_params::Vector{Symbol}=Symbol[],
    susceptible_species::Union{Nothing, Symbol}=nothing,
    infer_t0::Bool=false,
    t0_ref::Union{Nothing, Real}=nothing,
    skyline::Union{Nothing, SkylineSchedule}=nothing,
    rho_pulses::Union{Nothing, Vector{RhoSamplePulse}}=nothing,
    case_data::Union{Nothing, CaseCountData}=nothing,
    Np::Int=64,
    mode::Symbol=:hybrid,
    hybrid_threshold::Float64=25.0,
    twist_strength::Float64=0.0,
    dt_max::Float64=0.1,
    n_cle_substeps::Int=0,
    resample_threshold::Float64=0.5,
    resample_events::Union{Nothing, BitVector}=nothing,
    sort_resample::Bool=false,
    sort_mode::Symbol=:hilbert,
    sort_scale::Symbol=:minmax,
    parallel::Bool=false,
    use_crn::Bool=false,
    use_sc_bridge::Bool=false,
    sc_bridge_mode::Symbol=:riccati,
    sc_bridge_strength::Float64=0.6,
    sc_use_lineage_twist::Bool=true,
    sc_use_dem_twist::Bool=true,
    use_mascot_bridge::Bool=false,
    mascot_bridge_mode::Symbol=sc_bridge_mode,
    mascot_bridge_strength::Float64=sc_bridge_strength,
    mascot_use_lineage_twist::Bool=sc_use_lineage_twist,
    mascot_use_dem_twist::Bool=sc_use_dem_twist,
    rng::AbstractRNG=Random.default_rng(),
)
    u0_f = u0 isa AbstractVector ? Float64.(u0) : pack_state(model, u0)
    sp_map = Dict{Symbol, Int}(nm => i for (i, nm) in enumerate(model.species_names))
    u0_idx = [haskey(sp_map, s) ? sp_map[s] : throw(ArgumentError("u0_param :$s not in model.species_names")) for s in u0_params]
    susc_idx = if isnothing(susceptible_species)
        0
    else
        haskey(sp_map, susceptible_species) || throw(ArgumentError("susceptible_species :$susceptible_species not in model.species_names"))
        sp_map[susceptible_species]
    end
    total_u0 = sum(u0_f)

    # Compute earliest non-root event on the ORIGINAL tree (before epoch injection) so
    # injected skyline/case boundaries do not silently truncate t0 support, AND enforce
    # t0_ref <= case_data.t_edges[1] when infer_t0=true so the observed dataset stays fixed!
    earliest_nonroot = tree.tf
    for ev in tree.events
        if ev.type != MGP_ROOT && ev.tbeg < earliest_nonroot
            earliest_nonroot = ev.tbeg
        end
    end
    max_t0_allowed = earliest_nonroot
    if !isnothing(skyline) && !isempty(skyline.change_times)
        max_t0_allowed = min(max_t0_allowed, minimum(skyline.change_times))
    end
    if !isnothing(case_data)
        max_t0_allowed = min(max_t0_allowed, case_data.t_edges[1])
    end
    if !isnothing(rho_pulses) && !isempty(rho_pulses)
        max_t0_allowed = min(max_t0_allowed, minimum(rp.time for rp in rho_pulses))
    end
    t0_ref_val = isnothing(t0_ref) ? max_t0_allowed : Float64(t0_ref)
    if infer_t0 && t0_ref_val > max_t0_allowed + 1e-12
        throw(ArgumentError("t0_ref ($t0_ref_val) cannot exceed earliest observation/epoch/event time ($max_t0_allowed) when infer_t0=true"))
    end

    extra_times = _collect_extra_epoch_times(skyline, rho_pulses, case_data)
    if infer_t0 && !isnothing(resample_events) && !isempty(extra_times)
        throw(ArgumentError("Fixed `resample_events` cannot be combined with `infer_t0 = true` and epoch-injecting extensions (skyline/rho_pulses/case_data)"))
    end
    tree_eff = isempty(extra_times) ? tree : inject_epoch_events(tree, extra_times)

    base_pv = pack_params(model, fixed_params)
    p_map = Dict{Symbol, Int}(nm => i for (i, nm) in enumerate(model.param_names))
    infer_idx = [p_map[s] for s in infer_params]

    sk_infer_idx = Tuple{Int, Int}[]
    if !isempty(skyline_infer_params)
        isnothing(skyline) && throw(ArgumentError("`skyline_infer_params` requires `skyline` to be provided"))
        n_ep = length(skyline.epoch_params)
        for (psym, ep_i) in skyline_infer_params
            haskey(p_map, psym) || throw(ArgumentError("skyline_infer_param :$psym not in model.param_names"))
            !(psym in infer_params) || throw(ArgumentError("Parameter :$psym cannot appear in both `infer_params` and `skyline_infer_params`"))
            1 <= ep_i <= n_ep || throw(ArgumentError("skyline epoch index $ep_i out of range 1:$n_ep"))
            push!(sk_infer_idx, (p_map[psym], ep_i))
        end
    end
    if !isnothing(skyline) && !isempty(infer_idx)
        n_ep = length(skyline.epoch_params)
        for (j, pidx) in enumerate(infer_idx)
            v1 = skyline.epoch_params[1][pidx]
            if any(ei -> !isapprox(skyline.epoch_params[ei][pidx], v1; rtol=1e-12, atol=1e-12), 2:n_ep)
                throw(ArgumentError("Parameter :$(infer_params[j]) varies across skyline epochs; use `skyline_infer_params` (e.g. `[:$(infer_params[j]) => 1, :$(infer_params[j]) => 2]`) to infer epoch-specific values without overwriting all epochs."))
            end
        end
    end

    sk_buf = isnothing(skyline) ? nothing : SkylineSchedule(copy(skyline.change_times), [copy(ep) for ep in skyline.epoch_params])
    # Store original un-injected tree when infer_t0=true so shift_tree_t0 never hits an injected epoch
    # before the first real event and epoch injection stays invariant across all new_t0 < t0_ref.
    tree_stored = infer_t0 ? tree : tree_eff
    extra_ev_cap = infer_t0 ? count(t -> t <= tree.t0 + 1e-10, unique(extra_times)) + length(unique(extra_times)) : 0
    ws = RBParticleFilterWorkspace(model, tree_eff, Np; extra_ev_cap=extra_ev_cap)
    # Size CRN noise substeps accurately for both fixed n_cle_substeps > 0 and adaptive dt_max (n_cle_substeps == 0)
    n_sub_noise = if n_cle_substeps > 0
        n_cle_substeps
    elseif isempty(tree_eff.events)
        1
    else
        max_sub = 1
        for ev in tree_eff.events
            dt_ev = ev.tend - ev.tbeg
            if dt_ev > 0.0
                ns = max(1, ceil(Int, dt_ev / dt_max))
                ns > max_sub && (max_sub = ns)
            end
        end
        infer_t0 ? max(max_sub, ceil(Int, max(1.0, tree_eff.tf - tree_eff.t0) / dt_max) * 4) : max_sub
    end
    has_ψ = any(k -> model.ψ_param_idx[k] > 0 && (base_pv[model.ψ_param_idx[k]] > 0.0 || model.ψ_param_idx[k] in infer_idx), 1:model.n_demes)
    has_χ = any(k -> model.χ_param_idx[k] > 0 && (base_pv[model.χ_param_idx[k]] > 0.0 || model.χ_param_idx[k] in infer_idx), 1:model.n_demes)
    need_br = (model.n_demes > 1) || (has_ψ && has_χ)
    nz = use_crn ? PFNoise(Np, length(tree_eff.events) + extra_ev_cap, length(model.reactions), n_sub_noise;
                           need_branch=need_br, rng=rng) : nothing
    return StochasticPhyloLogLik(
        model, tree_stored, u0_f, copy(u0_f), u0_idx, susc_idx, total_u0,
        infer_t0, t0_ref_val,
        base_pv, infer_idx, sk_infer_idx, copy(base_pv),
        skyline, sk_buf, rho_pulses, case_data,
        ws, nz, Np, mode, hybrid_threshold, twist_strength, dt_max,
        n_cle_substeps, resample_threshold, resample_events, sort_resample, sort_mode, sort_scale, parallel,
        (use_sc_bridge || use_mascot_bridge), mascot_bridge_mode, mascot_bridge_strength, mascot_use_lineage_twist, mascot_use_dem_twist, rng,
    )
end

function StochasticPhyloLogLik(
    model::StochasticPhyloModel,
    tree::PhyloTree,
    u0,
    fixed_params::NamedTuple,
    infer_params::Vector{Symbol};
    t0::Real=0.0,
    tf::Union{Nothing, Real}=nothing,
    kwargs...,
)
    return StochasticPhyloLogLik(model, mgp_tree(tree; t0=t0, tf=tf), u0, fixed_params, infer_params; kwargs...)
end

function (obj::StochasticPhyloLogLik)(θ_log::AbstractVector{<:Real}; noise::Union{Nothing, PFNoise}=obj.noise)::Float64
    n_p = length(obj.infer_idx)
    n_sk = length(obj.skyline_infer_idx)
    n_u = length(obj.u0_idx)
    expected_d = n_p + n_sk + n_u + (obj.infer_t0 ? 1 : 0)
    length(θ_log) == expected_d ||
        throw(DimensionMismatch("Expected θ_log of length $expected_d, got $(length(θ_log))"))

    copyto!(obj.pvec_buf, obj.base_pvec)
    @inbounds for j in 1:n_p
        obj.pvec_buf[obj.infer_idx[j]] = exp(Float64(θ_log[j]))
    end

    sk_use = obj.skyline_buf
    if !isnothing(obj.skyline) && !isnothing(sk_use)
        for ei in eachindex(obj.skyline.epoch_params)
            copyto!(sk_use.epoch_params[ei], obj.skyline.epoch_params[ei])
            @inbounds for j in 1:n_p
                sk_use.epoch_params[ei][obj.infer_idx[j]] = obj.pvec_buf[obj.infer_idx[j]]
            end
        end
        @inbounds for j in 1:n_sk
            pidx, ei = obj.skyline_infer_idx[j]
            sk_use.epoch_params[ei][pidx] = exp(Float64(θ_log[n_p + j]))
        end
    end

    copyto!(obj.u0_buf, obj.u0)
    if n_u > 0
        @inbounds for j in 1:n_u
            obj.u0_buf[obj.u0_idx[j]] = exp(Float64(θ_log[n_p + n_sk + j]))
        end
        need_int_u0 = (obj.mode === :exact_jump) ||
            (obj.mode === :hybrid && any(k -> obj.u0_buf[obj.model.infected_idx[k]] < obj.hybrid_threshold, 1:obj.model.n_demes))
        if need_int_u0
            @inbounds for j in 1:n_u
                idx = obj.u0_idx[j]
                obj.u0_buf[idx] = max(1.0, round(obj.u0_buf[idx]))
            end
        end
        if obj.susceptible_idx > 0
            s_other = 0.0
            @inbounds for si in eachindex(obj.u0_buf)
                si == obj.susceptible_idx && continue
                s_other += obj.u0_buf[si]
            end
            s_rem = obj.total_u0 - s_other
            s_rem >= 0.0 || return -Inf
            obj.u0_buf[obj.susceptible_idx] = need_int_u0 ? round(s_rem) : s_rem
        end
    end

    tree_use = if obj.infer_t0
        dt0 = exp(Float64(θ_log[end]))
        new_t0 = obj.t0_ref - dt0
        isfinite(new_t0) || return -Inf
        if !isnothing(obj.skyline) && !isempty(obj.skyline.change_times) && new_t0 > minimum(obj.skyline.change_times) + 1e-12
            return -Inf
        end
        if !isnothing(obj.case_data) && new_t0 > obj.case_data.t_edges[1] + 1e-12
            return -Inf
        end
        if !isnothing(obj.rho_pulses) && !isempty(obj.rho_pulses) && any(rp -> new_t0 > rp.time + 1e-12, obj.rho_pulses)
            return -Inf
        end
        t_sh = shift_tree_t0(obj.tree, new_t0)
        t_sh
    else
        obj.tree
    end

    mg_use = nothing
    tree_run = tree_use
    tree_prep = !obj.infer_t0
    if obj.use_mascot_bridge
        if !tree_prep
            extra_t = _collect_extra_epoch_times(sk_use, obj.rho_pulses, obj.case_data)
            tree_run = isempty(extra_t) ? tree_use : inject_epoch_events(tree_use, extra_t)
            tree_prep = true
        end
        mg_use = build_mascot_bridge_guide(
            obj.model, tree_run, obj.u0_buf, obj.pvec_buf;
            skyline=sk_use,
            bridge_mode=obj.mascot_bridge_mode,
            bridge_strength=obj.mascot_bridge_strength,
            use_lineage_twist=obj.mascot_use_lineage_twist,
            use_dem_twist=obj.mascot_use_dem_twist,
        )
    end

    res = run_rb_pf(
        obj.model, tree_run, obj.u0_buf, obj.pvec_buf;
        Np=obj.Np, mode=obj.mode, hybrid_threshold=obj.hybrid_threshold,
        twist_strength=obj.twist_strength, dt_max=obj.dt_max,
        n_cle_substeps=obj.n_cle_substeps,
        resample_threshold=obj.resample_threshold,
        resample_events=obj.resample_events,
        sort_resample=obj.sort_resample,
        sort_mode=obj.sort_mode,
        sort_scale=obj.sort_scale,
        parallel=obj.parallel,
        record_ess=false,
        skyline=sk_use,
        rho_pulses=obj.rho_pulses,
        case_data=obj.case_data,
        _tree_prepared=tree_prep,
        allow_extra_substeps=obj.infer_t0,
        noise=noise,
        workspace=obj.workspace,
        mascot_guide=mg_use,
        rng=obj.rng,
    )
    return res.loglik
end

"""
    integrated_autocorrelation_time(x::AbstractVector{Float64}; max_lag=nothing) -> Float64

Geyer's initial monotone positive sequence (IMPS; Geyer 1992; Vehtari et al. 2021)
estimator for Integrated Autocorrelation Time, computing lag autocorrelations lazily
in pairs and stopping immediately at the first non-positive pair.
"""
function integrated_autocorrelation_time(x::AbstractVector{Float64}; max_lag::Union{Nothing, Int}=nothing)::Float64
    n = length(x)
    n < 10 && return Float64(n)
    μ = mean(x)
    xc = x .- μ
    v = dot(xc, xc) / n
    v <= 1e-18 && return Float64(n)
    inv_nv = 1.0 / (n * v)

    @inline function _lag_acf(k::Int)::Float64
        k == 0 && return 1.0
        s = 0.0
        @inbounds @simd for i in 1:(n - k)
            s += xc[i] * xc[i + k]
        end
        return s * inv_nv
    end

    K = isnothing(max_lag) ? div(n, 2) : min(max_lag, div(n, 2))
    tau = -1.0
    prev_pair = Inf
    m = 0
    while 2 * m + 1 <= K
        pair_sum = _lag_acf(2 * m) + _lag_acf(2 * m + 1)
        pair_sum <= 0.0 && break
        if pair_sum > prev_pair
            pair_sum = prev_pair
        else
            prev_pair = pair_sum
        end
        tau += 2.0 * pair_sum
        m += 1
    end
    return max(1.0, tau)
end

function _raw_split_rhat(mat::AbstractMatrix{Float64})::Float64
    half, m_split = size(mat)
    half >= 4 || return NaN
    chain_means = [mean(@view mat[:, j]) for j in 1:m_split]
    chain_vars  = [var(@view mat[:, j]) for j in 1:m_split]
    W = mean(chain_vars)
    W <= 1e-18 && return 1.0
    B = half * var(chain_means)
    var_plus = ((half - 1.0) / half) * W + (1.0 / half) * B
    return sqrt(max(1.0, var_plus / W))
end

function _rank_normalize_matrix(mat::AbstractMatrix{Float64})::Matrix{Float64}
    S = length(mat)
    flat = vec(mat)
    ord = sortperm(flat)
    ranks = Vector{Float64}(undef, S)
    i = 1
    while i <= S
        j = i
        while j < S && flat[ord[j + 1]] == flat[ord[i]]
            j += 1
        end
        avg_r = 0.5 * (i + j)
        for k in i:j
            ranks[ord[k]] = avg_r
        end
        i = j + 1
    end
    z = [quantile(Normal(), (ranks[k] - 0.375) / (S + 0.25)) for k in 1:S]
    return reshape(z, size(mat))
end

"""
    split_rhat(chains::AbstractMatrix{Float64}) -> Float64

Rank-normalized split-chain potential scale reduction factor `R̂` (Vehtari et al. 2021),
returning `max(bulk_rank_rhat, folded_rank_rhat)` for a matrix `chains` of size
`(n_draws, n_chains)`.
"""
function split_rhat(chains::AbstractMatrix{Float64})::Float64
    n_draws, n_ch = size(chains)
    half = div(n_draws, 2)
    half >= 4 || return NaN
    m_split = 2 * n_ch
    split_mat = Matrix{Float64}(undef, half, m_split)
    for c in 1:n_ch
        split_mat[:, 2c - 1] = @view chains[1:half, c]
        split_mat[:, 2c]     = @view chains[(half + 1):(2 * half), c]
    end
    r_bulk = _raw_split_rhat(_rank_normalize_matrix(split_mat))
    med = median(split_mat)
    folded = abs.(split_mat .- med)
    r_tail = _raw_split_rhat(_rank_normalize_matrix(folded))
    return max(r_bulk, r_tail)
end

"""
    run_cpm_pmmh(model, tree, u0, fixed_params, infer_params, init_vals, log_prior_fn;
                 n_iter=400, burnin=100, Np=64, ρ=0.95, proposal_sd=0.08,
                 proposal_cov=nothing, mode=:cle, n_cle_substeps=4,
                 twist_strength=0.0, resample_threshold=0.5,
                 rng=Random.default_rng()) -> PMMHResult

Run Correlated Pseudo-Marginal Metropolis-Hastings (or standard PMMH when `ρ = 0.0`)
in unconstrained log-parameter space (exact log-Jacobian `sum(θ_log)` included),
using a pre-allocated `RBParticleFilterWorkspace` and double-buffered in-place `PFNoise`.
Accepts either an `MGPTree` or a native `Phylodynamics.PhyloTree`.
"""
function run_cpm_pmmh(
    model::StochasticPhyloModel,
    tree::MGPTree,
    u0,
    fixed_params::NamedTuple,
    infer_params::Vector{Symbol},
    init_vals::Vector{Float64},
    log_prior_fn::Function;
    skyline_infer_params::Vector{Pair{Symbol, Int}}=Pair{Symbol, Int}[],
    u0_params::Vector{Symbol}=Symbol[],
    susceptible_species::Union{Nothing, Symbol}=nothing,
    infer_t0::Bool=false,
    t0_ref::Union{Nothing, Real}=nothing,
    skyline::Union{Nothing, SkylineSchedule}=nothing,
    rho_pulses::Union{Nothing, Vector{RhoSamplePulse}}=nothing,
    case_data::Union{Nothing, CaseCountData}=nothing,
    n_iter::Int=400,
    burnin::Int=100,
    Np::Int=64,
    ρ::Float64=0.95,
    proposal_sd::Union{Float64, Vector{Float64}}=0.08,
    proposal_cov::Union{Nothing, Matrix{Float64}}=nothing,
    mode::Symbol=:cle,
    hybrid_threshold::Float64=25.0,
    n_cle_substeps::Int=4,
    dt_max::Float64=0.1,
    twist_strength::Float64=0.0,
    resample_threshold::Float64=0.5,
    resample_events::Union{Nothing, BitVector}=nothing,
    sort_resample::Union{Nothing, Bool}=nothing,
    sort_mode::Symbol=:hilbert,
    sort_scale::Symbol=:minmax,
    parallel::Bool=false,
    use_sc_bridge::Bool=false,
    sc_bridge_mode::Symbol=:riccati,
    sc_bridge_strength::Float64=0.6,
    sc_use_lineage_twist::Bool=true,
    sc_use_dem_twist::Bool=true,
    use_mascot_bridge::Bool=false,
    mascot_bridge_mode::Symbol=sc_bridge_mode,
    mascot_bridge_strength::Float64=sc_bridge_strength,
    mascot_use_lineage_twist::Bool=sc_use_lineage_twist,
    mascot_use_dem_twist::Bool=sc_use_dem_twist,
    da_loglik::Union{Nothing, Function}=nothing,
    da_temper::Float64=1.0,
    indep_prop_mean::Union{Nothing, AbstractVector{<:Real}}=nothing,
    indep_prop_cov::Union{Nothing, AbstractMatrix{<:Real}}=nothing,
    indep_prop_df::Float64=5.0,
    indep_prop_prob::Float64=0.0,
    adapt_cov::Bool=false,
    adapt_scale::Float64=2.0,
    rng::AbstractRNG=Random.default_rng(),
)
    t_start = time_ns()
    da_temper > 0.0 && isfinite(da_temper) ||
        throw(ArgumentError("da_temper must be finite and positive, got $da_temper"))
    0.0 <= indep_prop_prob <= 1.0 ||
        throw(ArgumentError("indep_prop_prob must be in [0.0, 1.0], got $indep_prop_prob"))
    indep_prop_df > 0.0 && isfinite(indep_prop_df) ||
        throw(ArgumentError("indep_prop_df must be finite and positive, got $indep_prop_df"))

    all_param_names = copy(infer_params)
    for (psym, ep_i) in skyline_infer_params
        push!(all_param_names, Symbol(string(psym) * "_ep" * string(ep_i)))
    end
    for sp in u0_params
        push!(all_param_names, Symbol(string(sp) * "_0"))
    end
    if infer_t0
        push!(all_param_names, :dt0)
    end
    d = length(all_param_names)
    length(init_vals) == d ||
        throw(DimensionMismatch("length(init_vals)=$(length(init_vals)) != total inferred parameters $d ($all_param_names)"))

    L_prop = if !isnothing(proposal_cov)
        Matrix{Float64}(cholesky(Symmetric(proposal_cov)).L)
    elseif proposal_sd isa Float64
        Matrix{Float64}(Diagonal(fill(proposal_sd, d)))
    else
        Matrix{Float64}(Diagonal(proposal_sd))
    end

    use_indep = (indep_prop_prob > 0.0)
    indep_μ = Vector{Float64}(undef, d)
    L_indep = LowerTriangular(Matrix{Float64}(I, d, d))
    indep_log_norm = 0.0
    if use_indep
        (!isnothing(indep_prop_mean) && !isnothing(indep_prop_cov)) ||
            throw(ArgumentError("indep_prop_mean and indep_prop_cov must be provided when indep_prop_prob > 0"))
        length(indep_prop_mean) == d ||
            throw(DimensionMismatch("length(indep_prop_mean)=$(length(indep_prop_mean)) != $d"))
        size(indep_prop_cov) == (d, d) ||
            throw(DimensionMismatch("size(indep_prop_cov)=$(size(indep_prop_cov)) != ($d, $d)"))
        indep_μ .= Float64.(indep_prop_mean)
        L_indep = LowerTriangular(Matrix{Float64}(cholesky(Symmetric(Float64.(indep_prop_cov))).L))
        indep_log_norm = _mvt_log_norm(L_indep, indep_prop_df)
    end

    use_crn = (ρ > 0.0)
    do_sort = isnothing(sort_resample) ? use_crn : sort_resample
    # Use IDENTICAL n_cle_substeps regardless of ρ so Standard PMMH (ρ=0) and
    # CPM-PMMH (ρ>0) target the exact same discretized posterior!
    ll_obj = StochasticPhyloLogLik(
        model, tree, u0, fixed_params, infer_params;
        skyline_infer_params=skyline_infer_params,
        u0_params=u0_params,
        susceptible_species=susceptible_species,
        infer_t0=infer_t0,
        t0_ref=t0_ref,
        skyline=skyline,
        rho_pulses=rho_pulses,
        case_data=case_data,
        Np=Np, mode=mode, hybrid_threshold=hybrid_threshold,
        twist_strength=twist_strength, dt_max=dt_max,
        n_cle_substeps=n_cle_substeps,
        resample_threshold=resample_threshold,
        resample_events=resample_events,
        sort_resample=do_sort,
        sort_mode=sort_mode,
        sort_scale=sort_scale,
        parallel=parallel,
        use_crn=use_crn,
        use_sc_bridge=(use_sc_bridge || use_mascot_bridge),
        sc_bridge_mode=mascot_bridge_mode,
        sc_bridge_strength=mascot_bridge_strength,
        sc_use_lineage_twist=mascot_use_lineage_twist,
        sc_use_dem_twist=mascot_use_dem_twist,
        rng=rng,
    )

    cur_noise = ll_obj.noise
    prop_noise = use_crn ? copy(cur_noise) : nothing

    cur_θlog = log.(Float64.(init_vals))
    cur_θ = exp.(cur_θlog)
    prop_θlog = similar(cur_θlog)
    prop_θ = similar(cur_θ)

    cur_ll = ll_obj(cur_θlog; noise=cur_noise)
    cur_lp = log_prior_fn(cur_θ) + sum(cur_θlog)
    cur_lpost = cur_ll + cur_lp
    use_da = !isnothing(da_loglik)
    # Only convert numerical/domain failures to -Inf; let programming errors (MethodError, etc.) surface.
    # Callers must ensure da_loglik is finite throughout the positive-posterior support.
    _safe_da(x) = try
        v = Float64(da_loglik(x))
        isfinite(v) ? v : -Inf
    catch e
        if e isa DomainError || e isa ErrorException
            -Inf
        else
            rethrow(e)
        end
    end
    cur_da_lpost = use_da ? (da_temper * _safe_da(cur_θlog) + cur_lp) : 0.0
    if use_da && !isfinite(cur_da_lpost)
        throw(ArgumentError("Initial Delayed-Acceptance surrogate log-posterior is non-finite ($cur_da_lpost)"))
    end
    n_stage2_evals = 0

    chain = Matrix{Float64}(undef, n_iter, d)
    log_chain = Matrix{Float64}(undef, n_iter, d)
    ll_trace = Vector{Float64}(undef, n_iter)
    lp_trace = Vector{Float64}(undef, n_iter)
    accepted = falses(n_iter)
    stage1_passed = falses(n_iter)
    z_step = Vector{Float64}(undef, d)
    step_buf = Vector{Float64}(undef, d)
    mvt_diff_buf = Vector{Float64}(undef, d)
    adapt_start = max(60, div(burnin, 4))

    for it in 1:n_iter
        is_indep_step = use_indep && (indep_prop_prob >= 1.0 || rand(rng) < indep_prop_prob)
        log_q_ratio = 0.0
        if is_indep_step
            _sample_mvt!(prop_θlog, indep_μ, L_indep, indep_prop_df, z_step, step_buf, rng)
            @inbounds for j in 1:d
                prop_θ[j] = exp(prop_θlog[j])
            end
            log_q_ratio = _logpdf_mvt(cur_θlog, indep_μ, L_indep, indep_prop_df, indep_log_norm, mvt_diff_buf) -
                          _logpdf_mvt(prop_θlog, indep_μ, L_indep, indep_prop_df, indep_log_norm, mvt_diff_buf)
        else
            randn!(rng, z_step)
            mul!(step_buf, L_prop, z_step)
            @inbounds for j in 1:d
                prop_θlog[j] = cur_θlog[j] + step_buf[j]
                prop_θ[j] = exp(prop_θlog[j])
            end
        end
        prop_lp = log_prior_fn(prop_θ) + sum(prop_θlog)

        if isfinite(prop_lp)
            pass_stage1 = true
            prop_da_lpost = 0.0
            if use_da
                prop_da_ll = _safe_da(prop_θlog)
                prop_da_lpost = da_temper * prop_da_ll + prop_lp
                log_acc1 = (prop_da_lpost - cur_da_lpost) + log_q_ratio
                if !isfinite(prop_da_lpost) || (log(rand(rng)) >= log_acc1)
                    pass_stage1 = false
                end
            end

            if pass_stage1
                stage1_passed[it] = true
                n_stage2_evals += 1
                if use_crn
                    propose_correlated_noise!(prop_noise, cur_noise, ρ, rng)
                end
                prop_ll = ll_obj(prop_θlog; noise=prop_noise)
                prop_lpost = prop_ll + prop_lp

                # Exact Delayed-Acceptance Stage-2 MH log-ratio preserving exact target detailed balance
                # (Christen & Fox 2005): for ANY proposal q(θ'|θ) and tempered surrogate π̃(θ) = τ*da_ll(θ) + lp(θ),
                # log q(θ|θ') - log q(θ'|θ) cancels identically with log α₁(θ'→θ) - log α₁(θ→θ'), leaving:
                #   log α₂ = (π(θ', u') - π(θ, u)) - (π̃(θ') - π̃(θ))
                # When use_da == false, single-stage MH includes log_q_ratio directly.
                log_acc = use_da ? ((prop_lpost - cur_lpost) - (prop_da_lpost - cur_da_lpost)) :
                                   ((prop_lpost - cur_lpost) + log_q_ratio)
                if isfinite(prop_lpost) && (log(rand(rng)) < log_acc)
                    copyto!(cur_θlog, prop_θlog)
                    copyto!(cur_θ, prop_θ)
                    cur_ll = prop_ll
                    cur_lp = prop_lp
                    cur_lpost = prop_lpost
                    use_da && (cur_da_lpost = prop_da_lpost)
                    if use_crn
                        cur_noise, prop_noise = prop_noise, cur_noise
                    end
                    accepted[it] = true
                end
            end
        end

        @inbounds for j in 1:d
            chain[it, j] = cur_θ[j]
            log_chain[it, j] = cur_θlog[j]
        end
        ll_trace[it] = cur_ll
        lp_trace[it] = cur_lpost

        # Haario-style burn-in empirical covariance adaptation (STRICTLY FROZEN after it == burnin!)
        if adapt_cov && burnin >= adapt_start && it >= adapt_start && it <= burnin &&
           (it == burnin || it % 50 == 0)
            w_start = max(1, div(it, 3))
            if it - w_start + 1 >= max(30, 5 * d)
                C_emp = cov(@view log_chain[w_start:it, :])
                if all(isfinite, C_emp)
                    s_fac = (adapt_scale * adapt_scale) / d
                    C_prop = Symmetric(s_fac .* C_emp .+ 1e-6 .* Matrix{Float64}(I, d, d))
                    chol = cholesky(C_prop; check=false)
                    if issuccess(chol)
                        L_prop = Matrix{Float64}(chol.L)
                    end
                end
            end
        end
    end

    rt_sec = (time_ns() - t_start) / 1e9
    post_idx = (burnin + 1):n_iter
    n_post = length(post_idx)
    iat = [integrated_autocorrelation_time(@view chain[post_idx, j]) for j in 1:d]
    ess = [n_post / iat[j] for j in 1:d]
    ess_sec = ess ./ max(rt_sec, 1e-9)
    n_post_acc = count(@view accepted[post_idx])
    n_post_s1 = count(@view stage1_passed[post_idx])
    acc_rate = n_post > 0 ? n_post_acc / n_post : 0.0
    s1_acc_rate = n_post > 0 ? n_post_s1 / n_post : 0.0
    s2_acc_rate = n_post_s1 > 0 ? n_post_acc / n_post_s1 : 0.0
    pf_saved = n_iter > 0 ? 1.0 - n_stage2_evals / n_iter : 0.0

    return PMMHResult(
        chain, log_chain, ll_trace, lp_trace, accepted,
        acc_rate, iat, ess, ess_sec, rt_sec, all_param_names, ρ, Np,
        n_stage2_evals, n_stage2_evals, s1_acc_rate, s2_acc_rate, pf_saved,
    )
end

function run_cpm_pmmh(
    model::StochasticPhyloModel,
    tree::PhyloTree,
    u0,
    fixed_params::NamedTuple,
    infer_params::Vector{Symbol},
    init_vals::Vector{Float64},
    log_prior_fn::Function;
    t0::Real=0.0,
    tf::Union{Nothing, Real}=nothing,
    kwargs...,
)
    return run_cpm_pmmh(
        model, mgp_tree(tree; t0=t0, tf=tf), u0, fixed_params, infer_params, init_vals, log_prior_fn;
        kwargs...,
    )
end

# ForwardDiff-compatible deterministic TFGY builder directly from StochasticPhyloModel
function _model_deterministic_tfgy_ad(
    model::StochasticPhyloModel,
    u0_f::Vector{Float64},
    pvec::AbstractVector{T},
    tspan::Tuple{Float64, Float64};
    res::Int=200,
) where {T<:Real}
    n_sp = model.n_species
    m = model.n_demes
    rxns = model.reactions
    inf_idx = model.infected_idx
    χ_idx = model.χ_param_idx
    dest_idx = model.destruct_target_idx

    u0_T = T.(u0_f)
    function rhs!(du, u, p, t)
        fill!(du, zero(T))
        @inbounds for rx in rxns
            a = eval_propensity(rx, u, p, Float64(t))
            if _primal_val(a) > 0.0
                for (si, st) in rx.nz_stoich
                    du[si] += st * a
                end
            end
        end
        @inbounds for k in 1:m
            ci = χ_idx[k]
            if ci > 0 && _primal_val(p[ci]) > 0.0
                sp_i = inf_idx[k]
                uk = _primal_val(u[sp_i]) > 0.0 ? u[sp_i] : zero(T)
                rem = p[ci] * uk
                du[sp_i] -= rem
                di = dest_idx[k]
                if di > 0
                    du[di] += rem
                end
            end
        end
        return nothing
    end

    saveat = collect(range(tspan[1], tspan[2]; length=res))
    sol = solve(ODEProblem(rhs!, u0_T, tspan, pvec), Tsit5();
                saveat=saveat, reltol=1e-8, abstol=1e-10)
    SciMLBase.successful_retcode(sol) || error("deterministic model ODE failed: $(sol.retcode)")

    times_rev = reverse(sol.t)
    nt = length(times_rev)
    Fs = Vector{Matrix{T}}(undef, nt)
    Gs = Vector{Matrix{T}}(undef, nt)
    Ys = Vector{Vector{T}}(undef, nt)
    deaths = Vector{Vector{T}}(undef, nt)
    demes = String.(model.deme_names)

    for idx in 1:nt
        u = sol.u[nt - idx + 1]
        t_cur = Float64(times_rev[idx])
        F = zeros(T, m, m)
        G = zeros(T, m, m)
        Y = T[_primal_val(u[inf_idx[k]]) > 0.0 ? u[inf_idx[k]] : zero(T) for k in 1:m]
        D = zeros(T, m)
        @inbounds for rx in rxns
            a = eval_propensity(rx, u, pvec, t_cur)
            _primal_val(a) > 0.0 || continue
            if rx.role == ROLE_TRANSMISSION
                F[rx.src_deme, rx.dst_deme] += a
            elseif rx.role == ROLE_MIGRATION
                G[rx.src_deme, rx.dst_deme] += a
            elseif rx.role == ROLE_REMOVAL
                D[rx.src_deme] += a
            end
        end
        @inbounds for k in 1:m
            ci = χ_idx[k]
            if ci > 0 && _primal_val(pvec[ci]) > 0.0
                D[k] += pvec[ci] * Y[k]
            end
        end
        Fs[idx] = F; Gs[idx] = G; Ys[idx] = Y; deaths[idx] = D
    end
    return TFGY{T}(times_rev, Fs, Gs, Ys, deaths, demes)
end

"""
    mascot_laplace_warmstart(bdt::DatedTree, tfgy_fn::Function, init_vals, log_prior_fn; kwargs...) -> NamedTuple
    mascot_laplace_warmstart(model::StochasticPhyloModel, tree::PhyloTree, u0, fixed_params, infer_params, init_vals, log_prior_fn; kwargs...) -> NamedTuple

Fast deterministic `:MASCOT` Laplace approximation using `Optim.LBFGS` + `ForwardDiff.hessian`
in log-parameter space to precondition [`run_cpm_pmmh`](@ref).

Returns `(init_vals, log_map, proposal_cov, laplace_cov, neg_hessian, logpost_map, converged, da_loglik)`
where `proposal_cov = (scale_factor^2 / d) * laplace_cov` and `da_loglik(θ_log)` can be passed
directly to `run_cpm_pmmh(...; da_loglik=ws.da_loglik)` for exact 2-stage Delayed-Acceptance PMMH.
"""
function mascot_laplace_warmstart(
    bdt::DatedTree,
    tfgy_fn::Function,
    init_vals::AbstractVector{<:Real},
    log_prior_fn::Function;
    sampleStates::Union{Nothing, AbstractMatrix{<:Real}}=nothing,
    unobserved_stages::Bool=false,
    likelihood::Symbol=:MASCOT,
    finite_sample_F::Bool=true,
    timeOfOriginBoundaryCondition::Bool=false,
    maxiters::Int=100,
    min_eig::Float64=1e-4,
    scale_factor::Float64=2.38,
    rtol::Float64=1e-8,
    atol::Float64=1e-10,
)
    d = length(init_vals)
    x0 = log.(Float64.(init_vals))
    et = sort!(unique(bdt.heights))
    ext_list, nah = eventTimes2extant(et, bdt.heights, bdt.parentheight)

    function _ll(x)
        tf = tfgy_fn(x)
        ssts = if sampleStates !== nothing
            sampleStates
        elseif unobserved_stages
            _glct_tip_sample_states(tf, bdt.sampleTimes)
        else
            nothing
        end
        return colik_pik_fgy(
            bdt, tf;
            likelihood=likelihood,
            sampleStates=ssts,
            finite_sample_F=finite_sample_F,
            timeOfOriginBoundaryCondition=timeOfOriginBoundaryCondition,
            rtol=rtol, atol=atol,
            eventTimes=et, extantAtEvent_list=ext_list, nodesAtHeight=nah,
        )
    end

    function _neg_logpost(x)
        θ = exp.(x)
        lp = log_prior_fn(θ) + sum(x)
        isfinite(_primal_val(lp)) || return typeof(lp)(1e12)
        ll = _ll(x)
        val = -(ll + lp)
        return isfinite(_primal_val(val)) ? val : typeof(val)(1e12)
    end

    function _neg_logpost_grad!(G, x)
        ForwardDiff.gradient!(G, _neg_logpost, x)
        return nothing
    end

    opt = Optim.optimize(
        _neg_logpost, _neg_logpost_grad!, x0, Optim.LBFGS(),
        Optim.Options(iterations=maxiters, g_tol=1e-5),
    )
    x_map = copy(Optim.minimizer(opt))
    H_raw = ForwardDiff.hessian(_neg_logpost, x_map)
    H_sym = Symmetric(0.5 .* (H_raw .+ H_raw'))
    eig = eigen(H_sym)
    λ_safe = [isfinite(v) && v > min_eig ? v : min_eig for v in eig.values]
    Σ_lap = eig.vectors * Diagonal(1.0 ./ λ_safe) * eig.vectors'
    Σ_lap = 0.5 .* (Σ_lap .+ Σ_lap')
    prop_cov = (scale_factor * scale_factor / d) .* Σ_lap

    return (
        init_vals = exp.(x_map),
        log_map = x_map,
        proposal_cov = prop_cov,
        laplace_cov = Σ_lap,
        neg_hessian = Matrix(H_sym),
        logpost_map = -Optim.minimum(opt),
        converged = Optim.converged(opt),
        da_loglik = x -> Float64(_ll(Float64.(x))),
    )
end

function mascot_laplace_warmstart(
    model::StochasticPhyloModel,
    tree::PhyloTree,
    u0,
    fixed_params::NamedTuple,
    infer_params::Vector{Symbol},
    init_vals::AbstractVector{<:Real},
    log_prior_fn::Function;
    t0::Real=0.0,
    tf::Union{Nothing, Real}=nothing,
    res::Int=200,
    unobserved_stages::Bool=false,
    kwargs...,
)
    u0_f = u0 isa AbstractVector ? Float64.(u0) : pack_state(model, u0)
    base_pv = pack_params(model, fixed_params)
    p_map = Dict{Symbol, Int}(nm => i for (i, nm) in enumerate(model.param_names))
    infer_idx = [p_map[s] for s in infer_params]
    demes = String.(model.deme_names)
    bdt = DatedTree(tree; demes=demes)
    t_end = isnothing(tf) ? bdt.maxSampleTime : Float64(tf)
    tspan = (Float64(t0), t_end)

    function tfgy_fn(x)
        T = promote_type(Float64, eltype(x))
        pv = T.(base_pv)
        @inbounds for j in eachindex(infer_idx)
            pv[infer_idx[j]] = exp(T(x[j]))
        end
        return _model_deterministic_tfgy_ad(model, u0_f, pv, tspan; res=res)
    end

    return mascot_laplace_warmstart(bdt, tfgy_fn, init_vals, log_prior_fn;
                                    unobserved_stages=unobserved_stages, kwargs...)
end

# =============================================================================
# Exact-on-Target Multi-Step Surrogate-Transition Delayed-Acceptance PMMH
# (Hybrid CLE Stage 1 -> Exact-Jump SSA Stage 2; Golightly et al. 2015; Liu 2001)
# =============================================================================

"""
    ExactDAPMMHResult

Posterior sample chain and efficiency diagnostics returned by [`run_exact_da_pmmh`](@ref):
natural-scale `chain`, log-scale `log_chain`, Stage-2 `ll_exact_trace`, Stage-1
`ll_surrogate_trace`, outer acceptance indicators `accepted`, acceptance rates
(`accept_rate`, `stage1_move_rate`, `stage2_accept_rate`), evaluation counts
(`n_surrogate_evals`, `n_exact_evals`), `iat`, `ess`, `ess_per_sec`, `runtime_sec`,
and configuration metadata (`param_names`, `K`, `Np_surrogate`, `Np_exact`).
"""
struct ExactDAPMMHResult
    chain::Matrix{Float64}
    log_chain::Matrix{Float64}
    ll_exact_trace::Vector{Float64}
    ll_surrogate_trace::Vector{Float64}
    accepted::BitVector
    accept_rate::Float64
    stage1_move_rate::Float64
    stage2_accept_rate::Float64
    n_surrogate_evals::Int
    n_exact_evals::Int
    iat::Vector{Float64}
    ess::Vector{Float64}
    ess_per_sec::Vector{Float64}
    runtime_sec::Float64
    param_names::Vector{Symbol}
    K::Int
    Np_surrogate::Int
    Np_exact::Int
end

"""
    run_exact_da_pmmh(surrogate_ll, exact_ll, param_names, init_vals, log_prior_fn; kwargs...) -> ExactDAPMMHResult
    run_exact_da_pmmh(model, tree, u0, fixed_params, infer_params, init_vals, log_prior_fn; kwargs...) -> ExactDAPMMHResult

Reference exact-on-target inference via **K-Step Surrogate-Transition Delayed-Acceptance
PMMH** (Golightly, Henderson & Sherlock 2015; Liu 2001).

Uses a cheap Stage-1 surrogate (`mode=:hybrid` CLE by default) to execute `K` reversible
symmetric random-walk pseudo-marginal MH steps per outer iteration, followed by a single
Stage-2 exact-jump SSA particle filter correction (`mode=:exact_jump`, or any custom
`exact_loglik` callable):

    log α₂ = (ℓ_exact(θ′, u₂′) - ℓ_exact(θ, u₂)) - (ℓ_surr(θ′, u₁′) - ℓ_surr(θ, u₁))

Because `P_surr^K` is reversible with respect to the extended Stage-1 posterior and
`u₁ ⟂ (θ, u₂)` under the extended Stage-2 target `π̄(θ, u₁, u₂) ∝ π₀(θ) L̂_exact(θ, u₂) p₁(u₁) p₂(u₂)`:
- The stationary marginal of `θ` is **strictly exact** for `π(θ) ∝ π₀(θ) E[L̂_exact(θ)]`
  for any `K >= 1`, even when Stage 1 is both biased and noisy.
- Setting `refresh_u1 = true` (default for `K > 1`) performs an exact Gibbs refresh of
  `u₁ ~ p₁` before each block, eliminating Stage-1 noise stickiness.
- For single-deme models (`m == 1`, e.g. SIR/LBDP), `mode=:exact_jump` Stage 2 targets
  the exact continuous-time phylodynamic likelihood with zero approximation error.
- For multi-deme models (`m >= 2`, e.g. SEIR), `mode=:exact_jump` eliminates CLE error
  and targets the exact-jump marginal-lineage likelihood; pass a custom `exact_loglik`
  (e.g. discrete-lineage `HardSEIR`) if exactness in the stiff `E → 0` corner is required.
"""
function run_exact_da_pmmh(
    surrogate_ll::Function,
    exact_ll::Function,
    param_names::Vector{Symbol},
    init_vals::AbstractVector{<:Real},
    log_prior_fn::Function;
    n_iter::Int=400,
    burnin::Int=80,
    K::Int=5,
    refresh_u1::Bool=(K > 1),
    proposal_sd::Union{Real, AbstractVector{<:Real}}=0.08,
    proposal_cov::Union{Nothing, AbstractMatrix{<:Real}}=nothing,
    warmup_surrogate::Int=0,
    adapt_scale::Float64=2.38,
    Np_surrogate::Int=0,
    Np_exact::Int=0,
    rng::AbstractRNG=Random.default_rng(),
)
    K >= 1 || throw(ArgumentError("K must be >= 1; got $K"))
    n_iter >= 1 || throw(ArgumentError("n_iter must be >= 1; got $n_iter"))
    0 <= burnin < n_iter || throw(ArgumentError("burnin ($burnin) must satisfy 0 <= burnin < n_iter ($n_iter)"))

    t_start = time_ns()
    d = length(init_vals)
    all(>(0.0), init_vals) || throw(ArgumentError("init_vals must be strictly positive"))

    _safe_eval(fn, x) = try
        v = Float64(fn(x))
        isfinite(v) ? v : -Inf
    catch e
        if e isa DomainError || e isa ErrorException
            -Inf
        else
            rethrow(e)
        end
    end

    L_prop = if !isnothing(proposal_cov)
        Matrix{Float64}(cholesky(Symmetric(Float64.(proposal_cov))).L)
    elseif proposal_sd isa Real
        Matrix{Float64}(Float64(proposal_sd) * I, d, d)
    else
        length(proposal_sd) == d || throw(DimensionMismatch("proposal_sd length != $d"))
        Matrix{Float64}(Diagonal(Float64.(proposal_sd)))
    end

    cur_θlog = log.(Float64.(init_vals))
    cur_θ = exp.(cur_θlog)
    n_surr_evals = 0
    n_exact_evals = 0

    cand_θlog = similar(cur_θlog)
    cand_θ = similar(cur_θ)
    inner_θlog = similar(cur_θlog)
    inner_θ = similar(cur_θ)
    z_buf = Vector{Float64}(undef, d)
    step_buf = Vector{Float64}(undef, d)

    # Optional Stage-1-only warmup to calibrate a strictly frozen proposal covariance
    # before the exact Stage-2 chain begins (zero Stage-2 calls wasted on adaptation).
    if warmup_surrogate > 0
        w_log = Matrix{Float64}(undef, warmup_surrogate, d)
        w_lp = log_prior_fn(cur_θ) + sum(cur_θlog)
        w_ll = _safe_eval(surrogate_ll, cur_θlog)
        n_surr_evals += 1
        isfinite(w_ll) && isfinite(w_lp) ||
            throw(ArgumentError("Non-finite Stage-1 surrogate log-posterior at init_vals: ll=$w_ll lp=$w_lp"))
        w_lpost = w_ll + w_lp
        w_adapt_start = max(40, div(warmup_surrogate, 4))
        for wit in 1:warmup_surrogate
            randn!(rng, z_buf)
            mul!(step_buf, L_prop, z_buf)
            @inbounds for j in 1:d
                cand_θlog[j] = cur_θlog[j] + step_buf[j]
                cand_θ[j] = exp(cand_θlog[j])
            end
            clp = log_prior_fn(cand_θ) + sum(cand_θlog)
            if isfinite(clp)
                cll = _safe_eval(surrogate_ll, cand_θlog)
                n_surr_evals += 1
                if isfinite(cll) && (log(rand(rng)) < (cll + clp - w_lpost))
                    copyto!(cur_θlog, cand_θlog)
                    copyto!(cur_θ, cand_θ)
                    w_lp = clp
                    w_ll = cll
                    w_lpost = cll + clp
                end
            end
            @inbounds for j in 1:d
                w_log[wit, j] = cur_θlog[j]
            end
            if wit >= w_adapt_start && (wit == warmup_surrogate || wit % 50 == 0)
                w0 = max(1, div(wit, 3))
                if wit - w0 + 1 >= max(30, 5 * d)
                    C_emp = cov(@view w_log[w0:wit, :])
                    if all(isfinite, C_emp)
                        s_fac = (adapt_scale * adapt_scale) / d
                        C_prop = Symmetric(s_fac .* C_emp .+ 1e-6 .* Matrix{Float64}(I, d, d))
                        chol = cholesky(C_prop; check=false)
                        issuccess(chol) && (L_prop = Matrix{Float64}(chol.L))
                    end
                end
            end
        end
    end

    # Initialize exact Stage-2 chain with strictly frozen L_prop
    cur_lp = log_prior_fn(cur_θ) + sum(cur_θlog)
    cur_surr_ll = _safe_eval(surrogate_ll, cur_θlog)
    cur_exact_ll = _safe_eval(exact_ll, cur_θlog)
    n_surr_evals += 1
    n_exact_evals += 1
    isfinite(cur_surr_ll) && isfinite(cur_exact_ll) && isfinite(cur_lp) ||
        throw(ArgumentError("Non-finite initial log-posterior: surr=$cur_surr_ll exact=$cur_exact_ll lp=$cur_lp"))

    chain = Matrix{Float64}(undef, n_iter, d)
    log_chain = Matrix{Float64}(undef, n_iter, d)
    ll_exact_trace = Vector{Float64}(undef, n_iter)
    ll_surr_trace = Vector{Float64}(undef, n_iter)
    accepted = falses(n_iter)
    s1_moved = falses(n_iter)

    for it in 1:n_iter
        # Exact Gibbs refresh of Stage-1 noise u1 (u1 ⟂ (θ, u2) under extended target)
        if refresh_u1
            ref_ll = _safe_eval(surrogate_ll, cur_θlog)
            n_surr_evals += 1
            if isfinite(ref_ll)
                cur_surr_ll = ref_ll
            end
        end

        # K-step reversible Stage-1 symmetric RW pseudo-marginal transition
        copyto!(inner_θlog, cur_θlog)
        copyto!(inner_θ, cur_θ)
        inner_lp = cur_lp
        inner_surr_ll = cur_surr_ll
        inner_surr_lpost = inner_surr_ll + inner_lp
        moved = false

        for _ in 1:K
            randn!(rng, z_buf)
            mul!(step_buf, L_prop, z_buf)
            @inbounds for j in 1:d
                cand_θlog[j] = inner_θlog[j] + step_buf[j]
                cand_θ[j] = exp(cand_θlog[j])
            end
            cand_lp = log_prior_fn(cand_θ) + sum(cand_θlog)
            if isfinite(cand_lp)
                cand_surr_ll = _safe_eval(surrogate_ll, cand_θlog)
                n_surr_evals += 1
                if isfinite(cand_surr_ll)
                    cand_surr_lpost = cand_surr_ll + cand_lp
                    if log(rand(rng)) < (cand_surr_lpost - inner_surr_lpost)
                        copyto!(inner_θlog, cand_θlog)
                        copyto!(inner_θ, cand_θ)
                        inner_lp = cand_lp
                        inner_surr_ll = cand_surr_ll
                        inner_surr_lpost = cand_surr_lpost
                        moved = true
                    end
                end
            end
        end

        # Stage-2 exact correction (skipped cleanly when Stage 1 did not move)
        if moved
            s1_moved[it] = true
            prop_exact_ll = _safe_eval(exact_ll, inner_θlog)
            n_exact_evals += 1
            if isfinite(prop_exact_ll)
                log_acc2 = (prop_exact_ll - cur_exact_ll) - (inner_surr_ll - cur_surr_ll)
                if log(rand(rng)) < log_acc2
                    copyto!(cur_θlog, inner_θlog)
                    copyto!(cur_θ, inner_θ)
                    cur_lp = inner_lp
                    cur_surr_ll = inner_surr_ll
                    cur_exact_ll = prop_exact_ll
                    accepted[it] = true
                end
            end
        end

        @inbounds for j in 1:d
            chain[it, j] = cur_θ[j]
            log_chain[it, j] = cur_θlog[j]
        end
        ll_exact_trace[it] = cur_exact_ll
        ll_surr_trace[it] = cur_surr_ll
    end

    rt_sec = (time_ns() - t_start) / 1e9
    post_idx = (burnin + 1):n_iter
    n_post = length(post_idx)
    iat = [integrated_autocorrelation_time(@view chain[post_idx, j]) for j in 1:d]
    ess = [n_post / iat[j] for j in 1:d]
    ess_sec = ess ./ max(rt_sec, 1e-9)
    n_post_acc = count(@view accepted[post_idx])
    n_post_s1 = count(@view s1_moved[post_idx])
    acc_rate = n_post > 0 ? n_post_acc / n_post : 0.0
    s1_rate = n_post > 0 ? n_post_s1 / n_post : 0.0
    s2_rate = n_post_s1 > 0 ? n_post_acc / n_post_s1 : 0.0

    return ExactDAPMMHResult(
        chain, log_chain, ll_exact_trace, ll_surr_trace, accepted,
        acc_rate, s1_rate, s2_rate, n_surr_evals, n_exact_evals,
        iat, ess, ess_sec, rt_sec, param_names, K, Np_surrogate, Np_exact,
    )
end

function run_exact_da_pmmh(
    model::StochasticPhyloModel,
    tree::MGPTree,
    u0,
    fixed_params::NamedTuple,
    infer_params::Vector{Symbol},
    init_vals::AbstractVector{<:Real},
    log_prior_fn::Function;
    skyline_infer_params::Vector{Pair{Symbol, Int}}=Pair{Symbol, Int}[],
    u0_params::Vector{Symbol}=Symbol[],
    susceptible_species::Union{Nothing, Symbol}=nothing,
    infer_t0::Bool=false,
    t0_ref::Union{Nothing, Real}=nothing,
    skyline::Union{Nothing, SkylineSchedule}=nothing,
    rho_pulses::Union{Nothing, Vector{RhoSamplePulse}}=nothing,
    case_data::Union{Nothing, CaseCountData}=nothing,
    n_iter::Int=400,
    burnin::Int=80,
    K::Int=5,
    refresh_u1::Bool=(K > 1),
    Np_surrogate::Int=64,
    Np_exact::Int=64,
    surrogate_mode::Symbol=:hybrid,
    hybrid_threshold::Float64=25.0,
    dt_max::Float64=0.25,
    n_cle_substeps::Int=0,
    twist_strength::Float64=0.0,
    resample_threshold::Float64=0.5,
    sort_resample::Bool=false,
    sort_mode::Symbol=:hilbert,
    sort_scale::Symbol=:minmax,
    parallel::Bool=false,
    use_sc_bridge::Bool=false,
    sc_bridge_mode::Symbol=:riccati,
    sc_bridge_strength::Float64=0.6,
    sc_use_lineage_twist::Bool=true,
    sc_use_dem_twist::Bool=true,
    use_mascot_bridge::Bool=false,
    mascot_bridge_mode::Symbol=sc_bridge_mode,
    mascot_bridge_strength::Float64=sc_bridge_strength,
    mascot_use_lineage_twist::Bool=sc_use_lineage_twist,
    mascot_use_dem_twist::Bool=sc_use_dem_twist,
    exact_loglik::Union{Nothing, Function}=nothing,
    proposal_sd::Union{Real, AbstractVector{<:Real}}=0.08,
    proposal_cov::Union{Nothing, AbstractMatrix{<:Real}}=nothing,
    warmup_surrogate::Int=(isnothing(proposal_cov) ? 400 : 0),
    adapt_scale::Float64=2.38,
    rng::AbstractRNG=Random.default_rng(),
)
    # Build independent RNG streams for surrogate, exact Stage-2, and outer MH chain
    rng_surr = StableRNG(rand(rng, UInt64))
    rng_ex = StableRNG(rand(rng, UInt64))

    ll_surr = StochasticPhyloLogLik(
        model, tree, u0, fixed_params, infer_params;
        skyline_infer_params=skyline_infer_params,
        u0_params=u0_params,
        susceptible_species=susceptible_species,
        infer_t0=infer_t0,
        t0_ref=t0_ref,
        skyline=skyline,
        rho_pulses=rho_pulses,
        case_data=case_data,
        Np=Np_surrogate,
        mode=surrogate_mode,
        hybrid_threshold=hybrid_threshold,
        twist_strength=twist_strength,
        dt_max=dt_max,
        n_cle_substeps=n_cle_substeps,
        resample_threshold=resample_threshold,
        sort_resample=sort_resample,
        sort_mode=sort_mode,
        sort_scale=sort_scale,
        parallel=parallel,
        use_crn=false,
        use_sc_bridge=(use_sc_bridge || use_mascot_bridge),
        sc_bridge_mode=mascot_bridge_mode,
        sc_bridge_strength=mascot_bridge_strength,
        sc_use_lineage_twist=mascot_use_lineage_twist,
        sc_use_dem_twist=mascot_use_dem_twist,
        rng=rng_surr,
    )

    ex_fn = if !isnothing(exact_loglik)
        exact_loglik
    else
        ll_ex = StochasticPhyloLogLik(
            model, tree, u0, fixed_params, infer_params;
            skyline_infer_params=skyline_infer_params,
            u0_params=u0_params,
            susceptible_species=susceptible_species,
            infer_t0=infer_t0,
            t0_ref=t0_ref,
            skyline=skyline,
            rho_pulses=rho_pulses,
            case_data=case_data,
            Np=Np_exact,
            mode=:exact_jump,
            hybrid_threshold=hybrid_threshold,
            twist_strength=twist_strength,
            dt_max=dt_max,
            n_cle_substeps=0,
            resample_threshold=resample_threshold,
            sort_resample=sort_resample,
            sort_mode=sort_mode,
            sort_scale=sort_scale,
            parallel=parallel,
            use_crn=false,
            use_mascot_bridge=use_mascot_bridge,
            mascot_bridge_mode=mascot_bridge_mode,
            mascot_bridge_strength=mascot_bridge_strength,
            mascot_use_lineage_twist=mascot_use_lineage_twist,
            mascot_use_dem_twist=mascot_use_dem_twist,
            rng=rng_ex,
        )
        x -> ll_ex(x)
    end

    all_names = vcat(
        infer_params,
        [Symbol("$(p)_ep$(ep)") for (p, ep) in skyline_infer_params],
        [Symbol("u0_$(s)") for s in u0_params],
        infer_t0 ? [:t0_offset] : Symbol[],
    )

    return run_exact_da_pmmh(
        x -> ll_surr(x), ex_fn, all_names, init_vals, log_prior_fn;
        n_iter=n_iter,
        burnin=burnin,
        K=K,
        refresh_u1=refresh_u1,
        proposal_sd=proposal_sd,
        proposal_cov=proposal_cov,
        warmup_surrogate=warmup_surrogate,
        adapt_scale=adapt_scale,
        Np_surrogate=Np_surrogate,
        Np_exact=Np_exact,
        rng=rng,
    )
end

function run_exact_da_pmmh(
    model::StochasticPhyloModel,
    tree::PhyloTree,
    u0,
    fixed_params::NamedTuple,
    infer_params::Vector{Symbol},
    init_vals::AbstractVector{<:Real},
    log_prior_fn::Function;
    t0::Real=0.0,
    tf::Union{Nothing, Real}=nothing,
    kwargs...,
)
    return run_exact_da_pmmh(
        model, mgp_tree(tree; t0=t0, tf=tf), u0, fixed_params, infer_params, init_vals, log_prior_fn;
        kwargs...,
    )
end

"""Primary alias for [`mascot_laplace_warmstart`](@ref) (Volz 2012 structured-coalescent Laplace warm-start for MCMC)."""
const sc_laplace_warmstart = mascot_laplace_warmstart

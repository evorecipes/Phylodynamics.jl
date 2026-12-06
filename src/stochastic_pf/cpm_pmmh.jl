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
    base_pvec::Vector{Float64}
    infer_idx::Vector{Int}
    pvec_buf::Vector{Float64}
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
    rng::RNG
end

function StochasticPhyloLogLik(
    model::StochasticPhyloModel,
    tree::MGPTree,
    u0,
    fixed_params::NamedTuple,
    infer_params::Vector{Symbol};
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
    use_crn::Bool=false,
    rng::AbstractRNG=Random.default_rng(),
)
    u0_f = u0 isa AbstractVector ? Float64.(u0) : pack_state(model, u0)
    base_pv = pack_params(model, fixed_params)
    p_map = Dict{Symbol, Int}(nm => i for (i, nm) in enumerate(model.param_names))
    infer_idx = [p_map[s] for s in infer_params]
    ws = RBParticleFilterWorkspace(model, tree, Np)
    # Size CRN noise substeps accurately for both fixed n_cle_substeps > 0 and adaptive dt_max (n_cle_substeps == 0)
    n_sub_noise = if n_cle_substeps > 0
        n_cle_substeps
    elseif isempty(tree.events)
        1
    else
        max_sub = 1
        for ev in tree.events
            dt_ev = ev.tend - ev.tbeg
            if dt_ev > 0.0
                ns = max(1, ceil(Int, dt_ev / dt_max))
                ns > max_sub && (max_sub = ns)
            end
        end
        max_sub
    end
    has_ψ = any(k -> model.ψ_param_idx[k] > 0 && (base_pv[model.ψ_param_idx[k]] > 0.0 || model.ψ_param_idx[k] in infer_idx), 1:model.n_demes)
    has_χ = any(k -> model.χ_param_idx[k] > 0 && (base_pv[model.χ_param_idx[k]] > 0.0 || model.χ_param_idx[k] in infer_idx), 1:model.n_demes)
    need_br = (model.n_demes > 1) || (has_ψ && has_χ)
    nz = use_crn ? PFNoise(Np, length(tree.events), length(model.reactions), n_sub_noise;
                           need_branch=need_br, rng=rng) : nothing
    return StochasticPhyloLogLik(
        model, tree, u0_f, base_pv, infer_idx, copy(base_pv),
        ws, nz, Np, mode, hybrid_threshold, twist_strength, dt_max,
        n_cle_substeps, resample_threshold, resample_events, sort_resample, sort_mode, sort_scale, rng,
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
    copyto!(obj.pvec_buf, obj.base_pvec)
    @inbounds for j in eachindex(obj.infer_idx)
        obj.pvec_buf[obj.infer_idx[j]] = exp(Float64(θ_log[j]))
    end
    res = run_rb_pf(
        obj.model, obj.tree, obj.u0, obj.pvec_buf;
        Np=obj.Np, mode=obj.mode, hybrid_threshold=obj.hybrid_threshold,
        twist_strength=obj.twist_strength, dt_max=obj.dt_max,
        n_cle_substeps=obj.n_cle_substeps,
        resample_threshold=obj.resample_threshold,
        resample_events=obj.resample_events,
        sort_resample=obj.sort_resample,
        sort_mode=obj.sort_mode,
        sort_scale=obj.sort_scale,
        record_ess=false,
        noise=noise,
        workspace=obj.workspace,
        rng=obj.rng,
    )
    return res.loglik
end

"""
    integrated_autocorrelation_time(x::AbstractVector{Float64}; max_lag=nothing) -> Float64

Geyer's initial monotone positive sequence (IMPS; Geyer 1992; Vehtari et al. 2021)
estimator for Integrated Autocorrelation Time:
`IAT = -1 + 2 * sum_{m=0}^M min_{0<=j<=m}(ρ̂_{2j} + ρ̂_{2j+1})`, truncated at the
first non-positive pair.
"""
function integrated_autocorrelation_time(x::AbstractVector{Float64}; max_lag::Union{Nothing, Int}=nothing)::Float64
    n = length(x)
    n < 10 && return Float64(n)
    μ = mean(x)
    xc = x .- μ
    v = dot(xc, xc) / n
    v <= 1e-18 && return Float64(n)

    K = isnothing(max_lag) ? div(n, 2) : min(max_lag, div(n, 2))
    acf = Vector{Float64}(undef, K + 1)
    acf[1] = 1.0
    for k in 1:K
        s = 0.0
        @inbounds for i in 1:(n - k)
            s += xc[i] * xc[i + k]
        end
        acf[k + 1] = (s / n) / v
    end

    tau = -1.0
    prev_pair = Inf
    m = 0
    while 2 * m + 1 <= K
        pair_sum = acf[2 * m + 1] + acf[2 * m + 2]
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
    adapt_cov::Bool=false,
    adapt_scale::Float64=2.0,
    rng::AbstractRNG=Random.default_rng(),
)
    t_start = time_ns()
    d = length(infer_params)

    L_prop = if !isnothing(proposal_cov)
        Matrix{Float64}(cholesky(Symmetric(proposal_cov)).L)
    elseif proposal_sd isa Float64
        Matrix{Float64}(Diagonal(fill(proposal_sd, d)))
    else
        Matrix{Float64}(Diagonal(proposal_sd))
    end

    use_crn = (ρ > 0.0)
    do_sort = isnothing(sort_resample) ? use_crn : sort_resample
    # Use IDENTICAL n_cle_substeps regardless of ρ so Standard PMMH (ρ=0) and
    # CPM-PMMH (ρ>0) target the exact same discretized posterior!
    ll_obj = StochasticPhyloLogLik(
        model, tree, u0, fixed_params, infer_params;
        Np=Np, mode=mode, hybrid_threshold=hybrid_threshold,
        twist_strength=twist_strength, dt_max=dt_max,
        n_cle_substeps=n_cle_substeps,
        resample_threshold=resample_threshold,
        resample_events=resample_events,
        sort_resample=do_sort,
        sort_mode=sort_mode,
        sort_scale=sort_scale,
        use_crn=use_crn,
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

    chain = Matrix{Float64}(undef, n_iter, d)
    log_chain = Matrix{Float64}(undef, n_iter, d)
    ll_trace = Vector{Float64}(undef, n_iter)
    lp_trace = Vector{Float64}(undef, n_iter)
    accepted = falses(n_iter)
    z_step = Vector{Float64}(undef, d)
    step_buf = Vector{Float64}(undef, d)
    adapt_start = max(60, div(burnin, 4))

    for it in 1:n_iter
        randn!(rng, z_step)
        mul!(step_buf, L_prop, z_step)
        @inbounds for j in 1:d
            prop_θlog[j] = cur_θlog[j] + step_buf[j]
            prop_θ[j] = exp(prop_θlog[j])
        end
        prop_lp = log_prior_fn(prop_θ) + sum(prop_θlog)

        if isfinite(prop_lp)
            if use_crn
                propose_correlated_noise!(prop_noise, cur_noise, ρ, rng)
            end
            prop_ll = ll_obj(prop_θlog; noise=prop_noise)
            prop_lpost = prop_ll + prop_lp

            if isfinite(prop_lpost) && (log(rand(rng)) < (prop_lpost - cur_lpost))
                copyto!(cur_θlog, prop_θlog)
                copyto!(cur_θ, prop_θ)
                cur_ll = prop_ll
                cur_lp = prop_lp
                cur_lpost = prop_lpost
                if use_crn
                    cur_noise, prop_noise = prop_noise, cur_noise
                end
                accepted[it] = true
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
    acc_rate = mean(accepted[post_idx])

    return PMMHResult(
        chain, log_chain, ll_trace, lp_trace, accepted,
        acc_rate, iat, ess, ess_sec, rt_sec, infer_params, ρ, Np,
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

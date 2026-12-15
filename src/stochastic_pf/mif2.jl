# ==============================================================================
# Iterated Filtering 2 (IF2 / mif2) for Stochastic Markov Genealogy Processes
#
# Implements Algorithm 1 of Ionides, Nguyen, Atchadé, Stoev & King (2015, PNAS
# 112(3):719–724; `pomp::mif2`) natively on top of Phylodynamics.jl's
# marginal-lineage exact-jump / hybrid CLE particle filter, with optional
# Volz (2012) structured-coalescent bridge guiding (`use_sc_bridge=true`),
# active-epoch skyline parameter perturbations, initial-value parameter (ivp)
# support, and multi-threaded particle chunks (`parallel=true`).
# ==============================================================================

"""
    MIF2Result

Result of iterated filtering (`run_mif2`, Ionides et al. 2015 *PNAS*):
- `params`, `log_params`: final parameter estimate (natural and unconstrained log scale)
- `param_names`: ordered parameter names (`infer_params`, `skyline_infer_params`, `u0_params`)
- `traces`, `log_traces`: `(Nmif + 1) × d` parameter trajectories across cooling iterations
- `loglik_trace`: length-`Nmif` perturbed particle-filter log-likelihoods
- `eval_loglik`, `eval_loglik_se`, `eval_logliks`: unperturbed log-mean-exp likelihood and
  jackknife standard error at `params` across `n_eval` independent `run_rb_pf` replicates
- `final_swarm`: `d × Np` final surviving parameter swarm (log scale; can warm-start continuation runs)
- `n_failures`: number of cooling iterations that suffered full particle collapse (recovered cleanly)
- `runtime_sec`, `eval_runtime_sec`: wall-clock times for `mif2` cooling and final evaluation
"""
struct MIF2Result
    params::Vector{Float64}
    log_params::Vector{Float64}
    param_names::Vector{Symbol}
    traces::Matrix{Float64}
    log_traces::Matrix{Float64}
    loglik_trace::Vector{Float64}
    eval_loglik::Float64
    eval_loglik_se::Float64
    eval_logliks::Vector{Float64}
    final_swarm::Matrix{Float64}
    n_failures::Int
    runtime_sec::Float64
    eval_runtime_sec::Float64
    Nmif::Int
    Np::Int
    cooling_type::Symbol
    cooling_fraction_50::Float64
end

"""
    MIF2MultiStartResult

Result of a multi-start global `mif2` search (`run_mif2_multistart`):
- `best`: the [`MIF2Result`](@ref) attaining the highest unperturbed `eval_loglik`
- `best_idx`: index of the winning start
- `results`: `Vector{MIF2Result}` for all starts
- `runtime_sec`: total wall-clock runtime across all starts
"""
struct MIF2MultiStartResult
    best::MIF2Result
    best_idx::Int
    results::Vector{MIF2Result}
    runtime_sec::Float64
end

@inline function _mif2_cooling_factor(
    m::Int,
    step_i::Int,
    n_steps::Int,
    cooling_type::Symbol,
    cf50::Float64,
)::Float64
    # Exact pomp::mif2 cooling schedule (m >= 1, step_i in 0:n_steps)
    # step_i = 0 corresponds to the initial t0 perturbation at iteration m.
    tot_steps = max(1, n_steps)
    idx = (m - 1) * tot_steps + max(0, step_i - 1)
    if cooling_type === :geometric
        alpha = cf50^(1.0 / (50.0 * tot_steps))
        return alpha^idx
    elseif cooling_type === :hyperbolic
        if cf50 >= 1.0 - 1e-12
            return 1.0
        end
        s = (50.0 * tot_steps * cf50 - 1.0) / (1.0 - cf50)
        return (1.0 + s) / (s + idx + 1.0)
    else
        throw(ArgumentError("cooling_type must be :geometric or :hyperbolic (got :$cooling_type)"))
    end
end

function _mif2_logmeanexp_se(lls::AbstractVector{Float64})
    n = length(lls)
    n == 0 && return (NaN, NaN)
    fin = filter(isfinite, lls)
    isempty(fin) && return (-Inf, NaN)
    m_max = maximum(fin)
    # Unconditional log-mean-exp (collapsed replicates contribute 0 likelihood)
    s_all = sum(isfinite(v) ? exp(v - m_max) : 0.0 for v in lls)
    lme = m_max + log(s_all / n)
    if n < 2
        return (lme, NaN)
    end
    # Leave-one-out jackknife SE matching pomp::logmeanexp(..., se = TRUE)
    # Compute each LOO log-mean-exp with its own local maximum to avoid
    # catastrophic cancellation when one replicate exceeds others by > 37 log-units.
    jk = Vector{Float64}(undef, n)
    for i in 1:n
        mi = -Inf
        for j in 1:n
            j == i && continue
            v = lls[j]
            if isfinite(v) && v > mi
                mi = v
            end
        end
        if !isfinite(mi)
            jk[i] = -Inf
        else
            si = 0.0
            for j in 1:n
                j == i && continue
                v = lls[j]
                if isfinite(v)
                    si += exp(v - mi)
                end
            end
            jk[i] = si > 0.0 ? (mi + log(si / (n - 1))) : -Inf
        end
    end
    all(isfinite, jk) || return (lme, NaN)
    jk_mean = mean(jk)
    se = sqrt((n - 1) / n * sum((v - jk_mean)^2 for v in jk))
    return (lme, se)
end

function _mif2_skyline_epoch_idx(sky::SkylineSchedule, t::Float64)::Int
    ct = sky.change_times
    @inbounds for k in eachindex(ct)
        if t < ct[k] - 1e-12
            return k
        end
    end
    return length(ct) + 1
end

@inline function _mif2_param_idx(model::StochasticPhyloModel, sym::Symbol)::Int
    idx = findfirst(==(sym), model.param_names)
    return isnothing(idx) ? 0 : idx
end

@inline function _mif2_species_idx(model::StochasticPhyloModel, sym::Symbol)::Int
    idx = findfirst(==(sym), model.species_names)
    return isnothing(idx) ? 0 : idx
end

"""
    run_mif2(model, tree, u0, fixed_params, infer_params, init_vals; kwargs...) -> MIF2Result

Maximum likelihood estimation for stochastic Markov genealogy processes via **Iterated
Filtering 2 (`mif2` / IF2; Ionides, Nguyen, Atchadé, Stoev & King 2015, *PNAS*)**.

Each particle `p ∈ 1:Np` carries its own unconstrained log-parameter vector `θ_p` that
undergoes Gaussian random-walk perturbations scaled by a cooling schedule
(`cooling_type ∈ (:geometric, :hyperbolic)`, `cooling_fraction_50`) and is propagated and
resampled jointly with the latent epidemic states `(X_p, Q_p)` through `Phylodynamics.jl`'s
marginal-lineage exact-jump / hybrid CLE particle filter.

# Key keyword arguments
- `Nmif::Int = 50`: number of iterated filtering passes over the genealogy
- `Np::Int = 256`: number of particles per filtering pass
- `rw_sd = 0.02`: per-step log-scale random-walk SD (scalar or vector matching regular + skyline params), or total per-pass log-scale diffusion SD when `auto_scale_rw_sd = true`
- `auto_scale_rw_sd::Bool = false`: when `true`, automatically divides `rw_sd` by `√(∑ m_i²)` across all active tree events (and per active epoch for `skyline_infer_params`) so that the total per-pass parameter diffusion SD equals `rw_sd` regardless of tree tip count (recommended on phylogenies with `n_tips >= 150`, e.g. `rw_sd = 0.15, auto_scale_rw_sd = true`)
- `rw_sd_ivp = 0.1`: initial-value (`t0`-only) log-scale random-walk SD for `u0_params`
- `cooling_type::Symbol = :geometric`: `:geometric` or `:hyperbolic` (matching `pomp::mif2`)
- `cooling_fraction_50::Float64 = 0.5`: perturbation scale remaining after 50 iterations
- `perturbation_scale::Symbol = :time`: `:time` (Brownian `√(Δt / Δt̄)` scaling for irregular tree events; total variance per pass matches `:event`) or `:event` (classic `pomp::mif2` uniform per-event perturbation)
- `skyline_infer_params`, `u0_params`, `susceptible_species`, `skyline`, `rho_pulses`, `case_data`: full parity with `run_cpm_pmmh`; skyline epoch parameters are perturbed only during their active epoch
- `lower`, `upper`: optional natural-scale box bounds (enforced in log space)
- `mode::Symbol = :hybrid`, `hybrid_threshold = 25.0`, `dt_max = 0.25`, `n_cle_substeps = 0`
- `use_sc_bridge::Bool = false`: rebuilds a Volz (2012) structured-coalescent bridge guide at the current swarm mean at each iteration `m` (unbiased telescoping twist + HJB Riccati diffusion bridge)
- `resample_threshold::Float64 = 1.0`: ESS/Np resampling threshold (`1.0` = resample at every informative tree event, standard for `mif2`)
- `parallel::Bool = false`: multi-threaded particle chunks with thread-count-independent RNGs
- `n_eval::Int = 5`, `Np_eval::Int = Np`: unperturbed `run_rb_pf` replicates at the final MLE to estimate `eval_loglik` and jackknife `eval_loglik_se`
- `init_swarm`: optional `d × Np` log-scale parameter matrix to continue from a previous run
"""
function run_mif2(
    model::StochasticPhyloModel,
    tree::MGPTree,
    u0,
    fixed_params::NamedTuple,
    infer_params::Vector{Symbol},
    init_vals::AbstractVector{<:Real};
    skyline_infer_params::Vector{Pair{Symbol, Int}}=Pair{Symbol, Int}[],
    u0_params::Vector{Symbol}=Symbol[],
    susceptible_species::Union{Nothing, Symbol}=nothing,
    skyline::Union{Nothing, SkylineSchedule}=nothing,
    rho_pulses::Union{Nothing, Vector{RhoSamplePulse}}=nothing,
    case_data::Union{Nothing, CaseCountData}=nothing,
    Nmif::Int=50,
    Np::Int=256,
    rw_sd::Union{Real, AbstractVector{<:Real}}=0.02,
    auto_scale_rw_sd::Bool=false,
    rw_sd_ivp::Union{Real, AbstractVector{<:Real}}=0.1,
    cooling_type::Symbol=:geometric,
    cooling_fraction_50::Float64=0.5,
    perturbation_scale::Symbol=:time,
    lower::Union{Nothing, AbstractVector{<:Real}}=nothing,
    upper::Union{Nothing, AbstractVector{<:Real}}=nothing,
    mode::Symbol=:hybrid,
    hybrid_threshold::Float64=25.0,
    dt_max::Float64=0.25,
    n_cle_substeps::Int=0,
    use_sc_bridge::Bool=false,
    sc_bridge_mode::Symbol=:riccati,
    sc_bridge_strength::Float64=0.6,
    sc_use_lineage_twist::Bool=true,
    sc_use_dem_twist::Bool=true,
    resample_threshold::Float64=1.0,
    parallel::Bool=false,
    n_eval::Int=5,
    Np_eval::Int=Np,
    init_swarm::Union{Nothing, AbstractMatrix{<:Real}}=nothing,
    rng::AbstractRNG=Random.default_rng(),
)
    t_start = time_ns()
    Nmif >= 1 || throw(ArgumentError("Nmif must be >= 1 (got $Nmif)"))
    Np >= 2 || throw(ArgumentError("Np must be >= 2 (got $Np)"))
    (0.0 < cooling_fraction_50 <= 1.0) ||
        throw(ArgumentError("cooling_fraction_50 must lie in (0, 1] (got $cooling_fraction_50)"))
    cooling_type in (:geometric, :hyperbolic) ||
        throw(ArgumentError("cooling_type must be :geometric or :hyperbolic (got :$cooling_type)"))
    perturbation_scale in (:time, :event) ||
        throw(ArgumentError("perturbation_scale must be :time or :event (got :$perturbation_scale)"))

    n_reg = length(infer_params)
    n_sky_inf = length(skyline_infer_params)
    n_u0_inf = length(u0_params)
    d = n_reg + n_sky_inf + n_u0_inf
    d >= 1 || throw(ArgumentError("At least one parameter must be specified in infer_params, skyline_infer_params, or u0_params"))
    length(init_vals) == d ||
        throw(DimensionMismatch("length(init_vals)=$(length(init_vals)) != total inferred parameters $d"))
    all(v -> isfinite(v) && v > 0.0, init_vals) ||
        throw(ArgumentError("All init_vals must be finite and strictly positive"))

    if n_sky_inf > 0 && isnothing(skyline)
        throw(ArgumentError("skyline_infer_params requires a SkylineSchedule passed via `skyline`"))
    end
    if !isnothing(skyline) && n_reg > 0
        for sym in infer_params
            idx = _mif2_param_idx(model, sym)
            idx > 0 || throw(ArgumentError("Unknown parameter :$sym in infer_params"))
            v1 = skyline.epoch_params[1][idx]
            if any(ep -> ep[idx] != v1, skyline.epoch_params)
                throw(ArgumentError("Parameter :$sym varies across epochs in `skyline`; pass it via `skyline_infer_params` instead"))
            end
        end
    end

    # Parameter index mapping
    reg_pidx = [_mif2_param_idx(model, sym) for sym in infer_params]
    for (sym, idx) in zip(infer_params, reg_pidx)
        idx > 0 || throw(ArgumentError("Unknown parameter :$sym in infer_params"))
    end
    sky_pidx = Int[]
    sky_ep = Int[]
    n_epochs = isnothing(skyline) ? 1 : length(skyline.epoch_params)
    infer_set = Set(infer_params)
    seen_sky = Set{Pair{Symbol, Int}}()
    for (sym, ep) in skyline_infer_params
        sym in infer_set && throw(ArgumentError("Parameter :$sym cannot appear in both infer_params and skyline_infer_params"))
        ((sym => ep) in seen_sky) && throw(ArgumentError("Duplicate entry :$sym => $ep in skyline_infer_params"))
        push!(seen_sky, sym => ep)
        idx = _mif2_param_idx(model, sym)
        idx > 0 || throw(ArgumentError("Unknown parameter :$sym in skyline_infer_params"))
        (1 <= ep <= n_epochs) || throw(BoundsError("Epoch $ep out of 1:$n_epochs for :$sym"))
        push!(sky_pidx, idx)
        push!(sky_ep, ep)
    end
    u0_sidx = Int[]
    for sym in u0_params
        idx = _mif2_species_idx(model, sym)
        idx > 0 || throw(ArgumentError("Unknown species :$sym in u0_params"))
        push!(u0_sidx, idx)
    end
    susc_idx = if isnothing(susceptible_species)
        0
    else
        si = _mif2_species_idx(model, susceptible_species)
        si > 0 || throw(ArgumentError("Unknown susceptible_species :$susceptible_species"))
        si
    end

    param_names = Symbol[]
    append!(param_names, infer_params)
    for (sym, ep) in skyline_infer_params
        push!(param_names, Symbol("$(sym)_ep$(ep)"))
    end
    for sym in u0_params
        push!(param_names, Symbol("$(sym)0"))
    end

    # Build per-parameter RW SD vector (log scale)
    rw_reg_vec = if rw_sd isa Real
        fill(Float64(rw_sd), n_reg + n_sky_inf)
    elseif length(rw_sd) == n_reg + n_sky_inf
        Float64.(rw_sd)
    elseif length(rw_sd) == d
        Float64.(rw_sd[1:(n_reg + n_sky_inf)])
    else
        throw(DimensionMismatch("rw_sd length ($(length(rw_sd))) must be 1, $(n_reg + n_sky_inf), or $d"))
    end
    rw_ivp_vec = if rw_sd_ivp isa Real
        fill(Float64(rw_sd_ivp), n_u0_inf)
    elseif length(rw_sd_ivp) == n_u0_inf
        Float64.(rw_sd_ivp)
    else
        throw(DimensionMismatch("rw_sd_ivp length ($(length(rw_sd_ivp))) must match length(u0_params)=$n_u0_inf"))
    end
    all(>=(0.0), rw_reg_vec) || throw(ArgumentError("rw_sd entries must be >= 0"))
    all(>=(0.0), rw_ivp_vec) || throw(ArgumentError("rw_sd_ivp entries must be >= 0"))

    log_lo = isnothing(lower) ? fill(-15.0, d) : log.(Float64.(lower))
    log_hi = isnothing(upper) ? fill(15.0, d) : log.(Float64.(upper))
    (length(log_lo) == d && length(log_hi) == d) ||
        throw(DimensionMismatch("lower/upper lengths must match d=$d"))
    all(i -> log_lo[i] <= log_hi[i], 1:d) || throw(ArgumentError("lower must be <= upper"))

    # Prepare base u0 and base parameter vector(s)
    u0_base = u0 isa Vector{Float64} ? copy(u0) : (u0 isa AbstractVector ? Float64.(u0) : pack_state(model, u0))
    N_total_base = sum(u0_base)

    base_pvec = zeros(Float64, length(model.param_names))
    if !isnothing(skyline)
        base_pvec .= skyline.epoch_params[1]
    end
    for (k, v) in pairs(fixed_params)
        idx = _mif2_param_idx(model, k)
        idx > 0 && (base_pvec[idx] = Float64(v))
    end
    base_sky_params = if !isnothing(skyline)
        [copy(ep) for ep in skyline.epoch_params]
    else
        Vector{Float64}[]
    end

    # Validate rho_pulses and case_data bounds upfront (matching run_rb_pf)
    if !isnothing(rho_pulses)
        for rp in rho_pulses
            (length(rp.rho) == 1 || length(rp.rho) == model.n_demes) ||
                throw(DimensionMismatch("RhoSamplePulse rho length ($(length(rp.rho))) must be 1 or model.n_demes ($(model.n_demes))"))
            (tree.t0 - 1e-9 <= rp.time <= tree.tf + 1e-9) ||
                throw(ArgumentError("RhoSamplePulse time ($(rp.time)) lies outside tree span [$(tree.t0), $(tree.tf)]"))
        end
    end
    if !isnothing(case_data)
        (case_data.t_edges[1] >= tree.t0 - 1e-9 && case_data.t_edges[end] <= tree.tf + 1e-9) ||
            throw(ArgumentError("CaseCountData span [$(case_data.t_edges[1]), $(case_data.t_edges[end])] must lie within tree span [$(tree.t0), $(tree.tf)]"))
    end

    # Prepare effective tree with epoch / rho / case boundaries injected once
    extra_times = Float64[]
    if !isnothing(skyline)
        append!(extra_times, skyline.change_times)
    end
    if !isnothing(rho_pulses)
        for rp in rho_pulses
            push!(extra_times, rp.time)
        end
    end
    if !isnothing(case_data)
        append!(extra_times, case_data.t_edges)
    end
    tree_eff = isempty(extra_times) ? tree : inject_epoch_events(tree, extra_times)
    n_ev = length(tree_eff.events)

    # Precompute event metadata (epoch, rho pulse, case bin, perturbation scale)
    ev_epoch = isnothing(skyline) ? ones(Int, n_ev) :
        [_mif2_skyline_epoch_idx(skyline, ev.tbeg) for ev in tree_eff.events]
    ev_dt = [max(0.0, ev.tend - ev.tbeg) for ev in tree_eff.events]
    n_informative = count(i -> ev_dt[i] > 1e-12 ||
        tree_eff.events[i].type in (MGP_BRANCH, MGP_TERMINAL_SAMPLE, MGP_INLINE_SAMPLE), 1:n_ev)
    n_steps = max(1, n_informative)
    mean_dt = max(1e-12, (tree_eff.tf - tree_eff.t0) / n_steps)

    # Precompute per-event perturbation scale factor
    ev_pert_mult = zeros(Float64, n_ev)
    ev_step_idx = zeros(Int, n_ev)
    step_ctr = 0
    for i in 1:n_ev
        ev = tree_eff.events[i]
        is_inf = (ev_dt[i] > 1e-12) || (ev.type in (MGP_BRANCH, MGP_TERMINAL_SAMPLE, MGP_INLINE_SAMPLE))
        if is_inf
            step_ctr += 1
            ev_step_idx[i] = step_ctr
            if perturbation_scale === :time
                ev_pert_mult[i] = ev_dt[i] > 1e-12 ? sqrt(ev_dt[i] / mean_dt) : 0.0
            else
                ev_pert_mult[i] = 1.0
            end
        end
    end

    # Optional 1/√(∑ m_i²) normalization so total per-pass log-scale diffusion SD equals rw_sd
    if auto_scale_rw_sd
        sum_w2_all = sum(m * m for m in ev_pert_mult)
        denom_all = sum_w2_all > 0.0 ? sqrt(sum_w2_all) : 1.0
        for i in 1:n_reg
            rw_reg_vec[i] /= denom_all
        end
        for j in 1:n_sky_inf
            ep_j = sky_ep[j]
            sum_w2_ep = 0.0
            for ei in 1:n_ev
                if ev_epoch[ei] == ep_j
                    sum_w2_ep += ev_pert_mult[ei]^2
                end
            end
            denom_ep = sum_w2_ep > 0.0 ? sqrt(sum_w2_ep) : denom_all
            rw_reg_vec[n_reg + j] /= denom_ep
        end
    end

    # Precompute rho-pulse and case-count event indices (identical to _run_rb_pf_core)
    ev_rho_idx = nothing
    ev_rho_is_last = nothing
    ev_rho_end_idx = nothing
    if !isnothing(rho_pulses) && !isempty(rho_pulses)
        ev_rho_idx = zeros(Int, n_ev)
        ev_rho_is_last = falses(n_ev)
        ev_rho_end_idx = zeros(Int, n_ev)
        for (r_i, rp) in enumerate(rho_pulses)
            last_match = 0
            for (ei, ev) in enumerate(tree_eff.events)
                if abs(ev.tbeg - rp.time) <= 1e-9 &&
                   (ev.type == MGP_TERMINAL_SAMPLE || ev.type == MGP_INLINE_SAMPLE || ev.type == MGP_EPOCH)
                    ev_rho_idx[ei] = r_i
                    last_match = ei
                end
            end
            if last_match > 0
                ev_rho_is_last[last_match] = true
            else
                for ei in n_ev:-1:1
                    if abs(tree_eff.events[ei].tend - rp.time) <= 1e-9
                        ev_rho_end_idx[ei] = r_i
                        break
                    end
                end
            end
        end
    end

    ev_in_case = nothing
    ev_case_bin_end = nothing
    if !isnothing(case_data)
        ev_in_case = falses(n_ev)
        ev_case_bin_end = zeros(Int, n_ev)
        edges = case_data.t_edges
        n_bins = length(case_data.counts)
        for b in 1:n_bins
            eb0 = edges[b]; eb1 = edges[b + 1]
            (eb0 >= tree_eff.t0 - 1e-9 && eb1 <= tree_eff.tf + 1e-9) || continue
            last_in_bin = 0
            for (ei, ev) in enumerate(tree_eff.events)
                if ev.tbeg >= eb0 - 1e-9 && ev.tend <= eb1 + 1e-9 &&
                   (ev.tend > ev.tbeg + 1e-12 || ev.tbeg < eb1 - 1e-9 || (b == n_bins && abs(ev.tend - eb1) <= 1e-9))
                    ev_in_case[ei] = true
                    if abs(ev.tend - eb1) <= 1e-9
                        last_in_bin = ei
                    end
                end
            end
            last_in_bin > 0 && (ev_case_bin_end[last_in_bin] = b)
        end
    end

    # Allocate reusable workspace and per-particle parameter buffers
    ws = RBParticleFilterWorkspace(model, tree_eff, Np)
    n_sp = model.n_species
    m_demes = model.n_demes
    inf_idx = model.infected_idx
    n_p = length(model.param_names)

    uninf_idx = 0
    for si in 1:n_sp
        if !(si in inf_idx)
            uninf_idx = si
            break
        end
    end

    # Particle parameter swarm (d × Np) in unconstrained log space + double buffer
    theta_log = Matrix{Float64}(undef, d, Np)
    theta_log_new = Matrix{Float64}(undef, d, Np)
    theta_log_backup = Matrix{Float64}(undef, d, Np)
    pvec_mat = Matrix{Float64}(undef, n_p, Np)
    pvec_mean = copy(base_pvec)
    u0_mean = copy(u0_base)

    init_log = clamp.(log.(Float64.(init_vals)), log_lo, log_hi)
    if isnothing(init_swarm)
        @inbounds for p in 1:Np, j in 1:d
            theta_log[j, p] = init_log[j]
        end
    else
        size(init_swarm) == (d, Np) ||
            throw(DimensionMismatch("init_swarm must have size ($d, $Np), got $(size(init_swarm))"))
        @inbounds for p in 1:Np, j in 1:d
            theta_log[j, p] = clamp(Float64(init_swarm[j, p]), log_lo[j], log_hi[j])
        end
    end

    use_bridge = use_sc_bridge
    # Ensure FS-Markov guide exists when m > 1 and !use_bridge
    if m_demes > 1 && !use_bridge
        if size(ws.lg_probs_buf, 2) < tree_eff.n_lineages
            ws.lg_probs_buf = zeros(Float64, m_demes, tree_eff.n_lineages)
        end
        _ensure_fsmarkov_guide_shape!(ws.lineage_guide, tree_eff)
    end
    if false && length(ws.lineage_guide.target) != n_ev
        ws.lineage_guide = build_fsmarkov_guide(
            tree_eff,
            ones(Float64, m_demes),
            ones(Float64, m_demes, m_demes) .- Matrix{Float64}(I, m_demes, m_demes),
            model.can_sample,
            model.can_branch,
        )
    end

    # Helper: unpack mean log-params into (pvec_mean, sky_mean, u0_mean)
    function _build_mean_state(mean_log::Vector{Float64})
        pvec_mean .= base_pvec
        @inbounds for i in 1:n_reg
            pvec_mean[reg_pidx[i]] = exp(mean_log[i])
        end
        sky_m = if isnothing(skyline)
            nothing
        else
            eps_m = [copy(ep) for ep in base_sky_params]
            @inbounds for ep in eps_m
                for i in 1:n_reg
                    ep[reg_pidx[i]] = exp(mean_log[i])
                end
            end
            @inbounds for j in 1:n_sky_inf
                eps_m[sky_ep[j]][sky_pidx[j]] = exp(mean_log[n_reg + j])
            end
            SkylineSchedule(skyline.change_times, eps_m)
        end
        u0_mean .= u0_base
        if n_u0_inf > 0
            @inbounds for j in 1:n_u0_inf
                u0_mean[u0_sidx[j]] = exp(mean_log[n_reg + n_sky_inf + j])
            end
            if susc_idx > 0
                other = 0.0
                @inbounds for s in 1:n_sp
                    s != susc_idx && (other += u0_mean[s])
                end
                u0_mean[susc_idx] = max(0.0, N_total_base - other)
            end
        end
        return sky_m
    end

    # Helper: sync particle pvec_mat for current epoch `ep_cur`
    function _sync_pvec_mat!(ep_cur::Int)
        if isnothing(skyline)
            @inbounds for p in 1:Np
                for k in 1:n_p
                    pvec_mat[k, p] = base_pvec[k]
                end
                for i in 1:n_reg
                    pvec_mat[reg_pidx[i], p] = exp(theta_log[i, p])
                end
            end
        else
            ep_base = base_sky_params[ep_cur]
            @inbounds for p in 1:Np
                for k in 1:n_p
                    pvec_mat[k, p] = ep_base[k]
                end
                for i in 1:n_reg
                    pvec_mat[reg_pidx[i], p] = exp(theta_log[i, p])
                end
                for j in 1:n_sky_inf
                    if sky_ep[j] == ep_cur
                        pvec_mat[sky_pidx[j], p] = exp(theta_log[n_reg + j, p])
                    end
                end
            end
        end
        return nothing
    end

    log_traces = Matrix{Float64}(undef, Nmif + 1, d)
    traces = Matrix{Float64}(undef, Nmif + 1, d)
    cur_mean_log = vec(mean(theta_log; dims=2))
    log_traces[1, :] .= cur_mean_log
    traces[1, :] .= exp.(cur_mean_log)
    loglik_trace = fill(-Inf, Nmif)
    n_failures = 0

    use_par = parallel && Threads.nthreads() > 1 && Np >= 8
    n_chunks = use_par ? min(Threads.nthreads(), Np) : 1
    chunk_scratches = use_par ? _ensure_thread_scratches!(ws, n_chunks) : nothing
    chunk_stats = use_par ? Vector{NTuple{7, Int}}(undef, n_chunks) : nothing

    X_arr = ws.X_arr; X_new = ws.X_new
    Q_arr = ws.Q_arr; Q_new = ws.Q_new
    logw = ws.logw; w = ws.w; anc = ws.anc
    was_cle = ws.was_cle; was_cle_new = ws.was_cle_new
    flux_arr = ws.flux_arr; flux_new = ws.flux_new
    rho_sampled_k = ws.rho_sampled_k; rho_sampled_new = ws.rho_sampled_new
    log_psi = ws.log_psi; log_psi_new = ws.log_psi_new
    tr_rx_indices = ws.tr_rx_indices

    # Track active epoch indices for skyline perturbation gating
    sky_ep_by_dim = sky_ep

    # Main IF2 cooling loop
    for iter in 1:Nmif
        theta_log_backup .= theta_log
        sky_mean = _build_mean_state(cur_mean_log)

        # Build iteration-level guide at the current swarm mean (unbiased telescoping twist)
        mg = if use_bridge
            try
                build_sc_bridge_guide(
                    model, tree_eff, u0_mean,
                    isnothing(sky_mean) ? pvec_mean : nothing;
                    skyline=sky_mean,
                    bridge_mode=sc_bridge_mode,
                    bridge_strength=sc_bridge_strength,
                    use_lineage_twist=sc_use_lineage_twist,
                    use_dem_twist=sc_use_dem_twist,
                )
            catch
                nothing
            end
        else
            nothing
        end

        lg = if !isnothing(mg)
            mg
        elseif m_demes > 1
            pvec_lg = isnothing(sky_mean) ? pvec_mean : sky_mean.epoch_params[1]
            update_model_fsmarkov_guide!(ws.lineage_guide, ws.lg_probs_buf, model, tree_eff, pvec_lg)
        else
            nothing
        end

        # Initial-value parameter (ivp) perturbation at t0 (+ initial regular dispersion on iter 1)
        cool0 = _mif2_cooling_factor(iter, 0, n_steps, cooling_type, cooling_fraction_50)
        if n_u0_inf > 0
            @inbounds for p in 1:Np, j in 1:n_u0_inf
                sd_j = rw_ivp_vec[j] * cool0
                if sd_j > 0.0
                    idx_d = n_reg + n_sky_inf + j
                    theta_log[idx_d, p] = clamp(theta_log[idx_d, p] + sd_j * randn(rng),
                                                log_lo[idx_d], log_hi[idx_d])
                end
            end
        end
        # On iteration 1 (or if init_swarm was a point mass), apply one initial regular perturbation
        # at t0 so particle diversity exists immediately at the first event
        if iter == 1 && isnothing(init_swarm)
            @inbounds for p in 1:Np, j in 1:(n_reg + n_sky_inf)
                sd_j = rw_reg_vec[j] * cool0
                if sd_j > 0.0
                    theta_log[j, p] = clamp(theta_log[j, p] + sd_j * randn(rng),
                                            log_lo[j], log_hi[j])
                end
            end
        end

        # Initialize particle epidemic states X_arr from u0_base + each particle's ivp parameters
        @inbounds for p in 1:Np
            for s in 1:n_sp
                X_arr[s, p] = u0_base[s]
            end
            if n_u0_inf > 0
                for j in 1:n_u0_inf
                    val_j = exp(theta_log[n_reg + n_sky_inf + j, p])
                    X_arr[u0_sidx[j], p] = (mode === :exact_jump || (mode === :hybrid && val_j < hybrid_threshold)) ?
                        max(1.0, round(val_j)) : val_j
                end
                if susc_idx > 0
                    other = 0.0
                    for s in 1:n_sp
                        s != susc_idx && (other += X_arr[s, p])
                    end
                    X_arr[susc_idx, p] = max(0.0, N_total_base - other)
                end
            end
            logw[p] = 0.0
            log_psi[p] = 0.0
            was_cle[p] = false
            flux_arr[p] = 0.0
        end
        fill!(Q_arr, m_demes == 1 ? 1.0 : 0.0)
        !isnothing(rho_pulses) && fill!(rho_sampled_k, 0.0)

        part_rngs = parallel ? _ensure_particle_rngs!(ws, Np, rand(rng, UInt64)) : nothing
        iter_ll = 0.0
        collapsed = false

        for ev_i in 1:n_ev
            ev = tree_eff.events[ev_i]
            ep_cur = ev_epoch[ev_i]
            mult_i = ev_pert_mult[ev_i]

            # Parameter random-walk perturbation before propagating over event ev_i
            if mult_i > 0.0
                cool_i = _mif2_cooling_factor(iter, ev_step_idx[ev_i], n_steps, cooling_type, cooling_fraction_50)
                scale_i = cool_i * mult_i
                @inbounds for p in 1:Np
                    for j in 1:n_reg
                        sd_j = rw_reg_vec[j] * scale_i
                        if sd_j > 0.0
                            theta_log[j, p] = clamp(theta_log[j, p] + sd_j * randn(rng),
                                                    log_lo[j], log_hi[j])
                        end
                    end
                    for j in 1:n_sky_inf
                        if sky_ep_by_dim[j] == ep_cur
                            idx_d = n_reg + j
                            sd_j = rw_reg_vec[idx_d] * scale_i
                            if sd_j > 0.0
                                theta_log[idx_d, p] = clamp(theta_log[idx_d, p] + sd_j * randn(rng),
                                                            log_lo[idx_d], log_hi[idx_d])
                            end
                        end
                    end
                end
            end

            _sync_pvec_mat!(ep_cur)

            r_idx = isnothing(ev_rho_idx) ? 0 : ev_rho_idx[ev_i]
            r_last = isnothing(ev_rho_is_last) ? false : ev_rho_is_last[ev_i]
            r_end = isnothing(ev_rho_end_idx) ? 0 : ev_rho_end_idx[ev_i]
            c_in = isnothing(ev_in_case) ? false : ev_in_case[ev_i]
            c_end = isnothing(ev_case_bin_end) ? 0 : ev_case_bin_end[ev_i]
            is_last = (ev_i == n_ev)

            if use_par
                _dispatch_particle_chunks!(
                    Np, n_chunks, chunk_stats, chunk_scratches,
                    ev_i, ev, is_last, model, pvec_mat, X_arr, Q_arr, logw, log_psi, was_cle,
                    flux_arr, rho_sampled_k,
                    tr_rx_indices, uninf_idx, nothing, lg, mg, nothing, false,
                    rng, part_rngs,
                    mode, hybrid_threshold, 0.0, dt_max, n_cle_substeps,
                    rho_pulses, r_idx, r_last, r_end, case_data, c_in, c_end, false,
                )
            else
                _propagate_particle_chunk!(
                    1, Np, ev_i, ev, is_last, model, pvec_mat, X_arr, Q_arr, logw, log_psi, was_cle,
                    flux_arr, rho_sampled_k,
                    tr_rx_indices, uninf_idx, nothing, lg, mg, nothing, false,
                    ws.serial_scratch, rng, part_rngs,
                    mode, hybrid_threshold, 0.0, dt_max, n_cle_substeps,
                    rho_pulses, r_idx, r_last, r_end, case_data, c_in, c_end, false,
                )
            end

            lse = _pf_logsumexp(@view logw[1:Np])
            if !isfinite(lse)
                collapsed = true
                break
            end

            sw2 = 0.0
            @inbounds for p in 1:Np
                wp = exp(logw[p] - lse)
                w[p] = wp
                sw2 += wp * wp
            end
            ess = 1.0 / sw2

            in_mid_rho = (r_idx > 0 && !r_last)
            is_inf_ev = (ev_pert_mult[ev_i] > 0.0) ||
                        (ev.type in (MGP_BRANCH, MGP_TERMINAL_SAMPLE, MGP_INLINE_SAMPLE))
            do_resamp = if is_last
                true
            elseif in_mid_rho
                false
            elseif resample_threshold >= 1.0
                is_inf_ev || (ess < 0.9999 * Np)
            else
                ess < resample_threshold * Np
            end

            if do_resamp
                iter_ll += lse - log(Np)
                u0_r = rand(rng)
                _pf_systematic_resample!(anc, w, u0_r)
                active_slots = ev.active_slots
                n_act = length(active_slots)
                @inbounds for p in 1:Np
                    a = anc[p]
                    for j in 1:d
                        theta_log_new[j, p] = theta_log[j, a]
                    end
                    if !is_last
                        was_cle_new[p] = was_cle[a]
                        flux_new[p] = flux_arr[a]
                        log_psi_new[p] = log_psi[a]
                        for k in 1:m_demes
                            rho_sampled_new[k, p] = rho_sampled_k[k, a]
                        end
                        for i in 1:n_sp
                            X_new[i, p] = X_arr[i, a]
                        end
                        if m_demes > 1
                            for j in 1:n_act
                                sl = active_slots[j]
                                for k in 1:m_demes
                                    Q_new[k, sl, p] = Q_arr[k, sl, a]
                                end
                            end
                        end
                    end
                end
                theta_log, theta_log_new = theta_log_new, theta_log
                if !is_last
                    X_arr, X_new = X_new, X_arr
                    if m_demes > 1
                        Q_arr, Q_new = Q_new, Q_arr
                    end
                    was_cle, was_cle_new = was_cle_new, was_cle
                    flux_arr, flux_new = flux_new, flux_arr
                    log_psi, log_psi_new = log_psi_new, log_psi
                    rho_sampled_k, rho_sampled_new = rho_sampled_new, rho_sampled_k
                    fill!(logw, 0.0)
                end
            end
        end

        if collapsed
            n_failures += 1
            theta_log .= theta_log_backup
            loglik_trace[iter] = -Inf
        else
            loglik_trace[iter] = iter_ll
            @inbounds for j in 1:d
                s = 0.0
                for p in 1:Np
                    s += theta_log[j, p]
                end
                cur_mean_log[j] = s / Np
            end
        end
        log_traces[iter + 1, :] .= cur_mean_log
        traces[iter + 1, :] .= exp.(cur_mean_log)
    end

    rt_mif = (time_ns() - t_start) / 1e9

    # Final unperturbed likelihood evaluation at the MLE (pomp::pfilter convention)
    t_eval_start = time_ns()
    eval_lls = Float64[]
    if n_eval > 0
        sky_final = _build_mean_state(cur_mean_log)
        u0_eval = copy(u0_mean)
        if n_u0_inf > 0
            need_int_eval = (mode === :exact_jump) ||
                (mode === :hybrid && any(k -> u0_eval[k] < hybrid_threshold, model.infected_idx))
            if need_int_eval
                @inbounds for j in 1:n_u0_inf
                    u0_eval[u0_sidx[j]] = max(1.0, round(u0_eval[u0_sidx[j]]))
                end
                if susc_idx > 0
                    other = 0.0
                    @inbounds for s in 1:n_sp
                        s != susc_idx && (other += u0_eval[s])
                    end
                    u0_eval[susc_idx] = max(0.0, round(N_total_base - other))
                end
            end
        end
        mg_final = if use_bridge
            try
                build_sc_bridge_guide(
                    model, tree_eff, u0_eval,
                    isnothing(sky_final) ? pvec_mean : nothing;
                    skyline=sky_final,
                    bridge_mode=sc_bridge_mode,
                    bridge_strength=sc_bridge_strength,
                    use_lineage_twist=sc_use_lineage_twist,
                    use_dem_twist=sc_use_dem_twist,
                )
            catch
                nothing
            end
        else
            nothing
        end
        ws_eval = Np_eval == Np ? ws : RBParticleFilterWorkspace(model, tree_eff, Np_eval)
        sizehint!(eval_lls, n_eval)
        for _ in 1:n_eval
            r_ev = run_rb_pf(
                model, tree_eff, u0_eval,
                isnothing(sky_final) ? pvec_mean : nothing;
                Np=Np_eval,
                mode=mode,
                hybrid_threshold=hybrid_threshold,
                dt_max=dt_max,
                n_cle_substeps=n_cle_substeps,
                resample_threshold=0.5,
                parallel=parallel,
                record_ess=false,
                skyline=sky_final,
                rho_pulses=rho_pulses,
                case_data=case_data,
                _tree_prepared=true,
                workspace=ws_eval,
                sc_guide=mg_final,
                rng=rng,
            )
            push!(eval_lls, r_ev.loglik)
        end
    end
    eval_ll, eval_se = _mif2_logmeanexp_se(eval_lls)
    rt_eval = (time_ns() - t_eval_start) / 1e9

    return MIF2Result(
        exp.(cur_mean_log),
        copy(cur_mean_log),
        param_names,
        traces,
        log_traces,
        loglik_trace,
        eval_ll,
        eval_se,
        eval_lls,
        copy(theta_log),
        n_failures,
        rt_mif,
        rt_eval,
        Nmif,
        Np,
        cooling_type,
        cooling_fraction_50,
    )
end

function run_mif2(
    model::StochasticPhyloModel,
    tree::PhyloTree,
    u0,
    fixed_params::NamedTuple,
    infer_params::Vector{Symbol},
    init_vals::AbstractVector{<:Real};
    t0::Real=0.0,
    tf::Union{Nothing, Real}=nothing,
    kwargs...
)
    mt = mgp_tree(tree; t0=t0, tf=tf)
    return run_mif2(model, mt, u0, fixed_params, infer_params, init_vals; kwargs...)
end

"""
    run_mif2_multistart(model, tree, u0, fixed_params, infer_params, init_starts;
                        parallel_starts=true, rng=Random.default_rng(), kwargs...) -> MIF2MultiStartResult

Run multiple independent [`run_mif2`](@ref) searches from a collection of dispersed initial
parameter vectors (`Vector{<:AbstractVector{<:Real}}` or `d × n_starts` matrix), returning the
highest-likelihood MLE (`best`) alongside all individual start results.
"""
function run_mif2_multistart(
    model::StochasticPhyloModel,
    tree::MGPTree,
    u0,
    fixed_params::NamedTuple,
    infer_params::Vector{Symbol},
    init_starts;
    parallel_starts::Bool=true,
    rng::AbstractRNG=Random.default_rng(),
    kwargs...
)
    t0_ns = time_ns()
    starts = if init_starts isa AbstractMatrix{<:Real}
        [Float64.(init_starts[:, j]) for j in 1:size(init_starts, 2)]
    else
        [Float64.(v) for v in init_starts]
    end
    n_s = length(starts)
    n_s >= 1 || throw(ArgumentError("init_starts must contain at least one starting point"))

    seeds = [rand(rng, UInt64) for _ in 1:n_s]
    results = Vector{MIF2Result}(undef, n_s)

    if parallel_starts && Threads.nthreads() > 1 && n_s > 1
        Threads.@threads :dynamic for s in 1:n_s
            results[s] = run_mif2(model, tree, u0, fixed_params, infer_params, starts[s];
                                  rng=StableRNG(seeds[s]), kwargs...)
        end
    else
        for s in 1:n_s
            results[s] = run_mif2(model, tree, u0, fixed_params, infer_params, starts[s];
                                  rng=StableRNG(seeds[s]), kwargs...)
        end
    end

    best_idx = 1
    best_ll = -Inf
    for s in 1:n_s
        ll_s = isfinite(results[s].eval_loglik) ? results[s].eval_loglik :
               (isempty(results[s].loglik_trace) ? -Inf : results[s].loglik_trace[end])
        if ll_s > best_ll
            best_ll = ll_s
            best_idx = s
        end
    end

    rt = (time_ns() - t0_ns) / 1e9
    return MIF2MultiStartResult(results[best_idx], best_idx, results, rt)
end

function run_mif2_multistart(
    model::StochasticPhyloModel,
    tree::PhyloTree,
    u0,
    fixed_params::NamedTuple,
    infer_params::Vector{Symbol},
    init_starts;
    t0::Real=0.0,
    tf::Union{Nothing, Real}=nothing,
    kwargs...
)
    mt = mgp_tree(tree; t0=t0, tf=tf)
    return run_mif2_multistart(model, mt, u0, fixed_params, infer_params, init_starts; kwargs...)
end

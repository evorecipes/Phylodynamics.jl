# ==============================================================================
# skyline_island.jl
# Piecewise-Constant Skyline Structured Island Model with GMRF Smoothing Prior,
# Forward/Backward Migration Parameterisation, Exact :MASCOT / :PL2 Likelihoods,
# ForwardDiff L-BFGS Optimisation, and Van Loan CTMC Branch Jump Mapping.
# ==============================================================================

"""
    gen_skyline_island_model(demes::Vector{String}, n_epochs::Int=6; xF::Float64=1e4, rate_mode::Symbol=:forward) -> Function

Generate a piecewise-constant skyline structured island demographic process
`dm(theta, x0=nothing, t0=0.0, t1=1.0; res=max(60, 10 * n_epochs)) -> TFGY{T}`.
Supports generic element types `T <: Real` (including `ForwardDiff.Dual`).

Divides the reverse-time interval `[t0, t1]` into `n_epochs` equal-width epochs where
`e = 1` is the most recent epoch `[t1 - dt, t1]` (height `[0, dt]`) and `e = n_epochs`
is the oldest epoch `[t0, t0 + dt]`.

`theta` provides effective population sizes `"Ne\$(k)_\$(e)"` for deme `k in 1:m`,
epoch `e in 1:n_epochs` (falling back to `"Ne\$(k)"` if epoch-specific keys are omitted).

Migration rate parameterisation is controlled by `rate_mode`:
- `:forward` (default, matching BEAST 2 MASCOT-Skyline): `theta["f\$(a)\$(b)"]` is the
  constant forward-in-time per-lineage migration rate ``f_{a \\to b}``, setting
  ``G[a, b](t) = Y[a](t) \\cdot f_{a \\to b}`` so the backward-in-time lineage rate is
  ``G[a, b](t) / Y[b](t) = f_{a \\to b} \\cdot N_{e,a}(t) / N_{e,b}(t)``.
- `:backward` (matching [`gen_island_model`](@ref)): `theta["mu\$(l)\$(k)"]` is the
  constant backward-in-time lineage migration rate ``\\mu_{l \\to k}`` (forward ``k \\to l``),
  setting ``G[k, l](t) = Y[l](t) \\cdot \\mu_{l \\to k}``.
"""
function gen_skyline_island_model(
    demes::Vector{String},
    n_epochs::Int = 6;
    xF::Float64 = 1e4,
    rate_mode::Symbol = :forward
)
    n_epochs >= 1 || throw(ArgumentError("n_epochs must be >= 1, got $n_epochs"))
    rate_mode in (:forward, :backward) ||
        throw(ArgumentError("rate_mode must be :forward or :backward, got :$rate_mode"))
    m = length(demes)
    default_res = max(60, 10 * n_epochs)

    function dm_skyline(
        theta::AbstractDict{<:AbstractString,VT},
        x0 = nothing,
        t0::Real = 0.0,
        t1::Real = 1.0;
        res::Int = default_res
    ) where {VT<:Real}
        res >= 2 || throw(ArgumentError("res must be >= 2, got $res"))
        T = promote_type(Float64, VT)
        times = collect(reverse(range(Float64(t0), Float64(t1); length=res)))
        z_T = zero(T)
        ne_floor = T(1e-8)
        xF_T = T(xF)
        half_xF2 = T(xF * xF / 2.0)

        F_ep = Vector{Matrix{T}}(undef, n_epochs)
        G_ep = Vector{Matrix{T}}(undef, n_epochs)
        Y_ep = Vector{Vector{T}}(undef, n_epochs)

        for e in 1:n_epochs
            b = zeros(T, m, m)
            y = zeros(T, m)
            for k in 1:m
                ne_raw = T(get(theta, "Ne$(k)_$(e)", get(theta, "Ne$(k)", one(T))))
                nek = _primal_val(ne_raw) > 1e-8 ? ne_raw : ne_floor
                b[k, k] = nek * half_xF2
                y[k] = nek * xF_T
            end
            g = zeros(T, m, m)
            if rate_mode === :forward
                for a in 1:m, b_idx in 1:m
                    if a != b_idx
                        fab = T(get(theta, "f$(a)$(b_idx)", get(theta, "f_$(a)_$(b_idx)", z_T)))
                        g[a, b_idx] = y[a] * (_primal_val(fab) > 0.0 ? fab : z_T)
                    end
                end
            else
                for k in 1:m, l in 1:m
                    if k != l
                        mukl = T(get(theta, "mu$(l)$(k)", get(theta, "mu_$(l)_$(k)", z_T)))
                        g[k, l] = y[l] * (_primal_val(mukl) > 0.0 ? mukl : z_T)
                    end
                end
            end
            F_ep[e] = b
            G_ep[e] = g
            Y_ep[e] = y
        end

        Fs = Vector{Matrix{T}}(undef, res)
        Gs = Vector{Matrix{T}}(undef, res)
        Ys = Vector{Vector{T}}(undef, res)
        deaths = [zeros(T, m) for _ in 1:res]

        for i in 1:res
            frac = (i - 0.5) / res
            e = clamp(floor(Int, frac * n_epochs) + 1, 1, n_epochs)
            Fs[i] = F_ep[e]
            Gs[i] = G_ep[e]
            Ys[i] = Y_ep[e]
        end

        return TFGY{T}(times, Fs, Gs, Ys, deaths, copy(demes))
    end
    return dm_skyline
end

"""
    SkylineIslandFit

Result from [`skyline_island_ml`](@ref), containing fitted piecewise-constant skyline
effective population sizes ``N_{e,k}(t)``, migration rates (`f_fwd`, `mu_back`),
GMRF log-prior and log-posterior, geometric-mean `ne_geom_mean`, epoch-level `skyline_df`,
forward-backward ancestral character estimates (`ace`, `bdt`, `root_probs`), and
`expected_jumps`.
"""
struct SkylineIslandFit
    coef::Dict{String,Float64}
    logcoef::Vector{Float64}
    param_names::Vector{String}
    loglik::Float64
    logprior::Float64
    logpost::Float64
    demes::Vector{String}
    n_epochs::Int
    rate_mode::Symbol
    epoch_edges::Vector{Float64}
    ne_matrix::Matrix{Float64}
    ne_geom_mean::Vector{Float64}
    f_fwd::Matrix{Float64}
    mu_back::Matrix{Float64}
    skyline_df::DataFrame
    ace::DataFrame
    bdt::DatedTree
    expected_jumps::Matrix{Float64}
    root_probs::Vector{Float64}
end

"""
    skyline_island_ml(tree_in::PhyloTree; n_epochs=6, delimiter="_", index=nothing, regex=nothing,
                      likelihood=:SC, rate_mode=:forward,
                      prior=(log_ne_mean=1.0, log_ne_sd=2.0, gmrf_sd=0.5, log_rate_mean=-2.3, log_rate_sd=1.25),
                      minBL=1e-6, step_size_res=4, maxiters=250, use_autodiff=true,
                      conditioned_ace=true, jump_method=:vanloan) -> SkylineIslandFit

Maximum a posteriori (or maximum likelihood when `prior=nothing`) inference of a
piecewise-constant skyline structured island model with a first-order GMRF random-walk
smoothness prior on ``\\log N_{e,k}(t)`` and constant forward (or backward) migration rates.

Warm-starts cleanly through nested submodels:
1. Constant ``N_e`` with equal migration rates (`m + 1` parameters),
2. Constant ``N_e`` with asymmetric migration rates (`m + m(m-1)` parameters),
3. Full skyline ``N_e(t)`` with asymmetric migration rates (`m * n_epochs + m(m-1)` parameters)
   optimised via `Fminbox(LBFGS())` with exact `ForwardDiff` gradients when `use_autodiff=true`.
"""
function skyline_island_ml(
    tree_in::PhyloTree;
    n_epochs::Int = 6,
    delimiter::String = "_",
    index::Union{Nothing,Int} = nothing,
    regex::Union{Nothing,Regex} = nothing,
    likelihood::Symbol = :SC,
    rate_mode::Symbol = :forward,
    prior = (log_ne_mean = 1.0, log_ne_sd = 2.0, gmrf_sd = 0.5, log_rate_mean = -2.3, log_rate_sd = 1.25),
    minBL::Float64 = 1e-6,
    step_size_res::Real = 4,
    maxiters::Int = 250,
    use_autodiff::Bool = true,
    conditioned_ace::Bool = true,
    jump_method::Symbol = :vanloan
)::SkylineIslandFit
    n_epochs >= 1 || throw(ArgumentError("n_epochs must be >= 1, got $n_epochs"))
    rate_mode in (:forward, :backward) ||
        throw(ArgumentError("rate_mode must be :forward or :backward, got :$rate_mode"))
    jump_method in (:vanloan, :endpoint) ||
        throw(ArgumentError("jump_method must be :vanloan or :endpoint, got :$jump_method"))

    bt = collapse_singletons(tree_in)
    tts = tips2states(bt.tip_label; delimiter=delimiter, index=index, regex=regex)
    demes = tts.demes
    m = tts.m
    bdt = DatedTree(bt; sampleStates=tts.ssts, demes=demes, minEdgeLength=minBL)

    t1 = bdt.maxSampleTime
    t0 = t1 - bdt.maxHeight - 1e-6 * max(1.0, bdt.maxHeight)
    precomp = _phyland_precompute_events(bdt)

    dm_const = gen_skyline_island_model(demes, 1; rate_mode=rate_mode)
    dm_sky = gen_skyline_island_model(demes, n_epochs; rate_mode=rate_mode)
    sky_res = max(60, 10 * n_epochs)

    n_ne_full = m * n_epochs
    rate_pairs = [(a, b) for a in 1:m for b in 1:m if a != b]
    n_mig = length(rate_pairs)

    lb_ne, ub_ne = -5.0, 8.0
    lb_rate, ub_rate = -12.0, 3.0

    use_prior = prior !== nothing
    p_ne_mean = use_prior ? Float64(prior.log_ne_mean) : 1.0
    p_ne_sd = use_prior ? Float64(prior.log_ne_sd) : 2.0
    p_gmrf_sd = use_prior ? Float64(prior.gmrf_sd) : 0.5
    p_rate_mean = use_prior ? Float64(prior.log_rate_mean) : -2.3
    p_rate_sd = use_prior ? Float64(prior.log_rate_sd) : 1.25

    c_ne1 = -0.5 * log(2.0 * pi) - log(p_ne_sd)
    inv_v_ne1 = 1.0 / (p_ne_sd * p_ne_sd)
    c_gmrf = -0.5 * log(2.0 * pi) - log(p_gmrf_sd)
    inv_v_gmrf = 1.0 / (p_gmrf_sd * p_gmrf_sd)
    c_rate = -0.5 * log(2.0 * pi) - log(p_rate_sd)
    inv_v_rate = 1.0 / (p_rate_sd * p_rate_sd)

    function log_prior_const(log_ne::AbstractVector{T}, log_rates::AbstractVector{T}; rate_mult::Int = 1) where {T<:Real}
        !use_prior && return zero(T)
        lp = zero(T)
        for k in 1:m
            d = log_ne[k] - p_ne_mean
            lp += c_ne1 - 0.5 * d * d * inv_v_ne1
        end
        for lr in log_rates
            d = lr - p_rate_mean
            lp += rate_mult * (c_rate - 0.5 * d * d * inv_v_rate)
        end
        return lp
    end

    function log_prior_full(log_par::AbstractVector{T}) where {T<:Real}
        !use_prior && return zero(T)
        lp = zero(T)
        for k in 1:m
            base = (k - 1) * n_epochs
            d1 = log_par[base + 1] - p_ne_mean
            lp += c_ne1 - 0.5 * d1 * d1 * inv_v_ne1
            for e in 2:n_epochs
                dg = log_par[base + e] - log_par[base + e - 1]
                lp += c_gmrf - 0.5 * dg * dg * inv_v_gmrf
            end
        end
        for idx in (n_ne_full + 1):(n_ne_full + n_mig)
            dr = log_par[idx] - p_rate_mean
            lp += c_rate - 0.5 * dr * dr * inv_v_rate
        end
        return lp
    end

    function unpack_const(log_ne::AbstractVector{T}, log_rates::AbstractVector{T}) where {T<:Real}
        d = Dict{String,T}()
        lo_n, hi_n = T(lb_ne), T(ub_ne)
        lo_r, hi_r = T(lb_rate), T(ub_rate)
        for k in 1:m
            d["Ne$(k)_1"] = exp(clamp(log_ne[k], lo_n, hi_n))
        end
        for (idx, (a, b)) in enumerate(rate_pairs)
            rval = exp(clamp(log_rates[idx], lo_r, hi_r))
            if rate_mode === :forward
                d["f$(a)$(b)"] = rval
            else
                d["mu$(a)$(b)"] = rval
            end
        end
        return d
    end

    function unpack_full(log_par::AbstractVector{T}) where {T<:Real}
        d = Dict{String,T}()
        lo_n, hi_n = T(lb_ne), T(ub_ne)
        lo_r, hi_r = T(lb_rate), T(ub_rate)
        for k in 1:m
            base = (k - 1) * n_epochs
            for e in 1:n_epochs
                d["Ne$(k)_$(e)"] = exp(clamp(log_par[base + e], lo_n, hi_n))
            end
        end
        for (idx, (a, b)) in enumerate(rate_pairs)
            rval = exp(clamp(log_par[n_ne_full + idx], lo_r, hi_r))
            if rate_mode === :forward
                d["f$(a)$(b)"] = rval
            else
                d["mu$(a)$(b)"] = rval
            end
        end
        return d
    end

    # Constant-Ne fast path via mascot_colik when likelihood === :MASCOT
    function eval_const_ll(log_ne::AbstractVector{T}, log_rates::AbstractVector{T}, ssr::Real) where {T<:Real}
        if likelihood === :MASCOT
            lo_n, hi_n = T(lb_ne), T(ub_ne)
            lo_r, hi_r = T(lb_rate), T(ub_rate)
            Ne_vec = [exp(clamp(log_ne[k], lo_n, hi_n)) for k in 1:m]
            m_back = zeros(T, m, m)
            for (idx, (a, b)) in enumerate(rate_pairs)
                rval = exp(clamp(log_rates[idx], lo_r, hi_r))
                if rate_mode === :forward
                    # forward a -> b corresponds to backward b -> a = f_{a->b} * Ne_a / Ne_b
                    m_back[b, a] = rval * (Ne_vec[a] / Ne_vec[b])
                else
                    m_back[a, b] = rval
                end
            end
            return mascot_colik(
                bdt, Ne_vec, m_back;
                eventTimes=precomp.eventTimes,
                extantAtEvent_list=precomp.extantAtEvent_list,
                nodesAtHeight=precomp.nodesAtHeight
            )
        end
        th = unpack_const(log_ne, log_rates)
        tfgy = dm_const(th, nothing, t0, t1; res=10)
        return _colik_pik_fgy_typed(
            bdt, tfgy;
            timeOfOriginBoundaryCondition=true,
            maxHeight=Inf,
            forgiveAgtY=1.0,
            AgtY_penalty=0.0,
            step_size_res=ssr,
            likelihood=likelihood,
            eventTimes=precomp.eventTimes,
            extantAtEvent_list=precomp.extantAtEvent_list,
            nodesAtHeight=precomp.nodesAtHeight
        )
    end

    function eval_sky_ll(log_par::AbstractVector{T}, ssr::Real) where {T<:Real}
        th = unpack_full(log_par)
        tfgy = dm_sky(th, nothing, t0, t1; res=sky_res)
        return _colik_pik_fgy_typed(
            bdt, tfgy;
            timeOfOriginBoundaryCondition=true,
            maxHeight=Inf,
            forgiveAgtY=1.0,
            AgtY_penalty=0.0,
            step_size_res=ssr,
            likelihood=likelihood,
            eventTimes=precomp.eventTimes,
            extantAtEvent_list=precomp.extantAtEvent_list,
            nodesAtHeight=precomp.nodesAtHeight
        )
    end

    function _run_box_lbfgs(obj, lb, ub, x0; iters::Int, outer::Int = 2, nm_fallback::Int = 300)
        x_start = clamp.(copy(x0), lb .+ 1e-3, ub .- 1e-3)
        npar = length(x_start)
        best_x = copy(x_start)
        best_v = Float64(obj(best_x))

        chunk_sz = min(npar, 10)
        ad_cfg = use_autodiff ? ForwardDiff.GradientConfig(obj, x_start, ForwardDiff.Chunk{chunk_sz}()) : nothing
        ad_res = use_autodiff ? ForwardDiff.DiffResults.GradientResult(x_start) : nothing

        function fd_grad!(G::AbstractVector{Float64}, x::AbstractVector{Float64})
            h = 1e-5
            xp = copy(x)
            xm = copy(x)
            for i in 1:npar
                si = max(1e-7, min(h, 0.5 * (ub[i] - x[i]), 0.5 * (x[i] - lb[i])))
                xp[i] = x[i] + si
                xm[i] = x[i] - si
                gi = (Float64(obj(xp)) - Float64(obj(xm))) / (2.0 * si)
                G[i] = isfinite(gi) ? gi : 0.0
                xp[i] = x[i]
                xm[i] = x[i]
            end
            return G
        end

        function fg!(F, G, x)
            if G !== nothing
                if use_autodiff
                    try
                        ForwardDiff.gradient!(ad_res, obj, x, ad_cfg)
                        val = Float64(ForwardDiff.DiffResults.value(ad_res))
                        grad = ForwardDiff.DiffResults.gradient(ad_res)
                        if isfinite(val) && all(isfinite, grad)
                            G .= grad
                            return F !== nothing ? val : nothing
                        end
                    catch
                        # Fall back to finite differences
                    end
                end
                val = Float64(obj(x))
                fd_grad!(G, x)
                return F !== nothing ? (isfinite(val) ? val : 1e12) : nothing
            end
            if F !== nothing
                val = Float64(obj(x))
                return isfinite(val) ? val : 1e12
            end
            return nothing
        end

        try
            opt = optimize(
                Optim.NLSolversBase.only_fg!(fg!),
                lb, ub, x_start,
                Fminbox(LBFGS()),
                Optim.Options(iterations=iters, outer_iterations=outer, f_reltol=1e-6, g_tol=1e-4)
            )
            cand_x = clamp.(Optim.minimizer(opt), lb, ub)
            cand_v = Float64(obj(cand_x))
            if isfinite(cand_v) && cand_v < best_v
                best_x = cand_x
                best_v = cand_v
            end
        catch
            opt_fb = optimize(x -> Float64(obj(x)), x_start, NelderMead(), Optim.Options(iterations=nm_fallback))
            cand_x = clamp.(Optim.minimizer(opt_fb), lb, ub)
            cand_v = Float64(obj(cand_x))
            if isfinite(cand_v) && cand_v < best_v
                best_x = cand_x
                best_v = cand_v
            end
        end
        return best_x, best_v
    end

    # Stage 1: Constant-Ne, equal migration rate MAP warm start (m + 1 params)
    Ne0 = clamp(bdt.maxHeight / (2.0 * max(1, m)), 0.5, 50.0)
    log_r0 = use_prior ? clamp(p_rate_mean, -8.0, 0.5) : log(0.05)

    if n_mig > 0
        lb_s1 = vcat(fill(lb_ne, m), [lb_rate])
        ub_s1 = vcat(fill(ub_ne, m), [ub_rate])
        x0_s1 = vcat(fill(log(Ne0), m), [log_r0])

        function nobj_s1(x::AbstractVector{T}) where {T<:Real}
            lne = view(x, 1:m)
            lr_vec = fill(x[m + 1], n_mig)
            ll = eval_const_ll(lne, lr_vec, min(step_size_res, 4))
            !isfinite(_primal_val(ll)) && return T(1e12)
            return -(ll + log_prior_const(lne, view(x, (m + 1):(m + 1)); rate_mult=n_mig))
        end

        opt_s1_nm = optimize(x -> Float64(nobj_s1(x)), x0_s1, NelderMead(), Optim.Options(iterations=400))
        x_s1_nm = clamp.(Optim.minimizer(opt_s1_nm), lb_s1, ub_s1)
        x_s1, _ = _run_box_lbfgs(nobj_s1, lb_s1, ub_s1, x_s1_nm; iters=min(50, maxiters), outer=1)

        # Stage 2: Constant-Ne, asymmetric migration rate MAP warm start (try both Stage-1 and mean-Ne starts)
        lb_s2 = vcat(fill(lb_ne, m), fill(lb_rate, n_mig))
        ub_s2 = vcat(fill(ub_ne, m), fill(ub_rate, n_mig))
        x0_s2a = vcat(x_s1[1:m], fill(x_s1[m + 1], n_mig))
        x0_s2b = vcat(fill(mean(view(x_s1, 1:m)), m), fill(x_s1[m + 1], n_mig))

        function nobj_s2(x::AbstractVector{T}) where {T<:Real}
            lne = view(x, 1:m)
            lrs = view(x, (m + 1):(m + n_mig))
            ll = eval_const_ll(lne, lrs, min(step_size_res, 4))
            !isfinite(_primal_val(ll)) && return T(1e12)
            return -(ll + log_prior_const(lne, lrs; rate_mult=1))
        end

        x_s2a, v_s2a = _run_box_lbfgs(nobj_s2, lb_s2, ub_s2, x0_s2a; iters=min(80, maxiters), outer=2)
        x_s2b, v_s2b = _run_box_lbfgs(nobj_s2, lb_s2, ub_s2, x0_s2b; iters=min(80, maxiters), outer=2)
        x_s2 = v_s2a <= v_s2b ? x_s2a : x_s2b
    else
        lb_s2 = fill(lb_ne, m)
        ub_s2 = fill(ub_ne, m)
        x0_s2 = fill(log(Ne0), m)
        function nobj_s2_single(x::AbstractVector{T}) where {T<:Real}
            ll = eval_const_ll(x, T[], min(step_size_res, 4))
            !isfinite(_primal_val(ll)) && return T(1e12)
            return -(ll + log_prior_const(x, T[]; rate_mult=1))
        end
        x_s2, _ = _run_box_lbfgs(nobj_s2_single, lb_s2, ub_s2, x0_s2; iters=min(50, maxiters), outer=2)
    end

    # Stage 3: Expand constant Ne across all n_epochs and optimize full skyline MAP
    lb_full = vcat(fill(lb_ne, n_ne_full), fill(lb_rate, n_mig))
    ub_full = vcat(fill(ub_ne, n_ne_full), fill(ub_rate, n_mig))
    x0_full = Vector{Float64}(undef, n_ne_full + n_mig)
    for k in 1:m
        base = (k - 1) * n_epochs
        for e in 1:n_epochs
            x0_full[base + e] = x_s2[k]
        end
    end
    for idx in 1:n_mig
        x0_full[n_ne_full + idx] = x_s2[m + idx]
    end

    function nobj_full(x::AbstractVector{T}) where {T<:Real}
        ll = eval_sky_ll(x, step_size_res)
        !isfinite(_primal_val(ll)) && return T(1e12)
        return -(ll + log_prior_full(x))
    end

    best_log, _ = _run_box_lbfgs(nobj_full, lb_full, ub_full, x0_full; iters=maxiters, outer=2, nm_fallback=max(400, 2 * maxiters))
    best_theta = unpack_full(best_log)
    best_ll = Float64(eval_sky_ll(best_log, step_size_res))
    best_lp = Float64(log_prior_full(best_log))
    best_lpost = best_ll + best_lp

    pnames = String[]
    for k in 1:m, e in 1:n_epochs
        push!(pnames, "Ne$(k)_$(e)")
    end
    for (a, b) in rate_pairs
        push!(pnames, rate_mode === :forward ? "f$(a)$(b)" : "mu$(a)$(b)")
    end

    ne_matrix = Matrix{Float64}(undef, m, n_epochs)
    for k in 1:m, e in 1:n_epochs
        ne_matrix[k, e] = best_theta["Ne$(k)_$(e)"]
    end
    ne_geom_mean = [exp(mean(log.(view(ne_matrix, k, :)))) for k in 1:m]

    dt_epoch = bdt.maxHeight / n_epochs
    epoch_edges = [e * dt_epoch for e in 0:n_epochs]
    sky_rows = NamedTuple[]
    for k in 1:m, e in 1:n_epochs
        hs = epoch_edges[e]
        he = epoch_edges[e + 1]
        push!(sky_rows, (
            deme = demes[k],
            epoch = e,
            height_start = hs,
            height_end = he,
            height_mid = 0.5 * (hs + he),
            ne = ne_matrix[k, e]
        ))
    end
    skyline_df = DataFrame(sky_rows)

    f_fwd = zeros(Float64, m, m)
    mu_back = zeros(Float64, m, m)
    if rate_mode === :forward
        for (a, b) in rate_pairs
            fab = best_theta["f$(a)$(b)"]
            f_fwd[a, b] = fab
            mu_back[b, a] = fab * (ne_geom_mean[a] / ne_geom_mean[b])
        end
    else
        for (a, b) in rate_pairs
            mu_ab = best_theta["mu$(a)$(b)"]
            mu_back[a, b] = mu_ab
            f_fwd[b, a] = mu_ab * (ne_geom_mean[a] / ne_geom_mean[b])
        end
    end

    # Forward-backward ACE and expected directional jumps
    ace_res = max(120, 20 * n_epochs)
    tfgy_ace = dm_sky(best_theta, nothing, t0, t1; res=ace_res)
    bdt_ace = ace(
        bdt, tfgy_ace;
        forgiveAgtY=1.0, AgtY_penalty=0.0,
        step_size_res=max(step_size_res, 6),
        likelihood=likelihood,
        conditioned=conditioned_ace
    )
    ace_df = DataFrame(transpose(bdt_ace.acestates), Symbol.(demes))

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
                for a in 1:m, b in 1:m
                    a != b && (exp_jumps[a, b] += pp[a] * pc[b])
                end
            end
        end
    end
    root_probs = copy(bdt_ace.acestates[:, bdt_ace.n + 1])

    nice_coef = copy(best_theta)
    for k in 1:m
        nice_coef[demes[k]] = ne_geom_mean[k]
    end
    for (a, b) in rate_pairs
        nice_coef["$(demes[a])->$(demes[b])"] = f_fwd[a, b]
    end

    return SkylineIslandFit(
        nice_coef, best_log, pnames, best_ll, best_lp, best_lpost,
        demes, n_epochs, rate_mode, epoch_edges, ne_matrix, ne_geom_mean,
        f_fwd, mu_back, skyline_df, ace_df, bdt_ace, exp_jumps, root_probs
    )
end

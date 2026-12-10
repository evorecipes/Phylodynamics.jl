"""
    scripts/bench_mascot_da.jl

Focused head-to-head single-threaded benchmark of Prototype 1:
Outer Parameter-Level `MASCOT` Delayed-Acceptance & `MASCOT`-Laplace Mixture
Student-t Proposal Mechanisms for Stochastic PMMH / CPM-PMMH.

Benchmark A: Multi-founder 120-tip N=10,000 SEIR (same seed=3003 tree & broad priors
             as Paper 3 Table 4; Np=16, dt_max=0.25 untwisted hybrid, 4 chains x 4,000
             iters, 1,000 burn-in).
Benchmark B: Single-founder I0=1, N=10,000 SEIR (Paper 3 Exp 3c regime where raw
             MASCOT overestimates beta by ~20-30%), verifying zero MASCOT bias and
             measuring exact ESS/s speedup.

Run dedicated single-threaded for uncontended wall-clock timing:
    julia --project=. --threads=1 scripts/bench_mascot_da.jl
"""

using Phylodynamics
using Distributions
using LinearAlgebra
using Optim
using Printf
using Random
using StableRNGs
using Statistics

# Exact SEIR SSA genealogy simulator matching Paper 3 Table 4 & Exp 3c
mutable struct _BenchSimNode
    id::Int
    time::Float64
    parent::Int
    children::Vector{Int}
    is_sample::Bool
end

function sim_seir_tree(; β=0.85, σ=0.40, γ=0.25, χ=0.008,
                       S0=9900, E0=40, I0=60, R0=0, tf=18.0,
                       destruct_to_R::Bool=true, rng=StableRNG(3003))
    pop = Float64(S0 + E0 + I0 + R0)
    S, R = S0, R0
    nodes = _BenchSimNode[]
    E_hosts = Int[]
    I_hosts = Int[]
    for _ in 1:E0
        nid = length(nodes) + 1
        push!(nodes, _BenchSimNode(nid, 0.0, 0, Int[], false))
        push!(E_hosts, nid)
    end
    for _ in 1:I0
        nid = length(nodes) + 1
        push!(nodes, _BenchSimNode(nid, 0.0, 0, Int[], false))
        push!(I_hosts, nid)
    end
    root_ids = vcat(E_hosts, I_hosts)
    t = 0.0
    while t < tf
        nE = length(E_hosts); nI = length(I_hosts)
        r_tr = β * S * nI / pop
        r_pr = σ * nE
        r_rc = γ * nI
        r_ds = χ * nI
        rtot = r_tr + r_pr + r_rc + r_ds
        rtot <= 0.0 && break
        dt = -log(rand(rng)) / rtot
        t + dt >= tf && break
        t += dt
        u = rand(rng) * rtot
        if u < r_tr
            idx = rand(rng, 1:nI)
            par_nid = I_hosts[idx]
            br_id = length(nodes) + 1
            push!(nodes, _BenchSimNode(br_id, t, par_nid, Int[], false))
            push!(nodes[par_nid].children, br_id)
            I_hosts[idx] = br_id
            S -= 1
            push!(E_hosts, br_id)
        elseif u < r_tr + r_pr
            idx = rand(rng, 1:nE)
            nid = E_hosts[idx]
            E_hosts[idx] = E_hosts[end]; pop!(E_hosts)
            push!(I_hosts, nid)
        elseif u < r_tr + r_pr + r_rc
            idx = rand(rng, 1:nI)
            I_hosts[idx] = I_hosts[end]; pop!(I_hosts)
            R += 1
        else
            idx = rand(rng, 1:nI)
            par_nid = I_hosts[idx]
            sp_id = length(nodes) + 1
            push!(nodes, _BenchSimNode(sp_id, t, par_nid, Int[], true))
            push!(nodes[par_nid].children, sp_id)
            I_hosts[idx] = I_hosts[end]; pop!(I_hosts)
            destruct_to_R && (R += 1)
        end
    end
    has_samp = falses(length(nodes))
    for i in length(nodes):-1:1
        if nodes[i].is_sample || any(c -> has_samp[c], nodes[i].children)
            has_samp[i] = true
        end
    end
    function emit_nwk(u::Int, par_t::Float64)
        chs = [c for c in nodes[u].children if has_samp[c]]
        bl = max(0.0, nodes[u].time - par_t)
        if isempty(chs)
            return "[&&PhyloPOMP type=sample]:$(repr(bl))"
        elseif length(chs) == 1 && !nodes[u].is_sample
            return emit_nwk(chs[1], par_t)
        elseif length(chs) == 1 && nodes[u].is_sample
            return "($(emit_nwk(chs[1], nodes[u].time)))[&&PhyloPOMP type=sample]:$(repr(bl))"
        else
            return "($(join([emit_nwk(c, nodes[u].time) for c in chs], ",")))[&&PhyloPOMP type=$(nodes[u].is_sample ? "sample" : "node")]:$(repr(bl))"
        end
    end
    parts = String[]
    for r in root_ids
        if has_samp[r]
            chs = [c for c in nodes[r].children if has_samp[c]]
            if length(chs) == 1
                push!(parts, emit_nwk(chs[1], 0.0) * ";")
            else
                push!(parts, "($(join([emit_nwk(c, 0.0) for c in chs], ",")))[&&PhyloPOMP type=node]:0.0;")
            end
        end
    end
    isempty(parts) && return nothing
    return parse_mgp_newick(join(parts, ""); t0=0.0, time=tf)
end

function run_arm_serial(
    model, tree, u0, fixed_params, infer_params, inits, prior_fn;
    n_iter::Int, burnin::Int, Np::Int, ρ::Float64,
    mode::Symbol=:hybrid, hybrid_threshold::Float64=25.0,
    dt_max::Float64=0.25, n_cle_substeps::Int=0,
    twist_strength::Float64=0.0,
    proposal_sd=[0.065, 0.095, 0.095],
    proposal_cov=nothing,
    resample_events=nothing,
    sort_resample=nothing,
    da_loglik=nothing,
    da_temper::Float64=1.0,
    indep_prop_mean=nothing,
    indep_prop_cov=nothing,
    indep_prop_df::Float64=5.0,
    indep_prop_prob::Float64=0.0,
    adapt_cov::Bool=true,
    adapt_scale::Float64=2.0,
    seed_base::Int=4500,
)
    n_ch = length(inits)
    d = length(infer_params)
    results = Vector{PMMHResult}(undef, n_ch)
    for c in 1:n_ch
        results[c] = run_cpm_pmmh(
            model, tree, u0, fixed_params, infer_params, inits[c], prior_fn;
            n_iter=n_iter, burnin=burnin, Np=Np, ρ=ρ,
            proposal_sd=proposal_sd, proposal_cov=proposal_cov,
            mode=mode, hybrid_threshold=hybrid_threshold,
            dt_max=dt_max, n_cle_substeps=n_cle_substeps,
            twist_strength=twist_strength,
            resample_threshold=0.5, resample_events=resample_events,
            sort_resample=sort_resample,
            da_loglik=da_loglik, da_temper=da_temper,
            indep_prop_mean=indep_prop_mean, indep_prop_cov=indep_prop_cov,
            indep_prop_df=indep_prop_df, indep_prop_prob=indep_prop_prob,
            adapt_cov=adapt_cov, adapt_scale=adapt_scale,
            rng=StableRNG(seed_base + 100 * c),
        )
    end
    post_idx = (burnin + 1):n_iter
    rhats = [split_rhat(hcat([results[c].chain[post_idx, j] for c in 1:n_ch]...)) for j in 1:d]
    total_ess = [sum(results[c].ess[j] for c in 1:n_ch) for j in 1:d]
    # Per-chain mean ESS/s (mean over parameters per chain, then median & mean across chains)
    ch_mean_ess_s = [mean(results[c].ess_per_sec) for c in 1:n_ch]
    ch_min_ess_s = [minimum(results[c].ess_per_sec) for c in 1:n_ch]
    ch_rts = [results[c].runtime_sec for c in 1:n_ch]
    pooled = vcat([results[c].chain[post_idx, :] for c in 1:n_ch]...)
    return (
        results = results,
        s1_acc = mean(r.stage1_accept_rate for r in results),
        s2_acc = mean(r.stage2_accept_rate for r in results),
        acc = mean(r.accept_rate for r in results),
        pf_saved_pct = 100.0 * mean(r.pf_evals_saved for r in results),
        med_rt = median(ch_rts),
        mean_rt = mean(ch_rts),
        max_rhat = maximum(rhats),
        min_bulk_ess = minimum(total_ess),
        mean_bulk_ess = mean(total_ess),
        mean_ess_s = mean(ch_mean_ess_s),
        med_ess_s = median(ch_mean_ess_s),
        se_ess_s = std(ch_mean_ess_s) / sqrt(n_ch),
        min_ess_s = mean(ch_min_ess_s),
        p_means = vec(mean(pooled; dims=1)),
        p_sds = vec(std(pooled; dims=1)),
        pooled = pooled,
    )
end

function diagnose_surrogate_alignment(model, tree, u0, fixed_params, infer_params, pooled_chain, da_fn;
                                      Np::Int=64, dt_max::Float64=0.25, n_pts::Int=60, seed::Int=999)
    rng = StableRNG(seed)
    n_tot = size(pooled_chain, 1)
    idxs = round.(Int, range(1, n_tot; length=min(n_pts, n_tot)))
    ll_obj = StochasticPhyloLogLik(
        model, tree, u0, fixed_params, infer_params;
        Np=Np, mode=:hybrid, hybrid_threshold=25.0, dt_max=dt_max, n_cle_substeps=0,
        twist_strength=0.0, rng=rng,
    )
    pf_lls = Float64[]
    da_lls = Float64[]
    for idx in idxs
        x = log.(vec(pooled_chain[idx, :]))
        lp = ll_obj(x)
        ld = da_fn(x)
        if isfinite(lp) && isfinite(ld)
            push!(pf_lls, lp)
            push!(da_lls, ld)
        end
    end
    diffs = pf_lls .- da_lls
    return (n=length(diffs), r=cor(pf_lls, da_lls), resid_sd=std(diffs), pf_sd=std(pf_lls), da_sd=std(da_lls))
end

function main(; only_b::Bool=false)
    println("=========================================================================")
    println("Prototype 1 Benchmark: Outer Parameter-Level MASCOT DA-PMMH & Laplace-t")
    println("Threads: $(Threads.nthreads())")
    println("=========================================================================")

    seir_m = make_seir_model(; destruct_to_R=true)
    prior_broad = θ -> logpdf(LogNormal(log(0.70), 0.7), θ[1]) +
                       logpdf(LogNormal(log(0.55), 0.7), θ[2]) +
                       logpdf(LogNormal(log(0.20), 0.7), θ[3])
    inits_seir = [[0.65, 0.30, 0.18], [1.10, 0.55, 0.35], [0.80, 0.50, 0.20], [1.00, 0.32, 0.30]]

    if !only_b
    # =========================================================================
    # BENCHMARK A: Multi-founder 120-tip N=10,000 SEIR (seed=3003, Paper 3 Table 4)
    # =========================================================================
    t_10k = sim_seir_tree(; β=0.85, σ=0.40, γ=0.25, χ=0.008, S0=9900, E0=40, I0=60, R0=0,
                          tf=18.0, destruct_to_R=true, rng=StableRNG(3003))
    u0_10k = (S=9900.0, E=40.0, I=60.0, R=0.0)
    fix_10k = (ω=0.0, ψ=0.0, χ=0.008, pop=10000.0)
    @printf("\n[Benchmark A] Multi-founder SEIR N=10,000 (seed=3003): roots=%d, branches=%d, tips=%d, events=%d\n",
            t_10k.n_roots, t_10k.n_branches, t_10k.n_terminal, length(t_10k.events))

    # Fixed θ-independent resampling schedule from single prior-median pilot
    pilot_a = run_rb_pf(seir_m, t_10k, u0_10k, (β=0.70, σ=0.55, γ=0.20, ω=0.0, ψ=0.0, χ=0.008, pop=10000.0);
                        Np=16, mode=:hybrid, hybrid_threshold=25.0, dt_max=0.25, n_cle_substeps=0,
                        twist_strength=0.0, resample_threshold=0.5, rng=StableRNG(4499))
    sched_a = BitVector(pilot_a.ess_trace .< 0.5 * 16)
    @printf("  Fixed pilot resampling schedule: %d/%d events\n", count(sched_a), length(sched_a))

    # Surrogates & Laplace fit
    da_a_nosamp = build_mascot_da_surrogate(seir_m, t_10k, u0_10k, fix_10k, [:β, :σ, :γ];
                                            include_sampling=false, n_grid=129)
    da_a_samp = build_mascot_da_surrogate(seir_m, t_10k, u0_10k, fix_10k, [:β, :σ, :γ];
                                          include_sampling=true, n_grid=129)

    # Microbenchmark single-eval timings (surrogate vs Np=16 PF)
    x_tr = log.([0.85, 0.40, 0.25])
    da_a_samp(x_tr)
    da_ts = [begin t0 = time_ns(); da_a_samp(x_tr); (time_ns() - t0)/1e6 end for _ in 1:100]
    ll_pf_a = StochasticPhyloLogLik(seir_m, t_10k, u0_10k, fix_10k, [:β, :σ, :γ];
                                    Np=16, mode=:hybrid, hybrid_threshold=25.0, dt_max=0.25,
                                    n_cle_substeps=0, twist_strength=0.0, rng=StableRNG(1))
    ll_pf_a(x_tr)
    pf_ts = [begin t0 = time_ns(); ll_pf_a(x_tr); (time_ns() - t0)/1e6 end for _ in 1:50]
    @printf("  Single-eval median: MASCOT surrogate = %.3f ms | PF (Np=16, hybrid dt=0.25) = %.3f ms (ratio = %.1fx)\n",
            median(da_ts), median(pf_ts), median(pf_ts) / median(da_ts))

    t_lap0 = time_ns()
    lap_a = mascot_mgp_laplace_fit(seir_m, t_10k, u0_10k, fix_10k, [:β, :σ, :γ],
                                   [0.80, 0.45, 0.25], prior_broad; include_sampling=true, n_grid=129)
    t_lap_ms = (time_ns() - t_lap0) / 1e6
    @printf("  MASCOT+Sampling Laplace fit (%.1f ms): MAP = (β=%.3f, σ=%.3f, γ=%.3f) | conv=%s\n",
            t_lap_ms, lap_a.init_vals[1], lap_a.init_vals[2], lap_a.init_vals[3], string(lap_a.converged))

    # JIT warmup for all paths (RW, CPM, DA, Mixture-t)
    run_cpm_pmmh(seir_m, t_10k, u0_10k, fix_10k, [:β, :σ, :γ], inits_seir[1], prior_broad;
                 n_iter=20, burnin=5, Np=16, ρ=0.95, proposal_cov=lap_a.proposal_cov,
                 mode=:hybrid, dt_max=0.25, n_cle_substeps=0, twist_strength=0.0,
                 resample_events=sched_a, da_loglik=da_a_samp, da_temper=0.85,
                 indep_prop_mean=lap_a.log_map, indep_prop_cov=lap_a.laplace_cov,
                 indep_prop_df=5.0, indep_prop_prob=0.5, adapt_cov=true, rng=StableRNG(1))

    arms_a = [
        ("1. Std PMMH (rho=0)",               0.0,  nothing, false, nothing,     1.0,  0.0, nothing,       nothing,           nothing),
        ("2. Fixed-sched CPM (rho=0.95)",     0.95, sched_a, true,  nothing,     1.0,  0.0, nothing,       nothing,           nothing),
        ("3. MASCOT-only DA-PMMH (t=1.0)",    0.0,  nothing, false, da_a_nosamp, 1.0,  0.0, nothing,       nothing,           nothing),
        ("4a. Samp-MASCOT DA-PMMH (t=1.0)",   0.0,  nothing, false, da_a_samp,   1.0,  0.0, nothing,       nothing,           nothing),
        ("4b. Samp-MASCOT DA-PMMH (t=0.85)",  0.0,  nothing, false, da_a_samp,   0.85, 0.0, nothing,       nothing,           nothing),
        ("5. Samp-MASCOT DA-CPM (rho=0.95)",  0.95, sched_a, true,  da_a_samp,   1.0,  0.0, nothing,       nothing,           nothing),
        ("6. MASCOT-Laplace Mix-t DA-PMMH",   0.0,  nothing, false, da_a_samp,   1.0,  0.5, lap_a.log_map, lap_a.laplace_cov, lap_a.proposal_cov),
    ]

    println("\n--- Benchmark A Results (4 chains × 4,000 iters, 1,000 burn-in, Np=16, hybrid dt_max=0.25) ---")
    @printf("%-34s | %5s %5s %5s | %6s | %6s | %5s | %6s %6s | %7s | %18s\n",
            "Method", "S1Acc", "S2Acc", "Acc", "PFsave", "MedT/c", "maxR̂", "minESS", "mnESS", "mnESS/s", "PostMean (β,σ,γ)")
    println("-"^128)
    std_a_res = nothing
    for (name, ρ_v, rsch, sr_v, da_f, temp_v, p_ind, im, ic, pcov) in arms_a
        r = run_arm_serial(
            seir_m, t_10k, u0_10k, fix_10k, [:β, :σ, :γ], inits_seir, prior_broad;
            n_iter=4000, burnin=1000, Np=16, ρ=ρ_v,
            mode=:hybrid, hybrid_threshold=25.0, dt_max=0.25, n_cle_substeps=0,
            twist_strength=0.0, proposal_sd=[0.065, 0.095, 0.095], proposal_cov=pcov,
            resample_events=rsch, sort_resample=sr_v,
            da_loglik=da_f, da_temper=temp_v,
            indep_prop_mean=im, indep_prop_cov=ic, indep_prop_df=5.0, indep_prop_prob=p_ind,
            adapt_cov=true, adapt_scale=2.0, seed_base=4500,
        )
        if isnothing(std_a_res)
            std_a_res = r
        end
        @printf("%-34s | %5.3f %5.3f %5.3f | %5.1f%% | %5.2fs | %5.3f | %6.0f %6.0f | %7.2f | (%.3f, %.3f, %.3f)\n",
                name, r.s1_acc, r.s2_acc, r.acc, r.pf_saved_pct, r.med_rt,
                r.max_rhat, r.min_bulk_ess, r.mean_bulk_ess, r.mean_ess_s,
                r.p_means[1], r.p_means[2], r.p_means[3])
        flush(stdout)
    end

    # Surrogate-vs-PF alignment diagnostic on Benchmark A posterior draws
    al_a_nosamp = diagnose_surrogate_alignment(seir_m, t_10k, u0_10k, fix_10k, [:β, :σ, :γ], std_a_res.pooled, da_a_nosamp)
    al_a_samp   = diagnose_surrogate_alignment(seir_m, t_10k, u0_10k, fix_10k, [:β, :σ, :γ], std_a_res.pooled, da_a_samp)
    @printf("\n  [Bench A Alignment vs PF(Np=64) across 60 posterior draws]\n")
    @printf("    MASCOT-only    : cor(ll_pf, ll_da) = %.3f | resid_sd = %.2f (pf_sd=%.2f, da_sd=%.2f)\n",
            al_a_nosamp.r, al_a_nosamp.resid_sd, al_a_nosamp.pf_sd, al_a_nosamp.da_sd)
    @printf("    Samp + MASCOT  : cor(ll_pf, ll_da) = %.3f | resid_sd = %.2f (pf_sd=%.2f, da_sd=%.2f)\n",
            al_a_samp.r, al_a_samp.resid_sd, al_a_samp.pf_sd, al_a_samp.da_sd)
    end # !only_b

    # =========================================================================
    # BENCHMARK B: Single-founder I0=1, N=10,000 SEIR (MASCOT +26.8% β-bias regime!)
    # Known incubation period σ=0.40 (matching Paper 3 Exp 3c), broad priors on (β, γ)
    # =========================================================================
    u0_s1 = (S=9999.0, E=0.0, I=1.0, R=0.0)
    fix_s1 = (σ=0.40, ω=0.0, ψ=0.0, χ=0.015, pop=10000.0)
    prior_b2 = θ -> logpdf(LogNormal(log(0.70), 0.7), θ[1]) +
                    logpdf(LogNormal(log(0.20), 0.7), θ[2])
    inits_b2 = [[0.65, 0.18], [1.10, 0.35], [0.80, 0.20], [1.00, 0.30]]

    # Scan Paper 3 Exp 3c single-founder trees (seeds 5001:5100)
    cands_b = Tuple{Int, MGPTree, Float64, Float64}[]
    for sd in 5001:5100
        cand = sim_seir_tree(; β=0.85, σ=0.40, γ=0.25, χ=0.015,
                             S0=9999, E0=0, I0=1, R0=0, tf=26.0, destruct_to_R=true, rng=StableRNG(sd))
        if !isnothing(cand) && cand.n_roots == 1 && 40 <= cand.n_terminal <= 140
            f_nosamp_1d = build_mascot_da_surrogate(seir_m, cand, u0_s1,
                                                    (σ=0.40, γ=0.25, ω=0.0, ψ=0.0, χ=0.015, pop=10000.0), [:β];
                                                    include_sampling=false, n_grid=129)
            f_samp_1d = build_mascot_da_surrogate(seir_m, cand, u0_s1,
                                                  (σ=0.40, γ=0.25, ω=0.0, ψ=0.0, χ=0.015, pop=10000.0), [:β];
                                                  include_sampling=true, n_grid=129)
            o1 = optimize(b -> -f_nosamp_1d([log(b)]), 0.35, 1.80, Brent())
            o2 = optimize(b -> -f_samp_1d([log(b)]), 0.35, 1.80, Brent())
            push!(cands_b, (sd, cand, Optim.minimizer(o1), Optim.minimizer(o2)))
            length(cands_b) == 5 && break
        end
    end
    println("\n[Benchmark B] Candidate single-founder (I0=1, N=10,000, true β=0.85, σ=0.40, γ=0.25) SEIR trees:")
    for (sd, tr, b_m, b_s) in cands_b
        @printf("  seed=%d: tips=%3d, branches=%3d | raw MASCOT β̂_MLE = %.3f (%+.1f%%) | Samp-MASCOT β̂_MLE = %.3f (%+.1f%%)\n",
                sd, tr.n_terminal, tr.n_branches, b_m, 100*(b_m - 0.85)/0.85, b_s, 100*(b_s - 0.85)/0.85)
    end
    # Select seed=5005 (exact +26.8% raw MASCOT β overestimation regime from Paper 3 Exp 3c!)
    sel_idx = findfirst(c -> c[1] == 5005, cands_b)
    sel_idx = isnothing(sel_idx) ? 1 : sel_idx
    sd_b, t_s1, b_mle_raw, b_mle_samp = cands_b[sel_idx]
    @printf("  -> Selected seed=%d (tips=%d, raw MASCOT β̂_MLE=%.3f [%+.1f%%], Samp-MASCOT β̂_MLE=%.3f [%+.1f%%])\n",
            sd_b, t_s1.n_terminal, b_mle_raw, 100*(b_mle_raw - 0.85)/0.85, b_mle_samp, 100*(b_mle_samp - 0.85)/0.85)

    da_b_samp = build_mascot_da_surrogate(seir_m, t_s1, u0_s1, fix_s1, [:β, :γ];
                                          include_sampling=true, n_grid=129)
    da_b_nosamp = build_mascot_da_surrogate(seir_m, t_s1, u0_s1, fix_s1, [:β, :γ];
                                            include_sampling=false, n_grid=129)
    lap_b_raw = mascot_mgp_laplace_fit(seir_m, t_s1, u0_s1, fix_s1, [:β, :γ],
                                       [1.0, 0.25], prior_b2; include_sampling=false, n_grid=129)
    lap_b_samp = mascot_mgp_laplace_fit(seir_m, t_s1, u0_s1, fix_s1, [:β, :γ],
                                        [1.0, 0.25], prior_b2; include_sampling=true, n_grid=129,
                                        cov_inflate=1.5)
    @printf("  2D Joint MAP (broad priors, σ=0.40): Raw MASCOT = (β=%.3f, γ=%.3f) | Samp-MASCOT = (β=%.3f, γ=%.3f)\n",
            lap_b_raw.init_vals[1], lap_b_raw.init_vals[2],
            lap_b_samp.init_vals[1], lap_b_samp.init_vals[2])

    # Single-eval timing on Benchmark B (with warmup)
    x_tr_b = log.([0.85, 0.25])
    da_b_samp(x_tr_b)
    da_ts_b = [begin t0 = time_ns(); da_b_samp(x_tr_b); (time_ns() - t0)/1e6 end for _ in 1:100]
    ll_pf_b = StochasticPhyloLogLik(seir_m, t_s1, u0_s1, fix_s1, [:β, :γ];
                                    Np=32, mode=:hybrid, hybrid_threshold=25.0, dt_max=0.25,
                                    n_cle_substeps=0, twist_strength=0.0, rng=StableRNG(1))
    ll_pf_b(x_tr_b)
    pf_ts_b = [begin t0 = time_ns(); ll_pf_b(x_tr_b); (time_ns() - t0)/1e6 end for _ in 1:50]
    @printf("  Single-eval median: MASCOT surrogate = %.3f ms | PF (Np=32, hybrid dt=0.25) = %.3f ms (ratio = %.1fx)\n",
            median(da_ts_b), median(pf_ts_b), median(pf_ts_b) / median(da_ts_b))

    # Warmup JIT for Benchmark B
    run_cpm_pmmh(seir_m, t_s1, u0_s1, fix_s1, [:β, :γ], inits_b2[1], prior_b2;
                 n_iter=20, burnin=5, Np=32, ρ=0.0, proposal_cov=lap_b_samp.proposal_cov,
                 mode=:hybrid, hybrid_threshold=25.0, dt_max=0.25, n_cle_substeps=0,
                 twist_strength=0.0, da_loglik=da_b_samp, da_temper=0.85,
                 indep_prop_mean=lap_b_samp.log_map, indep_prop_cov=lap_b_samp.laplace_cov,
                 indep_prop_df=5.0, indep_prop_prob=0.5, adapt_cov=true, rng=StableRNG(1))

    arms_b = [
        ("1. Std PMMH (rho=0, unbiased ref)",  0.0, nothing,    1.0,  0.0, nothing,            nothing,                nothing),
        ("2. Samp-MASCOT DA-PMMH (t=1.0)",     0.0, da_b_samp,  1.0,  0.0, nothing,            nothing,                nothing),
        ("3. Samp-MASCOT DA-PMMH (t=0.85)",    0.0, da_b_samp,  0.85, 0.0, nothing,            nothing,                nothing),
        ("4. MASCOT-Laplace Mix-t DA (t=0.85)",0.0, da_b_samp,  0.85, 0.5, lap_b_samp.log_map, lap_b_samp.laplace_cov, lap_b_samp.proposal_cov),
    ]

    println("\n--- Benchmark B Results (4 chains × 4,000 iters, 1,000 burn-in, Np=32, hybrid dt_max=0.25, 2D β,γ) ---")
    @printf("%-36s | %5s %5s %5s | %6s | %6s | %5s | %6s %6s | %7s | %14s\n",
            "Method", "S1Acc", "S2Acc", "Acc", "PFsave", "MedT/c", "maxR̂", "minESS", "mnESS", "mnESS/s", "PostMean (β,γ)")
    println("-"^126)
    std_b_res = nothing
    for (name, ρ_v, da_f, temp_v, p_ind, im, ic, pcov) in arms_b
        r = run_arm_serial(
            seir_m, t_s1, u0_s1, fix_s1, [:β, :γ], inits_b2, prior_b2;
            n_iter=4000, burnin=1000, Np=32, ρ=ρ_v,
            mode=:hybrid, hybrid_threshold=25.0, dt_max=0.25, n_cle_substeps=0,
            twist_strength=0.0, proposal_sd=[0.065, 0.095], proposal_cov=pcov,
            da_loglik=da_f, da_temper=temp_v,
            indep_prop_mean=im, indep_prop_cov=ic, indep_prop_df=5.0, indep_prop_prob=p_ind,
            adapt_cov=true, adapt_scale=2.0, seed_base=6500,
        )
        if isnothing(std_b_res)
            std_b_res = r
        end
        @printf("%-36s | %5.3f %5.3f %5.3f | %5.1f%% | %5.2fs | %5.3f | %6.0f %6.0f | %7.2f | (%.3f, %.3f)\n",
                name, r.s1_acc, r.s2_acc, r.acc, r.pf_saved_pct, r.med_rt,
                r.max_rhat, r.min_bulk_ess, r.mean_bulk_ess, r.mean_ess_s,
                r.p_means[1], r.p_means[2])
        flush(stdout)
    end
    @printf("  Reference PostSD (Std PMMH): SD(β)=%.3f, SD(γ)=%.3f\n",
            std_b_res.p_sds[1], std_b_res.p_sds[2])

    al_b_samp = diagnose_surrogate_alignment(seir_m, t_s1, u0_s1, fix_s1, [:β, :γ], std_b_res.pooled, da_b_samp; Np=128)
    al_b_nosamp = diagnose_surrogate_alignment(seir_m, t_s1, u0_s1, fix_s1, [:β, :γ], std_b_res.pooled, da_b_nosamp; Np=128)
    @printf("  [Bench B Alignment vs PF(Np=128) across 60 posterior draws]\n")
    @printf("    MASCOT-only    : cor(ll_pf, ll_da) = %.3f | resid_sd = %.2f (pf_sd=%.2f, da_sd=%.2f)\n",
            al_b_nosamp.r, al_b_nosamp.resid_sd, al_b_nosamp.pf_sd, al_b_nosamp.da_sd)
    @printf("    Samp + MASCOT  : cor(ll_pf, ll_da) = %.3f | resid_sd = %.2f (pf_sd=%.2f, da_sd=%.2f)\n",
            al_b_samp.r, al_b_samp.resid_sd, al_b_samp.pf_sd, al_b_samp.da_sd)

    # Converged 1D β single-founder verification (Paper 3 Exp 3c exact setup: σ=0.40, γ=0.25 fixed, Np=64)
    println("\n--- Benchmark B2: Converged 1D β Single-Founder I0=1 (seed=5005, Np=64, 4×1,500 iters, 300 burn-in) ---")
    fix_1d = (σ=0.40, γ=0.25, ω=0.0, ψ=0.0, χ=0.015, pop=10000.0)
    prior_1d = θ -> logpdf(LogNormal(log(0.70), 0.7), θ[1])
    inits_1d = [[0.65], [1.15], [0.80], [1.00]]
    da_1d_nosamp = build_mascot_da_surrogate(seir_m, t_s1, u0_s1, fix_1d, [:β]; include_sampling=false, n_grid=129)
    da_1d_samp   = build_mascot_da_surrogate(seir_m, t_s1, u0_s1, fix_1d, [:β]; include_sampling=true,  n_grid=129)
    arms_b1d = [
        ("1. Std PMMH (Np=64, unbiased ref)", nothing,    1.0),
        ("2. Samp-MASCOT DA (t=1.0)",         da_1d_samp, 1.0),
        ("3. Samp-MASCOT DA (t=0.85)",        da_1d_samp, 0.85),
        ("4. Samp-MASCOT DA (t=0.15)",        da_1d_samp, 0.15),
    ]
    @printf("%-34s | %5s %5s %5s | %6s | %6s | %5s | %6s | %7s | %14s\n",
            "Method", "S1Acc", "S2Acc", "Acc", "PFsave", "MedT/c", "maxR̂", "totESS", "mnESS/s", "PostMean±SD(β)")
    println("-"^118)
    ref_1d = nothing
    for (nm, dfn, tmp) in arms_b1d
        r = run_arm_serial(seir_m, t_s1, u0_s1, fix_1d, [:β], inits_1d, prior_1d;
                           n_iter=1500, burnin=300, Np=64, ρ=0.0,
                           mode=:hybrid, hybrid_threshold=25.0, dt_max=0.25, n_cle_substeps=0,
                           proposal_sd=[0.14], da_loglik=dfn, da_temper=tmp,
                           adapt_cov=false, seed_base=7500)
        isnothing(ref_1d) && (ref_1d = r)
        @printf("%-34s | %5.3f %5.3f %5.3f | %5.1f%% | %5.2fs | %5.3f | %6.0f | %7.2f | %.3f ± %.3f\n",
                nm, r.s1_acc, r.s2_acc, r.acc, r.pf_saved_pct, r.med_rt,
                r.max_rhat, r.min_bulk_ess, r.mean_ess_s, r.p_means[1], r.p_sds[1])
        flush(stdout)
    end
    al1d_1 = diagnose_surrogate_alignment(seir_m, t_s1, u0_s1, fix_1d, [:β], ref_1d.pooled, da_1d_nosamp; Np=128)
    al1d_2 = diagnose_surrogate_alignment(seir_m, t_s1, u0_s1, fix_1d, [:β], ref_1d.pooled, da_1d_samp;   Np=128)
    @printf("  [Bench B2 Alignment (1D β)]: MASCOT-only r=%.3f resid_sd=%.2f (pf_sd=%.2f, da_sd=%.2f) | Samp+MASCOT r=%.3f resid_sd=%.2f (da_sd=%.2f)\n",
            al1d_1.r, al1d_1.resid_sd, al1d_1.pf_sd, al1d_1.da_sd, al1d_2.r, al1d_2.resid_sd, al1d_2.da_sd)
    println("\nDone!")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(; only_b = ("--only-b" in ARGS))
end

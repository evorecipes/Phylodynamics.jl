#!/usr/bin/env julia
"""
    bench_mascot_bridge.jl

Focused head-to-head benchmark of `MascotBridgeGuide` (time-varying MASCOT
backward lineage guide + exact HJB/Riccati CLE diffusion bridge & Twisted-SMC
potentials) against untwisted `Hybrid_dt025`, `Hybrid_sub4`, old Riccati-twisted
`Hybrid_dt025`, and `PhyloPOMP` `HardSEIR`.

Parts:
  A. Exact exp6 N = 10,000 SEIR tip-count scaling (n = 104, 228, 450, 906;
     fixed γ + χ = 0.258; identical StableRNG seeds to run_tip_scaling.jl).
  B. Bonus: PhyloPOMP HardSEIR (n = 104, 228) with static `seir_param_guide` vs.
     time-varying `MascotBridgeGuide` (`present` + `eval_mascot_relhaz`).
  C. Stress tests: off-truth parameters (β = 0.70, 1.05 on n = 450) and
     single-founder (I0 = 1, N = 10,000) SEIR tree.
"""

using LinearAlgebra
using Random
using StableRNGs
using Statistics
using Printf
using Phylodynamics

function _lme(v::AbstractVector{Float64})
    isempty(v) && return -Inf
    mx = -Inf
    @inbounds for x in v
        if isfinite(x) && x > mx
            mx = x
        end
    end
    isfinite(mx) || return -Inf
    s = 0.0
    @inbounds for x in v
        if isfinite(x)
            s += exp(x - mx)
        end
    end
    return mx + log(s / length(v))
end

function measure_serial_ms(fn::Function; n_runs::Int=3, seed_base::Int=99000)
    fn(StableRNG(seed_base))
    times = Float64[]
    for k in 1:n_runs
        t0 = time_ns()
        fn(StableRNG(seed_base + k))
        push!(times, (time_ns() - t0) / 1e6)
    end
    return median(times)
end

mutable struct _BenchSimNode
    id::Int
    time::Float64
    parent::Int
    children::Vector{Int}
    is_sample::Bool
end

function simulate_seir_tree(; β::Float64, σ::Float64, γ::Float64, χ::Float64,
                            S0::Int, E0::Int, I0::Int, R0::Int, tf::Float64,
                            destruct_to_R::Bool=true, rng::AbstractRNG)
    pop = Float64(S0 + E0 + I0 + R0)
    S, R = S0, R0
    nodes = _BenchSimNode[]
    E_hosts = Int[]; I_hosts = Int[]; root_ids = Int[]
    for _ in 1:E0
        id = length(nodes) + 1
        push!(nodes, _BenchSimNode(id, 0.0, 0, Int[], false))
        push!(E_hosts, id); push!(root_ids, id)
    end
    for _ in 1:I0
        id = length(nodes) + 1
        push!(nodes, _BenchSimNode(id, 0.0, 0, Int[], false))
        push!(I_hosts, id); push!(root_ids, id)
    end
    t = 0.0
    while t < tf
        nE = length(E_hosts); nI = length(I_hosts)
        r_tr = β * S * nI / pop; r_pr = σ * nE; r_rc = γ * nI; r_ds = χ * nI
        rtot = r_tr + r_pr + r_rc + r_ds
        rtot <= 0.0 && break
        dt = -log(rand(rng)) / rtot
        t + dt >= tf && break
        t += dt
        u = rand(rng) * rtot
        if u < r_tr
            idx = rand(rng, 1:nI); par_nid = I_hosts[idx]
            br_id = length(nodes) + 1; push!(nodes, _BenchSimNode(br_id, t, par_nid, Int[], false))
            push!(nodes[par_nid].children, br_id); I_hosts[idx] = br_id; S -= 1; push!(E_hosts, br_id)
        elseif u < r_tr + r_pr
            idx = rand(rng, 1:nE); nid = E_hosts[idx]
            E_hosts[idx] = E_hosts[end]; pop!(E_hosts); push!(I_hosts, nid)
        elseif u < r_tr + r_pr + r_rc
            idx = rand(rng, 1:nI); I_hosts[idx] = I_hosts[end]; pop!(I_hosts); R += 1
        else
            idx = rand(rng, 1:nI); par_nid = I_hosts[idx]
            sp_id = length(nodes) + 1; push!(nodes, _BenchSimNode(sp_id, t, par_nid, Int[], true))
            push!(nodes[par_nid].children, sp_id); I_hosts[idx] = I_hosts[end]; pop!(I_hosts)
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
        elseif length(chs) == 1
            return "($(emit_nwk(chs[1], nodes[u].time)))[&&PhyloPOMP type=sample]:$(repr(bl))"
        else
            inner = join([emit_nwk(c, nodes[u].time) for c in chs], ",")
            return "($inner)[&&PhyloPOMP type=$(nodes[u].is_sample ? "sample" : "node")]:$(repr(bl))"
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

# ---------------------------------------------------------------------------
# Faithful PhyloPOMP HardSEIR runner accepting either FSMarkovGuide or MascotBridgeGuide
# ---------------------------------------------------------------------------
function _seir_param_guide(tree::MGPTree; β::Real, σ::Real, γ::Real)
    σf, γf, βf = max(0.05, Float64(σ)), max(0.05, Float64(γ)), max(0.05, Float64(β))
    disc = (σf - γf)^2 + 4.0 * βf * σf
    r_grow = 0.5 * (-(σf + γf) + sqrt(max(0.0, disc)))
    ratio_EI = clamp((max(0.0, r_grow) + γf) / σf, 0.1, 5.0)
    π = [ratio_EI, 1.0]
    r_ex = max(0.05, σf + 0.5 * βf)
    return build_fsmarkov_guide(tree, π, [0.0 r_ex; r_ex 0.0], BitVector([false, true]), BitVector([false, true]))
end

@inline function _hard_relhaz(guide::FSMarkovGuide, ev_idx::Int, t::Float64, tbeg::Float64, tend::Float64,
                              col_idx::Int, from_deme::Int, to_deme::Int)::Float64
    dt = max(0.0, tend - t)
    q12 = guide.Q[1, 2]; q21 = guide.Q[2, 1]; lam = q12 + q21
    targ = guide.target[ev_idx]
    t1 = targ[1, col_idx]; t2 = targ[2, col_idx]
    if lam <= 0.0 || dt <= 0.0
        p1, p2 = t1, t2
    else
        e = exp(-lam * dt); π1 = q21 / lam; π2 = q12 / lam
        p1 = (π1 + π2 * e) * t1 + (π2 - π2 * e) * t2
        p2 = (π1 - π1 * e) * t1 + (π2 + π1 * e) * t2
    end
    num = to_deme == 1 ? p1 : p2
    den = from_deme == 1 ? p1 : p2
    return (den > 0.0 && num >= 0.0) ? (num / den) : (num > 0.0 ? 1e6 : 0.0)
end

@inline function _hard_relhaz(guide::MascotBridgeGuide, ev_idx::Int, t::Float64, tbeg::Float64, tend::Float64,
                              col_idx::Int, from_deme::Int, to_deme::Int)::Float64
    return eval_mascot_relhaz(guide, ev_idx, t, tbeg, tend, col_idx, from_deme, to_deme)
end

function run_hard_seir_pf(
    tree::MGPTree; β::Float64, σ::Float64, γ::Float64, χ::Float64,
    pop::Int, S0::Int, E0::Int, I0::Int, R0::Int,
    guide, Np::Int=128, rng::AbstractRNG=Random.default_rng(),
)
    t_start = time_ns()
    popf = Float64(pop)
    S_arr = fill(S0, Np); E_arr = fill(E0, Np); I_arr = fill(I0, Np); R_arr = fill(R0, Np)
    S_new = similar(S_arr); E_new = similar(E_arr); I_new = similar(I_arr); R_new = similar(R_arr)
    n_lin = tree.n_lineages
    col_arr = [zeros(Int8, n_lin) for _ in 1:Np]
    col_new = [zeros(Int8, n_lin) for _ in 1:Np]
    logw = zeros(Float64, Np); w = zeros(Float64, Np); anc = Vector{Int}(undef, Np)
    n_ev = length(tree.events)
    ess_trace = Float64[]; sizehint!(ess_trace, n_ev)
    total_ll = 0.0; total_deaths = 0; n_resamples = 0

    for (ev_i, ev) in enumerate(tree.events)
        pres = guide.present[ev_i]
        dt = ev.tend - ev.tbeg
        alllins = ev.alllins
        n_active = length(alllins)
        @inbounds for p in 1:Np
            S, E, I, R = S_arr[p], E_arr[p], I_arr[p], R_arr[p]
            cols = col_arr[p]
            ℓE = 0; ℓI = 0
            for k in 1:n_lin
                ck = cols[k]
                if ck == 1; ℓE += 1; elseif ck == 2; ℓI += 1; end
            end
            live = (E >= ℓE) && (I >= ℓI)
            ll = 0.0
            if live
                if ev.type == MGP_ROOT
                    pE = max(1e-6, pres[1, 1]); pI = max(1e-6, pres[2, 1]); sp = pE + pI
                    if rand(rng) * sp < pE
                        cols[ev.chillins[1]] = Int8(1); ℓE += 1; ll = -log(pE / sp)
                    else
                        cols[ev.chillins[1]] = Int8(2); ℓI += 1; ll = -log(pI / sp)
                    end
                    live = (E >= ℓE) && (I >= ℓI)
                elseif ev.type == MGP_BRANCH
                    if cols[ev.parlin] == 2 && S > 0 && I >= 1
                        w1 = max(1e-6, pres[1, 1]) * max(1e-6, pres[2, 2])
                        w2 = max(1e-6, pres[2, 1]) * max(1e-6, pres[1, 2])
                        sw = w1 + w2
                        if rand(rng) * sw < w1
                            cols[ev.chillins[1]] = Int8(1); cols[ev.chillins[2]] = Int8(2); p_opt = w1 / sw
                        else
                            cols[ev.chillins[1]] = Int8(2); cols[ev.chillins[2]] = Int8(1); p_opt = w2 / sw
                        end
                        cols[ev.parlin] = Int8(0); ℓE += 1
                        rate = β * S * I / popf; S -= 1; E += 1
                        if E >= ℓE && I >= ℓI && E >= 1 && I >= 1
                            ll = log(rate * (1.0 / E) * (1.0 / I) / p_opt)
                        else
                            live = false
                        end
                    else
                        live = false
                    end
                elseif ev.type == MGP_TERMINAL_SAMPLE
                    if cols[ev.parlin] == 2 && χ > 0.0 && I >= 1
                        cols[ev.parlin] = Int8(0); ℓI -= 1
                        boost = χ * I; I -= 1; R += 1
                        live = (I >= ℓI) && (boost > 0.0)
                        ll = live ? log(boost) : -Inf
                    else
                        live = false
                    end
                end
            end
            if live && dt > 0.0
                t = ev.tbeg; tf = ev.tend
                while t < tf
                    r_tr = β * S * I / popf; r_pr = σ * E; r_rec = γ * I; r_sp = χ * I
                    pi_rec = (I > ℓI && I > 0) ? (1.0 - ℓI / I) : 0.0
                    a_rec = r_rec * pi_rec
                    on_tr = 0.0; on_pr = 0.0
                    for j in 1:n_active
                        lid = alllins[j]
                        if cols[lid] == 2
                            on_tr += _hard_relhaz(guide, ev_i, t, ev.tbeg, tf, j, 2, 1)
                        elseif cols[lid] == 1
                            on_pr += _hard_relhaz(guide, ev_i, t, ev.tbeg, tf, j, 1, 2)
                        end
                    end
                    pi1 = I > 0 ? (1.0 - ℓI / (I + 1.0)) : 0.0
                    pi2 = I > 0 ? (on_tr / (I + 1.0)) : 0.0
                    pi3 = E > 0 ? max(0.0, 1.0 - ℓE / E) : 0.0
                    pi4 = E > 0 ? (on_pr / E) : 0.0
                    a1 = r_tr * pi1; a2 = r_tr * pi2; a3 = r_pr * pi3; a4 = r_pr * pi4
                    s_rate = a1 + a2 + a3 + a4 + a_rec
                    decay = (r_tr + r_pr + r_rec + r_sp) - s_rate
                    step = s_rate > 0.0 ? -log(rand(rng)) / s_rate : Inf
                    if t + step < tf
                        ll -= decay * step
                        u = rand(rng) * s_rate
                        if u < a1
                            S -= 1; E += 1
                            boost = (E >= ℓE && E > 0) ? (E - ℓE) / E : 0.0
                            if boost > 0.0 && pi1 > 0.0; ll += log(boost) - log(pi1); else; live = false; break; end
                        elseif u < a1 + a2
                            r_ch = rand(rng) * on_tr; chosen_j = 0; chosen_rh = 0.0
                            for j in 1:n_active
                                lid = alllins[j]
                                if cols[lid] == 2
                                    rh = _hard_relhaz(guide, ev_i, t, ev.tbeg, tf, j, 2, 1)
                                    chosen_j = j; chosen_rh = rh
                                    if r_ch <= rh; break; end
                                    r_ch -= rh
                                end
                            end
                            p_ch = chosen_rh / on_tr
                            cols[alllins[chosen_j]] = Int8(1); ℓI -= 1; ℓE += 1; S -= 1; E += 1
                            boost = (E >= ℓE && I >= ℓI && E > 0 && I > 0) ? (1.0 / E) * ((I - ℓI) / I) : 0.0
                            if boost > 0.0 && p_ch > 0.0 && pi2 > 0.0; ll += log(boost / p_ch) - log(pi2); else; live = false; break; end
                        elseif u < a1 + a2 + a3
                            E -= 1; I += 1
                            boost = (E >= ℓE && I >= ℓI && I > 0) ? (I - ℓI) / I : 0.0
                            if boost > 0.0 && pi3 > 0.0; ll += log(boost) - log(pi3); else; live = false; break; end
                        elseif u < a1 + a2 + a3 + a4
                            r_ch = rand(rng) * on_pr; chosen_j = 0; chosen_rh = 0.0
                            for j in 1:n_active
                                lid = alllins[j]
                                if cols[lid] == 1
                                    rh = _hard_relhaz(guide, ev_i, t, ev.tbeg, tf, j, 1, 2)
                                    chosen_j = j; chosen_rh = rh
                                    if r_ch <= rh; break; end
                                    r_ch -= rh
                                end
                            end
                            p_ch = chosen_rh / on_pr
                            cols[alllins[chosen_j]] = Int8(2); ℓE -= 1; ℓI += 1; E -= 1; I += 1
                            boost = (E >= ℓE && I >= ℓI && I > 0) ? (1.0 / I) : 0.0
                            if boost > 0.0 && p_ch > 0.0 && pi4 > 0.0; ll += log(boost / p_ch) - log(pi4); else; live = false; break; end
                        else
                            ll -= log(pi_rec); I -= 1; R += 1
                        end
                        t += step
                    else
                        ll -= decay * (tf - t); break
                    end
                end
            end
            S_arr[p], E_arr[p], I_arr[p], R_arr[p] = S, E, I, R
            if live && isfinite(ll); logw[p] = ll; else; logw[p] = -Inf; total_deaths += 1; end
        end
        mx = maximum(logw)
        if !isfinite(mx)
            rt = (time_ns() - t_start) / 1e6
            return PFResult(-Inf, ess_trace, 0.0, 0.0, 0.0, total_deaths, n_resamples, rt, Np, "HardSEIR")
        end
        lse = mx + log(sum(x -> isfinite(x) ? exp(x - mx) : 0.0, logw))
        total_ll += lse - log(Np)
        sw2 = 0.0
        @inbounds for p in 1:Np
            wp = isfinite(logw[p]) ? exp(logw[p] - lse) : 0.0
            w[p] = wp; sw2 += wp * wp
        end
        push!(ess_trace, 1.0 / sw2)
        u0_r = rand(rng); cdf = w[1]; j = 1; invNp = 1.0 / Np
        @inbounds for i in 1:Np
            u = (u0_r + (i - 1)) * invNp
            while u > cdf && j < Np; j += 1; cdf += w[j]; end
            anc[i] = j
        end
        @inbounds for p in 1:Np
            a = anc[p]
            S_new[p], E_new[p], I_new[p], R_new[p] = S_arr[a], E_arr[a], I_arr[a], R_arr[a]
            copyto!(col_new[p], col_arr[a])
        end
        S_arr, S_new = S_new, S_arr; E_arr, E_new = E_new, E_arr
        I_arr, I_new = I_new, I_arr; R_arr, R_new = R_new, R_arr
        col_arr, col_new = col_new, col_arr
        n_resamples += 1
    end
    rt = (time_ns() - t_start) / 1e6
    surv = 1.0 - total_deaths / (Np * max(1, n_ev))
    return PFResult(total_ll, ess_trace, minimum(ess_trace), mean(ess_trace), surv, total_deaths, n_resamples, rt, Np, "HardSEIR")
end

function run_arm(name::String, fn::Function; Np::Int=128, n_reps::Int=16, n_ser::Int=3, seed_base::Int=1000, n_events::Int=1)
    rt_ms = measure_serial_ms(fn; n_runs=n_ser, seed_base=90_000 + seed_base)
    res = Vector{PFResult}(undef, n_reps)
    Threads.@threads for k in 1:n_reps
        res[k] = fn(StableRNG(seed_base + k))
    end
    lls = Float64[r.loglik for r in res]
    fin = findall(isfinite, lls)
    n_fin = length(fin)
    lme = _lme(lls)
    sd_ll = n_fin > 1 ? std(lls[fin]) : NaN
    var_ll = isfinite(sd_ll) ? sd_ll^2 : NaN
    np_star = isfinite(var_ll) ? Np * var_ll : NaN
    vts = isfinite(var_ll) ? var_ll * (rt_ms / 1000.0) : NaN
    min_e = n_fin > 0 ? mean(res[i].min_ess for i in fin) : 0.0
    deaths = mean(r.n_deaths for r in res)
    @printf("  %-24s ok=%2d/%2d LME=%8.2f SD=%6.2f Np*=%9.1f | rt=%7.1fms | Var*s=%9.4f | minESS=%5.1f deaths=%5.1f\n",
            name, n_fin, n_reps, lme, isnan(sd_ll) ? -1.0 : sd_ll,
            isnan(np_star) ? -1.0 : np_star, rt_ms, isnan(vts) ? -1.0 : vts, min_e, deaths)
    flush(stdout)
end

function main()
    Np = 128
    N_pop = 10_000
    tf = 18.0
    γ_tot = 0.258
    seir_m = make_seir_model(; destruct_to_R=true)
    β_seir, σ_seir = 0.85, 0.40
    S0_seir, E0_seir, I0_seir = 9900, 40, 60
    u0_seir = (S=Float64(S0_seir), E=Float64(E0_seir), I=Float64(I0_seir), R=0.0)

    println("==============================================================================================================")
    println("PART A: Dense SEIR Tip-Scaling Benchmark (N=10,000, fixed γ+χ=0.258, Np=128, 16 reps, serial median timing)")
    println("==============================================================================================================")

    # Exact exp6 indices & targets for n = 104, 228, 450, 906
    seir_cases = [
        (3, 100,  0.0068),
        (4, 250,  0.0170),
        (5, 500,  0.0340),
        (6, 1000, 0.0680),
    ]
    saved_trees = Dict{Int, Tuple{MGPTree, NamedTuple, Float64, Float64}}()

    for (idx, tgt, χ_v) in seir_cases
        γ_v = γ_tot - χ_v
        tree = nothing
        best_err = Inf
        for sd in 1:40
            cand = simulate_seir_tree(; β=β_seir, σ=σ_seir, γ=γ_v, χ=χ_v,
                                      S0=S0_seir, E0=E0_seir, I0=I0_seir, R0=0,
                                      tf=tf, destruct_to_R=true, rng=StableRNG(60_000 + 100 * idx + sd))
            isnothing(cand) && continue
            err = abs(cand.n_terminal - tgt) / tgt
            if err < best_err; best_err = err; tree = cand; end
            err <= 0.08 && break
        end
        par = (β=β_seir, σ=σ_seir, γ=γ_v, ω=0.0, ψ=0.0, χ=χ_v, pop=Float64(N_pop))
        saved_trees[tgt] = (tree, par, γ_v, χ_v)
        max_l = maximum(length(ev.alllins) for ev in tree.events)

        # Warmup & time build_mascot_bridge_guide
        build_mascot_bridge_guide(seir_m, tree, u0_seir, par)
        tb_ms = median([begin
            t0 = time_ns()
            build_mascot_bridge_guide(seir_m, tree, u0_seir, par)
            (time_ns() - t0) / 1e6
        end for _ in 1:5])

        @printf("\n--- SEIR n=%d tips (events=%d, roots=%d, max_ℓ=%d, p=%.1f%%) | build_mascot_bridge_guide=%.2f ms ---\n",
                tree.n_terminal, length(tree.events), tree.n_roots, max_l, 100 * χ_v / γ_tot, tb_ms)

        mg_lin = build_mascot_bridge_guide(seir_m, tree, u0_seir, par; bridge_mode=:none, use_lineage_twist=true)
        mg_full = build_mascot_bridge_guide(seir_m, tree, u0_seir, par; bridge_mode=:riccati, bridge_strength=0.6,
                                            barrier_strength=0.5, use_lineage_twist=true, use_dem_twist=true)
        n_ser = tgt >= 1000 ? 2 : 3

        run_arm("Hybrid_dt025",
                r -> run_rb_pf(seir_m, tree, u0_seir, par; Np=Np, mode=:hybrid, hybrid_threshold=25.0,
                               twist_strength=0.0, n_cle_substeps=0, dt_max=0.25, rng=r);
                Np=Np, n_reps=16, n_ser=n_ser, seed_base=1000 + 100 * tgt)

        run_arm("Hybrid_sub4",
                r -> run_rb_pf(seir_m, tree, u0_seir, par; Np=Np, mode=:hybrid, hybrid_threshold=25.0,
                               twist_strength=0.0, n_cle_substeps=4, rng=r);
                Np=Np, n_reps=16, n_ser=n_ser, seed_base=2000 + 100 * tgt)

        run_arm("Riccati_Old_dt025",
                r -> run_rb_pf(seir_m, tree, u0_seir, par; Np=Np, mode=:hybrid, hybrid_threshold=25.0,
                               twist_strength=1.0, n_cle_substeps=0, dt_max=0.25, rng=r);
                Np=Np, n_reps=16, n_ser=n_ser, seed_base=3000 + 100 * tgt)

        run_arm("Mascot_LinOnly_dt025",
                r -> run_rb_pf(seir_m, tree, u0_seir, par; Np=Np, mode=:hybrid, hybrid_threshold=25.0,
                               twist_strength=0.0, n_cle_substeps=0, dt_max=0.25, mascot_guide=mg_lin, rng=r);
                Np=Np, n_reps=16, n_ser=n_ser, seed_base=4000 + 100 * tgt)

        run_arm("Mascot_Bridge_dt025",
                r -> run_rb_pf(seir_m, tree, u0_seir, par; Np=Np, mode=:hybrid, hybrid_threshold=25.0,
                               twist_strength=0.0, n_cle_substeps=0, dt_max=0.25, mascot_guide=mg_full, rng=r);
                Np=Np, n_reps=16, n_ser=n_ser, seed_base=5000 + 100 * tgt)

        run_arm("Mascot_Bridge_dt010",
                r -> run_rb_pf(seir_m, tree, u0_seir, par; Np=Np, mode=:hybrid, hybrid_threshold=25.0,
                               twist_strength=0.0, n_cle_substeps=0, dt_max=0.10, mascot_guide=mg_full, rng=r);
                Np=Np, n_reps=16, n_ser=n_ser, seed_base=6000 + 100 * tgt)

        run_arm("Mascot_Bridge_sub4",
                r -> run_rb_pf(seir_m, tree, u0_seir, par; Np=Np, mode=:hybrid, hybrid_threshold=25.0,
                               twist_strength=0.0, n_cle_substeps=4, mascot_guide=mg_full, rng=r);
                Np=Np, n_reps=16, n_ser=n_ser, seed_base=7000 + 100 * tgt)
    end

    println("\n==============================================================================================================")
    println("PART B (Bonus): PhyloPOMP HardSEIR with Static seir_param_guide vs Time-Varying MascotBridgeGuide (n=104, 228)")
    println("==============================================================================================================")
    for tgt in (100, 250)
        tree, par, γ_v, χ_v = saved_trees[tgt]
        g_stat = _seir_param_guide(tree; β=β_seir, σ=σ_seir, γ=γ_v)
        g_masc = build_mascot_bridge_guide(seir_m, tree, u0_seir, par; bridge_mode=:none,
                                           use_lineage_twist=false, store_event_matrices=true)
        @printf("\n--- HardSEIR n=%d tips (Np=128, 12 reps) ---\n", tree.n_terminal)
        run_arm("HardSEIR_StaticGuide",
                r -> run_hard_seir_pf(tree; β=β_seir, σ=σ_seir, γ=γ_v, χ=χ_v, pop=N_pop,
                                      S0=S0_seir, E0=E0_seir, I0=I0_seir, R0=0, guide=g_stat, Np=Np, rng=r);
                Np=Np, n_reps=12, n_ser=2, seed_base=8100 + tgt)
        run_arm("HardSEIR_MascotGuide",
                r -> run_hard_seir_pf(tree; β=β_seir, σ=σ_seir, γ=γ_v, χ=χ_v, pop=N_pop,
                                      S0=S0_seir, E0=E0_seir, I0=I0_seir, R0=0, guide=g_masc, Np=Np, rng=r);
                Np=Np, n_reps=12, n_ser=2, seed_base=8200 + tgt)
    end

    println("\n==============================================================================================================")
    println("PART C: Robustness Tests — Off-Truth Parameters (β=0.70, 1.05 on n=450) & Single-Founder (I0=1) SEIR")
    println("==============================================================================================================")
    tree450, _, γ450, χ450 = saved_trees[500]
    for β_test in (0.70, 1.05)
        par_off = (β=β_test, σ=σ_seir, γ=γ450, ω=0.0, ψ=0.0, χ=χ450, pop=Float64(N_pop))
        mg_lin = build_mascot_bridge_guide(seir_m, tree450, u0_seir, par_off; bridge_mode=:none, use_lineage_twist=true)
        mg_full = build_mascot_bridge_guide(seir_m, tree450, u0_seir, par_off; bridge_mode=:riccati, bridge_strength=0.6)
        @printf("\n--- Off-Truth β=%.2f (true β=0.85) on n=%d SEIR ---\n", β_test, tree450.n_terminal)
        run_arm("Hybrid_dt025",
                r -> run_rb_pf(seir_m, tree450, u0_seir, par_off; Np=Np, mode=:hybrid, hybrid_threshold=25.0,
                               twist_strength=0.0, dt_max=0.25, rng=r);
                Np=Np, n_reps=16, n_ser=2, seed_base=9100 + round(Int, 100 * β_test))
        run_arm("Mascot_LinOnly_dt025",
                r -> run_rb_pf(seir_m, tree450, u0_seir, par_off; Np=Np, mode=:hybrid, hybrid_threshold=25.0,
                               twist_strength=0.0, dt_max=0.25, mascot_guide=mg_lin, rng=r);
                Np=Np, n_reps=16, n_ser=2, seed_base=9200 + round(Int, 100 * β_test))
        run_arm("Mascot_Bridge_dt025",
                r -> run_rb_pf(seir_m, tree450, u0_seir, par_off; Np=Np, mode=:hybrid, hybrid_threshold=25.0,
                               twist_strength=0.0, dt_max=0.25, mascot_guide=mg_full, rng=r);
                Np=Np, n_reps=16, n_ser=2, seed_base=9300 + round(Int, 100 * β_test))
    end

    # Single-founder (I0 = 1, E0 = 0, S0 = 9999) SEIR tree
    u0_sf = (S=9999.0, E=0.0, I=1.0, R=0.0)
    χ_sf = 0.025; γ_sf = γ_tot - χ_sf
    tree_sf = nothing
    for sd in 1:200
        cand = simulate_seir_tree(; β=β_seir, σ=σ_seir, γ=γ_sf, χ=χ_sf,
                                  S0=9999, E0=0, I0=1, R0=0, tf=28.0, destruct_to_R=true,
                                  rng=StableRNG(88_000 + sd))
        if !isnothing(cand) && 150 <= cand.n_terminal <= 350
            tree_sf = cand; break
        end
    end
    par_sf = (β=β_seir, σ=σ_seir, γ=γ_sf, ω=0.0, ψ=0.0, χ=χ_sf, pop=Float64(N_pop))
    mg_sf_lin = build_mascot_bridge_guide(seir_m, tree_sf, u0_sf, par_sf; bridge_mode=:none, use_lineage_twist=true)
    mg_sf_full = build_mascot_bridge_guide(seir_m, tree_sf, u0_sf, par_sf; bridge_mode=:riccati, bridge_strength=0.6)
    @printf("\n--- Single-Founder (I0=1) N=10,000 SEIR (n=%d tips, events=%d, tf=28.0) ---\n",
            tree_sf.n_terminal, length(tree_sf.events))
    run_arm("Hybrid_dt025",
            r -> run_rb_pf(seir_m, tree_sf, u0_sf, par_sf; Np=Np, mode=:hybrid, hybrid_threshold=25.0,
                           twist_strength=0.0, dt_max=0.25, rng=r);
            Np=Np, n_reps=16, n_ser=3, seed_base=9600)
    run_arm("Mascot_LinOnly_dt025",
            r -> run_rb_pf(seir_m, tree_sf, u0_sf, par_sf; Np=Np, mode=:hybrid, hybrid_threshold=25.0,
                           twist_strength=0.0, dt_max=0.25, mascot_guide=mg_sf_lin, rng=r);
            Np=Np, n_reps=16, n_ser=3, seed_base=9700)
    run_arm("Mascot_Bridge_dt025",
            r -> run_rb_pf(seir_m, tree_sf, u0_sf, par_sf; Np=Np, mode=:hybrid, hybrid_threshold=25.0,
                           twist_strength=0.0, dt_max=0.25, mascot_guide=mg_sf_full, rng=r);
            Np=Np, n_reps=16, n_ser=3, seed_base=9800)
    # High-Np reference for single-founder LME check
    run_arm("Hybrid_dt025_Np512_Ref",
            r -> run_rb_pf(seir_m, tree_sf, u0_sf, par_sf; Np=512, mode=:hybrid, hybrid_threshold=25.0,
                           twist_strength=0.0, dt_max=0.25, rng=r);
            Np=512, n_reps=8, n_ser=1, seed_base=9900)
end

main()

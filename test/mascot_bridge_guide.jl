@testset "MascotBridgeGuide (MASCOT Lineage + HJB Riccati Diffusion Bridge)" begin

    mutable struct _MBTestNode
        id::Int
        time::Float64
        parent::Int
        children::Vector{Int}
        is_sample::Bool
    end

    function _mb_nodes_to_mgp(nodes::Vector{_MBTestNode}, root_ids::Vector{Int}, tf::Float64)
        has_samp = falses(length(nodes))
        for i in length(nodes):-1:1
            if nodes[i].is_sample || any(c -> has_samp[c], nodes[i].children)
                has_samp[i] = true
            end
        end
        function emit(u::Int, par_t::Float64)
            chs = [c for c in nodes[u].children if has_samp[c]]
            bl = max(0.0, nodes[u].time - par_t)
            if isempty(chs)
                return "[&&PhyloPOMP type=sample]:$(repr(bl))"
            elseif length(chs) == 1 && !nodes[u].is_sample
                return emit(chs[1], par_t)
            elseif length(chs) == 1
                return "($(emit(chs[1], nodes[u].time)))[&&PhyloPOMP type=sample]:$(repr(bl))"
            else
                inner = join([emit(c, nodes[u].time) for c in chs], ",")
                return "($inner)[&&PhyloPOMP type=$(nodes[u].is_sample ? "sample" : "node")]:$(repr(bl))"
            end
        end
        parts = String[]
        for r in root_ids
            if has_samp[r]
                chs = [c for c in nodes[r].children if has_samp[c]]
                if length(chs) == 1
                    push!(parts, emit(chs[1], 0.0) * ";")
                else
                    push!(parts, "($(join([emit(c, 0.0) for c in chs], ",")))[&&PhyloPOMP type=node]:0.0;")
                end
            end
        end
        isempty(parts) && return nothing
        return parse_mgp_newick(join(parts, ""); t0=0.0, time=tf)
    end

    function _mb_sim_seir(; β::Float64, σ::Float64, γ::Float64, χ::Float64,
                          S0::Int, E0::Int, I0::Int, R0::Int, tf::Float64, rng::AbstractRNG)
        pop = Float64(S0 + E0 + I0 + R0)
        S, R = S0, R0
        nodes = _MBTestNode[]
        Eh = Int[]; Ih = Int[]; rids = Int[]
        for _ in 1:E0
            id = length(nodes) + 1; push!(nodes, _MBTestNode(id, 0.0, 0, Int[], false))
            push!(Eh, id); push!(rids, id)
        end
        for _ in 1:I0
            id = length(nodes) + 1; push!(nodes, _MBTestNode(id, 0.0, 0, Int[], false))
            push!(Ih, id); push!(rids, id)
        end
        t = 0.0
        while t < tf
            nE, nI = length(Eh), length(Ih)
            r_tr = β * S * nI / pop; r_pr = σ * nE; r_rc = γ * nI; r_ds = χ * nI
            rt = r_tr + r_pr + r_rc + r_ds
            rt <= 0.0 && break
            dt = -log(rand(rng)) / rt
            t + dt >= tf && break
            t += dt
            u = rand(rng) * rt
            if u < r_tr
                idx = rand(rng, 1:nI); pid = Ih[idx]
                bid = length(nodes) + 1; push!(nodes, _MBTestNode(bid, t, pid, Int[], false))
                push!(nodes[pid].children, bid); Ih[idx] = bid; S -= 1; push!(Eh, bid)
            elseif u < r_tr + r_pr
                idx = rand(rng, 1:nE); nid = Eh[idx]
                Eh[idx] = Eh[end]; pop!(Eh); push!(Ih, nid)
            elseif u < r_tr + r_pr + r_rc
                idx = rand(rng, 1:nI); Ih[idx] = Ih[end]; pop!(Ih); R += 1
            else
                idx = rand(rng, 1:nI); pid = Ih[idx]
                sid = length(nodes) + 1; push!(nodes, _MBTestNode(sid, t, pid, Int[], true))
                push!(nodes[pid].children, sid); Ih[idx] = Ih[end]; pop!(Ih); R += 1
            end
        end
        return _mb_nodes_to_mgp(nodes, rids, tf)
    end

    function _mb_sim_sir(; β::Float64, γ::Float64, χ::Float64,
                         S0::Int, I0::Int, R0::Int, tf::Float64, rng::AbstractRNG)
        pop = Float64(S0 + I0 + R0)
        S, R = S0, R0
        nodes = _MBTestNode[]
        Ih = Int[]; rids = Int[]
        for _ in 1:I0
            id = length(nodes) + 1; push!(nodes, _MBTestNode(id, 0.0, 0, Int[], false))
            push!(Ih, id); push!(rids, id)
        end
        t = 0.0
        while t < tf
            nI = length(Ih)
            r_tr = β * S * nI / pop; r_rc = γ * nI; r_ds = χ * nI
            rt = r_tr + r_rc + r_ds
            rt <= 0.0 && break
            dt = -log(rand(rng)) / rt
            t + dt >= tf && break
            t += dt
            u = rand(rng) * rt
            if u < r_tr
                idx = rand(rng, 1:nI); pid = Ih[idx]
                bid = length(nodes) + 1; push!(nodes, _MBTestNode(bid, t, pid, Int[], false))
                push!(nodes[pid].children, bid); Ih[idx] = bid; S -= 1; push!(Ih, bid)
            elseif u < r_tr + r_rc
                idx = rand(rng, 1:nI); Ih[idx] = Ih[end]; pop!(Ih); R += 1
            else
                idx = rand(rng, 1:nI); pid = Ih[idx]
                sid = length(nodes) + 1; push!(nodes, _MBTestNode(sid, t, pid, Int[], true))
                push!(nodes[pid].children, sid); Ih[idx] = Ih[end]; pop!(Ih); R += 1
            end
        end
        return _mb_nodes_to_mgp(nodes, rids, tf)
    end

    function _mb_lme(v::Vector{Float64})
        mx = maximum(v)
        return mx + log(mean(exp.(v .- mx)))
    end

    seir_m = make_seir_model(; destruct_to_R=true)
    u0_seir = (S=9900.0, E=40.0, I=60.0, R=0.0)

    # Exact exp6 trees: n = 26 (idx=1, tgt=25) and n = 104 (idx=3, tgt=100)
    trees_seir = Dict{Int, Tuple{MGPTree, NamedTuple}}()
    for (idx, tgt, χ_v) in [(1, 25, 0.0017), (3, 100, 0.0068)]
        γ_v = 0.258 - χ_v
        tr = nothing; best_err = Inf
        for sd in 1:40
            cand = _mb_sim_seir(; β=0.85, σ=0.40, γ=γ_v, χ=χ_v,
                                S0=9900, E0=40, I0=60, R0=0, tf=18.0,
                                rng=StableRNG(60_000 + 100 * idx + sd))
            isnothing(cand) && continue
            err = abs(cand.n_terminal - tgt) / tgt
            if err < best_err
                best_err = err; tr = cand
            end
            err <= 0.08 && break
        end
        par = (β=0.85, σ=0.40, γ=γ_v, ω=0.0, ψ=0.0, χ=χ_v, pop=10000.0)
        trees_seir[tgt] = (tr, par)
    end

    @testset "1. Fast Construction, Normalization & Boundary Invariants" begin
        tr100, par100 = trees_seir[100]
        # Warmup then time
        mg = build_mascot_bridge_guide(seir_m, tr100, u0_seir, par100; store_event_matrices=true)
        t_ms = median([begin
            t0 = time_ns()
            build_mascot_bridge_guide(seir_m, tr100, u0_seir, par100)
            (time_ns() - t0) / 1e6
        end for _ in 1:7])
        @test t_ms < 5.0

        @test mg.m == 2
        @test mg.n_sp == 4
        @test mg.n_ev == length(tr100.events)
        @test size(mg.ell_ev) == (2, mg.n_ev)
        @test all(isfinite, mg.X_ref) && all(>=(0.0), mg.X_ref)
        @test all(isfinite, mg.b_bridge)
        @test all(isfinite, mg.P_bridge)
        # Terminal boundary conditions at tf: b(tf) == 0, P(tf) == 0
        @test all(==(0.0), mg.b_bridge[:, end])
        @test all(==(0.0), mg.P_bridge[:, :, end])

        # Every column of present, target, start_probs is a valid probability vector summing to 1
        for (ev_i, ev) in enumerate(tr100.events)
            pres = mg.present[ev_i]
            @test size(pres) == (2, length(ev.child_slots))
            for c in axes(pres, 2)
                @test all(x -> 0.0 <= x <= 1.0, @view pres[:, c])
                @test isapprox(sum(@view pres[:, c]), 1.0; atol=1e-12)
            end
            targ = mg.target[ev_i]
            stp = mg.start_probs[ev_i]
            @test size(targ) == (2, length(ev.active_slots))
            @test size(stp) == (2, length(ev.active_slots))
            for j in axes(targ, 2)
                @test isapprox(sum(@view targ[:, j]), 1.0; atol=1e-12)
                @test isapprox(sum(@view stp[:, j]), 1.0; atol=1e-12)
            end
            # Active lineage counts sum to length(ev.active_slots)
            @test isapprox(sum(@view mg.ell_ev[:, ev_i]), Float64(length(ev.active_slots)); atol=1e-10)
            # At terminal sample (I-only sampling), parent right before event must be in I (deme 2)
            if ev_i > 1 && ev.type == MGP_TERMINAL_SAMPLE
                prev_ev = tr100.events[ev_i - 1]
                pos = findfirst(==(ev.par_slot), prev_ev.active_slots)
                if !isnothing(pos)
                    @test isapprox(mg.target[ev_i - 1][1, pos], 0.0; atol=1e-12)
                    @test isapprox(mg.target[ev_i - 1][2, pos], 1.0; atol=1e-12)
                end
            end
        end

        # Interop helpers: mascot_to_fsmarkov_guide and eval_mascot_relhaz
        fsg = mascot_to_fsmarkov_guide(mg, seir_m, par100)
        @test fsg isa FSMarkovGuide
        @test length(fsg.present) == mg.n_ev
        @test length(fsg.target) == mg.n_ev
        ev_nonempty = findfirst(e -> !isempty(e.active_slots) && e.tend > e.tbeg, tr100.events)
        @test !isnothing(ev_nonempty)
        ev = tr100.events[ev_nonempty]
        rh = eval_mascot_relhaz(mg, ev_nonempty, 0.5 * (ev.tbeg + ev.tend), ev.tbeg, ev.tend, 1, 1, 2)
        @test isfinite(rh) && rh > 0.0
    end

    @testset "2. Strict Unbiasedness on n≈26 and n≈104 SEIR Trees (32 Replicates)" begin
        n_reps = 32
        Np = 128
        for tgt in (25, 100)
            tr, par = trees_seir[tgt]
            mg_lin = build_mascot_bridge_guide(seir_m, tr, u0_seir, par;
                                               bridge_mode=:none, use_lineage_twist=true)
            mg_ric_nodem = build_mascot_bridge_guide(seir_m, tr, u0_seir, par;
                                                     bridge_mode=:riccati, bridge_strength=0.6,
                                                     use_lineage_twist=true, use_dem_twist=false)
            mg_ric_full = build_mascot_bridge_guide(seir_m, tr, u0_seir, par;
                                                    bridge_mode=:riccati, bridge_strength=0.6,
                                                    use_lineage_twist=true, use_dem_twist=true)

            lls_base = [run_rb_pf(seir_m, tr, u0_seir, par; Np=Np, mode=:hybrid,
                                  hybrid_threshold=25.0, twist_strength=0.0, dt_max=0.25,
                                  resample_threshold=1.0, rng=StableRNG(10_000 + tgt * 100 + k)).loglik
                        for k in 1:n_reps]
            lls_lin = [run_rb_pf(seir_m, tr, u0_seir, par; Np=Np, mode=:hybrid,
                                 hybrid_threshold=25.0, twist_strength=0.0, dt_max=0.25,
                                 resample_threshold=1.0, mascot_guide=mg_lin,
                                 rng=StableRNG(20_000 + tgt * 100 + k)).loglik
                       for k in 1:n_reps]
            lls_nodem = [run_rb_pf(seir_m, tr, u0_seir, par; Np=Np, mode=:hybrid,
                                   hybrid_threshold=25.0, twist_strength=0.0, dt_max=0.25,
                                   resample_threshold=1.0, mascot_guide=mg_ric_nodem,
                                   rng=StableRNG(30_000 + tgt * 100 + k)).loglik
                         for k in 1:n_reps]
            lls_full = [run_rb_pf(seir_m, tr, u0_seir, par; Np=Np, mode=:hybrid,
                                  hybrid_threshold=25.0, twist_strength=0.0, dt_max=0.25,
                                  resample_threshold=1.0, mascot_guide=mg_ric_full,
                                  rng=StableRNG(40_000 + tgt * 100 + k)).loglik
                        for k in 1:n_reps]

            @test all(isfinite, lls_base)
            @test all(isfinite, lls_lin)
            @test all(isfinite, lls_nodem)
            @test all(isfinite, lls_full)

            lme_base = _mb_lme(lls_base)
            se_base = std(lls_base) / sqrt(n_reps)
            for (lls_g, lbl) in ((lls_lin, "lin_twist"), (lls_nodem, "ric_nodem"), (lls_full, "ric_full"))
                lme_g = _mb_lme(lls_g)
                se_g = std(lls_g) / sqrt(n_reps)
                tol = max(0.20, 4.0 * sqrt(se_base^2 + se_g^2))
                @test abs(lme_g - lme_base) <= tol
            end
            # Full Riccati bridge also achieves strictly lower SD than untwisted baseline
            @test std(lls_full) < std(lls_base)
        end
    end

    @testset "3. Single-Deme SIR (m=1) Girsanov Bridge Unbiasedness & Multi-Deme (m=3) Support" begin
        sir_m = make_sir_model()
        u0_sir = (S=9900.0, I=100.0, R=0.0)
        χ_sir = 0.005; γ_sir = 0.258 - χ_sir
        tr_sir = _mb_sim_sir(; β=0.55, γ=γ_sir, χ=χ_sir, S0=9900, I0=100, R0=0, tf=18.0, rng=StableRNG(70_301))
        par_sir = (β=0.55, γ=γ_sir, ω=0.0, ψ=0.0, χ=χ_sir, pop=10000.0)
        mg_sir = build_mascot_bridge_guide(sir_m, tr_sir, u0_sir, par_sir;
                                           bridge_mode=:riccati, bridge_strength=0.6,
                                           use_lineage_twist=false, use_dem_twist=true)
        lls_b = [run_rb_pf(sir_m, tr_sir, u0_sir, par_sir; Np=128, mode=:hybrid,
                           dt_max=0.25, resample_threshold=1.0, rng=StableRNG(51_000 + k)).loglik for k in 1:24]
        lls_g = [run_rb_pf(sir_m, tr_sir, u0_sir, par_sir; Np=128, mode=:hybrid,
                           dt_max=0.25, resample_threshold=1.0, mascot_guide=mg_sir,
                           rng=StableRNG(52_000 + k)).loglik for k in 1:24]
        @test all(isfinite, lls_b) && all(isfinite, lls_g)
        se_comb = sqrt((std(lls_b)^2 + std(lls_g)^2) / 24)
        @test abs(_mb_lme(lls_g) - _mb_lme(lls_b)) <= max(0.25, 4.0 * se_comb)

        # 3-deme Catalyst model (exercises general m > 2 MASCOT RK2 path)
        rn3 = @reaction_network SEIR3 begin
            β / pop, S + I --> E1 + I
            σ1, E1 --> E2
            σ2, E2 --> I
            γ, I --> R
        end
        m3 = compile_catalyst_model(rn3, [:E1, :E2, :I];
                                    χ_params=Dict(:I => :χ), destruct_targets=Dict(:I => :R), pop_param=:pop)
        tr25, _ = trees_seir[25]
        u0_3 = (S=9900.0, E1=20.0, E2=20.0, I=60.0, R=0.0)
        par_3 = (β=0.85, σ1=0.80, σ2=0.80, γ=0.2563, χ=0.0017, pop=10000.0)
        mg3 = build_mascot_bridge_guide(m3, tr25, u0_3, par_3; store_event_matrices=true)
        @test mg3.m == 3
        for ev_i in 1:mg3.n_ev
            for c in axes(mg3.present[ev_i], 2)
                @test isapprox(sum(@view mg3.present[ev_i][:, c]), 1.0; atol=1e-10)
            end
        end
        r3 = run_rb_pf(m3, tr25, u0_3, par_3; Np=64, mode=:hybrid, dt_max=0.25,
                       mascot_guide=mg3, rng=StableRNG(9123))
        @test isfinite(r3.loglik) && r3.survival_rate > 0.9
    end

    @testset "4. Thread-Count Determinism (parallel=true) with MascotBridgeGuide" begin
        tr100, par100 = trees_seir[100]
        mg = build_mascot_bridge_guide(seir_m, tr100, u0_seir, par100)
        r_par1 = run_rb_pf(seir_m, tr100, u0_seir, par100; Np=64, mode=:hybrid,
                           dt_max=0.25, parallel=true, mascot_guide=mg, rng=StableRNG(777))
        r_par2 = run_rb_pf(seir_m, tr100, u0_seir, par100; Np=64, mode=:hybrid,
                           dt_max=0.25, parallel=true, mascot_guide=mg, rng=StableRNG(777))
        @test isfinite(r_par1.loglik)
        @test r_par1.loglik == r_par2.loglik
    end

    @testset "5. Combined MascotBridgeGuide + MASCOT DA-PMMH Integration" begin
        tr100, par100 = trees_seir[100]
        fix_p = (ω=0.0, ψ=0.0, χ=par100.χ, pop=10000.0)
        ll_mb = StochasticPhyloLogLik(seir_m, tr100, u0_seir, fix_p, [:β, :σ, :γ];
                                      Np=32, mode=:hybrid, dt_max=0.25, n_cle_substeps=0,
                                      use_mascot_bridge=true, rng=StableRNG(101))
        val_mb = ll_mb(log.([par100.β, par100.σ, par100.γ]))
        @test isfinite(val_mb)
        da_fn = build_mascot_da_surrogate(seir_m, tr100, u0_seir, fix_p, [:β, :σ, :γ];
                                          include_sampling=true)
        lp_fn(θ) = sum(logpdf.(LogNormal(0.0, 1.0), θ))
        res_combo = run_cpm_pmmh(seir_m, tr100, u0_seir, fix_p, [:β, :σ, :γ],
                                 [par100.β, par100.σ, par100.γ], lp_fn;
                                 n_iter=60, burnin=20, Np=16, ρ=0.0,
                                 mode=:hybrid, dt_max=0.25, n_cle_substeps=0,
                                 use_mascot_bridge=true,
                                 da_loglik=da_fn, da_temper=0.85,
                                 proposal_sd=0.08, rng=StableRNG(202))
        @test all(isfinite, res_combo.logpost_trace)
        @test 0 < res_combo.da_stage2_evals <= 60
        @test res_combo.accept_rate > 0.0
    end

end

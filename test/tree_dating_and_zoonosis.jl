using Test
using Phylodynamics
using Phylodynamics.Zoonosis
using Distributions
using ForwardDiff
using LinearAlgebra
using Random
using StableRNGs
using Statistics

@testset "Tree Dating (LSD2 & treedater) and Zoonosis/Bridge-Host Upgrades" begin

    @testset "1. parse_tip_dates" begin
        labs = ["A_2014-07-02", "B_2014-07", "C_2014", "D_2014.25"]
        d = parse_tip_dates(labs)
        @test d.precision == [:day, :month, :year, :numeric]
        @test d.lo[1] == d.hi[1] == d.mid[1]
        @test 2014.49 < d.mid[1] < 2014.51
        @test d.lo[2] < d.mid[2] < d.hi[2]
        @test d.lo[3] == 2014.0
        @test d.hi[3] > 2014.99
        @test d.mid[4] == 2014.25
    end

    @testset "2. Synthetic strict & relaxed clock recovery (LSD2 + treedater)" begin
        rng = StableRNG(20261207)
        n = 36
        seq_len = 15000.0
        true_rate = 1.5e-3
        tip_times = sort(2015.0 .+ 5.0 .* rand(rng, n))

        # Simulate heterochronous coalescent tree
        order = sortperm(tip_times; rev=true)
        node_time = copy(tip_times)
        active = Int[order[1]]
        idx = 2
        t = tip_times[order[1]]
        edges = Tuple{Int,Int,Float64}[]
        next_node = n + 1
        while idx <= n || length(active) > 1
            next_tip = idx <= n ? tip_times[order[idx]] : -Inf
            k = length(active)
            t_coal = k >= 2 ? (t - (-log(rand(rng)) / (0.3 * k * (k - 1) / 2))) : -Inf
            if next_tip >= t_coal
                t = next_tip; push!(active, order[idx]); idx += 1
            else
                t = t_coal
                i1 = rand(rng, 1:length(active)); c1 = active[i1]; deleteat!(active, i1)
                i2 = rand(rng, 1:length(active)); c2 = active[i2]; deleteat!(active, i2)
                p = next_node; next_node += 1
                push!(node_time, t)
                push!(edges, (p, c1, node_time[c1] - t))
                push!(edges, (p, c2, node_time[c2] - t))
                push!(active, p)
            end
        end
        root_old = active[1]
        id_map = Dict{Int,Int}(i => i for i in 1:n)
        id_map[root_old] = n + 1
        nxt = n + 2
        for u in (n+1):(next_node-1)
            u == root_old && continue
            id_map[u] = nxt; nxt += 1
        end
        E = Matrix{Int}(undef, length(edges), 2)
        el_sub_strict = Vector{Float64}(undef, length(edges))
        el_sub_relax = Vector{Float64}(undef, length(edges))
        nt = zeros(Float64, next_node - 1)
        for (o, nw) in id_map; nt[nw] = node_time[o]; end
        true_tmrca = nt[n + 1]
        for (e, (p, c, dt)) in enumerate(edges)
            E[e, 1] = id_map[p]; E[e, 2] = id_map[c]
            el_sub_strict[e] = rand(rng, Poisson(max(1e-9, seq_len * true_rate * dt))) / seq_len
            r_e = rand(rng, Gamma(4.0, true_rate / 4.0)) # CV = 0.5
            el_sub_relax[e] = rand(rng, Poisson(max(1e-9, seq_len * r_e * dt))) / seq_len
        end
        labels = ["t$(i)" for i in 1:n]
        tr_strict = PhyloTree(E, el_sub_strict, labels, ones(Int, n); node_time=nt)
        tr_relax  = PhyloTree(E, el_sub_relax,  labels, ones(Int, n); node_time=nt)

        # RTT rooting
        rtt = rtt_root(tr_strict, tip_times)
        @test rtt.r2 > 0.7
        @test abs(rtt.slope - true_rate) / true_rate < 0.25

        # LSD2 with bootstrap
        r_lsd = lsd_date(tr_strict, tip_times; seq_len=seq_len, rooted=false, n_boot=10, rng=StableRNG(11))
        @test r_lsd.method === :lsd2
        @test r_lsd.converged
        @test abs(r_lsd.rate - true_rate) / true_rate < 0.2
        @test abs(r_lsd.tmrca - true_tmrca) < 1.5
        @test r_lsd.rate_ci[1] < r_lsd.rate_ci[2]
        @test r_lsd.tmrca_ci[1] < r_lsd.tmrca_ci[2]
        # Exact primal feasibility: t_c - t_p >= 0
        for e in 1:size(r_lsd.tree.edge, 1)
            @test r_lsd.tree.node_time[r_lsd.tree.edge[e, 2]] >= r_lsd.tree.node_time[r_lsd.tree.edge[e, 1]] - 1e-10
        end

        # treedater strict + bootstrap
        r_tds = treedater_date(tr_strict, tip_times; seq_len=seq_len, strict_clock=true, rooted=false, n_boot=8, rng=StableRNG(12))
        @test r_tds.method === :treedater_strict
        @test r_tds.rate_cv == 0.0
        @test abs(r_tds.rate - true_rate) / true_rate < 0.2
        @test abs(r_tds.tmrca - true_tmrca) < 1.5
        @test r_tds.rate_ci[1] < r_tds.rate_ci[2]

        # treedater relaxed detects rate heterogeneity (CV > 0.15, loglik > strict_loglik)
        r_tdr = treedater_date(tr_relax, tip_times; seq_len=seq_len, strict_clock=false, rooted=false)
        @test r_tdr.method === :treedater_relaxed
        @test r_tdr.rate_cv > 0.15
        @test r_tdr.loglik > r_tdr.strict_loglik
        mb = 1.0 / 365.25
        for e in 1:size(r_tdr.tree.edge, 1)
            @test r_tdr.tree.node_time[r_tdr.tree.edge[e, 2]] - r_tdr.tree.node_time[r_tdr.tree.edge[e, 1]] >= mb - 1e-9
        end

        # Tip-date uncertainty bounds respected
        t_lo = copy(tip_times); t_hi = copy(tip_times)
        for i in 1:5; t_lo[i] -= 0.25; t_hi[i] += 0.25; end
        r_bnd = lsd_date(tr_strict, tip_times; seq_len=seq_len, date_bounds=(t_lo, t_hi), rooted=true)
        for i in 1:n
            @test t_lo[i] - 1e-9 <= r_bnd.tip_dates[i] <= t_hi[i] + 1e-9
        end
    end

    @testset "3. Fixed Zoonosis demography (true psi depletion) & ForwardDiff MASCOT" begin
        zp3 = model3_params()
        @test isapprox(R22_of(model1_params()), 0.0; atol=1e-12)
        @test 0.55 < R22_of(model15_params()) < 0.65
        @test R22_of(model2_params()) > 3.0

        # Verify solve_zoonosis_tfgy matches ModelFGY solveodes WITH true psi depletion!
        mod3 = ModelFGY(zp3; t0=0.0, tfin=zp3.t_peak)
        sol3 = solveodes(mod3; res=200)
        tfgy3 = solve_zoonosis_tfgy(zp3; t0=0.0, t1=zp3.t_peak, res=200)
        # At t = t_peak (idx = 1 in reverse-time TFGY, idx = end in forward sol3)
        @test isapprox(tfgy3.Ys[1][1], sol3.u[end][1]; rtol=1e-4)
        @test isapprox(tfgy3.Ys[1][2], sol3.u[end][2]; rtol=1e-4)
        # And verify Y1 with psi=4 differs from psi=0 (confirming old psi=0 bug is fixed!)
        tfgy2 = solve_zoonosis_tfgy(model2_params(); t0=0.0, t1=zp3.t_peak, res=200)
        @test abs(tfgy3.Ys[1][1] - tfgy2.Ys[1][1]) > 1.0

        # ForwardDiff gradient & Hessian through zoonosis_mascot_loglik
        rng = StableRNG(2026)
        tr2 = simulate_forward_backward_tree(model2_params(); n1=15, n2=15, rng=rng).binary_tree
        bdt2 = DatedTree(tr2; demes=["Y1", "Y2"], minEdgeLength=1e-5)
        bdt2.maxSampleTime = model2_params().t_peak
        f_ll(x) = zoonosis_mascot_loglik(bdt2, exp(x[1]), exp(x[2]), 0.0;
            base_params=model2_params(), res=150, finite_sample_F=true)
        x0 = [log(0.01), log(4.0)]
        g_ad = ForwardDiff.gradient(f_ll, x0)
        H_ad = ForwardDiff.hessian(f_ll, x0)
        @test all(isfinite, g_ad) && all(isfinite, H_ad)
        eps_fd = 1e-5
        g_fd = [(f_ll(x0 .+ eps_fd .* [1.0, 0.0]) - f_ll(x0 .- eps_fd .* [1.0, 0.0])) / (2 * eps_fd),
                (f_ll(x0 .+ eps_fd .* [0.0, 1.0]) - f_ll(x0 .- eps_fd .* [0.0, 1.0])) / (2 * eps_fd)]
        @test isapprox(g_ad, g_fd; rtol=1e-3, atol=1e-3)
    end

    @testset "4. Upgraded fit_mk2_ml (root_prior & unconstrained)" begin
        rng = StableRNG(2027)
        tr2 = simulate_forward_backward_tree(model2_params(); n1=15, n2=45, rng=rng).binary_tree
        mk_fix = fit_mk2_ml(tr2; root_prior=:fixed1, unconstrained=true, rng=StableRNG(1))
        mk_flt = fit_mk2_ml(tr2; root_prior=:flat, unconstrained=true, rng=StableRNG(1))
        mk_sta = fit_mk2_ml(tr2; root_prior=:stationary, unconstrained=true, rng=StableRNG(1))
        @test mk_fix.root_prob[1] == 1.0 && mk_fix.root_prob[2] == 0.0
        @test isapprox(sum(mk_flt.root_prob), 1.0; atol=1e-12)
        @test isapprox(sum(mk_sta.root_prob), 1.0; atol=1e-12)
        @test 0.0 <= mk_flt.pval_bidir <= 1.0
        @test mk_flt.loglik_bidir >= mk_flt.loglik_unidir - 1e-8
    end

    @testset "5. 3-Host Bridge-Host Cascade (Wildlife -> Bridge -> Human)" begin
        bp = bridge_host_params()
        tfgy_b = solve_bridge_host_tfgy(bp; res=200)
        @test length(tfgy_b.demes) == 3
        @test tfgy_b.Ys[1][1] > 1.0 && tfgy_b.Ys[1][2] > 1.0 && tfgy_b.Ys[1][3] > 1.0
        mod_b = ModelFGY(bp)
        sc_b = SampleConfiguration(vcat(fill("Y1", 10), fill("Y2", 10), fill("Y3", 10)), fill(bp.t_peak, 30))
        st_b = SimTree(mod_b, sc_b; rng=StableRNG(77))
        pt_b = simtree_to_phylotree(st_b)
        @test ntips(pt_b) == 30
        bdt_b = DatedTree(pt_b; demes=["Y1", "Y2", "Y3"], minEdgeLength=1e-5)
        bdt_b.maxSampleTime = bp.t_peak
        ll_b = colik_pik_fgy(bdt_b, tfgy_b; likelihood=:MASCOT, finite_sample_F=true, timeOfOriginBoundaryCondition=false)
        @test isfinite(ll_b)
        # ForwardDiff gradient w.r.t. log(eps12), log(eps23)
        g_b = ForwardDiff.gradient(v -> begin
            tf = solve_bridge_host_tfgy(bp; theta=Dict("eps12" => exp(v[1]), "eps23" => exp(v[2])), res=120)
            colik_pik_fgy(bdt_b, tf; likelihood=:MASCOT, finite_sample_F=true, timeOfOriginBoundaryCondition=false)
        end, [log(bp.eps12), log(bp.eps23)])
        @test all(isfinite, g_b)
    end

end

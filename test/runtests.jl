using Test
using Phylodynamics
using Phylodynamics.Zoonosis
using ModelingToolkit
using Catalyst
using SciMLBase
using StableRNGs
using DataFrames
using CSV
using LinearAlgebra
using ForwardDiff

include("documentation.jl")
include("generic_framework.jl")
include("coalescent_moments.jl")
include("coalescent_symbolics.jl")

@testset "Phylodynamics.jl Complete Test Suite" begin

    @testset "1. ModelingToolkit ReactionSystem & Stoichiometric Classification" begin
        bundle = build_zoonosis_reaction_system()
        specs = classify_phylodynamic_reactions(bundle.rs, bundle.infected)
        @test length(specs) == 12
        roles = [s.role for s in specs]
        @test count(==(:transmission), roles) == 4
        @test count(==(:removal), roles) == 4
        @test count(==(:demographic), roles) == 4

        # Check parent -> child demes for the 4 transmission reactions
        trans_pairs = [(s.parent_deme, s.child_deme) for s in specs if s.role === :transmission]
        @test (1, 1) in trans_pairs # Reservoir -> Reservoir
        @test (1, 2) in trans_pairs # Spillover 1 -> 2
        @test (2, 2) in trans_pairs # Human -> Human 2 -> 2
        @test (2, 1) in trans_pairs # Reverse zoonosis 2 -> 1

        # Verify Catalyst @reaction_network compatibility as well
        rn_cat = build_zoonosis_catalyst_network()
        sp_cat = Catalyst.species(rn_cat)
        y1_cat = sp_cat[findfirst(s -> occursin("Y1", string(s)), sp_cat)]
        y2_cat = sp_cat[findfirst(s -> occursin("Y2", string(s)), sp_cat)]
        specs_cat = classify_phylodynamic_reactions(rn_cat, [y1_cat, y2_cat])
        @test count(s -> s.role === :transmission, specs_cat) == 4
    end

    @testset "2. Forward ODE & Stochastic JumpProcesses Simulation from MTK" begin
        zp1 = model1_params()
        ode_res = simulate_ode_trajectory(zp1; saveat=0.0:1.0:12.85)
        @test ode_res.sol.retcode == ReturnCode.Success
        rng = StableRNG(123)
        jmp_res = simulate_stochastic_trajectory(zp1; rng=rng)
        @test jmp_res.sol.t[end] ≈ 12.85
    end

    @testset "3. Tree Simulation: Coalescent, Forward SSA, and Forward-Backward SSA from MTK" begin
        bundle = build_zoonosis_reaction_system()
        sp = bundle.species
        pr = bundle.params
        zp2 = model2_params()
        u0 = [sp.X1 => zp2.X1_0, sp.Y1 => zp2.Y1_0, sp.X2 => zp2.X2_0, sp.Y2 => zp2.Y2_0]
        p = [
            pr.nu1 => zp2.nu1, pr.mu1 => zp2.mu1, pr.gamma1 => zp2.gamma1, pr.m1 => zp2.m1,
            pr.beta => zp2.beta, pr.nu2 => zp2.nu2, pr.mu2 => zp2.mu2, pr.gamma2 => zp2.gamma2,
            pr.m2 => zp2.m2, pr.epsilon => zp2.epsilon, pr.phi => zp2.phi, pr.psi => zp2.psi
        ]
        tspan = (0.0, 12.85)
        samples = [sp.Y1 => 30, sp.Y2 => 30]
        tprob = TreeProblem(bundle.rs, bundle.infected, u0, tspan, p, samples)

        # (a) Deterministic CoalescentStepper
        tr_coal = solve(tprob, CoalescentStepper(); rng=StableRNG(101))
        @test ntips(tr_coal) == 60
        @test tr_coal.nnode == 59
        @test tr_coal.true_jumps_12 >= 1

        # (b) Forward-in-time stochastic simulation
        tr_fwd = solve(tprob, ForwardSSAStepper(); rng=StableRNG(102))
        @test ntips(tr_fwd) == 60
        @test tr_fwd.nnode == 59
        @test tr_fwd.true_jumps_12 >= 1

        # (c) Forward-backward stochastic reaction tree simulation
        tr_rem = solve(tprob, ForwardBackwardSSAStepper(); rng=StableRNG(103))
        @test ntips(tr_rem) == 60
        @test tr_rem.nnode == 59
        @test tr_rem.true_jumps_12 >= 1

        # Round-trip Newick serialization
        nwk = write_newick(tr_rem; include_metadata=true)
        tr_parsed = read_newick(nwk)
        @test ntips(tr_parsed) == 60
    end

    @testset "4. Analytical Backward Coalescent ODEs (Models 1, 2, 3)" begin
        # Cross-check against R reference (n1 = 100, n2 = 10, T = 12.85)
        df_10 = compute_canonical_summary(; n1=100.0, n2=10.0, T_sample=12.85)
        @test nrow(df_10) == 3
        @test isapprox(df_10.J_true_12[1], 10.0; atol=0.05)
        @test isapprox(df_10.J_pars_1to2[1], 9.69; atol=0.05)
        @test isapprox(df_10.J_pars_2to1[1], 32.65; atol=0.15)
        @test isapprox(df_10.J_pars_fitch[1], 9.67; atol=0.05)

        @test isapprox(df_10.J_true_12[2], 7.12; atol=0.05)
        @test isapprox(df_10.J_pars_1to2[2], 6.96; atol=0.05)
        @test isapprox(df_10.r_assort[2], 0.488; atol=0.01)

        @test isapprox(df_10.J_true_12[3], 8.09; atol=0.05)
        @test isapprox(df_10.J_true_21[3], 4.06; atol=0.05)
        @test df_10.J_pars_2to1[3] > df_10.J_pars_1to2[3] > df_10.J_pars_fitch[3]

        # Balanced sampling (n1 = 100, n2 = 100, T = 12.85)
        df_sum = compute_canonical_summary(; n1=100.0, n2=100.0, T_sample=12.85)
        @test isapprox(df_sum.J_true_12[1], 100.0; atol=0.1)
        @test isapprox(df_sum.J_true_21[1], 0.0; atol=1e-6)
        @test df_sum.r_assort[1] < 0.0
        @test isapprox(df_sum.J_true_12[2], 28.86; atol=0.2)
        @test df_sum.r_assort[2] > 0.35
        @test df_sum.J_true_21[3] > 4.0
        @test df_sum.J_pars_2to1[3] > df_sum.J_pars_1to2[3] > df_sum.J_pars_fitch[3]
    end

    @testset "5. Parsimony, Mk2 ML, Structured Coalescent (colik/ace), and Island Coalescent" begin
        rng = StableRNG(2026)
        t1 = simulate_forward_backward_tree(model1_params(); n1=40, n2=40, rng=rng).binary_tree
        t2 = simulate_forward_backward_tree(model2_params(); n1=40, n2=40, rng=rng).binary_tree
        t3 = simulate_forward_backward_tree(model3_params(); n1=40, n2=40, rng=rng).binary_tree

        pc1 = parsimony_counts(t1)
        pc3 = parsimony_counts(t3)
        @test pc1.J_pars_1to2 >= pc1.J_pars_fitch
        @test pc3.J_fitch_12 + pc3.J_fitch_21 == pc3.J_pars_fitch

        mk3 = fit_mk2_ml(t3; n_maps=20, rng=rng)
        @test mk3.J_ml_bidir_tot >= pc3.J_pars_fitch * 0.8
        @test isfinite(mk3.loglik_unidir) && isfinite(mk3.loglik_bidir)

        # Structured coalescent colik (PL2, PL1, QL) and ace
        bdt2 = DatedTree(t2; demes=["Y1", "Y2"])
        dm2 = zoonosis_demographic_process(model2_params())
        theta2 = Dict("epsilon" => 0.01, "phi" => 4.0, "psi" => 0.0)
        ll_ql  = colik(bdt2, theta2, dm2; res=200, likelihood=:QL, timeOfOriginBoundaryCondition=false)
        ll_pl1 = colik(bdt2, theta2, dm2; res=200, likelihood=:PL1, timeOfOriginBoundaryCondition=false)
        ll_pl2 = colik(bdt2, theta2, dm2; res=200, likelihood=:PL2, timeOfOriginBoundaryCondition=false)
        @test isfinite(ll_ql) && isfinite(ll_pl1) && isfinite(ll_pl2)

        bdt2_ace = ace(bdt2, theta2, dm2; res=100, likelihood=:PL2, timeOfOriginBoundaryCondition=false)
        @test size(bdt2_ace.acestates) == (2, bdt2.n + bdt2.Nnode)
        @test all(!isnan, bdt2_ace.acestates[:, bdt2.n + 1])

        # Equilibrium island model ML
        fit_pl = island_coalescent_ml(t2; maxiters=80, likelihood=:QL)
        @test isfinite(fit_pl.loglik)
        @test nrow(fit_pl.ace) == bdt2.n + bdt2.Nnode

        # Regression test: PL2 & PL1 coalescent non-occurrence conditioning match under strong Ne contrast,
        # and diagonal-F island ace preserves identical daughter priors at coalescent nodes without Ne reweighting.
        dm_isl = gen_island_model(["Y1", "Y2"])
        th_contrast = Dict("Ne1" => 0.5, "Ne2" => 50.0, "mu12" => 0.1, "mu21" => 0.05)
        ll_isl_pl2 = colik(bdt2, th_contrast, dm_isl; t0=-10.0, res=10, likelihood=:PL2, step_size_res=10)
        ll_isl_pl1 = colik(bdt2, th_contrast, dm_isl; t0=-10.0, res=10, likelihood=:PL1, step_size_res=10)
        @test isfinite(ll_isl_pl2) && isfinite(ll_isl_pl1)
        @test abs(ll_isl_pl2 - ll_isl_pl1) < 1e-2
        bdt_isl_ace = ace(bdt2, th_contrast, dm_isl; t0=-10.0, res=20, likelihood=:PL2)
        @test all(isapprox.(sum(bdt_isl_ace.acestates; dims=1), 1.0; atol=1e-6))
        @test all(x -> -1e-9 <= x <= 1.0 + 1e-9, bdt_isl_ace.acestates)
        y1_nodes = [u for u in (bdt_isl_ace.n + 1):(bdt_isl_ace.n + bdt_isl_ace.Nnode) if bdt_isl_ace.lstates[1, u] > 0.9]
        @test !isempty(y1_nodes)
        @test all(u -> bdt_isl_ace.acestates[1, u] > 0.9, y1_nodes)

        # Forward-rate vs backward-rate exact equivalence in gen_island_model
        dm_back = gen_island_model(["Y1", "Y2"]; rate_mode=:backward)
        dm_fwd  = gen_island_model(["Y1", "Y2"]; rate_mode=:forward)
        ne1_v, ne2_v = 3.5, 14.0
        f12_v, f21_v = 0.25, 0.08
        # Backward rate l -> k equals forward rate k -> l times Ne_k / Ne_l
        mu21_v = f12_v * ne1_v / ne2_v
        mu12_v = f21_v * ne2_v / ne1_v
        th_fwd  = Dict("Ne1" => ne1_v, "Ne2" => ne2_v, "f12" => f12_v, "f21" => f21_v)
        th_back = Dict("Ne1" => ne1_v, "Ne2" => ne2_v, "mu21" => mu21_v, "mu12" => mu12_v)
        tfgy_fwd  = dm_fwd(th_fwd, nothing, -10.0, bdt2.maxSampleTime; res=10)
        tfgy_back = dm_back(th_back, nothing, -10.0, bdt2.maxSampleTime; res=10)
        @test maximum(abs.(tfgy_fwd.Gs[1] .- tfgy_back.Gs[1])) < 1e-10
        ll_fwd_eq  = colik_pik_fgy(bdt2, tfgy_fwd; likelihood=:PL2)
        ll_back_eq = colik_pik_fgy(bdt2, tfgy_back; likelihood=:PL2)
        @test abs(ll_fwd_eq - ll_back_eq) < 1e-12

        # Padé(6,6) generic matrix exponential accuracy vs LinearAlgebra.exp
        A_test = [-1.8 0.6 0.4; 0.9 -1.1 0.5; 0.9 0.5 -0.9]
        @test maximum(abs.(Phylodynamics._mat_exp_generic(BigFloat.(A_test)) .- exp(A_test))) < 1e-13

        # ForwardDiff gradient of colik_pik_fgy vs central finite differences (< 1e-5)
        x_grad = [log(2.5), log(8.0), log(0.15), log(0.07)]
        for lik in (:PL2, :PL1, :QL)
            f_ll = function (x)
                th = Dict("Ne1" => exp(x[1]), "Ne2" => exp(x[2]), "f12" => exp(x[3]), "f21" => exp(x[4]))
                tfgy = dm_fwd(th, nothing, -10.0, bdt2.maxSampleTime; res=10)
                return colik_pik_fgy(bdt2, tfgy; likelihood=lik, step_size_res=10)
            end
            g_ad = Phylodynamics.ForwardDiff.gradient(f_ll, x_grad)
            h_fd = 1e-5
            g_fd = [begin
                xp = copy(x_grad); xm = copy(x_grad)
                xp[i] += h_fd; xm[i] -= h_fd
                (f_ll(xp) - f_ll(xm)) / (2 * h_fd)
            end for i in 1:length(x_grad)]
            @test all(isfinite, g_ad)
            @test maximum(abs.(g_ad .- g_fd)) < 1e-5
        end

        # Forward-rate MAP + hierarchical LBFGS + Laplace/Hessian CIs
        # Verify MAP prior prevents Ne/rate boundary blow-up even on sparse-migration Model 1 tree
        prior_map = (log_ne_mean = 1.0, log_ne_sd = 2.0, log_rate_mean = -2.3, log_rate_sd = 1.25)
        fit_map = phylandml(
            t1;
            likelihood = :PL2,
            rate_mode = :forward,
            prior = prior_map,
            optimizer = :lbfgs,
            hierarchical_init = true,
            use_autodiff = true,
            maxiters = 100
        )
        @test isfinite(fit_map.loglik)
        @test all(k -> 1e-3 < fit_map.coef[k] < 1e3, fit_map.demes)
        @test all(x -> -10.0 < x < 6.0, fit_map.logcoef[(length(fit_map.demes) + 1):end])

        lci = laplace_confint_phylandml(fit_map; prior = prior_map, rate_mode = :forward, likelihood = :PL2)
        @test nrow(lci.table) == length(fit_map.logcoef)
        @test lci.method in (:forwarddiff, :forwarddiff_fd)
        @test all(isfinite, lci.table.ci_lower) && all(isfinite, lci.table.ci_upper)
        @test all(r -> r.ci_lower < r.estimate < r.ci_upper, eachrow(lci.table))

        # Multi-threaded phylogenetic tree-ensemble pooling (boot_phylandml & ensemble_island_coalescent)
        function _scale_tree_branches(tr::PhyloTree, scale::Float64)
            PhyloTree(
                copy(tr.edge),
                tr.edge_length .* scale,
                copy(tr.tip_label),
                copy(tr.tip_state),
                copy(tr.node_state),
                tr.node_time .* scale,
                tr.nnode,
                tr.true_jumps_12,
                tr.true_jumps_21,
                tr.true_jump_times_12 .* scale,
                tr.true_jump_times_21 .* scale
            )
        end
        trees_ens = PhyloTree[
            _scale_tree_branches(t2, 0.9),
            _scale_tree_branches(t2, 1.0),
            _scale_tree_branches(t2, 1.15)
        ]

        boot_par = boot_phylandml(
            trees_ens;
            parallel = true,
            compute_rubin = true,
            likelihood = :PL2,
            rate_mode = :forward,
            prior = prior_map,
            optimizer = :lbfgs,
            maxiters = 80
        )
        @test length(boot_par.fits) == 3
        @test boot_par.demes == ["Y1", "Y2"]
        @test nrow(boot_par.ci) == 4
        @test all(k -> haskey(boot_par.root_probs, k), boot_par.demes)
        @test isapprox(sum(values(boot_par.root_probs)), 1.0; atol=1e-9)
        @test all(v -> 0.0 <= v <= 1.0, values(boot_par.root_probs))
        @test size(boot_par.mean_jumps) == (2, 2)
        @test all(boot_par.jumps_q025 .<= boot_par.jumps_q975 .+ 1e-12)
        @test all(x -> x >= 0.0 && isfinite(x), boot_par.mean_jumps)
        @test boot_par.rubin !== nothing
        @test nrow(boot_par.rubin) == 4

        ens_par = ensemble_island_coalescent(
            trees_ens;
            parallel = true,
            compute_laplace = true,
            rate_mode = :forward,
            prior = prior_map,
            likelihood = :PL2,
            optimizer = :lbfgs,
            maxiters = 80
        )
        ens_ser = ensemble_island_coalescent(
            trees_ens;
            parallel = false,
            compute_laplace = true,
            rate_mode = :forward,
            prior = prior_map,
            likelihood = :PL2,
            optimizer = :lbfgs,
            maxiters = 80
        )
        @test ens_par isa IslandEnsembleFit
        @test ens_par.n_trees == 3
        @test nrow(ens_par.summary) == 4
        @test all(isfinite, ens_par.summary.estimate)
        @test all(isfinite, ens_par.summary.ci_lower) && all(isfinite, ens_par.summary.ci_upper)
        @test all(r -> r.ci_lower < r.estimate < r.ci_upper, eachrow(ens_par.summary))
        @test all(f -> 0.0 <= f <= 1.0, ens_par.f_tree_var)
        @test any(f -> f > 0.0, ens_par.f_tree_var)
        @test isapprox(sum(values(ens_par.root_probs)), 1.0; atol=1e-9)
        @test all(v -> 0.0 <= v <= 1.0, values(ens_par.root_probs))
        @test size(ens_par.mean_jumps) == (2, 2)
        @test all(isapprox.(ens_par.rubin_var_total, ens_par.rubin_var_within .+ (1.0 + 1.0 / 3.0) .* ens_par.rubin_var_between; rtol=1e-12, atol=1e-12))
        @test isapprox(ens_par.rubin_log_mean, ens_ser.rubin_log_mean; atol=1e-10, rtol=1e-10)
        @test isapprox(ens_par.rubin_var_total, ens_ser.rubin_var_total; atol=1e-10, rtol=1e-10)
        @test isapprox(ens_par.mean_jumps, ens_ser.mean_jumps; atol=1e-10, rtol=1e-10)
        for d in ens_par.demes
            @test isapprox(ens_par.root_probs[d], ens_ser.root_probs[d]; atol=1e-10)
        end

        # Exact adaptive :SC ODE (Müller et al. 2018 Eq. 2), xF-independence, and ForwardDiff gradient
        ll_sc_tfgy = colik(bdt2, th_contrast, dm_isl; t0=-10.0, res=10, likelihood=:SC)
        ll_sc_direct = sc_colik(bdt2, [0.5, 50.0], [0.0 0.1; 0.05 0.0])
        @test isfinite(ll_sc_tfgy) && isfinite(ll_sc_direct)
        @test abs(ll_sc_tfgy - ll_sc_direct) < 1e-6
        dm_isl_xf1 = gen_island_model(["Y1", "Y2"]; xF=1.0)
        dm_isl_xf7 = gen_island_model(["Y1", "Y2"]; xF=1e7)
        @test abs(colik(bdt2, th_contrast, dm_isl_xf1; t0=-10.0, res=10, likelihood=:SC) - ll_sc_direct) < 1e-6
        @test abs(colik(bdt2, th_contrast, dm_isl_xf7; t0=-10.0, res=10, likelihood=:SC) - ll_sc_direct) < 1e-6

        # Verify ForwardDiff.gradient through sc_colik matches central finite differences
        function _sc_obj_ad(lp)
            Ne_v = [exp(lp[1]), exp(lp[2])]
            mb = [zero(lp[1]) exp(lp[3]); exp(lp[4]) zero(lp[1])]
            return sc_colik(bdt2, Ne_v, mb; rtol=1e-7, atol=1e-9)
        end
        lp_test = [log(0.8), log(25.0), log(0.12), log(0.06)]
        g_ad_m = ForwardDiff.gradient(_sc_obj_ad, lp_test)
        g_fd_m = zeros(4)
        for i in 1:4
            xp = copy(lp_test); xp[i] += 1e-5
            xm = copy(lp_test); xm[i] -= 1e-5
            g_fd_m[i] = (_sc_obj_ad(xp) - _sc_obj_ad(xm)) / 2e-5
        end
        @test all(isfinite, g_ad_m)
        @test maximum(abs.(g_ad_m .- g_fd_m)) < 1e-4

        # Coalescent-conditioned ace + Van Loan CTMC branch jumps vs uniformisation stochastic mapping
        tfgy_m = dm_isl(th_contrast, nothing, -10.0, bdt2.maxSampleTime; res=20)
        bdt_ace_m = ace(bdt2, tfgy_m; likelihood=:SC, conditioned=true)
        @test length(bdt_ace_m.edge_joints) == size(bdt2.tree.edge, 1)
        @test all(isapprox.(sum(bdt_ace_m.acestates; dims=1), 1.0; atol=1e-6))
        J_vl = expected_branch_jumps(bdt_ace_m, tfgy_m; direction=:backward)
        smap = stochastic_map_jumps(bdt_ace_m, tfgy_m; n_maps=120, rng=StableRNG(2026), direction=:backward)
        @test all(isfinite, J_vl) && all(>=(0.0), J_vl)
        @test isapprox(sum(smap.mean), sum(J_vl); rtol=0.10)

        # Piecewise-constant Skyline GMRF island model (with exact :SC ODE + ForwardDiff)
        dm_sky_const = gen_skyline_island_model(["Y1", "Y2"], 3; rate_mode=:backward)
        ll_sky_eq = colik(bdt2, th_contrast, dm_sky_const; t0=-10.0, res=30, likelihood=:SC)
        @test abs(ll_sky_eq - ll_sc_direct) < 1e-5
        fit_sky = skyline_island_ml(
            t2; n_epochs=3, likelihood=:SC, rate_mode=:forward,
            prior=(log_ne_mean=1.0, log_ne_sd=2.0, gmrf_sd=0.5, log_rate_mean=-2.3, log_rate_sd=1.25),
            maxiters=60, use_autodiff=true, jump_method=:vanloan
        )
        @test fit_sky isa SkylineIslandFit
        @test isfinite(fit_sky.loglik) && isfinite(fit_sky.logpost)
        @test size(fit_sky.ne_matrix) == (2, 3)
        @test isapprox(sum(fit_sky.root_probs), 1.0; atol=1e-6)
        @test all(isfinite, fit_sky.expected_jumps)

        # Combined :SC + ForwardDiff + Van Loan + Rubin-pooled ensemble
        ens_sc = ensemble_island_coalescent(
            trees_ens; parallel=true, compute_laplace=true,
            rate_mode=:forward, prior=prior_map, likelihood=:SC,
            optimizer=:lbfgs, maxiters=80, jump_method=:vanloan
        )
        @test ens_sc isa IslandEnsembleFit
        @test all(isfinite, ens_sc.summary.estimate)
        @test all(r -> r.ci_lower < r.estimate < r.ci_upper, eachrow(ens_sc.summary))
        @test isapprox(sum(values(ens_sc.root_probs)), 1.0; atol=1e-9)

        # Stiff-migration SC Strang-splitting fast path: zero DOPRI5 warnings and exact ForwardDiff gradient
        bdt_stiff = bdt2
        ll_stiff = @test_logs sc_colik(bdt_stiff, [50.0, 5.0], [0.0 1e7; 1e-3 0.0])
        @test isfinite(ll_stiff)
        f_stiff_ad(v) = sc_colik(bdt_stiff, [exp(v[1]), exp(v[2])], [0.0 exp(v[3]); exp(v[4]) 0.0])
        x_stiff = [log(50.0), log(5.0), log(1e7), log(1e-3)]
        g_ad_stiff = ForwardDiff.gradient(f_stiff_ad, x_stiff)
        eps_s = 1e-6
        g_fd_stiff = [(f_stiff_ad(x_stiff .+ eps_s .* (1:4 .== i)) - f_stiff_ad(x_stiff .- eps_s .* (1:4 .== i))) / (2 * eps_s) for i in 1:4]
        @test all(isfinite, g_ad_stiff)
        @test maximum(abs.(g_ad_stiff .- g_fd_stiff) ./ max.(1.0, abs.(g_fd_stiff))) < 1e-5
    end

    @testset "6. Reference Data Verification" begin
        ref_dir = isdir(joinpath(@__DIR__, "..", "zoonosis_phylodynamics", "data")) ?
            joinpath(@__DIR__, "..", "zoonosis_phylodynamics", "data") :
            joinpath(@__DIR__, "..", "..", "zoonosis_phylodynamics", "data")
        if isdir(ref_dir)
            # (a) Forward ODE trajectories (7-digit agreement)
            df_fwd_r = CSV.read(joinpath(ref_dir, "ode_forward_trajectories.csv"), DataFrame)
            for (m_r, zp) in [("Model1_Spillover", model1_params()), ("Model2_H2H", model2_params()), ("Model3_RevZoonosis", model3_params())]
                sub_r = filter(r -> r.model == m_r && r.time <= 12.85, df_fwd_r)
                sol_jl = solve_forward_epidemic(zp; dt=0.01).sol
                max_rel_Y1 = maximum(abs(sol_jl(r.time)[2] - r.Y1) / max(r.Y1, 1.0) for r in eachrow(sub_r))
                max_rel_Y2 = maximum(abs(sol_jl(r.time)[4] - r.Y2) / max(r.Y2, 1.0) for r in eachrow(sub_r))
                @test max_rel_Y1 < 1e-6
                @test max_rel_Y2 < 1e-6
            end

            # (b) Unchanged moments retain their R references. Historical directional
            # columns violate class conservation; corrected equations and trajectories
            # are checked in coalescent_symbolics.jl and coalescent_moments.jl.
            df_curve_r = CSV.read(joinpath(ref_dir, "coalescent_model2_n1_curve.csv"), DataFrame)
            for n1_val in [10, 50, 100]
                row_r = filter(r -> r.n1 == n1_val, df_curve_r)[1, :]
                s2 = solve_coalescent_odes(model2_params(); n1=Float64(n1_val), n2=10.0).summary
                s3 = solve_coalescent_odes(model3_params(); n1=Float64(n1_val), n2=10.0).summary
                @test isapprox(s2.r_assort, row_r.m2_r; atol=1e-3)
                @test isapprox(s3.J_pars_fitch, row_r.m3_J_Fitch; atol=5e-3)
                @test isapprox(s3.J_true_21, row_r.m3_Js21; atol=5e-3)
            end

            # (c) Exact parsimony (81/81 trees) and Mk2 ML agreement on ReMASTER NEXUS trees
            df_mk_r = filter(r -> r.source == "ReMASTER", CSV.read(joinpath(ref_dir, "parsimony_mk2_summary.csv"), DataFrame))
            for (m_r, prefix) in [
                ("Model1_Spillover", "remaster_Model1_Spillover"),
                ("Model2_H2H", "remaster_Model2_H2H"),
                ("Model3_RevZoonosis", "remaster_Model3_RevZoonosis")
            ]
                trees = read_newick_file(joinpath(ref_dir, "$(prefix)_n1_100_n2_10.binary.trees"))
                @test length(trees) == 9
                for (tid, tr_raw) in enumerate(trees)
                    tr = collapse_singletons(tr_raw)
                    pc = parsimony_counts(tr)
                    mk = fit_mk2_ml(tr; n_maps=5)
                    row_r = filter(r -> r.model == m_r && r.n1 == 100 && r.tree_id == tid, df_mk_r)[1, :]
                    @test pc.J_pars_1to2 == row_r.cs_jumps
                    @test pc.J_pars_2to1 == row_r.cs21_jumps
                    @test pc.J_pars_fitch == row_r.fitch_jumps
                    @test isapprox(sum(tr.edge_length), row_r.tree_length; atol=1e-9)
                    @test isapprox(log(mk.q_unidir), row_r.log_q12_mle; atol=1e-4)
                    @test isapprox(mk.loglik_unidir, row_r.mk2_loglik; atol=1e-6)
                end
            end
        end
    end

    include("glct_and_ad_tips.jl")
    include("moments_and_pde.jl")
    include("stochastic_pf.jl")
    include("sc_bridge_guide.jl")
    include("sc_da_proposal.jl")
    include("tree_dating_and_zoonosis.jl")
    include("test_saasi.jl")
    include("test_mtbd_duality.jl")
    include("test_audit_regressions.jl")

end

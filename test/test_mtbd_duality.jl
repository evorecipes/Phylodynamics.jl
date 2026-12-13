using Test
using Phylodynamics
using LinearAlgebra

@testset "Volz SC <-> SAASI/MTBD Duality, Nonlinear MTBD, & P0 Fixes" begin
    nwk = "(((A1:1.2,B1:0.7):1.5,(A2:0.9,B2:1.4):1.1):1.3,(A3:2.0,B3:1.6):1.8);"
    tr = read_newick(nwk)
    tips = ["A", "B", "A", "B", "A", "B"]
    ssts = zeros(Float64, length(tips), 2)
    for (i, s) in enumerate(tips)
        ssts[i, s == "A" ? 1 : 2] = 1.0
    end
    bdt = DatedTree(tr; sampleStates = ssts, demes = ["A", "B"])

    @testset "1. General MTBD reduces identically to SAASI (modulo (n-1)*log(2))" begin
        sp = SAASIParams(["A", "B"], [0.9, 1.4], [0.25, 0.35], [0.05, 0.30]; root_prior = [0.6, 0.4])
        Q = [-0.15 0.15; 0.08 -0.08]
        sa_res = saasi(bdt, Q, sp)
        mp = MTBDParams(sp, Q)
        mt_res = mtbd_ace(tr, tips, mp)
        @test abs((mt_res.loglik - sa_res.loglik) - (ntips(tr) - 1) * log(2.0)) < 1e-10
        @test maximum(abs.(mt_res.node_probs .- sa_res.node_probs)) < 1e-12
    end

    @testset "2. Exact Volz <-> SAASI Duality Theorem (pure migration)" begin
        sp = SAASIParams(["A", "B"], [0.9, 1.4], [0.25, 0.35], [0.05, 0.30]; root_prior = [0.6, 0.4])
        Q = [-0.15 0.15; 0.08 -0.08]
        mp = MTBDParams(sp, Q)
        d = verify_volz_mtbd_duality(tr, tips, mp, [10.0, 2.0])
        @test d.ltt_max_rel_err < 1e-9
        @test d.post_tilted_max_err < 1e-8
        @test d.loglik_duality_err < 1e-8
    end

    @testset "3. Exact Volz <-> General Cross-Deme MTBD Duality (lambda_ij > 0, psi + rho)" begin
        lam = [0.85 0.22; 0.07 1.15]
        Q = [-0.10 0.10; 0.05 -0.05]
        mp = MTBDParams(["A", "B"], lam, Q, [0.2, 0.3], [0.04, 0.25];
                        rho = [0.05, 0.20], root_prior = [0.7, 0.3])
        d = verify_volz_mtbd_duality(tr, tips, mp, [15.0, 3.0])
        @test d.ltt_max_rel_err < 1e-10
        @test d.post_tilted_max_err < 1e-8
        @test d.loglik_duality_err < 1e-8

        # Nonlinear MTBD on exact same linear TFGY agrees closely
        nl = nonlinear_mtbd_ace(tr, tips, d.tfgy, mp.mu, mp.psi;
                              rho = mp.rho, root_prior = mp.root_prior, n_sub = 12)
        @test abs(nl.loglik - d.ll_mtbd) < 1e-5
        @test maximum(abs.(nl.node_probs .- d.mtbd_node_probs)) < 1e-6
    end

    @testset "4. Time-ordered subdivided Van Loan matches exact single-step on constant TFGY" begin
        dm = gen_island_model(["A", "B"]; rate_mode = :forward)
        th = Dict("Ne1" => 10.0, "Ne2" => 2.0, "f12" => 0.15, "f21" => 0.04)
        tfgy_c = dm(th, nothing, 0.0, 6.0; res = 40)
        bdt_a = ace(bdt, tfgy_c; likelihood = :SC, conditioned = true)
        j1 = expected_branch_jumps(bdt_a, tfgy_c; direction = :backward, n_sub = 1)
        j8 = expected_branch_jumps(bdt_a, tfgy_c; direction = :backward, n_sub = 8)
        @test maximum(abs.(j1 .- j8)) < 1e-11
        @test j1[1, 2] >= 0.0 && j1[2, 1] >= 0.0
    end

    @testset "5. PhylandFit tracks rate_mode and converged + multistart support" begin
        tr_lbl = read_newick("(((t1_A:1.2,t2_B:0.7):1.5,(t3_A:0.9,t4_B:1.4):1.1):1.3,(t5_A:2.0,t6_B:1.6):1.8);")
        fit_f = phylandml(tr_lbl; delimiter = "_", likelihood = :SC, rate_mode = :forward,
                          maxiters = 80, n_restarts = 2)
        @test fit_f.rate_mode === :forward
        @test fit_f.converged isa Bool
        @test isfinite(fit_f.loglik)
        ci1 = confint_phylandml(fit_f, 1; likelihood = :SC, np = 5)
        @test length(ci1.ll) >= 5
    end
end

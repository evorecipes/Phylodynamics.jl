# Regression tests for mathematical audit counterexamples (Phylodynamics.jl v0.4.1)

@testset "Mathematical Audit Regressions (C3, C6, C7, C9, C10, M7, M8)" begin
    # C10: Exact Gamma infection-age survival Dual derivatives (a=10, mu=1, cv2=1)
    @testset "C10: Gamma infection-age survival AD exactness" begin
        a_test = 10.0
        g_mu = ForwardDiff.derivative(μ -> kernel_gamma(μ, 1.0).survival(a_test), 1.0)
        exact_g_mu = (a_test / 1.0^2) * exp(-a_test)
        @test g_mu > 0.0
        @test isapprox(g_mu, exact_g_mu; rtol = 1e-11, atol = 1e-14)

        # Derivative w.r.t. cv2 (shape k = 1/cv2) and age a
        g_c2 = ForwardDiff.derivative(c2 -> kernel_gamma(2.0, c2).survival(3.5), 0.5)
        fd_c2 = (kernel_gamma(2.0, 0.5 + 1e-6).survival(3.5) - kernel_gamma(2.0, 0.5 - 1e-6).survival(3.5)) / 2e-6
        @test isapprox(g_c2, fd_c2; rtol = 1e-7, atol = 1e-9)

        k_g = kernel_gamma(2.0, 0.5)
        g_a = ForwardDiff.derivative(a -> k_g.survival(a), 3.5)
        fd_a = (k_g.survival(3.5 + 1e-6) - k_g.survival(3.5 - 1e-6)) / 2e-6
        @test isapprox(g_a, fd_a; rtol = 1e-8, atol = 1e-10)
    end

    # C6: MTBD adaptive Magnus step controller tracks full cross-deme generator M(E(t))
    @testset "C6: MTBD cross-deme adaptive Magnus counterexample" begin
        parent = [3, 3, 0]
        children = [Int[], Int[], [1, 2]]
        heights = [0.0, 0.0, 4.0]
        tip_states = [1, 2]
        lam = [0.0 1.0; 0.0 0.0]
        Q = zeros(2, 2)
        mu = [0.0, 0.0]
        psi = [0.0, 1.0]
        rho = [1.0, 0.5]
        root_prior = [1.0, 0.0]

        h_r = 4.0
        ll_exact = log(0.25) - 2.0 * h_r + 0.5 * (1.0 - exp(-h_r))
        grad_exact = -2.0 + 0.5 * exp(-h_r)

        ll_impl = mtbd_loglik_arrays(parent, children, heights, tip_states, lam, Q, mu, psi; rho = rho, root_prior = root_prior)
        @test isapprox(ll_impl, ll_exact; atol = 1e-6)

        gh = zeros(3)
        ll_g = mtbd_loglik_and_height_grad!(gh, parent, children, heights, tip_states, lam, Q, mu, psi; rho = rho, root_prior = root_prior)
        @test isapprox(ll_g, ll_exact; atol = 1e-6)
        @test isapprox(gh[3], grad_exact; atol = 1e-5)

        eps_h = 1e-6
        fd_g = (mtbd_loglik_arrays(parent, children, [0.0, 0.0, h_r + eps_h], tip_states, lam, Q, mu, psi; rho = rho, root_prior = root_prior) -
                mtbd_loglik_arrays(parent, children, [0.0, 0.0, h_r - eps_h], tip_states, lam, Q, mu, psi; rho = rho, root_prior = root_prior)) / (2 * eps_h)
        @test isapprox(gh[3], fd_g; atol = 1e-5)
    end

    # M7: GLCT scale-invariant resolvent check for long-duration 10-stage Erlang
    @testset "M7: GLCT stable_stage_distribution scale invariance" begin
        spec = ph_erlang(10, 200.0)
        r = exact_growth_rate(spec, 1e-4)
        v = stable_stage_distribution(spec, r)
        v_ref = (r * I - spec.A') \ spec.alpha
        v_ref ./= sum(v_ref)
        @test isapprox(v, v_ref; atol = 1e-10)
        @test v[1] > 0.001 && v[10] < 0.5
        # Very long mean duration still accepted by PhaseTypeSpec
        @test nstages(ph_erlang(10, 500.0)) == 10
    end

    # C7: PFPrefixCheckpoint refuses guided->unguided reuse and override_event_seeds mismatch
    @testset "C7: PFPrefixCheckpoint guide provenance & override seeds" begin
        lbdp = make_lbdp_model()
        t_tr = parse_mgp_newick(
            "((t1[&&PhyloPOMP type=sample]:0.8,t2[&&PhyloPOMP type=sample]:1.1):0.4,(t3[&&PhyloPOMP type=sample]:0.9,t4[&&PhyloPOMP type=sample]:1.2):0.3):0.2;",
            t0 = 0.0, time = 1.8,
        )
        u0 = [5.0]; pv = (λ = 1.5, μ = 0.8, ψ = 0.5, χ = 0.2)
        ll_g, ws, ckpt_g, k0 = pf_loglik_prefix!(nothing, nothing, lbdp, t_tr, u0, pv, UInt64(42); Np = 64, mode = :exact_jump, use_sc_bridge = true)
        @test k0 == 0 && ckpt_g.used_sc_bridge
        # Unguided run must NOT reuse guided checkpoint
        ll_u, ws, ckpt_u, k_u = pf_loglik_prefix!(ws, ckpt_g, lbdp, t_tr, u0, pv, UInt64(42); Np = 64, mode = :exact_jump, use_sc_bridge = false)
        ll_u_ref, _, _, _ = pf_loglik_prefix!(nothing, nothing, lbdp, t_tr, u0, pv, UInt64(42); Np = 64, mode = :exact_jump, use_sc_bridge = false)
        @test k_u == 0
        @test ll_u == ll_u_ref

        # Changed override_event_seeds must invalidate mismatched prefix and match full replay
        bad_seeds = copy(ckpt_u.event_seeds)
        bad_seeds[1] ⊻= UInt64(0x123456789abcdef0)
        ll_ov, _, _, k_ov = pf_loglik_prefix!(ws, ckpt_u, lbdp, t_tr, u0, pv, UInt64(42); Np = 64, mode = :exact_jump, override_event_seeds = bad_seeds)
        ll_ov_ref, _, _, _ = pf_loglik_prefix!(nothing, nothing, lbdp, t_tr, u0, pv, UInt64(42); Np = 64, mode = :exact_jump, override_event_seeds = bad_seeds, force_full_replay = true)
        @test k_ov == 0
        @test ll_ov == ll_ov_ref
    end

    # C9 & C3: sc_mgp_surrogate_loglik_ad skyline boundary splitting + rho=1 positive support
    @testset "C9 & C3: Surrogate AD skyline parity and rho=1 support" begin
        lbdp = make_lbdp_model()
        t_one = parse_mgp_newick("(t1[&&PhyloPOMP type=sample]:0.9):0.1;", t0 = 0.0, time = 1.0)
        p_base = pack_params(lbdp, (λ = 0.0, μ = 0.0, ψ = 1.0, χ = 0.0))
        p_hi   = pack_params(lbdp, (λ = 0.0, μ = 0.0, ψ = 101.0, χ = 0.0))
        sky = SkylineSchedule([0.10, 0.12], [p_base, p_hi, p_base])

        ll_f64 = sc_mgp_surrogate_loglik(lbdp, t_one, [1.0], p_base; include_sampling = true, n_grid = 3, skyline = sky)
        g_ad = ForwardDiff.derivative(x -> sc_mgp_surrogate_loglik_ad(lbdp, t_one, [x], p_base; include_sampling = true, n_grid = 3, skyline = sky), 1.0)
        fd_f64 = (sc_mgp_surrogate_loglik(lbdp, t_one, [1.0 + 1e-6], p_base; include_sampling = true, n_grid = 3, skyline = sky) -
                  sc_mgp_surrogate_loglik(lbdp, t_one, [1.0 - 1e-6], p_base; include_sampling = true, n_grid = 3, skyline = sky)) / 2e-6
        @test isapprox(ll_f64, -3.0; atol = 1e-10)
        @test isapprox(g_ad, -2.0; atol = 1e-10)
        @test isapprox(g_ad, fd_f64; atol = 1e-7)

        # C3: rho=1 pulse with deterministic prevalence > sampled count remains finite (preserves support)
        rp1 = [RhoSamplePulse(1.0, [1.0], false)]
        ll_r1 = sc_mgp_surrogate_loglik(lbdp, t_one, [3.0], (λ = 0.0, μ = 0.0, ψ = 0.0, χ = 0.0); include_sampling = true, rho_pulses = rp1)
        g_r1 = ForwardDiff.derivative(x -> sc_mgp_surrogate_loglik_ad(lbdp, t_one, [x], (λ = 0.0, μ = 0.0, ψ = 0.0, χ = 0.0); include_sampling = true, rho_pulses = rp1), 3.0)
        @test isfinite(ll_r1) && isfinite(g_r1)
    end
end

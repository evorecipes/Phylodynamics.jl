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

    # M9: Dual-preserving kernel_from_phasetype through solve_infection_age_tfgy
    @testset "M9: Dual-preserving kernel_from_phasetype" begin
        f_pt(r_val) = begin
            T = typeof(r_val)
            spec = PhaseTypeSpec("PT2", T[1.0, 0.0], T[-r_val r_val; zero(T) -T(1.0)]; beta_rel = T[0.5, 1.5])
            kern = kernel_from_phasetype(spec)
            tfgy = solve_infection_age_tfgy(kern, T(1.8), T(1000.0), T(5.0), (0.0, 3.0); h = 0.1, n_age_bins = 2, res = 20)
            return sum(tfgy.Ys[1])
        end
        g_ad = ForwardDiff.derivative(f_pt, 1.2)
        g_fd = (f_pt(1.2 + 1e-5) - f_pt(1.2 - 1e-5)) / 2e-5
        @test isfinite(g_ad) && abs(g_ad) > 1e-4
        @test isapprox(g_ad, g_fd; rtol = 1e-4, atol = 1e-4)
    end

    # M11: Subdivided stochastic_map_jumps matches subdivided expected_branch_jumps on time-varying TFGY
    @testset "M11: Subdivided stochastic_map_jumps expectation parity" begin
        edge = [3 1; 3 2]
        el = [4.0, 4.0]
        pt = PhyloTree(edge, el, ["t1", "t2"], [1, 2]; node_time = [4.0, 4.0, 0.0], nnode = 1)
        bdt = DatedTree(pt; sampleTimes = [4.0, 4.0], demes = ["D1", "D2"])
        ts = collect(range(4.0, 0.0; length = 21))
        Fs = [[10.0 0.0; 0.0 10.0] for _ in ts]
        Gs = [[0.0 0.2 + 2.5 * (t / 4.0); 2.5 * (1.0 - t / 4.0) + 0.2 0.0] for t in ts]
        Ys = [[10.0, 10.0] for _ in ts]
        tfgy_tv = TFGY(ts, Fs, Gs, Ys, [[0.0, 0.0] for _ in ts], ["D1", "D2"])
        bdt_ace = ace(bdt, tfgy_tv; likelihood = :SC)
        J_exp = expected_branch_jumps(bdt_ace, tfgy_tv; direction = :backward, n_sub = 8)
        sm = stochastic_map_jumps(bdt_ace, tfgy_tv; n_maps = 400, rng = StableRNG(2026), direction = :backward, n_sub = 8)
        @test isapprox(sm.mean[1, 2], J_exp[1, 2]; atol = 0.12)
        @test isapprox(sm.mean[2, 1], J_exp[2, 1]; atol = 0.12)
    end

    # M12: ModelFGY(::ReactionSystem) rejects :demographic reactions altering infected demes (e.g. 0 --> I)
    @testset "M12: Catalyst ModelFGY stoichiometric conservation guard" begin
        rn_bad = @reaction_network BadImm begin
            α, 0 --> I
            β / N, S + I --> 2I
            γ, I --> R
        end
        t = Catalyst.default_t()
        @species S(t) I(t) R(t)
        @parameters α β γ N
        @test_throws ArgumentError ModelFGY(rn_bad, [I], [S => 100.0, I => 5.0, R => 0.0], (0.0, 5.0), [α => 0.5, β => 1.0, γ => 0.3, N => 105.0])
    end

    # Skyline MTBD: exact O(N) height gradients, origin stem, and ForwardDiff epoch/origin derivatives
    @testset "Skyline MTBD: 1-epoch parity, O(N) height gradients & ForwardDiff AD" begin
        parent = [11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18, 19, 19, 0]
        children = [Int[] for _ in 1:19]
        for (c, p) in enumerate(parent); p > 0 && push!(children[p], c); end
        heights = [0.0, 0.2, 0.0, 0.35, 0.1, 0.45, 0.0, 0.5, 0.15, 0.3,
                   0.75, 0.95, 1.25, 1.10, 0.85, 1.65, 2.05, 2.45, 3.15]
        tip_states = [1, 2, 1, 1, 2, 2, 1, 2, 1, 2]
        lam1 = [1.4 0.25; 0.15 1.1]; lam2 = [0.9 0.12; 0.20 0.8]; lam3 = [1.8 0.30; 0.10 1.3]
        Q1 = [-0.25 0.25; 0.35 -0.35]; Q2 = [-0.15 0.15; 0.20 -0.20]; Q3 = [-0.30 0.30; 0.40 -0.40]
        mu1 = [0.5, 0.4]; mu2 = [0.6, 0.5]; mu3 = [0.4, 0.35]
        psi1 = [0.2, 0.15]; psi2 = [0.1, 0.12]; psi3 = [0.05, 0.08]
        rho = [0.08, 0.05]; ct = [0.9, 1.9]

        g_c = zeros(19); g_s1 = zeros(19)
        ll_c = mtbd_loglik_and_height_grad!(g_c, parent, children, heights, tip_states, lam1, Q1, mu1, psi1; rho = rho, condition_survival = true)
        ll_s1 = mtbd_skyline_loglik_and_height_grad!(g_s1, parent, children, heights, tip_states, [lam1], [Q1], [mu1], [psi1], Float64[]; rho = rho, condition_survival = true)
        @test isapprox(ll_c, ll_s1; atol = 1e-12)
        @test maximum(abs.(g_c .- g_s1)) < 1e-12

        for orig in (nothing, 3.65), surv in (false, true)
            g = zeros(19)
            ll = mtbd_skyline_loglik_and_height_grad!(g, parent, children, heights, tip_states,
                                                      [lam1, lam2, lam3], [Q1, Q2, Q3], [mu1, mu2, mu3], [psi1, psi2, psi3], ct;
                                                      rho = rho, origin = orig, condition_survival = surv)
            max_err = 0.0
            for u in 11:19
                hp = copy(heights); hp[u] += 1e-6
                hm = copy(heights); hm[u] -= 1e-6
                fd = (mtbd_skyline_loglik_arrays(parent, children, hp, tip_states, [lam1, lam2, lam3], [Q1, Q2, Q3], [mu1, mu2, mu3], [psi1, psi2, psi3], ct; rho = rho, origin = orig, condition_survival = surv) -
                      mtbd_skyline_loglik_arrays(parent, children, hm, tip_states, [lam1, lam2, lam3], [Q1, Q2, Q3], [mu1, mu2, mu3], [psi1, psi2, psi3], ct; rho = rho, origin = orig, condition_survival = surv)) / 2e-6
                max_err = max(max_err, abs(g[u] - fd))
            end
            @test max_err < 1e-6
        end

        f_sky(v) = mtbd_skyline_loglik_arrays(
            parent, children, heights, tip_states,
            [[v[1] 0.25; 0.15 1.1], [v[2] 0.12; 0.20 0.8], [v[3] 0.30; 0.10 1.3]],
            [Q1, [-v[4] v[4]; 0.20 -0.20], Q3],
            [mu1, [v[5], 0.5], mu3],
            [psi1, [v[6], 0.12], psi3],
            ct; rho = rho, origin = v[7], condition_survival = true
        )
        v0 = [1.4, 0.9, 1.8, 0.15, 0.6, 0.1, 3.65]
        g_ad = ForwardDiff.gradient(f_sky, v0)
        g_fd = [(f_sky(v0 .+ (i .== 1:7) .* 1e-6) - f_sky(v0 .- (i .== 1:7) .* 1e-6)) / 2e-6 for i in 1:7]
        @test maximum(abs.(g_ad .- g_fd)) < 1e-6
    end
end

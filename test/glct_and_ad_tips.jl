# ==============================================================================
# test/glct_and_ad_tips.jl
# Unit & integration tests for:
# 1. GLCT phase-type builders, moments, Euler-Lotka matching & Catalyst parity
# 2. ForwardDiff-compatible `sampleStates` override in `colik_pik_fgy`
# 3. Non-diagonal F finite-sample (1 - A_k/Y_k) depletion in `:MASCOT`
# ==============================================================================

module GLCTAndADTipsTests

using Test
using Phylodynamics
using ForwardDiff
using LinearAlgebra
using StableRNGs
using OrdinaryDiffEqTsit5

@testset "GLCT builders, AD sampleStates, and non-diagonal MASCOT" begin
    @testset "Phase-type moments and Euler-Lotka matching" begin
        for m in (1, 2, 5, 10)
            sp = ph_erlang(m, 7.0)
            mom = ph_moments(sp)
            @test isapprox(mom.mean, 7.0; atol = 1e-10)
            @test isapprox(mom.cv2, 1.0 / m; atol = 1e-10)
            β = beta0_for_growth_rate(sp, 0.2)
            @test isapprox(exact_growth_rate(sp, β), 0.2; atol = 1e-10)
        end
        for cv2 in (1.5, 2.0, 5.0, 10.0)
            sp = ph_hyperexponential(7.0, cv2)
            mom = ph_moments(sp)
            @test isapprox(mom.mean, 7.0; atol = 1e-10)
            @test isapprox(mom.cv2, cv2; atol = 1e-10)
            β = beta0_for_growth_rate(sp, 0.15)
            @test isapprox(exact_growth_rate(sp, β), 0.15; atol = 1e-10)
        end
        sp_mix = ph_erlang_mixture(7.0, 5.0; k = 3)
        mom_mix = ph_moments(sp_mix)
        @test isapprox(mom_mix.mean, 7.0; atol = 1e-10)
        @test isapprox(mom_mix.cv2, 5.0; atol = 1e-10)

        sp_seir = ph_seir(2, 3.0, 3, 4.0)
        @test nstages(sp_seir) == 5
        @test isapprox(ph_moments(sp_seir).mean, 7.0; atol = 1e-10)
    end

    @testset "Catalyst ReactionSystem parity with solve_glct_tfgy" begin
        sp = ph_erlang(3, 7.0)
        β0 = beta0_for_R0(sp, 2.5)
        v = stable_stage_distribution(sp, exact_growth_rate(sp, β0))
        N_pop = 5_000.0
        I0 = 10.0
        built = build_glct_sir_system(sp)
        u0_map = vcat([built.S => N_pop - I0, built.R => 0.0], [built.Y[k] => I0 * v[k] for k in 1:3])
        p_map = [built.params.beta0 => β0, built.params.N_pop => N_pop]
        tf_cat = reaction_system_to_fgy(built.rs, built.Y, u0_map, p_map, (0.0, 25.0); res = 300)
        tf_fast = solve_glct_tfgy(sp, β0, N_pop, N_pop - I0, I0 .* v, 0.0, (0.0, 25.0); res = 300)
        @test maximum(maximum(abs.(tf_cat.Ys[i] .- tf_fast.Ys[i])) for i in eachindex(tf_cat.times)) < 1e-5
        @test maximum(maximum(abs.(tf_cat.Fs[i] .- tf_fast.Fs[i])) for i in eachindex(tf_cat.times)) < 1e-5
        @test maximum(maximum(abs.(tf_cat.Gs[i] .- tf_fast.Gs[i])) for i in eachindex(tf_cat.times)) < 1e-5
    end

    @testset "Exact ForwardDiff gradient & Hessian through parameter-dependent sampleStates" begin
        sp = ph_hyperexponential(7.0, 4.0)
        β0 = beta0_for_R0(sp, 2.5)
        N_pop = 5_000.0
        I0 = 1.0
        T_s = 40.0
        built = build_glct_sir_system(sp)
        u0_map = [built.S => N_pop - I0, built.R => 0.0, built.Y[1] => 0.5 * I0, built.Y[2] => 0.5 * I0]
        p_map = [built.params.beta0 => β0, built.params.N_pop => N_pop]
        tprob = TreeProblem(built.rs, built.Y, u0_map, (0.0, T_s), p_map, [built.Y[1] => 12, built.Y[2] => 12])
        tr = solve(tprob, CoalescentStepper(); rng = StableRNG(42))
        bdt = DatedTree(tr; demes = ["Y1", "Y2"])

        # Smooth constant non-diagonal F TFGY with parameter-dependent unobserved tip sampleStates
        function ll_obj(x; fsF::Bool = false)
            T = eltype(x)
            R0 = exp(x[1])
            w1 = one(T) / (one(T) + exp(-x[2]))
            w2 = one(T) - w1
            F = T[R0 * 10.0 R0 * 5.0; R0 * 3.0 R0 * 8.0]
            G = T[0.0 2.0; 1.0 0.0]
            Y = T[200.0, 300.0]
            D = T[1.0, 1.0]
            tf = TFGY{T}([T_s, 0.0], [F, F], [G, G], [Y, Y], [D, D], ["Y1", "Y2"])
            ssts = hcat(fill(w1, bdt.n), fill(w2, bdt.n))
            return colik_pik_fgy(bdt, tf; likelihood = :MASCOT,
                                 sampleStates = ssts, finite_sample_F = fsF,
                                 timeOfOriginBoundaryCondition = false,
                                 rtol = 1e-9, atol = 1e-11)
        end

        x0 = [log(2.5), 0.2]
        for fsF in (false, true)
            g_ad = ForwardDiff.gradient(x -> ll_obj(x; fsF = fsF), x0)
            eps_fd = 1e-6
            g_fd = [(ll_obj(x0 .+ eps_fd .* (1:2 .== j); fsF = fsF) -
                     ll_obj(x0 .- eps_fd .* (1:2 .== j); fsF = fsF)) / (2 * eps_fd) for j in 1:2]
            @test all(isfinite, g_ad)
            @test isapprox(g_ad, g_fd; rtol = 1e-5, atol = 1e-5)
            # Nested Dual Hessian also works cleanly
            H_ad = ForwardDiff.hessian(x -> ll_obj(x; fsF = fsF), x0)
            @test all(isfinite, H_ad)
            @test isapprox(H_ad, H_ad'; atol = 1e-6)
        end

        # Time-varying GLCT ODE + AD sampleStates: verify gradient & Hessian against finite differences
        function ll_glct(x)
            T = eltype(x)
            R0 = exp(x[1])
            w1 = one(T) / (one(T) + exp(-x[2]))
            w2 = one(T) - w1
            tf = solve_glct_tfgy(sp, R0 / 7.0, N_pop, N_pop - I0, [0.5 * I0, 0.5 * I0], 0.0, (0.0, T_s); res = 200)
            ssts = hcat(fill(w1, bdt.n), fill(w2, bdt.n))
            return colik_pik_fgy(bdt, tf; likelihood = :MASCOT, sampleStates = ssts,
                                 finite_sample_F = true, timeOfOriginBoundaryCondition = false,
                                 rtol = 1e-10, atol = 1e-12)
        end
        g_glct_ad = ForwardDiff.gradient(ll_glct, x0)
        eps_g = 1e-4
        g_glct_fd = [(ll_glct(x0 .+ eps_g .* (1:2 .== j)) -
                      ll_glct(x0 .- eps_g .* (1:2 .== j))) / (2 * eps_g) for j in 1:2]
        @test all(isfinite, g_glct_ad)
        @test isapprox(g_glct_ad, g_glct_fd; rtol = 5e-3, atol = 5e-3)
        H_glct_ad = ForwardDiff.hessian(ll_glct, x0)
        H_glct_fd = hcat([(ForwardDiff.gradient(ll_glct, x0 .+ eps_g .* (1:2 .== j)) .-
                           ForwardDiff.gradient(ll_glct, x0 .- eps_g .* (1:2 .== j))) ./ (2 * eps_g) for j in 1:2]...)
        @test all(isfinite, H_glct_ad)
        @test isapprox(H_glct_ad, H_glct_ad'; atol = 1e-5)
        @test isapprox(H_glct_ad, H_glct_fd; rtol = 5e-3, atol = 5e-3)

        # Diagonal-F island model must be bit-for-bit invariant to finite_sample_F
        dm_isl = gen_island_model(["Y1", "Y2"])
        theta_isl = Dict("Ne1" => 10.0, "Ne2" => 20.0, "mu12" => 0.2, "mu21" => 0.3)
        tf_isl = dm_isl(theta_isl, nothing, 0.0, T_s; res = 200)
        ll_off = colik_pik_fgy(bdt, tf_isl; likelihood = :MASCOT, finite_sample_F = false,
                               timeOfOriginBoundaryCondition = false)
        ll_on = colik_pik_fgy(bdt, tf_isl; likelihood = :MASCOT, finite_sample_F = true,
                              timeOfOriginBoundaryCondition = false)
        @test ll_off == ll_on

        # Precomputed eventTimes/extantAtEvent_list/nodesAtHeight forwarding on Float64 and Dual paths
        et = sort!(unique(bdt.heights))
        ext_list, nah = eventTimes2extant(et, bdt.heights, bdt.parentheight)
        ll_pre_f = colik_pik_fgy(bdt, tf_isl; likelihood = :MASCOT, finite_sample_F = true,
                                 timeOfOriginBoundaryCondition = false,
                                 eventTimes = et, extantAtEvent_list = ext_list, nodesAtHeight = nah)
        @test ll_pre_f == ll_on
        g_pre = ForwardDiff.gradient(x -> begin
            T = eltype(x)
            R0 = exp(x[1]); w1 = one(T) / (one(T) + exp(-x[2])); w2 = one(T) - w1
            tf = solve_glct_tfgy(sp, R0 / 7.0, N_pop, N_pop - I0, [0.5 * I0, 0.5 * I0], 0.0, (0.0, T_s); res = 200)
            ssts = hcat(fill(w1, bdt.n), fill(w2, bdt.n))
            colik_pik_fgy(bdt, tf; likelihood = :MASCOT, sampleStates = ssts,
                          finite_sample_F = true, timeOfOriginBoundaryCondition = false,
                          rtol = 1e-10, atol = 1e-12,
                          eventTimes = et, extantAtEvent_list = ext_list, nodesAtHeight = nah)
        end, x0)
        @test isapprox(g_pre, g_glct_ad; rtol = 1e-12, atol = 1e-12)
    end

    @testset "MASCOT single-cell linear interpolation & grid-boundary continuity" begin
        # Coarse 5-point linearly varying TFGY on t in [0, 4] (grid nodes at h = 0, 1, 2, 3, 4).
        # A 2-tip tree coalescing at height h_c in (0.95, 1.05) stays strictly inside cell [0, 1]
        # for h_c < 1 and crosses the grid boundary at h_c = 1.
        times_coarse = [4.0, 3.0, 2.0, 1.0, 0.0]
        F_fn(t) = [10.0 + 4.0 * t;;]
        G_fn(t) = [0.0;;]
        Y_fn(t) = [50.0 + 15.0 * t]
        D_fn(t) = [5.0 + 1.0 * t]
        tf_coarse = TFGY{Float64}(
            times_coarse,
            [F_fn(t) for t in times_coarse],
            [G_fn(t) for t in times_coarse],
            [Y_fn(t) for t in times_coarse],
            [D_fn(t) for t in times_coarse],
            ["I"]
        )
        # Fine exact grid (401 points) of the exact same affine functions F(t), Y(t)
        times_fine = collect(range(4.0, 0.0; length = 401))
        tf_fine = TFGY{Float64}(
            times_fine,
            [F_fn(t) for t in times_fine],
            [G_fn(t) for t in times_fine],
            [Y_fn(t) for t in times_fine],
            [D_fn(t) for t in times_fine],
            ["I"]
        )

        # Build 2-tip DatedTree with coalescence at exact height h_c
        function two_tip_bdt(h_c::Float64)
            # Parent=3, tips=1,2 with branch lengths h_c
            tr = read_newick("(A:$(h_c),B:$(h_c));"; T_sample = 4.0)
            return DatedTree(tr; sampleTimes = [4.0, 4.0], demes = ["I"])
        end

        # Single-cell interval [0, 0.7] must match fine grid to ODE tolerance (linear interpolation active!)
        bdt_in = two_tip_bdt(0.7)
        ll_c = colik_pik_fgy(bdt_in, tf_coarse; likelihood = :MASCOT, rtol = 1e-10, atol = 1e-12,
                             timeOfOriginBoundaryCondition = false)
        ll_f = colik_pik_fgy(bdt_in, tf_fine; likelihood = :MASCOT, rtol = 1e-10, atol = 1e-12,
                             timeOfOriginBoundaryCondition = false)
        @test isapprox(ll_c, ll_f; rtol = 1e-8, atol = 1e-8)

        # Continuity across grid boundary h_c = 1.0
        eps_b = 1e-4
        ll_minus = colik_pik_fgy(two_tip_bdt(1.0 - eps_b), tf_coarse; likelihood = :MASCOT,
                                 rtol = 1e-10, atol = 1e-12, timeOfOriginBoundaryCondition = false)
        ll_at    = colik_pik_fgy(two_tip_bdt(1.0), tf_coarse; likelihood = :MASCOT,
                                 rtol = 1e-10, atol = 1e-12, timeOfOriginBoundaryCondition = false)
        ll_plus  = colik_pik_fgy(two_tip_bdt(1.0 + eps_b), tf_coarse; likelihood = :MASCOT,
                                 rtol = 1e-10, atol = 1e-12, timeOfOriginBoundaryCondition = false)
        slope_left  = (ll_at - ll_minus) / eps_b
        slope_right = (ll_plus - ll_at) / eps_b
        @test abs(ll_plus - ll_minus) < 1e-3
        @test isapprox(slope_left, slope_right; rtol = 1e-3)
    end
end

end

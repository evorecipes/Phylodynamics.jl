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
    end
end

end

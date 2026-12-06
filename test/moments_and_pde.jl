# ==============================================================================
# test/moments_and_pde.jl
# Unit & integration tests for Milestone 1 features:
# 1. Parametric PhaseTypeSpec{T}, ph_step_shedding, R0_euler_lotka,
#    endemic_glct_tfgy, exact_growth_rate AD, and glct_mascot_loglik AD
# 2. godambe_sandwich robust covariance estimator
# 3. Parametric InfectionAgeKernel, stepped exp(A*dt) phase-type PDE, and
#    pointer-swap backward coalescent PDE
# 4. Exact Kingman masters, typed MomentClosure hierarchy, single-deme and
#    multi-deme structured closures, marginal(), k-state Newman r, stiff_fallback,
#    and ForwardDiff differentiation through solve_structured_moments
# ==============================================================================

module MomentsAndPDETests

using Test
using Phylodynamics
using SciMLBase
using ForwardDiff
using LinearAlgebra
using StableRNGs

@testset "Milestone 1: GLCT/Godambe, Infection-Age PDE, and Moments Promotion" begin

    @testset "Parametric PhaseTypeSpec, step shedding, Euler-Lotka, endemic TFGY & glct_mascot_loglik" begin
        # R0_euler_lotka smooth limit and exact Gamma generation-time identity
        @test isapprox(R0_euler_lotka(0.1, 1e-12, 7.0), exp(0.7); rtol = 1e-9)
        @test isapprox(R0_euler_lotka(0.1, 1.0, 7.0), 1.0 + 0.7; rtol = 1e-12)
        sp_exp = ph_exponential(7.0)
        b_el_exp = beta0_for_growth_rate(sp_exp, 0.12)
        @test isapprox(b_el_exp * 7.0, R0_euler_lotka(0.12, 1.0, 7.0); rtol = 1e-10)
        @test isapprox(R0_euler_lotka(0.12, 0.2, 7.0), (1.0 + 0.12 * 0.2 * 7.0)^5; rtol = 1e-12)

        # ph_step_shedding: Early, Late, U-shape normalize effective area to mean_dur
        for (stages, mult) in ((1:2, 5.0), (5:6, 5.0), ([1, 6], 4.0))
            sp_s = ph_step_shedding(6, 8.0, stages, mult)
            mom = ph_moments(sp_s)
            @test isapprox(mom.mean, 8.0; atol = 1e-10)
            @test isapprox(dot(sp_s.beta_rel, mom.stage_means), 8.0; atol = 1e-10)
        end

        # ForwardDiff through PhaseTypeSpec{T} + exact_growth_rate (1st & 2nd derivs!)
        f_r(x) = begin
            sp = ph_hyperexponential(7.0, exp(x[1]) + 1.0)
            b0 = exp(x[2])
            return exact_growth_rate(sp, b0)
        end
        x_r = [log(2.0), log(0.35)]
        g_r_ad = ForwardDiff.gradient(f_r, x_r)
        eps_fd = 1e-6
        g_r_fd = [(f_r(x_r .+ eps_fd .* (1:2 .== j)) - f_r(x_r .- eps_fd .* (1:2 .== j))) / (2 * eps_fd) for j in 1:2]
        @test isapprox(g_r_ad, g_r_fd; rtol = 1e-6, atol = 1e-6)
        H_r_ad = ForwardDiff.hessian(f_r, x_r)
        @test all(isfinite, H_r_ad) && isapprox(H_r_ad, H_r_ad'; atol = 1e-7)

        # Analytic endemic_glct_tfgy matches long-horizon open-demography ODE steady state
        sp_e3 = ph_erlang(3, 7.0)
        R0_end = 2.5
        N_end = 10_000.0
        mu_end = 1.0 / (50.0 * 365.0)
        tf_end = endemic_glct_tfgy(sp_e3, R0_end, N_end, mu_end; tspan = (0.0, 20.0), res = 20)
        @test isapprox(sum(tf_end.Ys[1]), mu_end * N_end * (1.0 - 1.0 / R0_end) * sum((mu_end * I - sp_e3.A') \ sp_e3.alpha); rtol = 1e-10)
        # SIS endemic total infected == N * (1 - 1/R0)
        tf_sis = endemic_glct_tfgy(sp_e3, R0_end, N_end, 0.0; tspan = (0.0, 20.0), res = 10, sis = true)
        @test isapprox(sum(tf_sis.Ys[1]), N_end * (1.0 - 1.0 / R0_end); rtol = 1e-10)

        # AD through glct_mascot_loglik (including parameter-dependent PhaseTypeSpec & unobserved tip states)
        sp_true = ph_hyperexponential(7.0, 3.0)
        b0_true = beta0_for_R0(sp_true, 2.5)
        built = build_glct_sir_system(sp_true)
        u0_map = [built.S => 4999.0, built.R => 0.0, built.Y[1] => 0.5, built.Y[2] => 0.5]
        p_map = [built.params.beta0 => b0_true, built.params.N_pop => 5000.0]
        tprob = TreeProblem(built.rs, built.Y, u0_map, (0.0, 35.0), p_map, [built.Y[1] => 10, built.Y[2] => 10])
        tr = solve(tprob, CoalescentStepper(); rng = StableRNG(77))
        bdt = DatedTree(tr; demes = ["Y1", "Y2"])

        spec_fn(θ) = begin
            sp = ph_hyperexponential(7.0, 1.0 + exp(θ[2]))
            return (sp, beta0_for_R0(sp, exp(θ[1])))
        end
        θ0 = [log(2.5), log(2.0)]
        ll_val = glct_mascot_loglik(bdt, spec_fn, θ0; N_pop = 5000.0, I0 = 1.0, res = 200)
        @test isfinite(ll_val)
        g_ll_ad = ForwardDiff.gradient(θ -> glct_mascot_loglik(bdt, spec_fn, θ; N_pop = 5000.0, I0 = 1.0, res = 200), θ0)
        eps_l = 1e-4
        g_ll_fd = [(glct_mascot_loglik(bdt, spec_fn, θ0 .+ eps_l .* (1:2 .== j); N_pop = 5000.0, I0 = 1.0, res = 200) -
                    glct_mascot_loglik(bdt, spec_fn, θ0 .- eps_l .* (1:2 .== j); N_pop = 5000.0, I0 = 1.0, res = 200)) / (2 * eps_l) for j in 1:2]
        @test all(isfinite, g_ll_ad)
        @test isapprox(g_ll_ad, g_ll_fd; rtol = 5e-3, atol = 5e-3)
    end

    @testset "Godambe / Huber-White sandwich covariance" begin
        # Under normal negative log-likelihood f_i(θ) = 0.5 * (θ - y_i)^2 / σ^2:
        # H_bar = 1/σ^2, J_score = var(y_i) / σ^4, V_sand = var(y_i), se_inflation = sqrt(var(y_i)) / σ
        rng = StableRNG(1234)
        σ_model = 1.0
        σ_true = 2.0
        ys = σ_true .* randn(rng, 200)
        ybar = sum(ys) / length(ys)
        fns = [θ -> 0.5 * ((θ[1] - y) / σ_model)^2 for y in ys]
        gs = godambe_sandwich(fns, [ybar])
        emp_var = sum((y - ybar)^2 for y in ys) / length(ys)
        @test isapprox(gs.H_bar[1, 1], 1.0; atol = 1e-10)
        @test isapprox(gs.V_sand[1, 1], emp_var; rtol = 1e-8)
        @test isapprox(gs.se_inflation[1], sqrt(emp_var) / σ_model; rtol = 1e-8)
        @test abs(gs.mean_score[1]) < 1e-10
        @test abs(gs.one_step_bias[1]) < 1e-10
    end

    @testset "Infection-Age PDE & stepped PhaseType grid equivalence" begin
        sp_e3 = ph_erlang(3, 7.0)
        k_ph = kernel_from_phasetype(sp_e3)
        k_gam = kernel_gamma(7.0, 1.0 / 3.0)
        # Stepped phase-type grid matches direct ph_survival and Gamma ccdf to machine precision
        S_step, b_step = Phylodynamics._eval_kernel_uniform_grid(k_ph, 200, 0.05)
        S_dir = [ph_survival(sp_e3, (j - 0.5) * 0.05) for j in 1:200]
        S_gam = [k_gam.survival((j - 0.5) * 0.05) for j in 1:200]
        @test maximum(abs.(S_step .- S_dir)) < 1e-13
        @test maximum(abs.(S_step .- S_gam)) < 1e-12
        @test all(x -> isapprox(x, 1.0; atol = 1e-12), b_step)

        # Euler-Lotka matching across kernels
        b_ph_el = euler_lotka_beta0(k_ph, 0.15; da = 0.01)
        b_ex_el = beta0_for_growth_rate(sp_e3, 0.15)
        @test isapprox(b_ph_el, b_ex_el; rtol = 1e-4)

        for kern in (kernel_fixed(7.0), k_gam, kernel_weibull(7.0, 0.5), kernel_lognormal(7.0, 0.5), k_ph)
            b0 = euler_lotka_beta0(kern, 0.15; da = 0.02)
            pde = solve_infection_age_pde(kern, b0, 10_000.0, 20.0, 25.0, 50.0; h = 0.05)
            @test isfinite(pde.tmrca) && pde.tmrca > 0.0
            @test pde.cherries > 0.0 && pde.sackin > 0.0
            @test !pde.early_foi_break
        end
    end

    @testset "Exact Kingman masters & single-deme typed closures" begin
        n = 12
        sgrid = collect(range(0.0, 14.0; length = 71))
        ana = exact_kingman_analytical(n)
        ex_nlft = solve_exact_nlft_master(n, _ -> 0.5, sgrid)
        ex_al = solve_exact_al_master(n, _ -> 0.5, sgrid)
        ex_sk = solve_exact_sackin_master(n, _ -> 0.5, sgrid)

        # B(s) integrates A(s) including the 1-lineage root stem after T_MRCA: E[B(s)] -> E[B_tree] + (s - E[T_MRCA])
        @test isapprox(ex_nlft.B_mean[end] - (last(sgrid) - ana.tmrca_mean), ana.total_length_mean; rtol = 1e-3)
        @test isapprox(ex_al.C_mean[end], ana.cherries_mean; rtol = 1e-3)
        @test isapprox(ex_sk.K_mean[end], ana.sackin_mean; rtol = 1e-3)
        @test isapprox(ex_sk.K_var[end], ana.sackin_var; rtol = 1e-3)

        # Typed MomentClosure structs match Symbol dispatch identically
        r_sym = solve_single_deme_moments(n, _ -> 0.5, sgrid; closure = :NB2)
        r_typ = solve_single_deme_moments(n, _ -> 0.5, sgrid; closure = NB2())
        @test r_sym.A_mean == r_typ.A_mean
        @test r_sym.C_var == r_typ.C_var
        @test !r_typ.has_negative_variance

        # Stiff fallback runs cleanly
        r_stiff = solve_single_deme_moments(n, _ -> 0.5, sgrid; closure = NB2(), stiff_fallback = true)
        @test isapprox(r_stiff.A_mean[end], r_typ.A_mean[end]; rtol = 1e-6)

        # NMC3 and Sackin NB2 match exact master accurately
        r_nmc3 = solve_single_deme_moments(n, _ -> 0.5, sgrid; closure = NMC3())
        @test maximum(abs.(r_nmc3.A_mean .- ex_nlft.A_mean)) < 0.05
        r_sk = solve_single_deme_sackin_moments(n, _ -> 0.5, sgrid; closure = NB2())
        @test !r_sk.has_negative_variance
        @test isapprox(r_sk.K_mean[end], ex_sk.K_mean[end]; rtol = 2e-2)
        @test isfinite(r_sk.K_std[end]) && isapprox(r_sk.K_std[end], ex_sk.K_std[end]; rtol = 0.45)
        # NMC3 is tight at mid-tree (before absorbing boundary) and flags negative variance past MRCA
        s_mid = collect(range(0.0, 1.5; length = 31))
        ex_sk_mid = solve_exact_sackin_master(n, _ -> 0.5, s_mid)
        r_sk3 = solve_single_deme_sackin_moments(n, _ -> 0.5, s_mid; closure = NMC3())
        @test isapprox(r_sk3.K_mean[end], ex_sk_mid.K_mean[end]; rtol = 2e-2)
        @test isapprox(r_sk3.K_std[end], ex_sk_mid.K_std[end]; rtol = 0.15)

        # TMRCA estimator
        tm = estimate_tmrca_from_moments(sgrid, r_typ.A_mean, r_typ.A_var)
        @test isapprox(tm.tmrca_mean, ana.tmrca_mean; rtol = 0.15)
    end

    @testset "Structured moments: 2-deme master parity, marginal(), k-state Newman r, and ForwardDiff AD" begin
        # 2-deme constant-rate parity with exact 2-deme master
        F = [8.0 1.5; 0.5 6.0]
        G = [0.0 0.8; 0.4 0.0]
        Y = [100.0, 80.0]
        D = [1.0, 1.0]
        tf = TFGY{Float64}([5.0, 0.0], [F, F], [G, G], [Y, Y], [D, D], ["D1", "D2"])
        sgrid = collect(range(0.0, 5.0; length = 51))
        ex2 = solve_exact_2deme_alc_master(4, 4, F, G, Y, sgrid)
        res2 = solve_structured_moments(tf, [4, 4];
                                        states = (:lineages, :cherries, :branch_lengths, :jumps, :sackin),
                                        closure = NB2(), sgrid = sgrid)
        @test !res2.has_negative_variance
        @test maximum(abs.(res2.A_tot_mean .- ex2.A_mean)) < 0.15
        @test isapprox(res2.C_tot_mean[end], ex2.C_mean[end]; rtol = 0.08)

        # marginal() extraction (terminal, interpolated s, and :all)
        m_end = marginal(res2, (:A_tot, :B_tot, :C_tot, :K))
        @test length(m_end.mean) == 4
        @test size(m_end.cov) == (4, 4)
        @test isapprox(m_end.mean[1], res2.A_tot_mean[end]; atol = 1e-12)
        @test isapprox(m_end.mean[4], res2.K_mean[end]; atol = 1e-12)
        @test isapprox(m_end.cov, m_end.cov'; atol = 1e-12)
        m_mid = marginal(res2, (:lineages, :C_tot); s = 2.5)
        @test length(m_mid.mean) == 3
        m_all = marginal(res2, :C_tot; s = :all)
        @test length(m_all.mean) == length(sgrid)

        # Newman assortativity for k = 2 and k = 3 character states
        F2_na = [60.0 5.0; 3.0 50.0]
        G2_na = [0.0 1.0; 0.5 0.0]
        tf2_na = TFGY{Float64}([6.0, 0.0], [F2_na, F2_na], [G2_na, G2_na], [Y, Y], [D, D], ["D1", "D2"])
        res2_na = solve_structured_moments(tf2_na, [15, 15];
                                           states = (:lineages, :cherries),
                                           closure = NB2(), npoints = 41)
        na2 = newman_assortativity_moments(res2_na; min_cherries = 1.0)
        @test isfinite(na2.r_mean[end]) && isfinite(na2.r_std[end]) && na2.r_std[end] >= 0.0

        # 3-deme symmetric assortative island model: k = 3 Newman r should be strongly positive
        F3 = diagm([25.0, 25.0, 25.0])
        G3 = [0.0 0.2 0.2; 0.2 0.0 0.2; 0.2 0.2 0.0]
        Y3 = [50.0, 50.0, 50.0]
        D3 = [1.0, 1.0, 1.0]
        tf3 = TFGY{Float64}([4.0, 0.0], [F3, F3], [G3, G3], [Y3, Y3], [D3, D3], ["A", "B", "C"])
        res3 = solve_structured_moments(tf3, [15, 15, 15];
                                        states = (:lineages, :cherries),
                                        closure = NB2(), npoints = 41)
        na3 = newman_assortativity_moments(res3; min_cherries = 1.0)
        @test isfinite(na3.r_mean[end]) && na3.r_mean[end] > 0.5
        @test isfinite(na3.r_std[end]) && na3.r_std[end] > 0.0

        # ForwardDiff gradient directly through solve_structured_moments (all observables!)
        function f_struct_ad(θ)
            T = eltype(θ)
            f11 = exp(θ[1]); g12 = exp(θ[2])
            Fm = T[f11 0.5; 0.5 6.0]
            Gm = T[0.0 g12; 0.4 0.0]
            Ym = T[100.0, 80.0]
            Dm = T[1.0, 1.0]
            tf_ad = TFGY{T}([4.0, 0.0], [Fm, Fm], [Gm, Gm], [Ym, Ym], [Dm, Dm], ["D1", "D2"])
            r = solve_structured_moments(tf_ad, [8, 8];
                                         states = (:lineages, :cherries, :branch_lengths, :sackin),
                                         closure = NB2(), npoints = 21, reltol = 1e-8, abstol = 1e-10)
            return r.B_tot_mean[end] + 0.5 * r.C_tot_mean[end] + 0.1 * r.K_mean[end] + 0.2 * r.A_tot_var[end]
        end
        θ_s = [log(8.0), log(0.8)]
        g_s_ad = ForwardDiff.gradient(f_struct_ad, θ_s)
        eps_s = 1e-5
        g_s_fd = [(f_struct_ad(θ_s .+ eps_s .* (1:2 .== j)) - f_struct_ad(θ_s .- eps_s .* (1:2 .== j))) / (2 * eps_s) for j in 1:2]
        @test all(isfinite, g_s_ad)
        @test isapprox(g_s_ad, g_s_fd; rtol = 1e-4, atol = 1e-4)
    end
end

end

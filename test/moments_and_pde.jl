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

        # Dual promotion through u0_Y / u0_S arguments of glct_mascot_loglik
        sp_fixed = ph_hyperexponential(7.0, 3.0)
        b0_fixed = beta0_for_R0(sp_fixed, 2.5)
        f_u0(v) = glct_mascot_loglik(bdt, _ -> (sp_fixed, b0_fixed), Float64[];
                                     u0_S = v[1], u0_Y = [v[2], v[3]], N_pop = 5000.0, res = 150,
                                     rtol = 1e-10, atol = 1e-12)
        v0 = [4999.0, 0.5, 0.5]
        g_u0_ad = ForwardDiff.gradient(f_u0, v0)
        eps_u = 1e-4
        g_u0_fd = [(f_u0(v0 .+ eps_u .* (1:3 .== j)) - f_u0(v0 .- eps_u .* (1:3 .== j))) / (2 * eps_u) for j in 1:3]
        @test all(isfinite, g_u0_ad)
        @test isapprox(g_u0_ad, g_u0_fd; rtol = 5e-3, atol = 5e-3)

        # Input validation for PhaseTypeSpec & ph_seir
        @test_throws ArgumentError PhaseTypeSpec("bad_alpha", [-0.1, 1.1], [-1.0 0.0; 0.0 -1.0])
        @test_throws ArgumentError PhaseTypeSpec("pos_diag", [1.0, 0.0], [1.0 0.0; 0.0 -1.0])
        @test_throws ArgumentError PhaseTypeSpec("neg_offdiag", [1.0, 0.0], [-1.0 -0.2; 0.0 -1.0])
        @test_throws ArgumentError PhaseTypeSpec("neg_beta", [1.0, 0.0], [-1.0 0.0; 0.0 -1.0]; beta_rel = [1.0, -0.5])
        @test_throws ArgumentError ph_seir(0, 3.0, 1, 5.0)
        @test_throws ArgumentError ph_seir(1, -3.0, 1, 5.0)
    end

    @testset "Godambe / Huber-White sandwich covariance" begin
        # Under normal negative log-likelihood f_i(θ) = 0.5 * (θ - y_i)^2 / σ^2:
        # H_bar = 1/σ^2, J_score = sample_var(y_i) / σ^4 (centered default, 1/(B-1)),
        # V_sand = sample_var(y_i), se_inflation = sqrt(sample_var(y_i)) / σ
        rng = StableRNG(1234)
        σ_model = 1.0
        σ_true = 2.0
        ys = σ_true .* randn(rng, 200)
        ybar = sum(ys) / length(ys)
        fns = [θ -> 0.5 * ((θ[1] - y) / σ_model)^2 for y in ys]
        gs = godambe_sandwich(fns, [ybar])
        sample_var = sum((y - ybar)^2 for y in ys) / (length(ys) - 1)
        emp_var_1b = sum((y - ybar)^2 for y in ys) / length(ys)
        @test gs.H_is_posdef
        @test isapprox(gs.H_bar[1, 1], 1.0; atol = 1e-10)
        @test isapprox(gs.V_sand[1, 1], sample_var; rtol = 1e-8)
        @test isapprox(gs.se_inflation[1], sqrt(sample_var) / σ_model; rtol = 1e-8)
        @test abs(gs.mean_score[1]) < 1e-10
        @test abs(gs.one_step_bias[1]) < 1e-10

        # Uncentered (1/B) mode explicitly matches 1/B empirical outer product
        gs_unc = godambe_sandwich(fns, [ybar]; centered = false)
        @test isapprox(gs_unc.V_sand[1, 1], emp_var_1b; rtol = 1e-8)

        # Indefinite / negative-definite Hessian flags H_is_posdef == false and NaN SEs
        scores_indef = [[1.0], [-1.0], [0.5], [-0.5]]
        hess_indef = [fill(-2.0, 1, 1) for _ in 1:4]
        gs_indef = godambe_sandwich(scores_indef, hess_indef)
        @test !gs_indef.H_is_posdef
        @test all(isnan, gs_indef.se_hess)
        @test all(isnan, gs_indef.se_sand)
        @test all(isnan, gs_indef.se_inflation)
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
        @test_throws ArgumentError solve_infection_age_pde(k_ph, b_ph_el, 10_000.0, 20.0, 25.0, 50.0;
                                                           h = 0.05, seed_mode = :invalid_mode)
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

    @testset "Milestone 4: Heterochronous closures, multi-time Mahalanobis & AD GSL" begin
        # 1. Single-deme heterochronous impulse: A_mean & L_mean jump by +dn while A_var stays continuous
        sgrid_h = sort!(unique(vcat(collect(range(0.0, 5.0; length = 51)), [0.999, 1.001, 2.499, 2.501])))
        r_het1 = solve_single_deme_moments(10, _ -> 0.5, sgrid_h;
                                           closure = NB2(),
                                           sample_times = [1.0, 2.5],
                                           sample_counts = [8, 6])
        @test !r_het1.has_negative_variance
        idx_pre = findfirst(==(0.999), sgrid_h)
        idx_post = findfirst(==(1.001), sgrid_h)
        @test isapprox(r_het1.A_mean[idx_post] - r_het1.A_mean[idx_pre], 8.0; atol = 0.25)
        @test isapprox(r_het1.L_mean[idx_post] - r_het1.L_mean[idx_pre], 8.0; atol = 0.25)
        # Variance is continuous across deterministic pulse (no jump in Var(A))
        @test abs(r_het1.A_var[idx_post] - r_het1.A_var[idx_pre]) < 0.25

        # 2. Multi-deme heterochronous validation against exact serially sampled 2-deme coalescent ensemble
        F_mc = [25.0 3.0; 2.0 20.0]
        G_mc = [0.0 2.0; 1.5 0.0]
        Y_mc = [50.0, 50.0]
        D_mc = [1.0, 1.0]
        T_end_mc = 5.0
        tf_mc = TFGY{Float64}([T_end_mc, 0.0], [F_mc, F_mc], [G_mc, G_mc], [Y_mc, Y_mc], [D_mc, D_mc], ["D1", "D2"])
        res_het2 = solve_structured_moments(
            tf_mc, [8, 8];
            states = (:lineages, :cherries, :branch_lengths, :sackin),
            closure = NB2(),
            sample_times_fwd = [3.5],
            sample_counts = [[6, 6]],
            npoints = 101,
        )
        @test !res_het2.has_negative_variance
        # Exact Gillespie structured coalescent with serial pulse at s = 1.5 (t_fwd = 3.5)
        rng_mc = StableRNG(4041)
        n_rep_mc = 300
        a_end_s = Float64[]; c_end_s = Float64[]; b_end_s = Float64[]
        w11 = F_mc[1, 1] / Y_mc[1]^2; w22 = F_mc[2, 2] / Y_mc[2]^2
        w12 = F_mc[1, 2] / (Y_mc[1] * Y_mc[2]); w21 = F_mc[2, 1] / (Y_mc[1] * Y_mc[2])
        tr12 = (F_mc[1, 2] + G_mc[1, 2]) / Y_mc[2]; tr21 = (F_mc[2, 1] + G_mc[2, 1]) / Y_mc[1]
        for _ in 1:n_rep_mc
            a1, a2, l1, l2, ch = 8, 8, 8, 8, 0
            b_tot = 0.0
            s_cur = 0.0
            pulsed = false
            while s_cur < T_end_mc
                s_next_lim = (!pulsed && s_cur < 1.5) ? 1.5 : T_end_mc
                r11 = w11 * a1 * (a1 - 1)
                r22 = w22 * a2 * (a2 - 1)
                r12 = w12 * a1 * a2
                r21 = w21 * a2 * a1
                j12 = max(0.0, tr12 - w12 * a1) * a2
                j21 = max(0.0, tr21 - w21 * a2) * a1
                rtot = r11 + r22 + r12 + r21 + j12 + j21
                dt = rtot > 0.0 ? (-log(rand(rng_mc)) / rtot) : Inf
                if s_cur + dt >= s_next_lim
                    b_tot += (a1 + a2) * (s_next_lim - s_cur)
                    s_cur = s_next_lim
                    if !pulsed && s_cur >= 1.5 - 1e-12
                        a1 += 6; a2 += 6; l1 += 6; l2 += 6
                        pulsed = true
                    end
                    continue
                end
                b_tot += (a1 + a2) * dt
                s_cur += dt
                u = rand(rng_mc) * rtot
                if (u -= r11) <= 0.0
                    # Same-deme 1 coalescence
                    p_tt = (l1 * (l1 - 1)) / (a1 * (a1 - 1))
                    p_ti = (2 * l1 * (a1 - l1)) / (a1 * (a1 - 1))
                    v = rand(rng_mc)
                    if v < p_tt; l1 -= 2; ch += 1; elseif v < p_tt + p_ti; l1 -= 1; end
                    a1 -= 1
                elseif (u -= r22) <= 0.0
                    p_tt = (l2 * (l2 - 1)) / (a2 * (a2 - 1))
                    p_ti = (2 * l2 * (a2 - l2)) / (a2 * (a2 - 1))
                    v = rand(rng_mc)
                    if v < p_tt; l2 -= 2; ch += 1; elseif v < p_tt + p_ti; l2 -= 1; end
                    a2 -= 1
                elseif (u -= r12) <= 0.0
                    t1 = rand(rng_mc) < (l1 / a1); t2 = rand(rng_mc) < (l2 / a2)
                    t1 && (l1 -= 1); t2 && (l2 -= 1); (t1 && t2) && (ch += 1)
                    a2 -= 1
                elseif (u -= r21) <= 0.0
                    t1 = rand(rng_mc) < (l1 / a1); t2 = rand(rng_mc) < (l2 / a2)
                    t1 && (l1 -= 1); t2 && (l2 -= 1); (t1 && t2) && (ch += 1)
                    a1 -= 1
                elseif (u -= j12) <= 0.0
                    if rand(rng_mc) < (l2 / a2); l2 -= 1; l1 += 1; end
                    a2 -= 1; a1 += 1
                else
                    if rand(rng_mc) < (l1 / a1); l1 -= 1; l2 += 1; end
                    a1 -= 1; a2 += 1
                end
            end
            push!(a_end_s, Float64(a1 + a2))
            push!(c_end_s, Float64(ch))
            push!(b_end_s, b_tot)
        end
        emp_b_mean = sum(b_end_s) / n_rep_mc
        emp_b_sd = sqrt(sum((x - emp_b_mean)^2 for x in b_end_s) / (n_rep_mc - 1))
        emp_c_mean = sum(c_end_s) / n_rep_mc
        emp_c_sd = sqrt(sum((x - emp_c_mean)^2 for x in c_end_s) / (n_rep_mc - 1))
        @test isapprox(res_het2.B_tot_mean[end], emp_b_mean; atol = max(0.5, 3.5 * emp_b_sd / sqrt(n_rep_mc)))
        @test isapprox(res_het2.C_tot_mean[end], emp_c_mean; atol = max(0.5, 3.5 * emp_c_sd / sqrt(n_rep_mc)))
        @test isapprox(res_het2.C_tot_std[end], emp_c_sd; rtol = 0.25)

        # 3. Multi-time moments, Mahalanobis test, and AD-compatible Gaussian Synthetic Likelihood
        res_jac = solve_structured_moments(
            tf_mc, [10, 10];
            states = (:lineages, :cherries, :branch_lengths),
            closure = NB2(),
            npoints = 51,
            save_jacobians = true,
        )
        s_pts = [1.0, 2.5, 4.0]
        mt = multi_time_moments(res_jac, (:A_tot, :C_tot), s_pts)
        @test length(mt.mean) == 6
        @test size(mt.cov) == (6, 6)
        @test isapprox(mt.cov, mt.cov'; atol = 1e-12)
        # Positive temporal autocorrelation of A_tot between s=1.0 (idx 1) and s=2.5 (idx 3)
        @test mt.cov[1, 3] > 0.0
        # Diagonal blocks match single-time marginal()
        m1 = marginal(res_jac, (:A_tot, :C_tot); s = 1.0)
        @test isapprox(mt.mean[1:2], m1.mean; atol = 1e-12)
        @test isapprox(mt.cov[1:2, 1:2], m1.cov; atol = 1e-12)

        # Mahalanobis test: exact 0 at obs == mean, strongly rejected under large shift
        mh0 = multi_time_mahalanobis(mt.mean, res_jac, (:A_tot, :C_tot), s_pts)
        @test mh0.cholesky_ok
        @test isapprox(mh0.stat, 0.0; atol = 1e-12)
        @test isapprox(mh0.pvalue, 1.0; atol = 1e-12)
        mh_bad = multi_time_mahalanobis(mt.mean .+ 6.0 .* mt.sd, res_jac, (:A_tot, :C_tot), s_pts)
        @test mh_bad.cholesky_ok && mh_bad.stat > 20.0 && mh_bad.pvalue < 1e-3

        # Duplicate query times are rejected; non-PD covariance returns NaN (never false p=0 rejection)
        @test_throws ArgumentError multi_time_moments(res_jac, (:A_tot,), [1.0, 1.0, 2.5])
        bad_sigmas = [-10.0 .* Matrix{Float64}(I, size(S, 1), size(S, 1)) for S in res_jac.Sigma]
        res_bad_cov = merge(res_jac, (Sigma = bad_sigmas,))
        mh_fail = multi_time_mahalanobis(mt.mean, res_bad_cov, (:A_tot, :C_tot), s_pts; ridge = 0.0)
        @test !mh_fail.cholesky_ok && isnan(mh_fail.stat) && isnan(mh_fail.pvalue)

        # Quantitative check of multi-time cross-covariance Cov(A_tot(s1), A_tot(s2)) vs exact Gillespie MC
        rng_mt = StableRNG(4049)
        n_rep_mt = 600
        a_s1 = Vector{Float64}(undef, n_rep_mt)
        a_s2 = Vector{Float64}(undef, n_rep_mt)
        for rep in 1:n_rep_mt
            a1, a2 = 10, 10
            s_cur = 0.0
            rec1 = false
            while s_cur < 2.5
                s_lim = (!rec1 && s_cur < 1.0) ? 1.0 : 2.5
                r11 = w11 * a1 * (a1 - 1); r22 = w22 * a2 * (a2 - 1)
                r12 = w12 * a1 * a2;       r21 = w21 * a2 * a1
                j12 = max(0.0, tr12 - w12 * a1) * a2
                j21 = max(0.0, tr21 - w21 * a2) * a1
                rtot = r11 + r22 + r12 + r21 + j12 + j21
                dt = rtot > 0.0 ? (-log(rand(rng_mt)) / rtot) : Inf
                if s_cur + dt >= s_lim
                    s_cur = s_lim
                    if !rec1 && s_cur >= 1.0 - 1e-12
                        a_s1[rep] = Float64(a1 + a2)
                        rec1 = true
                    end
                    continue
                end
                s_cur += dt
                u = rand(rng_mt) * rtot
                if (u -= r11) <= 0.0; a1 -= 1
                elseif (u -= r22) <= 0.0; a2 -= 1
                elseif (u -= r12) <= 0.0; a2 -= 1
                elseif (u -= r21) <= 0.0; a1 -= 1
                elseif (u -= j12) <= 0.0; a2 -= 1; a1 += 1
                else; a1 -= 1; a2 += 1
                end
            end
            a_s2[rep] = Float64(a1 + a2)
        end
        m_s1 = sum(a_s1) / n_rep_mt; m_s2 = sum(a_s2) / n_rep_mt
        emp_cov_12 = sum((a_s1[k] - m_s1) * (a_s2[k] - m_s2) for k in 1:n_rep_mt) / (n_rep_mt - 1)
        @test isapprox(mt.cov[1, 3], emp_cov_12; rtol = 0.25, atol = 0.35)

        # ForwardDiff gradient through multi-time gaussian_synthetic_loglik
        obs_gsl = mt.mean .+ 0.3 .* mt.sd
        function f_gsl_ad(θ)
            T = eltype(θ)
            f11 = exp(θ[1]); g12 = exp(θ[2])
            Fm = T[f11 3.0; 2.0 20.0]
            Gm = T[0.0 g12; 1.5 0.0]
            Ym = T[50.0, 50.0]
            Dm = T[1.0, 1.0]
            tf_a = TFGY{T}([T_end_mc, 0.0], [Fm, Fm], [Gm, Gm], [Ym, Ym], [Dm, Dm], ["D1", "D2"])
            r_a = solve_structured_moments(tf_a, [10, 10];
                                           states = (:lineages, :cherries, :branch_lengths),
                                           closure = NB2(), npoints = 31,
                                           save_jacobians = true, reltol = 1e-8, abstol = 1e-10)
            return gaussian_synthetic_loglik(obs_gsl, r_a, (:A_tot, :C_tot); s = s_pts, ridge = 1e-6)
        end
        θ_g = [log(25.0), log(2.0)]
        g_gsl_ad = ForwardDiff.gradient(f_gsl_ad, θ_g)
        eps_g = 1e-5
        g_gsl_fd = [(f_gsl_ad(θ_g .+ eps_g .* (1:2 .== j)) - f_gsl_ad(θ_g .- eps_g .* (1:2 .== j))) / (2 * eps_g) for j in 1:2]
        @test all(isfinite, g_gsl_ad)
        @test isapprox(g_gsl_ad, g_gsl_fd; rtol = 5e-4, atol = 5e-4)
    end

    @testset "Milestone 6: NB2Simplex joint-floor closure & near-root hybrid master switch" begin
        # 1. m=1 exact identity between NB2() and NB2Simplex()
        F1 = reshape([10.0], 1, 1); G1 = reshape([0.0], 1, 1); Y1 = [40.0]; D1 = [1.0]
        tf1 = TFGY{Float64}([5.0, 0.0], [F1, F1], [G1, G1], [Y1, Y1], [D1, D1], ["I"])
        r_nb1 = solve_structured_moments(tf1, [12]; states = (:lineages, :cherries, :branch_lengths), closure = NB2(), npoints = 41)
        r_spx1 = solve_structured_moments(tf1, [12]; states = (:lineages, :cherries, :branch_lengths), closure = NB2Simplex(), npoints = 41)
        @test isapprox(r_spx1.A_tot_mean, r_nb1.A_tot_mean; rtol = 1e-8, atol = 1e-8)
        @test isapprox(r_spx1.A_tot_var, r_nb1.A_tot_var; rtol = 1e-8, atol = 1e-8)
        @test isapprox(r_spx1.B_tot_var, r_nb1.B_tot_var; rtol = 1e-8, atol = 1e-8)

        # 2. m=2 near-MRCA comparison vs exact 2-deme Kolmogorov master: NB2Simplex tightens tail A_tot variance
        F2_s = [18.0 1.5; 1.5 18.0]; G2_s = [0.0 2.0; 2.0 0.0]; Y2_s = [30.0, 30.0]; D2_s = [1.0, 1.0]
        sgrid_2 = collect(range(0.0, 6.0; length = 61))
        tf2_s = TFGY{Float64}([6.0, 0.0], [F2_s, F2_s], [G2_s, G2_s], [Y2_s, Y2_s], [D2_s, D2_s], ["D1", "D2"])
        ex2 = solve_exact_2deme_alc_master(4, 4, F2_s, G2_s, Y2_s, sgrid_2)
        r_nb2 = solve_structured_moments(tf2_s, [4, 4]; states = (:lineages, :cherries), closure = NB2(), sgrid = sgrid_2)
        r_spx2 = solve_structured_moments(tf2_s, [4, 4]; states = (:lineages, :cherries), closure = NB2Simplex(), sgrid = sgrid_2)
        @test !r_spx2.has_negative_variance
        # Near the MRCA (end of horizon), NB2Simplex respects sum(A_i) >= 1 and tracks exact tail A_tot variance
        @test r_spx2.A_tot_var[end] <= r_nb2.A_tot_var[end] + 1e-6
        @test abs(r_spx2.A_tot_var[end] - ex2.A_var[end]) <= abs(r_nb2.A_tot_var[end] - ex2.A_var[end]) + 1e-3
        @test maximum(abs.(r_spx2.A_tot_mean .- ex2.A_mean)) < 0.35

        # ForwardDiff gradient through NB2Simplex() matches central finite differences
        function f_spx_ad(θ)
            T = eltype(θ)
            f11 = exp(θ[1]); g12 = exp(θ[2])
            Fm = T[f11 1.5; 1.5 18.0]
            Gm = T[0.0 g12; 2.0 0.0]
            Ym = T[30.0, 30.0]; Dm = T[1.0, 1.0]
            tf_a = TFGY{T}([4.0, 0.0], [Fm, Fm], [Gm, Gm], [Ym, Ym], [Dm, Dm], ["D1", "D2"])
            r_a = solve_structured_moments(tf_a, [6, 6]; states = (:lineages, :cherries, :branch_lengths),
                                           closure = NB2Simplex(), npoints = 21, reltol = 1e-8, abstol = 1e-10)
            return r_a.B_tot_mean[end] + r_a.A_tot_var[end]
        end
        θ_x = [log(18.0), log(2.0)]
        g_x_ad = ForwardDiff.gradient(f_spx_ad, θ_x)
        eps_x = 1e-5
        g_x_fd = [(f_spx_ad(θ_x .+ eps_x .* (1:2 .== j)) - f_spx_ad(θ_x .- eps_x .* (1:2 .== j))) / (2 * eps_x) for j in 1:2]
        @test all(isfinite, g_x_ad)
        @test isapprox(g_x_ad, g_x_fd; rtol = 5e-4, atol = 5e-4)

        # 3. Hybrid near-root exact master switch (`exact_root_switch`) eliminates tail error on single-deme & Sackin
        sgrid_hyb = collect(range(0.0, 12.0; length = 61))
        n_hyb = 30
        ex_nlft = solve_exact_nlft_master(n_hyb, _ -> 0.5, sgrid_hyb)
        r_plain = solve_single_deme_moments(n_hyb, _ -> 0.5, sgrid_hyb; closure = NB2())
        r_hyb   = solve_single_deme_moments(n_hyb, _ -> 0.5, sgrid_hyb; closure = NB2(), exact_root_switch = 10)
        @test !r_hyb.has_negative_variance
        @test abs(r_hyb.B_std[end] - ex_nlft.B_std[end]) <= abs(r_plain.B_std[end] - ex_nlft.B_std[end]) + 0.05
        @test isapprox(r_hyb.A_mean[end], ex_nlft.A_mean[end]; atol = 0.02)
        @test isapprox(r_hyb.B_mean[end], ex_nlft.B_mean[end]; rtol = 0.02)

        ex_sk = solve_exact_sackin_master(n_hyb, _ -> 0.5, sgrid_hyb)
        sk_plain = solve_single_deme_sackin_moments(n_hyb, _ -> 0.5, sgrid_hyb; closure = NB2())
        sk_hyb   = solve_single_deme_sackin_moments(n_hyb, _ -> 0.5, sgrid_hyb; closure = NB2(), exact_root_switch = 10)
        @test !sk_hyb.has_negative_variance
        @test abs(sk_hyb.K_std[end] - ex_sk.K_std[end]) < abs(sk_plain.K_std[end] - ex_sk.K_std[end]) + 1.0
        @test isapprox(sk_hyb.K_std[end], ex_sk.K_std[end]; rtol = 0.05)

        # Small-n direct exact master delegation when n <= exact_root_switch + PSD covariance check
        for S_mat in r_hyb.Sigma
            @test isapprox(S_mat, S_mat'; atol = 1e-12)
            @test minimum(eigvals(Symmetric(S_mat))) >= -1e-10
        end
        sk_small = solve_single_deme_sackin_moments(8, _ -> 0.5, sgrid_hyb; closure = NB2(), exact_root_switch = 10)
        ex_sk8 = solve_exact_sackin_master(8, _ -> 0.5, sgrid_hyb)
        @test isapprox(sk_small.K_std[end], ex_sk8.K_std[end]; atol = 1e-10)
        @test isapprox(sk_small.cov_AQ, ex_sk8.cov_AQ; atol = 1e-10)
        @test isapprox(sk_small.cov_AK, ex_sk8.cov_AK; atol = 1e-10)
        @test any(x -> abs(x) > 1e-4, ex_sk8.cov_AK)

        # Unsupported exact_root_switch combinations throw ArgumentError instead of silently ignoring
        @test_throws ArgumentError solve_single_deme_moments(15, _ -> 0.5, sgrid_hyb;
            closure = NB2(), sample_times = [2.0], sample_counts = [5], exact_root_switch = 10)
        @test_throws ArgumentError solve_single_deme_moments(15, _ -> ForwardDiff.Dual(0.5, 1.0), sgrid_hyb;
            closure = NB2(), exact_root_switch = 10)
        @test_throws ArgumentError solve_single_deme_sackin_moments(15, _ -> ForwardDiff.Dual(0.5, 1.0), sgrid_hyb;
            closure = NB2(), exact_root_switch = 10)
    end

    @testset "Round 9 Tri-Model Hardening Regressions (GLCT, PDE, Godambe, Moments)" begin
        # 1. R0_euler_lotka smooth derivative at cv2 -> 0+ (analytic limit: -exp(1)/2)
        d_r0_0 = ForwardDiff.derivative(c -> R0_euler_lotka(1.0, c, 1.0), 0.0)
        @test isapprox(d_r0_0, -exp(1.0) / 2.0; rtol = 1e-10)
        d_r0_tiny = ForwardDiff.derivative(c -> R0_euler_lotka(1.0, c, 1.0), 1e-12)
        @test isapprox(d_r0_tiny, -exp(1.0) / 2.0; rtol = 1e-8)

        # 2. exact_growth_rate Dual AD at beta0 == 0 (singular resolvent boundary)
        sp_exp1 = ph_exponential(5.0)
        @test isapprox(ForwardDiff.derivative(b -> exact_growth_rate(sp_exp1, b; mu = 0.05, S0_frac = 0.8), 0.0), 0.8; atol = 1e-12)
        # Subcritical declining 2-stage Erlang satisfies true invasion eigenvector without clamping r at 0
        sp_e2 = ph_erlang(2, 4.0)
        r_sub = exact_growth_rate(sp_e2, 0.1; mu = 0.0, S0_frac = 1.0)
        @test r_sub < 0.0
        v_sub = stable_stage_distribution(sp_e2, r_sub)
        J_sub = sp_e2.A' + 0.1 .* (sp_e2.alpha * sp_e2.beta_rel')
        @test isapprox(J_sub * v_sub, r_sub .* v_sub; atol = 1e-10)

        # 3. solve_glct_tfgy / PhaseTypeSpec bounds & singularity guards
        @test_throws ArgumentError solve_glct_tfgy(sp_e2, 0.5, 1000.0, 999.0, [1.0], 0.0, (0.0, 5.0))
        @test_throws ArgumentError solve_glct_tfgy(sp_e2, 0.5, 1000.0, 999.0, [0.5, 0.5, 0.0], 0.0, (0.0, 5.0))
        @test_throws ArgumentError PhaseTypeSpec("singular", [1.0, 0.0], [-1.0 1.0; 1.0 -1.0])

        # 4. kernel_weibull adaptive bracketing for extreme cv2 = 100 & PDE domain guards
        kw_hi = kernel_weibull(7.0, 100.0)
        @test isapprox(kw_hi.cv2, 100.0; atol = 1e-12)
        # Verify survival integrates to mean ~ 7.0 (not clamped at shape 0.25 -> cv2=69)
        @test kw_hi.survival(7.0) < 0.2
        @test_throws ArgumentError kernel_weibull(7.0, -1.0)
        @test_throws ArgumentError solve_infection_age_pde(kw_hi, 0.5, 1000.0, 10.0, 10.0, 1.0; h = 0.05)

        # 5. godambe_sandwich: NaN one_step_bias on indefinite H, scores_are_nll_grad sign, nonfinite rejection
        gs_ind = godambe_sandwich([[1.0], [-1.0]], [fill(-2.0, 1, 1), fill(-2.0, 1, 1)])
        @test !gs_ind.H_is_posdef && all(isnan, gs_ind.one_step_bias)
        gs_nll = godambe_sandwich([[2.0], [2.0]], [fill(4.0, 1, 1), fill(4.0, 1, 1)]; scores_are_nll_grad = true)
        gs_pos = godambe_sandwich([[2.0], [2.0]], [fill(4.0, 1, 1), fill(4.0, 1, 1)]; scores_are_nll_grad = false)
        @test isapprox(gs_nll.one_step_bias[1], -0.5; atol = 1e-10)
        @test isapprox(gs_pos.one_step_bias[1], +0.5; atol = 1e-10)
        @test_throws ArgumentError godambe_sandwich([[NaN]], [fill(1.0, 1, 1)])

        # 6. _merge_exact_ab_psd! Schur-complement PSD guarantee on Codex's rank-1 counterexample + 200 random cases
        S_ce = Matrix{Float64}(I, 5, 5)
        S_ce[1, 2] = S_ce[2, 1] = 1.0
        Phylodynamics._merge_exact_ab_psd!(S_ce, 1.0, 1.0, 1.0)
        @test isapprox(S_ce[1, 1], 1.0; atol = 1e-12)
        @test isapprox(S_ce[4, 4], 1.0; atol = 1e-12)
        @test isapprox(S_ce[1, 4], 1.0; atol = 1e-12)
        @test isapprox(S_ce[1, 2], S_ce[4, 2]; atol = 1e-10)
        @test minimum(eigvals(Symmetric(S_ce))) >= -1e-11
        rng_psd = StableRNG(9099)
        for _ in 1:200
            A_r = randn(rng_psd, 5, 5)
            S_r = A_r * A_r'
            va_r = abs(randn(rng_psd)) + 1e-4
            vb_r = abs(randn(rng_psd)) + 1e-4
            cab_r = (2.0 * rand(rng_psd) - 1.0) * sqrt(va_r * vb_r)
            Phylodynamics._merge_exact_ab_psd!(S_r, va_r, vb_r, cab_r)
            @test isapprox(S_r[1, 1], va_r; atol = 1e-12)
            @test isapprox(S_r[4, 4], vb_r; atol = 1e-12)
            @test isapprox(S_r[1, 4], cab_r; atol = 1e-12)
            @test minimum(eigvals(Symmetric(S_r))) >= -1e-10
        end

        # 7. _propagate_phi stiff stability (Codex J*ds = -10 counterexample: exact exp(-10), not 188)
        phi_stiff = Phylodynamics._propagate_phi([fill(-10.0, 1, 1), fill(-10.0, 1, 1)], [0.0, 1.0], 0.0, 1.0)
        @test isapprox(phi_stiff[1, 1], exp(-10.0); rtol = 1e-4)

        # 8. multi_time_moments PSD on deep 20-tip Kingman (Gemini counterexample: s = [0.5, 2, 5, 8])
        F_k = reshape([1.0], 1, 1); G_k = reshape([0.0], 1, 1); Y_k = [1.0]; D_k = [1.0]
        tf_k = TFGY{Float64}([8.0, 0.0], [F_k, F_k], [G_k, G_k], [Y_k, Y_k], [D_k, D_k], ["I"])
        r_k20 = solve_structured_moments(tf_k, [20];
            states = (:lineages, :cherries, :branch_lengths),
            closure = NB2(), npoints = 201, save_jacobians = true)
        mt_k20 = multi_time_moments(r_k20, (:A_tot, :L_tot, :C_tot, :B_tot), [0.5, 2.0, 5.0, 8.0])
        @test minimum(eigvals(Symmetric(mt_k20.cov))) >= -1e-8
        mh_k20 = multi_time_mahalanobis(mt_k20.mean, r_k20, (:A_tot, :L_tot, :C_tot, :B_tot), [0.5, 2.0, 5.0, 8.0])
        @test mh_k20.cholesky_ok && isapprox(mh_k20.stat, 0.0; atol = 1e-10)
        @test_throws ArgumentError multi_time_moments(r_k20, (:A_tot,), [0.5, 9.5])

        # 9. NB2Simplex near-MRCA positivity at s = 100 (Gemini counterexample on Milestone 6 model)
        F2_s = [18.0 1.5; 1.5 18.0]; G2_s = [0.0 2.0; 2.0 0.0]; Y2_s = [30.0, 30.0]; D2_s = [1.0, 1.0]
        tf2_long = TFGY{Float64}([100.0, 0.0], [F2_s, F2_s], [G2_s, G2_s], [Y2_s, Y2_s], [D2_s, D2_s], ["D1", "D2"])
        r_spx_long = solve_structured_moments(tf2_long, [4, 4]; states = (:lineages, :cherries), closure = NB2Simplex(), npoints = 101)
        @test !r_spx_long.has_negative_variance
        @test all(v -> v >= -1e-8, r_spx_long.A_tot_var)

        # 10. Out-of-range heterochronous sample_times throw ArgumentError
        @test_throws ArgumentError solve_single_deme_moments(10, _ -> 0.5, collect(0.0:0.5:5.0);
            closure = NB2(), sample_times = [6.0], sample_counts = [2])
        @test_throws ArgumentError solve_structured_moments(tf2_long, [4, 4];
            closure = NB2(), sample_times = [150.0], sample_counts = [[2, 2]])
    end

    @testset "Round 10 Hardening Regressions (root-switch stiff_fallback, pulse discontinuities, Sackin multi-time)" begin
        # 1. exact_root_switch + stiff_fallback=true (3-arg _choose_moment_solver fix)
        sg_r10 = collect(range(0.0, 10.0; length = 41))
        r_sw_stiff = solve_single_deme_moments(20, _ -> 0.5, sg_r10; closure = NB2(), exact_root_switch = 8, stiff_fallback = true)
        @test !r_sw_stiff.has_negative_variance && isfinite(r_sw_stiff.A_mean[end])
        sk_sw_stiff = solve_single_deme_sackin_moments(20, _ -> 0.5, sg_r10; closure = NB2(), exact_root_switch = 8, stiff_fallback = true)
        @test !sk_sw_stiff.has_negative_variance && isfinite(sk_sw_stiff.K_std[end])

        # 2. Heterochronous pulse discontinuity: off-grid query before pulse must NOT smear post-pulse lineages
        F0 = reshape([0.0], 1, 1); G0 = reshape([0.0], 1, 1); Y0 = [100.0]; D0 = [1.0]
        tf0 = TFGY{Float64}([1.0, 0.0], [F0, F0], [G0, G0], [Y0, Y0], [D0, D0], ["I"])
        r_p0 = solve_structured_moments(tf0, [2]; states = (:lineages,), closure = NB2(),
            sgrid = [0.0, 1.0], sample_times = [0.5], sample_counts = [[4]], save_jacobians = true)
        mt_p0 = multi_time_moments(r_p0, (:A_tot,), [0.25, 0.5, 0.75])
        @test isapprox(mt_p0.mean[1], 2.0; atol = 1e-12)
        @test isapprox(mt_p0.mean[2], 6.0; atol = 1e-12)
        @test isapprox(mt_p0.mean[3], 6.0; atol = 1e-12)

        # 3. Multi-deme Sackin multi_time_moments: PSD on non-Q subspace + J_eff regression consistency
        F2_r10 = [18.0 2.0; 2.0 18.0]; G2_r10 = [0.0 2.0; 2.0 0.0]; Y2_r10 = [40.0, 40.0]; D2_r10 = [1.0, 1.0]
        tf2_r10 = TFGY{Float64}([4.0, 0.0], [F2_r10, F2_r10], [G2_r10, G2_r10], [Y2_r10, Y2_r10], [D2_r10, D2_r10], ["D1", "D2"])
        r_sk2 = solve_structured_moments(tf2_r10, [8, 8]; states = (:lineages, :sackin), closure = NB2(), npoints = 41, save_jacobians = true)
        mt_sk2 = multi_time_moments(r_sk2, (:A_tot, :K), [0.5, 1.5, 3.0])
        @test minimum(eigvals(Symmetric(mt_sk2.cov))) >= -1e-8
        mh_sk2 = multi_time_mahalanobis(mt_sk2.mean, r_sk2, (:A_tot, :K), [0.5, 1.5, 3.0])
        @test mh_sk2.cholesky_ok && isapprox(mh_sk2.stat, 0.0; atol = 1e-10)
    end
end

end

using Distributions: LogNormal, logpdf
using Statistics: mean, std, cor

function _spf_logmeanexp_se(lls::AbstractVector{Float64})
    fin = filter(isfinite, lls)
    isempty(fin) && return (-Inf, Inf)
    m = maximum(fin)
    ws = exp.(fin .- m)
    mw = mean(ws)
    return (m + log(mw), (std(ws) / sqrt(length(ws))) / mw)
end

@testset "8. Forward-in-Time Stochastic Epidemic RB-PF, Hybrid CLE & CPM-PMMH" begin

    @testset "8a. MGPTree Parser, ReMASTERStepper Interop & Exact LBDP Oracle" begin
        t_simple = parse_mgp_newick("([&&PhyloPOMP type=sample]:2.0);", t0=0.0, time=2.0)
        @test t_simple.n_roots == 1
        @test t_simple.n_branches == 0
        @test t_simple.n_inline == 0
        @test t_simple.n_terminal == 1
        ll_s, _ = lbdp_exact(t_simple; λ=0.0, μ=0.0, ψ=0.0, χ=0.5, n0=10)
        @test isapprox(ll_s, log(10 * 0.5) - 10 * 0.5 * 2.0; atol=1e-12)

        # Native Phylodynamics.PhyloTree (from ReMASTERStepper) -> MGPTree conversion
        rn_rem = @reaction_network SEIR_PFTest begin
            β / pop, S + I --> E + I
            σ, E --> I
            γ, I --> R
        end
        @unpack S, E, I, R = rn_rem
        @unpack β, σ, γ, pop = rn_rem
        rem_prob = TreeProblem(rn_rem, [E, I], [S => 999, E => 0, I => 1, R => 0], (0.0, 12.0),
                               [β => 1.2, σ => 0.5, γ => 0.3, pop => 1000.0], [I => 20])
        rem_tree = solve(rem_prob, ReMASTERStepper(); rng=StableRNG(8001))
        mt = mgp_tree(rem_tree; t0=0.0, tf=12.0)
        @test mt isa MGPTree
        @test mt.n_roots == 1
        @test mt.n_terminal == 20
        @test mt.n_branches == 19
    end

    @testset "8b. Catalyst Compilation & Zero-Allocation RK4 Riccati Doob-h Guide" begin
        m_lbdp = make_lbdp_model()
        m_sir = make_sir_model()
        m_seir = make_seir_model()
        @test m_lbdp.n_demes == 1 && m_lbdp.n_species == 1
        @test m_sir.n_demes == 1 && m_sir.n_species == 3
        @test m_seir.n_demes == 2 && m_seir.n_species == 4

        # RK4 Doob guide matches exact analytical LBDP G(t) to < 1e-5 with 0 bytes allocated on update!
        λ, μ, ψ, χ = 2.0, 1.0, 1.0, 0.1
        pv = pack_params(m_lbdp, (λ=λ, μ=μ, ψ=ψ, χ=χ))
        u0_lb = [10.0]
        dg = DoobGuide(m_lbdp, 0.0, 5.0; n_grid=65)
        build_doob_guide!(dg, m_lbdp, u0_lb, pv, 0.0, 5.0)
        allocs = @allocated build_doob_guide!(dg, m_lbdp, u0_lb, pv, 0.0, 5.0)
        @test allocs == 0

        a = λ - μ + ψ + χ
        b = λ - μ - ψ - χ
        d = sqrt(b * b + 4.0 * λ * (ψ + χ))
        G_exact(t) = begin
            ω = 0.5 * d * (t - 5.0)
            (d * cosh(ω) + a * sinh(ω)) / (d * cosh(ω) + b * sinh(ω))
        end
        @test all(j -> isapprox(dg.g_vals[1, j], G_exact(dg.t_grid[j]); atol=1e-5), eachindex(dg.t_grid))
    end

    @testset "8c. Exact Unbiasedness vs Exact Finite-State SEIR (-3.1014) & LBDP" begin
        # Simon Frost's exact finite-state SEIR test (PhyloPOMP.jl Issue #8): exact logL = -3.1014
        t_exact = parse_mgp_newick("(([&&PhyloPOMP type=sample]:0.9)[&&PhyloPOMP type=sample]:0.6);", t0=0.0, time=1.8)
        seir_m = make_seir_model()
        par_ex = (β=4.0, σ=0.7, γ=0.5, ω=0.2, ψ=0.4, χ=0.0, pop=6.0)
        u0_ex = (S=4.0, E=0.0, I=1.0, R=1.0)
        ws_ex = RBParticleFilterWorkspace(seir_m, t_exact, 400)
        rng = StableRNG(8002)

        res0 = [run_rb_pf(seir_m, t_exact, u0_ex, par_ex; Np=400, mode=:exact_jump, twist_strength=0.0, workspace=ws_ex, rng=rng) for _ in 1:32]
        ll0, se0 = _spf_logmeanexp_se([r.loglik for r in res0])
        @test isapprox(ll0, -3.1014; atol=max(0.05, 3.5 * se0))

        res1 = [run_rb_pf(seir_m, t_exact, u0_ex, par_ex; Np=400, mode=:exact_jump, twist_strength=1.0, workspace=ws_ex, rng=rng) for _ in 1:32]
        ll1, se1 = _spf_logmeanexp_se([r.loglik for r in res1])
        @test isapprox(ll1, -3.1014; atol=max(0.05, 3.5 * se1))

        # Exact LBDP multi-branch check vs lbdp_exact
        t_lb = parse_mgp_newick("(((:0.3,:0.5):0.4,(:0.2,:0):0.6):0.3,:0.9):0.2;", t0=0.0, time=1.6)
        lbdp_m = make_lbdp_model()
        ll_lb_ex, _ = lbdp_exact(t_lb; λ=2.0, μ=1.0, ψ=0.8, χ=0.2, n0=12)
        res_lb = [run_rb_pf(lbdp_m, t_lb, (I=12.0,), (λ=2.0, μ=1.0, ψ=0.8, χ=0.2);
                            Np=400, mode=:exact_jump, twist_strength=1.0, rng=rng) for _ in 1:24]
        ll_lb, se_lb = _spf_logmeanexp_se([r.loglik for r in res_lb])
        @test isapprox(ll_lb, ll_lb_ex; atol=max(0.12, 3.5 * se_lb))
    end

    @testset "8d. CLE Girsanov Unbiasedness, StochasticPhyloLogLik & CPM-PMMH" begin
        sir_m = make_sir_model()
        t_syn = parse_mgp_newick(
            "(([&&PhyloPOMP type=sample]:0.4,[&&PhyloPOMP type=sample]:0.6)[&&PhyloPOMP type=node]:0.3,[&&PhyloPOMP type=sample]:0.8)[&&PhyloPOMP type=node]:0.2;",
            t0=0.0, time=1.1,
        )
        u0_big = (S=4800.0, I=150.0, R=50.0)
        par_big = (β=2.2, γ=2.0, ω=0.0, ψ=0.0, χ=0.05, pop=5000.0)
        rng = StableRNG(8003)

        # CLE untwisted vs Girsanov-twisted agreement
        r0 = [run_rb_pf(sir_m, t_syn, u0_big, par_big; Np=300, mode=:cle, twist_strength=0.0, dt_max=0.05, rng=rng) for _ in 1:16]
        r1 = [run_rb_pf(sir_m, t_syn, u0_big, par_big; Np=300, mode=:cle, twist_strength=1.0, dt_max=0.05, rng=rng) for _ in 1:16]
        ll0, se0 = _spf_logmeanexp_se([r.loglik for r in r0])
        ll1, se1 = _spf_logmeanexp_se([r.loglik for r in r1])
        @test isapprox(ll0, ll1; atol=max(0.15, 4.0 * (se0 + se1)))

        # Reusable StochasticPhyloLogLik callable & correlated PFNoise
        ll_obj = StochasticPhyloLogLik(
            sir_m, t_syn, u0_big, (ω=0.0, ψ=0.0, χ=0.05, pop=5000.0), [:β, :γ];
            Np=64, mode=:cle, n_cle_substeps=4, twist_strength=1.0, sort_resample=true, use_crn=true, rng=rng,
        )
        ll1s = Float64[]
        ll2s = Float64[]
        nz_prop = copy(ll_obj.noise)
        for _ in 1:25
            propose_correlated_noise!(ll_obj.noise, ll_obj.noise, 0.0, rng)
            propose_correlated_noise!(nz_prop, ll_obj.noise, 0.98, rng)
            push!(ll1s, ll_obj([log(2.2), log(2.0)]; noise=ll_obj.noise))
            push!(ll2s, ll_obj([log(2.25), log(2.0)]; noise=nz_prop))
        end
        @test cor(ll1s, ll2s) > 0.7

        # End-to-end Twisted CPM-PMMH smoke test
        pmmh = run_cpm_pmmh(
            sir_m, t_syn, u0_big, (ω=0.0, ψ=0.0, χ=0.05, pop=5000.0), [:β, :γ], [2.2, 2.0],
            θ -> logpdf(LogNormal(log(2.2), 0.5), θ[1]) + logpdf(LogNormal(log(2.0), 0.5), θ[2]);
            n_iter=60, burnin=15, Np=48, ρ=0.95, proposal_sd=0.08, mode=:cle, n_cle_substeps=3, rng=rng,
        )
        @test pmmh isa PMMHResult
        @test all(isfinite, pmmh.loglik_trace)
        @test pmmh.accept_rate > 0.0
        @test all(x -> isfinite(x) && x >= 1.0, pmmh.iat)

        # Direct PhyloTree dispatch on run_rb_pf
        rn_sir = @reaction_network SIR_Dispatch begin
            β / pop, S + I --> 2I
            γ, I --> R
        end
        @unpack S, I, R = rn_sir
        @unpack β, γ, pop = rn_sir
        pt = solve(TreeProblem(rn_sir, [I], [S => 499, I => 1, R => 0], (0.0, 8.0),
                               [β => 1.5, γ => 0.4, pop => 500.0], [I => 15]),
                   ReMASTERStepper(); rng=StableRNG(8004))
        res_pt = run_rb_pf(sir_m, pt, (S=499.0, I=1.0, R=0.0), (β=1.5, γ=0.4, ω=0.0, ψ=0.0, χ=0.05, pop=500.0);
                           Np=64, mode=:hybrid, hybrid_threshold=20.0, twist_strength=1.0, t0=0.0, tf=8.0, rng=rng)
        @test res_pt isa PFResult
        @test isfinite(res_pt.loglik)
        @test res_pt.survival_rate > 0.8
    end

end

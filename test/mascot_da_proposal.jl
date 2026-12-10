using Test
using Phylodynamics
using Catalyst
using Distributions
using LinearAlgebra
using Random
using StableRNGs
using Statistics

# Exact SEIR SSA genealogy simulator matching Paper 3 Table 4 & Exp 3c
mutable struct _TestSimNode
    id::Int
    time::Float64
    parent::Int
    children::Vector{Int}
    is_sample::Bool
end

function _sim_seir_mgp(; β=0.85, σ=0.40, γ=0.25, χ=0.008,
                       S0=9900, E0=40, I0=60, R0=0, tf=18.0,
                       destruct_to_R::Bool=true, rng=StableRNG(3003))
    pop = Float64(S0 + E0 + I0 + R0)
    S, R = S0, R0
    nodes = _TestSimNode[]
    E_hosts = Int[]
    I_hosts = Int[]
    for _ in 1:E0
        nid = length(nodes) + 1
        push!(nodes, _TestSimNode(nid, 0.0, 0, Int[], false))
        push!(E_hosts, nid)
    end
    for _ in 1:I0
        nid = length(nodes) + 1
        push!(nodes, _TestSimNode(nid, 0.0, 0, Int[], false))
        push!(I_hosts, nid)
    end
    root_ids = vcat(E_hosts, I_hosts)
    t = 0.0
    while t < tf
        nE = length(E_hosts); nI = length(I_hosts)
        r_tr = β * S * nI / pop
        r_pr = σ * nE
        r_rc = γ * nI
        r_ds = χ * nI
        rtot = r_tr + r_pr + r_rc + r_ds
        rtot <= 0.0 && break
        dt = -log(rand(rng)) / rtot
        t + dt >= tf && break
        t += dt
        u = rand(rng) * rtot
        if u < r_tr
            idx = rand(rng, 1:nI)
            par_nid = I_hosts[idx]
            br_id = length(nodes) + 1
            push!(nodes, _TestSimNode(br_id, t, par_nid, Int[], false))
            push!(nodes[par_nid].children, br_id)
            I_hosts[idx] = br_id
            S -= 1
            push!(E_hosts, br_id)
        elseif u < r_tr + r_pr
            idx = rand(rng, 1:nE)
            nid = E_hosts[idx]
            E_hosts[idx] = E_hosts[end]; pop!(E_hosts)
            push!(I_hosts, nid)
        elseif u < r_tr + r_pr + r_rc
            idx = rand(rng, 1:nI)
            I_hosts[idx] = I_hosts[end]; pop!(I_hosts)
            R += 1
        else
            idx = rand(rng, 1:nI)
            par_nid = I_hosts[idx]
            sp_id = length(nodes) + 1
            push!(nodes, _TestSimNode(sp_id, t, par_nid, Int[], true))
            push!(nodes[par_nid].children, sp_id)
            I_hosts[idx] = I_hosts[end]; pop!(I_hosts)
            destruct_to_R && (R += 1)
        end
    end
    has_samp = falses(length(nodes))
    for i in length(nodes):-1:1
        if nodes[i].is_sample || any(c -> has_samp[c], nodes[i].children)
            has_samp[i] = true
        end
    end
    function emit_nwk(u::Int, par_t::Float64)
        chs = [c for c in nodes[u].children if has_samp[c]]
        bl = max(0.0, nodes[u].time - par_t)
        if isempty(chs)
            return "[&&PhyloPOMP type=sample]:$(repr(bl))"
        elseif length(chs) == 1 && !nodes[u].is_sample
            return emit_nwk(chs[1], par_t)
        elseif length(chs) == 1 && nodes[u].is_sample
            return "($(emit_nwk(chs[1], nodes[u].time)))[&&PhyloPOMP type=sample]:$(repr(bl))"
        else
            return "($(join([emit_nwk(c, nodes[u].time) for c in chs], ",")))[&&PhyloPOMP type=$(nodes[u].is_sample ? "sample" : "node")]:$(repr(bl))"
        end
    end
    parts = String[]
    for r in root_ids
        if has_samp[r]
            chs = [c for c in nodes[r].children if has_samp[c]]
            if length(chs) == 1
                push!(parts, emit_nwk(chs[1], 0.0) * ";")
            else
                push!(parts, "($(join([emit_nwk(c, 0.0) for c in chs], ",")))[&&PhyloPOMP type=node]:0.0;")
            end
        end
    end
    isempty(parts) && return nothing
    return parse_mgp_newick(join(parts, ""); t0=0.0, time=tf)
end

@testset "MASCOT DA Proposal & Surrogate" begin

    @testset "1. Multivariate Student-t logpdf & sampling exactness" begin
        μ = [0.2, -0.5, 1.1]
        Σ = [0.15 0.04 -0.02; 0.04 0.22 0.05; -0.02 0.05 0.18]
        df = 5.0
        L = LowerTriangular(Matrix{Float64}(cholesky(Symmetric(Σ)).L))
        ln = Phylodynamics._mvt_log_norm(L, df)
        diff_buf = zeros(3)
        dist_ref = MvTDist(df, μ, Matrix(Symmetric(Σ)))
        rng = StableRNG(101)
        for _ in 1:20
            x = μ .+ randn(rng, 3) .* 0.5
            lp_ours = Phylodynamics._logpdf_mvt(x, μ, L, df, ln, diff_buf)
            lp_ref = logpdf(dist_ref, x)
            @test isapprox(lp_ours, lp_ref; atol=1e-12, rtol=1e-12)
        end
        # Empirical mean & covariance check (Cov = df/(df-2) * Σ)
        N_s = 25000
        xs = Matrix{Float64}(undef, N_s, 3)
        out = zeros(3); z = zeros(3); st = zeros(3)
        for i in 1:N_s
            Phylodynamics._sample_mvt!(out, μ, L, df, z, st, rng)
            xs[i, :] .= out
        end
        @test maximum(abs.(vec(mean(xs; dims=1)) .- μ)) < 0.02
        cov_ref = (df / (df - 2.0)) .* Σ
        @test maximum(abs.(cov(xs) .- cov_ref)) < 0.03
    end

    @testset "2. Surrogate MASCOT parity vs colik_pik_fgy (SIR m=1, SEIR m=2, 3-stage m=3)" begin
        # 2a. SIR (m=1)
        sir_m = make_sir_model()
        nwk_sir = "((t1:1.5,t2:2.0):1.0,(t3:2.2,t4:2.8):0.8):1.2;"
        pt_sir = read_newick(nwk_sir)
        t_sir = mgp_tree(pt_sir; t0=0.0)
        u0_sir = (S=495.0, I=5.0, R=0.0)
        p_sir = (β=1.2, γ=0.35, ω=0.0, ψ=0.0, χ=0.05, pop=500.0)
        ll_surr_sir = mascot_mgp_surrogate_loglik(sir_m, t_sir, u0_sir, p_sir;
                                                  include_sampling=false, n_grid=257)
        bdt_sir = DatedTree(pt_sir; demes=["I"])
        tfgy_sir = Phylodynamics._model_deterministic_tfgy_ad(
            sir_m, pack_state(sir_m, u0_sir), pack_params(sir_m, p_sir), (0.0, t_sir.tf); res=300)
        ll_ref_sir = colik_pik_fgy(bdt_sir, tfgy_sir; likelihood=:MASCOT, finite_sample_F=true, rtol=1e-7, atol=1e-9)
        @test isfinite(ll_surr_sir)
        @test isapprox(ll_surr_sir, ll_ref_sir; atol=0.03)

        # 2b. SEIR (m=2, cross-stage transmission + progression!)
        seir_m = make_seir_model(; destruct_to_R=true)
        u0_seir = (S=9900.0, E=40.0, I=60.0, R=0.0)
        p_seir = (β=0.85, σ=0.40, γ=0.25, ω=0.0, ψ=0.0, χ=0.008, pop=10000.0)
        nwk_seir = "(((t1:2.0,t2:3.0):2.5,(t3:3.5,t4:4.0):1.5):3.0,((t5:2.5,t6:3.5):2.0,t7:5.0):2.5):2.0;"
        pt_seir = read_newick(nwk_seir)
        t_seir = mgp_tree(pt_seir; t0=0.0)
        ll_surr_seir = mascot_mgp_surrogate_loglik(seir_m, t_seir, u0_seir, p_seir;
                                                   include_sampling=false, n_grid=257, finite_sample_F=true)
        bdt_seir = DatedTree(pt_seir; demes=["E", "I"])
        # All tips sampled in I (stage 2)
        ssts = zeros(Float64, length(bdt_seir.sampleTimes), 2)
        ssts[:, 2] .= 1.0
        tfgy_seir = Phylodynamics._model_deterministic_tfgy_ad(
            seir_m, pack_state(seir_m, u0_seir), pack_params(seir_m, p_seir), (0.0, t_seir.tf); res=300)
        ll_ref_seir = colik_pik_fgy(bdt_seir, tfgy_seir; likelihood=:MASCOT,
                                    sampleStates=ssts, finite_sample_F=true, rtol=1e-7, atol=1e-9)
        @test isfinite(ll_surr_seir)
        @test isapprox(ll_surr_seir, ll_ref_seir; atol=0.08)

        # 2c. 3-stage Erlang SE2IR (m=3, tests general m >= 3 scaling-and-squaring!)
        rn3 = @reaction_network SE2IR begin
            β / pop, S + I --> E1 + I
            2 * σ, E1 --> E2
            2 * σ, E2 --> I
            γ, I --> R
        end
        m3 = compile_catalyst_model(rn3, [:E1, :E2, :I];
                                    χ_params=Dict(:I => :χ), destruct_targets=Dict(:I => :R),
                                    pop_param=:pop, name="SE2IR")
        u0_3 = (S=9900.0, E1=20.0, E2=20.0, I=60.0, R=0.0)
        p_3 = (β=0.85, σ=0.40, γ=0.25, χ=0.008, pop=10000.0)
        ll_surr_3 = mascot_mgp_surrogate_loglik(m3, t_seir, u0_3, p_3;
                                                include_sampling=false, n_grid=257, finite_sample_F=true)
        bdt_3 = DatedTree(pt_seir; demes=["E1", "E2", "I"])
        ssts3 = zeros(Float64, length(bdt_3.sampleTimes), 3)
        ssts3[:, 3] .= 1.0
        tfgy_3 = Phylodynamics._model_deterministic_tfgy_ad(
            m3, pack_state(m3, u0_3), pack_params(m3, p_3), (0.0, t_seir.tf); res=300)
        ll_ref_3 = colik_pik_fgy(bdt_3, tfgy_3; likelihood=:MASCOT,
                                 sampleStates=ssts3, finite_sample_F=true, rtol=1e-7, atol=1e-9)
        @test isfinite(ll_surr_3)
        @test isapprox(ll_surr_3, ll_ref_3; atol=0.10)

        # 2d. Inline sampled-ancestor tree (MGP_INLINE_SAMPLE with ψ > 0)
        lbdp_m = make_lbdp_model()
        t_in = parse_mgp_newick("(((t1[&&PhyloPOMP type=sample]:0.8)[&&PhyloPOMP type=sample]:0.7,t2[&&PhyloPOMP type=sample]:1.4):0.5);"; t0=0.0, time=2.5)
        @test t_in.n_inline == 1
        ll_in_s = mascot_mgp_surrogate_loglik(lbdp_m, t_in, [5.0], (λ=1.5, μ=0.8, ψ=0.5, χ=0.2); include_sampling=true)
        ll_in_ns = mascot_mgp_surrogate_loglik(lbdp_m, t_in, [5.0], (λ=1.5, μ=0.8, ψ=0.5, χ=0.2); include_sampling=false)
        @test isfinite(ll_in_s) && isfinite(ll_in_ns)
    end

    @testset "3. Multi-founder 120-tip SEIR & Single-founder I0=1 SEIR: Speed, Accuracy & Profile Peaks" begin
        seir_m = make_seir_model(; destruct_to_R=true)
        # 3a. Multi-founder seed=3003 (Paper 3 Table 4)
        t_10k = _sim_seir_mgp(; β=0.85, σ=0.40, γ=0.25, χ=0.008, S0=9900, E0=40, I0=60, R0=0, tf=18.0, rng=StableRNG(3003))
        @test t_10k.n_terminal > 80 && t_10k.n_roots > 1
        u0_10k = (S=9900.0, E=40.0, I=60.0, R=0.0)
        fix_10k = (ω=0.0, ψ=0.0, χ=0.008, pop=10000.0)
        da_fn = build_mascot_da_surrogate(seir_m, t_10k, u0_10k, fix_10k, [:β, :σ, :γ];
                                          include_sampling=true, n_grid=129)
        x_true = log.([0.85, 0.40, 0.25])
        # Warmup
        ll0 = da_fn(x_true)
        @test isfinite(ll0)
        # Speed check (< 2 ms; target < 1 ms)
        times_ms = Float64[]
        for _ in 1:50
            t0_ns = time_ns()
            v = da_fn(x_true)
            push!(times_ms, (time_ns() - t0_ns) / 1e6)
            @assert isfinite(v)
        end
        med_ms = median(times_ms)
        @info "mascot_mgp_surrogate_loglik 120-tip multi-founder SEIR median runtime" med_ms
        @test med_ms < 2.0

        # Thread-safety check
        th_vals = Vector{Float64}(undef, 16)
        Threads.@threads for i in 1:16
            th_vals[i] = da_fn(x_true)
        end
        @test all(v -> v == ll0, th_vals)

        # Profile peak checks near true (β=0.85, σ=0.40, γ=0.25)
        β_grid = [0.45, 0.65, 0.85, 1.05, 1.35]
        ll_β = [da_fn(log.([b, 0.40, 0.25])) for b in β_grid]
        @test all(isfinite, ll_β)
        @test 0.65 <= β_grid[argmax(ll_β)] <= 1.05

        γ_grid = [0.10, 0.18, 0.25, 0.35, 0.55]
        ll_γ = [da_fn(log.([0.85, 0.40, g])) for g in γ_grid]
        @test all(isfinite, ll_γ)
        @test 0.18 <= γ_grid[argmax(ll_γ)] <= 0.35

        # Laplace fit directly on multi-root forest
        prior_broad = θ -> logpdf(LogNormal(log(0.70), 0.7), θ[1]) +
                           logpdf(LogNormal(log(0.55), 0.7), θ[2]) +
                           logpdf(LogNormal(log(0.20), 0.7), θ[3])
        lap = mascot_mgp_laplace_fit(seir_m, t_10k, u0_10k, fix_10k, [:β, :σ, :γ],
                                     [0.80, 0.45, 0.25], prior_broad; include_sampling=true)
        @test all(isfinite, lap.init_vals) && all(>(0.0), lap.init_vals)
        @test isposdef(Symmetric(lap.laplace_cov)) && isposdef(Symmetric(lap.proposal_cov))
        @test 0.5 <= lap.init_vals[1] <= 1.3
        @test 0.15 <= lap.init_vals[2] <= 0.9
        @test 0.12 <= lap.init_vals[3] <= 0.45

        # 3b. Single-founder (I0=1) SEIR
        t_s1 = nothing
        for sd in 5001:5100
            cand = _sim_seir_mgp(; β=0.85, σ=0.40, γ=0.25, χ=0.015,
                                 S0=9999, E0=0, I0=1, R0=0, tf=26.0, rng=StableRNG(sd))
            if !isnothing(cand) && cand.n_roots == 1 && 35 <= cand.n_terminal <= 150
                t_s1 = cand
                break
            end
        end
        @test !isnothing(t_s1)
        u0_s1 = (S=9999.0, E=0.0, I=1.0, R=0.0)
        fix_s1 = (ω=0.0, ψ=0.0, χ=0.015, pop=10000.0)
        da_s1 = build_mascot_da_surrogate(seir_m, t_s1, u0_s1, fix_s1, [:β, :σ, :γ];
                                          include_sampling=true, n_grid=129)
        β_grid_s1 = [0.55, 0.75, 0.95, 1.15, 1.40]
        ll_s1 = [da_s1(log.([b, 0.40, 0.25])) for b in β_grid_s1]
        @test all(isfinite, ll_s1)
        @test 0.75 <= β_grid_s1[argmax(ll_s1)] <= 1.40
    end

    @testset "4. Exact Detailed Balance & Unbiased Posterior Parity (1D Exact LBDP)" begin
        lbdp_m = make_lbdp_model()
        # Small tractable LBDP tree with exact analytical posterior via quadrature
        t_tr = parse_mgp_newick(
            "((t1[&&PhyloPOMP type=sample]:0.8,t2[&&PhyloPOMP type=sample]:1.1):0.4,(t3[&&PhyloPOMP type=sample]:0.9,t4[&&PhyloPOMP type=sample]:1.2):0.3):0.2;",
            t0=0.0, time=1.8,
        )
        prior_λ = θ -> (0.15 <= θ[1] <= 7.0) ? logpdf(LogNormal(log(1.6), 0.5), θ[1]) : -Inf
        # Compute exact posterior mean & SD on dense log-λ grid
        x_grid = collect(range(log(0.15), log(7.0); length=401))
        dx = x_grid[2] - x_grid[1]
        lp_grid = [lbdp_exact(t_tr; λ=exp(x), μ=0.8, ψ=0.5, χ=0.2, n0=5)[1] + prior_λ([exp(x)]) + x for x in x_grid]
        w_grid = exp.(lp_grid .- maximum(lp_grid))
        w_grid ./= sum(w_grid)
        λ_grid = exp.(x_grid)
        ex_mean = sum(w_grid .* λ_grid)
        ex_sd = sqrt(sum(w_grid .* (λ_grid .- ex_mean).^2))
        ex_log_mean = sum(w_grid .* x_grid)
        ex_log_var = sum(w_grid .* (x_grid .- ex_log_mean).^2)

        # Deliberately miscalibrated surrogate (shifted μ=1.15 instead of 0.8) AND deliberately shifted
        # asymmetric Student-t proposal (mean shifted by +0.25 in log-space!) to stress-test exact
        # Christen & Fox Stage-1/Stage-2 detailed balance and Hastings-ratio cancellation!
        da_shifted = x -> lbdp_exact(t_tr; λ=exp(x[1]), μ=1.15, ψ=0.5, χ=0.2, n0=5)[1]
        da_mascot = build_mascot_da_surrogate(lbdp_m, t_tr, [5.0], (μ=0.8, ψ=0.5, χ=0.2), [:λ];
                                              include_sampling=true, n_grid=65)
        ind_mean_shifted = [ex_log_mean + 0.25]
        ind_cov_shifted = fill(1.6 * ex_log_var, 1, 1)

        configs = [
            ("Std_PMMH",           0.0,  nothing,    1.0, 0.0, nothing,          nothing),
            ("DA_RW_t10_rho0",     0.0,  da_shifted, 1.0, 0.0, nothing,          nothing),
            ("DA_RW_t08_rho0",     0.0,  da_shifted, 0.8, 0.0, nothing,          nothing),
            ("DA_RW_t10_rho95",    0.95, da_shifted, 1.0, 0.0, nothing,          nothing),
            ("DA_MASCOT_RW_rho0",  0.0,  da_mascot,  0.8, 0.0, nothing,          nothing),
            ("Indep_NoDA_t_shift", 0.0,  nothing,    1.0, 1.0, ind_mean_shifted, ind_cov_shifted),
            ("DA_MixT_t10_rho0",   0.0,  da_shifted, 1.0, 0.5, ind_mean_shifted, ind_cov_shifted),
            ("DA_IndepT_t08_rho0", 0.0,  da_shifted, 0.8, 1.0, ind_mean_shifted, ind_cov_shifted),
            ("DA_MixT_t08_rho95",  0.95, da_shifted, 0.8, 0.5, ind_mean_shifted, ind_cov_shifted),
        ]

        n_it = 1200
        n_bi = 200
        results_c = Vector{PMMHResult}(undef, length(configs))
        Threads.@threads for idx_c in eachindex(configs)
            (label, ρ_v, da_f, temp_v, p_ind, im, ic) = configs[idx_c]
            results_c[idx_c] = run_cpm_pmmh(
                lbdp_m, t_tr, [5.0], (μ=0.8, ψ=0.5, χ=0.2), [:λ], [ex_mean], prior_λ;
                n_iter=n_it, burnin=n_bi, Np=64, ρ=ρ_v, proposal_sd=0.35,
                mode=:exact_jump, n_cle_substeps=1, twist_strength=0.5,
                da_loglik=da_f, da_temper=temp_v,
                indep_prop_mean=im, indep_prop_cov=ic, indep_prop_df=5.0, indep_prop_prob=p_ind,
                rng=StableRNG(7100 + 37 * idx_c),
            )
        end
        for (idx_c, (label, ρ_v, da_f, temp_v, p_ind, im, ic)) in enumerate(configs)
            res = results_c[idx_c]
            post = res.chain[(n_bi + 1):n_it, 1]
            m_hat = mean(post)
            s_hat = std(post)
            @test all(isfinite, res.loglik_trace)
            @test res.n_stage1_accepts == res.da_stage2_evals
            @test isapprox(res.accept_rate, res.stage1_accept_rate * res.stage2_accept_rate; atol=1e-12)
            @test isapprox(res.pf_evals_saved, 1.0 - res.da_stage2_evals / n_it; atol=1e-12)
            if !isnothing(da_f)
                @test res.da_stage2_evals < n_it
                @test res.pf_evals_saved > 0.0
            else
                # Only out-of-prior-support proposals skip PF when da_loglik is nothing
                @test res.da_stage2_evals <= n_it
                @test res.da_stage2_evals >= n_it - 25
            end
            # Exact unbiased posterior parity check (mean within 0.30*SD, SD within 25%)
            @test isapprox(m_hat, ex_mean; atol=0.30 * ex_sd)
            @test isapprox(s_hat, ex_sd; rtol=0.25)
        end
    end

    @testset "5. Multi-dimensional SEIR DA-PMMH vs Standard PMMH Posterior Parity" begin
        seir_m = make_seir_model(; destruct_to_R=true)
        t_seir = _sim_seir_mgp(; β=0.85, σ=0.40, γ=0.25, χ=0.008, S0=9900, E0=40, I0=60, R0=0, tf=18.0, rng=StableRNG(3003))
        u0_s = (S=9900.0, E=40.0, I=60.0, R=0.0)
        fix_s = (ω=0.0, ψ=0.0, χ=0.008, pop=10000.0)
        prior_s = θ -> logpdf(LogNormal(log(0.70), 0.7), θ[1]) +
                       logpdf(LogNormal(log(0.55), 0.7), θ[2]) +
                       logpdf(LogNormal(log(0.20), 0.7), θ[3])
        da_s = build_mascot_da_surrogate(seir_m, t_seir, u0_s, fix_s, [:β, :σ, :γ]; include_sampling=true)

        res_std = run_cpm_pmmh(
            seir_m, t_seir, u0_s, fix_s, [:β, :σ, :γ], [0.85, 0.40, 0.25], prior_s;
            n_iter=600, burnin=150, Np=16, ρ=0.0, proposal_sd=[0.07, 0.10, 0.10],
            mode=:hybrid, dt_max=0.25, n_cle_substeps=0, twist_strength=0.0,
            rng=StableRNG(9101),
        )
        res_da = run_cpm_pmmh(
            seir_m, t_seir, u0_s, fix_s, [:β, :σ, :γ], [0.85, 0.40, 0.25], prior_s;
            n_iter=600, burnin=150, Np=16, ρ=0.0, proposal_sd=[0.07, 0.10, 0.10],
            mode=:hybrid, dt_max=0.25, n_cle_substeps=0, twist_strength=0.0,
            da_loglik=da_s, da_temper=0.85,
            rng=StableRNG(9102),
        )
        @test res_da.da_stage2_evals < 600
        @test res_da.pf_evals_saved > 0.15
        for j in 1:3
            m_std = mean(res_std.chain[151:600, j])
            s_std = std(res_std.chain[151:600, j])
            m_da = mean(res_da.chain[151:600, j])
            @test isapprox(m_da, m_std; atol=max(0.10, 1.5 * s_std))
        end
    end
end

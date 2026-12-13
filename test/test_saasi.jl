# ==============================================================================
# test_saasi.jl
# Unit & mathematical-oracle verification tests for SAASI / MTBD in Phylodynamics.jl
# ==============================================================================

using Test
using Phylodynamics
using ForwardDiff
using LinearAlgebra
using Statistics
using StableRNGs

@testset "SAASI / MTBD Ancestral State Inference" begin
    # Helper: construct a non-ultrametric 5-tip binary rooted PhyloTree
    # Topology: root(6) -> (7, 8); 7 -> (1, 9); 9 -> (2, 3); 8 -> (4, 5)
    edges = [
        6 7;
        6 8;
        7 1;
        7 9;
        9 2;
        9 3;
        8 4;
        8 5
    ]
    bl = [1.2, 0.9, 1.5, 0.7, 0.8, 1.1, 1.4, 2.0]
    labels = ["t1", "t2", "t3", "t4", "t5"]
    tip_states = [1, 2, 2, 1, 2]
    tr5 = PhyloTree(edges, bl, labels, tip_states)

    @testset "1. Exact match to Stadler (2010) single-type BDS log_ge" begin
        lam, mu, psi = 1.8, 0.4, 0.6
        ll_ge = bds_single_type_loglik(tr5, lam, mu, psi)
        Q1 = zeros(1, 1)
        tr1 = PhyloTree(edges, bl, labels, ones(Int, 5))
        ll_m1 = saasi_loglik(tr1, Q1, [lam], [mu], [psi]; root_prior = [1.0])
        @test isapprox(ll_m1, ll_ge; atol = 1e-8, rtol = 1e-8)

        # For m = 2 with identical (lambda, mu, psi) across states and uniform tip likelihoods
        # (equivalently summing over all 2^5 tip-state assignments, i.e., tip_state_lik = 1),
        # or verifying directly that summing saasi_loglik over all 2^5 tip assignments equals log_ge:
        Q2 = [-0.3 0.3; 0.5 -0.5]
        rp2 = [0.4, 0.6]
        total_lik = 0.0
        for mask in 0:31
            ts = [((mask >> (i - 1)) & 1) + 1 for i in 1:5]
            tr_m = PhyloTree(edges, bl, labels, ts)
            total_lik += exp(saasi_loglik(tr_m, Q2, [lam, lam], [mu, mu], [psi, psi]; root_prior = rp2))
        end
        @test isapprox(log(total_lik), ll_ge; atol = 1e-8, rtol = 1e-8)
    end

    @testset "2. Exact marginal ASR vs. brute-force enumeration over all m^(n-1) node assignments" begin
        # Fully asymmetric 2-state parameters
        Q = [-0.35 0.35; 0.18 -0.18]
        lam = [2.1, 1.3]
        mu  = [0.4, 0.6]
        psi = [0.15, 0.9]
        rp  = [0.35, 0.65]
        pars = SAASIParams(["S1", "S2"], lam, mu, psi; root_prior = rp)
        res = saasi(tr5, Q, pars; mode = :exact, compute_jumps = true)

        # Compute exact branch propagators directly and brute-force sum over all 2^4 = 16 internal state configs
        st = Phylodynamics._build_saasi_tree(tr5, 2)
        sol_E = Phylodynamics._solve_saasi_E(Q, lam, mu, psi, maximum(st.t_back))
        rscale = maximum(lam .+ mu .+ psi .- diag(Q))
        P_exact = Dict{Tuple{Int,Int},Matrix{Float64}}()
        for e in 1:size(edges, 1)
            p, c = edges[e, 1], edges[e, 2]
            Pm, ls, _ = Phylodynamics._saasi_branch_propagator(sol_E, Q, lam, mu, psi, st.t_back[c], st.t_back[p], rscale)
            P_exact[(p, c)] = Pm .* exp(ls)
        end

        marg = zeros(4, 2)  # internal nodes 6, 7, 8, 9
        Z_tot = 0.0
        for s6 in 1:2, s7 in 1:2, s8 in 1:2, s9 in 1:2
            st_node = Dict(1 => tip_states[1], 2 => tip_states[2], 3 => tip_states[3],
                           4 => tip_states[4], 5 => tip_states[5],
                           6 => s6, 7 => s7, 8 => s8, 9 => s9)
            w = rp[s6] * lam[s6] * lam[s7] * lam[s8] * lam[s9]
            for i in 1:5
                w *= psi[tip_states[i]]
            end
            for e in 1:size(edges, 1)
                p, c = edges[e, 1], edges[e, 2]
                w *= P_exact[(p, c)][st_node[p], st_node[c]]
            end
            Z_tot += w
            marg[1, s6] += w; marg[2, s7] += w; marg[3, s8] += w; marg[4, s9] += w
        end
        marg ./= Z_tot

        @test isapprox(res.loglik, log(Z_tot); atol = 1e-10)
        @test maximum(abs.(res.internal_probs .- marg)) < 1e-10
        @test maximum(abs.(res.root_probs .- marg[1, :])) < 1e-10

        # Also test 3-state (general m >= 3 matrix exponential path) vs brute force on 4-tip tree
        edges4 = [5 6; 5 7; 6 1; 6 2; 7 3; 7 4]
        bl4 = [0.8, 1.1, 0.9, 1.3, 0.7, 1.0]
        ts4 = [1, 2, 3, 1]
        tr4 = PhyloTree(edges4, bl4, ["a", "b", "c", "d"], ts4)
        Q3 = [-0.5 0.3 0.2; 0.15 -0.4 0.25; 0.4 0.1 -0.5]
        lam3 = [2.0, 1.4, 1.7]
        mu3  = [0.3, 0.5, 0.4]
        psi3 = [0.1, 0.8, 0.5]
        rp3  = [0.5, 0.3, 0.2]
        pars3 = SAASIParams(["A", "B", "C"], lam3, mu3, psi3; root_prior = rp3)
        res3 = saasi(tr4, Q3, pars3; mode = :exact, compute_jumps = true)

        st4 = Phylodynamics._build_saasi_tree(tr4, 3)
        sol_E3 = Phylodynamics._solve_saasi_E(Q3, lam3, mu3, psi3, maximum(st4.t_back))
        rscale3 = maximum(lam3 .+ mu3 .+ psi3 .- diag(Q3))
        P3 = Dict{Tuple{Int,Int},Matrix{Float64}}()
        for e in 1:size(edges4, 1)
            p, c = edges4[e, 1], edges4[e, 2]
            Pm, ls, _ = Phylodynamics._saasi_branch_propagator(sol_E3, Q3, lam3, mu3, psi3, st4.t_back[c], st4.t_back[p], rscale3)
            P3[(p, c)] = Pm .* exp(ls)
        end
        marg3 = zeros(3, 3)
        Z3 = 0.0
        for s5 in 1:3, s6 in 1:3, s7 in 1:3
            sn = Dict(1 => ts4[1], 2 => ts4[2], 3 => ts4[3], 4 => ts4[4], 5 => s5, 6 => s6, 7 => s7)
            w = rp3[s5] * lam3[s5] * lam3[s6] * lam3[s7] * prod(psi3[ts4[i]] for i in 1:4)
            for e in 1:size(edges4, 1)
                p, c = edges4[e, 1], edges4[e, 2]
                w *= P3[(p, c)][sn[p], sn[c]]
            end
            Z3 += w
            marg3[1, s5] += w; marg3[2, s6] += w; marg3[3, s7] += w
        end
        marg3 ./= Z3
        @test isapprox(res3.loglik, log(Z3); atol = 1e-9)
        @test maximum(abs.(res3.internal_probs .- marg3)) < 1e-9
    end

    @testset "3. Exact expected forward jumps vs. ForwardDiff jump-counting derivative" begin
        Q = [-0.35 0.35; 0.18 -0.18]
        lam = [2.1, 1.3]
        mu  = [0.4, 0.6]
        psi = [0.15, 0.9]
        rp  = [0.35, 0.65]
        pars = SAASIParams(["S1", "S2"], lam, mu, psi; root_prior = rp)
        res = saasi(tr5, Q, pars; mode = :exact, compute_jumps = true)

        # Exact mathematical identity: E[J_{a->b} | T] = d log L(alpha) / d alpha_{a,b} |_{alpha=1}
        # when multiplying ONLY off-diagonal Q[a,b] in M(t) (holding E(t) and diagonal exit rates fixed)!
        st = Phylodynamics._build_saasi_tree(tr5, 2)
        sol_E = Phylodynamics._solve_saasi_E(Q, lam, mu, psi, maximum(st.t_back))
        rscale = maximum(lam .+ mu .+ psi .- diag(Q))

        function ll_jump_tilt(alpha::AbstractVector{T}) where {T<:Real}
            # alpha = [alpha_12, alpha_21]; keep diagonal Q[i,i] and E(t) fixed!
            QT = [T(Q[1, 1])  alpha[1] * T(Q[1, 2]);
                  alpha[2] * T(Q[2, 1])  T(Q[2, 2])]
            lamT = T.(lam); muT = T.(mu); psiT = T.(psi)
            D_bot = [zeros(T, 2) for _ in 1:st.ntotal]
            ls = zero(T)
            for i in 1:st.ntips
                w = T.(st.tip_state_lik[i, :]) .* psiT
                s = sum(w)
                D_bot[i] = w ./ s
                ls += log(s)
            end
            for u in st.postorder_internal
                c1, c2 = st.children[u][1], st.children[u][2]
                tp = st.t_back[u]
                P1, ls1, _ = Phylodynamics._saasi_branch_propagator(sol_E, QT, lamT, muT, psiT, st.t_back[c1], tp, rscale)
                P2, ls2, _ = Phylodynamics._saasi_branch_propagator(sol_E, QT, lamT, muT, psiT, st.t_back[c2], tp, rscale)
                v = lamT .* (P1 * D_bot[c1]) .* (P2 * D_bot[c2])
                s = sum(v)
                D_bot[u] = v ./ s
                ls += ls1 + ls2 + log(s)
            end
            return ls + log(dot(T.(rp), D_bot[st.root]))
        end

        g_jumps = ForwardDiff.gradient(ll_jump_tilt, [1.0, 1.0])
        @test isapprox(res.expected_jumps[1, 2], g_jumps[1]; atol = 1e-6, rtol = 1e-6)
        @test isapprox(res.expected_jumps[2, 1], g_jumps[2]; atol = 1e-6, rtol = 1e-6)
        @test res.expected_jumps[1, 1] == 0.0 && res.expected_jumps[2, 2] == 0.0
    end

    @testset "4. ForwardDiff gradient of saasi_loglik vs. finite differences" begin
        f(x) = begin
            q12, q21, l1, l2, ps1, ps2 = exp.(x)
            Q = [-q12 q12; q21 -q21]
            saasi_loglik(tr5, Q, [l1, l2], [0.4, 0.5], [ps1, ps2]; root_prior = [0.5, 0.5])
        end
        x0 = log.([0.3, 0.2, 1.8, 1.4, 0.25, 0.7])
        g_ad = ForwardDiff.gradient(f, x0)
        eps_fd = 1e-6
        g_fd = [begin
            xp = copy(x0); xm = copy(x0)
            xp[i] += eps_fd; xm[i] -= eps_fd
            (f(xp) - f(xm)) / (2 * eps_fd)
        end for i in eachindex(x0)]
        @test maximum(abs.(g_ad .- g_fd)) < 1e-5
    end

    @testset "5. Sampling-awareness, estimators, DatedTree dispatch, and sensitivity test" begin
        Q_sym = [-0.25 0.25; 0.25 -0.25]
        # Equal sampling vs. heavily undersampled state 1 (psi1 << psi2)
        p_eq = SAASIParams(["S1", "S2"], [1.5, 1.5], [0.3, 0.3], [0.5, 0.5])
        p_un = SAASIParams(["S1", "S2"], [1.5, 1.5], [0.3, 0.3], [0.05, 0.5])
        r_eq = saasi(tr5, Q_sym, p_eq; sensitivity_test = true, n_sensitivity = 5)
        r_un = saasi(tr5, Q_sym, p_un)
        # Undersampling state 1 increases posterior probability of state 1 at internal nodes
        @test mean(r_un.internal_probs[:, 1]) > mean(r_eq.internal_probs[:, 1])
        @test isfinite(r_eq.sensitivity_diff)

        # :saasi_r compatibility mode runs cleanly and matches root_probs identically
        r_compat = saasi(tr5, Q_sym, p_un; mode = :saasi_r)
        @test isapprox(r_compat.root_probs, r_un.root_probs; atol = 1e-10)

        # DatedTree dispatch (DatedTree re-indexes internal nodes via collapse_singletons)
        bdt = DatedTree(tr5; demes = ["S1", "S2"])
        r_bdt = saasi(bdt, Q_sym, p_un)
        @test isapprox(r_bdt.loglik, r_un.loglik; atol = 1e-10)
        @test isapprox(r_bdt.root_probs, r_un.root_probs; atol = 1e-10)
        @test isapprox(sort(r_bdt.internal_probs[:, 1]), sort(r_un.internal_probs[:, 1]); atol = 1e-10)
        @test isapprox(r_bdt.expected_jumps, r_un.expected_jumps; atol = 1e-10)

        # Parameter estimators
        Q_er = estimate_transition_rates(tr5; model = :ER)
        @test size(Q_er) == (2, 2) && abs(Q_er[1, 2] - Q_er[2, 1]) < 1e-10
        Q_ard = estimate_transition_rates(tr5; model = :ARD)
        @test size(Q_ard) == (2, 2) && all(abs.(sum(Q_ard; dims = 2)) .< 1e-10)
        st5 = Phylodynamics._build_saasi_tree(tr5, 2)
        @test Phylodynamics._ctmc_loglik(st5, Q_ard, [0.5, 0.5]) >= Phylodynamics._ctmc_loglik(st5, Q_er, [0.5, 0.5]) - 1e-8

        bds_est = estimate_bds_parameters(tr5; mu = 0.2, r0_min = 1.05, r0_max = 5.0, psi_max = 5.0, n_starts = 10)
        @test bds_est.lambda > 0 && bds_est.psi > 0 && isfinite(bds_est.loglik)

        fit = fit_saasi_ml(tr5, p_un; model = :ARD, maxiters = 60)
        @test fit.loglik >= r_un.loglik - 1e-4
        @test size(fit.Q) == (2, 2)

        # Equal-parameter MTBD collapses to exact CTMC ACE to machine precision (< 1e-14)
        p_same = SAASIParams(["S1", "S2"], [1.5, 1.5], [0.3, 0.3], [0.5, 0.5]; root_prior = [0.5, 0.5])
        r_same = saasi(tr5, Q_sym, p_same; mode = :exact, reltol = 1e-13, abstol = 1e-15)
        st5 = Phylodynamics._build_saasi_tree(tr5, 2)
        P_c(dt) = exp(Q_sym .* dt)
        L_c = [zeros(2) for _ in 1:9]
        for i in 1:5; L_c[i][tr5.tip_state[i]] = 1.0; end
        for u in st5.postorder_internal
            c1, c2 = st5.children[u][1], st5.children[u][2]
            L_c[u] = (P_c(st5.t_back[u] - st5.t_back[c1]) * L_c[c1]) .* (P_c(st5.t_back[u] - st5.t_back[c2]) * L_c[c2])
        end
        U_c = [zeros(2) for _ in 1:9]; U_c[6] = [0.5, 0.5]
        for u in st5.preorder_internal
            c1, c2 = st5.children[u][1], st5.children[u][2]
            for (c, sib) in ((c1, c2), (c2, c1))
                V = U_c[u] .* (P_c(st5.t_back[u] - st5.t_back[sib]) * L_c[sib])
                U_c[c] = P_c(st5.t_back[u] - st5.t_back[c])' * V
            end
        end
        ace_probs = reduce(vcat, [(U_c[u] .* L_c[u] ./ sum(U_c[u] .* L_c[u]))' for u in 6:9])
        @test maximum(abs.(r_same.internal_probs .- ace_probs)) < 1e-14

        # sim_bds_tree produces valid binary sampled trees with ground-truth internal states
        sim = sim_bds_tree(p_un, Q_sym; x0 = 1, max_taxa = 40, max_t = 8.0, min_tips = 12, rng = StableRNG(7))
        @test ntips(sim.tree) >= 12
        @test length(sim.internal_states) == sim.tree.nnode
        r_sim = saasi(sim.tree, Q_sym, p_un)
        @test size(r_sim.internal_probs) == (sim.tree.nnode, 2)
    end

    @testset "6. Extreme stiffness stress test (dt * rate ~ 5,000; adaptive boundary-layer Magnus)" begin
        # Long 50-year branches with huge birth/death/sampling rates (dt * rate ~ 5,000!)
        # A fixed K <= 64 uniform grid would fail here; adaptive boundary-layer subdivision stays exact.
        bl_stiff = [20.0, 15.0, 25.0, 10.0, 12.0, 18.0, 22.0, 35.0]
        tr_stiff_1 = PhyloTree(edges, bl_stiff, labels, ones(Int, 5))
        lam_s, mu_s, psi_s = 50.0, 10.0, 40.0  # rate_scale = 100 -> max dt * rate = 3,500
        ll_ge_stiff = bds_single_type_loglik(tr_stiff_1, lam_s, mu_s, psi_s; include_root_q = true)
        ll_mtbd_stiff = saasi_loglik(tr_stiff_1, zeros(1, 1), [lam_s], [mu_s], [psi_s]; root_prior = [1.0])
        @test isapprox(ll_mtbd_stiff, ll_ge_stiff; atol = 1e-7, rtol = 1e-9)

        # Asymmetric 2-state ultra-stiff tree: verify marginal ASR & exact expected jumps vs ForwardDiff
        tr_stiff_2 = PhyloTree(edges, bl_stiff, labels, tip_states)
        Q_s = [-0.8 0.8; 0.3 -0.3]
        lam_2 = [50.0, 25.0]
        mu_2  = [10.0, 8.0]
        psi_2 = [2.0, 40.0]
        rp_2  = [0.4, 0.6]
        p_s2 = SAASIParams(["S1", "S2"], lam_2, mu_2, psi_2; root_prior = rp_2)
        res_s2 = saasi(tr_stiff_2, Q_s, p_s2; mode = :exact, compute_jumps = true)
        @test isfinite(res_s2.loglik)
        @test all(isfinite, res_s2.internal_probs)
        @test all(x -> abs(x - 1.0) < 1e-12, sum(res_s2.internal_probs; dims = 2))

        # Verify expected jumps on ultra-stiff tree against global ForwardDiff jump-tilting derivative
        st_s = Phylodynamics._build_saasi_tree(tr_stiff_2, 2)
        sol_Es = Phylodynamics._solve_saasi_E(Q_s, lam_2, mu_2, psi_2, maximum(st_s.t_back))
        rs_s = maximum(lam_2 .+ mu_2 .+ psi_2)
        function ll_tilt_stiff(alpha::AbstractVector{T}) where {T<:Real}
            QT = [T(Q_s[1, 1])  alpha[1] * T(Q_s[1, 2]);
                  alpha[2] * T(Q_s[2, 1])  T(Q_s[2, 2])]
            lT = T.(lam_2); mT = T.(mu_2); pT = T.(psi_2)
            Db = [zeros(T, 2) for _ in 1:st_s.ntotal]
            ls = zero(T)
            for i in 1:st_s.ntips
                w = T.(st_s.tip_state_lik[i, :]) .* pT; s = sum(w)
                Db[i] = w ./ s; ls += log(s)
            end
            for u in st_s.postorder_internal
                c1, c2 = st_s.children[u][1], st_s.children[u][2]
                P1, ls1, _ = Phylodynamics._saasi_branch_propagator(sol_Es, QT, lT, mT, pT, st_s.t_back[c1], st_s.t_back[u], rs_s)
                P2, ls2, _ = Phylodynamics._saasi_branch_propagator(sol_Es, QT, lT, mT, pT, st_s.t_back[c2], st_s.t_back[u], rs_s)
                v = lT .* (P1 * Db[c1]) .* (P2 * Db[c2]); s = sum(v)
                Db[u] = v ./ s; ls += ls1 + ls2 + log(s)
            end
            return ls + log(dot(T.(rp_2), Db[st_s.root]))
        end
        g_s = ForwardDiff.gradient(ll_tilt_stiff, [1.0, 1.0])
        @test isapprox(res_s2.expected_jumps[1, 2], g_s[1]; atol = 1e-10, rtol = 1e-10)
        @test isapprox(res_s2.expected_jumps[2, 1], g_s[2]; atol = 1e-10, rtol = 1e-10)
    end
end

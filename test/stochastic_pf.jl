using Distributions: LogNormal, Poisson, logpdf
using Statistics: mean, std, cor
using LinearAlgebra: exp

function _spf_logmeanexp_se(lls::AbstractVector{Float64})
    fin = filter(isfinite, lls)
    isempty(fin) && return (-Inf, Inf)
    m = maximum(fin)
    ws = exp.(fin .- m)
    mw = mean(ws)
    return (m + log(mw), (std(ws) / sqrt(length(ws))) / mw)
end

function _spf_ratio_stats(lls::AbstractVector{Float64}, ll_ref::Float64)
    fin = filter(isfinite, lls)
    isempty(fin) && return (lme=-Inf, mean_ratio=0.0, se_ratio=Inf)
    rats = exp.(fin .- ll_ref)
    mr = mean(rats)
    ser = length(rats) > 1 ? std(rats) / sqrt(length(rats)) : 0.0
    return (lme=ll_ref + log(mr), mean_ratio=mr, se_ratio=ser)
end

# Exact small-N branching SEIR matrix-exponential oracle (N=6, 2 tips, 1 branch, ell=2, m=2)
function _spf_exact_seir_branching_oracle()
    β, σ, γ, ψ, χ = 2.5, 1.2, 0.8, 0.0, 0.5
    S0, E0, I0, R0 = 4, 1, 1, 0
    pop = 6.0; Ntot = 6
    t_br, t_s1, t_s2 = 0.4, 0.9, 1.2

    function build_states_k(k::Int)
        states = NTuple{4 + k, Int}[]
        for S in 0:Ntot, E in 0:(Ntot-S), I in 0:(Ntot-S-E), R in 0:(Ntot-S-E-I)
            if k == 1
                for c1 in 1:2
                    ℓE = (c1 == 1 ? 1 : 0); ℓI = (c1 == 2 ? 1 : 0)
                    (E >= ℓE && I >= ℓI) && push!(states, (S, E, I, R, c1))
                end
            else
                for c1 in 1:2, c2 in 1:2
                    ℓE = (c1 == 1 ? 1 : 0) + (c2 == 1 ? 1 : 0)
                    ℓI = (c1 == 2 ? 1 : 0) + (c2 == 2 ? 1 : 0)
                    (E >= ℓE && I >= ℓI) && push!(states, (S, E, I, R, c1, c2))
                end
            end
        end
        return states, Dict(st => i for (i, st) in enumerate(states))
    end

    function build_gen(states, idx, k::Int)
        n = length(states)
        M = zeros(Float64, n, n)
        for (i, st) in enumerate(states)
            S, E, I, R = st[1], st[2], st[3], st[4]
            cols = st[5:end]
            ℓE = count(==(1), cols); ℓI = count(==(2), cols)
            r_tr = β * S * I / pop; r_pr = σ * E; r_rec = γ * I; r_sp = (ψ + χ) * I
            M[i, i] -= (r_tr + r_pr + r_rec + r_sp)
            if r_tr > 0.0 && S >= 1
                Sn, En = S - 1, E + 1
                if En >= ℓE
                    j = get(idx, (Sn, En, I, R, cols...), 0)
                    j > 0 && (M[j, i] += r_tr * (En - ℓE) / En)
                end
                for m_l in 1:k
                    if cols[m_l] == 2
                        nc = ntuple(a -> a == m_l ? 1 : cols[a], k)
                        if En >= ℓE + 1 && I >= ℓI - 1
                            j = get(idx, (Sn, En, I, R, nc...), 0)
                            j > 0 && (M[j, i] += r_tr * (1.0 / En) * ((I - (ℓI - 1)) / I))
                        end
                    end
                end
            end
            if r_pr > 0.0 && E >= 1
                En, In = E - 1, I + 1
                if En >= ℓE && In >= ℓI
                    j = get(idx, (S, En, In, R, cols...), 0)
                    j > 0 && (M[j, i] += r_pr * (In - ℓI) / In)
                end
                for m_l in 1:k
                    if cols[m_l] == 1
                        nc = ntuple(a -> a == m_l ? 2 : cols[a], k)
                        if En >= ℓE - 1 && In >= ℓI + 1
                            j = get(idx, (S, En, In, R, nc...), 0)
                            j > 0 && (M[j, i] += r_pr / In)
                        end
                    end
                end
            end
            if r_rec > 0.0 && I > ℓI
                j = get(idx, (S, E, I - 1, R + 1, cols...), 0)
                j > 0 && (M[j, i] += r_rec)
            end
        end
        return M
    end

    st1, idx1 = build_states_k(1); st2, idx2 = build_states_k(2)
    M1 = build_gen(st1, idx1, 1); M2 = build_gen(st2, idx2, 2)
    v1 = zeros(Float64, length(st1))
    for c1 in 1:2; haskey(idx1, (S0, E0, I0, R0, c1)) && (v1[idx1[(S0, E0, I0, R0, c1)]] = 1.0); end
    v1 = exp(M1 * t_br) * v1
    v2 = zeros(Float64, length(st2))
    for (i, st) in enumerate(st1)
        val = v1[i]; val == 0.0 && continue
        S, E, I, R, cp = st
        if cp == 2 && S >= 1 && I >= 1
            rate = β * S * I / pop; Sn, En = S - 1, E + 1
            for (c1, c2) in ((1, 2), (2, 1))
                haskey(idx2, (Sn, En, I, R, c1, c2)) && (v2[idx2[(Sn, En, I, R, c1, c2)]] += val * rate / (En * I))
            end
        end
    end
    v2 = exp(M2 * (t_s1 - t_br)) * v2
    v1b = zeros(Float64, length(st1))
    for (i, st) in enumerate(st2)
        val = v2[i]; val == 0.0 && continue
        S, E, I, R, c1, c2 = st
        if c1 == 2 && I >= 1 && (I - 1 >= (c2 == 2 ? 1 : 0))
            haskey(idx1, (S, E, I - 1, R, c2)) && (v1b[idx1[(S, E, I - 1, R, c2)]] += val * χ * I)
        end
    end
    v1b = exp(M1 * (t_s2 - t_s1)) * v1b
    tot = sum(v1b[i] * χ * st[3] for (i, st) in enumerate(st1) if st[5] == 2 && st[3] >= 1)
    return log(tot)
end

@testset "8. Forward-in-Time Stochastic Epidemic RB-PF, Hybrid CLE & CPM-PMMH" begin

    @testset "8a. MGPTree Parser, Multi-Root Forest, ReMASTERStepper Interop & Exact LBDP Oracle" begin
        t_simple = parse_mgp_newick("([&&PhyloPOMP type=sample]:2.0);", t0=0.0, time=2.0)
        @test t_simple.n_roots == 1
        @test t_simple.n_branches == 0
        @test t_simple.n_inline == 0
        @test t_simple.n_terminal == 1
        ll_s, _ = lbdp_exact(t_simple; λ=0.0, μ=0.0, ψ=0.0, χ=0.5, n0=10)
        @test isapprox(ll_s, log(10 * 0.5) - 10 * 0.5 * 2.0; atol=1e-12)

        # Multi-root PhyloTree forest preservation
        pt_forest = PhyloTree([1 2; 1 3; 4 5; 4 6], [0.8, 1.0, 0.6, 0.8], ["t2", "t3", "t5", "t6"], [1, 1, 1, 1];
                              node_time=[0.2, 1.0, 1.2, 0.3, 0.9, 1.1], nnode=2)
        mt_forest = mgp_tree(pt_forest; t0=0.0, tf=1.2)
        @test mt_forest.n_roots == 2
        @test mt_forest.n_branches == 2
        @test mt_forest.n_terminal == 4

        # Zero-length branch collapsing preserves binary branching
        t_zlb = parse_mgp_newick("(((:0.5,:0.5):0.0,:0.5):0.5);", t0=0.0, time=1.0)
        @test all(ev -> ev.type != MGP_BRANCH || length(ev.chillins) == 2, t_zlb.events)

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

    @testset "8b. Catalyst Compilation, Zero-Alloc RK4 Riccati Guide & Bounds Assertions" begin
        m_lbdp = make_lbdp_model()
        m_sir = make_sir_model()
        m_seir = make_seir_model()
        @test m_lbdp.n_demes == 1 && m_lbdp.n_species == 1
        @test m_sir.n_demes == 1 && m_sir.n_species == 3
        @test m_seir.n_demes == 2 && m_seir.n_species == 4

        λ, μ, ψ, χ = 2.0, 1.0, 1.0, 0.1
        pv = pack_params(m_lbdp, (λ=λ, μ=μ, ψ=ψ, χ=χ))
        u0_lb = [10.0]
        dg = DoobGuide(m_lbdp, 0.0, 5.0; n_grid=65)
        build_doob_guide!(dg, m_lbdp, u0_lb, pv, 0.0, 5.0)
        @test (@allocated build_doob_guide!(dg, m_lbdp, u0_lb, pv, 0.0, 5.0)) == 0

        a = λ - μ + ψ + χ; b = λ - μ - ψ - χ; d = sqrt(b * b + 4.0 * λ * (ψ + χ))
        G_exact(t) = (ω = 0.5 * d * (t - 5.0); (d * cosh(ω) + a * sinh(ω)) / (d * cosh(ω) + b * sinh(ω)))
        @test all(j -> isapprox(dg.g_vals[1, j], G_exact(dg.t_grid[j]); atol=1e-5), eachindex(dg.t_grid))

        # Dimension assertions on workspace and noise
        t_s = parse_mgp_newick("([&&PhyloPOMP type=sample]:2.0);", t0=0.0, time=2.0)
        ws_sm = RBParticleFilterWorkspace(m_lbdp, t_s, 8)
        @test_throws DimensionMismatch run_rb_pf(m_lbdp, t_s, u0_lb, pv; Np=16, workspace=ws_sm)
        nz_sm = PFNoise(8, length(t_s.events), length(m_lbdp.reactions), 2)
        @test_throws DimensionMismatch run_rb_pf(m_lbdp, t_s, u0_lb, pv; Np=16, mode=:cle, noise=nz_sm)
    end

    @testset "8c. Exact SEIR Oracles (Issue #8 ℓ≤1 & Branching ℓ=2, m=2), Multi-Channel & LBDP" begin
        t_exact = parse_mgp_newick("(([&&PhyloPOMP type=sample]:0.9)[&&PhyloPOMP type=sample]:0.6);", t0=0.0, time=1.8)
        seir_m = make_seir_model()
        par_ex = (β=4.0, σ=0.7, γ=0.5, ω=0.2, ψ=0.4, χ=0.0, pop=6.0)
        u0_ex = (S=4.0, E=0.0, I=1.0, R=1.0)
        ws_ex = RBParticleFilterWorkspace(seir_m, t_exact, 400)
        rng = StableRNG(8002)

        st0 = _spf_ratio_stats([run_rb_pf(seir_m, t_exact, u0_ex, par_ex; Np=400, mode=:exact_jump, twist_strength=0.0, workspace=ws_ex, rng=rng).loglik for _ in 1:32], -3.1014)
        @test isapprox(st0.mean_ratio, 1.0; atol=max(0.05, 3.5 * st0.se_ratio))

        st1 = _spf_ratio_stats([run_rb_pf(seir_m, t_exact, u0_ex, par_ex; Np=400, mode=:exact_jump, twist_strength=1.0, workspace=ws_ex, rng=rng).loglik for _ in 1:32], -3.1014)
        @test isapprox(st1.mean_ratio, 1.0; atol=max(0.05, 3.5 * st1.se_ratio))

        # Exact branching SEIR oracle (N=6, ell=2, m=2)
        ll_ex_br = _spf_exact_seir_branching_oracle()
        t_br = parse_mgp_newick("([&&PhyloPOMP type=sample]:0.5,[&&PhyloPOMP type=sample]:0.8)[&&PhyloPOMP type=node]:0.4;"; t0=0.0, time=1.2)
        u0_br = (S=4.0, E=1.0, I=1.0, R=0.0)
        par_br = (β=2.5, σ=1.2, γ=0.8, ω=0.0, pop=6.0, ψ=0.0, χ=0.5)
        st_u = _spf_ratio_stats([run_rb_pf(seir_m, t_br, u0_br, par_br; Np=512, mode=:exact_jump, twist_strength=0.0, rng=StableRNG(8100+r)).loglik for r in 1:32], ll_ex_br)
        st_t = _spf_ratio_stats([run_rb_pf(seir_m, t_br, u0_br, par_br; Np=512, mode=:exact_jump, twist_strength=1.0, rng=StableRNG(8200+r)).loglik for r in 1:32], ll_ex_br)
        @test isapprox(st_u.lme, st_t.lme; atol=0.04)
        @test abs(st_u.lme - ll_ex_br) < 0.12

        # Strictly exact discrete-lineage mode (King-Lin-Ionides, zero Boyen-Koller bias)
        @test_throws ArgumentError run_rb_pf(seir_m, t_br, u0_br, par_br; Np=32, mode=:hybrid, lineage_mode=:discrete)
        @test_throws ArgumentError run_rb_pf(seir_m, t_br, u0_br, par_br; Np=32, mode=:exact_jump, lineage_mode=:invalid)
        # Verify Boyen-Koller low-compartment binding jump diagnostic & warning trigger on stiff-sigma SEIR
        res_bk_warn = @test_logs (:warn, r"Boyen–Koller") run_rb_pf(
            seir_m, t_br, u0_br, (β=2.5, σ=25.0, γ=0.8, ω=0.0, pop=6.0, ψ=0.0, χ=0.5);
            Np=64, mode=:exact_jump, lineage_mode=:marginal, rng=StableRNG(8249)
        )
        @test res_bk_warn.diagnostics.n_bk_binding_jumps > 0
        st_disc_u = _spf_ratio_stats([run_rb_pf(seir_m, t_br, u0_br, par_br; Np=1024, mode=:exact_jump, lineage_mode=:discrete, twist_strength=0.0, rng=StableRNG(8250+r)).loglik for r in 1:48], ll_ex_br)
        st_disc_t = _spf_ratio_stats([run_rb_pf(seir_m, t_br, u0_br, par_br; Np=1024, mode=:exact_jump, lineage_mode=:discrete, twist_strength=1.0, rng=StableRNG(8300+r)).loglik for r in 1:48], ll_ex_br)
        @test isapprox(st_disc_u.mean_ratio, 1.0; atol=max(0.04, 3.5 * st_disc_u.se_ratio))
        @test isapprox(st_disc_t.mean_ratio, 1.0; atol=max(0.04, 3.5 * st_disc_t.se_ratio))

        # Multi-transmission-channel MGP_BRANCH
        rn_2ch = @reaction_network TwoStagePFTest begin
            β1 / pop, S + I1 --> 2I1
            β2 / pop, S + I2 --> I1 + I2
            γ1, I1 --> I2
            γ2, I2 --> R
        end
        m_2ch = compile_catalyst_model(rn_2ch, [:I1, :I2]; ψ_params=Dict(:I1 => :ψ, :I2 => :ψ), χ_params=Dict(:I1 => :χ, :I2 => :χ), pop_param=:pop)
        @test count(rx -> rx.role == ROLE_TRANSMISSION, m_2ch.reactions) == 2
        # Multi-channel branching exact matrix-exponential oracle (N=6, 2 active transmission channels)
        t_2ch_or = parse_mgp_newick("([&&PhyloPOMP type=sample]:0.005,[&&PhyloPOMP type=sample]:0.5)[&&PhyloPOMP type=node]:0.4;", t0=0.0, time=0.9)
        u0_or = (S=4.0, I1=1.0, I2=1.0, R=0.0)
        p_or = (β1=1.8, β2=2.4, γ1=0.6, γ2=0.5, pop=6.0, ψ=0.0, χ=0.3)
        st1 = [(S, I1, I2, c1) for S in 0:6 for I1 in 0:(6-S) for I2 in 0:(6-S-I1)
               for c1 in 1:2 if ((c1 == 1) <= I1 && (c1 == 2) <= I2)]
        idx1 = Dict(s => i for (i, s) in enumerate(st1)); n1 = length(st1)
        st2 = [(S, I1, I2, c1, c2) for S in 0:6 for I1 in 0:(6-S) for I2 in 0:(6-S-I1)
               for c1 in 1:2 for c2 in 1:2 if ((c1==1)+(c2==1) <= I1) && ((c1==2)+(c2==2) <= I2)]
        idx2 = Dict(s => i for (i, s) in enumerate(st2)); n2 = length(st2)
        function _gen2ch(sts, idx, k)
            nn = length(sts); M = zeros(Float64, nn, nn)
            for (i, st) in enumerate(sts)
                S, I1, I2 = st[1], st[2], st[3]; cols = st[4:end]
                ℓ1 = count(==(1), cols); ℓ2 = count(==(2), cols)
                r1 = p_or.β1 * S * I1 / p_or.pop; r2 = p_or.β2 * S * I2 / p_or.pop
                rm = p_or.γ1 * I1; rr = p_or.γ2 * I2; rs = p_or.χ * (I1 + I2)
                M[i, i] -= (r1 + r2 + rm + rr + rs)
                if r1 > 0.0 && S >= 1 && I1 >= 1 && (I1 + 1 >= ℓ1) && (I1 + 1 >= 2)
                    I1n = I1 + 1; w = 1.0 - (ℓ1 * (ℓ1 - 1.0)) / (I1n * (I1n - 1.0))
                    j = get(idx, (S - 1, I1n, I2, cols...), 0); j > 0 && w > 0.0 && (M[j, i] += r1 * w)
                end
                if r2 > 0.0 && S >= 1 && I2 >= 1
                    I1n = I1 + 1
                    if I1n >= ℓ1; j = get(idx, (S - 1, I1n, I2, cols...), 0); j > 0 && (M[j, i] += r2 * (I1n - ℓ1) / I1n); end
                    for ml in 1:k
                        if cols[ml] == 2
                            nc = ntuple(a -> a == ml ? 1 : cols[a], k)
                            if I1n >= ℓ1 + 1 && I2 >= ℓ2 - 1
                                j = get(idx, (S - 1, I1n, I2, nc...), 0)
                                j > 0 && (M[j, i] += r2 * (1.0 / I1n) * ((I2 - (ℓ2 - 1)) / I2))
                            end
                        end
                    end
                end
                if rm > 0.0 && I1 >= 1
                    I1n, I2n = I1 - 1, I2 + 1
                    if I1n >= ℓ1 && I2n >= ℓ2; j = get(idx, (S, I1n, I2n, cols...), 0); j > 0 && (M[j, i] += rm * (I2n - ℓ2) / I2n); end
                    for ml in 1:k
                        if cols[ml] == 1
                            nc = ntuple(a -> a == ml ? 2 : cols[a], k)
                            if I1n >= ℓ1 - 1 && I2n >= ℓ2 + 1
                                j = get(idx, (S, I1n, I2n, nc...), 0); j > 0 && (M[j, i] += rm / I2n)
                            end
                        end
                    end
                end
                if rr > 0.0 && I2 > ℓ2
                    j = get(idx, (S, I1, I2 - 1, cols...), 0); j > 0 && (M[j, i] += rr)
                end
            end
            return M
        end
        M1 = _gen2ch(st1, idx1, 1); M2 = _gen2ch(st2, idx2, 2)
        v0 = zeros(Float64, n1); v0[idx1[(4, 1, 1, 1)]] = 1.0; v0[idx1[(4, 1, 1, 2)]] = 1.0
        v_br_pre = exp(M1 .* 0.4) * v0
        v_br_post = zeros(Float64, n2)
        for (j, (S, I1, I2, c1)) in enumerate(st1)
            pj = v_br_pre[j]; (pj == 0.0 || S < 1) && continue
            if c1 == 1 && I1 >= 1
                r1 = p_or.β1 * S * I1 / p_or.pop; I1n = I1 + 1
                k = get(idx2, (S - 1, I1n, I2, 1, 1), 0); k > 0 && (v_br_post[k] += pj * r1 * (2.0 / (I1n * (I1n - 1.0))))
            elseif c1 == 2 && I2 >= 1
                r2 = p_or.β2 * S * I2 / p_or.pop; I1n = I1 + 1; w2 = r2 / (I1n * I2)
                for (ca, cb) in ((1, 2), (2, 1))
                    k = get(idx2, (S - 1, I1n, I2, ca, cb), 0); k > 0 && (v_br_post[k] += pj * w2)
                end
            end
        end
        v_s1_pre = exp(M2 .* 0.005) * v_br_post
        v_s1_post = zeros(Float64, n1)
        for (j, (S, I1, I2, c1, c2)) in enumerate(st2)
            pj = v_s1_pre[j]; pj == 0.0 && continue
            if c1 == 1 && I1 >= 1 && (I1 - 1 >= (c2 == 1 ? 1 : 0))
                k = get(idx1, (S, I1 - 1, I2, c2), 0); k > 0 && (v_s1_post[k] += pj * p_or.χ * I1)
            elseif c1 == 2 && I2 >= 1 && (I2 - 1 >= (c2 == 2 ? 1 : 0))
                k = get(idx1, (S, I1, I2 - 1, c2), 0); k > 0 && (v_s1_post[k] += pj * p_or.χ * I2)
            end
        end
        v_s2 = exp(M1 .* 0.495) * v_s1_post
        ll_2ch_exact = log(sum(v_s2[j] * p_or.χ * (st1[j][4] == 1 ? st1[j][2] : st1[j][3]) for j in 1:n1))
        st_2ch = _spf_ratio_stats([run_rb_pf(m_2ch, t_2ch_or, u0_or, p_or; Np=512, mode=:exact_jump, twist_strength=0.0, rng=StableRNG(8350+r)).loglik for r in 1:24], ll_2ch_exact)
        @test isapprox(st_2ch.mean_ratio, 1.0; atol=max(0.05, 3.5 * st_2ch.se_ratio))
        st_2ch_disc = _spf_ratio_stats([run_rb_pf(m_2ch, t_2ch_or, u0_or, p_or; Np=512, mode=:exact_jump, lineage_mode=:discrete, twist_strength=0.0, rng=StableRNG(8400+r)).loglik for r in 1:32], ll_2ch_exact)
        @test isapprox(st_2ch_disc.mean_ratio, 1.0; atol=max(0.05, 3.5 * st_2ch_disc.se_ratio))

        # Numeric rate-coefficient parsing check (`2*β/pop` and `0.5*γ`)
        rn_coef = @reaction_network CoefPkgTest begin
            2 * β / pop, S + I --> 2I
            0.5 * γ, I --> R
        end
        m_coef = compile_catalyst_model(rn_coef, [:I]; ψ_params=Dict(:I => :ψ), χ_params=Dict(:I => :χ), pop_param=:pop)
        @test isapprox(m_coef.reactions[1].rate_scale, 2.0; atol=1e-12)
        @test isapprox(m_coef.reactions[2].rate_scale, 0.5; atol=1e-12)

        # Brute-force verification of Poisson-binomial removal capacity conditioning `_rb_condition_le_cap!`
        q_test = [0.25 0.60 0.80 0.35; 0.75 0.40 0.20 0.65]
        cap = 2
        Z_bf = 0.0
        marg_bf = zeros(4)
        for mask in 0:15
            cnt = count_ones(mask)
            cnt <= cap || continue
            pr = 1.0
            for j in 1:4
                in1 = ((mask >> (j - 1)) & 1) == 1
                pr *= in1 ? q_test[1, j] : (1.0 - q_test[1, j])
            end
            Z_bf += pr
            for j in 1:4
                if ((mask >> (j - 1)) & 1) == 1
                    marg_bf[j] += pr
                end
            end
        end
        marg_bf ./= Z_bf
        q_mut = copy(q_test)
        dp_buf = zeros(6); tmp_buf = zeros(6); ldp_buf = zeros(6)
        p_dp = Phylodynamics._rb_condition_le_cap!(q_mut, 1, [1, 2, 3, 4], cap, 2, dp_buf, tmp_buf, ldp_buf)
        @test isapprox(exp(p_dp), Z_bf; atol=1e-12)
        @test isapprox(q_mut[1, :], marg_bf; atol=1e-12)
        @test isapprox(q_mut[2, :], 1.0 .- marg_bf; atol=1e-12)

        # Hilbert 2D spatial locality & bijectivity property test
        h_vals = [Phylodynamics._hilbert_index_2d(x, y) for x in 0:15 for y in 0:15]
        @test length(unique(h_vals)) == 256
        adj_diffs = [abs(Int(Phylodynamics._hilbert_index_2d(x, y)) - Int(Phylodynamics._hilbert_index_2d(x + 1, y))) for x in 0:14 for y in 0:15]
        append!(adj_diffs, [abs(Int(Phylodynamics._hilbert_index_2d(x, y)) - Int(Phylodynamics._hilbert_index_2d(x, y + 1))) for x in 0:15 for y in 0:14])
        rng_h = StableRNG(8381)
        rand_diffs = [abs(Int(Phylodynamics._hilbert_index_2d(rand(rng_h, 0:15), rand(rng_h, 0:15))) -
                          Int(Phylodynamics._hilbert_index_2d(rand(rng_h, 0:15), rand(rng_h, 0:15)))) for _ in 1:500]
        @test mean(adj_diffs) < 0.25 * mean(rand_diffs)

        # Destructive sampling feasibility guard (B2-2) + hybrid re-entry guard (B2-3) + fixed resample_events
        t_dest2 = parse_mgp_newick("([&&PhyloPOMP type=sample]:0.5,[&&PhyloPOMP type=sample]:0.8)[&&PhyloPOMP type=node]:0.3;", t0=0.0, time=1.1)
        ll_dest2 = run_rb_pf(m_2ch, t_dest2, (S=50.0, I1=2.0, I2=8.0, R=0.0),
                             (β1=1.2, β2=1.2, γ1=0.3, γ2=0.3, pop=60.0, ψ=0.0, χ=0.4);
                             Np=128, mode=:exact_jump, twist_strength=0.0, rng=StableRNG(8382))
        @test isfinite(ll_dest2.loglik) && ll_dest2.survival_rate > 0.0

        seir_m_re = make_seir_model(; destruct_to_R=true)
        t_re = parse_mgp_newick("(([&&PhyloPOMP type=sample]:0.8,[&&PhyloPOMP type=sample]:1.0)[&&PhyloPOMP type=node]:0.5,[&&PhyloPOMP type=sample]:1.2)[&&PhyloPOMP type=node]:0.3;", t0=0.0, time=1.8)
        res_re = run_rb_pf(seir_m_re, t_re, (S=180.0, E=12.0, I=12.0, R=0.0),
                           (β=0.5, σ=0.4, γ=0.8, ω=0.0, ψ=0.0, χ=0.05, pop=204.0);
                           Np=64, mode=:hybrid, hybrid_threshold=10.0, n_cle_substeps=4, twist_strength=0.0, rng=StableRNG(8383))
        @test isfinite(res_re.loglik) && res_re.survival_rate > 0.5

        sched = falses(length(t_re.events)); sched[2] = true; sched[4] = true
        res_sched = run_rb_pf(seir_m_re, t_re, (S=180.0, E=12.0, I=12.0, R=0.0),
                              (β=0.5, σ=0.4, γ=0.8, ω=0.0, ψ=0.0, χ=0.05, pop=204.0);
                              Np=64, mode=:cle, n_cle_substeps=4, resample_events=sched, twist_strength=0.0, rng=StableRNG(8384))
        @test isfinite(res_sched.loglik) && res_sched.n_resamples == 2

        # Exact LBDP multi-branch check vs lbdp_exact
        t_lb = parse_mgp_newick("(((:0.3,:0.5):0.4,(:0.2,:0):0.6):0.3,:0.9):0.2;", t0=0.0, time=1.6)
        lbdp_m = make_lbdp_model()
        ll_lb_ex, _ = lbdp_exact(t_lb; λ=2.0, μ=1.0, ψ=0.8, χ=0.2, n0=12)
        st_lb = _spf_ratio_stats([run_rb_pf(lbdp_m, t_lb, (I=12.0,), (λ=2.0, μ=1.0, ψ=0.8, χ=0.2);
                                            Np=400, mode=:exact_jump, twist_strength=1.0, rng=rng).loglik for _ in 1:24], ll_lb_ex)
        @test isapprox(st_lb.mean_ratio, 1.0; atol=max(0.15, 3.5 * st_lb.se_ratio))

        # Cross-deme CLE non-coalescence hazard (`pairs_ds`) prevents high-σ runaway on multi-root SEIR trees
        seir_m2 = make_seir_model(; destruct_to_R=true)
        tr_hi = parse_mgp_newick(join(["[&&PhyloPOMP type=sample]:15.0;" for _ in 1:20], ""); t0=0.0, time=15.0)
        u0_hi = (S=1950.0, E=20.0, I=30.0, R=0.0)
        ll_true_s = run_rb_pf(seir_m2, tr_hi, u0_hi, (β=0.85, σ=0.40, γ=0.26, ω=0.0, ψ=0.0, χ=0.012, pop=2000.0); Np=128, mode=:cle, n_cle_substeps=16, twist_strength=0.0, rng=StableRNG(8391)).loglik
        ll_high_s = run_rb_pf(seir_m2, tr_hi, u0_hi, (β=0.60, σ=1.80, γ=0.26, ω=0.0, ψ=0.0, χ=0.012, pop=2000.0); Np=128, mode=:cle, n_cle_substeps=16, twist_strength=0.0, rng=StableRNG(8392)).loglik
        @test isfinite(ll_true_s) && isfinite(ll_high_s) && (ll_high_s < ll_true_s - 5.0)
    end

    @testset "8d. CLE Girsanov Consistency, StochasticPhyloLogLik & CPM-PMMH Stationarity" begin
        sir_m = make_sir_model()
        t_syn = parse_mgp_newick(
            "(([&&PhyloPOMP type=sample]:0.4,[&&PhyloPOMP type=sample]:0.6)[&&PhyloPOMP type=node]:0.3,[&&PhyloPOMP type=sample]:0.8)[&&PhyloPOMP type=node]:0.2;",
            t0=0.0, time=1.1,
        )
        u0_big = (S=4800.0, I=150.0, R=50.0)
        par_big = (β=2.2, γ=2.0, ω=0.0, ψ=0.0, χ=0.05, pop=5000.0)
        rng = StableRNG(8003)

        r0 = [run_rb_pf(sir_m, t_syn, u0_big, par_big; Np=300, mode=:cle, n_cle_substeps=4, twist_strength=0.0, rng=rng).loglik for _ in 1:16]
        r1 = [run_rb_pf(sir_m, t_syn, u0_big, par_big; Np=300, mode=:cle, n_cle_substeps=4, twist_strength=1.0, rng=rng).loglik for _ in 1:16]
        ll0, se0 = _spf_logmeanexp_se(r0); ll1, se1 = _spf_logmeanexp_se(r1)
        @test isapprox(ll0, ll1; atol=max(0.15, 4.0 * (se0 + se1)))

        ll_obj = StochasticPhyloLogLik(
            sir_m, t_syn, u0_big, (ω=0.0, ψ=0.0, χ=0.05, pop=5000.0), [:β, :γ];
            Np=64, mode=:cle, n_cle_substeps=4, twist_strength=1.0, sort_resample=true, use_crn=true, rng=rng,
        )
        ll1s = Float64[]; ll2s = Float64[]
        nz_prop = copy(ll_obj.noise)
        for _ in 1:25
            propose_correlated_noise!(ll_obj.noise, ll_obj.noise, 0.0, rng)
            propose_correlated_noise!(nz_prop, ll_obj.noise, 0.98, rng)
            push!(ll1s, ll_obj([log(2.2), log(2.0)]; noise=ll_obj.noise))
            push!(ll2s, ll_obj([log(2.25), log(2.0)]; noise=nz_prop))
        end
        @test cor(ll1s, ll2s) > 0.7

        # CPM-PMMH stationary distribution check on tractable 1D LBDP posterior
        t_tr = parse_mgp_newick("([&&PhyloPOMP type=sample]:0.6,[&&PhyloPOMP type=sample]:0.9)[&&PhyloPOMP type=node]:0.4;"; t0=0.0, time=1.3)
        lbdp_m = make_lbdp_model()
        prior_λ = θ -> logpdf(LogNormal(log(1.8), 0.35), θ[1])
        grid_λ = collect(range(0.3, 6.0; length=600))
        logp_ex = [lbdp_exact(t_tr; λ=lam, μ=0.8, ψ=0.5, χ=0.2, n0=5)[1] + prior_λ([lam]) for lam in grid_λ]
        w_ex = exp.(logp_ex .- maximum(logp_ex)); w_ex ./= sum(w_ex)
        ex_mean = sum(grid_λ .* w_ex)
        ex_sd = sqrt(sum(((grid_λ .- ex_mean) .^ 2) .* w_ex))

        ch_mat = Matrix{Float64}(undef, 300, 2)
        for c in 1:2
            res_c = run_cpm_pmmh(
                lbdp_m, t_tr, [5.0], (μ=0.8, ψ=0.5, χ=0.2), [:λ], [1.8], prior_λ;
                n_iter=400, burnin=100, Np=128, ρ=0.90, proposal_sd=0.22,
                mode=:exact_jump, n_cle_substeps=1, twist_strength=0.5, adapt_cov=(c == 2), rng=StableRNG(8400 + c),
            )
            @test all(isfinite, res_c.loglik_trace)
            @test res_c.accept_rate > 0.15
            ch_mat[:, c] = res_c.chain[101:400, 1]
        end
        @test split_rhat(ch_mat) < 1.15
        @test isapprox(mean(ch_mat), ex_mean; atol=0.40 * ex_sd)

        # B2-1 fix: dt_max CRN noise sizing + burn-in adapt_cov check
        ll_dt_crn = StochasticPhyloLogLik(
            sir_m, t_syn, u0_big, (ω=0.0, ψ=0.0, χ=0.05, pop=5000.0), [:β, :γ];
            Np=32, mode=:cle, dt_max=0.05, n_cle_substeps=0, use_crn=true, rng=StableRNG(8411),
        )
        max_dt_syn = maximum(ev.tend - ev.tbeg for ev in t_syn.events)
        @test ll_dt_crn.noise.n_substeps == max(1, ceil(Int, max_dt_syn / 0.05)) && ll_dt_crn.noise.n_substeps > 1
        @test isfinite(ll_dt_crn([log(2.2), log(2.0)]))

        res_adp = run_cpm_pmmh(
            sir_m, t_syn, u0_big, (ω=0.0, ψ=0.0, χ=0.05, pop=5000.0), [:β, :γ], [2.2, 2.0],
            θ -> logpdf(LogNormal(log(2.2), 0.5), θ[1]) + logpdf(LogNormal(log(2.0), 0.5), θ[2]);
            n_iter=160, burnin=100, Np=32, ρ=0.90, proposal_sd=0.1, mode=:cle, n_cle_substeps=4,
            adapt_cov=true, rng=StableRNG(8412),
        )
        @test all(isfinite, res_adp.loglik_trace) && res_adp.accept_rate > 0.05

        # Exact 2-lineage forward-MGP cross-deme hazard (`pairs_s`) + undersized PFNoise error guard
        seir_m2 = make_seir_model(; destruct_to_R=true)
        X_g = Float64[getproperty((S=9000.0, E=40.0, I=60.0, R=0.0), nm) for nm in seir_m2.species_names]
        pvec_g = Phylodynamics.pack_params(seir_m2, (β=0.85, σ=0.40, γ=0.25, ω=0.0, ψ=0.0, χ=0.0, pop=10000.0))
        a_tr_only = [Phylodynamics.eval_propensity(rx, X_g, pvec_g) for rx in seir_m2.reactions]
        a_tr_only[2:end] .= 0.0
        A_tmp = zeros(2, 2); u_tmp = zeros(2)
        h_tiny = 1e-6
        ks_t = seir_m2.reactions[1].src_deme; kd_t = seir_m2.reactions[1].dst_deme
        nd_t = X_g[seir_m2.infected_idx[kd_t]] + 1.0
        ns_t = X_g[seir_m2.infected_idx[ks_t]]
        for (q1, q2) in (([1.0, 0.0], [1.0, 0.0]), ([1.0, 0.0], [0.0, 1.0]), ([0.0, 1.0], [0.0, 1.0]), ([0.2, 0.8], [0.8, 0.2]))
            ll_s = Phylodynamics._rb_cle_lineage_step!(hcat(q1, q2), A_tmp, u_tmp, seir_m2, X_g, a_tr_only, pvec_g, [1, 2], h_tiny)
            ld = q1[kd_t] + q2[kd_t]; ls = q1[ks_t] + q2[ks_t]
            ex_rate = a_tr_only[1] * ((ls - ld) / nd_t - (2.0 * q1[ks_t] * q2[ks_t]) / (nd_t * ns_t))
            @test isapprox(ll_s / h_tiny, ex_rate; atol=1e-4)
        end
        nz_small = PFNoise(16, length(t_syn.events), length(sir_m.reactions), 1; rng=StableRNG(8413))
        @test_throws ArgumentError run_rb_pf(sir_m, t_syn, u0_big, (β=2.2, γ=2.0, ω=0.0, ψ=0.0, χ=0.05, pop=5000.0);
                                             Np=16, mode=:cle, n_cle_substeps=4, noise=nz_small, rng=StableRNG(8414))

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
        @test res_pt isa PFResult && isfinite(res_pt.loglik) && res_pt.survival_rate > 0.8

        # Round 5 checks: (a) singleton-containing PhyloTree dispatch, (b) MGP_TERMINAL_SAMPLE Poisson-binomial
        # feasibility, (c) hybrid CLE -> exact-jump re-entry mass conservation, (d) untwisted default
        pt_sing = PhyloTree(
            [4 5; 5 1; 4 6; 6 2; 6 3],
            [0.3, 0.7, 0.5, 0.4, 0.6],
            ["t1", "t2", "t3"],
            [1, 1, 1];
            node_time = [1.2, 1.1, 1.3, 0.2, 0.5, 0.7],
            nnode = 3,
        )
        mt_sing = mgp_tree(pt_sing; t0=0.0, tf=1.3)
        @test mt_sing.n_roots == 1 && mt_sing.n_branches == 2 && mt_sing.n_terminal == 3

        tr_2r_ts = parse_mgp_newick("[&&PhyloPOMP type=sample]:0.2;[&&PhyloPOMP type=sample]:0.4;", t0=0.0, time=0.4)
        res_ts_pb = run_rb_pf(seir_m2, tr_2r_ts, (S=50.0, E=2.0, I=1.0, R=0.0),
                              (β=0.8, σ=0.5, γ=0.2, ω=0.0, ψ=0.0, χ=0.5, pop=53.0);
                              Np=128, mode=:exact_jump, rng=StableRNG(8420))
        @test isfinite(res_ts_pb.loglik) && res_ts_pb.survival_rate > 0.0 && endswith(res_ts_pb.method, "_untwisted")

        tr_dec = parse_mgp_newick("([&&PhyloPOMP type=sample]:1.5,[&&PhyloPOMP type=sample]:3.0)[&&PhyloPOMP type=node]:0.5;", t0=0.0, time=3.5)
        ws_dec = RBParticleFilterWorkspace(sir_m, tr_dec, 64)
        res_dec = run_rb_pf(sir_m, tr_dec, (S=50.0, I=35.0, R=15.0),
                            (β=0.1, γ=0.8, ω=0.0, ψ=0.0, χ=0.05, pop=100.0);
                            Np=64, mode=:hybrid, hybrid_threshold=25.0, n_cle_substeps=4, workspace=ws_dec, rng=StableRNG(8421))
        @test isfinite(res_dec.loglik) && all(p -> !isfinite(ws_dec.logw[p]) || isapprox(sum(@view ws_dec.X_arr[:, p]), 100.0; atol=1e-6), 1:64)

        # Round 6 checks:
        # 1. Single-deme (m=1) multi-channel transmission works without lg.present crash
        rn_1m2c = @reaction_network OneDemeTwoChan begin
            β1 / pop, S + I --> 2I
            β2 / pop, S + I --> 2I
            γ, I --> R
        end
        m_1m2c = compile_catalyst_model(rn_1m2c, [:I]; ψ_params=Dict(:I => :ψ), χ_params=Dict(:I => :χ), pop_param=:pop)
        res_1m2c = run_rb_pf(m_1m2c, tr_dec, (S=90.0, I=10.0, R=0.0),
                             (β1=0.5, β2=0.4, γ=0.2, ψ=0.0, χ=0.05, pop=100.0);
                             Np=32, mode=:exact_jump, rng=StableRNG(8422))
        @test isfinite(res_1m2c.loglik)

        # 2. parse_mgp_newick preserves both zero-length sister tips (inline + terminal = 2 samples, never dropping 2nd tip), splices degree-1 migration singletons, and rejects polytomies
        tr_zcherry = parse_mgp_newick("([&&PhyloPOMP type=sample]:0.0,[&&PhyloPOMP type=sample]:0.0)[&&PhyloPOMP type=node]:0.5;"; t0=0.0, time=0.5)
        @test tr_zcherry.n_inline == 1 && tr_zcherry.n_terminal == 1 && tr_zcherry.n_branches == 0
        tr_mig = parse_mgp_newick("(([&&PhyloPOMP type=sample]:0.3)[&&PhyloPOMP type=migration]:0.2,[&&PhyloPOMP type=sample]:0.5)[&&PhyloPOMP type=node]:0.4;"; t0=0.0, time=0.9)
        @test tr_mig.n_terminal == 2 && tr_mig.n_branches == 1
        @test_throws ArgumentError parse_mgp_newick("([&&PhyloPOMP type=sample]:0.5,[&&PhyloPOMP type=sample]:0.5,[&&PhyloPOMP type=sample]:0.5)[&&PhyloPOMP type=node]:0.3;"; t0=0.0, time=0.8)

        # 3. Unsupported infected-compartment stoichiometries throw explicit ArgumentError
        rn_imp = @reaction_network ImportBad begin
            λ, 0 --> I
            γ, I --> R
        end
        @test_throws ArgumentError compile_catalyst_model(rn_imp, [:I]; χ_params=Dict(:I => :χ))

        # 4. Non-destructive MGP_TERMINAL_SAMPLE uses exact Poisson-binomial expectation (positive even when E[L_post] > n_k)
        tr_3r_nd = parse_mgp_newick("[&&PhyloPOMP type=sample]:0.05;[&&PhyloPOMP type=sample]:0.5;[&&PhyloPOMP type=sample]:0.6;"; t0=0.0, time=0.6)
        res_nd_pb = run_rb_pf(seir_m2, tr_3r_nd, (S=50.0, E=4.0, I=1.0, R=0.0),
                              (β=0.8, σ=0.5, γ=0.1, ω=0.0, ψ=0.5, χ=0.0, pop=55.0);
                              Np=128, mode=:exact_jump, rng=StableRNG(8423))
        @test isfinite(res_nd_pb.loglik) && res_nd_pb.survival_rate > 0.0

        # 5. Round 7 freeze check: ev.deme_hint enforced in _run_rb_pf_core likelihood (matching FSMarkovGuide)
        tr_hint_E = parse_mgp_newick("[&&PhyloPOMP type=sample deme=E]:0.2;"; t0=0.0, time=0.2, deme_names=["E", "I"])
        tr_hint_I = parse_mgp_newick("[&&PhyloPOMP type=sample deme=I]:0.2;"; t0=0.0, time=0.2, deme_names=["E", "I"])
        res_hE = run_rb_pf(seir_m2, tr_hint_E, (S=50.0, E=5.0, I=5.0, R=0.0),
                           (β=0.8, σ=0.5, γ=0.1, ω=0.0, ψ=0.0, χ=0.5, pop=60.0);
                           Np=32, mode=:exact_jump, rng=StableRNG(8424))
        res_hI = run_rb_pf(seir_m2, tr_hint_I, (S=50.0, E=5.0, I=5.0, R=0.0),
                           (β=0.8, σ=0.5, γ=0.1, ω=0.0, ψ=0.0, χ=0.5, pop=60.0);
                           Np=32, mode=:exact_jump, rng=StableRNG(8424))
        @test res_hE.loglik == -Inf && isfinite(res_hI.loglik)

        # Milestone 2 hot-path & ergonomics checks:
        # (a) Prefix/suffix O(ell * cap) _rb_condition_le_cap! matches brute-force exact to < 1e-12
        q_ps_orig = [0.25 0.60 0.80 0.35; 0.75 0.40 0.20 0.65]
        cap_ps = 2
        Z_bf_ps = 0.0
        marg_bf_ps = zeros(4)
        for mask in 0:15
            count_ones(mask) <= cap_ps || continue
            pr = 1.0
            for j in 1:4
                in1 = ((mask >> (j - 1)) & 1) == 1
                pr *= in1 ? q_ps_orig[1, j] : (1.0 - q_ps_orig[1, j])
            end
            Z_bf_ps += pr
            for j in 1:4
                ((mask >> (j - 1)) & 1) == 1 && (marg_bf_ps[j] += pr)
            end
        end
        marg_bf_ps ./= Z_bf_ps
        q_ps = copy(q_ps_orig)
        dp_ps = zeros(6); tmp_ps = zeros(6); qv_ps = zeros(6)
        pb_pref_t = zeros(6, 5); pb_scdf_t = zeros(6)
        p_ps = Phylodynamics._rb_condition_le_cap!(q_ps, 1, [1, 2, 3, 4], cap_ps, 2, dp_ps, tmp_ps, qv_ps, pb_pref_t, pb_scdf_t)
        @test isapprox(exp(p_ps), Z_bf_ps; atol=1e-12)
        @test isapprox(q_ps[1, :], marg_bf_ps; atol=1e-12)
        @test isapprox(q_ps[2, :], 1.0 .- marg_bf_ps; atol=1e-12)

        # (b) Zero-alloc Padé(6,6) in-place exp for m = 4 matches LinearAlgebra.exp to < 1e-13
        A4 = [-1.4 0.5 0.3 0.2; 0.6 -1.2 0.4 0.1; 0.4 0.3 -1.1 0.5; 0.4 0.4 0.4 -0.8]
        pbufs = ntuple(_ -> zeros(4, 4), 8)
        Phylodynamics._exp_pade6_inplace!(pbufs[1], A4, 0.35, pbufs[2], pbufs[3], pbufs[4], pbufs[5], pbufs[6], pbufs[7], pbufs[8])
        @test maximum(abs.(pbufs[1] .- exp(0.35 * A4))) < 1e-13
        @test (@allocated Phylodynamics._exp_pade6_inplace!(pbufs[1], A4, 0.35, pbufs[2], pbufs[3], pbufs[4], pbufs[5], pbufs[6], pbufs[7], pbufs[8])) == 0

        # (c) Compact active-slot pooling (max_slots < n_lineages on serial tree), tip_state propagation & ArgumentError
        t_ser_pool = parse_mgp_newick("(((:0.3,:0.5):0.4,(:0.2,:0):0.6):0.3,:0.9):0.2;", t0=0.0, time=1.6)
        @test t_ser_pool.max_slots < t_ser_pool.n_lineages
        pt_typed = PhyloTree([3 1; 3 2], [0.4, 0.6], ["t1", "t2"], [1, 2]; node_time=[0.6, 0.8, 0.2], nnode=1)
        mt_typed = mgp_tree(pt_typed; t0=0.0, tf=0.8, use_tip_states=true, deme_names=["E", "I"])
        term_hints = sort([ev.deme_hint for ev in mt_typed.events if ev.type == MGP_TERMINAL_SAMPLE])
        @test term_hints == [1, 2]
        @test_throws ArgumentError parse_mgp_newick("not_a_newick")
        @test_throws ArgumentError parse_mgp_newick("(: -1.0);")

        # (d) Structured PFDiagnostics, sort_scale = :xref, and m=1 need_branch=false PFNoise
        @test res_hI.diagnostics isa PFDiagnostics
        @test res_hE.diagnostics.n_deaths_sample > 0
        t_xr = parse_mgp_newick("(([&&PhyloPOMP type=sample]:0.8,[&&PhyloPOMP type=sample]:1.0)[&&PhyloPOMP type=node]:0.5,[&&PhyloPOMP type=sample]:1.2)[&&PhyloPOMP type=node]:0.3;", t0=0.0, time=1.8)
        res_xref = run_rb_pf(seir_m2, t_xr, (S=180.0, E=12.0, I=12.0, R=0.0),
                             (β=0.5, σ=0.4, γ=0.8, ω=0.0, ψ=0.0, χ=0.05, pop=204.0);
                             Np=64, mode=:cle, n_cle_substeps=4, sort_resample=true, sort_mode=:hilbert,
                             sort_scale=:xref, rng=StableRNG(8425))
        @test isfinite(res_xref.loglik) && 0.0 <= res_xref.diagnostics.resample_frac <= 1.0
        @test isempty(ll_obj.noise.Z_branch)

        # Milestone 3 checks:
        # (a) Multi-threaded parallel=true RB-PF matches exact LBDP oracle & has zero data races
        res_par_lls = [run_rb_pf(lbdp_m, t_tr, [5.0], (λ=1.8, μ=0.8, ψ=0.5, χ=0.2);
                                 Np=256, mode=:exact_jump, parallel=true, rng=StableRNG(8500 + r)).loglik for r in 1:24]
        ll_tr_ex, _ = lbdp_exact(t_tr; λ=1.8, μ=0.8, ψ=0.5, χ=0.2, n0=5)
        st_par = _spf_ratio_stats(res_par_lls, ll_tr_ex)
        @test all(isfinite, res_par_lls)
        @test isapprox(st_par.mean_ratio, 1.0; atol=max(0.08, 3.5 * st_par.se_ratio))

        # (b) Early-stop Geyer IMPS IAT matches AR(1) theory (1 + phi)/(1 - phi)
        rng_ar = StableRNG(8510)
        x_ar = zeros(4000)
        for i in 2:4000
            x_ar[i] = 0.6 * x_ar[i - 1] + randn(rng_ar)
        end
        iat_ar = integrated_autocorrelation_time(x_ar)
        @test isapprox(iat_ar, (1.0 + 0.6) / (1.0 - 0.6); rtol=0.25)

        # (c) SC Laplace warm-start on SIR PhyloTree -> finite SPD proposal_cov + da_loglik
        ws_lap = sc_laplace_warmstart(
            sir_m, pt, (S=499.0, I=1.0, R=0.0), (ω=0.0, ψ=0.0, χ=0.05, pop=500.0),
            [:β, :γ], [1.4, 0.45],
            θ -> logpdf(LogNormal(log(1.5), 0.5), θ[1]) + logpdf(LogNormal(log(0.4), 0.5), θ[2]);
            t0=0.0, tf=8.0, res=100, maxiters=60,
        )
        @test all(isfinite, ws_lap.init_vals) && all(>(0.0), ws_lap.init_vals)
        @test size(ws_lap.proposal_cov) == (2, 2) && isposdef(Symmetric(ws_lap.proposal_cov))
        @test isfinite(ws_lap.da_loglik(ws_lap.log_map))

        # (d) Exact 2-stage Delayed-Acceptance PMMH preserves exact 1D LBDP posterior while skipping Stage-2 evals
        # Use slightly miscalibrated surrogate (shifted μ=1.0 instead of 0.8) to test exact Stage-2 correction!
        da_surr = x -> lbdp_exact(t_tr; λ=exp(x[1]), μ=1.0, ψ=0.5, χ=0.2, n0=5)[1]
        res_da = run_cpm_pmmh(
            lbdp_m, t_tr, [5.0], (μ=0.8, ψ=0.5, χ=0.2), [:λ], [1.8], prior_λ;
            n_iter=500, burnin=100, Np=128, ρ=0.90, proposal_sd=0.35,
            mode=:exact_jump, n_cle_substeps=1, twist_strength=0.5,
            da_loglik=da_surr, parallel=true, rng=StableRNG(8520),
        )
        @test all(isfinite, res_da.loglik_trace)
        @test res_da.da_stage2_evals < 500
        @test isapprox(mean(res_da.chain[101:500, 1]), ex_mean; atol=0.45 * ex_sd)
    end

    @testset "8e. Milestone 5: Skyline, Rho-Sampling, Case-Count Fusion & (u0, t0) Inference" begin
        lbdp_m = make_lbdp_model()

        # Helper: exact piecewise-constant LBDP Riccati oracle (supports skyline & terminal rho-pulse)
        function _exact_skyline_lbdp_ll(tree::MGPTree, sk::SkylineSchedule, n0::Int; rho_tf::Float64=0.0)
            t0 = tree.t0; tf = tree.tf
            # Integrate (G, H) backwards from tf down to t0 with RK4 across all breakpoints
            breaks = sort!(unique(vcat([t0, tf], [ct for ct in sk.change_times if t0 < ct < tf],
                                       [ev.tbeg for ev in tree.events if t0 <= ev.tbeg <= tf])))
            G_at = Dict{Float64, Float64}(tf => 1.0 - rho_tf)
            H_at = Dict{Float64, Float64}(tf => 1.0)
            G = 1.0 - rho_tf
            H = 1.0
            for idx in length(breaks):-1:2
                t_hi = breaks[idx]; t_lo = breaks[idx - 1]
                t_mid = 0.5 * (t_lo + t_hi)
                pv = skyline_params_at(sk, t_mid)
                λ, μ, ψ, χ = pv[1], pv[2], pv[3], pv[4]
                tot = λ + μ + ψ + χ
                n_steps = max(40, ceil(Int, 200 * (t_hi - t_lo)))
                h = (t_lo - t_hi) / n_steps # negative step backwards
                fG(g) = tot * g - λ * g * g - μ
                fH(g, hh) = (tot - 2.0 * λ * g) * hh
                for _ in 1:n_steps
                    k1G = fG(G); k1H = fH(G, H)
                    G2 = G + 0.5 * h * k1G; H2 = H + 0.5 * h * k1H
                    k2G = fG(G2); k2H = fH(G2, H2)
                    G3 = G + 0.5 * h * k2G; H3 = H + 0.5 * h * k2H
                    k3G = fG(G3); k3H = fH(G3, H3)
                    G4 = G + h * k3G; H4 = H + h * k3H
                    k4G = fG(G4); k4H = fH(G4, H4)
                    G += (h / 6.0) * (k1G + 2.0 * k2G + 2.0 * k3G + k4G)
                    H += (h / 6.0) * (k1H + 2.0 * k2H + 2.0 * k3H + k4H)
                end
                G_at[t_lo] = G
                H_at[t_lo] = H
            end
            nrt = count(ev -> ev.type == MGP_ROOT, tree.events)
            ll = sum(log.(Float64.(n0 - nrt + 1:n0))) + (n0 - nrt) * log(G_at[t0]) + nrt * log(H_at[t0])
            for ev in tree.events
                if ev.type == MGP_BRANCH
                    pv = skyline_params_at(sk, ev.tbeg)
                    ll += log(2.0 * pv[1] * H_at[ev.tbeg])
                elseif ev.type == MGP_TERMINAL_SAMPLE
                    if rho_tf > 0.0 && abs(ev.tbeg - tf) <= 1e-9
                        ll += log(rho_tf / H_at[ev.tbeg])
                    else
                        pv = skyline_params_at(sk, ev.tbeg)
                        ll += log((pv[3] * G_at[ev.tbeg] + pv[4]) / H_at[ev.tbeg])
                    end
                end
            end
            return ll
        end

        # 1. SkylineSchedule: constant parity & 2-epoch LBDP exact Riccati verification
        t_sky = parse_mgp_newick("([&&PhyloPOMP type=sample]:0.6,[&&PhyloPOMP type=sample]:1.0)[&&PhyloPOMP type=node]:0.4;"; t0=0.0, time=1.4)
        sk_const = SkylineSchedule(lbdp_m, [0.7], [(λ=1.8, μ=0.8, ψ=0.5, χ=0.2), (λ=1.8, μ=0.8, ψ=0.5, χ=0.2)])
        ll_const_ex, _ = lbdp_exact(t_sky; λ=1.8, μ=0.8, ψ=0.5, χ=0.2, n0=6)
        @test isapprox(_exact_skyline_lbdp_ll(t_sky, sk_const, 6), ll_const_ex; atol=1e-9)

        sk_2ep = SkylineSchedule(lbdp_m, [0.7], [(λ=2.6, μ=0.5, ψ=0.3, χ=0.2), (λ=0.9, μ=1.4, ψ=0.7, χ=0.3)])
        ll_2ep_ex = _exact_skyline_lbdp_ll(t_sky, sk_2ep, 6)
        st_sky = _spf_ratio_stats([run_rb_pf(lbdp_m, t_sky, [6.0]; skyline=sk_2ep, Np=300,
                                             mode=:exact_jump, twist_strength=0.5, rng=StableRNG(8600 + r)).loglik for r in 1:24], ll_2ep_ex)
        @test isapprox(st_sky.mean_ratio, 1.0; atol=max(0.08, 3.5 * st_sky.se_ratio))

        # 2. Contemporaneous RhoSamplePulse exact checks (non-destructive, destructive, multi-pulse, zero-tip, BD+rho)
        t_3sim = parse_mgp_newick("[&&PhyloPOMP type=sample]:1.0;[&&PhyloPOMP type=sample]:1.0;[&&PhyloPOMP type=sample]:1.0;"; t0=0.0, time=1.0)
        p_zero = (λ=0.0, μ=0.0, ψ=0.0, χ=0.0)
        ll_3sim_ex = log(6.0 * 5.0 * 4.0) + 3.0 * log(0.4) + 3.0 * log(0.6)
        res_rho_nd = run_rb_pf(lbdp_m, t_3sim, [6.0], p_zero; Np=16, mode=:exact_jump,
                               rho_pulses=[RhoSamplePulse(1.0, 0.4; destructive=false)], rng=StableRNG(8630))
        res_rho_d  = run_rb_pf(lbdp_m, t_3sim, [6.0], p_zero; Np=16, mode=:exact_jump,
                               rho_pulses=[RhoSamplePulse(1.0, 0.4; destructive=true)], rng=StableRNG(8631))
        @test isapprox(res_rho_nd.loglik, ll_3sim_ex; atol=1e-12)
        @test isapprox(res_rho_d.loglik, ll_3sim_ex; atol=1e-12)

        # Two sequential pulses at t1=0.5 and t2=1.0 (distinguishes destructive vs non-destructive)
        t_2p = parse_mgp_newick("[&&PhyloPOMP type=sample]:0.5;[&&PhyloPOMP type=sample]:1.0;"; t0=0.0, time=1.0)
        res_2p_d = run_rb_pf(lbdp_m, t_2p, [5.0], p_zero; Np=16, mode=:exact_jump,
                             rho_pulses=[RhoSamplePulse(0.5, 0.3; destructive=true), RhoSamplePulse(1.0, 0.5; destructive=true)],
                             rng=StableRNG(8632))
        res_2p_nd = run_rb_pf(lbdp_m, t_2p, [5.0], p_zero; Np=16, mode=:exact_jump,
                              rho_pulses=[RhoSamplePulse(0.5, 0.3; destructive=false), RhoSamplePulse(1.0, 0.5; destructive=false)],
                              rng=StableRNG(8633))
        @test isapprox(res_2p_d.loglik, log(5.0 * 4.0) + log(0.3) + 4.0 * log(0.7) + log(0.5) + 3.0 * log(0.5); atol=1e-12)
        @test isapprox(res_2p_nd.loglik, log(4.0 * 5.0) + log(0.3) + 4.0 * log(0.7) + log(0.5) + 4.0 * log(0.5); atol=1e-12)

        # Zero-tip pulse inside (t0, tf) and at tf
        res_0p = run_rb_pf(lbdp_m, t_2p, [5.0], p_zero; Np=16, mode=:exact_jump,
                           rho_pulses=[RhoSamplePulse(0.25, 0.2; destructive=false),
                                       RhoSamplePulse(0.5, 0.3; destructive=true),
                                       RhoSamplePulse(1.0, 0.5; destructive=true)],
                           rng=StableRNG(8634))
        @test isapprox(res_0p.loglik, 5.0 * log(0.8) + log(5.0 * 4.0) + log(0.3) + 4.0 * log(0.7) + log(0.5) + 3.0 * log(0.5); atol=1e-12)

        # Birth-death + contemporaneous rho-sampling at tf vs exact Riccati oracle
        t_bdrho = parse_mgp_newick("([&&PhyloPOMP type=sample]:0.6,[&&PhyloPOMP type=sample]:0.6)[&&PhyloPOMP type=node]:0.4;"; t0=0.0, time=1.0)
        sk_bdrho = SkylineSchedule(lbdp_m, Float64[], [(λ=1.5, μ=0.5, ψ=0.0, χ=0.0)])
        ll_bdrho_ex = _exact_skyline_lbdp_ll(t_bdrho, sk_bdrho, 4; rho_tf=0.45)
        st_bdrho = _spf_ratio_stats([run_rb_pf(lbdp_m, t_bdrho, [4.0], (λ=1.5, μ=0.5, ψ=0.0, χ=0.0);
                                               rho_pulses=[RhoSamplePulse(1.0, 0.45; destructive=true)],
                                               Np=300, mode=:exact_jump, rng=StableRNG(8640 + r)).loglik for r in 1:24], ll_bdrho_ex)
        @test isapprox(st_bdrho.mean_ratio, 1.0; atol=max(0.08, 3.5 * st_bdrho.se_ratio))

        # 3. Epidemiological CaseCountData fusion (Poisson & NegBin, exact_jump & CLE)
        sir_m = make_sir_model()
        t_cc = parse_mgp_newick("(([&&PhyloPOMP type=sample]:0.8,[&&PhyloPOMP type=sample]:1.0)[&&PhyloPOMP type=node]:0.5,[&&PhyloPOMP type=sample]:1.2)[&&PhyloPOMP type=node]:0.3;"; t0=0.0, time=2.0)
        u0_cc = (S=950.0, I=50.0, R=0.0)
        p_cc = (β=1.2, γ=0.4, ω=0.0, ψ=0.0, χ=0.02, pop=1000.0)
        # Expected new infections on [0,1) ~ 60-80, on [1,2) ~ 120-160 with reporting_rate=0.5 -> ~35, 70
        cc_good_p = CaseCountData([0.0, 1.0, 2.0], [35, 70]; reporting_rate=0.5, obs_model=:poisson)
        cc_bad_p  = CaseCountData([0.0, 1.0, 2.0], [400, 500]; reporting_rate=0.5, obs_model=:poisson)
        cc_good_nb = CaseCountData([0.0, 1.0, 2.0], [35, 70]; reporting_rate=0.5, obs_model=:negbin, dispersion=8.0)
        ll_cc_good_ej = run_rb_pf(sir_m, t_cc, u0_cc, p_cc; Np=128, mode=:exact_jump, case_data=cc_good_p, rng=StableRNG(8670)).loglik
        ll_cc_bad_ej  = run_rb_pf(sir_m, t_cc, u0_cc, p_cc; Np=128, mode=:exact_jump, case_data=cc_bad_p, rng=StableRNG(8671)).loglik
        ll_cc_good_cle = run_rb_pf(sir_m, t_cc, u0_cc, p_cc; Np=128, mode=:cle, n_cle_substeps=4, case_data=cc_good_p, rng=StableRNG(8672)).loglik
        ll_cc_bad_cle  = run_rb_pf(sir_m, t_cc, u0_cc, p_cc; Np=128, mode=:cle, n_cle_substeps=4, case_data=cc_bad_p, rng=StableRNG(8673)).loglik
        ll_cc_nb       = run_rb_pf(sir_m, t_cc, u0_cc, p_cc; Np=128, mode=:cle, n_cle_substeps=4, case_data=cc_good_nb, rng=StableRNG(8674)).loglik
        @test isfinite(ll_cc_good_ej) && isfinite(ll_cc_bad_ej) && (ll_cc_good_ej > ll_cc_bad_ej + 50.0)
        @test isfinite(ll_cc_good_cle) && isfinite(ll_cc_bad_cle) && (ll_cc_good_cle > ll_cc_bad_cle + 50.0)
        @test isfinite(ll_cc_nb)

        # 4. Joint (rate, u0, t0) inference via StochasticPhyloLogLik & run_cpm_pmmh
        t_sh = shift_tree_t0(t_sky, -0.5)
        @test isapprox(t_sh.t0, -0.5; atol=1e-12)
        @test isapprox(t_sh.events[1].tbeg, -0.5; atol=1e-12)
        @test isapprox(t_sh.events[1].tend, t_sky.events[1].tend; atol=1e-12)

        ll_u0t0 = StochasticPhyloLogLik(
            sir_m, t_cc, u0_cc, (γ=0.4, ω=0.0, ψ=0.0, χ=0.02, pop=1000.0), [:β];
            u0_params=[:I], susceptible_species=:S, infer_t0=true,
            case_data=cc_good_nb, Np=48, mode=:cle, n_cle_substeps=4, use_crn=true, rng=StableRNG(8680),
        )
        # t0_ref is anchored at min(earliest_nonroot, case_data.t_edges[1]) = 0.0 so all case bins stay in-range
        @test isapprox(ll_u0t0.t0_ref, 0.0; atol=1e-12)
        # θ_log = [log(β), log(I0), log(t0_ref - t0)]; dt0 = 0.2 => new_t0 = -0.2
        ll_val_u0t0 = ll_u0t0([log(1.2), log(50.0), log(0.2)])
        @test isfinite(ll_val_u0t0)
        @test isapprox(sum(ll_u0t0.u0_buf), 1000.0; atol=1e-9)
        # Cannot anchor t0_ref after case_data.t_edges[1]
        @test_throws ArgumentError StochasticPhyloLogLik(
            sir_m, t_cc, u0_cc, (γ=0.4, ω=0.0, ψ=0.0, χ=0.02, pop=1000.0), [:β];
            u0_params=[:I], susceptible_species=:S, infer_t0=true, t0_ref=0.2,
            case_data=cc_good_nb, Np=16, mode=:cle,
        )
        # Out-of-range case_data or rho_pulses throw ArgumentError in run_rb_pf
        @test_throws ArgumentError run_rb_pf(sir_m, t_cc, u0_cc, p_cc; Np=16,
            case_data=CaseCountData([-0.5, 1.0], [10]; reporting_rate=0.5))
        @test_throws ArgumentError run_rb_pf(sir_m, t_cc, u0_cc, p_cc; Np=16,
            rho_pulses=[RhoSamplePulse(2.5, 0.3)])

        prior_u0t0 = θ -> logpdf(LogNormal(log(1.2), 0.3), θ[1]) +
                          logpdf(LogNormal(log(50.0), 0.3), θ[2]) +
                          logpdf(LogNormal(log(0.2), 0.3), θ[3])
        res_u0t0 = run_cpm_pmmh(
            sir_m, t_cc, u0_cc, (γ=0.4, ω=0.0, ψ=0.0, χ=0.02, pop=1000.0), [:β],
            [1.2, 50.0, 0.2], prior_u0t0;
            u0_params=[:I], susceptible_species=:S, infer_t0=true,
            case_data=cc_good_nb,
            n_iter=60, burnin=20, Np=48, ρ=0.90, proposal_sd=0.08,
            mode=:cle, n_cle_substeps=4, rng=StableRNG(8685),
        )
        @test res_u0t0.param_names == [:β, :I_0, :dt0]
        @test all(isfinite, res_u0t0.loglik_trace)
        @test res_u0t0.accept_rate > 0.1
    end

    @testset "8f. Milestone 6: General Nonlinear & Seasonal Symbolic Catalyst Rates" begin
        # 1. Seasonal time-varying SIR: β * (1 + ε * sin(ω * t)) / pop
        rn_seas = @reaction_network SeasonalSIRTest begin
            β * (1 + ε * sin(ω * t)) / pop, S + I --> 2I
            γ, I --> R
        end
        m_seas = compile_catalyst_model(
            rn_seas, [:I];
            ψ_params=Dict(:I => :ψ), χ_params=Dict(:I => :χ),
            destruct_targets=Dict(:I => :R), pop_param=:pop, name="SeasonalSIR",
        )
        @test m_seas.reactions[1].rate_fn !== nothing
        @test m_seas.reactions[1].is_time_varying
        @test m_seas.reactions[2].rate_fn === nothing
        @test !m_seas.reactions[2].is_time_varying

        u0_s = pack_state(m_seas, (S=950.0, I=50.0, R=0.0))
        p_s = pack_params(m_seas, (β=1.2, ε=0.5, ω=pi, pop=1000.0, γ=0.4, ψ=0.0, χ=0.02))
        a_t0 = eval_propensity(m_seas.reactions[1], u0_s, p_s, 0.0)
        a_t05 = eval_propensity(m_seas.reactions[1], u0_s, p_s, 0.5)
        @test isapprox(a_t0, 1.2 * 950.0 * 50.0 / 1000.0; rtol=1e-12)
        @test isapprox(a_t05, 1.2 * 1.5 * 950.0 * 50.0 / 1000.0; rtol=1e-12)

        # Seasonal RB-PF (both exact_jump with dt_max thinning and CLE with Doob guide) + ε=0 parity
        t_s = parse_mgp_newick("(([&&PhyloPOMP type=sample]:0.8,[&&PhyloPOMP type=sample]:1.0)[&&PhyloPOMP type=node]:0.5,[&&PhyloPOMP type=sample]:1.2)[&&PhyloPOMP type=node]:0.3;"; t0=0.0, time=2.0)
        res_seas_ej = run_rb_pf(m_seas, t_s, (S=950.0, I=50.0, R=0.0),
                                (β=1.2, ε=0.5, ω=pi, pop=1000.0, γ=0.4, ψ=0.0, χ=0.02);
                                Np=64, mode=:exact_jump, dt_max=0.05, twist_strength=0.5, rng=StableRNG(8701))
        res_seas_cle = run_rb_pf(m_seas, t_s, (S=950.0, I=50.0, R=0.0),
                                 (β=1.2, ε=0.5, ω=pi, pop=1000.0, γ=0.4, ψ=0.0, χ=0.02);
                                 Np=64, mode=:cle, n_cle_substeps=8, twist_strength=0.5, rng=StableRNG(8702))
        @test isfinite(res_seas_ej.loglik) && res_seas_ej.survival_rate > 0.5
        @test isfinite(res_seas_cle.loglik) && res_seas_cle.survival_rate > 0.5

        # 2. Nonlinear state-dependent Hill / Michaelis-Menten transmission: β / (K + I)
        rn_hill = @reaction_network HillSIRTest begin
            β / (K + I), S + I --> 2I
            γ, I --> R
        end
        m_hill = compile_catalyst_model(
            rn_hill, [:I];
            ψ_params=Dict(:I => :ψ), χ_params=Dict(:I => :χ),
            destruct_targets=Dict(:I => :R), name="HillSIR",
        )
        @test m_hill.reactions[1].rate_fn !== nothing && !m_hill.reactions[1].is_time_varying
        u0_h = pack_state(m_hill, (S=950.0, I=50.0, R=0.0))
        p_h = pack_params(m_hill, (β=0.5, K=200.0, γ=0.4, ψ=0.0, χ=0.02))
        @test isapprox(eval_propensity(m_hill.reactions[1], u0_h, p_h), (0.5 / 250.0) * 950.0 * 50.0; rtol=1e-12)
        sol_h = solve_deterministic_reference(m_hill, u0_h, p_h, (0.0, 2.0))
        @test sol_h.retcode == SciMLBase.ReturnCode.Success
        res_hill = run_rb_pf(m_hill, t_s, (S=950.0, I=50.0, R=0.0),
                             (β=0.5, K=200.0, γ=0.4, ψ=0.0, χ=0.02);
                             Np=64, mode=:hybrid, hybrid_threshold=25.0, n_cle_substeps=4,
                             twist_strength=0.5, rng=StableRNG(8703))
        @test isfinite(res_hill.loglik) && res_hill.survival_rate > 0.5
    end

    @testset "8g. Fable 5.2 Audit Regressions (CLE A1, Migration DP, B2-B5)" begin
        # 1. A1: Cross-deme CLE Esscher tilt + non-coalescence alpha_eff on 15-root SEIR
        seir_m = make_seir_model()
        t_15r = parse_mgp_newick(join(fill("[&&PhyloPOMP type=sample]:1.0", 15), ";") * ";"; t0=0.0, time=1.0)
        u0_seir15 = (S=450.0, E=25.0, I=25.0, R=0.0)
        p_seir15 = (β=1.5, σ=1.2, γ=0.5, ψ=0.0, χ=0.05, pop=500.0)
        ll_ej_15 = mean(run_rb_pf(seir_m, t_15r, u0_seir15, p_seir15;
                                  Np=512, mode=:exact_jump, rng=StableRNG(9000 + r)).loglik for r in 1:6)
        ll_cle_15 = mean(run_rb_pf(seir_m, t_15r, u0_seir15, p_seir15;
                                   Np=512, mode=:cle, n_cle_substeps=16, rng=StableRNG(9020 + r)).loglik for r in 1:6)
        @test isfinite(ll_ej_15) && isfinite(ll_cle_15)
        @test abs(ll_cle_15 - ll_ej_15) < 0.25

        # 2. Exact leave-one-out migration boundary DP (ns_cap == 0 exact identity + pure-migration MC check)
        rx_mig = seir_m.reactions[findfirst(rx -> rx.role == Phylodynamics.ROLE_MIGRATION, seir_m.reactions)]
        Q_mig = [0.4 0.3; 0.6 0.7]
        X_mig = pack_state(seir_m, (S=4.0, E=0.0, I=3.0, R=0.0)) # post-jump state: E: 1->0, I: 2->3
        pb_dp_t = zeros(4); pb_tmp_t = zeros(4); pb_q_t = zeros(2); pb_pref_t = zeros(4, 2); pb_suf_t = zeros(4)
        lw_mig = Phylodynamics._rb_apply_discrete_jump!(
            Q_mig, rx_mig, X_mig, seir_m.infected_idx, [1, 2], 2,
            pb_dp_t, pb_tmp_t, pb_q_t, pb_pref_t, pb_suf_t,
        )
        # Exact weight: (1-q1)(1-q2)*(nd-2)/nd + (q1(1-q2) + q2(1-q1))/nd
        w_mig_ex = (0.6 * 0.7) * (1.0 / 3.0) + (0.4 * 0.7 + 0.3 * 0.6) / 3.0
        @test isapprox(lw_mig, log(w_mig_ex); atol=1e-12)
        @test Q_mig[1, 1] == 0.0 && Q_mig[1, 2] == 0.0
        @test isapprox(Q_mig[2, 1], 1.0; atol=1e-12) && isapprox(Q_mig[2, 2], 1.0; atol=1e-12)

        # End-to-end pure-migration (E -> I) multi-root oracle (σ=0.3 keeps E >= n_act, exact product invariance)
        t_10r = parse_mgp_newick(join(fill("[&&PhyloPOMP type=sample]:1.0", 10), ";") * ";"; t0=0.0, time=1.0)
        u0_pm = (S=100.0, E=20.0, I=20.0, R=0.0)
        p_pm = (β=0.0, σ=0.3, γ=0.0, ψ=0.0, χ=0.05, pop=140.0)
        rng_pm = StableRNG(9050)
        n_mc_pm = 4000
        logw_pm = Vector{Float64}(undef, n_mc_pm)
        for rep in 1:n_mc_pm
            n_jump = 0
            int_I = 20.0
            for _ in 1:20
                tau = -log(rand(rng_pm)) / 0.3
                if tau < 1.0
                    n_jump += 1
                    int_I += (1.0 - tau)
                end
            end
            I_end = 20 + n_jump
            lw = -0.05 * int_I
            for k in 0:9
                lw += log(0.05 * (I_end - k))
            end
            logw_pm[rep] = lw
        end
        m_pm = maximum(logw_pm)
        ll_pm_truth = m_pm + log(mean(exp.(logw_pm .- m_pm)))
        ll_pm_ej = mean(run_rb_pf(seir_m, t_10r, u0_pm, p_pm;
                                  Np=512, mode=:exact_jump, rng=StableRNG(9060 + r)).loglik for r in 1:6)
        @test abs(ll_pm_ej - ll_pm_truth) < 0.12

        # 3. B2: :hybrid mode rounds u0_buf to integers when below hybrid_threshold
        sir_m = make_sir_model()
        t_b2 = parse_mgp_newick("([&&PhyloPOMP type=sample]:0.6,[&&PhyloPOMP type=sample]:1.0)[&&PhyloPOMP type=node]:0.4;"; t0=0.0, time=1.4)
        ll_hyb_u0 = StochasticPhyloLogLik(
            sir_m, t_b2, (S=980.0, I=20.0, R=0.0), (γ=0.4, ω=0.0, ψ=0.0, χ=0.02, pop=1000.0), [:β];
            u0_params=[:I], susceptible_species=:S,
            Np=32, mode=:hybrid, hybrid_threshold=60.0, n_cle_substeps=4, rng=StableRNG(9070),
        )
        val_hyb_u0 = ll_hyb_u0([log(1.2), log(20.4)])
        @test isfinite(val_hyb_u0)
        @test all(x -> isapprox(x, round(x); atol=1e-12), ll_hyb_u0.u0_buf)
        @test isapprox(sum(ll_hyb_u0.u0_buf), 1000.0; atol=1e-12)

        # 4. B3: Varying skyline param in infer_params rejected; skyline_infer_params infers per-epoch rates
        lbdp_m = make_lbdp_model()
        t_sky2 = parse_mgp_newick("([&&PhyloPOMP type=sample]:0.6,[&&PhyloPOMP type=sample]:1.0)[&&PhyloPOMP type=node]:0.4;"; t0=0.0, time=1.4)
        sk_var = SkylineSchedule(lbdp_m, [0.7], [(λ=2.6, μ=0.5, ψ=0.3, χ=0.2), (λ=0.9, μ=1.4, ψ=0.7, χ=0.3)])
        @test_throws ArgumentError StochasticPhyloLogLik(
            lbdp_m, t_sky2, [6.0], (;), [:λ]; skyline=sk_var, Np=16,
        )
        ll_sk_inf = StochasticPhyloLogLik(
            lbdp_m, t_sky2, [6.0], (;), Symbol[];
            skyline=sk_var, skyline_infer_params=[:λ => 1, :λ => 2],
            Np=48, mode=:exact_jump, use_crn=true, rng=StableRNG(9080),
        )
        @test isfinite(ll_sk_inf([log(2.4), log(1.1)]))
        λ_idx = findfirst(==(:λ), lbdp_m.param_names)
        @test isapprox(ll_sk_inf.skyline_buf.epoch_params[1][λ_idx], 2.4; rtol=1e-12)
        @test isapprox(ll_sk_inf.skyline_buf.epoch_params[2][λ_idx], 1.1; rtol=1e-12)
        @test isapprox(sk_var.epoch_params[1][λ_idx], 2.6; rtol=1e-12)
        prior_sk = θ -> logpdf(LogNormal(log(2.0), 0.5), θ[1]) + logpdf(LogNormal(log(1.0), 0.5), θ[2])
        res_sk_pmmh = run_cpm_pmmh(
            lbdp_m, t_sky2, [6.0], (;), Symbol[], [2.4, 1.1], prior_sk;
            skyline=sk_var, skyline_infer_params=[:λ => 1, :λ => 2],
            n_iter=30, burnin=10, Np=48, ρ=0.90, proposal_sd=0.12,
            mode=:exact_jump, rng=StableRNG(9085),
        )
        @test res_sk_pmmh.param_names == [:λ_ep1, :λ_ep2]
        @test all(isfinite, res_sk_pmmh.loglik_trace)

        # 5. B4: Nested threading + deterministic parallel=true
        res_p1 = run_rb_pf(seir_m, t_b2, (S=450.0, E=25.0, I=25.0, R=0.0), p_seir15;
                           Np=64, mode=:cle, n_cle_substeps=4, parallel=true, rng=StableRNG(9100))
        res_p2 = run_rb_pf(seir_m, t_b2, (S=450.0, E=25.0, I=25.0, R=0.0), p_seir15;
                           Np=64, mode=:cle, n_cle_substeps=4, parallel=true, rng=StableRNG(9100))
        @test res_p1.loglik == res_p2.loglik
        nested_lls = Vector{Float64}(undef, 4)
        Threads.@threads for k in 1:4
            nested_lls[k] = run_rb_pf(seir_m, t_b2, (S=450.0, E=25.0, I=25.0, R=0.0), p_seir15;
                                      Np=32, mode=:exact_jump, parallel=true, rng=StableRNG(9110)).loglik
        end
        @test all(isfinite, nested_lls)
        @test all(x -> x == nested_lls[1], nested_lls)

        # 6. B5: Non-mass-action => (only_use_rate=true) & 3rd-order falling factorial
        rn_nma = @reaction_network NonMassActionSIRTest begin
            β * S * I / (K + I), S + I => 2I
            γ, I --> R
        end
        m_nma = compile_catalyst_model(
            rn_nma, [:I];
            ψ_params=Dict(:I => :ψ), χ_params=Dict(:I => :χ),
            destruct_targets=Dict(:I => :R), name="NonMassActionSIR",
        )
        @test m_nma.reactions[1].only_use_rate
        @test !m_nma.reactions[2].only_use_rate
        u_nma = pack_state(m_nma, (S=950.0, I=50.0, R=0.0))
        p_nma = pack_params(m_nma, (β=1.5, K=200.0, γ=0.4, ψ=0.0, χ=0.02))
        @test isapprox(eval_propensity(m_nma.reactions[1], u_nma, p_nma), 1.5 * 950.0 * 50.0 / 250.0; rtol=1e-12)
        u_nma_zero = pack_state(m_nma, (S=0.0, I=50.0, R=950.0))
        @test eval_propensity(m_nma.reactions[1], u_nma_zero, p_nma) == 0.0
        res_nma_ej = run_rb_pf(m_nma, t_b2, (S=950.0, I=50.0, R=0.0),
                               (β=1.5, K=200.0, γ=0.4, ψ=0.0, χ=0.02);
                               Np=48, mode=:exact_jump, rng=StableRNG(9120))
        res_nma_cle = run_rb_pf(m_nma, t_b2, (S=950.0, I=50.0, R=0.0),
                                (β=1.5, K=200.0, γ=0.4, ψ=0.0, χ=0.02);
                                Np=48, mode=:cle, n_cle_substeps=4, rng=StableRNG(9121))
        @test isfinite(res_nma_ej.loglik) && isfinite(res_nma_cle.loglik)

        # 3rd-order mass-action falling factorial: S*(S-1)*(S-2)/6 (demographic reaction)
        rn_ord3 = @reaction_network TrimolecularTest begin
            k3, 3S --> 2S + R
            γ, I --> R
        end
        m_ord3 = compile_catalyst_model(
            rn_ord3, [:I];
            ψ_params=Dict(:I => :ψ), χ_params=Dict(:I => :χ),
            destruct_targets=Dict(:I => :R), name="Trimolecular",
        )
        u_o3 = pack_state(m_ord3, (S=5.0, I=1.0, R=0.0))
        p_o3 = pack_params(m_ord3, (k3=0.1, γ=0.5, ψ=0.0, χ=0.0))
        @test isapprox(eval_propensity(m_ord3.reactions[1], u_o3, p_o3), 0.1 * (5.0 * 4.0 * 3.0 / 6.0); rtol=1e-12)
    end

    @testset "8h. Round 9 Tri-Model Hardening Regressions (Stochastic PF)" begin
        # 1. mgp_tree: zero-length sampled ancestor under bifurcation does not crash; unknown deme errors
        t_zsa = parse_mgp_newick("(([&&PhyloPOMP type=sample]:0.5)[&&PhyloPOMP type=sample]:0.0,[&&PhyloPOMP type=sample]:0.5)[&&PhyloPOMP type=node]:0.3;"; t0=0.0, time=0.8)
        @test t_zsa.n_terminal == 2 && t_zsa.n_inline == 1 && !isempty(t_zsa.events)
        @test_throws ArgumentError parse_mgp_newick("[&&PhyloPOMP type=sample deme=bogus]:1.0;"; t0=0.0, time=1.0, deme_names=["E", "I"])

        # 2. Exact symbolic rate recognition (Codex polynomial & Fable rational counterexamples)
        rn_poly = @reaction_network PolyRateTest begin
            p + (p - 1)^2 * (p - 2)^2, I --> 2I
            k^3 / pop^2, S + I --> 2I
            γ, I --> R
        end
        m_poly = compile_catalyst_model(
            rn_poly, [:I];
            ψ_params=Dict(:I => :ψ), χ_params=Dict(:I => :χ),
            destruct_targets=Dict(:I => :R), pop_param=:pop, name="PolyRate",
        )
        @test m_poly.reactions[1].has_custom_rate
        @test m_poly.reactions[2].has_custom_rate
        @test !m_poly.reactions[3].has_custom_rate
        u_pl = pack_state(m_poly, (S=10.0, I=2.0, R=0.0))
        p_pl = pack_params(m_poly, (p=3.0, k=2.0, pop=4.0, γ=0.5, ψ=0.0, χ=0.0))
        # At p = 3: 3 + (2)^2*(1)^2 = 7.0 -> propensity = 7.0 * I = 14.0 (NOT 3.0 * I = 6.0!)
        @test isapprox(eval_propensity(m_poly.reactions[1], u_pl, p_pl), 14.0; rtol=1e-12)
        @test isapprox(eval_propensity(m_poly.reactions[2], u_pl, p_pl), (8.0 / 16.0) * 20.0; rtol=1e-12)

        # 3. Exact m==2 ROLE_MIGRATION DP on Codex's unequal-q counterexample (ns=1, nd=2, q=[0.3, 0.8])
        seir_m = make_seir_model()
        rx_mig = seir_m.reactions[findfirst(rx -> rx.role == Phylodynamics.ROLE_MIGRATION, seir_m.reactions)]
        Q_ce = [0.3 0.8; 0.7 0.2]
        X_ce = pack_state(seir_m, (S=4.0, E=1.0, I=2.0, R=0.0))
        pb_dp_c = zeros(4); pb_tmp_c = zeros(4); pb_q_c = zeros(2); pb_pref_c = zeros(4, 2); pb_suf_c = zeros(4)
        lw_ce = Phylodynamics._rb_apply_discrete_jump!(
            Q_ce, rx_mig, X_ce, seir_m.infected_idx, [1, 2], 2,
            pb_dp_c, pb_tmp_c, pb_q_c, pb_pref_c, pb_suf_c,
        )
        @test isapprox(exp(lw_ce), 0.86; atol=1e-12)
        @test isapprox(Q_ce[1, 1], 0.15 / 0.86; atol=1e-12)
        @test isapprox(Q_ce[2, 1], 0.71 / 0.86; atol=1e-12)
        @test isapprox(Q_ce[1, 2], 0.40 / 0.86; atol=1e-12)
        @test isapprox(Q_ce[2, 2], 0.46 / 0.86; atol=1e-12)

        # 4. CLE CaseCountData signed flux convergence across n_cle_substeps & exact zero-flux point mass
        sir_m = make_sir_model()
        t_cc = parse_mgp_newick("([&&PhyloPOMP type=sample]:0.8,[&&PhyloPOMP type=sample]:1.0)[&&PhyloPOMP type=node]:0.2;"; t0=0.0, time=1.2)
        cc_sub = CaseCountData([0.0, 1.2], [40]; reporting_rate=0.5, obs_model=:poisson)
        ll_sub4 = mean(run_rb_pf(sir_m, t_cc, (S=950.0, I=50.0, R=0.0),
                                 (β=1.2, γ=0.4, ω=0.0, ψ=0.0, χ=0.02, pop=1000.0);
                                 Np=128, mode=:cle, n_cle_substeps=4, case_data=cc_sub, rng=StableRNG(9200+r)).loglik for r in 1:6)
        ll_sub32 = mean(run_rb_pf(sir_m, t_cc, (S=950.0, I=50.0, R=0.0),
                                  (β=1.2, γ=0.4, ω=0.0, ψ=0.0, χ=0.02, pop=1000.0);
                                  Np=128, mode=:cle, n_cle_substeps=32, case_data=cc_sub, rng=StableRNG(9220+r)).loglik for r in 1:6)
        @test isfinite(ll_sub4) && isfinite(ll_sub32)
        @test abs(ll_sub32 - ll_sub4) < 1.0
        # Zero transmission flux: y_c == 1 impossible (-Inf), y_c == 0 exact (matches without case_data)
        p_nobeta = (β=0.0, γ=0.0, ω=0.0, ψ=0.0, χ=0.02, pop=1000.0)
        t_1tip = parse_mgp_newick("[&&PhyloPOMP type=sample]:1.0;"; t0=0.0, time=1.0)
        @test !isfinite(run_rb_pf(sir_m, t_1tip, (S=950.0, I=50.0, R=0.0), p_nobeta;
                                  Np=16, mode=:exact_jump, case_data=CaseCountData([0.0, 1.0], [1]; reporting_rate=0.5), rng=StableRNG(9230)).loglik)
        ll_z0 = run_rb_pf(sir_m, t_1tip, (S=950.0, I=50.0, R=0.0), p_nobeta;
                          Np=16, mode=:exact_jump, case_data=CaseCountData([0.0, 1.0], [0]; reporting_rate=0.5), rng=StableRNG(9231)).loglik
        ll_zref = run_rb_pf(sir_m, t_1tip, (S=950.0, I=50.0, R=0.0), p_nobeta;
                            Np=16, mode=:exact_jump, rng=StableRNG(9231)).loglik
        @test isapprox(ll_z0, ll_zref; atol=1e-12)

        # 5. Seasonal :exact_jump Lewis-Shedler thinning on a(t) = k * t starting at t = 0 (Codex counterexample)
        rn_tv = @reaction_network LinearRateTest begin
            k * t, I --> R
        end
        m_tv = compile_catalyst_model(
            rn_tv, [:I];
            ψ_params=Dict(:I => :ψ), χ_params=Dict(:I => :χ),
            destruct_targets=Dict(:I => :R), name="LinearRate",
        )
        # Single lineage starting with I0 = 1 sampled at t = 1.0 with χ = 1.0:
        # Must survive removal over [0,1] (rate k*t -> exp(-k/2)) and sampling over [0,1] (rate χ -> exp(-1))
        # Exact log-likelihood = -k/2 - 1.0 + log(1.0) = -k/2 - 1.0; dt_max = 1.0 would give -1.0 without thinning!
        ll_tv_ex = -2.0 / 2.0 - 1.0
        st_tv = _spf_ratio_stats([run_rb_pf(m_tv, t_1tip, (I=1.0, R=0.0), (k=2.0, ψ=0.0, χ=1.0);
                                            Np=256, mode=:exact_jump, dt_max=1.0, rng=StableRNG(9250 + r)).loglik for r in 1:16], ll_tv_ex)
        @test isapprox(st_tv.mean_ratio, 1.0; atol=max(0.08, 3.5 * st_tv.se_ratio))

        # 6. Padé [6/6] overflow-safe fallback on ultra-stiff -1e30 eigenvalue (Codex counterexample)
        A_stiff = [-1e30 0.0 0.0; 0.0 -1.0 0.2; 0.0 0.3 -0.5]
        R_p = zeros(3, 3)
        bufs_p = ntuple(_ -> zeros(3, 3), 7)
        Phylodynamics._exp_pade6_inplace!(R_p, A_stiff, 1.0, bufs_p...)
        @test all(isfinite, R_p)
        @test isapprox(R_p[1, 1], 0.0; atol=1e-12)
        @test isapprox(R_p[2:3, 2:3], exp([-1.0 0.2; 0.3 -0.5]); atol=1e-12, rtol=1e-12)

        # 7. infer_t0 with use_crn=true, n_cle_substeps=0, skyline & case_data + overlapping param rejection
        lbdp_m = make_lbdp_model()
        t_sky2 = parse_mgp_newick("([&&PhyloPOMP type=sample]:0.6,[&&PhyloPOMP type=sample]:1.0)[&&PhyloPOMP type=node]:0.4;"; t0=0.0, time=1.4)
        sk_var = SkylineSchedule(lbdp_m, [0.7], [(λ=2.0, μ=0.5, ψ=0.3, χ=0.2), (λ=1.0, μ=0.5, ψ=0.3, χ=0.2)])
        @test_throws ArgumentError StochasticPhyloLogLik(
            lbdp_m, t_sky2, [6.0], (;), [:μ]; skyline=sk_var, skyline_infer_params=[:μ => 1], Np=16,
        )
        ll_t0_crn = StochasticPhyloLogLik(
            sir_m, t_cc, (S=950.0, I=50.0, R=0.0), (γ=0.4, ω=0.0, ψ=0.0, χ=0.02, pop=1000.0), [:β];
            infer_t0=true, case_data=cc_sub, Np=32, mode=:hybrid, n_cle_substeps=0, dt_max=0.1,
            use_crn=true, rng=StableRNG(9280),
        )
        @test isfinite(ll_t0_crn([log(1.2), log(0.5)]))
        @test isfinite(ll_t0_crn([log(1.2), log(1.5)]))

        # 8. Exact m==2 cross-deme transmission DP & balanced CLE marginal operator (zero q_I inflation)
        seir_dp = make_seir_model(; destruct_to_R=true)
        rx_tr_dp = seir_dp.reactions[1] # I -> E + I (src=2, dst=1)
        q0_dp = [0.2 0.7 0.4 0.85 0.15; 0.8 0.3 0.6 0.15 0.85]
        for (E_post, I_val) in [(2.0, 3.0), (3.0, 4.0), (4.0, 4.0), (8.0, 10.0)]
            n_l = 5
            W_bf = 0.0
            post_bf = zeros(2, n_l)
            for mask in 0:((1 << n_l) - 1)
                p_c = 1.0; lE = 0; lI = 0
                for j in 1:n_l
                    if ((mask >> (j - 1)) & 1) == 1
                        p_c *= q0_dp[2, j]; lI += 1
                    else
                        p_c *= q0_dp[1, j]; lE += 1
                    end
                end
                if lE <= E_post - 1 && lI <= I_val
                    w_off = p_c * (E_post - lE) / E_post
                    W_bf += w_off
                    for j in 1:n_l
                        post_bf[((mask >> (j - 1)) & 1) == 1 ? 2 : 1, j] += w_off
                    end
                end
                if lE + 1 <= E_post && lI <= I_val && lI >= 1
                    w_each = p_c * (I_val - (lI - 1)) / (E_post * I_val)
                    for k in 1:n_l
                        if ((mask >> (k - 1)) & 1) == 1
                            W_bf += w_each
                            for j in 1:n_l
                                post_bf[(j == k) ? 1 : (((mask >> (j - 1)) & 1) == 1 ? 2 : 1), j] += w_each
                            end
                        end
                    end
                end
            end
            Q_dp = copy(q0_dp)
            X_dp = [10.0, I_val, E_post, 0.0]
            ll_dp = Phylodynamics._rb_apply_discrete_jump!(
                Q_dp, rx_tr_dp, X_dp, seir_dp.infected_idx, collect(1:n_l), 2,
                zeros(n_l + 1), zeros(n_l + 1), zeros(n_l), zeros(n_l + 1, n_l), zeros(n_l + 1), zeros(n_l + 1),
            )
            if W_bf == 0.0
                @test !isfinite(ll_dp)
            else
                post_bf ./= W_bf
                @test isapprox(ll_dp, log(W_bf); atol=1e-13)
                @test isapprox(Q_dp, post_bf; atol=1e-13)
            end
        end
        # Balanced CLE marginal operator: starting at uniform Q=[0.5; 0.5] under balanced rates
        # (a_tr/(E+1) == a_mig/(I+1)) must keep Q=[0.5; 0.5] invariant (no artificial q_I inflation!)
        Q_bal = fill(0.5, 2, 10)
        A_bal = zeros(2, 2); u_bal = zeros(2)
        X_bal = [500.0, 100.0, 50.0, 0.0] # S=500, I=100, E=50
        p_bal = pack_params(seir_dp, (β=1.0, σ=1.0, γ=0.0, ω=0.0, ψ=0.0, χ=0.0, pop=650.0))
        # Choose a_vec with a_tr/(E+1) == a_mig/(I+1) = 1.0 -> a_tr = 51.0, a_mig = 101.0
        a_bal = [51.0, 101.0, 0.0, 0.0]
        ll_bal = Phylodynamics._rb_cle_lineage_step!(Q_bal, A_bal, u_bal, seir_dp, X_bal, a_bal, p_bal, collect(1:10), 0.1)
        @test isfinite(ll_bal)
        @test maximum(abs.(Q_bal .- 0.5)) < 1e-13
        # Exact pair non-coalescence hazard matches -h * a_tr * pairs_I / ((E+1)*I) to O(h^2)
        pairs_bal = 10.0 * 9.0 * 0.25
        @test isapprox(ll_bal, -0.1 * 51.0 * pairs_bal / (51.0 * 100.0); atol=1e-4)

        # 9. Exact 2^5 brute-force migration DP check (matching transmission DP coverage)
        rx_mig_dp = seir_dp.reactions[2] # E -> I (src=1, dst=2)
        for (E_post, I_post) in [(0.0, 5.0), (1.0, 4.0), (2.0, 3.0), (3.0, 4.0), (8.0, 10.0)]
            n_l = 5
            W_bf = 0.0
            post_bf = zeros(2, n_l)
            for mask in 0:((1 << n_l) - 1)
                p_c = 1.0; lE = 0; lI = 0
                for j in 1:n_l
                    if ((mask >> (j - 1)) & 1) == 1
                        p_c *= q0_dp[2, j]; lI += 1
                    else
                        p_c *= q0_dp[1, j]; lE += 1
                    end
                end
                if lE <= E_post && lI <= I_post - 1
                    w_off = p_c * (I_post - lI) / I_post
                    W_bf += w_off
                    for j in 1:n_l
                        post_bf[((mask >> (j - 1)) & 1) == 1 ? 2 : 1, j] += w_off
                    end
                end
                if lE >= 1 && (lE - 1) <= E_post && (lI + 1) <= I_post
                    w_each = p_c / I_post
                    for k in 1:n_l
                        if ((mask >> (k - 1)) & 1) == 0
                            W_bf += w_each
                            for j in 1:n_l
                                post_bf[(j == k) ? 2 : (((mask >> (j - 1)) & 1) == 1 ? 2 : 1), j] += w_each
                            end
                        end
                    end
                end
            end
            Q_dp = copy(q0_dp)
            X_dp = [10.0, I_post, E_post, 0.0]
            ll_dp = Phylodynamics._rb_apply_discrete_jump!(
                Q_dp, rx_mig_dp, X_dp, seir_dp.infected_idx, collect(1:n_l), 2,
                zeros(n_l + 1), zeros(n_l + 1), zeros(n_l), zeros(n_l + 1, n_l), zeros(n_l + 1), zeros(n_l + 1),
            )
            if W_bf == 0.0
                @test !isfinite(ll_dp)
            else
                post_bf ./= W_bf
                @test isapprox(ll_dp, log(W_bf); atol=1e-13)
                @test isapprox(Q_dp, post_bf; atol=1e-13)
            end
        end

        # 10. infer_t0 with use_crn=true & n_cle_substeps=0 must NOT silently truncate large dt0 > noise.n_substeps*dt_max
        @test isfinite(ll_t0_crn([log(1.2), log(12.0)]))

        # 11. Multi-deme non-destructive MGP_TERMINAL_SAMPLE when both ψ>0 and χ>0 and nk <= ell_buf[k]
        # Construct a 2-deme tree with 2 active lineages at a terminal sample, tight capacity in deme I
        t_nd_tight = parse_mgp_newick("([&&PhyloPOMP type=sample]:0.2,([&&PhyloPOMP type=sample]:0.4,[&&PhyloPOMP type=sample]:0.5)[&&PhyloPOMP type=node]:0.1)[&&PhyloPOMP type=node]:0.1;"; t0=0.0, time=0.6)
        r_nd_tight = run_rb_pf(seir_dp, t_nd_tight, (S=50.0, E=2.0, I=2.0, R=0.0),
            (β=0.5, σ=0.5, γ=0.1, ω=0.0, ψ=0.5, χ=0.5, pop=54.0);
            Np=64, mode=:exact_jump, rng=StableRNG(9310))
        @test isfinite(r_nd_tight.loglik)

        # 12. CaseCountData ROLE_REMOVAL includes terminal sample at exact final bin edge eb1 == tree.tf
        # Single lineage with β=0, γ=0, χ=1, I0=5 sampled at t=1.0: exact MGP loglik = -5.0 + log(5.0),
        # and exact case-count flux = 1.0 -> logpdf(Poisson(1.0), 1) = -1.0 (would be -Inf if terminal sample missed!)
        t_rem_end = parse_mgp_newick("[&&PhyloPOMP type=sample]:1.0;"; t0=0.0, time=1.0)
        cc_rem = CaseCountData([0.0, 1.0], [1]; count_role=ROLE_REMOVAL, reporting_rate=1.0, obs_model=:poisson)
        r_rem_end = run_rb_pf(sir_m, t_rem_end, (S=100.0, I=5.0, R=0.0), (β=0.0, γ=0.0, ω=0.0, ψ=0.0, χ=1.0, pop=105.0);
            Np=32, mode=:exact_jump, case_data=cc_rem, rng=StableRNG(9320))
        @test isapprox(r_rem_end.loglik, -5.0 + log(5.0) + logpdf(Poisson(1.0), 1); atol=1e-10)
    end

    @testset "8h. Exact-on-Target K-Step Surrogate-Transition DA-PMMH (run_exact_da_pmmh)" begin
        # 1. Exact invariance check: strongly BIASED & NOISY Stage-1 surrogate vs exact Stage-2
        #    log-space Gaussian target N(μ_true, Σ_true) with exact unbiased log-normal Stage-2 noise
        #    (E[exp(N(-σ²/2, σ²))] == 1 identically!).
        μ_true = [0.2, -0.5]
        σ_true = [0.35, 0.25]
        μ_bias = [0.9, -1.0] # deliberately shifted by +2.0 SD / -2.0 SD!
        σ_n1 = 0.55
        σ_n2 = 0.40
        rng_n1 = StableRNG(9401)
        rng_n2 = StableRNG(9402)
        surr_ll = x -> -0.5 * sum(((x .- μ_bias) ./ σ_true) .^ 2) - 0.5 * σ_n1^2 + σ_n1 * randn(rng_n1)
        ex_ll   = x -> -0.5 * sum(((x .- μ_true) ./ σ_true) .^ 2) - 0.5 * σ_n2^2 + σ_n2 * randn(rng_n2)
        flat_log_prior = θ -> -sum(log.(θ)) # flat in log-θ space (cancels Jacobian sum(log θ))

        for (K_val, ref_u1, sd_i) in [(1, false, 9410), (5, true, 9411)]
            res_toy = run_exact_da_pmmh(
                surr_ll, ex_ll, [:p1, :p2], exp.(μ_true), flat_log_prior;
                n_iter=6000, burnin=1000, K=K_val, refresh_u1=ref_u1,
                proposal_sd=[0.35, 0.25], rng=StableRNG(sd_i),
            )
            @test res_toy isa ExactDAPMMHResult
            @test res_toy.K == K_val
            @test res_toy.n_exact_evals <= 6001
            lc = res_toy.log_chain[1001:end, :]
            # Must recover EXACT Stage-2 mean & SD, NOT biased Stage-1 mean μ_bias!
            @test abs(mean(lc[:, 1]) - μ_true[1]) < 0.06
            @test abs(mean(lc[:, 2]) - μ_true[2]) < 0.05
            @test abs(std(lc[:, 1]) - σ_true[1]) < 0.06
            @test abs(std(lc[:, 2]) - σ_true[2]) < 0.05
        end

        # 2. End-to-end SIR model (m=1 exact continuous-time target) with automatic Stage-1 warmup
        sir_m = make_sir_model()
        t_sir = parse_mgp_newick("(([&&PhyloPOMP type=sample]:0.8,[&&PhyloPOMP type=sample]:1.0)[&&PhyloPOMP type=node]:0.5,[&&PhyloPOMP type=sample]:1.2)[&&PhyloPOMP type=node]:0.3;"; t0=0.0, time=2.0)
        u0_sir = (S=280.0, I=20.0, R=0.0)
        p_sir = (β=1.0, γ=0.3, ω=0.0, ψ=0.0, χ=0.05, pop=300.0)
        pr_sir = θ -> logpdf(LogNormal(log(1.0), 0.5), θ[1]) + logpdf(LogNormal(log(0.3), 0.5), θ[2])
        res_sir_da = run_exact_da_pmmh(
            sir_m, t_sir, u0_sir, p_sir, [:β, :γ], [1.0, 0.3], pr_sir;
            n_iter=40, burnin=10, K=3, Np_surrogate=32, Np_exact=32,
            warmup_surrogate=80, dt_max=0.25, rng=StableRNG(9420),
        )
        @test res_sir_da isa ExactDAPMMHResult
        @test res_sir_da.param_names == [:β, :γ]
        @test all(isfinite, res_sir_da.ll_exact_trace)
        @test all(isfinite, res_sir_da.ll_surrogate_trace)
        @test res_sir_da.n_exact_evals <= 41
        @test res_sir_da.n_surrogate_evals > 80
        @test res_sir_da.stage2_accept_rate > 0.0

        # 3. End-to-end SEIR + SCBridgeGuide on both stages + parallel=true smoke test
        seir_m = make_seir_model(; destruct_to_R=true)
        u0_seir = (S=270.0, E=15.0, I=15.0, R=0.0)
        p_seir = (β=1.0, σ=0.5, γ=0.3, ω=0.0, ψ=0.0, χ=0.05, pop=300.0)
        pr_seir = θ -> (0.05 <= θ[1] <= 4.0 && 0.05 <= θ[2] <= 2.5) ?
            (logpdf(LogNormal(log(1.0), 0.5), θ[1]) + logpdf(LogNormal(log(0.5), 0.5), θ[2])) : -Inf
        res_seir_da = run_exact_da_pmmh(
            seir_m, t_sir, u0_seir, p_seir, [:β, :σ], [1.0, 0.5], pr_seir;
            n_iter=25, burnin=5, K=2, Np_surrogate=24, Np_exact=24,
            warmup_surrogate=0, proposal_sd=0.10, use_sc_bridge=true,
            parallel=true, dt_max=0.25, rng=StableRNG(9430),
        )
        @test all(isfinite, res_seir_da.ll_exact_trace)
        @test res_seir_da.n_exact_evals <= 26
        @test res_seir_da.accept_rate > 0.0
    end

    @testset "8i. Iterated Filtering 2 (mif2)" begin
        # 1. Cooling schedule exact pomp::mif2 identities
        @test Phylodynamics._mif2_cooling_factor(1, 1, 20, :geometric, 0.5) ≈ 1.0 atol=1e-12
        @test Phylodynamics._mif2_cooling_factor(51, 1, 20, :geometric, 0.5) ≈ 0.5 atol=1e-10
        @test Phylodynamics._mif2_cooling_factor(1, 1, 20, :hyperbolic, 0.5) ≈ 1.0 atol=1e-12
        @test Phylodynamics._mif2_cooling_factor(50, 20, 20, :hyperbolic, 0.5) ≈ 0.5 atol=1e-10

        # 2. Exact LBDP MLE ascent from a displaced starting point
        lbdp_m = make_lbdp_model()
        t_lbdp = parse_mgp_newick(
            "((([&&PhyloPOMP type=sample]:0.6,[&&PhyloPOMP type=sample]:0.8)[&&PhyloPOMP type=node]:0.5," *
            "([&&PhyloPOMP type=sample]:0.7,[&&PhyloPOMP type=sample]:0.9)[&&PhyloPOMP type=node]:0.4)[&&PhyloPOMP type=node]:0.4," *
            "([&&PhyloPOMP type=sample]:1.0,[&&PhyloPOMP type=sample]:1.1)[&&PhyloPOMP type=node]:0.6)[&&PhyloPOMP type=node]:0.2;";
            t0=0.0, time=2.5,
        )
        u0_l = (I=1.0,)
        p_l = (λ=1.5, μ=0.4, ψ=0.0, χ=0.35)
        ll_init = first(lbdp_exact(t_lbdp; λ=0.5, μ=0.4, ψ=0.0, χ=0.35, n0=1))
        res_l = run_mif2(
            lbdp_m, t_lbdp, u0_l, p_l, [:λ], [0.5];
            Nmif=25, Np=128, rw_sd=0.08, cooling_type=:geometric, cooling_fraction_50=0.4,
            mode=:exact_jump, n_eval=4, rng=StableRNG(9501),
        )
        @test res_l isa MIF2Result
        @test res_l.param_names == [:λ]
        @test size(res_l.traces) == (26, 1)
        @test isfinite(res_l.eval_loglik)
        @test isfinite(res_l.eval_loglik_se)
        ll_final = first(lbdp_exact(t_lbdp; λ=res_l.params[1], μ=0.4, ψ=0.0, χ=0.35, n0=1))
        @test ll_final > ll_init + 1.0
        @test abs(res_l.eval_loglik - ll_final) < 1.0

        # 3. SEIR + SC-Bridge + parallel=true + Skyline + IVP (u0_params)
        seir_m = make_seir_model(; destruct_to_R=true)
        t_seir = parse_mgp_newick(
            "(([&&PhyloPOMP type=sample]:0.8,[&&PhyloPOMP type=sample]:1.0)[&&PhyloPOMP type=node]:0.5," *
            "[&&PhyloPOMP type=sample]:1.2)[&&PhyloPOMP type=node]:0.3;";
            t0=0.0, time=2.0,
        )
        u0_s = (S=270.0, E=15.0, I=15.0, R=0.0)
        p_s1 = (β=1.0, σ=0.5, γ=0.3, ω=0.0, ψ=0.0, χ=0.05, pop=300.0)
        p_s2 = (β=0.6, σ=0.5, γ=0.3, ω=0.0, ψ=0.0, χ=0.05, pop=300.0)
        sky_s = SkylineSchedule(seir_m, [1.0], [p_s1, p_s2])
        res_sky = run_mif2(
            seir_m, t_seir, u0_s, p_s1, [:σ], [0.5, 0.9, 0.7, 15.0];
            skyline=sky_s,
            skyline_infer_params=[:β => 1, :β => 2],
            u0_params=[:I],
            susceptible_species=:S,
            Nmif=12, Np=48, rw_sd=0.04, rw_sd_ivp=0.10,
            cooling_type=:hyperbolic, cooling_fraction_50=0.5,
            perturbation_scale=:event,
            mode=:hybrid, dt_max=0.25,
            use_sc_bridge=true, parallel=true,
            n_eval=3, rng=StableRNG(9502),
        )
        @test res_sky.param_names == [:σ, :β_ep1, :β_ep2, :I0]
        @test all(>(0.0), res_sky.params)
        @test isfinite(res_sky.eval_loglik)
        @test size(res_sky.final_swarm) == (4, 48)

        # 4. Multi-start mif2 + auto_scale_rw_sd (1/√N_events per-pass normalization)
        ms = run_mif2_multistart(
            lbdp_m, t_lbdp, u0_l, p_l, [:λ], [[0.5], [2.5]];
            Nmif=15, Np=96, rw_sd=0.25, auto_scale_rw_sd=true, mode=:exact_jump, n_eval=3,
            parallel_starts=true, rng=StableRNG(9503),
        )
        @test ms isa MIF2MultiStartResult
        @test length(ms.results) == 2
        @test 1 <= ms.best_idx <= 2
        @test isfinite(ms.best.eval_loglik)
        ll_ms = first(lbdp_exact(t_lbdp; λ=ms.best.params[1], μ=0.4, ψ=0.0, χ=0.35, n0=1))
        @test ll_ms > ll_init + 1.0

        # 5. auto_scale_rw_sd with skyline active-epoch normalization
        res_sky_as = run_mif2(
            seir_m, t_seir, u0_s, p_s1, [:σ], [0.5, 0.9, 0.7];
            skyline=sky_s,
            skyline_infer_params=[:β => 1, :β => 2],
            Nmif=8, Np=32, rw_sd=0.15, auto_scale_rw_sd=true,
            mode=:hybrid, dt_max=0.25, use_sc_bridge=true,
            n_eval=2, rng=StableRNG(9504),
        )
        @test res_sky_as.param_names == [:σ, :β_ep1, :β_ep2]
        @test all(>(0.0), res_sky_as.params)
        @test isfinite(res_sky_as.eval_loglik)
    end

    @testset "10. SC Structured Coalescent Primary API" begin
        for sym in (:SCBridgeGuide, :build_sc_bridge_guide, :eval_sc_relhaz, :sc_to_fsmarkov_guide,
                    :SCSurrogateWorkspace, :sc_mgp_surrogate_loglik, :build_sc_da_surrogate,
                    :sc_mgp_laplace_fit, :sc_laplace_warmstart, :solvePikSC, :sc_colik, :glct_sc_loglik)
            @test isdefined(Phylodynamics, sym)
        end

        seir_m = make_seir_model(; destruct_to_R=true)
        t_sc = parse_mgp_newick(
            "(([&&PhyloPOMP type=sample]:0.8,[&&PhyloPOMP type=sample]:1.0)[&&PhyloPOMP type=node]:0.5," *
            "[&&PhyloPOMP type=sample]:1.2)[&&PhyloPOMP type=node]:0.3;";
            t0=0.0, time=2.0,
        )
        u0_sc = (S=270.0, E=15.0, I=15.0, R=0.0)
        p_sc = (β=1.0, σ=0.5, γ=0.3, ω=0.0, ψ=0.0, χ=0.05, pop=300.0)
        g_sc = build_sc_bridge_guide(seir_m, t_sc, u0_sc, p_sc)
        @test g_sc isa SCBridgeGuide
        r_sc = run_rb_pf(seir_m, t_sc, u0_sc, p_sc; Np=32, mode=:hybrid, sc_guide=g_sc, rng=StableRNG(9601))
        @test isfinite(r_sc.loglik)
        ll_sc = StochasticPhyloLogLik(seir_m, t_sc, u0_sc, p_sc, [:β]; Np=24, mode=:hybrid, use_sc_bridge=true, rng=StableRNG(9602))
        @test ll_sc.use_sc_bridge && isfinite(ll_sc([log(1.0)]))
        res_mif_sc = run_mif2(seir_m, t_sc, u0_sc, p_sc, [:β], [1.0]; Nmif=3, Np=24, rw_sd=0.1, auto_scale_rw_sd=true, mode=:hybrid, use_sc_bridge=true, n_eval=2, rng=StableRNG(9603))
        @test isfinite(res_mif_sc.eval_loglik)

        # Gemini 4 Carbon final review regressions:
        # (a) _mif2_logmeanexp_se avoids catastrophic cancellation when gap > 37 log-units
        lme_gap, se_gap = Phylodynamics._mif2_logmeanexp_se([-10.0, -60.0, -60.5, -61.0])
        @test isfinite(lme_gap) && isfinite(se_gap) && se_gap > 0.0
        # (b) run_mif2 preserves non-inferred skyline epoch variation even when fixed_params has that key
        sky_2ep = SkylineSchedule(seir_m, [1.0],
            [(β=1.4, σ=0.5, γ=0.3, ω=0.0, ψ=0.0, χ=0.05, pop=300.0),
             (β=0.4, σ=0.5, γ=0.3, ω=0.0, ψ=0.0, χ=0.05, pop=300.0)])
        r_sky_pres = run_mif2(seir_m, t_sc, u0_sc, p_sc, [:σ], [0.5];
                              skyline=sky_2ep, Nmif=2, Np=24, rw_sd=0.05, mode=:hybrid, n_eval=2, rng=StableRNG(9604))
        @test isfinite(r_sky_pres.eval_loglik)
        # (c) run_mif2 rejects overlap between infer_params and skyline_infer_params
        @test_throws ArgumentError run_mif2(seir_m, t_sc, u0_sc, p_sc, [:β], [1.0, 1.0];
                                            skyline=sky_2ep, skyline_infer_params=[:β => 1], Nmif=2, Np=16)
        # (d) run_mif2_multistart accepts PhyloTree with t0/tf kwargs
        pt_m = read_newick("((A:0.8,B:1.0):0.5,C:1.2):0.3;")
        lbdp_m2 = make_lbdp_model()
        ms_pt = run_mif2_multistart(lbdp_m2, pt_m, (I=1.0,), (μ=0.4, ψ=0.0, χ=0.3), [:λ], [[0.8], [1.4]];
                                    t0=0.0, tf=2.0, Nmif=3, Np=24, rw_sd=0.1, mode=:exact_jump, n_eval=2,
                                    parallel_starts=false, rng=StableRNG(9605))
        @test ms_pt isa MIF2MultiStartResult && isfinite(ms_pt.best.eval_loglik)
        # (e) run_cpm_pmmh validates 0 <= burnin < n_iter
        @test_throws ArgumentError run_cpm_pmmh(lbdp_m2, t_sc, (I=1.0,), (μ=0.4, ψ=0.0, χ=0.3), [:λ], [1.0],
                                                θ -> 0.0; n_iter=10, burnin=10, Np=16)

        # Codex (gpt-6.2-astra) review regressions:
        # (f) run_rb_pf likelihood is invariant to workspace capacity (ws.Np >= Np), sorted or unsorted
        t_one = parse_mgp_newick("[&&PhyloPOMP type=sample]:1.0;"; t0=0.0, time=1.0)
        p_one = (λ=0.0, μ=0.0, ψ=1.0, χ=0.0)
        ws16 = RBParticleFilterWorkspace(lbdp_m2, t_one, 16)
        ws64 = RBParticleFilterWorkspace(lbdp_m2, t_one, 64)
        for m_mode in (:exact_jump, :cle), sr in (false, true)
            r_16 = run_rb_pf(lbdp_m2, t_one, (I=1.0,), p_one; Np=16, mode=m_mode, sort_resample=sr, workspace=ws16, rng=StableRNG(9701))
            r_64 = run_rb_pf(lbdp_m2, t_one, (I=1.0,), p_one; Np=16, mode=m_mode, sort_resample=sr, workspace=ws64, rng=StableRNG(9701))
            @test r_16.loglik == r_64.loglik
        end
        # (g) sc_mgp_surrogate_loglik resolves narrow skyline epochs even at coarse n_grid=3
        sky_narrow = SkylineSchedule(lbdp_m2, [0.1, 0.12], [p_one, merge(p_one, (ψ=101.0,)), p_one])
        ll_g3 = sc_mgp_surrogate_loglik(lbdp_m2, t_one, (I=1.0,), p_one; skyline=sky_narrow, n_grid=3)
        ll_g1001 = sc_mgp_surrogate_loglik(lbdp_m2, t_one, (I=1.0,), p_one; skyline=sky_narrow, n_grid=1001)
        @test isapprox(ll_g3, -3.0; atol=1e-9)
        @test isapprox(ll_g3, ll_g1001; atol=1e-9)
        # (h) build_sc_da_surrogate handles extreme log-parameters without InexactError
        f_ext = build_sc_da_surrogate(lbdp_m2, t_one, (I=1.0,), p_one, [:λ])
        @test f_ext([60.0]) isa Float64
        # (i) run_exact_da_pmmh preserves exact detailed balance when Stage-1 collapse prob depends on theta
        rng_col = StableRNG(9702)
        surr_col = x -> (x[1] < 0.0 && rand(rng_col) < 0.75) ? -Inf : 0.0
        ex_flat = x -> 0.0
        lp_unif_log = θ -> (exp(-1.0) <= θ[1] <= exp(1.0)) ? -log(θ[1]) : -Inf
        res_da_bal = run_exact_da_pmmh(surr_col, ex_flat, [:θ], [1.0], lp_unif_log;
                                       n_iter=6000, burnin=500, warmup_surrogate=0, K=2, proposal_sd=0.8,
                                       refresh_u1=true, rng=StableRNG(9703))
        frac_neg = mean(res_da_bal.log_chain[501:end, 1] .< 0.0)
        @test 0.44 < frac_neg < 0.56
        # (j) colik_pik_fgy and ace reject unknown/obsolete likelihood symbols
        bdt_v = DatedTree(
            read_newick("((A_1:1.0,B_1:1.0):1.0,(C_2:1.0,D_2:1.0):1.0);");
            sampleTimes=[2.0, 2.0, 2.0, 2.0],
            sampleStates=[1.0 0.0; 1.0 0.0; 0.0 1.0; 0.0 1.0],
            demes=["1", "2"],
        )
        tfgy_v = TFGY([2.0, 0.0], [zeros(2, 2), zeros(2, 2)], [zeros(2, 2), zeros(2, 2)],
                      [[10.0, 10.0], [10.0, 10.0]], [[0.0, 0.0], [0.0, 0.0]], ["1", "2"])
        @test_throws ArgumentError colik_pik_fgy(bdt_v, tfgy_v; likelihood=:MASCOT)
        @test_throws ArgumentError colik_pik_fgy(bdt_v, tfgy_v; likelihood=:BOGUS)
        @test_throws ArgumentError ace(bdt_v, tfgy_v; likelihood=:MASCOT)
    end


    @testset "11. Direct MGP Array Builder, m>1 Workspace Rebinding, Seeded PF & Split SC Surrogate" begin
        # Direct builder parity with parse_mgp_newick (including typed SA collapse)
        nwk = "(([&&PhyloPOMP type=sample deme=E]:1.0,[&&PhyloPOMP type=sample deme=I]:1.5)[&&PhyloPOMP type=node]:0.5,([&&PhyloPOMP type=sample deme=I]:0.0,[&&PhyloPOMP type=sample deme=E]:2.0)[&&PhyloPOMP type=node]:1.0)[&&PhyloPOMP type=node]:0.4;"
        t_nwk = parse_mgp_newick(nwk; t0=0.0, time=4.0, deme_names=["E", "I"])
        parent = [6, 6, 7, 7, 0, 5, 5]
        children = [Int[], Int[], Int[], Int[], [6, 7], [1, 2], [3, 4]]
        ntimes = [1.9, 2.4, 1.4, 3.4, 0.4, 0.9, 1.4]
        tdemes = [1, 2, 2, 1]
        t_arr = mgp_tree_from_arrays(parent, children, ntimes; t0=0.0, tf=4.0, root_stem=true, tip_demes=tdemes, n_tips=4, strict_bounds=true)
        @test length(t_arr.events) == length(t_nwk.events)
        @test t_arr.n_inline == 1 && t_arr.n_branches == 2 && t_arr.n_terminal == 3
        for (e1, e2) in zip(t_arr.events, t_nwk.events)
            @test e1.type == e2.type
            @test isapprox(e1.tbeg, e2.tbeg; atol=1e-12)
            @test isapprox(e1.tend, e2.tend; atol=1e-12)
            @test e1.deme_hint == e2.deme_hint
        end
        @test_throws ArgumentError mgp_tree_from_arrays(parent, children, ntimes; t0=0.0, tf=3.0, strict_bounds=true)

        # Explicit-n0 zero-alloc lbdp_exact_loglik parity
        ll1, _ = lbdp_exact(t_arr; λ=1.2, μ=0.4, ψ=0.15, χ=0.05, n0=1)
        ll2 = lbdp_exact_loglik(t_arr; λ=1.2, μ=0.4, ψ=0.15, χ=0.05, n0=1)
        @test isapprox(ll1, ll2; atol=1e-12)

        # Multi-deme (m=2) workspace reuse across differing topologies with identical event count (no OOB!)
        seir = make_seir_model()
        u0 = pack_state(seir, (S=500.0, E=5.0, I=10.0, R=0.0))
        pv = pack_params(seir, (β=1.5, σ=0.8, γ=0.4, ω=0.0, ψ=0.1, χ=0.05, pop=515.0))
        t_cat = mgp_tree_from_arrays([5, 6, 7, 7, 0, 5, 6], [Int[], Int[], Int[], Int[], [1, 6], [2, 7], [3, 4]], [1.0, 2.0, 3.0, 3.5, 0.5, 1.5, 2.5]; t0=0.0, tf=4.0, n_tips=4)
        t_bal = mgp_tree_from_arrays([6, 6, 7, 7, 0, 5, 5], [Int[], Int[], Int[], Int[], [6, 7], [1, 2], [3, 4]], [3.5, 3.6, 3.7, 3.8, 0.5, 1.0, 1.2]; t0=0.0, tf=4.0, n_tips=4)
        @test length(t_cat.events) == length(t_bal.events) && t_bal.max_slots > t_cat.max_slots
        ws = RBParticleFilterWorkspace(seir, t_cat, 64)
        ll_c1, ws = pf_loglik_seeded!(ws, seir, t_cat, u0, pv, UInt64(42); Np=64, mode=:exact_jump)
        ll_b1, ws = pf_loglik_seeded!(ws, seir, t_bal, u0, pv, UInt64(42); Np=64, mode=:exact_jump)
        ll_c2, ws = pf_loglik_seeded!(ws, seir, t_cat, u0, pv, UInt64(42); Np=64, mode=:exact_jump)
        ll_b2, ws = pf_loglik_seeded!(ws, seir, t_bal, u0, pv, UInt64(42); Np=64, mode=:exact_jump)
        @test isfinite(ll_c1) && isfinite(ll_b1)
        @test ll_c1 === ll_c2 && ll_b1 === ll_b2

        # Split SC surrogate matches full sc_mgp_surrogate_loglik bit-identically
        sc_ws = SCSurrogateWorkspace(seir, 6; n_grid=129)
        ok, Λ = sc_prepare_demography!(sc_ws, seir, u0, pv, 0.0, 4.0)
        @test ok
        @test sc_mgp_surrogate_tree_pass(sc_ws, seir, t_cat, pv, Λ) === sc_mgp_surrogate_loglik(seir, t_cat, u0, pv; workspace=sc_ws)
        @test sc_mgp_surrogate_tree_pass(sc_ws, seir, t_bal, pv, Λ) === sc_mgp_surrogate_loglik(seir, t_bal, u0, pv; workspace=sc_ws)
    end


    @testset "12. Phase 3: Prefix-Checkpointed PF, Exact-Jump MNRM CRN & Case/Rho SC Surrogate" begin
        lbdp = make_lbdp_model()
        u0 = pack_state(lbdp, (I=1.0,))
        pv = pack_params(lbdp, (λ=0.9, μ=0.3, ψ=0.2, χ=0.1))
        t1 = mgp_tree_from_arrays([6, 6, 7, 7, 0, 5, 5], [Int[], Int[], Int[], Int[], [6, 7], [1, 2], [3, 4]], [2.0, 2.5, 3.2, 4.2, 0.8, 1.4, 2.8]; t0=0.0, tf=5.0, n_tips=4)
        # Move only the shallowest internal node (node 7: 2.8 -> 2.95)
        t2 = mgp_tree_from_arrays([6, 6, 7, 7, 0, 5, 5], [Int[], Int[], Int[], Int[], [6, 7], [1, 2], [3, 4]], [2.0, 2.5, 3.2, 4.2, 0.8, 1.4, 2.95]; t0=0.0, tf=5.0, n_tips=4)

        ll1, ws, ck1, k0 = pf_loglik_prefix!(nothing, nothing, lbdp, t1, u0, pv, UInt64(101); Np=128, mode=:exact_jump)
        @test k0 == 0 && isfinite(ll1)
        ll2_p, ws, ck2, kr = pf_loglik_prefix!(ws, ck1, lbdp, t2, u0, pv, UInt64(202); Np=128, mode=:exact_jump)
        @test kr >= 2 && isfinite(ll2_p)
        ll2_f, _, _, kf = pf_loglik_prefix!(ws, nothing, lbdp, t2, u0, pv, UInt64(202); Np=128, mode=:exact_jump, force_full_replay=true, override_event_seeds=ck2.event_seeds)
        @test kf == 0 && ll2_p === ll2_f
        @test pf_prefix_match_index(ck1, t2, u0, pv, 128, :exact_jump) == pf_prefix_match_index(ck2, t1, u0, pv, 128, :exact_jump)

        # MNRM exact-jump CRN unbiasedness & positive correlation
        ll_ex = lbdp_exact_loglik(t1; λ=0.9, μ=0.3, ψ=0.2, χ=0.1, n0=1)
        pv2 = pack_params(lbdp, (λ=0.93, μ=0.3, ψ=0.2, χ=0.1))
        rng_c = StableRNG(777)
        ratios = Float64[]; v1 = Float64[]; v2 = Float64[]
        for i in 1:60
            c1 = ExactJumpCRNNoise(96, length(t1.events), length(lbdp.reactions); max_jumps=16, rng=rng_c)
            c2 = propose_correlated_ssa_noise(c1, 0.98, rng_c)
            r1 = run_rb_pf(lbdp, t1, u0, pv; Np=96, mode=:exact_jump, ssa_crn=c1, rng=StableRNG(i))
            r2 = run_rb_pf(lbdp, t1, u0, pv2; Np=96, mode=:exact_jump, ssa_crn=c2, rng=StableRNG(i + 5000))
            push!(ratios, isfinite(r1.loglik) ? exp(r1.loglik - ll_ex) : 0.0)
            if isfinite(r1.loglik) && isfinite(r2.loglik)
                push!(v1, r1.loglik); push!(v2, r2.loglik)
            end
        end
        @test abs(mean(ratios) - 1.0) < 3.5 * (std(ratios) / sqrt(length(ratios))) + 0.06
        @test cor(v1, v2) > 0.45

        # Case-count & rho-pulse deterministic surrogate terms
        sir = make_sir_model()
        u0_s = pack_state(sir, (S=199.0, I=1.0, R=0.0))
        pv_s = pack_params(sir, (β=1.2, γ=0.3, ψ=0.15, χ=0.05, pop=200.0))
        cd = CaseCountData([1.0, 2.5, 4.0], [5, 18]; reporting_rate=0.5, obs_model=:poisson, count_role=ROLE_TRANSMISSION)
        rp = [RhoSamplePulse(4.2, [0.25]; destructive=false)]
        s0 = sc_mgp_surrogate_loglik(sir, t1, u0_s, pv_s)
        sc = sc_mgp_surrogate_loglik(sir, t1, u0_s, pv_s; case_data=cd)
        sr = sc_mgp_surrogate_loglik(sir, t1, u0_s, pv_s; rho_pulses=rp)
        @test isfinite(s0) && isfinite(sc) && isfinite(sr)
        @test sc != s0 && sr != s0
    end


    @testset "13. Four Holes: Bidirectional CLE, m>=3 Trinomial DP, :adaptive, Doob :discrete & m>1 Causal Prefix" begin
        # Hole 4: Bidirectional mid-interval CLE <-> exact_jump switching on epidemic fade-out
        sir = make_sir_model()
        u0_fade = pack_state(sir, (S=50.0, I=40.0, R=10.0))
        pv_fade = pack_params(sir, (β=0.1, γ=1.0, ψ=0.05, χ=0.0, pop=100.0))
        t_fade = parse_mgp_newick("(A:3.0):0.5;"; t0=0.0, time=3.5)
        r_ex = run_rb_pf(sir, t_fade, u0_fade, pv_fade; Np=256, mode=:exact_jump, rng=StableRNG(401))
        r_hy = run_rb_pf(sir, t_fade, u0_fade, pv_fade; Np=256, mode=:hybrid, hybrid_threshold=25.0, rng=StableRNG(402))
        @test isfinite(r_ex.loglik) && isfinite(r_hy.loglik)
        @test r_hy.diagnostics.n_hybrid_handoffs > 0
        @test r_hy.diagnostics.n_cle_clips == 0
        @test abs(r_hy.loglik - r_ex.loglik) < 0.8

        # Hole 2: Exact m=3 trinomial binding-capacity DP vs brute-force 3^ℓ enumeration
        rng_m3 = StableRNG(2026)
        max_err_ll = 0.0
        max_err_q = 0.0
        for is_trans in (true, false)
            for trial in 1:40
                n_act = rand(rng_m3, 2:5)
                Q0 = rand(rng_m3, 3, n_act)
                for j in 1:n_act; Q0[:, j] ./= sum(Q0[:, j]); end
                ns = Float64(rand(rng_m3, is_trans ? (1:3) : (0:2)))
                nd = Float64(rand(rng_m3, 1:3))
                alllins = collect(1:n_act)
                # Brute-force 3^n_act enumeration
                ks, kd = 1, 2
                ns_cap = floor(Int, ns); nd_cap = floor(Int, nd)
                W_bf = 0.0
                Q_bf = zeros(Float64, 3, n_act)
                st_c = ones(Int, n_act)
                for _ in 1:(3^n_act)
                    prob = 1.0
                    ls = 0; ld = 0
                    for j in 1:n_act
                        dj = st_c[j]
                        prob *= Q0[dj, j]
                        dj == ks && (ls += 1)
                        dj == kd && (ld += 1)
                    end
                    if is_trans
                        # Stay: ls <= ns_cap, ld <= nd_cap - 1, weight (nd - ld)/nd
                        if ls <= ns_cap && ld <= nd_cap - 1
                            w = prob * (nd - ld) / nd
                            W_bf += w
                            for j in 1:n_act; Q_bf[st_c[j], j] += w; end
                        end
                        # Switch: one lineage in ks -> kd; pre-jump ls <= ns_cap, ld <= nd_cap - 1
                        if ls >= 1 && ls <= ns_cap && ld <= nd_cap - 1
                            w_sw_each = prob * (ns - (ls - 1)) / (nd * ns)
                            W_bf += ls * w_sw_each
                            for j in 1:n_act
                                if st_c[j] == ks
                                    Q_bf[kd, j] += w_sw_each
                                    Q_bf[ks, j] += (ls - 1) * w_sw_each
                                else
                                    Q_bf[st_c[j], j] += ls * w_sw_each
                                end
                            end
                        end
                    else
                        # Migration ks -> kd: stay needs ls <= ns_cap, ld <= nd_cap - 1
                        if ls <= ns_cap && ld <= nd_cap - 1
                            w = prob * (nd - ld) / nd
                            W_bf += w
                            for j in 1:n_act; Q_bf[st_c[j], j] += w; end
                        end
                        # Switch: one lineage in ks -> kd; pre-jump ls <= ns_cap + 1, ld <= nd_cap - 1
                        if ls >= 1 && ls <= ns_cap + 1 && ld <= nd_cap - 1
                            w_sw_each = prob / nd
                            W_bf += ls * w_sw_each
                            for j in 1:n_act
                                if st_c[j] == ks
                                    Q_bf[kd, j] += w_sw_each
                                    Q_bf[ks, j] += (ls - 1) * w_sw_each
                                else
                                    Q_bf[st_c[j], j] += ls * w_sw_each
                                end
                            end
                        end
                    end
                    for j in 1:n_act
                        st_c[j] += 1
                        st_c[j] <= 3 && break
                        st_c[j] = 1
                    end
                end
                Q_dp = copy(Q0)
                ll_dp = Phylodynamics._rb_trinomial_jump_mge3!(Q_dp, is_trans, ks, kd, ns, nd, alllins, 3)
                if W_bf > 0.0
                    max_err_ll = max(max_err_ll, abs(ll_dp - log(W_bf)))
                    Q_bf ./= W_bf
                    max_err_q = max(max_err_q, maximum(abs.(Q_dp .- Q_bf)))
                else
                    @test !isfinite(ll_dp)
                end
            end
        end
        @test max_err_ll < 1e-12
        @test max_err_q < 1e-12

        # Hole 1A & 1B: :adaptive default in :hybrid, Doob-twisted :discrete & :adaptive exactness on N=6 SEIR
        seir = make_seir_model()
        u0_s = pack_state(seir, (S=500.0, E=5.0, I=10.0, R=0.0))
        pv_s = pack_params(seir, (β=1.5, σ=0.8, γ=0.4, ω=0.0, ψ=0.1, χ=0.05, pop=515.0))
        t_s1 = mgp_tree_from_arrays([6, 6, 7, 7, 0, 5, 5], [Int[], Int[], Int[], Int[], [6, 7], [1, 2], [3, 4]], [2.2, 2.7, 3.2, 3.8, 0.5, 1.2, 2.4]; t0=0.0, tf=4.0, n_tips=4)
        t_s2 = mgp_tree_from_arrays([6, 6, 7, 7, 0, 5, 5], [Int[], Int[], Int[], Int[], [6, 7], [1, 2], [3, 4]], [2.2, 2.7, 3.2, 3.8, 0.5, 1.2, 2.55]; t0=0.0, tf=4.0, n_tips=4)
        r_hy_def = run_rb_pf(seir, t_s1, u0_s, pv_s; Np=128, mode=:hybrid, rng=StableRNG(101))
        @test occursin("hybrid_adaptive", r_hy_def.method)
        @test isfinite(r_hy_def.loglik)
        r_ad_ex = run_rb_pf(seir, t_s1, u0_s, pv_s; Np=128, mode=:exact_jump, lineage_mode=:adaptive, rng=StableRNG(102))
        r_ds_tw = run_rb_pf(seir, t_s1, u0_s, pv_s; Np=128, mode=:exact_jump, lineage_mode=:discrete, discrete_guide_strength=1.0, rng=StableRNG(103))
        @test isfinite(r_ad_ex.loglik) && isfinite(r_ds_tw.loglik)
        @test_throws ArgumentError run_rb_pf(seir, t_s1, u0_s, pv_s; Np=32, mode=:cle, lineage_mode=:adaptive)

        # Hole 3A: Multi-deme (m=2 SEIR) causal prefix checkpointing (bit-identical & symmetric)
        for lm in (:adaptive, :discrete, :marginal)
            ll1, ws, ck1, k0 = pf_loglik_prefix!(nothing, nothing, seir, t_s1, u0_s, pv_s, UInt64(301);
                                                 Np=96, mode=:exact_jump, lineage_mode=lm, guide_mode=:causal, warn_bk=false)
            @test k0 == 0 && isfinite(ll1)
            ll2_p, ws, ck2, kr = pf_loglik_prefix!(ws, ck1, seir, t_s2, u0_s, pv_s, UInt64(302);
                                                   Np=96, mode=:exact_jump, lineage_mode=lm, guide_mode=:causal, warn_bk=false)
            @test kr >= 2 && isfinite(ll2_p)
            ll2_f, _, _, kf = pf_loglik_prefix!(ws, nothing, seir, t_s2, u0_s, pv_s, UInt64(302);
                                                Np=96, mode=:exact_jump, lineage_mode=lm, guide_mode=:causal, warn_bk=false,
                                                force_full_replay=true, override_event_seeds=ck2.event_seeds)
            @test kf == 0 && ll2_p === ll2_f
            @test pf_prefix_match_index(ck1, t_s2, u0_s, pv_s, 96, :exact_jump; lineage_mode=lm, guide_mode=:causal) ==
                  pf_prefix_match_index(ck2, t_s1, u0_s, pv_s, 96, :exact_jump; lineage_mode=lm, guide_mode=:causal)
        end

        # General-purpose simulate_mgp_tree & mgp_exact_loglik oracle
        t_or = parse_mgp_newick("([&&PhyloPOMP type=sample]:0.5,[&&PhyloPOMP type=sample]:0.8)[&&PhyloPOMP type=node]:0.4;"; t0=0.0, time=1.2)
        u0_or = (S=4.0, E=1.0, I=1.0, R=0.0)
        par_or = (β=2.5, σ=1.2, γ=0.8, ω=0.0, pop=6.0, ψ=0.0, χ=0.5)
        ll_or = mgp_exact_loglik(seir, t_or, u0_or, par_or)
        @test isapprox(ll_or, -2.485373284030341; atol=1e-10)

        lbdp_m = make_lbdp_model()
        t_sa = parse_mgp_newick("(([&&PhyloPOMP type=sample]:0.0,[&&PhyloPOMP type=sample]:0.6)[&&PhyloPOMP type=node]:0.5,[&&PhyloPOMP type=sample]:0.9)[&&PhyloPOMP type=node]:0.4;"; t0=0.0, time=1.6)
        @test_throws ArgumentError mgp_exact_loglik(lbdp_m, t_sa, (I=1.0,), (λ=0.9, μ=0.4, ψ=0.25, χ=0.15))
        ll_lbdp_me = mgp_exact_loglik(lbdp_m, t_sa, (I=1.0,), (λ=0.9, μ=0.4, ψ=0.25, χ=0.15); max_pop=25)
        ll_lbdp_an = lbdp_exact_loglik(t_sa; λ=0.9, μ=0.4, ψ=0.25, χ=0.15, n0=1)
        @test isapprox(ll_lbdp_me, ll_lbdp_an; atol=1e-4)

        sim_seir = simulate_mgp_tree(seir, (S=79.0, E=0.0, I=1.0, R=0.0),
                                     (β=1.6, σ=0.6, γ=0.35, ω=0.0, ψ=0.0, χ=0.20, pop=80.0), (0.0, 10.0);
                                     min_tips=8, max_tips=25, rng=StableRNG(501))
        @test 8 <= sim_seir.n_tips <= 25
        @test sim_seir.tree isa PhyloTree
        @test isfinite(run_rb_pf(seir, sim_seir.mgp, (S=79.0, E=0.0, I=1.0, R=0.0),
                                 (β=1.6, σ=0.6, γ=0.35, ω=0.0, ψ=0.0, χ=0.20, pop=80.0);
                                 Np=64, mode=:exact_jump, lineage_mode=:adaptive, rng=StableRNG(502)).loglik)

        sim_lbdp = simulate_mgp_tree(lbdp_m, (I=1.0,), (λ=0.9, μ=0.3, ψ=0.3, χ=0.1), (0.0, 5.0);
                                     min_tips=4, max_tips=20, rng=StableRNG(503))
        @test isfinite(lbdp_exact_loglik(sim_lbdp.mgp; λ=0.9, μ=0.3, ψ=0.3, χ=0.1, n0=1))

        rp_sim = [RhoSamplePulse(6.0, [0.0, 0.4]; destructive=false)]
        sim_rho = simulate_mgp_tree(seir, (S=198.0, E=0.0, I=2.0, R=0.0),
                                    (β=1.5, σ=0.6, γ=0.3, ω=0.0, ψ=0.0, χ=0.0, pop=200.0), (0.0, 6.0);
                                    rho_pulses=rp_sim, min_tips=4, max_tips=50, rng=StableRNG(504))
        @test sim_rho.n_tips >= 4 && isapprox(sim_rho.max_tip_time, 6.0; atol=1e-12)
    end

end

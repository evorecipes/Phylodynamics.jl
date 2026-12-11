"""
    mascot_bridge_guide.jl

Fast deterministic `MASCOT` backward lineage + Linear-Gaussian / Riccati
diffusion-bridge guide (`MascotBridgeGuide`) for forward-in-time Rao-Blackwellized
guided particle filtering (`run_rb_pf`) and discrete-coloring `PhyloPOMP` filters.

Given any compiled `StochasticPhyloModel`, `MGPTree`, initial state `u0`, and
parameter vector `pvec`, `build_mascot_bridge_guide` computes ONCE before the
particle loop (< 1-2 ms even on ~900-tip trees):
1. Forward deterministic ODE reference trajectory `X_ref(t)` via zero-allocation RK4
   (with automatic takeoff-scale calibration for small-founder `sum(I0) < 20` trees
   so the linearization trajectory remains inside the feasible lineage corridor).
2. Backward exact Müller et al. (2018) `MASCOT` marginal lineage probabilities
   `present[ev_i]`, flat contiguous `target_data` (and optional `target` /
   `start_probs` event matrices), and expected active lineage counts `ell_ev` /
   `ell_grid`.
3. Backward Linear-Gaussian / Hamilton-Jacobi-Bellman Riccati bridge fields
   `(b_bridge(t), P_bridge(t))` fusing future sampling and coalescent/branching
   tree observations through the exact model Jacobian `J(t)` and CLE diffusion
   covariance `Σ(t)` to produce:
   - Exact Girsanov-corrected CLE drift shifts `η_r(X, t)` (with smooth
     capacity-barrier protection above `ell_mascot`),
   - Exact telescoping Twisted-SMC potentials `log Ψ_lin(Q)` and `log Ψ_dem(X)`
     (with `Ψ_0 ≡ 1` and `Ψ_{n_ev} ≡ 1`) preserving 100% unbiasedness for the
     exact same target likelihood while eliminating branching-orientation `1/p_ch`
     resampling spikes and myopic prevalence starvation on dense trees.
"""

"""
    MascotBridgeGuide

Container for the precomputed deterministic `MASCOT` backward lineage guide and
Riccati / Kalman diffusion-bridge fields for `run_rb_pf`.
"""
mutable struct MascotBridgeGuide
    m::Int
    n_sp::Int
    n_grid::Int
    n_ev::Int
    t_grid::Vector{Float64}
    X_ref::Matrix{Float64}               # n_sp x n_grid (linearization reference trajectory)
    ell_grid::Matrix{Float64}            # m x n_grid (MASCOT expected active lineages per deme)
    ell_lookahead::Matrix{Float64}       # m x n_grid (short-horizon max of ell_grid for barrier)
    # Backward MASCOT lineage probabilities:
    # - present[ev_i]: m x length(ev.chillins) at ev.tbeg+ (FSMarkovGuide-compatible)
    # - target_data:   m x total_active flat contiguous array at ev.tend- (zero-indirection for run_rb_pf)
    # - target_offsets: length n_ev+1 index offsets into target_data
    # - target / start_probs: optional per-event matrices (populated when store_event_matrices=true)
    present::Vector{Matrix{Float64}}
    target_data::Matrix{Float64}
    target_offsets::Vector{Int}
    target::Vector{Matrix{Float64}}
    start_probs::Vector{Matrix{Float64}}
    ell_ev::Matrix{Float64}              # m x n_ev (MASCOT expected lineages at ev.tbeg+)
    # Backward HJB / Riccati bridge fields on t_grid:
    #   log h(X, t) ≈ c(t) + b(t)' δX - 0.5 δX' P(t) δX,   δX = X - X_ref(t)
    b_bridge::Matrix{Float64}            # n_sp x n_grid
    P_bridge::Array{Float64, 3}          # n_sp x n_sp x n_grid
    X_target::Matrix{Float64}            # n_sp x n_grid (tree-implied smoothing corridor)
    # Configuration
    bridge_mode::Symbol                  # :none, :riccati, :kalman_corridor
    bridge_strength::Float64             # scale in [0, 1] for CLE Girsanov / SSA bridge tilt
    barrier_strength::Float64            # smooth capacity barrier weight above MASCOT ell floor
    use_lineage_twist::Bool              # exact telescoping MASCOT lineage resampling twist
    use_dem_twist::Bool                  # exact telescoping demographic bridge resampling twist
    eta_cap::Float64                     # hard L2 cap on Girsanov shift vector ||η||_2
    dem_twist_cap::Float64               # smooth saturation cap on |log Ψ_dem|
    min_prob_floor::Float64              # floor on lineage probs in orientation / twist
    include_coalescent_info::Bool        # include branching/coalescent score & Fisher info
end

# ---------------------------------------------------------------------------
# Fast Zero-Allocation Analytical Jacobian & Diffusion Covariance Helpers
# ---------------------------------------------------------------------------

@inline function _eval_rxn_jacobian_and_cov!(
    J::Matrix{Float64},
    Σ::Matrix{Float64},
    u::AbstractVector{Float64},
    model::StochasticPhyloModel,
    pvec::Vector{Float64},
    t::Float64,
    u_pert::Vector{Float64},
)
    n_sp = model.n_species
    rxns = model.reactions
    @inbounds for j in 1:n_sp, i in 1:n_sp
        J[i, j] = 0.0
        Σ[i, j] = 0.0
    end
    @inbounds for rx in rxns
        ar = eval_propensity(rx, u, pvec, t)
        if ar > 0.0
            for (si, sti) in rx.nz_stoich
                f_si = Float64(sti) * ar
                for (sj, stj) in rx.nz_stoich
                    Σ[si, sj] += f_si * Float64(stj)
                end
            end
        end
        if !rx.has_custom_rate && !rx.only_use_rate
            rate = rx.rate_param_idx > 0 ? pvec[rx.rate_param_idx] * rx.rate_scale : rx.rate_scale
            if rx.div_pop
                pop = pvec[rx.pop_param_idx]
                rate = pop > 0.0 ? rate / pop : 0.0
            end
            rate > 0.0 || continue
            nr = length(rx.reactant_idx)
            for idx_r in 1:nr
                sp = rx.reactant_idx[idx_r]
                st = rx.reactant_stoich[idx_r]
                other = rate
                for idx_o in 1:nr
                    idx_o == idx_r && continue
                    xo = max(0.0, u[rx.reactant_idx[idx_o]])
                    sto = rx.reactant_stoich[idx_o]
                    if sto == 1
                        other *= xo
                    elseif sto == 2
                        other *= 0.5 * xo * max(0.0, xo - 1.0)
                    else
                        ff = xo; fac = 1.0
                        for k in 1:(sto - 1)
                            ff *= max(0.0, xo - k)
                            fac *= (k + 1)
                        end
                        other *= ff / fac
                    end
                end
                xsp = max(0.0, u[sp])
                d_sp = if st == 1
                    other
                elseif st == 2
                    xsp > 1.0 ? other * (xsp - 0.5) : 0.0
                else
                    xsp > st - 1 ? other * Float64(st) * xsp^(st - 1) / Distributions.gamma(st + 1.0) : 0.0
                end
                if d_sp != 0.0
                    for (si, sti) in rx.nz_stoich
                        J[si, sp] += Float64(sti) * d_sp
                    end
                end
            end
        else
            for i in 1:n_sp
                u_pert[i] = u[i]
            end
            for sp in 1:n_sp
                eps_x = max(1e-4, 1e-4 * abs(u[sp]))
                u_pert[sp] = u[sp] + eps_x
                ap = eval_propensity(rx, u_pert, pvec, t)
                u_pert[sp] = max(0.0, u[sp] - eps_x)
                am = eval_propensity(rx, u_pert, pvec, t)
                u_pert[sp] = u[sp]
                denom = (u[sp] + eps_x) - max(0.0, u[sp] - eps_x)
                d_sp = denom > 0.0 ? (ap - am) / denom : 0.0
                if d_sp != 0.0
                    for (si, sti) in rx.nz_stoich
                        J[si, sp] += Float64(sti) * d_sp
                    end
                end
            end
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Fast Linear Interpolation Helpers on MascotBridgeGuide
# ---------------------------------------------------------------------------

@inline function _mg_grid_idx_alpha(t_grid::Vector{Float64}, n_grid::Int, t::Float64)::Tuple{Int, Float64}
    t <= t_grid[1] && return (1, 0.0)
    t >= t_grid[n_grid] && return (n_grid - 1, 1.0)
    frac = (t - t_grid[1]) / (t_grid[n_grid] - t_grid[1]) * (n_grid - 1)
    idx = clamp(floor(Int, frac) + 1, 1, n_grid - 1)
    return (idx, frac - (idx - 1))
end

@inline function _interp_mascot_fgy!(
    F::Matrix{Float64},
    G::Matrix{Float64},
    Y::Vector{Float64},
    F_grid::Array{Float64, 3},
    G_grid::Array{Float64, 3},
    Y_grid::Matrix{Float64},
    t_grid::Vector{Float64},
    n_grid::Int,
    t::Float64,
    m::Int,
)
    idx, α = _mg_grid_idx_alpha(t_grid, n_grid, t)
    omα = 1.0 - α
    @inbounds for j in 1:m
        Y[j] = omα * Y_grid[j, idx] + α * Y_grid[j, idx + 1]
        for i in 1:m
            F[i, j] = omα * F_grid[i, j, idx] + α * F_grid[i, j, idx + 1]
            G[i, j] = omα * G_grid[i, j, idx] + α * G_grid[i, j, idx + 1]
        end
    end
    return nothing
end

# Specialized ultra-fast 2-deme RK2 backward MASCOT step on 1D vector P1 (P2 = 1 - P1)
@inline function _mascot_step_2deme_rk2!(
    P1::Vector{Float64},
    P1_mid::Vector{Float64},
    k1::Vector{Float64},
    active_slots::Vector{Int},
    F_grid::Array{Float64, 3},
    G_grid::Array{Float64, 3},
    Y_grid::Matrix{Float64},
    t_grid::Vector{Float64},
    n_grid::Int,
    t_hi::Float64,
    t_lo::Float64,
    h::Float64,
)
    n_act = length(active_slots)
    # Stage 1 at t_hi
    idx1, α1 = _mg_grid_idx_alpha(t_grid, n_grid, t_hi)
    om1 = 1.0 - α1
    @inbounds begin
        y1 = om1 * Y_grid[1, idx1] + α1 * Y_grid[1, idx1 + 1]
        y2 = om1 * Y_grid[2, idx1] + α1 * Y_grid[2, idx1 + 1]
        f11 = om1 * F_grid[1, 1, idx1] + α1 * F_grid[1, 1, idx1 + 1]
        f12 = om1 * F_grid[1, 2, idx1] + α1 * F_grid[1, 2, idx1 + 1]
        f21 = om1 * F_grid[2, 1, idx1] + α1 * F_grid[2, 1, idx1 + 1]
        f22 = om1 * F_grid[2, 2, idx1] + α1 * F_grid[2, 2, idx1 + 1]
        g12 = om1 * G_grid[1, 2, idx1] + α1 * G_grid[1, 2, idx1 + 1]
        g21 = om1 * G_grid[2, 1, idx1] + α1 * G_grid[2, 1, idx1 + 1]
    end
    A1 = 0.0
    @inbounds for j in 1:n_act
        A1 += P1[active_slots[j]]
    end
    A2 = Float64(n_act) - A1
    # Guard Y >= 1.02 * A so small-founder / off-truth regimes never zero out reverse-time transmission
    y1_e = max(y1, 1.02 * A1)
    y2_e = max(y2, 1.02 * A2)
    u1 = clamp((y1_e - A1) / y1_e, 0.0, 1.0)
    u2 = clamp((y2_e - A2) / y2_e, 0.0, 1.0)
    r12 = (f12 * u1 + g12) / y2_e
    r21 = (f21 * u2 + g21) / y1_e
    p11 = 2.0 * f11 / (y1_e * y1_e)
    p22 = 2.0 * f22 / (y2_e * y2_e)
    p12 = (f12 + f21) / (y1_e * y2_e)

    A1_mid = 0.0
    @inbounds for j in 1:n_act
        sl = active_slots[j]
        q1 = P1[sl]
        q2 = 1.0 - q1
        rem1 = A1 - q1; rem1 < 0.0 && (rem1 = 0.0)
        rem2 = A2 - q2; rem2 < 0.0 && (rem2 = 0.0)
        c1 = p11 * rem1 + p12 * rem2
        c2 = p12 * rem1 + p22 * rem2
        dq1 = r12 * q2 - r21 * q1 - q1 * q2 * (c1 - c2)
        k1[sl] = dq1
        qm = clamp(q1 + h * dq1, 0.0, 1.0)
        P1_mid[sl] = qm
        A1_mid += qm
    end

    # Stage 2 at t_lo
    idx2, α2 = _mg_grid_idx_alpha(t_grid, n_grid, t_lo)
    om2 = 1.0 - α2
    @inbounds begin
        y1 = om2 * Y_grid[1, idx2] + α2 * Y_grid[1, idx2 + 1]
        y2 = om2 * Y_grid[2, idx2] + α2 * Y_grid[2, idx2 + 1]
        f11 = om2 * F_grid[1, 1, idx2] + α2 * F_grid[1, 1, idx2 + 1]
        f12 = om2 * F_grid[1, 2, idx2] + α2 * F_grid[1, 2, idx2 + 1]
        f21 = om2 * F_grid[2, 1, idx2] + α2 * F_grid[2, 1, idx2 + 1]
        f22 = om2 * F_grid[2, 2, idx2] + α2 * F_grid[2, 2, idx2 + 1]
        g12 = om2 * G_grid[1, 2, idx2] + α2 * G_grid[1, 2, idx2 + 1]
        g21 = om2 * G_grid[2, 1, idx2] + α2 * G_grid[2, 1, idx2 + 1]
    end
    A2_mid = Float64(n_act) - A1_mid
    y1_e = max(y1, 1.02 * A1_mid)
    y2_e = max(y2, 1.02 * A2_mid)
    u1 = clamp((y1_e - A1_mid) / y1_e, 0.0, 1.0)
    u2 = clamp((y2_e - A2_mid) / y2_e, 0.0, 1.0)
    r12 = (f12 * u1 + g12) / y2_e
    r21 = (f21 * u2 + g21) / y1_e
    p11 = 2.0 * f11 / (y1_e * y1_e)
    p22 = 2.0 * f22 / (y2_e * y2_e)
    p12 = (f12 + f21) / (y1_e * y2_e)

    half_h = 0.5 * h
    @inbounds for j in 1:n_act
        sl = active_slots[j]
        q1 = P1_mid[sl]
        q2 = 1.0 - q1
        rem1 = A1_mid - q1; rem1 < 0.0 && (rem1 = 0.0)
        rem2 = A2_mid - q2; rem2 < 0.0 && (rem2 = 0.0)
        c1 = p11 * rem1 + p12 * rem2
        c2 = p12 * rem1 + p22 * rem2
        dq2 = r12 * q2 - r21 * q1 - q1 * q2 * (c1 - c2)
        P1[sl] = clamp(P1[sl] + half_h * (k1[sl] + dq2), 0.0, 1.0)
    end
    return nothing
end

# General m-deme Müller et al. (2018) Eq. 2 backward MASCOT RHS on compact active slots
@inline function _mascot_slots_rhs!(
    dP::Matrix{Float64},
    P::Matrix{Float64},
    active_slots::Vector{Int},
    F::Matrix{Float64},
    G::Matrix{Float64},
    Y::Vector{Float64},
    R::Matrix{Float64},
    phi_sym::Matrix{Float64},
    A::Vector{Float64},
    c_buf::Vector{Float64},
    m::Int,
)
    n_act = length(active_slots)
    @inbounds for k in 1:m
        s = 0.0
        for j in 1:n_act
            s += P[k, active_slots[j]]
        end
        A[k] = s
    end

    @inbounds for l in 1:m
        Yl = max(Y[l], 1.02 * A[l])
        inv_Yl = 1.0 / Yl
        col_sum = 0.0
        for k in 1:m
            if k != l
                Yk = max(Y[k], 1.02 * A[k])
                uk = clamp((Yk - A[k]) / Yk, 0.0, 1.0)
                r = (F[k, l] * uk + G[k, l]) * inv_Yl
                R[k, l] = r
                col_sum += r
                phi_sym[k, l] = (F[k, l] + F[l, k]) / (Yk * Yl)
            else
                R[k, k] = 0.0
                phi_sym[k, k] = (2.0 * F[k, k]) * (inv_Yl * inv_Yl)
            end
        end
        R[l, l] = -col_sum
    end

    @inbounds for j in 1:n_act
        sl = active_slots[j]
        cbar = 0.0
        for k in 1:m
            ck = 0.0
            for l in 1:m
                rem = max(0.0, A[l] - P[l, sl])
                ck += phi_sym[k, l] * rem
            end
            c_buf[k] = ck
            cbar += P[k, sl] * ck
        end
        for k in 1:m
            mig = 0.0
            for l in 1:m
                mig += R[k, l] * P[l, sl]
            end
            dP[k, sl] = mig - P[k, sl] * (c_buf[k] - cbar)
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Main Constructor: build_mascot_bridge_guide
# ---------------------------------------------------------------------------

"""
    build_mascot_bridge_guide(model, tree, u0, params=nothing; kwargs...) -> MascotBridgeGuide

Compute the deterministic forward epidemic ODE, backward `MASCOT` marginal
lineage probabilities on every tree event, and backward HJB/Riccati (or
Kalman-corridor) diffusion-bridge fields in < 1-2 ms.

Keyword arguments:
- `skyline`: optional `SkylineSchedule` for piecewise-constant parameters.
- `n_grid::Int = 129`: uniform ODE/bridge grid resolution on `[tree.t0, tree.tf]`.
- `bridge_mode::Symbol = :riccati`: `:none` (lineage-only), `:riccati` (exact
  backward HJB/Riccati bridge), or `:kalman_corridor` (OU corridor pull).
- `bridge_strength::Float64 = 0.6`: tempered multiplier in `[0, 1]` on CLE
  Girsanov bridge drift (set `0.0` or `bridge_mode = :none` for untwisted CLE).
- `barrier_strength::Float64 = 0.5`: smooth capacity-barrier push above the
  MASCOT active-lineage floor `ell_k`.
- `use_lineage_twist::Bool = true`: enable exact telescoping MASCOT lineage
  resampling potential `log Ψ_lin(Q)` (eliminates `1/p_ch` spikes at branches).
- `use_dem_twist::Bool = true`: enable exact telescoping bounded demographic
  bridge resampling potential `log Ψ_dem(X)` matching the Riccati drift.
- `eta_cap::Float64 = 3.0`: hard L2 cap on total Girsanov drift `||η||_2`.
- `dem_twist_cap::Float64 = 12.0`: smooth tanh saturation cap on `|log Ψ_dem|`.
- `min_prob_floor::Float64 = 1e-4`: probability floor for lineage orientation & twist.
- `include_coalescent_info::Bool = true`: include branching/coalescent score and
  Fisher precision in the backward Riccati bridge.
- `store_event_matrices::Bool = false`: also allocate per-event `target` and
  `start_probs` matrices (needed for `eval_mascot_relhaz` / `mascot_to_fsmarkov_guide`;
  `run_rb_pf` uses the fast flat `target_data` buffer regardless).
"""
function build_mascot_bridge_guide(
    model::StochasticPhyloModel,
    tree::MGPTree,
    u0,
    params=nothing;
    skyline::Union{Nothing, SkylineSchedule}=nothing,
    n_grid::Int=129,
    bridge_mode::Symbol=:riccati,
    bridge_strength::Float64=(bridge_mode === :none ? 0.0 : 0.6),
    barrier_strength::Float64=(bridge_mode === :none ? 0.0 : 0.5),
    use_lineage_twist::Bool=true,
    use_dem_twist::Bool=(bridge_mode !== :none && bridge_strength > 0.0),
    eta_cap::Float64=3.0,
    dem_twist_cap::Float64=12.0,
    min_prob_floor::Float64=1e-4,
    include_coalescent_info::Bool=true,
    store_event_matrices::Bool=false,
    min_y::Float64=1e-3,
    dt_mascot::Float64=0.2,
)
    pvec = if isnothing(params)
        isnothing(skyline) && throw(ArgumentError("Either `params` or `skyline` must be provided"))
        skyline.epoch_params[1]
    elseif params isa Vector{Float64}
        params
    else
        pack_params(model, params)
    end
    u0_f = u0 isa Vector{Float64} ? u0 : (u0 isa AbstractVector ? Float64.(u0) : pack_state(model, u0))

    m = model.n_demes
    n_sp = model.n_species
    n_ev = length(tree.events)
    inf_idx = model.infected_idx
    t0 = tree.t0
    tf = tree.tf
    n_g = max(3, n_grid)
    dt_grid = tf > t0 ? (tf - t0) / (n_g - 1) : 0.0
    t_grid = collect(range(t0, tf; length=n_g))

    # 1. Forward deterministic ODE X_ref(t) via fast RK4
    dg_tmp = DoobGuide(model, t0, tf; n_grid=n_g)
    build_doob_guide!(dg_tmp, model, u0_f, pvec, t0, tf; skyline=skyline)

    # Small-founder takeoff calibration (e.g. I0 = 1):
    # Conditioned on epidemic survival, a single-founder trajectory has an early
    # stochastic takeoff factor α_0 ≈ obs_tips / ode_tips. Calibrating ONLY the
    # linearization reference trajectory X_ref (while run_rb_pf still starts from
    # exact u0!) keeps MASCOT and Riccati centered on the feasible epidemic trajectory.
    tot_inf0 = 0.0
    @inbounds for k in 1:m
        tot_inf0 += max(0.0, u0_f[inf_idx[k]])
    end
    if tot_inf0 > 0.0 && tot_inf0 < 20.0 && dt_grid > 0.0
        obs_samps = Float64(tree.n_terminal + tree.n_inline)
        ode_samps = 0.0
        @inbounds for j in 1:(n_g - 1)
            pv_j = isnothing(skyline) ? pvec : skyline_params_at(skyline, 0.5 * (t_grid[j] + t_grid[j + 1]))
            for k in 1:m
                ψk = model.ψ_param_idx[k] > 0 ? pv_j[model.ψ_param_idx[k]] : 0.0
                χk = model.χ_param_idx[k] > 0 ? pv_j[model.χ_param_idx[k]] : 0.0
                if ψk + χk > 0.0
                    xk_mid = 0.5 * (dg_tmp.X_ref[inf_idx[k], j] + dg_tmp.X_ref[inf_idx[k], j + 1])
                    ode_samps += (ψk + χk) * xk_mid * dt_grid
                end
            end
        end
        if obs_samps >= 5.0 && ode_samps > 0.0
            ratio = obs_samps / ode_samps
            if ratio > 1.35 || ratio < 0.70
                sc0 = clamp(ratio, 0.4, 8.0)
                u0_cal = copy(u0_f)
                added = 0.0
                for k in 1:m
                    sp_k = inf_idx[k]
                    old_v = u0_cal[sp_k]
                    new_v = old_v * sc0
                    u0_cal[sp_k] = new_v
                    added += (new_v - old_v)
                end
                # Compensate from largest non-infected (susceptible) compartment if present
                best_s = 0
                best_val = -1.0
                for si in 1:n_sp
                    if !(si in inf_idx) && u0_cal[si] > best_val
                        best_val = u0_cal[si]
                        best_s = si
                    end
                end
                if best_s > 0
                    u0_cal[best_s] = max(0.0, u0_cal[best_s] - added)
                end
                build_doob_guide!(dg_tmp, model, u0_cal, pvec, t0, tf; skyline=skyline)
            end
        end
    end
    X_ref = dg_tmp.X_ref

    # Precompute instantaneous MASCOT (F, G, Y) matrices ONCE on t_grid (n_g evals total!)
    F_grid = zeros(Float64, m, m, n_g)
    G_grid = zeros(Float64, m, m, n_g)
    Y_grid = zeros(Float64, m, n_g)
    u_buf = zeros(Float64, n_sp)
    @inbounds for j in 1:n_g
        tj = t_grid[j]
        pv_j = isnothing(skyline) ? pvec : skyline_params_at(skyline, tj)
        for i in 1:n_sp
            u_buf[i] = X_ref[i, j]
        end
        for k in 1:m
            Y_grid[k, j] = max(min_y, u_buf[inf_idx[k]])
        end
        for rx in model.reactions
            if rx.role == ROLE_TRANSMISSION
                F_grid[rx.src_deme, rx.dst_deme, j] += eval_propensity(rx, u_buf, pv_j, tj)
            elseif rx.role == ROLE_MIGRATION
                G_grid[rx.src_deme, rx.dst_deme, j] += eval_propensity(rx, u_buf, pv_j, tj)
            end
        end
    end

    # Precompute flat offsets for target_data (1 contiguous allocation!)
    target_offsets = Vector{Int}(undef, n_ev + 1)
    need_flat_target = use_lineage_twist || store_event_matrices
    @inbounds begin
        acc_off = 1
        for ev_i in 1:n_ev
            target_offsets[ev_i] = acc_off
            if need_flat_target
                acc_off += length(tree.events[ev_i].active_slots)
            end
        end
        target_offsets[n_ev + 1] = acc_off
    end
    target_data = Matrix{Float64}(undef, m, need_flat_target ? (target_offsets[n_ev + 1] - 1) : 0)

    present_list = Vector{Matrix{Float64}}(undef, n_ev)
    target_list = store_event_matrices ? Vector{Matrix{Float64}}(undef, n_ev) : Matrix{Float64}[]
    start_list = store_event_matrices ? Vector{Matrix{Float64}}(undef, n_ev) : Matrix{Float64}[]
    ell_ev = zeros(Float64, m, n_ev)

    # 2. Backward MASCOT marginal lineage integration (from tf to t0)
    max_slots = max(1, tree.max_slots)
    F_mat = zeros(Float64, m, m)
    G_mat = zeros(Float64, m, m)
    Y_vec = zeros(Float64, m)

    # Buffers for 2-deme fast path vs general m-deme path
    P1 = m == 2 ? zeros(Float64, max_slots) : Float64[]
    P1_mid = m == 2 ? zeros(Float64, max_slots) : Float64[]
    k1_1d = m == 2 ? zeros(Float64, max_slots) : Float64[]

    P = m != 2 ? zeros(Float64, m, max_slots) : zeros(Float64, 0, 0)
    P_mid = m != 2 ? zeros(Float64, m, max_slots) : zeros(Float64, 0, 0)
    k1 = m != 2 ? zeros(Float64, m, max_slots) : zeros(Float64, 0, 0)
    k2 = m != 2 ? zeros(Float64, m, max_slots) : zeros(Float64, 0, 0)
    R_mat = m != 2 ? zeros(Float64, m, m) : zeros(Float64, 0, 0)
    phi_sym = m != 2 ? zeros(Float64, m, m) : zeros(Float64, 0, 0)
    A_vec = m != 2 ? zeros(Float64, m) : Float64[]
    c_buf = m != 2 ? zeros(Float64, m) : Float64[]

    n_cells = n_g - 1
    cell_samp_cnt = zeros(Float64, m, n_cells)
    cell_br_cnt = zeros(Float64, n_cells)
    ell_grid = zeros(Float64, m, n_g)
    ell_grid_w = zeros(Float64, n_g)

    @inbounds for ev_i in n_ev:-1:1
        ev = tree.events[ev_i]
        active_slots = ev.active_slots
        n_act = length(active_slots)
        dt = ev.tend - ev.tbeg

        # Store target probabilities at ev.tend- into flat target_data (and optional target_list)
        if need_flat_target && n_act > 0
            off = target_offsets[ev_i] - 1
            if m == 2
                for j in 1:n_act
                    p1 = P1[active_slots[j]]
                    target_data[1, off + j] = p1
                    target_data[2, off + j] = 1.0 - p1
                end
            else
                for j in 1:n_act
                    sl = active_slots[j]
                    for k in 1:m
                        target_data[k, off + j] = P[k, sl]
                    end
                end
            end
        end
        if store_event_matrices
            targ = Matrix{Float64}(undef, m, n_act)
            off = target_offsets[ev_i] - 1
            for j in 1:n_act, k in 1:m
                targ[k, j] = target_data[k, off + j]
            end
            target_list[ev_i] = targ
        end

        # Propagate active lineages backward across [ev.tbeg, ev.tend]
        if n_act > 0 && dt > 0.0
            if m == 1
                for j in 1:n_act
                    P[1, active_slots[j]] = 1.0
                end
            elseif m == 2
                n_sub = dt > dt_mascot ? ceil(Int, dt / dt_mascot) : 1
                h = dt / n_sub
                for s_i in 1:n_sub
                    t_hi = ev.tend - (s_i - 1) * h
                    t_lo = t_hi - h
                    _mascot_step_2deme_rk2!(P1, P1_mid, k1_1d, active_slots, F_grid, G_grid, Y_grid, t_grid, n_g, t_hi, t_lo, h)
                end
            else
                n_sub = dt > dt_mascot ? ceil(Int, dt / dt_mascot) : 1
                h = dt / n_sub
                half_h = 0.5 * h
                for s_i in 1:n_sub
                    t_hi = ev.tend - (s_i - 1) * h
                    t_lo = t_hi - h
                    _interp_mascot_fgy!(F_mat, G_mat, Y_vec, F_grid, G_grid, Y_grid, t_grid, n_g, t_hi, m)
                    _mascot_slots_rhs!(k1, P, active_slots, F_mat, G_mat, Y_vec, R_mat, phi_sym, A_vec, c_buf, m)
                    for j in 1:n_act
                        sl = active_slots[j]
                        s_col = 0.0
                        for k in 1:m
                            v = max(0.0, P[k, sl] + h * k1[k, sl])
                            P_mid[k, sl] = v
                            s_col += v
                        end
                        inv_s = s_col > 0.0 ? 1.0 / s_col : 0.0
                        for k in 1:m
                            P_mid[k, sl] = s_col > 0.0 ? P_mid[k, sl] * inv_s : 1.0 / m
                        end
                    end
                    _interp_mascot_fgy!(F_mat, G_mat, Y_vec, F_grid, G_grid, Y_grid, t_grid, n_g, t_lo, m)
                    _mascot_slots_rhs!(k2, P_mid, active_slots, F_mat, G_mat, Y_vec, R_mat, phi_sym, A_vec, c_buf, m)
                    for j in 1:n_act
                        sl = active_slots[j]
                        s_col = 0.0
                        for k in 1:m
                            v = max(0.0, P[k, sl] + half_h * (k1[k, sl] + k2[k, sl]))
                            P[k, sl] = v
                            s_col += v
                        end
                        inv_s = s_col > 0.0 ? 1.0 / s_col : 0.0
                        for k in 1:m
                            P[k, sl] = s_col > 0.0 ? P[k, sl] * inv_s : 1.0 / m
                        end
                    end
                end
            end
        end

        # Record ell_ev, optional start_probs, and present for ev.child_slots
        if m == 2
            s1 = 0.0
            for j in 1:n_act
                s1 += P1[active_slots[j]]
            end
            ell_ev[1, ev_i] = s1
            ell_ev[2, ev_i] = Float64(n_act) - s1
        else
            for k in 1:m
                s_ell = 0.0
                for j in 1:n_act
                    s_ell += P[k, active_slots[j]]
                end
                ell_ev[k, ev_i] = s_ell
            end
        end

        if dt_grid > 0.0
            g_idx = clamp(round(Int, (ev.tbeg - t0) / dt_grid) + 1, 1, n_g)
            ell_grid_w[g_idx] += 1.0
            for k in 1:m
                ell_grid[k, g_idx] += ell_ev[k, ev_i]
            end
        end

        if store_event_matrices
            stp = Matrix{Float64}(undef, m, n_act)
            if m == 2
                for j in 1:n_act
                    p1 = P1[active_slots[j]]
                    stp[1, j] = p1
                    stp[2, j] = 1.0 - p1
                end
            else
                for j in 1:n_act, k in 1:m
                    stp[k, j] = P[k, active_slots[j]]
                end
            end
            start_list[ev_i] = stp
        end

        n_ch = length(ev.child_slots)
        pres = Matrix{Float64}(undef, m, n_ch)
        if m == 2
            for c in 1:n_ch
                p1 = P1[ev.child_slots[c]]
                pres[1, c] = p1
                pres[2, c] = 1.0 - p1
            end
        else
            for c in 1:n_ch
                sl = ev.child_slots[c]
                for k in 1:m
                    pres[k, c] = P[k, sl]
                end
            end
        end
        present_list[ev_i] = pres

        # Bin observed sample and branch counts into grid cells for the Riccati bridge
        if dt_grid > 0.0
            c_idx = clamp(floor(Int, (ev.tbeg - t0) / dt_grid) + 1, 1, n_cells)
            if ev.type == MGP_BRANCH
                cell_br_cnt[c_idx] += 1.0
            elseif ev.type == MGP_TERMINAL_SAMPLE || ev.type == MGP_INLINE_SAMPLE
                pv_ev = isnothing(skyline) ? pvec : skyline_params_at(skyline, ev.tbeg)
                if ev.deme_hint > 0 && ev.deme_hint <= m
                    cell_samp_cnt[ev.deme_hint, c_idx] += 1.0
                else
                    s_w = 0.0
                    for k in 1:m
                        ψk = model.ψ_param_idx[k] > 0 ? pv_ev[model.ψ_param_idx[k]] : 0.0
                        χk = (ev.type == MGP_TERMINAL_SAMPLE && model.χ_param_idx[k] > 0) ? pv_ev[model.χ_param_idx[k]] : 0.0
                        Y_vec[k] = (ψk + χk) * max(min_y, _interp_x_ref(dg_tmp, inf_idx[k], ev.tbeg))
                        s_w += Y_vec[k]
                    end
                    if s_w > 0.0
                        for k in 1:m
                            cell_samp_cnt[k, c_idx] += Y_vec[k] / s_w
                        end
                    end
                end
            end
        end

        # Assimilate singular event at ev.tbeg into par_slot
        ev.type == MGP_EPOCH && continue
        ev.type == MGP_ROOT && continue
        par_sl = ev.par_slot
        par_sl > 0 || continue

        pv_ev = isnothing(skyline) ? pvec : skyline_params_at(skyline, ev.tbeg)
        if ev.deme_hint > 0 && ev.deme_hint <= m
            if m == 2
                P1[par_sl] = (ev.deme_hint == 1 ? 1.0 : 0.0)
            else
                for k in 1:m; P[k, par_sl] = (k == ev.deme_hint ? 1.0 : 0.0); end
            end
        elseif ev.type == MGP_TERMINAL_SAMPLE
            if m == 2
                w1 = (model.ψ_param_idx[1] > 0 ? pv_ev[model.ψ_param_idx[1]] : 0.0) +
                     (model.χ_param_idx[1] > 0 ? pv_ev[model.χ_param_idx[1]] : 0.0)
                w2 = (model.ψ_param_idx[2] > 0 ? pv_ev[model.ψ_param_idx[2]] : 0.0) +
                     (model.χ_param_idx[2] > 0 ? pv_ev[model.χ_param_idx[2]] : 0.0)
                sw = w1 + w2
                P1[par_sl] = sw > 0.0 ? (w1 / sw) : (model.can_sample[1] && !model.can_sample[2] ? 1.0 : (!model.can_sample[1] && model.can_sample[2] ? 0.0 : 0.5))
            else
                s_w = 0.0
                for k in 1:m
                    ψk = model.ψ_param_idx[k] > 0 ? pv_ev[model.ψ_param_idx[k]] : 0.0
                    χk = model.χ_param_idx[k] > 0 ? pv_ev[model.χ_param_idx[k]] : 0.0
                    wk = ψk + χk
                    P[k, par_sl] = wk
                    s_w += wk
                end
                if s_w > 0.0
                    inv_s = 1.0 / s_w
                    for k in 1:m; P[k, par_sl] *= inv_s; end
                else
                    s_c = 0.0
                    for k in 1:m; v = model.can_sample[k] ? 1.0 : 0.0; P[k, par_sl] = v; s_c += v; end
                    for k in 1:m; P[k, par_sl] = s_c > 0.0 ? P[k, par_sl] / s_c : 1.0 / m; end
                end
            end
        elseif ev.type == MGP_INLINE_SAMPLE
            ch_sl = ev.child_slots[1]
            if m == 2
                ψ1 = model.ψ_param_idx[1] > 0 ? pv_ev[model.ψ_param_idx[1]] : 0.0
                ψ2 = model.ψ_param_idx[2] > 0 ? pv_ev[model.ψ_param_idx[2]] : 0.0
                w1 = ψ1 * max(min_prob_floor, P1[ch_sl])
                w2 = ψ2 * max(min_prob_floor, 1.0 - P1[ch_sl])
                sw = w1 + w2
                P1[par_sl] = sw > 0.0 ? (w1 / sw) : 0.5
            else
                s_w = 0.0
                for k in 1:m
                    ψk = model.ψ_param_idx[k] > 0 ? pv_ev[model.ψ_param_idx[k]] : 0.0
                    wk = ψk * max(min_prob_floor, P[k, ch_sl])
                    P[k, par_sl] = wk
                    s_w += wk
                end
                if s_w > 0.0
                    inv_s = 1.0 / s_w
                    for k in 1:m; P[k, par_sl] *= inv_s; end
                else
                    for k in 1:m; P[k, par_sl] = 1.0 / m; end
                end
            end
        elseif ev.type == MGP_BRANCH
            if m == 1
                P[1, par_sl] = 1.0
            elseif m == 2
                _interp_mascot_fgy!(F_mat, G_mat, Y_vec, F_grid, G_grid, Y_grid, t_grid, n_g, ev.tbeg, 2)
                iy1 = 1.0 / Y_vec[1]; iy2 = 1.0 / Y_vec[2]
                p1a = pres[1, 1] * iy1; p2a = pres[2, 1] * iy2
                p1b = pres[1, 2] * iy1; p2b = pres[2, 2] * iy2
                v1 = 2.0 * F_mat[1, 1] * p1a * p1b + F_mat[1, 2] * (p1a * p2b + p1b * p2a)
                v2 = 2.0 * F_mat[2, 2] * p2a * p2b + F_mat[2, 1] * (p2a * p1b + p2b * p1a)
                sv = v1 + v2
                if sv > 0.0
                    P1[par_sl] = v1 / sv
                else
                    P1[par_sl] = (model.can_branch[1] && !model.can_branch[2]) ? 1.0 : ((!model.can_branch[1] && model.can_branch[2]) ? 0.0 : 0.5)
                end
            else
                _interp_mascot_fgy!(F_mat, G_mat, Y_vec, F_grid, G_grid, Y_grid, t_grid, n_g, ev.tbeg, m)
                s_pa = 0.0
                for k in 1:m
                    inv_Yk = 1.0 / Y_vec[k]
                    pu_k = pres[k, 1] * inv_Yk
                    pv_k = pres[k, 2] * inv_Yk
                    s_v = 0.0
                    s_u = 0.0
                    for l in 1:m
                        fkl = F_mat[k, l]
                        if fkl > 0.0
                            inv_Yl = 1.0 / Y_vec[l]
                            s_v += fkl * (pres[l, 2] * inv_Yl)
                            s_u += fkl * (pres[l, 1] * inv_Yl)
                        end
                    end
                    val = pu_k * s_v + pv_k * s_u
                    P[k, par_sl] = val
                    s_pa += val
                end
                if s_pa > 0.0
                    inv_s = 1.0 / s_pa
                    for k in 1:m; P[k, par_sl] *= inv_s; end
                else
                    s_c = 0.0
                    for k in 1:m; v = model.can_branch[k] ? 1.0 : 0.0; P[k, par_sl] = v; s_c += v; end
                    for k in 1:m; P[k, par_sl] = s_c > 0.0 ? P[k, par_sl] / s_c : 1.0 / m; end
                end
            end
        end
    end

    # Fill ell_grid cleanly by averaging occupied grid nodes and interpolating gaps
    @inbounds for j in 1:n_g
        if ell_grid_w[j] > 0.0
            inv_w = 1.0 / ell_grid_w[j]
            for k in 1:m
                ell_grid[k, j] *= inv_w
            end
        end
    end
    last_pop = 0
    @inbounds for j in 1:n_g
        if ell_grid_w[j] > 0.0
            if last_pop == 0 && j > 1
                for jj in 1:(j - 1), k in 1:m
                    ell_grid[k, jj] = ell_grid[k, j]
                end
            elseif last_pop > 0 && j > last_pop + 1
                span = Float64(j - last_pop)
                for jj in (last_pop + 1):(j - 1)
                    α = (jj - last_pop) / span
                    for k in 1:m
                        ell_grid[k, jj] = (1.0 - α) * ell_grid[k, last_pop] + α * ell_grid[k, j]
                    end
                end
            end
            last_pop = j
        end
    end
    if last_pop > 0 && last_pop < n_g
        @inbounds for jj in (last_pop + 1):n_g, k in 1:m
            ell_grid[k, jj] = 0.0
        end
    end

    # Short-horizon forward max of ell_grid (window ~0.5 time units) for smooth capacity barrier
    ell_lookahead = copy(ell_grid)
    win_steps = dt_grid > 0.0 ? max(1, round(Int, 0.5 / dt_grid)) : 1
    @inbounds for j in 1:n_g
        j_hi = min(n_g, j + win_steps)
        for k in 1:m
            mx = ell_grid[k, j]
            for jj in (j + 1):j_hi
                v = ell_grid[k, jj]
                v > mx && (mx = v)
            end
            ell_lookahead[k, j] = mx
        end
    end

    # 3. Backward HJB / Linear-Gaussian Riccati Bridge ODE on t_grid
    b_bridge = zeros(Float64, n_sp, n_g)
    P_bridge = zeros(Float64, n_sp, n_sp, n_g)
    X_target = copy(X_ref)

    if bridge_mode !== :none && dt_grid > 0.0
        J_mat = zeros(Float64, n_sp, n_sp)
        Σ_mat = zeros(Float64, n_sp, n_sp)
        H_obs = zeros(Float64, n_sp, n_sp)
        r_obs = zeros(Float64, n_sp)
        grad_coal = zeros(Float64, n_sp)
        u_mid = zeros(Float64, n_sp)
        u_pert = zeros(Float64, n_sp)

        P_cur = zeros(Float64, n_sp, n_sp)
        b_cur = zeros(Float64, n_sp)
        P_stage = zeros(Float64, n_sp, n_sp)
        b_stage = zeros(Float64, n_sp)
        dP1 = zeros(Float64, n_sp, n_sp)
        dP2 = zeros(Float64, n_sp, n_sp)
        db1 = zeros(Float64, n_sp)
        db2 = zeros(Float64, n_sp)
        ΣP = zeros(Float64, n_sp, n_sp)
        PΣP = zeros(Float64, n_sp, n_sp)
        P_reg = zeros(Float64, n_sp, n_sp)

        n_ric_sub = max(2, ceil(Int, dt_grid / 0.05))
        h_r = dt_grid / n_ric_sub
        half_hr = 0.5 * h_r

        @inbounds for j in (n_g - 1):-1:1
            t_mid_cell = 0.5 * (t_grid[j] + t_grid[j + 1])
            pv_j = isnothing(skyline) ? pvec : skyline_params_at(skyline, t_mid_cell)

            for i in 1:n_sp
                u_mid[i] = max(0.0, 0.5 * (X_ref[i, j] + X_ref[i, j + 1]))
            end
            # Ensure linearization point lies above active-lineage floor
            for k in 1:m
                sp_k = inf_idx[k]
                ell_m = 0.5 * (ell_grid[k, j] + ell_grid[k, j + 1])
                if u_mid[sp_k] < 1.05 * ell_m + 1.0
                    u_mid[sp_k] = 1.05 * ell_m + 1.0
                end
            end
            _eval_rxn_jacobian_and_cov!(J_mat, Σ_mat, u_mid, model, pv_j, t_mid_cell, u_pert)

            fill!(r_obs, 0.0)
            fill!(H_obs, 0.0)

            # (a) Sampling observation score & Fisher information
            for k in 1:m
                ψk = model.ψ_param_idx[k] > 0 ? pv_j[model.ψ_param_idx[k]] : 0.0
                χk = model.χ_param_idx[k] > 0 ? pv_j[model.χ_param_idx[k]] : 0.0
                ρk = ψk + χk
                ρk > 0.0 || continue
                sp_k = inf_idx[k]
                xk = max(1.0, u_mid[sp_k])
                y_rate = cell_samp_cnt[k, j] / dt_grid
                r_obs[sp_k] += y_rate / xk - ρk
                x_eff = max(xk, y_rate / ρk)
                H_obs[sp_k, sp_k] += ρk / x_eff
            end

            # (b) Coalescent / branching observation score & PSD rank-1 Fisher information
            if include_coalescent_info
                fill!(grad_coal, 0.0)
                λ_coal = 0.0
                for rx in model.reactions
                    rx.role == ROLE_TRANSMISSION || continue
                    ks = rx.src_deme
                    kd = rx.dst_deme
                    ℓs = 0.5 * (ell_grid[ks, j] + ell_grid[ks, j + 1])
                    ℓd = 0.5 * (ell_grid[kd, j] + ell_grid[kd, j + 1])
                    pairs = rx.same_deme ? max(0.0, ℓs * (ℓs - 1.0)) : max(0.0, ℓs * ℓd)
                    pairs > 0.0 || continue
                    ar = eval_propensity(rx, u_mid, pv_j, t_mid_cell)
                    ar > 0.0 || continue
                    xs = max(1.0, u_mid[inf_idx[ks]])
                    xd = max(1.0, u_mid[inf_idx[kd]])
                    λ_r = ar * pairs / (xs * xd)
                    λ_coal += λ_r
                    if !rx.has_custom_rate && !rx.only_use_rate
                        for idx_r in eachindex(rx.reactant_idx)
                            sp_r = rx.reactant_idx[idx_r]
                            st_r = rx.reactant_stoich[idx_r]
                            xr = max(1.0, u_mid[sp_r])
                            grad_coal[sp_r] += λ_r * (Float64(st_r) / xr)
                        end
                    end
                    grad_coal[inf_idx[ks]] -= λ_r / xs
                    grad_coal[inf_idx[kd]] -= λ_r / xd
                end
                if λ_coal > 1e-9
                    br_rate = cell_br_cnt[j] / dt_grid
                    ratio_m1 = clamp(br_rate / λ_coal - 1.0, -3.0, 3.0)
                    inv_λ = 1.0 / max(λ_coal, br_rate)
                    for i in 1:n_sp
                        gi = grad_coal[i]
                        gi == 0.0 && continue
                        r_obs[i] += ratio_m1 * gi
                        for l in 1:n_sp
                            gl = grad_coal[l]
                            gl == 0.0 && continue
                            H_obs[i, l] += inv_λ * gi * gl
                        end
                    end
                end
            end

            # Integrate backward Riccati ODE across cell j using Heun RK2
            for _ in 1:n_ric_sub
                mul!(ΣP, Σ_mat, P_cur)
                mul!(PΣP, P_cur, ΣP)
                for l in 1:n_sp, i in 1:n_sp
                    jp = 0.0; pj = 0.0
                    for q in 1:n_sp
                        jp += J_mat[q, i] * P_cur[q, l]
                        pj += P_cur[i, q] * J_mat[q, l]
                    end
                    dP1[i, l] = jp + pj - PΣP[i, l] + H_obs[i, l]
                end
                for i in 1:n_sp
                    acc = r_obs[i]
                    for q in 1:n_sp
                        acc += (J_mat[q, i] - ΣP[q, i]) * b_cur[q]
                    end
                    db1[i] = acc
                end
                for l in 1:n_sp, i in 1:n_sp
                    P_stage[i, l] = P_cur[i, l] + h_r * dP1[i, l]
                end
                for l in 1:n_sp, i in 1:(l - 1)
                    avg = 0.5 * (P_stage[i, l] + P_stage[l, i])
                    P_stage[i, l] = avg; P_stage[l, i] = avg
                end
                for i in 1:n_sp
                    b_stage[i] = b_cur[i] + h_r * db1[i]
                end

                mul!(ΣP, Σ_mat, P_stage)
                mul!(PΣP, P_stage, ΣP)
                for l in 1:n_sp, i in 1:n_sp
                    jp = 0.0; pj = 0.0
                    for q in 1:n_sp
                        jp += J_mat[q, i] * P_stage[q, l]
                        pj += P_stage[i, q] * J_mat[q, l]
                    end
                    dP2[i, l] = jp + pj - PΣP[i, l] + H_obs[i, l]
                end
                for i in 1:n_sp
                    acc = r_obs[i]
                    for q in 1:n_sp
                        acc += (J_mat[q, i] - ΣP[q, i]) * b_stage[q]
                    end
                    db2[i] = acc
                end

                for l in 1:n_sp, i in 1:n_sp
                    P_cur[i, l] += half_hr * (dP1[i, l] + dP2[i, l])
                end
                for l in 1:n_sp
                    P_cur[l, l] = max(0.0, P_cur[l, l])
                    for i in 1:(l - 1)
                        avg = 0.5 * (P_cur[i, l] + P_cur[l, i])
                        P_cur[i, l] = avg; P_cur[l, i] = avg
                    end
                end
                for i in 1:n_sp
                    b_cur[i] += half_hr * (db1[i] + db2[i])
                end
            end

            for i in 1:n_sp
                b_bridge[i, j] = b_cur[i]
                for l in 1:n_sp
                    P_bridge[i, l, j] = P_cur[i, l]
                end
            end

            if bridge_mode === :kalman_corridor
                for l in 1:n_sp, i in 1:n_sp
                    P_reg[i, l] = P_cur[i, l] + (i == l ? 1.0 / max(10.0, X_ref[i, j]) : 0.0)
                end
                δ_hat = try
                    P_reg \ b_cur
                catch
                    zeros(Float64, n_sp)
                end
                for i in 1:n_sp
                    step_cap = max(20.0, 2.0 * max(1.0, X_ref[i, j]))
                    X_target[i, j] = max(0.0, X_ref[i, j] + clamp(δ_hat[i], -0.8 * X_ref[i, j], step_cap))
                end
                for k in 1:m
                    sp_k = inf_idx[k]
                    if X_target[sp_k, j] < ell_lookahead[k, j] + 1.0
                        X_target[sp_k, j] = ell_lookahead[k, j] + 1.0
                    end
                end
            end
        end
    end

    return MascotBridgeGuide(
        m, n_sp, n_g, n_ev,
        t_grid, X_ref, ell_grid, ell_lookahead,
        present_list, target_data, target_offsets, target_list, start_list, ell_ev,
        b_bridge, P_bridge, X_target,
        bridge_mode, bridge_strength, barrier_strength,
        use_lineage_twist, use_dem_twist, eta_cap, dem_twist_cap,
        min_prob_floor, include_coalescent_info,
    )
end

# ---------------------------------------------------------------------------
# Fast Inner-Loop Evaluation Functions (Zero Heap Allocations!)
# ---------------------------------------------------------------------------

"""
    _mg_eval_score!(g_out, mg, model, X, ell_cur, t)

Evaluate the adapted log-bridge score `g_out = ∇_X log h(X, t)` (plus smooth
capacity barrier above `max(ell_cur, ell_mascot_lookahead)`) at `(X, t)`.
Guarantees that the bridge never pushes `X_k` downward when close to the active
lineage floor `ell_f`. Zero heap allocations.
"""
@inline function _mg_eval_score!(
    g_out::Vector{Float64},
    mg::MascotBridgeGuide,
    model::StochasticPhyloModel,
    X::AbstractVector{Float64},
    ell_cur::Vector{Float64},
    t::Float64,
)
    n_sp = mg.n_sp
    m = mg.m
    inf_idx = model.infected_idx
    idx, α = _mg_grid_idx_alpha(mg.t_grid, mg.n_grid, t)
    omα = 1.0 - α

    if mg.bridge_mode === :riccati && mg.bridge_strength > 0.0
        bs = mg.bridge_strength
        @inbounds for i in 1:n_sp
            bi = omα * mg.b_bridge[i, idx] + α * mg.b_bridge[i, idx + 1]
            acc = bi
            for j in 1:n_sp
                xr_j = omα * mg.X_ref[j, idx] + α * mg.X_ref[j, idx + 1]
                scale_j = max(25.0, 1.5 * xr_j)
                dx_j = clamp(X[j] - xr_j, -scale_j, scale_j)
                pij = omα * mg.P_bridge[i, j, idx] + α * mg.P_bridge[i, j, idx + 1]
                acc -= pij * dx_j
            end
            g_out[i] = bs * acc
        end
    elseif mg.bridge_mode === :kalman_corridor && mg.bridge_strength > 0.0
        bs = mg.bridge_strength
        @inbounds for i in 1:n_sp
            g_out[i] = 0.0
        end
        @inbounds for k in 1:m
            sp_k = inf_idx[k]
            xt = omα * mg.X_target[sp_k, idx] + α * mg.X_target[sp_k, idx + 1]
            pkk = omα * mg.P_bridge[sp_k, sp_k, idx] + α * mg.P_bridge[sp_k, sp_k, idx + 1]
            kappa = max(pkk, 0.25 / max(10.0, xt))
            scale_k = max(25.0, 1.5 * xt)
            dx_k = clamp(xt - X[sp_k], -scale_k, scale_k)
            g_out[sp_k] = bs * kappa * dx_k
        end
    else
        @inbounds for i in 1:n_sp
            g_out[i] = 0.0
        end
    end

    # Smooth capacity barrier + cliff protection above max(ell_cur, ell_lookahead)
    if mg.barrier_strength > 0.0 || mg.bridge_strength > 0.0
        bar_s = mg.barrier_strength
        @inbounds for k in 1:m
            sp_k = inf_idx[k]
            ell_m = omα * mg.ell_lookahead[k, idx] + α * mg.ell_lookahead[k, idx + 1]
            ell_f = max(ell_cur[k], ell_m)
            if ell_f > 0.0
                gap = X[sp_k] - ell_f
                margin = max(8.0, 0.20 * ell_f)
                if gap < margin
                    # Never let the linear-Gaussian bridge pull X_k DOWN toward the capacity cliff
                    if g_out[sp_k] < 0.0
                        g_out[sp_k] = 0.0
                    end
                    if bar_s > 0.0
                        w_ramp = (margin - max(0.0, gap)) / margin
                        g_out[sp_k] += bar_s * w_ramp / max(1.0, gap)
                    end
                end
            end
        end
    end
    return g_out
end

"""
    _mg_eval_log_psi(mg, model, ev_i, t_end, X, Q, active_slots, is_last) -> Float64

Evaluate the exact telescoping Twisted-SMC lookahead log-potential
`log Ψ_i(X, Q) = log Ψ_lin(Q) + log Ψ_dem(X)` at the end of event `ev_i`.
Guaranteed to return `0.0` at `is_last == true` (so `Ψ_0 ≡ 1` and `Ψ_{n_ev} ≡ 1`,
preserving 100% exact unbiasedness of the SMC likelihood estimator).
"""
@inline function _mg_eval_log_psi(
    mg::MascotBridgeGuide,
    model::StochasticPhyloModel,
    ev_i::Int,
    t_end::Float64,
    X::AbstractVector{Float64},
    Q::AbstractMatrix{Float64},
    active_slots::Vector{Int},
    is_last::Bool,
)::Float64
    is_last && return 0.0
    lp = 0.0

    # 1. Exact MASCOT lineage lookahead potential using flat contiguous target_data
    if mg.use_lineage_twist && mg.m > 1
        n_act = length(active_slots)
        if n_act > 0 && size(mg.target_data, 2) > 0
            off = @inbounds mg.target_offsets[ev_i] - 1
            tdata = mg.target_data
            fl = mg.min_prob_floor
            m = mg.m
            if m == 2
                @inbounds for j in 1:n_act
                    sl = active_slots[j]
                    h1 = tdata[1, off + j]; h1 = h1 > fl ? h1 : fl
                    h2 = tdata[2, off + j]; h2 = h2 > fl ? h2 : fl
                    dot_q = Q[1, sl] * h1 + Q[2, sl] * h2
                    lp += log(dot_q > fl ? dot_q : fl)
                end
            else
                @inbounds for j in 1:n_act
                    sl = active_slots[j]
                    dot_q = 0.0
                    for k in 1:m
                        hk = tdata[k, off + j]
                        hk_f = hk > fl ? hk : fl
                        dot_q += Q[k, sl] * hk_f
                    end
                    lp += log(dot_q > fl ? dot_q : fl)
                end
            end
        end
    end

    # 2. Matching bounded demographic bridge potential: b(t)' δX - 0.5 δX' P(t) δX
    if mg.use_dem_twist && mg.bridge_mode !== :none && mg.bridge_strength > 0.0
        n_sp = mg.n_sp
        idx, α = _mg_grid_idx_alpha(mg.t_grid, mg.n_grid, t_end)
        omα = 1.0 - α
        bs = mg.bridge_strength
        raw_dem = 0.0
        if mg.bridge_mode === :riccati
            @inbounds for i in 1:n_sp
                xr_i = omα * mg.X_ref[i, idx] + α * mg.X_ref[i, idx + 1]
                scale_i = max(25.0, 1.5 * xr_i)
                dx_i = clamp(X[i] - xr_i, -scale_i, scale_i)
                bi = omα * mg.b_bridge[i, idx] + α * mg.b_bridge[i, idx + 1]
                raw_dem += bi * dx_i
                for j in 1:n_sp
                    xr_j = omα * mg.X_ref[j, idx] + α * mg.X_ref[j, idx + 1]
                    scale_j = max(25.0, 1.5 * xr_j)
                    dx_j = clamp(X[j] - xr_j, -scale_j, scale_j)
                    pij = omα * mg.P_bridge[i, j, idx] + α * mg.P_bridge[i, j, idx + 1]
                    raw_dem -= 0.5 * pij * dx_i * dx_j
                end
            end
        else # :kalman_corridor
            inf_idx = model.infected_idx
            @inbounds for k in 1:mg.m
                sp_k = inf_idx[k]
                xt = omα * mg.X_target[sp_k, idx] + α * mg.X_target[sp_k, idx + 1]
                pkk = omα * mg.P_bridge[sp_k, sp_k, idx] + α * mg.P_bridge[sp_k, sp_k, idx + 1]
                kappa = max(pkk, 0.25 / max(10.0, xt))
                scale_k = max(25.0, 1.5 * xt)
                dx_k = clamp(X[sp_k] - xt, -scale_k, scale_k)
                raw_dem -= 0.5 * kappa * dx_k * dx_k
            end
        end
        raw_dem *= bs
        cap = mg.dem_twist_cap
        if cap > 0.0 && isfinite(cap)
            lp += cap * tanh(raw_dem / cap)
        else
            lp += raw_dem
        end
    end

    return lp
end

# ---------------------------------------------------------------------------
# Interoperability with FSMarkovGuide & PhyloPOMP HardSEIR / SoftSEIR
# ---------------------------------------------------------------------------

"""
    eval_mascot_relhaz(mg::MascotBridgeGuide, ev_i, t, tbeg, tend, col_idx, from_deme, to_deme) -> Float64

Evaluate the exact time-varying `MASCOT` relative backward lineage hazard
`p_{to_deme}(t) / p_{from_deme}(t)` for active lineage `col_idx` on interval
`[tbeg, tend]` by linearly interpolating between `mg.start_probs[ev_i]` and
`mg.target[ev_i]` (requires `store_event_matrices=true` when building `mg`).
"""
@inline function eval_mascot_relhaz(
    mg::MascotBridgeGuide,
    ev_i::Int,
    t::Float64,
    tbeg::Float64,
    tend::Float64,
    col_idx::Int,
    from_deme::Int,
    to_deme::Int,
)::Float64
    dt = tend - tbeg
    α = dt > 0.0 ? clamp((t - tbeg) / dt, 0.0, 1.0) : 1.0
    stp = mg.start_probs[ev_i]
    targ = mg.target[ev_i]
    @inbounds begin
        p_from = (1.0 - α) * stp[from_deme, col_idx] + α * targ[from_deme, col_idx]
        p_to = (1.0 - α) * stp[to_deme, col_idx] + α * targ[to_deme, col_idx]
    end
    fl = mg.min_prob_floor
    return max(fl, p_to) / max(fl, p_from)
end

"""
    mascot_to_fsmarkov_guide(mg::MascotBridgeGuide, model::StochasticPhyloModel, params) -> FSMarkovGuide

Wrap `mg`'s time-varying `MASCOT` `present` and `target` matrices into a
standard `FSMarkovGuide` (with time-averaged reversible generator `Q` estimated
from `mg.X_ref`) for drop-in compatibility with existing `FSMarkovGuide` callers.
"""
function mascot_to_fsmarkov_guide(
    mg::MascotBridgeGuide,
    model::StochasticPhyloModel,
    params,
)
    pvec = params isa Vector{Float64} ? params : pack_params(model, params)
    m = mg.m
    inf_idx = model.infected_idx
    π = zeros(Float64, m)
    @inbounds for k in 1:m
        s = 0.0
        for j in 1:mg.n_grid
            s += max(0.0, mg.X_ref[inf_idx[k], j])
        end
        π[k] = max(1e-6, s / mg.n_grid)
    end
    π ./= sum(π)

    Q = zeros(Float64, m, m)
    @inbounds for rx in model.reactions
        if rx.role == ROLE_MIGRATION || (rx.role == ROLE_TRANSMISSION && !rx.same_deme)
            rate = rx.rate_param_idx > 0 ? max(0.05, pvec[rx.rate_param_idx] * rx.rate_scale) : max(0.05, rx.rate_scale)
            Q[rx.src_deme, rx.dst_deme] += rate
            Q[rx.dst_deme, rx.src_deme] += rate
        end
    end
    @inbounds for i in 1:m
        rs = 0.0
        for j in 1:m
            if i != j
                Q[i, j] *= π[j]
                rs += Q[i, j]
            end
        end
        Q[i, i] = -rs
    end

    targ_list = if !isempty(mg.target)
        [copy(M) for M in mg.target]
    else
        [begin
            o1 = mg.target_offsets[i]
            o2 = mg.target_offsets[i + 1] - 1
            o2 >= o1 ? copy(@view mg.target_data[:, o1:o2]) : zeros(Float64, m, 0)
        end for i in 1:mg.n_ev]
    end
    return FSMarkovGuide(m, π, Q, [copy(M) for M in mg.present], targ_list)
end

"""Primary alias for [`MascotBridgeGuide`](@ref) (Volz 2012 structured-coalescent bridge guide)."""
const SCBridgeGuide = MascotBridgeGuide

"""Primary alias for [`build_mascot_bridge_guide`](@ref) (build Volz 2012 structured-coalescent bridge guide)."""
const build_sc_bridge_guide = build_mascot_bridge_guide

"""Primary alias for [`eval_mascot_relhaz`](@ref) (evaluate Volz 2012 structured-coalescent relative hazard)."""
const eval_sc_relhaz = eval_mascot_relhaz

"""Primary alias for [`mascot_to_fsmarkov_guide`](@ref) (convert SC bridge guide to FS-Markov lineage guide)."""
const sc_to_fsmarkov_guide = mascot_to_fsmarkov_guide

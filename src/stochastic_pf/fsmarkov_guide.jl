"""
    fsmarkov_guide.jl

Reverse-time finite-state Markov lineage guide (`FSMarkovGuide`) and
particle filter result container (`PFResult`) supporting multi-deme
Rao-Blackwellized guided particle filtering.
"""

"""
    FSMarkovGuide

Reverse-time finite-state Markov process guide over `m` demes providing
lookahead probabilities `present` (for child lineages at branching events)
and `target` (for active lineages at the right endpoint of each interval).
"""
struct FSMarkovGuide
    m::Int
    statdist::Vector{Float64}
    Q::Matrix{Float64}
    present::Vector{Matrix{Float64}}
    target::Vector{Matrix{Float64}}
end

"""
    build_fsmarkov_guide(tree::MGPTree, π_raw, sym_rates, can_sample, can_branch) -> FSMarkovGuide

Construct a reverse-time finite-state Markov lineage guide over `m` demes.
"""
function build_fsmarkov_guide(
    tree::MGPTree,
    π_raw::Vector{Float64},
    sym_rates::Matrix{Float64},
    can_sample::BitVector,
    can_branch::BitVector,
)
    m = length(π_raw)
    π = π_raw ./ sum(π_raw)
    Q = zeros(Float64, m, m)
    for i in 1:m, j in 1:m
        if i != j
            Q[i, j] = sym_rates[i, j] * π[j]
        end
    end
    for i in 1:m
        Q[i, i] = -sum(@view Q[i, :])
    end

    n_ev = length(tree.events)
    present_list = Vector{Matrix{Float64}}(undef, n_ev)
    target_list = Vector{Matrix{Float64}}(undef, n_ev)

    probs = zeros(Float64, m, tree.n_lineages)
    for idx in n_ev:-1:1
        ev = tree.events[idx]
        ells = ev.alllins
        dt = ev.tend - ev.tbeg
        targ = isempty(ells) ? zeros(Float64, m, 0) : probs[:, ells]
        target_list[idx] = copy(targ)

        if !isempty(ells) && dt > 0.0
            Pdt = exp(dt * Q)
            probs[:, ells] = Pdt * targ
        end

        pres = isempty(ev.chillins) ? zeros(Float64, m, 0) : probs[:, ev.chillins]
        present_list[idx] = copy(pres)

        ev.type == MGP_EPOCH && continue

        if ev.deme_hint > 0 && ev.deme_hint <= m
            probs[:, ev.parlin] .= 0.0
            probs[ev.deme_hint, ev.parlin] = 1.0
        elseif ev.type == MGP_TERMINAL_SAMPLE || ev.type == MGP_INLINE_SAMPLE
            v = Float64.(can_sample)
            s = sum(v)
            probs[:, ev.parlin] .= (s > 0.0 ? v ./ s : π)
        elseif ev.type == MGP_BRANCH
            v = Float64.(can_branch)
            s = sum(v)
            probs[:, ev.parlin] .= (s > 0.0 ? v ./ s : π)
        else
            if isempty(ev.chillins)
                probs[:, ev.parlin] .= π
            else
                v = copy(π)
                for ch in ev.chillins
                    for k in 1:m
                        v[k] *= (π[k] > 0.0 ? probs[k, ch] / π[k] : 0.0)
                    end
                end
                sv = sum(v)
                probs[:, ev.parlin] .= (sv > 0.0 ? v ./ sv : π)
            end
        end
    end

    return FSMarkovGuide(m, π, Q, present_list, target_list)
end

"""
    PFDiagnostics

Structured particle-filter diagnostics attached to [`PFResult`](@ref):
- `n_deaths_root`, `n_deaths_branch`, `n_deaths_sample`, `n_deaths_interval`:
  particle extinction counts broken down by event phase,
- `n_hybrid_handoffs`: number of mid-interval SSA→CLE or CLE→SSA handoffs,
- `n_cle_clips`: number of CLE compartment zero-clipping events,
- `resample_frac`: fraction of non-terminal events triggering resampling,
- `n_bk_binding_jumps`: number of multi-deme (`m > 1`), multi-lineage (`ℓ > 1`)
  exact jumps in `:marginal` mode where an infected compartment hit `n_k ≤ 1`
  (e.g. `E: 0 → 1` or `1 → 0`), indicating exposure to Boyen–Koller assumed-density bias.
"""
struct PFDiagnostics
    n_deaths_root::Int
    n_deaths_branch::Int
    n_deaths_sample::Int
    n_deaths_interval::Int
    n_hybrid_handoffs::Int
    n_cle_clips::Int
    resample_frac::Float64
    n_bk_binding_jumps::Int
end

PFDiagnostics(a::Int, b::Int, c::Int, d::Int, e::Int, f::Int, g::Float64) =
    PFDiagnostics(a, b, c, d, e, f, g, 0)
PFDiagnostics() = PFDiagnostics(0, 0, 0, 0, 0, 0, 0.0, 0)

"""
    PFResult

Output diagnostics returned by `run_rb_pf`: log marginal likelihood estimate
`loglik`, event-by-event effective sample size `ess_trace`, summary ESS statistics,
per-step survival rate, death/resampling counts, runtime, and structured `diagnostics`.
"""
struct PFResult
    loglik::Float64
    ess_trace::Vector{Float64}
    min_ess::Float64
    mean_ess::Float64
    survival_rate::Float64
    n_deaths::Int
    n_resamples::Int
    runtime_ms::Float64
    n_particles::Int
    method::String
    diagnostics::PFDiagnostics
end

function PFResult(loglik::Float64, ess_trace::Vector{Float64}, min_ess::Float64,
                  mean_ess::Float64, survival_rate::Float64, n_deaths::Int,
                  n_resamples::Int, runtime_ms::Float64, n_particles::Int, method::String)
    return PFResult(loglik, ess_trace, min_ess, mean_ess, survival_rate,
                    n_deaths, n_resamples, runtime_ms, n_particles, method, PFDiagnostics())
end

@inline function _pf_logsumexp(v::AbstractVector{Float64})::Float64
    m = maximum(v)
    isfinite(m) || return -Inf
    s = 0.0
    @inbounds for x in v
        s += exp(x - m)
    end
    return m + log(s)
end

function _pf_systematic_resample!(ancestors::AbstractVector{Int}, weights::AbstractVector{Float64}, u0::Float64, Np::Int=length(weights))
    cdf = weights[1]
    j = 1
    invNp = 1.0 / Np
    @inbounds for i in 1:Np
        u = (u0 + (i - 1)) * invNp
        while u > cdf && j < Np
            j += 1
            cdf += weights[j]
        end
        ancestors[i] = j
    end
    return ancestors
end

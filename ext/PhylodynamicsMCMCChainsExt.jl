# ==============================================================================
# ext/PhylodynamicsMCMCChainsExt.jl
# Weak-dependency package extension converting Phylodynamics.PMMHResult and
# ExactDAPMMHResult (single-chain or multi-chain vectors) into MCMCChains.Chains
# for Turing/MCMCChains/ArviZ diagnostics, summaries, and plotting.
# ==============================================================================

module PhylodynamicsMCMCChainsExt

using Phylodynamics
using MCMCChains

function _extract_pmmh_columns(
    res::Phylodynamics.PMMHResult;
    burnin::Int = 0,
    thin::Int = 1,
    log_scale::Bool = false,
    include_internals::Bool = true,
)
    raw = log_scale ? res.log_chain : res.chain
    n_total, d = size(raw)
    0 <= burnin < n_total || throw(ArgumentError("burnin ($burnin) must satisfy 0 <= burnin < n_iter ($n_total)"))
    thin >= 1 || throw(ArgumentError("thin must be >= 1; got $thin"))

    idx = (burnin + 1):thin:n_total
    n = length(idx)
    pnames = log_scale ? [Symbol("log_", nm) for nm in res.param_names] : copy(res.param_names)
    length(pnames) == d || throw(DimensionMismatch("param_names length ($(length(pnames))) != chain columns ($d)"))

    internal_names = include_internals ? [:loglik, :logpost, :accepted] : Symbol[]
    all_names = vcat(pnames, internal_names)
    mat = Matrix{Float64}(undef, n, length(all_names))
    mat[:, 1:d] = @view raw[idx, :]
    if include_internals
        mat[:, d + 1] = @view res.loglik_trace[idx]
        mat[:, d + 2] = @view res.logpost_trace[idx]
        mat[:, d + 3] = Float64.(@view res.accepted[idx])
    end
    return mat, all_names, internal_names
end

function _extract_da_pmmh_columns(
    res::Phylodynamics.ExactDAPMMHResult;
    burnin::Int = 0,
    thin::Int = 1,
    log_scale::Bool = false,
    include_internals::Bool = true,
)
    raw = log_scale ? res.log_chain : res.chain
    n_total, d = size(raw)
    0 <= burnin < n_total || throw(ArgumentError("burnin ($burnin) must satisfy 0 <= burnin < n_iter ($n_total)"))
    thin >= 1 || throw(ArgumentError("thin must be >= 1; got $thin"))

    idx = (burnin + 1):thin:n_total
    n = length(idx)
    pnames = log_scale ? [Symbol("log_", nm) for nm in res.param_names] : copy(res.param_names)
    length(pnames) == d || throw(DimensionMismatch("param_names length ($(length(pnames))) != chain columns ($d)"))

    internal_names = include_internals ? [:ll_exact, :ll_surrogate, :accepted] : Symbol[]
    all_names = vcat(pnames, internal_names)
    mat = Matrix{Float64}(undef, n, length(all_names))
    mat[:, 1:d] = @view raw[idx, :]
    if include_internals
        mat[:, d + 1] = @view res.ll_exact_trace[idx]
        mat[:, d + 2] = @view res.ll_surrogate_trace[idx]
        mat[:, d + 3] = Float64.(@view res.accepted[idx])
    end
    return mat, all_names, internal_names
end

"""
    MCMCChains.Chains(res::PMMHResult; burnin = 0, thin = 1, log_scale = false, include_internals = true) -> Chains

Convert a [`PMMHResult`](@ref) returned by [`run_cpm_pmmh`](@ref) into an
`MCMCChains.Chains` object with inferred parameters in `:parameters` and
`loglik`, `logpost`, and `accepted` in `:internals`.
"""
function MCMCChains.Chains(
    res::Phylodynamics.PMMHResult;
    burnin::Int = 0,
    thin::Int = 1,
    log_scale::Bool = false,
    include_internals::Bool = true,
)
    mat, all_names, internal_names = _extract_pmmh_columns(
        res;
        burnin = burnin,
        thin = thin,
        log_scale = log_scale,
        include_internals = include_internals,
    )
    arr = reshape(mat, size(mat, 1), size(mat, 2), 1)
    sections = isempty(internal_names) ? Dict{Symbol, Vector{Symbol}}() : Dict(:internals => internal_names)
    info = (
        accept_rate = res.accept_rate,
        ρ = res.ρ,
        Np = res.Np,
        runtime_sec = res.runtime_sec,
        pf_evals_saved = res.pf_evals_saved,
    )
    return MCMCChains.Chains(arr, all_names, sections; start = burnin + 1, thin = thin, info = info)
end

"""
    MCMCChains.Chains(results::AbstractVector{<:PMMHResult}; burnin = 0, thin = 1, log_scale = false, include_internals = true) -> Chains

Stack multiple independent [`PMMHResult`](@ref) chains into a single multi-chain
`MCMCChains.Chains` object (`n_samples × n_vars × n_chains`) for multi-chain
`rhat`, `ess`, `describe`, and plotting.
"""
function MCMCChains.Chains(
    results::AbstractVector{<:Phylodynamics.PMMHResult};
    burnin::Int = 0,
    thin::Int = 1,
    log_scale::Bool = false,
    include_internals::Bool = true,
)
    isempty(results) && throw(ArgumentError("Cannot construct MCMCChains.Chains from an empty vector of PMMHResult"))
    n_chains = length(results)
    mat1, all_names, internal_names = _extract_pmmh_columns(
        results[1];
        burnin = burnin,
        thin = thin,
        log_scale = log_scale,
        include_internals = include_internals,
    )
    n_iter, n_vars = size(mat1)
    arr = Array{Float64, 3}(undef, n_iter, n_vars, n_chains)
    arr[:, :, 1] = mat1
    for c in 2:n_chains
        mat_c, names_c, _ = _extract_pmmh_columns(
            results[c];
            burnin = burnin,
            thin = thin,
            log_scale = log_scale,
            include_internals = include_internals,
        )
        names_c == all_names || throw(ArgumentError("Chain $c parameter names $names_c do not match chain 1 ($all_names)"))
        size(mat_c, 1) == n_iter || throw(DimensionMismatch("Chain $c has $(size(mat_c, 1)) samples, expected $n_iter"))
        arr[:, :, c] = mat_c
    end
    sections = isempty(internal_names) ? Dict{Symbol, Vector{Symbol}}() : Dict(:internals => internal_names)
    info = (
        accept_rates = [r.accept_rate for r in results],
        ρ = results[1].ρ,
        Np = results[1].Np,
        runtime_secs = [r.runtime_sec for r in results],
    )
    return MCMCChains.Chains(arr, all_names, sections; start = burnin + 1, thin = thin, info = info)
end

"""
    MCMCChains.Chains(res::ExactDAPMMHResult; burnin = 0, thin = 1, log_scale = false, include_internals = true) -> Chains

Convert an [`ExactDAPMMHResult`](@ref) returned by [`run_exact_da_pmmh`](@ref) into an
`MCMCChains.Chains` object with inferred parameters in `:parameters` and
`ll_exact`, `ll_surrogate`, and `accepted` in `:internals`.
"""
function MCMCChains.Chains(
    res::Phylodynamics.ExactDAPMMHResult;
    burnin::Int = 0,
    thin::Int = 1,
    log_scale::Bool = false,
    include_internals::Bool = true,
)
    mat, all_names, internal_names = _extract_da_pmmh_columns(
        res;
        burnin = burnin,
        thin = thin,
        log_scale = log_scale,
        include_internals = include_internals,
    )
    arr = reshape(mat, size(mat, 1), size(mat, 2), 1)
    sections = isempty(internal_names) ? Dict{Symbol, Vector{Symbol}}() : Dict(:internals => internal_names)
    info = (
        accept_rate = res.accept_rate,
        stage1_move_rate = res.stage1_move_rate,
        stage2_accept_rate = res.stage2_accept_rate,
        K = res.K,
        Np_surrogate = res.Np_surrogate,
        Np_exact = res.Np_exact,
        runtime_sec = res.runtime_sec,
    )
    return MCMCChains.Chains(arr, all_names, sections; start = burnin + 1, thin = thin, info = info)
end

function MCMCChains.Chains(
    results::AbstractVector{<:Phylodynamics.ExactDAPMMHResult};
    burnin::Int = 0,
    thin::Int = 1,
    log_scale::Bool = false,
    include_internals::Bool = true,
)
    isempty(results) && throw(ArgumentError("Cannot construct MCMCChains.Chains from an empty vector of ExactDAPMMHResult"))
    n_chains = length(results)
    mat1, all_names, internal_names = _extract_da_pmmh_columns(
        results[1];
        burnin = burnin,
        thin = thin,
        log_scale = log_scale,
        include_internals = include_internals,
    )
    n_iter, n_vars = size(mat1)
    arr = Array{Float64, 3}(undef, n_iter, n_vars, n_chains)
    arr[:, :, 1] = mat1
    for c in 2:n_chains
        mat_c, names_c, _ = _extract_da_pmmh_columns(
            results[c];
            burnin = burnin,
            thin = thin,
            log_scale = log_scale,
            include_internals = include_internals,
        )
        names_c == all_names || throw(ArgumentError("Chain $c parameter names $names_c do not match chain 1 ($all_names)"))
        size(mat_c, 1) == n_iter || throw(DimensionMismatch("Chain $c has $(size(mat_c, 1)) samples, expected $n_iter"))
        arr[:, :, c] = mat_c
    end
    sections = isempty(internal_names) ? Dict{Symbol, Vector{Symbol}}() : Dict(:internals => internal_names)
    info = (
        accept_rates = [r.accept_rate for r in results],
        K = results[1].K,
        runtime_secs = [r.runtime_sec for r in results],
    )
    return MCMCChains.Chains(arr, all_names, sections; start = burnin + 1, thin = thin, info = info)
end

end # module PhylodynamicsMCMCChainsExt

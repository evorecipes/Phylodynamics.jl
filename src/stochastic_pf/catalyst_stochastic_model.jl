"""
    catalyst_stochastic_model.jl

Compiles any `Catalyst.ReactionSystem` + infected compartment specification +
sampling specification `(ψ, χ)` directly through `classify_phylodynamic_reactions`
into a zero-allocation `StochasticPhyloModel` for forward-in-time Rao-Blackwellized
guided particle filtering and CPM-PMMH inference.
"""

@enum ReactionRole begin
    ROLE_TRANSMISSION = 1
    ROLE_MIGRATION = 2
    ROLE_REMOVAL = 3
    ROLE_DEMOGRAPHIC = 4
end

"""
    CompiledReaction

Fast mass-action reaction record extracted from a `Catalyst.ReactionSystem`.
"""
struct CompiledReaction
    name::Symbol
    role::ReactionRole
    src_deme::Int
    dst_deme::Int
    same_deme::Bool
    rate_param_idx::Int
    rate_scale::Float64
    div_pop::Bool
    pop_param_idx::Int
    reactant_idx::Vector{Int}
    reactant_stoich::Vector{Int}
    net_stoich::Vector{Int}
    nz_stoich::Vector{Tuple{Int, Int}}
    rate_fn::Any
    has_custom_rate::Bool
    is_time_varying::Bool
    only_use_rate::Bool
end

function CompiledReaction(
    name::Symbol, role::ReactionRole, src_deme::Int, dst_deme::Int, same_deme::Bool,
    rate_param_idx::Int, rate_scale::Float64, div_pop::Bool, pop_param_idx::Int,
    reactant_idx::Vector{Int}, reactant_stoich::Vector{Int}, net_stoich::Vector{Int},
    nz_stoich::Vector{Tuple{Int, Int}},
)
    return CompiledReaction(
        name, role, src_deme, dst_deme, same_deme,
        rate_param_idx, rate_scale, div_pop, pop_param_idx,
        reactant_idx, reactant_stoich, net_stoich, nz_stoich,
        nothing, false, false, false,
    )
end

"""
    StochasticPhyloModel

Compiled forward-in-time stochastic phylodynamic model built from a
`Catalyst.ReactionSystem` via `classify_phylodynamic_reactions`.
"""
struct StochasticPhyloModel
    name::String
    rn::ReactionSystem
    species_names::Vector{Symbol}
    param_names::Vector{Symbol}
    n_species::Int
    infected_idx::Vector{Int}
    deme_names::Vector{Symbol}
    n_demes::Int
    reactions::Vector{CompiledReaction}
    ψ_param_idx::Vector{Int}
    χ_param_idx::Vector{Int}
    destruct_target_idx::Vector{Int}
    can_sample::BitVector
    can_branch::BitVector
end

function _pf_strip_ns(sym)::Symbol
    s = string(sym)
    s = replace(s, r"\(.*\)$" => "")
    parts = split(s, "₊")
    return Symbol(parts[end])
end

"""
    compile_catalyst_model(rn::ReactionSystem, infected_species::Vector{Symbol};
                           ψ_params, χ_params, destruct_targets=Dict(),
                           pop_param=nothing, name="CatalystModel") -> StochasticPhyloModel

Inspect `rn` using `classify_phylodynamic_reactions` and compile a fast,
zero-allocation `StochasticPhyloModel`.
"""
function compile_catalyst_model(
    rn::ReactionSystem,
    infected_species::Vector{Symbol};
    ψ_params::Dict{Symbol, Symbol}=Dict{Symbol, Symbol}(),
    χ_params::Dict{Symbol, Symbol}=Dict{Symbol, Symbol}(),
    destruct_targets::Dict{Symbol, Symbol}=Dict{Symbol, Symbol}(),
    pop_param::Union{Nothing, Symbol}=nothing,
    name::String="CatalystModel",
)
    sp_syms = [_pf_strip_ns(s) for s in unknowns(rn)]
    p_syms = [_pf_strip_ns(p) for p in parameters(rn)]
    n_sp = length(sp_syms)
    sp_map = Dict{Symbol, Int}(s => i for (i, s) in enumerate(sp_syms))
    p_map = Dict{Symbol, Int}(p => i for (i, p) in enumerate(p_syms))

    all_p_syms = copy(p_syms)
    for (_, psym) in ψ_params
        if !haskey(p_map, psym)
            push!(all_p_syms, psym)
            p_map[psym] = length(all_p_syms)
        end
    end
    for (_, psym) in χ_params
        if !haskey(p_map, psym)
            push!(all_p_syms, psym)
            p_map[psym] = length(all_p_syms)
        end
    end
    if !isnothing(pop_param) && !haskey(p_map, pop_param)
        push!(all_p_syms, pop_param)
        p_map[pop_param] = length(all_p_syms)
    end

    infected_idx = [sp_map[s] for s in infected_species]
    m = length(infected_idx)

    inf_vars = [unknowns(rn)[i] for i in infected_idx]
    classified = classify_phylodynamic_reactions(rn, inf_vars)

    compiled = CompiledReaction[]

    sp_vars = unknowns(rn)
    p_vars = parameters(rn)
    t_var = ModelingToolkit.get_iv(rn)
    t_sym = _pf_strip_ns(t_var)

    function parse_rate_expr(rate_expr)
        vars = Symbolics.get_variables(rate_expr)
        vnames = [_pf_strip_ns(v) for v in vars]
        div_pop = false
        pop_idx = 0
        rate_idx = 0
        scale = 1.0
        # Exact symbolic recognition for zero-allocation mass-action fast paths:
        # constant c, linear c * p, or linear c * p / pop (no heuristic point-probing false positives)
        if isempty(vnames)
            scale = Float64(Symbolics.value(rate_expr))
            return (rate_idx, scale, div_pop, pop_idx, nothing, false)
        elseif !isnothing(pop_param) && (pop_param in vnames) && length(vnames) == 2
            other = [vn for vn in vnames if vn != pop_param]
            if length(other) == 1 && haskey(p_map, other[1])
                r_sym = only([v for v in vars if _pf_strip_ns(v) == other[1]])
                p_sym = only([v for v in vars if _pf_strip_ns(v) == pop_param])
                ok_lin_pop = try
                    prod_e = Symbolics.simplify(rate_expr * p_sym)
                    pvars = [_pf_strip_ns(v) for v in Symbolics.get_variables(prod_e)]
                    if !(pop_param in pvars) && all(vn -> vn == other[1], pvars)
                        d_r = Symbolics.simplify(Symbolics.derivative(prod_e, r_sym))
                        if isempty(Symbolics.get_variables(d_r))
                            v0 = Float64(Symbolics.value(Symbolics.substitute(prod_e, Dict(r_sym => 0.0))))
                            c_val = Float64(Symbolics.value(d_r))
                            (isfinite(v0) && abs(v0) <= 1e-14 && isfinite(c_val)) ? (true, c_val) : (false, 0.0)
                        else
                            (false, 0.0)
                        end
                    else
                        (false, 0.0)
                    end
                catch
                    (false, 0.0)
                end
                if ok_lin_pop[1]
                    return (p_map[other[1]], ok_lin_pop[2], true, p_map[pop_param], nothing, false)
                end
            end
        elseif length(vnames) == 1 && haskey(p_map, vnames[1])
            r_sym = only(vars)
            ok_lin = try
                d_r = Symbolics.simplify(Symbolics.derivative(rate_expr, r_sym))
                if isempty(Symbolics.get_variables(d_r))
                    v0 = Float64(Symbolics.value(Symbolics.substitute(rate_expr, Dict(r_sym => 0.0))))
                    c_val = Float64(Symbolics.value(d_r))
                    (isfinite(v0) && abs(v0) <= 1e-14 && isfinite(c_val)) ? (true, c_val) : (false, 0.0)
                else
                    (false, 0.0)
                end
            catch
                (false, 0.0)
            end
            if ok_lin[1]
                return (p_map[vnames[1]], ok_lin[2], false, 0, nothing, false)
            end
        end

        # General symbolic fallback: nonlinear (Hill / Michaelis-Menten / dynamic N(t)),
        # multi-parameter, or seasonal time-varying f(X, p, t) rate laws via Symbolics.build_function
        is_tv = (t_sym in vnames)
        for vn in vnames
            (haskey(sp_map, vn) || haskey(p_map, vn) || vn == t_sym) ||
                throw(ArgumentError("Unsupported symbol :$vn in rate expression $rate_expr"))
        end
        rfn = Symbolics.build_function(rate_expr, sp_vars, p_vars, t_var; expression=Val{false})
        return (0, 1.0, false, 0, rfn, is_tv)
    end

    for (r_i, spec) in enumerate(classified)
        rx = spec.rx
        rate_idx, rate_scale, div_pop, pop_idx, rfn, is_tv = parse_rate_expr(rx.rate)
        r_idx = Int[]
        r_st = Int[]
        net = zeros(Int, n_sp)
        for (sub, st) in zip(rx.substrates, rx.substoich)
            si = sp_map[_pf_strip_ns(sub)]
            push!(r_idx, si)
            push!(r_st, Int(st))
            net[si] -= Int(st)
        end
        for (prod, st) in zip(rx.products, rx.prodstoich)
            pi = sp_map[_pf_strip_ns(prod)]
            net[pi] += Int(st)
        end

        role = if spec.role == :transmission
            ROLE_TRANSMISSION
        elseif spec.role == :migration
            ROLE_MIGRATION
        elseif spec.role == :removal
            ROLE_REMOVAL
        else
            # Reject reactions that alter or consume infected compartments with unsupported stoichiometry
            # (e.g. importation 0 -> I, I -> 3I, or 2I -> ...) instead of silently labeling as :demographic
            if any(si in infected_idx for si in r_idx) || any(net[ii] != 0 for ii in infected_idx)
                throw(ArgumentError(
                    "Unsupported infected-compartment stoichiometry in reaction $(rx): " *
                    "expected 1->2 transmission, 1->1 migration, or 1->0 removal"))
            end
            ROLE_DEMOGRAPHIC
        end
        src_d = spec.parent_deme
        dst_d = spec.child_deme
        same_d = (role == ROLE_TRANSMISSION) && (src_d == dst_d)

        rname = Symbol("rxn_", r_i, "_", lowercase(string(spec.role)))
        nz_st = [(si, net[si]) for si in 1:n_sp if net[si] != 0]
        only_ur = hasproperty(rx, :only_use_rate) ? Bool(rx.only_use_rate) : false
        push!(compiled, CompiledReaction(
            rname, role, src_d, dst_d, same_d,
            rate_idx, rate_scale, div_pop, pop_idx,
            r_idx, r_st, net, nz_st, rfn, !isnothing(rfn), is_tv, only_ur,
        ))
    end

    ψ_idx = [haskey(ψ_params, s) ? p_map[ψ_params[s]] : 0 for s in infected_species]
    χ_idx = [haskey(χ_params, s) ? p_map[χ_params[s]] : 0 for s in infected_species]
    dest_idx = [haskey(destruct_targets, s) ? sp_map[destruct_targets[s]] : 0 for s in infected_species]

    can_sample = BitVector([ψ_idx[k] > 0 || χ_idx[k] > 0 for k in 1:m])
    can_branch = falses(m)
    for rx in compiled
        if rx.role == ROLE_TRANSMISSION
            can_branch[rx.src_deme] = true
        end
    end

    return StochasticPhyloModel(
        name, rn, sp_syms, all_p_syms, n_sp,
        infected_idx, infected_species, m, compiled,
        ψ_idx, χ_idx, dest_idx, can_sample, can_branch,
    )
end

"""
    pack_state(model::StochasticPhyloModel, u) -> Vector{Float64}

Pack a `NamedTuple` or `Dict{Symbol, <:Real}` of initial compartment counts into
the exact `model.species_names` ordering of the compiled Catalyst `ReactionSystem`.
"""
function pack_state(model::StochasticPhyloModel, u::NamedTuple)
    T = Float64
    for nm in model.species_names
        if hasproperty(u, nm)
            T = promote_type(T, typeof(getproperty(u, nm)))
        end
    end
    v = zeros(T, model.n_species)
    for (i, nm) in enumerate(model.species_names)
        v[i] = hasproperty(u, nm) ? T(getproperty(u, nm)) : zero(T)
    end
    return v
end

function pack_state(model::StochasticPhyloModel, u::AbstractDict{Symbol, <:Real})
    T = Float64
    for nm in model.species_names
        if haskey(u, nm)
            T = promote_type(T, typeof(u[nm]))
        end
    end
    return T[haskey(u, nm) ? T(u[nm]) : zero(T) for nm in model.species_names]
end

"""
    pack_params(model::StochasticPhyloModel, p) -> Vector{T}

Pack a `NamedTuple` or `Dict{Symbol, <:Real}` of parameter values into the
model's dense parameter vector in `model.param_names` order (preserving
`ForwardDiff.Dual` when present).
"""
function pack_params(model::StochasticPhyloModel, p::NamedTuple)
    T = Float64
    for nm in model.param_names
        if hasproperty(p, nm)
            T = promote_type(T, typeof(getproperty(p, nm)))
        end
    end
    v = zeros(T, length(model.param_names))
    for (i, nm) in enumerate(model.param_names)
        v[i] = hasproperty(p, nm) ? T(getproperty(p, nm)) : zero(T)
    end
    return v
end

function pack_params(model::StochasticPhyloModel, p::AbstractDict{Symbol, <:Real})
    T = Float64
    for nm in model.param_names
        if haskey(p, nm)
            T = promote_type(T, typeof(p[nm]))
        end
    end
    return T[haskey(p, nm) ? T(p[nm]) : zero(T) for nm in model.param_names]
end

@noinline function _eval_custom_rate_f64(rx::CompiledReaction, X, p, t::Float64)::Float64
    return Float64(rx.rate_fn(X, p, t))
end

@noinline function _eval_custom_rate_generic(rx::CompiledReaction, X, p, t)
    return rx.rate_fn(X, p, t)
end

"""
    eval_propensity(rx::CompiledReaction, X, p, t=0.0) -> Float64

Zero-allocation mass-action propensity evaluation (with general compiled symbolic
fallback `rx.rate_fn(X, p, t)` for nonlinear, state-dependent, or seasonal rate laws).
"""
@inline function eval_propensity(
    rx::CompiledReaction,
    X::AbstractVector{Float64},
    p::AbstractVector{Float64},
    t::Float64=0.0,
)::Float64
    rate = if !rx.has_custom_rate
        r = rx.rate_param_idx > 0 ? p[rx.rate_param_idx] * rx.rate_scale : rx.rate_scale
        if rx.div_pop
            pop = p[rx.pop_param_idx]
            pop > 0.0 || return 0.0
            r /= pop
        end
        r
    else
        r_c = _eval_custom_rate_f64(rx, X, p, t)
        isfinite(r_c) || throw(DomainError(r_c, "Custom reaction rate evaluated to non-finite value at t=$t"))
        r_c
    end
    rate > 0.0 || return 0.0
    if rx.only_use_rate
        @inbounds for j in eachindex(rx.reactant_idx)
            Float64(X[rx.reactant_idx[j]]) >= Float64(rx.reactant_stoich[j]) - 1e-9 || return 0.0
        end
        return rate
    end
    prod_val = 1.0
    @inbounds for j in eachindex(rx.reactant_idx)
        xj = Float64(X[rx.reactant_idx[j]])
        xj > 0.0 || return 0.0
        st = rx.reactant_stoich[j]
        if st == 1
            prod_val *= xj
        elseif st == 2
            prod_val *= xj * max(0.0, xj - 1.0) * 0.5
        else
            ff = xj
            fac = 1.0
            for k in 1:(st - 1)
                ff *= max(0.0, xj - k)
                fac *= (k + 1)
            end
            prod_val *= ff / fac
        end
    end
    return max(0.0, rate * prod_val)
end

@inline function eval_propensity(
    rx::CompiledReaction,
    X::AbstractVector{T1},
    p::AbstractVector{T2},
    t::Real=0.0,
) where {T1<:Real, T2<:Real}
    T = promote_type(Float64, T1, T2)
    rate = if !rx.has_custom_rate
        r = rx.rate_param_idx > 0 ? T(p[rx.rate_param_idx]) * T(rx.rate_scale) : T(rx.rate_scale)
        if rx.div_pop
            pop = T(p[rx.pop_param_idx])
            _primal_val(pop) > 0.0 || return zero(T)
            r /= pop
        end
        r
    else
        T(_eval_custom_rate_generic(rx, X, p, t))
    end
    _primal_val(rate) > 0.0 || return zero(T)
    if rx.only_use_rate
        @inbounds for j in eachindex(rx.reactant_idx)
            _primal_val(X[rx.reactant_idx[j]]) >= Float64(rx.reactant_stoich[j]) - 1e-9 || return zero(T)
        end
        return rate
    end
    prod_val = one(T)
    @inbounds for j in eachindex(rx.reactant_idx)
        xj = T(X[rx.reactant_idx[j]])
        _primal_val(xj) > 0.0 || return zero(T)
        st = rx.reactant_stoich[j]
        if st == 1
            prod_val *= xj
        elseif st == 2
            prod_val *= xj * max(zero(T), xj - one(T)) * T(0.5)
        else
            ff = xj
            fac = one(T)
            for k in 1:(st - 1)
                ff *= max(zero(T), xj - T(k))
                fac *= T(k + 1)
            end
            prod_val *= ff / fac
        end
    end
    val = rate * prod_val
    return _primal_val(val) > 0.0 ? val : zero(T)
end

"""
    solve_deterministic_reference(model, u0, pvec, tspan)

Deterministic ODE integration of the compiled Catalyst reaction system
(including destructive sampling outflow `χ_k * X_k`).
"""
function solve_deterministic_reference(
    model::StochasticPhyloModel,
    u0::AbstractVector{<:Real},
    pvec::Vector{Float64},
    tspan::Tuple{Float64, Float64},
)
    n_sp = model.n_species
    rxns = model.reactions
    inf_idx = model.infected_idx
    χ_idx = model.χ_param_idx
    dest_idx = model.destruct_target_idx
    m = model.n_demes

    function rhs!(du, u, p, t)
        fill!(du, 0.0)
        @inbounds for rx in rxns
            a = eval_propensity(rx, u, p, Float64(t))
            if a > 0.0
                for (si, st) in rx.nz_stoich
                    du[si] += st * a
                end
            end
        end
        @inbounds for k in 1:m
            ci = χ_idx[k]
            if ci > 0 && p[ci] > 0.0
                sp_i = inf_idx[k]
                rem = p[ci] * max(0.0, u[sp_i])
                du[sp_i] -= rem
                di = dest_idx[k]
                if di > 0
                    du[di] += rem
                end
            end
        end
        return nothing
    end

    prob = ODEProblem(rhs!, Float64.(u0), tspan, pvec)
    return solve(prob, Tsit5(); reltol=1e-7, abstol=1e-7)
end

"""
    make_lbdp_model() -> StochasticPhyloModel

Linear Birth-Death Process with non-destructive (`ψ`) and destructive (`χ`) sampling,
built natively as a `Catalyst.@reaction_network`.
"""
function make_lbdp_model()
    rn = @reaction_network LBDP begin
        λ, I --> 2I
        μ, I --> 0
    end
    return compile_catalyst_model(
        rn, [:I];
        ψ_params=Dict(:I => :ψ),
        χ_params=Dict(:I => :χ),
        name="Catalyst_LBDP",
    )
end

"""
    make_sir_model() -> StochasticPhyloModel

SIR model with optional waning immunity `ω`, non-destructive sampling `ψ`, and
destructive sampling `χ` (`I -> R`).
"""
function make_sir_model()
    rn = @reaction_network SIR begin
        β / pop, S + I --> 2I
        γ, I --> R
        ω, R --> S
    end
    return compile_catalyst_model(
        rn, [:I];
        ψ_params=Dict(:I => :ψ),
        χ_params=Dict(:I => :χ),
        destruct_targets=Dict(:I => :R),
        pop_param=:pop,
        name="Catalyst_SIR",
    )
end

"""
    make_seir_model(; destruct_to_R=false) -> StochasticPhyloModel

SEIR model with optional waning immunity `ω`, non-destructive sampling `ψ`, and
destructive sampling `χ`. Set `destruct_to_R=true` to route destructively sampled
infectives into `R` (closed population), or `false` (default, matching `PhyloPOMP.jl`).
"""
function make_seir_model(; destruct_to_R::Bool=false)
    rn = @reaction_network SEIR begin
        β / pop, S + I --> E + I
        σ, E --> I
        γ, I --> R
        ω, R --> S
    end
    dest = destruct_to_R ? Dict(:I => :R) : Dict{Symbol, Symbol}()
    return compile_catalyst_model(
        rn, [:E, :I];
        ψ_params=Dict(:I => :ψ),
        χ_params=Dict(:I => :χ),
        destruct_targets=dest,
        pop_param=:pop,
        name="Catalyst_SEIR",
    )
end

"""
    SkylineSchedule

Piecewise-constant epoch schedule of model parameter vectors over `K` epochs separated
by strictly increasing `change_times` (`length == K - 1`). Epoch `1` covers
`t < change_times[1]`, epoch `k` covers `change_times[k-1] <= t < change_times[k]`,
and epoch `K` covers `t >= change_times[K-1]`.
"""
struct SkylineSchedule
    change_times::Vector{Float64}
    epoch_params::Vector{Vector{Float64}}
end

function SkylineSchedule(model::StochasticPhyloModel, change_times::AbstractVector{<:Real},
                         epoch_params::AbstractVector)
    ct = Float64.(change_times)
    issorted(ct; lt=<=) || throw(ArgumentError("SkylineSchedule change_times must be strictly increasing"))
    length(epoch_params) == length(ct) + 1 ||
        throw(ArgumentError("SkylineSchedule requires length(epoch_params) == length(change_times) + 1"))
    pvecs = [p isa Vector{Float64} ? copy(p) : pack_params(model, p) for p in epoch_params]
    return SkylineSchedule(ct, pvecs)
end

@inline function skyline_params_at(sk::SkylineSchedule, t::Float64)::Vector{Float64}
    # Find first change_time strictly greater than t + 1e-12
    idx = 1
    @inbounds for ct in sk.change_times
        if t + 1e-12 >= ct
            idx += 1
        else
            break
        end
    end
    return @inbounds sk.epoch_params[idx]
end

"""
    CaseCountData(t_edges, counts; reporting_rate=1.0, reporting_param=nothing,
                  obs_model=:poisson, dispersion=10.0, count_role=ROLE_TRANSMISSION)

Binned epidemiological case-count / incidence surveillance series for joint
phylogeny + incidence particle filtering (EpiFusion / TimTam-style data fusion).
- `t_edges`: strictly increasing bin edges `[t_0, t_1, ..., t_B]` (`length == B + 1`).
- `counts`: nonnegative integer observed counts `[y_1, ..., y_B]` (`length == B`).
- `reporting_rate`: fixed reporting probability `p_rep > 0` (overridden by `reporting_param` if supplied).
- `obs_model`: `:poisson` or `:negbin` (Negative Binomial with dispersion `dispersion`).
- `count_role`: `ROLE_TRANSMISSION` (new infections) or `ROLE_REMOVAL` (recoveries/detections).
"""
struct CaseCountData
    t_edges::Vector{Float64}
    counts::Vector{Int}
    reporting_rate::Float64
    reporting_param_idx::Int
    obs_model::Symbol
    dispersion::Float64
    count_role::ReactionRole
end

function CaseCountData(t_edges::AbstractVector{<:Real}, counts::AbstractVector{<:Integer};
                       reporting_rate::Real=1.0,
                       reporting_param::Union{Nothing,Symbol}=nothing,
                       model::Union{Nothing,StochasticPhyloModel}=nothing,
                       obs_model::Symbol=:poisson,
                       dispersion::Real=10.0,
                       count_role::ReactionRole=ROLE_TRANSMISSION)
    edges = Float64.(t_edges)
    cnts = Int.(counts)
    length(edges) == length(cnts) + 1 ||
        throw(ArgumentError("length(t_edges) must equal length(counts) + 1"))
    issorted(edges; lt=<=) || throw(ArgumentError("t_edges must be strictly increasing"))
    all(>=(0), cnts) || throw(ArgumentError("counts must be nonnegative"))
    obs_model in (:poisson, :negbin) || throw(ArgumentError("obs_model must be :poisson or :negbin"))
    Float64(dispersion) > 0.0 || throw(ArgumentError("dispersion must be positive"))
    Float64(reporting_rate) > 0.0 || throw(ArgumentError("reporting_rate must be positive"))
    rp_idx = 0
    if reporting_param !== nothing
        model !== nothing || throw(ArgumentError("`model` must be supplied when `reporting_param` is set"))
        idx = findfirst(==(reporting_param), model.param_names)
        idx !== nothing || throw(ArgumentError("reporting_param :$reporting_param not found in model.param_names"))
        rp_idx = idx
    end
    return CaseCountData(edges, cnts, Float64(reporting_rate), rp_idx, obs_model, Float64(dispersion), count_role)
end

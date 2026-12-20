# ==============================================================================
# phylo_interfaces.jl
# PhyloInterfaces.jl contract implementations for DatedTree, TFGY, TreeDatingResult,
# and generic dispatch accepting any AbstractPhyloTree / AbstractTimeTree /
# PhyloInterfaces.trees-compatible posterior container (e.g. PhyloInference.TimeTree,
# UnrootedTree, PhyloPosterior) seamlessly across Phylodynamics.jl!
# ==============================================================================

# ------------------------------------------------------------------------------
# 1. PhyloInterfaces Contract for DatedTree, TFGY, and TreeDatingResult
# ------------------------------------------------------------------------------

ntips(bdt::DatedTree) = bdt.n
ninternal(bdt::DatedTree) = bdt.Nnode
ntotal_nodes(bdt::DatedTree) = bdt.n + bdt.Nnode
root_node(bdt::DatedTree) = bdt.n + 1
tip_labels(bdt::DatedTree) = bdt.tree.tip_label
edge_matrix(bdt::DatedTree) = (bdt.tree.edge, bdt.tree.edge_length)
branch_lengths(bdt::DatedTree) = bdt.tree.edge_length
tip_dates(bdt::DatedTree) = bdt.sampleTimes
tip_states(bdt::DatedTree) = bdt.tree.tip_state
node_heights(bdt::DatedTree) = bdt.heights
node_times(bdt::DatedTree) = bdt.maxSampleTime .- bdt.heights
root_distances(bdt::DatedTree) = root_distances(bdt.tree)
root_height(bdt::DatedTree) = bdt.maxHeight
write_newick(bdt::DatedTree; kwargs...) = write_newick(bdt.tree; kwargs...)

# PhyloInterfaces contract for MGPTree <: AbstractTimeTree
ntips(mgp::MGPTree) = mgp.n_terminal + mgp.n_inline
ninternal(mgp::MGPTree) = mgp.n_branches + mgp.n_inline
ntotal_nodes(mgp::MGPTree) = ntips(mgp) + ninternal(mgp)
root_node(mgp::MGPTree) = ntips(mgp) + 1
tip_labels(mgp::MGPTree) = mgp.n_inline == 0 ? mgp.tip_labels : vcat(mgp.tip_labels, String["sa_$i" for i in 1:mgp.n_inline])
edge_matrix(mgp::MGPTree) = edge_matrix(PhyloTree(mgp))
branch_lengths(mgp::MGPTree) = branch_lengths(PhyloTree(mgp))
tip_dates(mgp::MGPTree) = tip_dates(PhyloTree(mgp))
tip_states(mgp::MGPTree) = tip_states(PhyloTree(mgp))
node_times(mgp::MGPTree) = node_times(PhyloTree(mgp))
node_heights(mgp::MGPTree) = node_heights(PhyloTree(mgp))
root_distances(mgp::MGPTree) = root_distances(PhyloTree(mgp))
root_height(mgp::MGPTree) = root_height(PhyloTree(mgp))
write_newick(mgp::MGPTree; kwargs...) = write_newick(PhyloTree(mgp); kwargs...)

demes(tfgy::TFGY) = tfgy.demes
ndemes(tfgy::TFGY) = length(tfgy.demes)
trajectory_times(tfgy::TFGY) = tfgy.times
trajectory_heights(tfgy::TFGY) = [max(0.0, Float64(tfgy.times[1]) - Float64(t)) for t in tfgy.times]
birth_matrices(tfgy::TFGY) = tfgy.Fs
migration_matrices(tfgy::TFGY) = tfgy.Gs
population_vectors(tfgy::TFGY) = tfgy.Ys

trees(tdr::TreeDatingResult) = (tdr.tree,)

function read_newick(::Type{DatedTree}, newick_str::AbstractString; T_sample::Float64 = 12.85, kwargs...)
    return DatedTree(read_newick(PhyloTree, newick_str; T_sample = T_sample); kwargs...)
end

function read_newick(::Type{MGPTree}, newick_str::AbstractString; kwargs...)
    return parse_mgp_newick(newick_str; kwargs...)
end

# ------------------------------------------------------------------------------
# 2. Generic AbstractPhyloTree -> PhyloTree / DatedTree / MGPTree Converters
# ------------------------------------------------------------------------------

function _to_phylo_tree_generic(
    tr::AbstractPhyloTree;
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    demes::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    default_state::Int = 1
)::PhyloTree
    tr isa PhyloTree && return tr
    tr isa DatedTree && return tr.tree
    if tr isa MGPTree
        pt = PhyloTree(tr; default_state = default_state)
        if tip_states !== nothing
            length(tip_states) == ntips(pt) || throw(DimensionMismatch("tip_states length ($(length(tip_states))) != ntips ($(ntips(pt)))"))
            return PhyloTree(pt.edge, pt.edge_length, pt.tip_label, Int.(collect(tip_states)); node_time = pt.node_time, nnode = pt.nnode)
        end
        return pt
    end
    # Defer to specialized PhyloTree(::ConcreteTree; ...) if defined by an extension,
    # otherwise construct generically from the PhyloInterfaces APE contract
    nt = ntips(tr)
    ni = ninternal(tr)
    edge, el = edge_matrix(tr)
    lbls = String.(collect(tip_labels(tr)))
    st = if tip_states !== nothing
        length(tip_states) == nt || throw(DimensionMismatch("tip_states length ($(length(tip_states))) != ntips ($nt)"))
        Int.(collect(tip_states))
    else
        ts_tr = PhyloInterfaces.tip_states(tr)
        ts_tr !== nothing ? Int.(collect(ts_tr)) : fill(default_state, nt)
    end
    ntimes = tr isa AbstractTimeTree ? Float64.(collect(node_times(tr))) : Float64[]
    return PhyloTree(edge, Float64.(collect(el)), lbls, st; node_time = ntimes, nnode = ni)
end

function PhyloTree(
    tr::AbstractPhyloTree;
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    demes::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    default_state::Int = 1
)
    return _to_phylo_tree_generic(tr; tip_states = tip_states, demes = demes, default_state = default_state)
end

function DatedTree(
    tr::AbstractTimeTree;
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    sampleStates::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    demes::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    minEdgeLength::Float64 = 1e-6
)
    tr isa DatedTree && return tr
    dvec = if demes !== nothing
        String.(collect(demes))
    elseif sampleStates !== nothing
        ["deme_$k" for k in 1:size(sampleStates, 2)]
    elseif tip_states !== nothing
        ["Y$k" for k in 1:max(1, maximum(tip_states))]
    else
        ["Y1", "Y2"]
    end
    pt = PhyloTree(tr; tip_states = tip_states, demes = dvec)
    return DatedTree(
        pt;
        sampleTimes = Float64.(collect(tip_dates(tr))),
        sampleStates = sampleStates,
        demes = dvec,
        minEdgeLength = minEdgeLength
    )
end

DatedTree(tdr::TreeDatingResult; kwargs...) = DatedTree(tdr.tree; kwargs...)

function mgp_tree(
    tr::AbstractTimeTree;
    t0::Union{Nothing, Real} = nothing,
    tf::Union{Nothing, Real} = nothing,
    root_stem::Bool = true,
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    use_tip_states::Bool = false,
    deme_names::AbstractVector{<:AbstractString} = String[]
)
    dnames = String.(collect(deme_names))
    pt = PhyloTree(tr; tip_states = tip_states, demes = isempty(dnames) ? nothing : dnames)
    ntimes = node_times(tr)
    t_root = minimum(ntimes)
    t_max = maximum(ntimes)
    t0_val = t0 === nothing ? t_root : Float64(t0)
    tf_val = tf === nothing ? t_max : Float64(tf)
    use_st = use_tip_states || tip_states !== nothing || !isempty(dnames)
    return mgp_tree(pt; t0 = t0_val, tf = tf_val, root_stem = root_stem, use_tip_states = use_st, deme_names = dnames)
end

# ------------------------------------------------------------------------------
# 3. Seamless Generic Dispatch for Dating, Coalescent, SAASI & Ensemble APIs
# ------------------------------------------------------------------------------

# Molecular clock dating directly on any AbstractPhyloTree (e.g. PhyloInference.UnrootedTree)
rtt_root(tree::AbstractPhyloTree, tip_dates_in::AbstractVector{<:Real}) =
    rtt_root(PhyloTree(tree), tip_dates_in)

lsd_date(tree::AbstractPhyloTree, tip_dates_in::AbstractVector{<:Real}; kwargs...) =
    lsd_date(PhyloTree(tree), tip_dates_in; kwargs...)

treedater_date(tree::AbstractPhyloTree, tip_dates_in::AbstractVector{<:Real}; kwargs...) =
    treedater_date(PhyloTree(tree), tip_dates_in; kwargs...)

# Structured coalescent likelihood & ACE directly on any AbstractTimeTree or TreeDatingResult
function colik(
    tree::AbstractTimeTree,
    theta::AbstractDict,
    dm::Function;
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    sampleStates::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    demes::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    kwargs...
)
    bdt = DatedTree(tree; tip_states = tip_states, sampleStates = sampleStates, demes = demes)
    return colik(bdt, theta, dm; kwargs...)
end

colik(tdr::TreeDatingResult, theta::AbstractDict, dm::Function;
      tip_states = nothing, sampleStates = nothing, demes = nothing, kwargs...) =
    colik(DatedTree(tdr; tip_states = tip_states, sampleStates = sampleStates, demes = demes), theta, dm; kwargs...)

function colik_pik_fgy(
    tree::AbstractTimeTree,
    tfgy::TFGY;
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    sampleStates::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    demes::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    kwargs...
)
    dvec = demes === nothing ? tfgy.demes : demes
    bdt = DatedTree(tree; tip_states = tip_states, sampleStates = sampleStates, demes = dvec)
    return colik_pik_fgy(bdt, tfgy; kwargs...)
end

colik_pik_fgy(tdr::TreeDatingResult, tfgy::TFGY;
              tip_states = nothing, sampleStates = nothing, demes = nothing, kwargs...) =
    colik_pik_fgy(DatedTree(tdr; tip_states = tip_states, sampleStates = sampleStates, demes = demes === nothing ? tfgy.demes : demes), tfgy; kwargs...)

function ace(
    tree::AbstractTimeTree,
    tfgy::TFGY;
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    sampleStates::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    demes::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    kwargs...
)
    dvec = demes === nothing ? tfgy.demes : demes
    bdt = DatedTree(tree; tip_states = tip_states, sampleStates = sampleStates, demes = dvec)
    return ace(bdt, tfgy; kwargs...)
end

ace(tdr::TreeDatingResult, tfgy::TFGY;
    tip_states = nothing, sampleStates = nothing, demes = nothing, kwargs...) =
    ace(DatedTree(tdr; tip_states = tip_states, sampleStates = sampleStates, demes = demes === nothing ? tfgy.demes : demes), tfgy; kwargs...)

function ace(
    tree::AbstractTimeTree,
    theta::AbstractDict,
    dm::Function;
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    sampleStates::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    demes::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    kwargs...
)
    bdt = DatedTree(tree; tip_states = tip_states, sampleStates = sampleStates, demes = demes)
    return ace(bdt, theta, dm; kwargs...)
end

ace(tdr::TreeDatingResult, theta::AbstractDict, dm::Function;
    tip_states = nothing, sampleStates = nothing, demes = nothing, kwargs...) =
    ace(DatedTree(tdr; tip_states = tip_states, sampleStates = sampleStates, demes = demes), theta, dm; kwargs...)

# Island & skyline-island ML directly on any AbstractTimeTree or TreeDatingResult
phylandml(tree::AbstractTimeTree; tip_states = nothing, demes = nothing, kwargs...) =
    phylandml(PhyloTree(tree; tip_states = tip_states, demes = demes); kwargs...)

phylandml(tdr::TreeDatingResult; kwargs...) = phylandml(tdr.tree; kwargs...)

skyline_island_ml(tree::AbstractTimeTree; tip_states = nothing, demes = nothing, kwargs...) =
    skyline_island_ml(PhyloTree(tree; tip_states = tip_states, demes = demes); kwargs...)

skyline_island_ml(tdr::TreeDatingResult; kwargs...) = skyline_island_ml(tdr.tree; kwargs...)

# SAASI directly on any AbstractTimeTree or TreeDatingResult
function saasi(
    tree::AbstractTimeTree,
    Q::AbstractMatrix{<:Real},
    pars::SAASIParams;
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    kwargs...
)
    return saasi(PhyloTree(tree; tip_states = tip_states, demes = pars.states), Q, pars; kwargs...)
end

saasi(tdr::TreeDatingResult, Q::AbstractMatrix{<:Real}, pars::SAASIParams; kwargs...) =
    saasi(tdr.tree, Q, pars; kwargs...)

function saasi_loglik(
    tree::AbstractTimeTree,
    Q::AbstractMatrix{<:Real},
    lambda::AbstractVector{<:Real},
    mu::AbstractVector{<:Real},
    psi::AbstractVector{<:Real};
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    demes::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    kwargs...
)
    return saasi_loglik(PhyloTree(tree; tip_states = tip_states, demes = demes), Q, lambda, mu, psi; kwargs...)
end

saasi_loglik(tdr::TreeDatingResult, Q::AbstractMatrix{<:Real}, lambda::AbstractVector{<:Real},
             mu::AbstractVector{<:Real}, psi::AbstractVector{<:Real}; kwargs...) =
    saasi_loglik(tdr.tree, Q, lambda, mu, psi; kwargs...)

function fit_saasi_ml(
    tree::AbstractTimeTree,
    pars::SAASIParams;
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    kwargs...
)
    return fit_saasi_ml(PhyloTree(tree; tip_states = tip_states, demes = pars.states), pars; kwargs...)
end

fit_saasi_ml(tdr::TreeDatingResult, pars::SAASIParams; kwargs...) =
    fit_saasi_ml(tdr.tree, pars; kwargs...)

# Ensemble island coalescent on ANY AbstractVector{<:AbstractPhyloTree} OR posterior container
# implementing `PhyloInterfaces.trees(posterior)` (such as `PhyloInference.PhyloPosterior`)!
function ensemble_island_coalescent(
    tree_vec::AbstractVector{<:AbstractPhyloTree};
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    demes::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    kwargs...
)::IslandEnsembleFit
    pts = PhyloTree[PhyloTree(t; tip_states = tip_states, demes = demes) for t in tree_vec]
    return ensemble_island_coalescent(pts; kwargs...)
end

function ensemble_island_coalescent(
    posterior;
    tree_name::Union{Nothing, Symbol} = nothing,
    max_trees::Union{Nothing, Int} = nothing,
    tip_states::Union{Nothing, AbstractVector{Int}} = nothing,
    demes::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    kwargs...
)::IslandEnsembleFit
    ts_all = tree_name === nothing ? trees(posterior) : trees(posterior; name = tree_name)
    ts_vec = collect(AbstractPhyloTree, ts_all)
    if max_trees !== nothing && length(ts_vec) > max_trees
        idx = round.(Int, range(1, length(ts_vec); length = max_trees))
        ts_vec = ts_vec[idx]
    end
    return ensemble_island_coalescent(ts_vec; tip_states = tip_states, demes = demes, kwargs...)
end

"""
    Phylodynamics

Julia package for epidemiological phylodynamics, providing:
1. Structured coalescent simulation and demographic ODE integration (`ModelFGY`, `SampleConfiguration`, `SimTree`, `solveodes`, `tonewick`, `distancematrix`).
2. Structured coalescent likelihoods and ancestral character estimation (`DatedTree`, `TFGY`, `build_demographic_process`, `colik` / `colik_pik_fgy` with Volz 2012 marginal `:SC`, `:PL2`, `:PL1`, and `:QL` approximations, `solvePikSC`, `solvePikL1`, `solvePikL0`, `solveQAL`, and forward-backward `ace`).
3. Equilibrium and skyline island-model structured coalescent inference (`gen_island_model`, `gen_skyline_island_model`, `tips2states`, `island_coalescent_ml`, `skyline_island_ml`, `phylandml`, `confint_island_coalescent`, `boot_island_coalescent`, `expected_ctmc_jumps`, `stochastic_map_jumps`).
4. `ModelingToolkit.jl` / `Catalyst.jl` reaction-network tree generation (`TreeProblem`, `CoalescentStepper`, `ForwardSSAStepper`, `ReMASTERStepper`), forward ODE (`OrdinaryDiffEq.jl`), and exact stochastic SSA (`JumpProcesses.jl`) simulation.
5. Non-exponential infectious period models via the Generalized Linear Chain Trick (`PhaseTypeSpec`, `solve_glct_tfgy`, `endemic_glct_tfgy`, `glct_sc_loglik`) and continuum infection-age PDEs (`InfectionAgeKernel`, `solve_infection_age_pde`).
6. Exact Kingman/Sackin master equations and single-/multi-deme higher-order coalescent moment closures (`MF1`, `LNA`, `NMC2`, `NB2`, `NB2Simplex`, `NMC3`, `solve_single_deme_moments`, `solve_structured_moments`, `multi_time_moments`, `gaussian_synthetic_loglik`), selectable parsimony ODEs (`solve_coalescent_odes`), and binary Mk2 inference. The two-host study is available via `using Phylodynamics.Zoonosis`.
7. Molecular clock dating (`parse_tip_dates`, `rtt_root`, `lsd_date`, `treedater_date`).
8. Forward-in-time stochastic epidemic phylodynamics (`MGPTree`, `parse_mgp_newick`, `mgp_tree`, `lbdp_exact`, `compile_catalyst_model`, `run_rb_pf`, `SCBridgeGuide`, `build_sc_bridge_guide`, `SkylineSchedule`, `RhoSamplePulse`, `CaseCountData`, `StochasticPhyloLogLik`, `run_cpm_pmmh`, `run_exact_da_pmmh`, `run_mif2`, `run_mif2_multistart`) combining continuous marginal lineage-state probabilities, hybrid exact-jump / Chemical Langevin diffusion, Volz (2012) structured-coalescent bridge guiding, particle MCMC, exact-on-target delayed-acceptance MCMC, and iterated filtering (IF2).
"""
module Phylodynamics

using CSV
using CairoMakie
using Catalyst
using DataFrames
using Dates
using DelimitedFiles
using DiffEqBase
using DiffEqCallbacks
using Distributions
using ForwardDiff
using Interpolations
using JumpProcesses
using LinearAlgebra
using MacroTools
using ModelingToolkit
using Optim
using OrdinaryDiffEqCore
using OrdinaryDiffEqRosenbrock
using OrdinaryDiffEqTsit5
using OrdinaryDiffEqVerner
using PhyloInterfaces
import PhyloInterfaces: ntips,
                        ninternal,
                        ntotal_nodes,
                        root_node,
                        is_tip,
                        is_root,
                        tip_labels,
                        edge_matrix,
                        branch_lengths,
                        tree_length,
                        tip_dates,
                        tip_states,
                        node_heights,
                        node_times,
                        root_distances,
                        root_height,
                        read_newick,
                        write_newick,
                        trees,
                        demes,
                        ndemes,
                        trajectory_heights,
                        trajectory_times,
                        birth_matrices,
                        migration_matrices,
                        population_vectors
using Printf
using Random
using SciMLBase
using StableRNGs
using Statistics
using StatsBase
using Symbolics

# Export core types and tree utilities (re-exporting shared PhyloInterfaces verbs)
export AbstractPhyloTree,
       AbstractUnrootedTree,
       AbstractRootedTree,
       AbstractTimeTree,
       AbstractDemographicTrajectory,
       PhyloTree,
       ntips,
       ninternal,
       ntotal_nodes,
       root_node,
       is_tip,
       is_root,
       tip_labels,
       edge_matrix,
       branch_lengths,
       tree_length,
       tip_dates,
       tip_states,
       read_newick,
       read_newick_file,
       write_newick,
       write_newick_file,
       collapse_singletons,
       postorder_edges,
       node_heights,
       node_times,
       root_distances,
       root_height,
       node_depths,
       trees,
       demes,
       ndemes,
       trajectory_heights,
       trajectory_times,
       birth_matrices,
       migration_matrices,
       population_vectors,
       cherry_assortativity,
       sackin_index,

       # Coalescent.jl API
       RXN_BIRTH,
       RXN_MIG,
       RXN_DEATH,
       RXN_DYNVAR,
       SAMPLE,
       COALESCENT,
       MIGRATION,
       RECOMBINATION,
       ALGO_MARKOV,
       ALGO_STATIONARY,
       CoalescentReaction,
       ModelFGY,
       solveodes,
       SampleConfiguration,
       Event,
       SimTree,
       tonewick,
       distancematrix,
       simtree_to_phylotree,
       phylotree_to_simtree,

       # Structured Coalescent & Island Model Likelihoods
       DatedTree,
       TFGY,
       build_demographic_process,
       eventTimes2extant,
       update_alpha0,
       rco_finite_size_correction2!,
       solvePikL0,
       solvePikL1,
       solvePikSC,
       solveQAL,
       solveQfwd0,
       colik,
       colik_pik,
       colik_pik_fgy,
       sc_colik,
       ace,
       expected_ctmc_jumps,
       expected_branch_jumps,
       stochastic_map_jumps,
       gen_island_model,
       gen_skyline_island_model,
       tips2states,
       PhylandFit,
       PhylandProfile,
       SkylineIslandFit,
       IslandEnsembleFit,
       phylandml,
       skyline_island_ml,
       confint_phylandml,
       laplace_confint_phylandml,
       boot_phylandml,
       ensemble_island_coalescent,
       island_coalescent_ml,
       confint_island_coalescent,
       boot_island_coalescent,

       # ModelingToolkit.jl / Catalyst.jl Tree Simulation
       PhyloReactionSpec,
       TreeProblem,
       CoalescentStepper,
       ForwardSSAStepper,
       ReMASTERStepper,
       ForwardBackwardSSAStepper,
       classify_phylodynamic_reactions,
       reaction_system_to_fgy,
       simulate_tracked_ssa,
       simulate_forward_master_tree,
       simulate_remaster_tree,
       simulate_forward_lineage_tree,
       simulate_forward_backward_tree,

       # Analytical Coalescent ODEs
       solve_coalescent_odes,

       # Generalized Linear Chain Trick (GLCT) phase-type models & infection-age PDE
       PhaseTypeSpec,
       nstages,
       ph_moments,
       ph_survival,
       ph_pdf,
       beta0_for_R0,
       beta0_for_growth_rate,
       R0_euler_lotka,
       exact_growth_rate,
       stable_stage_distribution,
       ph_exponential,
       ph_erlang,
       ph_hyperexponential,
       ph_erlang_mixture,
       ph_seir,
       ph_peaked_shedding,
       ph_step_shedding,
       build_glct_sir_system,
       solve_glct_tfgy,
       endemic_glct_tfgy,
       glct_sc_loglik,
       InfectionAgeKernel,
       kernel_fixed,
       kernel_gamma,
       kernel_weibull,
       kernel_lognormal,
       kernel_from_phasetype,
       euler_lotka_beta0,
       solve_infection_age_pde,
       solve_infection_age_tfgy,

       # Exact Kingman master equations & structured coalescent moment closures
       MomentClosure,
       MF1,
       MF1Corr,
       LNA,
       NMC2,
       Gamma2,
       LN2,
       NB2,
       NB2Simplex,
       NMC3,
       StructuredMomentLayout,
       exact_kingman_analytical,
       exact_sackin_mean_var,
       solve_exact_nlft_master,
       solve_exact_al_master,
       solve_exact_sackin_master,
       solve_exact_2deme_alc_master,
       solve_single_deme_moments,
       solve_single_deme_sackin_moments,
       estimate_tmrca_from_moments,
       solve_structured_moments,
       marginal,
       multi_time_moments,
       multi_time_mahalanobis,
       gaussian_synthetic_loglik,
       newman_assortativity_moments,
       normalized_cherry_moments,
       normalized_sackin_moments,

       # Binary character inference & robust sandwich SEs
       parsimony_counts,
       fit_mk2_ml,
       godambe_sandwich,

       # Molecular clock dating (LSD2 / RLsd2 and treedater)
       TreeDatingResult,
       parse_tip_dates,
       reroot_on_edge,
       rtt_root,
       lsd_date,
       treedater_date,

       # Forward-in-time stochastic epidemic particle filtering & CPM-PMMH
       MGPEventType,
       MGP_ROOT,
       MGP_BRANCH,
       MGP_INLINE_SAMPLE,
       MGP_TERMINAL_SAMPLE,
       MGP_EPOCH,
       MGPEvent,
       MGPTree,
       RhoSamplePulse,
       inject_epoch_events,
       shift_tree_t0,
       parse_mgp_newick,
       mgp_tree,
       mgp_tree_from_arrays,
       lbdp_exact,
       lbdp_exact_loglik,
       simulate_mgp_tree,
       mgp_exact_loglik,
       ReactionRole,
       ROLE_TRANSMISSION,
       ROLE_MIGRATION,
       ROLE_REMOVAL,
       ROLE_DEMOGRAPHIC,
       CompiledReaction,
       StochasticPhyloModel,
       SkylineSchedule,
       skyline_params_at,
       CaseCountData,
       compile_catalyst_model,
       pack_state,
       pack_params,
       eval_propensity,
       solve_deterministic_reference,
       make_lbdp_model,
       make_sir_model,
       make_seir_model,
       FSMarkovGuide,
       build_fsmarkov_guide,
       PFDiagnostics,
       PFResult,
       DoobGuide,
       build_doob_guide,
       build_doob_guide!,
       SCBridgeGuide,
       build_sc_bridge_guide,
       eval_sc_relhaz,
       sc_to_fsmarkov_guide,
       build_model_fsmarkov_guide,
       update_model_fsmarkov_guide!,
       update_model_causal_guide!,
       PFNoise,
       propose_correlated_noise,
       propose_correlated_noise!,
       RBParticleFilterWorkspace,
       rebind_tree!,
       ExactJumpCRNNoise,
       propose_correlated_ssa_noise,
       propose_correlated_ssa_noise!,
       PFEventSnapshot,
       PFPrefixCheckpoint,
       pf_prefix_match_index,
       pf_loglik_seeded!,
       pf_loglik_prefix!,
       run_rb_pf,
       PMMHResult,
       StochasticPhyloLogLik,
       integrated_autocorrelation_time,
       split_rhat,
       run_cpm_pmmh,
       ExactDAPMMHResult,
       run_exact_da_pmmh,
       MIF2Result,
       MIF2MultiStartResult,
       run_mif2,
       run_mif2_multistart,
       sc_laplace_warmstart,
       SCSurrogateWorkspace,
       sc_prepare_demography!,
       sc_case_data_loglik,
       sc_mgp_surrogate_tree_pass,
       sc_mgp_surrogate_loglik,
       sc_mgp_surrogate_loglik_ad,
       build_sc_da_surrogate,
       sc_mgp_laplace_fit,

       # Sampling-Aware Ancestral State Inference (SAASI / MTBD)
       SAASIParams,
       SAASIResult,
       SAASIFit,
       BDSParamsEstimate,
       bds_single_type_loglik,
       estimate_bds_parameters,
       estimate_transition_rates,
       saasi_loglik,
       saasi,
       fit_saasi_ml,
       sim_bds_tree,
       MTBDParams,
       MTBDAdjointGrad,
       mtbd_ace,
       mtbd_loglik_arrays,
       mtbd_loglik_and_height_grad!,
       mtbd_loglik_and_full_grad!,
       mtbd_skyline_loglik_arrays,
       mtbd_skyline_loglik_and_height_grad!,
       mtbd_skyline_loglik_and_full_grad!,
       verify_volz_mtbd_duality,
       nonlinear_mtbd_ace

include("types_and_trees.jl")
include("coalescent_base.jl")
include("phydynr_phyland.jl")
include("sc_ode.jl")
include("stochastic_mapping.jl")
include("skyline_island.jl")
include("reaction_network.jl")
include("glct.jl")
include("infection_age_pde.jl")
include("remaster.jl")
include("coalescent_moments.jl")
include("moments/exact_kingman.jl")
include("moments/single_deme_closures.jl")
include("moments/structured_closures.jl")
include("inference.jl")
include("tree_dating.jl")
include("tree_layout.jl")
include("saasi.jl")
include("mtbd_duality.jl")
include("stochastic_pf/mgp_tree.jl")
include("stochastic_pf/catalyst_stochastic_model.jl")
include("stochastic_pf/mgp_simulator.jl")
include("stochastic_pf/fsmarkov_guide.jl")
include("stochastic_pf/sc_bridge_guide.jl")
include("stochastic_pf/rb_guided_pf.jl")
include("stochastic_pf/sc_da_proposal.jl")
include("stochastic_pf/cpm_pmmh.jl")
include("stochastic_pf/mif2.jl")
include("phylo_interfaces.jl")
include("zoonosis/Zoonosis.jl")

function __init__()
    PhyloInterfaces.register_newick_reader!(PhyloTree; priority = 5, kwarg_hint = :T_sample)
end

end # module Phylodynamics

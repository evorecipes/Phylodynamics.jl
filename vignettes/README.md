# Vignettes

GitHub Pages publishes these sources as full Documenter tutorials. Every Julia
cell is converted to a shared, named `@example` block and executed on each build;
errors fail the build. To build the tutorials together with the API reference:

```sh
cd Phylodynamics.jl
julia --project=docs -e 'using Pkg; Pkg.develop(PackageSpec(path=pwd())); Pkg.instantiate()'
julia --project=docs docs/make.jl
```

Each subdirectory holds one Quarto document (Julia engine) that can be rendered on its own:

```sh
cd Phylodynamics.jl/vignettes
julia --project=. -e 'using Pkg; Pkg.develop(path=".."); Pkg.instantiate()'
quarto render 01-reaction-networks/reaction-networks.qmd   # one vignette
quarto render                                              # all of them
```

The vignettes progress from reaction-network specification and epidemic simulation to structured coalescent inference, non-exponential infectious periods, higher-order coalescent moment closures, molecular clock dating, and forward-in-time stochastic particle filtering:

| # | Vignette | What it shows |
|:--|:---------|:--------------|
| 1 | `01-reaction-networks` | Defining two-host zoonotic models with `ModelingToolkit.jl` and `Catalyst.jl`; automatic stoichiometric classification of transmission ($F_{kl}$), migration ($G_{kl}$), removal ($D_k$), and demographic reactions; deterministic ODE (`Tsit5`) and exact Gillespie SSA (`JumpProcesses.jl`) trajectories across Models 1, 2, and 3 |
| 2 | `02-tree-simulation` | Formulating a `TreeProblem` with `Pair` maps (`[Y1 => 80, Y2 => 40]`) and simulating phylogenies via deterministic structured coalescent (`CoalescentStepper`), forward-in-time individual-lineage SSA (`ForwardSSAStepper`), and forward-backward reaction event tracing (`ReMASTERStepper` / `ForwardBackwardSSAStepper`) |
| 3 | `03-coalescent-parsimony-odes` | The 37-state backward structured coalescent ODEs (`solve_coalescent_odes`): expected true jumps ($J^*_{12}, J^*_{21}$), the three parsimony flow priors ($1\to 2$ Camin–Sokal, $2\to 1$ reverse Camin–Sokal, and 6-state bidirectional Fitch), cherry assortativity $r$, normalized Sackin tree imbalance $I_S^*$, and topological detection of reverse zoonosis ($\Delta J = J^{(0)} - J_F > 0$) |
| 4 | `04-mk2-vs-parsimony` | Ancestral state reconstruction on phylogenies: comparing the three parsimony priors (`parsimony_counts`) against 1-rate unidirectional and 2-rate bidirectional continuous-time Markov ("mugration" / Mk2) maximum likelihood (`fit_mk2_ml`), conditional stochastic character mapping, and opposite sample-size scaling of $\hat{q}_{12}$ versus $\hat{q}_{21}$ |
| 5 | `05-structured-coalescent-inference` | Structured coalescent inference and ancestral character estimation: building a demographic process directly from a `ReactionSystem` (`build_demographic_process`), `DatedTree`, structured coalescent likelihoods (`colik` with `:SC`, `:PL2`, `:PL1`, and `:QL`), 1D/2D profile likelihoods, forward-backward ancestral character estimation (`ace`), equilibrium island models (`island_coalescent_ml`), and piecewise-constant skyline island models (`skyline_island_ml` with Van Loan expected jump counts) |
| 6 | `06-custom-compartmental-models` | Generalizing beyond two-host SIRS: building custom multi-stage SEIR (`[E, I]`) and 3-deme wildlife–livestock–human bridge-reservoir (`[Y1, Y2, Y3]`) `ReactionSystem` models, automatic stoichiometric `TFGY` construction, multi-deme genealogy simulation, and 3-state ancestral host reconstruction |
| 7 | `07-non-exponential-infectious-periods` | Generalized Linear Chain Trick (GLCT) phase-type models (`PhaseTypeSpec`, `ph_erlang`, `ph_hyperexponential`, `ph_peaked_shedding`), continuum infection-age PDEs (`InfectionAgeKernel`, `solve_infection_age_pde`), `ForwardDiff`-differentiable `glct_sc_loglik`, and endemic equilibrium trajectories (`endemic_glct_tfgy`) |
| 8 | `08-higher-order-coalescent-moments` | Exact finite-state Kingman and Sackin master equations (`solve_exact_al_master`, `solve_exact_sackin_master`), single-deme and structured multi-deme moment closures (`MF1`, `LNA`, `NMC2`, `NB2`, `NMC3`, `exact_root_switch`), heterochronous sampling, multi-time covariances (`multi_time_moments`), and differentiable Gaussian synthetic likelihood (`gaussian_synthetic_loglik`) |
| 9 | `09-molecular-clock-dating` | Parsing mixed-precision calendar tip dates (`parse_tip_dates`), root-to-tip regression rooting (`rtt_root`), weighted least-squares dating (`lsd_date`) with temporal constraints and uncertainty bounds, and strict vs. uncorrelated Gamma–Poisson relaxed-clock dating (`treedater_date`) with parametric bootstrap intervals |
| 10 | `10-stochastic-particle-filtering` | Forward-in-time stochastic Markov genealogy process inference (`mgp_tree`, `lbdp_exact`, `compile_catalyst_model`): marginal-lineage hybrid exact-jump / Chemical Langevin particle filtering (`run_rb_pf`), Volz (2012) structured-coalescent bridge guiding (`build_sc_bridge_guide`), transmission skylines (`SkylineSchedule`), case-count fusion (`CaseCountData`), hybrid CPM-PMMH (`run_cpm_pmmh`), exact-on-target $K$-step delayed-acceptance PMMH (`run_exact_da_pmmh`), and iterated filtering (`run_mif2`, `run_mif2_multistart`) |
| 11 | `11-sampling-aware-ancestral-state-inference` | Sampling-Aware Ancestral State Inference (SAASI / MTBD; Song et al. 2026): exact backward-forward adjoint marginal ASR (`saasi`), `ForwardDiff`-differentiable `saasi_loglik`, exact adjoint stochastic-mapping expected jumps, Stadler (2010) single-type BDS estimation (`estimate_bds_parameters`), joint exact MTBD MLE (`fit_saasi_ml`), forensic ULP audit against `MAGPIE-SFU/saasi` and `yexuansong/saasi_manuscript`, and live replication of the manuscript's 3-regime simulation study (`sim_bds_tree`) |

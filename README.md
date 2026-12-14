# Phylodynamics.jl

A Julia package for compartmental epidemiological phylodynamics—linking **ModelingToolkit.jl** and **Catalyst.jl** reaction networks to forward and backward tree simulation, structured coalescent likelihoods (Volz 2012), non-exponential infectious-period models, higher-order coalescent moment closures, molecular clock dating, and forward-in-time stochastic particle filtering.

**Documentation:** [Vignettes and API reference](https://evorecipes.github.io/Phylodynamics.jl/).

## Installation

```julia
using Pkg
Pkg.Registry.add(url = "https://github.com/evorecipes/EvorecipesRegistry.git")
Pkg.add("Phylodynamics")
```

The core API is model-independent: supply any `ReactionSystem`, its infected species, initial conditions, parameter map, and samples, or a `TFGY` demographic history. The original two-host zoonosis study is packaged separately under **`using Phylodynamics.Zoonosis`**; see the [migration guide](https://evorecipes.github.io/Phylodynamics.jl/zoonosis/).

---

## Key Features

1. **SciML / ModelingToolkit.jl & Catalyst.jl Reaction Networks**
   - Specify compartmental epidemic models using standard `ModelingToolkit.jl` or `Catalyst.jl` (`@reaction_network`) syntax, together with `[species => value]` `Pair` maps.
   - `classify_phylodynamic_reactions(rs, infected_species)` automatically classifies reactions from stoichiometry into `:transmission` ($F_{kl}$), `:migration` ($G_{kl}$), `:removal` ($D_k$), and `:demographic` turnover.

2. **Unified Phylogeny Simulation (`TreeProblem`)**
   - `CoalescentStepper()`: Deterministic backward-in-time structured coalescent (`ModelFGY`, `SampleConfiguration`, `SimTree`).
   - `ForwardSSAStepper()`: Exact forward-in-time individual-lineage Gillespie SSA.
   - `ReMASTERStepper()` (alias `ForwardBackwardSSAStepper()`): Exact forward-backward reaction-event tracing for arbitrary $m$-deme networks (`simulate_remaster_tree`), returning both singleton-annotated and collapsed binary trees plus directional `jump_counts`.

3. **Structured Coalescent Likelihoods, Ancestral Character Estimation & Island Models**
   - Time-varying Volz (2012) structured coalescent inference via `DatedTree`, `TFGY`, `build_demographic_process`, `colik` / `colik_pik_fgy` (`:SC` via `solvePikSC`, `:PL2` via `solvePikL1`, `:PL1` via `solvePikL0`, and `:QL` via `solveQAL`), and forward-backward `ace`.
   - Equilibrium and piecewise-constant skyline island models (`island_coalescent_ml`, `skyline_island_ml`, `phylandml`, `confint_phylandml`, `laplace_confint_phylandml`, `ensemble_island_coalescent`) with exact Van Loan branch-integrated expected jump counts (`expected_ctmc_jumps`, `stochastic_map_jumps`).

4. **Non-Exponential Infectious Periods: GLCT Phase-Type Models & Infection-Age PDEs**
   - Arbitrary phase-type infectious durations and stage-varying infectivity profiles (`PhaseTypeSpec`, `ph_exponential`, `ph_erlang`, `ph_hyperexponential`, `ph_erlang_mixture`, `ph_seir`, `ph_peaked_shedding`, `ph_step_shedding`) with `ForwardDiff`-differentiable `solve_glct_tfgy`, `endemic_glct_tfgy`, `glct_sc_loglik`, and `godambe_sandwich` robust standard errors.
   - Continuum Kermack–McKendrick infection-age PDEs (`InfectionAgeKernel`, `kernel_gamma`, `kernel_weibull`, `kernel_lognormal`, `solve_infection_age_pde`).

5. **Exact Master Equations, Higher-Order Coalescent Moment Closures & Parsimony ODEs**
   - Exact finite-state Kingman and Sackin master equations (`solve_exact_nlft_master`, `solve_exact_al_master`, `solve_exact_sackin_master`, `solve_exact_2deme_alc_master`).
   - Single-deme and structured multi-deme moment closures (`MF1`, `MF1Corr`, `LNA`, `NMC2`, `Gamma2`, `LN2`, `NB2`, `NB2Simplex`, `NMC3`, `exact_root_switch`) via `solve_single_deme_moments` and `solve_structured_moments`, heterochronous sampling, multi-time covariances (`multi_time_moments`, `multi_time_mahalanobis`), and `ForwardDiff`-differentiable `gaussian_synthetic_loglik`.
   - Selectable multi-deme coalescent and parsimony ODEs (`solve_coalescent_odes`), maximum parsimony (`parsimony_counts`), and Mk2 maximum likelihood (`fit_mk2_ml`).

6. **Molecular Clock Dating**
   - Mixed-precision calendar tip-date parsing (`parse_tip_dates`), root-to-tip regression rooting (`rtt_root`, `reroot_on_edge`), weighted least-squares dating (`lsd_date`), and strict or Gamma–Poisson relaxed-clock dating (`treedater_date`) with temporal constraints, tip-date uncertainty bounds, and parametric bootstrap CIs.

7. **Forward-in-Time Stochastic Epidemic Phylodynamics (Markov Genealogy Processes)**
   - Automatic compilation of `Catalyst.jl` reaction networks (`compile_catalyst_model`, `make_lbdp_model`, `make_sir_model`, `make_seir_model`) and tree conversion (`mgp_tree`, `parse_mgp_newick`, `lbdp_exact`).
   - Marginal-lineage exact-jump and $O(1)$-in-$N$ hybrid Chemical Langevin particle filtering (`run_rb_pf`), Volz (2012) structured-coalescent bridge guiding (`SCBridgeGuide`, `build_sc_bridge_guide`), piecewise-constant transmission skylines (`SkylineSchedule`), contemporaneous sampling pulses (`RhoSamplePulse`), and epidemiological case-count fusion (`CaseCountData`).
   - Full Bayesian inference via adaptive/correlated pseudo-marginal MCMC (`StochasticPhyloLogLik`, `run_cpm_pmmh`, `split_rhat`, `integrated_autocorrelation_time`), exact-on-target $K$-step surrogate-transition delayed-acceptance PMMH (`run_exact_da_pmmh`), and fast multi-start maximum likelihood estimation via iterated filtering (`run_mif2`, `run_mif2_multistart` with automatic $1/\sqrt{N_{\text{events}}}$ perturbation scaling), with an optional `MCMCChains.jl` extension (`Chains(::PMMHResult)`, `Chains(::ExactDAPMMHResult)`).

---

## Quick Start

```julia
using Phylodynamics
using Catalyst
using StableRNGs

# 1. Compile a Catalyst SEIR network for forward-in-time stochastic phylodynamics
rn = @reaction_network SEIR begin
    β / pop, S + I --> E + I
    σ, E --> I
    γ, I --> R
end
model = compile_catalyst_model(
    rn, [:E, :I];
    ψ_params = Dict(:I => :ψ),
    χ_params = Dict(:I => :χ),
    destruct_targets = Dict(:I => :R),
    pop_param = :pop
)

# 2. Evaluate a structured-coalescent-guided hybrid particle filter on any MGPTree
# sc_guide = build_sc_bridge_guide(model, tree, u0, params; bridge_strength = 0.8)
# res = run_rb_pf(model, tree, u0, params; Np = 128, mode = :hybrid, sc_guide = sc_guide)
```

---

## Running Tests

```bash
julia -t 4 --project=. test/runtests.jl
```

---

## Executable Vignettes (`vignettes/`)

Ten progressive Quarto tutorials live in `vignettes/`. The documentation build converts every Julia cell into a Documenter `@example` block, executes all ten tutorials against the checked-out package, and publishes code, tables, figures, and the complete API reference together.

| # | Vignette | Topics |
|:--|:---------|:-------|
| 1 | `01-reaction-networks/reaction-networks.qmd` | ModelingToolkit/Catalyst models, stoichiometric classification, ODE and Gillespie SSA trajectories |
| 2 | `02-tree-simulation/tree-simulation.qmd` | `TreeProblem` simulation via `CoalescentStepper`, `ForwardSSAStepper`, and `ReMASTERStepper` |
| 3 | `03-coalescent-parsimony-odes/coalescent-parsimony-odes.qmd` | Analytical backward structured coalescent ODEs (`solve_coalescent_odes`), parsimony priors, cherry assortativity, and Sackin imbalance |
| 4 | `04-mk2-vs-parsimony/mk2-vs-parsimony.qmd` | Parsimony (`parsimony_counts`) vs. Mk2 maximum likelihood (`fit_mk2_ml`), sample-size scaling, and stochastic character mapping |
| 5 | `05-structured-coalescent-inference/structured-coalescent-inference.qmd` | Volz (2012) structured coalescent likelihoods (`:SC`, `:PL2`, `:PL1`, `:QL`), profiles, `ace`, and equilibrium/skyline island models (`skyline_island_ml`) |
| 6 | `06-custom-compartmental-models/custom-compartmental-models.qmd` | Custom SEIR and 3-deme wildlife–livestock–human bridge-reservoir phylodynamics |
| 7 | `07-non-exponential-infectious-periods/non-exponential-infectious-periods.qmd` | GLCT phase-type models (`PhaseTypeSpec`), continuum infection-age PDEs (`solve_infection_age_pde`), and differentiable `glct_sc_loglik` |
| 8 | `08-higher-order-coalescent-moments/higher-order-coalescent-moments.qmd` | Exact master equations, `NB2`/`NMC2`/`NMC3` closures, heterochronous multi-time covariances, and Gaussian synthetic likelihood |
| 9 | `09-molecular-clock-dating/molecular-clock-dating.qmd` | Tip-date parsing (`parse_tip_dates`), root-to-tip rooting (`rtt_root`), least-squares (`lsd_date`), and relaxed-clock `treedater_date` |
| 10 | `10-stochastic-particle-filtering/stochastic-particle-filtering.qmd` | Marginal-lineage hybrid particle filtering, Volz (2012) `build_sc_bridge_guide`, skylines, case-count fusion, `run_cpm_pmmh`, `run_exact_da_pmmh`, and `run_mif2` |

To build the complete executable documentation from the repository root:

```bash
julia --project=docs -e 'using Pkg; Pkg.develop(PackageSpec(path=pwd())); Pkg.instantiate()'
julia --project=docs docs/make.jl
```

Alternatively, render any individual Quarto vignette directly:

```bash
cd vignettes
quarto render 10-stochastic-particle-filtering/stochastic-particle-filtering.qmd
```

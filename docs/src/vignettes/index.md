# Executable tutorials

These ten worked examples progress from defining reaction networks and simulating
genealogies to structured coalescent inference, non-exponential infectious periods,
higher-order coalescent moment closures, molecular clock dating, and forward-in-time
stochastic particle filtering. Every Julia cell is run as a named Documenter
`@example` block on every build. Code, tables, figures, and the complete tutorial
text appear together in the documentation; errors fail the build.

| Vignette | Topics |
|:---------|:-------|
| [1. Reaction networks](01-reaction-networks/index.md) | ModelingToolkit/Catalyst models, reaction classification, ODE and SSA trajectories |
| [2. Tree simulation](02-tree-simulation/index.md) | Structured coalescent, forward SSA, and ReMASTER forward-backward tree simulation |
| [3. Coalescent and parsimony ODEs](03-coalescent-parsimony-odes/index.md) | Analytical coalescent ODEs, parsimony priors, and tree topology |
| [4. Mk2 versus parsimony](04-mk2-vs-parsimony/index.md) | Ancestral state reconstruction, maximum likelihood, and stochastic mapping |
| [5. Structured coalescent inference](05-structured-coalescent-inference/index.md) | `:SC`/`:PL2`/`:PL1`/`:QL` likelihoods, profiles, `ace`, and equilibrium/skyline island models |
| [6. Custom compartmental models](06-custom-compartmental-models/index.md) | SEIR and wildlife-livestock-human multi-deme models |
| [7. Non-exponential infectious periods](07-non-exponential-infectious-periods/index.md) | GLCT phase-type models, continuum infection-age PDEs, and differentiable `glct_sc_loglik` |
| [8. Higher-order coalescent moments](08-higher-order-coalescent-moments/index.md) | Exact master equations, `NB2`/`NMC2`/`NMC3` closures, multi-time covariances, and synthetic likelihood |
| [9. Molecular clock dating](09-molecular-clock-dating/index.md) | Tip-date parsing, root-to-tip rooting, LSD2 (`lsd_date`), and relaxed-clock `treedater_date` |
| [10. Stochastic particle filtering](10-stochastic-particle-filtering/index.md) | Marginal-lineage hybrid CLE filtering, Volz (2012) SC-Bridge, skylines, CPM-PMMH, exact-on-target DA-PMMH, and `mif2` |

The authoritative tutorial sources are the Quarto documents in
[`vignettes/`](https://github.com/evorecipes/Phylodynamics.jl/tree/main/vignettes).
The build converts their Julia cells to `@example` blocks and executes them
against the checked-out package; it does not publish pre-rendered HTML outputs.
Each tutorial shares state between its cells but has its own execution namespace.
Tutorials 1–5 explicitly import `Phylodynamics.Zoonosis` for their study models;
tutorials 6–10 use only the generic `Phylodynamics` framework.

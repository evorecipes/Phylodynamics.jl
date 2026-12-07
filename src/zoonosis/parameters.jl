"""
    ZoonosisParams

Epidemiological and sampling parameters for the two-host SIRS zoonosis model
(reservoir host deme 1: `X1, Y1`; human host deme 2: `X2, Y2`).
"""
Base.@kwdef struct ZoonosisParams
    N1_0::Float64   = 10000.0
    X1_0::Float64   = 9999.0
    Y1_0::Float64   = 1.0
    N2_0::Float64   = 1000.0
    X2_0::Float64   = 1000.0
    Y2_0::Float64   = 0.0
    nu1::Float64    = 2.74
    mu1::Float64    = 2.74e-4
    gamma1::Float64 = 0.1
    m1::Float64     = 0.0
    beta::Float64   = 10.0 * (2.74e-4 + 0.1) / 10000.0
    nu2::Float64    = 1000.0 / (70.0 * 365.0)
    mu2::Float64    = 1.0 / (70.0 * 365.0)
    gamma2::Float64 = 0.01
    m2::Float64     = 0.1
    epsilon::Float64 = 0.1
    phi::Float64     = 0.0
    psi::Float64     = 0.0
    t_peak::Float64  = 12.85
end

"""Basic reproduction number inside the human host deme (`Y2`): `phi * beta * X2_0 / (gamma2 + mu2 + m2)`."""
R22_of(p::ZoonosisParams)::Float64 = p.phi * p.beta * p.X2_0 / (p.gamma2 + p.mu2 + p.m2)

"""Canonical Model 1 (Pure Zoonotic Spillover: epsilon=0.1, phi=0, psi=0; R22=0)."""
model1_params(; kwargs...) = ZoonosisParams(; epsilon=0.1, phi=0.0, psi=0.0, kwargs...)

"""Canonical Model 1.5 (Stuttering Human Chains: epsilon=0.05, phi=0.66, psi=0; R22 ≈ 0.60)."""
model15_params(; kwargs...) = ZoonosisParams(; epsilon=0.05, phi=0.66, psi=0.0, kwargs...)

"""Canonical Model 2 (Sustained Human-to-Human Spread: epsilon=0.01, phi=4.0, psi=0; R22 ≈ 3.65)."""
model2_params(; kwargs...) = ZoonosisParams(; epsilon=0.01, phi=4.0, psi=0.0, kwargs...)

"""Canonical Model 3 (Bidirectional / Reverse Zoonosis: epsilon=0.01, phi=4.0, psi=4.0)."""
model3_params(; kwargs...) = ZoonosisParams(; epsilon=0.01, phi=4.0, psi=4.0, kwargs...)

"""
    BridgeHostParams

Epidemiological parameters for a 3-host Wildlife (`Y1`) → Bridge/Livestock (`Y2`) → Human (`Y3`)
one-way (or weakly bidirectional) zoonotic spillover cascade:
- `Y1` (Wildlife reservoir): endemic/epidemic SIRS with `beta1`, `gamma1`, `mu1`, `nu1`.
- `Y2` (Bridge/Livestock host): receives spillover from `Y1` at rate `eps12 * beta1 * X2 * Y1`,
  sustains within-bridge spread at rate `phi2 * beta1 * X2 * Y2` (with optional reverse `psi21`).
- `Y3` (Human host): receives spillover from `Y2` at rate `eps23 * beta1 * X3 * Y2` (and optional
  direct wildlife spillover `eps13 * beta1 * X3 * Y1`), with human-to-human spread `phi3 * beta1 * X3 * Y3`
  (and optional reverse `psi32`).
"""
Base.@kwdef struct BridgeHostParams
    X1_0::Float64   = 9999.0
    Y1_0::Float64   = 1.0
    X2_0::Float64   = 5000.0
    Y2_0::Float64   = 0.0
    X3_0::Float64   = 1000.0
    Y3_0::Float64   = 0.0
    nu1::Float64    = 2.74
    mu1::Float64    = 2.74e-4
    gamma1::Float64 = 0.1
    m1::Float64     = 0.0
    beta1::Float64  = 10.0 * (2.74e-4 + 0.1) / 10000.0
    nu2::Float64    = 5000.0 / (10.0 * 365.0)
    mu2::Float64    = 1.0 / (10.0 * 365.0)
    gamma2::Float64 = 0.1
    m2::Float64     = 0.0
    nu3::Float64    = 1000.0 / (70.0 * 365.0)
    mu3::Float64    = 1.0 / (70.0 * 365.0)
    gamma3::Float64 = 0.01
    m3::Float64     = 0.1
    eps12::Float64  = 0.05   # Wildlife -> Bridge spillover multiplier
    phi2::Float64   = 0.90   # Bridge -> Bridge transmission multiplier (R22_bridge ≈ 4.5)
    eps23::Float64  = 0.06   # Bridge -> Human spillover multiplier
    eps13::Float64  = 0.0    # Direct Wildlife -> Human spillover (0 = strict cascade 1->2->3)
    phi3::Float64   = 0.60   # Human -> Human stuttering transmission (R33 ≈ 0.55)
    psi21::Float64  = 0.0    # Reverse Bridge -> Wildlife
    psi32::Float64  = 0.0    # Reverse Human -> Bridge
    t_peak::Float64 = 16.0
end

"""Canonical 3-host Wildlife → Bridge/Livestock → Human strict cascade (`eps13 = psi21 = psi32 = 0`)."""
bridge_host_params(; kwargs...) = BridgeHostParams(; kwargs...)

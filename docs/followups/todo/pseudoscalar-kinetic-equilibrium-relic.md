# Validate pseudoscalar relic density in kinetic equilibrium

- **Added:** 2026-12-06
- **Source:** pseudoscalar mediator retrospective §5
- **Scope:** project
- **Status:** open
- **Triggers / blockers:** verified thermal domain and a benchmark with
  kinetic equilibrium justified through freeze-out.

## Why

The project supplies annihilation rates for specified center-of-mass
energies. A relic-density prediction also needs a thermal average across
the relevant thresholds and resonances and a controlled thermal tail.

## What

Establish the kinetic-equilibrium domain for an explicit source card.
Compare a thermal average and Boltzmann solve to an independent
implementation across a narrow pole and a nearby threshold. Guard
thermal integrals that sample unsupported active channels, and document
the dependence on the assumed thermal history.

## Entry points

- [Pseudoscalar project scope](../../../projects/pseudo-scalar-mediator/PLAN.md)
- `hazma/relic_density/`
- `hazma/pseudo_scalar_mediator/_model.py`

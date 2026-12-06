# Bound thermal tails before omitting a negligible mediator-pair threshold

- **Added:** 2026-12-06
- **Source:** `projects/visible-axial-spectra/` Task 14 final review;
  `projects/visible-axial-spectra/learnings/project-retrospective.md` §5
- **Scope:** project
- **Status:** open
- **Triggers / blockers:** a cold thermal partition extends beyond a supported
  hadronic domain solely to include a Boltzmann-negligible `v v` opening.

## Why

The thermal partition includes declared channel openings. For a sufficiently
cold axial model, a distant pair threshold can extend the integration window
past an active hadronic source's supported domain even though that opening is
Boltzmann-negligible. The current domain refusal is honest: there is no
error-bound-aware window authorizing the unsupported contribution to be omitted.

## What

Design and validate a thermal window with an explicit error budget for omitted
thresholds and tails before relaxing this case. Bound the contribution for the
actual model and temperature, accounting for resonances and threshold behavior.
Retain domain rejection when a bound cannot be established; do not clip the
integration range or suppress an unsupported-source error merely because the
Boltzmann factor is small. Pin controlled cold cases against independent
integrals and retain warm or resonant rejection tests.

## Entry points

- `hazma/relic_density/_thermal_functions.py`
- `hazma/axial_vector_mediator/_model.py`
- `test/axial_vector_mediator/test_mediator_pairs.py`
- `projects/visible-axial-spectra/adrs/ADR-0004-one-hadronic-theory-and-declared-channel-coverage.md`

# Add the missing strange-vector phi three-pion amplitude

- **Added:** 2026-12-06
- **Source:** `projects/visible-axial-spectra/` Task 11;
  `projects/visible-axial-spectra/learnings/project-retrospective.md` §5
- **Scope:** project
- **Status:** open
- **Triggers / blockers:** RChT three-pion predictions with an active strange
  vector source; independent amplitude and normalization inputs are needed.

## Why

The charged-three-pion RChT vector kernel supplies the omega source but not
the physical phi contribution. A strange vector current with this decay open
therefore blocks inclusive annihilation totals and computed mediator widths.
An external propagator width cannot supply missing decay branching fractions.

## What

Implement the coherent phi contribution in the declared vector three-pion
amplitude, with explicit relative phase, flavor weights and normalization.
Pin rates against independent inputs and interference limits. Update domain
declarations and generated support documentation only when the provider is
complete. Continuum and moving-mediator cascade kernels remain separate work
and must not be implied by adding a rate amplitude.

## Entry points

- `rust/src/kernels/axial_hadronic_three_body.rs`
- `rust/src/kernels/axial_domains.rs`
- `hazma/axial_vector_mediator/_model.py`
- `projects/visible-axial-spectra/adrs/ADR-0004-one-hadronic-theory-and-declared-channel-coverage.md`

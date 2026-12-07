# Diagnose the axial charged-three-pion first-open omission

- **Added:** 2026-12-06
- **Source:** pseudoscalar mediator Task 3 and retrospective §5
- **Scope:** commit
- **Status:** open
- **Triggers / blockers:** pin the charged production threshold and locate
  the first source of rounding loss.

## Why

For the [Task 3 axial benchmark](../../../projects/pseudo-scalar-mediator/task-notes/task-3-hadronic-rates-and-yields.md),
the charged channel at the first representable energy above the common
three-pion threshold returns a zero rate and is absent from the photon
yield dictionary. At the second float the channel is present. The
charged decay-energy clamp repaired the conditional photon response at
and above physical pion rest. This observation concerns the upstream
production rate.

## What

Use the Task 3 card, MeV units, pure vector or pure axial dark coupling,
and the rebuilt extension. Measure the charged rate and photon yield
dictionary just below, at, and at two representable values above
`3*m_pi0`. These are the two open values on the current card.

| q [MeV] | Vector-dark rate [MeV^-2] | Axial-dark rate [MeV^-2] |
| --- | --- | --- |
| 404.9304 | 0 | 0 |
| 404.9304000000001 | 1.4808253875201655e-60 | 1.068221280256973e-48 |

Check scalar and array calls against a high-precision threshold
reference. Pin the cause and measure the released numerical change
before altering the production support or rate.

## Entry points

- `hazma/axial_vector_mediator/_model.py`
- `hazma/form_factors/axial/`
- `rust/src/kernels/axial_rates.rs`
- `rust/src/kernels/axial_hadronic_three_body.rs`

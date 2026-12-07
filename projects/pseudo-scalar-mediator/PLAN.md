---
status: In Progress
phased: false
version_bump: minor
deliverable: Dirac dark matter with a spin-zero pseudoscalar mediator
created: 2026-12-06
---

# Pseudoscalar mediator

**Structure:** Flat task list.

## Goal

Add a maintained spin-zero model for Dirac dark matter with an explicit
low-energy source and channel domain. Predict per-pair annihilation rates,
mediator widths, and stable particle yields that can be used with Hazma's
observation interfaces.

## Scope

- Begin with one Dirac benchmark with real pseudoscalar lepton couplings.
- Validate coherent neutral-meson and two-photon amplitudes before using
  them in the model. Test an interference zero as well as resonant rates.
- Expand to independently checked leading hadronic channels within the
  declared source and energy domain. Record channel, yield and approximation
  limits, including the effect of unavailable channels on totals.
- Expose a supported benchmark model and stable spectra. Keep primary
  lines separate from continua and apply the Dirac population factor once
  in the observable.
- The first source is isovector. Additional quark source directions,
  high-energy matching, and UV fits require independent inputs. Bring
  shared spectrum corrections into scope only where a planned acceptance
  check requires them.

## Numerical impact

The model is additive. Task 3 also corrects a shared charged-pion
decay-energy rounding error directly at the three-pion threshold.
The [changelog](../../CHANGELOG.md) records the measured change.
Every task runs the axial project's public-output baseline.
For a new calculation, pin analytic limits or independent numerical
values at thresholds, off resonance, and near poles as applicable. Record
units, relative and absolute tolerances, and benchmark inputs. A change
that reaches an existing shared path also needs direct before/after
measurements of that path and a changelog entry if released values move.
The planned minor version is 2.5.0.

## Tasks

[Task notes and status](task-notes/README.md) track work in progress.

## Task details

### Task 1 Leptonic benchmark

Implement private vectorized spin-zero rate and width primitives for
electron, muon and invisible Dirac pairs with
`L_int = -i a sum_f g_f fbar gamma5 f`. The reference card uses
`m_chi = 55 MeV`, `m_a = 250 MeV`, `g_chi = 0.2`,
`g_e = 0.008` and `g_mu = -0.025`.

Check widths against the decay matrix element and rates against an
independent spin sum and phase space. Pin the muon threshold, incoming
threshold, on-pole and off-pole values. Check zero couplings, invalid
inputs, and scalar and array parity. Use the on-shell width for the
isolated-pole benchmark. Compute the cross section from the per-pair
Møller rate. Reserve the public model for the task that provides its
complete declared rates and yields.

### Task 2 Coherent neutral amplitudes

Specify the basis, mixing signs, photon contact normalization and cuts
for a restricted neutral-meson benchmark. First validate the isovector
mediator and neutral-pion system with an independent inversion and
channel cuts. Check the analytic small-mixing and zero-coupling limits,
the two dressed poles, and destructive interference. The rate must
contain each common final-state cut once. Specify the supported
expansion and any additional neutral directions separately in the task
note. The acceptance figure compares the amplitudes or cross sections
against the independent calculation across interference and pole windows.

### Task 3 Hadronic rates and yields

Implement the supported leading hadronic coverage of the named source.
Derive spin-zero production amplitudes and phase-space marginals, and
reuse existing decay spectra and stable-particle conventions where they
apply. Pin physical thresholds, identical-particle factors and marginal
normalizations against independent quadrature or published inputs.
Separate channel rates from yield support. Refuse inclusive requests
when an active unavailable contribution would invalidate the answer.
Evaluate the neutral-pion Dalitz follow-up only if a planned positron
or deposition benchmark requires it.

### Task 4 Mediator-pair production and decay

Derive the two exchange diagrams for pure pseudoscalar coupling to the
Dirac particle and the production kinematics for two identical mediators.
Pin the initial-velocity and final-state threshold behavior against
independent spin sums and angular quadrature. Validate isotropic
spin-zero decay in flight and the inclusive two-decay multiplicity on
a separate pair-open card. Declare the on-shell and narrow-width
domain and the boundary for unavailable higher multiplicities.

### Task 5 Model, observation interfaces and closeout

Expose the supported model through the maintained Python API. Verify
branching and width bookkeeping, prompt lines, continua, and a
representative photon and deposition calculation. Add reproducible
benchmark inputs, the support and validity table, and practical
examples. Document missing and approximate channels. Mark the project
complete, update the index, and include the minor version and changelog.
Run the closing preflight, Sphinx build and doctests, and smoke-test the
wheel and sdist in clean environments.

## Dependencies

- The [visible axial spectra project](../visible-axial-spectra/PLAN.md)
  supplies rate conventions, stable yields, observation interfaces and
  support guards through Tasks 9 and 13.
- PR order is Tasks 1 through 5. Independent oracles
  and fixture preparation can proceed once the corresponding inputs
  and interfaces are fixed.

## Change control

Write project ADRs for decisions that constrain future implementations,
including the coherent source and channel domain. Record accepted input
provenance and reproducible checks in the relevant task note.

## Closing this project

Follow [Hazma versioning](../../docs/versioning.md) and run
`scripts/agents/preflight.sh --closing`. Record benchmark results and
remaining follow-ups in the project retrospective.

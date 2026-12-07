# Task 10: Source model rates and physical widths

**Date:** 2026-12-06
**Project:** pseudo-scalar-mediator
**Status:** Complete
**Plan reference:** [Task 10](../PLAN.md#task-10-public-source-model-and-rates)
**Depends on:** Tasks 6–9

## Objective

Bind the verified source, common neutral inverse and exclusive channel
providers to the `TheoryAnn` model. The public export follows the
stable products in Task 11.

## Decisions

The model retains the immutable requested source and its fingerprint.
Hadronic predictions evaluate a fixed canonical no-mass-mixing chart,
using the local action and a QCD-only neutral pion in the common-mass
leading-isospin approximation. Exclusive rates and branchings use the
same cut amplitudes, with the stable complex photon contraction and
the incoming mixed-CP factor evaluated separately.

An isolated source can override the fixed propagator width. Its
physical partial widths and branching fractions come from the decay
amplitudes. An explicit zero override defines an off-pole diagnostic.
A coherent source requires its physical common-basis cuts for the
absorptive inverse. The invisible dark channel contributes to the
physical width and the propagator cut.

The `a a` channel uses the supported mediator-like on-shell mode.
Keep the physical-mode threshold, two identical final-state particles
and the per-incoming-Dirac-pair Møller rate. A mixed scalar/pseudoscalar
source can retain a pair rate at incoming rest. A pure coupling's pair
rate vanishes there. Reject inclusive sums when a missing active
channel contributes. Exclusive rates remain useful in their own
declared domains.

## Verification

- Exercise all five source-card families and vectorized rates,
  cross sections, safe branches, physical widths and invisible decay.
- Verify isolated width overrides, the matched photon numerator,
  closed and adjacent threshold behavior, and the mediator-like pair.
- Use the exact integrated preflight and the 164-sample
  released-output audit.

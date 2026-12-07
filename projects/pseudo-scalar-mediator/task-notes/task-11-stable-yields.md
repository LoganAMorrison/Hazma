# Task 11: Stable yields and observations

**Date:** 2026-12-06
**Project:** pseudo-scalar-mediator
**Status:** Complete
**Plan reference:** [Task 11](../PLAN.md#task-11-stable-yields-and-observations)
**Depends on:** Tasks 5, 9 and 10

## Objective

Export the source model and source card once supported stable products
and observation folds are bound to the verified production channels.

## Decisions

Keep exclusive production weights, conditional decays and inclusive rates
separate. Photon and electron primary lines use the TheoryAnn line
contract. The positron continuum counts (e^+), and the neutrino
channels return the documented flavor sums. The neutral pion supplies
both its two-photon and branch-weighted Dalitz contributions.

A produced mediator-like pair folds two independent physical decays.
Its injection factor is twice each decay branching fraction, with
invisible decays included in the denominator. Pion cascades use labeled
production-energy distributions. An internal Rust adapter reuses the
polarized charged-pion rest kernels, leaving existing spectrum wrappers
on their released paths. The stable response and two isotropic boosts
preserve prompt support and do not repeat the primary branches. Pion
kinetic excess is retained when the total energy rounds to rest.
The charged-pion kinetic binding requests a 1e-15 MeV^-1 absolute
quadrature tolerance alongside the relative tolerance. The
total-energy binding retains its original tolerances.

Keep the detector response and CMB deposition fold downstream of the
stable injection. Apply the kinematic, completeness, and prompt narrow
decay conditions of each calculation. Use exact-rest CMB only where
its inclusive source is complete. Integrate primary pair boxes on
their finite support for CMB deposition in both model constructors.
The detector convolution also resolves the exact box support.

## Verification

- Check stable particle counts, energy moments, flavor yields, first-open
  thresholds and endpoint support against independent decay and
  phase-space references.
- Independently check both narrow pair boxes in CMB and the hadronic
  detector fold at incoming rest.
- Check line and continuum separation and normalized detector and CMB
  folds. Compare paired hadronic boost preparation across quadrature
  grids against independent counts and moments.
- Rebuild and import-check the editable Rust extension with test-probes.
  Run exact integrated preflight and the 164-sample released-output
  audit before publishing.

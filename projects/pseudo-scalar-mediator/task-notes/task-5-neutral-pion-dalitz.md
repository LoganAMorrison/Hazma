# Task 5 Neutral-pion Dalitz spectra

**Date:** 2026-12-06
**Project:** pseudo-scalar-mediator
**Status:** Complete
**Plan references:** Task 5 in [PLAN.md](../PLAN.md)
**Depends on:** Task 3

## Objective

Supply the physical neutral-pion positron response for three-pion
channels. Provide the Dalitz photon separately from the existing
two-photon decay spectrum.

## Exit criteria

- Verify the finite-mass positron and photon distributions independently
  in the pion rest frame and after an isotropic boost.
- Pin the per-pion count, energy moments, exact endpoints, scalar and
  array results, and the deposition-weighted charged-lepton integral.
- Preserve the released photon-spectrum baseline and run the complete
  preflight and documentation checks.

## Implementation

`hazma.spectra.dnde_positron_neutral_pion` takes total positron energy in
MeV. `hazma.spectra.dnde_photon_neutral_pion_dalitz` takes photon energy
in MeV. Both take the parent pion's total energy and return yields in
MeV⁻¹. The independent normalization is 0.01174 daughters per pion for
each product. The [documentation](../../../docs/source/neutral_pion_dalitz.rst)
records the measured inputs and the finite-mass leading-order shape.

The provider adds dedicated spectra. Task 11 folds them with the
neutral-pion production marginal and separates positrons from the
combined electron and positron deposition. The existing axial-model
follow-up tracks its separate consumer integration.

## Verification

- Focused preflight passed 116 spectra tests and all formatting, lint,
  import, Rust and Markdown checks. The spectra parity run passed
  80 tests.
- Independent rest and boosted count, energy and second-moment checks
  through Lorentz factor 1000 agreed within 9.04e-8 relative. The
  independent deposition-weighted result differed by 8.49e-8 relative.
- The 164-value public audit and an additional 644 samples across
  23 existing spectra matched bit for bit.
- Integrated Sphinx doctest passed 51 examples. HTML rebuilt after
  the heading and additive-branch clarifications. The Dalitz page
  emitted no warning in the HTML log.

## Integrated preflight

Rebuilt the editable extension with `test-probes` and verified the
worktree paths of both the Python package and compiled extension.

```sh
scripts/agents/preflight.sh --paths 'hazma/spectra test/spectra' --md 'CHANGELOG.md docs/followups/todo/axial-mediator-pi0-dalitz-positrons.md projects/pseudo-scalar-mediator/task-notes/README.md projects/pseudo-scalar-mediator/task-notes/task-5-neutral-pion-dalitz.md'
```

```text
PASS   pytest                  3672 passed, 16 skipped, 16 warnings, 127 subtests passed in 51.06s
RESULT: PASS
```

The integrated legacy audit matches all 164 values exactly. The PR
body records the committed source, the reference and the regenerated
figure.

## Stale-state sweep

The public exports, spectrum documentation, open axial follow-up,
changelog, and live task status agree. Scoped Markdown and staged
whitespace checks passed.

## Handoff

Fold the two Dalitz components with the neutral-pion marginals at
their physical boosts. The count applies once per neutral pion.

# Task 7: Matched elementary and mixed-CP rates

**Date:** 2026-12-06
**Project:** pseudo-scalar-mediator
**Status:** Complete
**Plan References:** [Project plan](../PLAN.md); generic-source and mixed-CP expansion
**Related ADRs:** ADR-0001 for the existing restricted neutral source
**Depends On:** Generic source cards; merged mediator-pair kernel

## Objective

Provide private matched visible-fermion, gluon and regular photon sources,
light-quark invariants, and scalar/pseudoscalar Dirac rates. Verify that the
providers compose with the generic card and preserve the pure-P pair limit.

## Exit Criteria

- Independently pin complex triangles, signed anomaly contacts, heavy
  threshold behavior, Q_a transformations and canonical invariants.
- Pin scalar, pseudoscalar and mixed spin sums, coherent identical-aa
  exchange, threshold powers and Møller-flux conversion.
- Verify the combined providers against the current source-card contract
  and merged pure-P implementation; preserve existing numerical outputs.
- Complete integration preflight and independent review before merging.

## Inputs Reviewed

- [Elementary matching derivation](../references/elementary-matching.md)
  covers the Bauer et al. and Balkin et al. conventions and invariants.
- [Mixed-CP derivation](../references/mixed-cp-rates.md)
  covers gamma algebra, external-spinor quadrature and threshold limits.
- `_source.PseudoScalarSource` supplies immutable raw inputs, shared
  Yukawa masses and an explicit zero width override.
- `_pair.py` at `37fbede033af86f994802f6af9e8dc41db07a0bf` has the stabilized
  pure-P mediator-pair kernel.

## Findings

- The mass-basis photon anomaly shift is positive. Equal pole residues
  cannot validate the signed regular photon contact.
- Both light-quark representatives preserve I=P+2mA, S=Tr A and
  J=K+12 Tr(AQ^2). Their regular photon contacts can differ; a complete
  meson calculation must use the same representative throughout.
- Heavy matching retains finite one-loop triangles below each active
  heavy-pair threshold. No heavy-source cutoff is imposed on a raw
  gluon operator when the heavy couplings vanish.
- Mixed scalar/pseudoscalar pair production has a nonzero incoming
  s-wave limit. Each pure coupling is p wave. The pure-P limit agrees
  with the merged closed-form pair kernel through threshold and
  relativistic regimes.
- A zero width override survives serialization and fingerprinting and
  does not alter physical elementary partial widths.

## Decisions and Implementation Notes

The matching and mixed-CP providers remain private and additive. Source
cards retain their raw coefficients and fingerprints. Finite charged
triangles are added once, separately from the chiral photon contact;
light-quark free triangles and meson poles are not included here.
The mixed-CP provider integrates coherent t/u spin squares, including
the identical-particle factor, and applies no population factor.

The verified matching files and five approved mixed-CP files were combined
without changes to their implementations or tests. Source-card and merged
pair dependencies were supplied byte-for-byte during verification. They
are integration dependencies, not duplicate changes in this task.

## Files Changed

- `hazma/pseudo_scalar_mediator/_matching.py` supplies visible
  matching and light invariants.
- `hazma/pseudo_scalar_mediator/_mixed_cp.py` supplies dark width,
  incoming density and pair rates.
- `test_matching.py` checks the anomaly, complex loops and representative.
- `test_mixed_cp.py` and `mixed_cp_spinor_oracle.py` provide trace,
  explicit-spinor and threshold checks.
- `references/elementary-matching.md` and `references/mixed-cp-rates.md`
  give the derivations. `references/check_mixed_cp_spinors.py` regenerates
  the high-precision spinor pins. `references/check_matching_loops.py`
  regenerates the independent triangle pins.

## Verification

- `.venv/bin/python -m pytest -n 0 test/pseudo_scalar_mediator -q`:
  **549 passed** against the integrated source-card, pair and Dalitz
  dependencies.
- Black, isort and Ruff checks include the standalone spinor script.
- Combined source-card checks passed: explicit zero width, JSON round trip,
  unchanged fingerprint, visible matching, photon amplitude, dark width and
  incoming density. Width metadata did not change the physical dark width.
- Pure-P overlap: 309 energies across incoming, outgoing and coincident
  thresholds, through 100 times threshold, checked both rate and cross
  section. Four further rates cover q/m=10^3 through 10^6. All **622 values**
  passed; maximum relative difference **2.22e-15**. The comparison budget
  was 3e-11, consistent with the mixed kernel's 2e-11 quadrature target.
- Existing independent 80-digit triangle checks and 60-digit external-spinor
  regression pins passed within the combined test suite. Rerunning the
  60-digit script independently agreed on all 13 cards through the
  first-open floats, coincident thresholds and relativistic regime. The
  maximum fractional rate difference was 4.43e-16.
- Full Hazma preflight includes the repository pytest, all three Rust
  gates, import smoke, and Markdown checks. The editable extension was
  rebuilt with test-probes and both imports resolved in the worktree.

## Review verification

- The derivative triangle retains its small value across the series
  boundary. The independent 100-digit reference is evaluated offline,
  and its rounded values run in ordinary CI. All 549 focused cases run
  with mpmath imports disabled.
- Apply the energy scale before final binary64 rounding of the pair
  rate. Independent references pin the exact mixed s wave and
  dimensionally rescaled open rates, including a representable
  `7.975745871774614e-287 MeV^-2` at incoming threshold.
- The original 13 external-spinor cases and 622 pure-P overlap values
  were rerun on the revision. The pure-P overlap also has a committed
  threshold regression.

## Numerical Impact

`.venv/bin/python projects/visible-axial-spectra/references/check_public_impact.py`
passed: **164 legacy public-output samples bitwise unchanged**, maximum
absolute difference zero. All production additions are private providers.

## Open Questions

No unresolved elementary matching or pure-P overlap discrepancy remains
in the verified domain. Complete hadronic observables still require meson
amplitudes and consistent propagation; source invariance alone does not
establish observable invariance after physical-mass substitutions.

## Plan Impact

**Impact Level:** Additive private providers.

This preparation supplies the elementary part of the generic-source and
mixed-CP expansion. It does not close hadronic channels, inclusive yields,
or public-model support. The task status is reflected in the
[project task index](README.md).

## Handoff to Next Task

Use the integrated providers after the source card and pure-P pair kernel.
Preserve the signed contact and representative contract when supplying
meson amplitudes. Retain the heavy-threshold, unresolved-collinear,
on-shell pair and channel-completeness restrictions in model consumers.

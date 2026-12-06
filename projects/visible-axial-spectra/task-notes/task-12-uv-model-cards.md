# Task 12 UV model cards

- **Date:** 2026-12-05
- **Status:** Complete
- **Depends on:** Task 3, and Task 11 for vector-quark model handoff

## Objective

Map full chiral gauge-basis charges and the named hypercharge-aligned and
secluded completions onto the axial-vector mediator's low-energy couplings.

## Acceptance

- Generic charges give all six gauge and gravitational anomaly coefficients.
  Anomalous cards warn by default and raise in strict mode.
- Single-doublet Yukawa alignment removes the unsuppressed axial terms. The
  surviving couplings scale with the squared mediator mass.
- The type-I 2HDM and secluded L-mu minus L-tau cards cancel anomalies including
  the reversed dark Dirac spectator. Only left-handed neutrinos enter the
  low-energy model.
- The minimal phase-locking mass relation gives the cited 15.55 GeV / 0.0268
  bounds with a 246 GeV VEV (15.565 GeV with Hazma's default VEV). The
  relation is separate from the anomaly report.
- The secluded real one-loop matching below dimuon threshold reproduces the
  pinned electron coupling when given the reference inputs.
- The editable extension is rebuilt with test probes. Public-impact and
  project preflight checks pass.

## Inputs reviewed

- [Plan](../PLAN.md), [scope and acceptance](../references/scope-and-acceptance.md)
  and [source conventions](../adrs/ADR-0001-current-and-tensor-contracts.md).
- Research commit `3d9c6c7`, `version3/note_v3/sec_ax.tex`,
  `version3/note_v3/sec_ax_massgen.tex`, `version3/integrated/ax_uv.py`,
  and `version6/axial_secluded/{README.md,cmb.py,cmb_results.json,uv.py,uv_card.json}`.

## Findings and decisions

- Anomalies are sums of the unrotated gauge charges in the all-left-handed
  convention. SM-singlet spectators contribute to the cubic and gravitational
  coefficients. The generic input can be supplied as charges or constructed
  from generation-level vector and axial charges.
- Cancellation uses exact rational sums of the supplied binary floats and
  exact Standard Model hypercharges. Only exact zero certifies cancellation.
  A nonzero coefficient that overflows or rounds to zero as binary64 is
  reported as `None` and prevents an anomaly-free verdict. Generic rounded
  decimal identities such as `0.1 + 0.2 - 0.3` are nonzero for the supplied
  inputs; strict mode rejects those residuals without judging an intended
  analytic identity. Named constructors evaluate their analytic charge basis
  before rounding the derived charges and still sum every dark/spectator
  input. Arbitrary single-doublet charges are never presumed anomaly-free.
- The rational implementation uses `num-rational` 0.4.2 and its
  `num-bigint` 0.4.8 dependency (both MIT OR Apache-2.0); `num-traits`
  0.2.19 and `num-integer` 0.1.46 were already dependencies. Inspection of
  `BigRational::from_float` confirms exact mantissa/exponent conversion;
  `to_f64` divides the arbitrary-size numerator and denominator before
  rounding. Hazma rejects nonfinite inputs and filters overflow/underflow
  on output. This removes the previous scale-dependent tolerance and
  compensated-sum machinery. The lockfile records the audited versions.
- The neutral-spectator example retains cubic -6 with zero gravitational
  residual in either spectator order. The reversed dark-pair example
  retains cubic +12; its rounded one-third inputs additionally produce
  tiny nonzero SU(2) and Y²X residuals, now reported faithfully. Three rows
  `(1e6, 4e6, -2e6, -3e6, -6e6, nu)` with `nu = (1, 1, -2)` retain cubic
  +6 and five exact zeros. Large and small neutrino scales, uniform charge
  scales 1e-150 through 1e150, and subnormal input charges cannot turn a
  nonzero rational into a certified zero.
- Exact neutral matching selects the lighter massive eigenstate with positive
  projection onto the new gauge boson. It takes its physical mass below the
  unmixed Z mass and the VEV-weighted doublet charge. This inputs a scalar
  configuration without certifying a scalar potential. The single-doublet
  constructor analytically cancels the leading visible axial term.
- Eq. `uv-massrel` gives 15565.0345528 MeV and 0.0267718341 with Hazma's
  electroweak VEV for the illustrative point quoted as 15.55 GeV / 0.0268.
  Anomaly cancellation and phase-locking embeddability are separate
  diagnostics. With a 246 GeV VEV, the corresponding values are
  15550.6249392 MeV and 0.0268196180.
- The generic hypercharge sign follows the pinned `ax_uv.py` convention.
  Its light electromagnetic term is positive in `epsilon_B e cos(theta_W) Q`.
  The secluded loop takes the sign of the positive electron coupling in
  the pinned calculation, so its electromagnetic term is
  `-e epsilon_gamma Q`. Equating the two light-current coefficients gives
  `epsilon_gamma = -epsilon_B cos(theta_W)`.
- The secluded model freezes the real photon-mixing loop at the mediator
  pole below dimuon threshold. For the reference masses and alpha it gives
  the note's `gVee = 1.323116473027685e-7`. The public card uses Hazma's
  constants and gives `1.3230778483576e-7`, a relative change of
  `-2.91921919e-5` from the reference-input result. The low-energy
  model gives an electron branching fraction of `1.98268673683847e-5`.
- `build_model` accepts an externally supplied total width in MeV when
  the model cannot compute it. At 500 MeV the hypercharge-aligned RChT
  card activates the strange-vector three-pion coverage guard. An
  override sets the propagator width and leaves partial-width checks
  in force.

## Verification

- Build the worktree extension with
  `uv pip install -e . --config-setting 'build-args=--features test-probes'`
  and check the imported paths for both `hazma` and `hazma._core`.
- The rebuilt extension gave `28 passed in 1.54s` with
  `pytest -n 0 -q test/axial_vector_mediator/test_uv.py`. Coverage
  includes the charge-hierarchy and rescaling reproductions, the signed
  light-limit mixing conversion, the non-identical generation handoff,
  and the unchanged RChT guard with or without a propagator width.
- The committed independent `Fraction` Weyl-sum oracle compares all 1,536
  coefficients across 256 heterogeneous assignments, including decimal
  inputs, subnormal charges, overflowing cubes and shuffled heavy pairs.
- The three focused Rust UV tests passed. They cover the zero-momentum
  loop, aligned-charge cancellation and cubic residuals outside the
  floating-point range.
- The full suite after exact summation gave `3070 passed, 16 skipped,
  4 warnings, 127 subtests passed in 55.73s`. The first preflight reported
  four new Python lint findings, all corrected before the final gate.
  The final rerun returned `RESULT: PASS`, with `3070 passed, 16 skipped,
  4 warnings, 127 subtests passed in 68.30s (0:01:08)`. Exact command:

  ```sh
  scripts/agents/preflight.sh --paths 'hazma/axial_vector_mediator test/axial_vector_mediator' --md 'CHANGELOG.md projects/visible-axial-spectra/task-notes/task-12-uv-model-cards.md projects/visible-axial-spectra/task-notes/README.md'
  ```

  Black, isort delta, Ruff delta, cargo fmt, clippy, cargo test, pytest,
  import, markdownlint and forbidden-token gates all passed. Version bump
  was skipped because this is not a project-closing PR.

## Performance

Historical measurements before exact rational anomaly summation; the
anomaly timing below does not describe the current implementation.

Median of five runs of 3000 scalar calls with identical prepared inputs,
reported in microseconds per call on the development worktree. The Rust
column includes PyO3 argument conversion. The oracles are the NumPy
eigensystem, explicit Python charge and mass formulas, and SciPy quadrature.

| Operation | Rust/PyO3 (us) | Oracle (us) |
| --- | ---: | ---: |
| Neutral rotation and matched couplings | 0.531 | 22.183 |
| Anomaly coefficients | 0.861 | 2.053 |
| Minimal phase-locking bounds | 0.058 | 0.126 |
| Secluded photon loop and visible couplings | 0.513 | 4.017 |
| Four gauge-charge conversions | 0.365 | 0.397 |

The exact-sum implementation measured 85.195 us/call for generic dyadic
rows, 431.109 us/call for the non-dyadic hypercharge basis `(0.1, 0.3)`,
and 145.518 us/call for the within-generation +6 hierarchy (median of
five 1000-call runs, including PyO3 conversion). This cost is paid during
card construction; matched spectrum evaluation is unchanged.

## Public impact

`python projects/visible-axial-spectra/references/check_public_impact.py`
found all 164 existing recorded outputs bit-identical, with maximum
absolute difference 0.0.

## Stale-state sweep

The following dispositions condense the command output.

- The hidden-aware identifier sweep for `UVModelCard`, `GenerationCharges`,
  `AnomalyReport`, `H1H2SBounds`, `minimal_h1h2s_bounds` and the UV
  bindings resolved their implementation, documentation and tests (KEPT).
- The citation checker with `--changed-vs HEAD` and the three changed
  Markdown docs reported `docs scanned: 3`, `in-repo citations checked: 0`,
  `external citations skipped: 0`, and `out-of-range or ambiguous: NONE`.
- The hidden-aware stale-phrase sweep found Task 11's historical Task 12
  handoff (KEPT). The live task table and next-task handoff use the
  shipped card API (EDITED).
- The focused suite has 28 tests. The impact script rechecks the recorded
  164 outputs. Eq. `uv-massrel` and the two loop-input evaluations
  reproduce the numerical claims above.

| Exit criterion | Verification |
| --- | --- |
| Six anomaly sums, warnings and strict mode | Generic anomaly, dark spectator and charge-rescaling tests |
| Suppression and stable neutral rotation | Single-doublet scaling, NumPy eigensystem and degenerate-limit tests |
| Type-I, secluded and minimal phase locking | Named card tests, anomaly report and Eq. `uv-massrel` |
| Seeded loop and low-energy model integration | Reference loop test and model electron branching-fraction test |
| Rebuild, complete suite and impact audit | Integrated preflight and public-impact check above |

## Handoff to next task

Anomaly consumers must retain `None` as non-cancellation and must not add
a floating tolerance to `is_anomaly_free`. Generic charges denote exact
supplied binary values; analytic identities belong in named constructors.

For the pair-production and closing benchmark tasks, use
`UVModelCard.secluded_lmu_ltau` with mediator mass 75 MeV, visible coupling
`2.9713515625e-5` and dark axial coupling `0.00760666`. Construct the
low-energy model with `build_model`. The loop gives fixed couplings at
the mediator pole.

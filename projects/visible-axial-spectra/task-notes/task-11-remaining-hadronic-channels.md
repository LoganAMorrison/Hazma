# Task 11 Remaining hadronic channels

**Date:** 2026-12-05
**Project:** visible-axial-spectra
**Status:** Complete
**Plan References:** [Task 11](../PLAN.md#task-11-remaining-hadronic-channels)
and [numerical acceptance](../references/scope-and-acceptance.md)
**Related ADRs:** ADR-0001, ADR-0002, ADR-0004, ADR-0005
**Depends On:** Task 5

## Objective

Extend the axial mediator's exclusive hadronic rates and widths with a
declared ChPT or resonance theory.

## Exit criteria

- Cover charged pion and both kaon pairs, neutral pseudoscalar plus photon,
  both three-pion channels, and eta plus charged or neutral pion pairs.
- Reproduce the legacy pure-vector charged-pion rate and width and
  neutral-pion photon width to relative tolerance 3e-14 with matched inputs.
- Reproduce the fitted charged tau three-pion branching fractions of
  9.03% and 9.23% at the published quadrature. Verify the refined integration
  against the independent amplitude and the low-energy approach to ChPT.
- Exercise thresholds, source null directions, scalar and array input,
  widths, resonance metadata, primary lines and unsupported yields through
  the public model.
- Rebuild the Rust extension, pass preflight and compare previously released
  values against the project's stored baseline.

## Implementation

- `rust/src/kernels/axial_channels.rs` computes the two-body ChPT and HLS
  source form factors and their transverse densities.
  `rust/src/kernels/axial_hadronic_three_body.rs` computes the box anomaly,
  coherent eta-pion pole densities and the resonance axial three-pion
  current, including the fitted a1 and its running width.
- `rust/src/axial.rs` exposes the private batched densities, source
  activity and resonance metadata. The Python model adds validated
  `gvuu`, `gvdd` and `gvss` keyword couplings, each defaulting to zero.
  It checks each active source's upper energy limit and includes eligible
  hadronic poles in the thermal quadrature metadata. ChPT vector point
  currents warn above 600 MeV for open channels within the hard ceilings.
- The pure ChPT three-pion axial profiles retain their exact-isospin
  kinematics and existing 600 MeV support. The resonance profile uses
  physical pion masses, the neutral pion pole for three neutral pions and
  the omega vector source in the pinned HLS three-pion amplitude. The
  ChPT charged three-pion vector box shares its common-mass threshold
  with the ChPT axial calculation.
- Direct meson-photon line queries count one primary photon. Continuum,
  resolved-photon and cascade calls raise for a contributing charged pion
  or kaon pair, pseudoscalar-photon state, or eta plus two pions. Charged
  three-pion yields require the ChPT axial current with a vanishing vector
  contribution. The three-neutral-pion yield retains its photon box.
- An active isoscalar axial source above either eta-pion threshold blocks
  inclusive annihilation rates and computed widths. The per-channel rates
  expose the declared pole and box components. The RChT charged
  three-pion rate gives the omega and axial currents. The physical phi
  also feeds this final state, so a strange vector source above its
  charged three-pion threshold blocks totals and computed widths.
  An explicit propagator width permits model construction. Cascade
  weights still require the full set of open transverse currents.
- The matched point-current comparison uses the legacy MeV vector model.
  The maintained GeV vector model uses separate empirical form-factor
  fits. The historical neutral-pion photon cross-section prefactor
  discrepancy remains a standalone correction.

## Verification

- Rebuilt the editable Rust extension with `test-probes` and confirmed
  that `hazma` and `hazma._core` imported from the Task 11 checkout.
- The focused model suite passed 61 tests. It covers the matched
  point-current normalization, thresholds, source nulls, resonance
  filtering, primary-line energies and unavailable decay kernels.

  ```sh
  python -m pytest -n 0 -q test/axial_vector_mediator/test_axial_vector_mediator.py
  ```

- Rust tests compare matched transverse and longitudinal projections to
  the mediator-note amplitude assembly at research commit `3d9c6c7`
  (`version3/integrated/ax_xsec.py`), test unequal-mass phase-space
  kinematics, and check the low-energy resonance correction.
- With the published tau quadrature at 24 energy nodes and 16 Dalitz
  nodes per axis, the independent branching fractions are 9.028737100%
  and 9.231490841%. With 72 energy nodes and 144 per Dalitz axis they are
  9.071587984% and 9.230687384%. The Rust tests check both references
  using the same fitted parameters for both integrations.
- An independent acceptance review found that the original 48×48 Dalitz
  quadrature missed the 1e-6 endpoint target at 1600 MeV: the charged
  three-pion transverse and longitudinal densities differed by 7.26e-6
  and 9.55e-6, and the eta-pion-pair transverse density by 4.25e-6.
  Production integration now uses 96×96 nodes; the fitted a1 width's
  separately prescribed 16-point calibration grid is unchanged. The
  rebuilt extension agrees with the independent amplitudes at all 16
  energies from 925 to 1600 MeV, with worst relative errors 3.24e-9,
  4.40e-9 and 4.66e-12 for charged three-pion transverse, charged
  three-pion longitudinal and eta-pion-pair transverse densities.
- The warmed ten-channel, 40-point benchmark grid took a median 3.381 ms
  in Rust across 21 repetitions and 330.186 ms in the independent Python
  amplitude assembly across five repetitions (97.7× faster on this run).
  Across nonvanishing oracle values above 1e-30, the maximum relative
  difference was 1.34e-7 for charged three-pion densities; all channel
  differences are in the final benchmark artifact. The experiment used
  arm64 macOS, CPython 3.13.7 and Rust 1.100.1. Both paths used flavor couplings
  `G_V = (0.21, -0.13, 0.079)`, `G_A = (0.004, -0.006, 0.003)` and
  `alpha = 1/137.04`, with the invisible pair cut disabled.

| Channel | Benchmark energies (MeV) |
| --- | --- |
| pi pi | 300, 500, 775.26, 950 |
| k k | 994, 1019.461, 1250, 1450 |
| k0 k0 | 996, 1019.461, 1250, 1450 |
| pi0 g | 150, 350, 782.66, 1050 |
| eta g | 560, 700, 900, 1050 |
| etap g | 970, 1019.461, 1050, 1090 |
| pi pi pi0 | 450, 620, 782.66, 1100 |
| pi0 pi0 pi0 | 410, 500, 750, 1250 |
| eta pi pi | 830, 900, 957.78, 1100 |
| eta pi0 pi0 | 822, 900, 957.78, 1100 |

Before the external review response, path-scoped preflight passed with
`3034 passed, 16 skipped,
4 warnings, 127 subtests passed in 103.90s (0:01:43)`. It includes the
96×96 fix, endpoint regression, editable extension rebuild, and all changed
documentation. The final public-impact check matched all 164 saved outputs
bit for bit (maximum absolute difference 0.0).

## Review follow-up

- Public regression tests pin the compiled legacy charged-pion rate
  after matching its pion mass, the resonance charged-three-pion
  amplitude at 600 MeV, and the independent neutral-three-pion rate and
  photon spectrum at 1200 MeV. In the neutral channel the pole
  normalization is constant over phase space, so its mass rescaling
  cancels from the normalized photon spectrum.
- The Linux Python 3.10 and 3.11 CI jobs exhausted memory when SciPy
  requested a 16 GiB integration workspace at `INT_MAX`. The test now
  verifies the result and success status of the compiled Hazma
  integrator at that limit, with a modest workspace for the SciPy
  comparison.
- The focused review-response command passed 179 tests in 16.99 s.

  ```sh
  python -m pytest -n 0 -q test/axial_vector_mediator test/test_core_quad.py
  ```

- Round-2 final preflight passed: `3038 passed, 16 skipped, 4 warnings,
  127 subtests passed in 101.29s (0:01:41)`. The final public-impact
  comparison found all 164 saved outputs unchanged, with maximum absolute
  difference `0.0`. The captured records are `task-11-preflight-r2.log`
  and `task-11-public-impact-r2.json`.

- The final review-response regressions fail on the prior head for four
  cases. The missing RChT strange-vector contribution was unchecked at
  1019.461 MeV and one ULP above the charged three-pion opening. Both
  ChPT kaon directions retained a spurious charge of about 1.39e-17
  when the relevant flavor charges matched. The chiral kaon densities
  and activity now use the same direct flavor-charge differences.
- The rebuilt model and quadrature suites passed 183 tests in 16.69 s
  with the same focused command. The Rust `axial_channels` filter
  passed all four tests, including exact ChPT zeros and nonzero RChT
  densities for the same equal-charge kaon inputs.
- The final preflight passed with `3042 passed, 16 skipped, 4 warnings,
  127 subtests passed in 101.46s (0:01:41)`. The final public-impact
  audit matched all 164 saved outputs bit for bit, with maximum absolute
  difference `0.0`. The captured records are `task-11-preflight-r3.log`
  and `task-11-public-impact-r3.json`.

## Numerical impact

`python projects/visible-axial-spectra/references/check_public_impact.py`
matched all 164 recorded released outputs bit for bit in the rebuilt
checkout. The release's original vector mediator is untouched. The
matched-input parity checks compare the new current to the point-current
formula evaluated at the same 139.57039 MeV charged pion mass as the
legacy width. The legacy public cross section uses 139.57018 MeV.

The difference between the unmatched public rates is shown below. Both
models use `mx = 80 MeV`, `mv = 450 MeV`, `gvxx = 0.3`,
`(gvuu, gvdd, gvss) = (0.2, -0.1, 0.04)`, the same total width and
zero lepton couplings. The new model has zero axial couplings. The
legacy cross section is multiplied by the Møller velocity.

| Center-of-mass energy (MeV) | New sigma v (MeV⁻²) | Legacy sigma v (MeV⁻²) | New / legacy − 1 |
| --- | --- | --- | --- |
| 279.141 | 1.242687501257e-18 | 6.165912820294e-18 | -7.984584703879e-1 |
| 280 | 3.051625378391e-13 | 3.053859733318e-13 | -7.316494936020e-4 |
| 300 | 4.291030148562e-11 | 4.291155080929e-11 | -2.911392494021e-5 |
| 600 | 1.119796955253e-9 | 1.119798351493e-9 | -1.246866927263e-6 |

## Stale-state sweep

These dispositions condense the command output. The Task 5 note retains
its record of the original sole ChPT implementation and its test names.
Current provider descriptions and handoffs identify both choices and the
separate mediator-pair task.

- The hidden-aware identifier sweep for `hadronic_vector_active`,
  `hadronic_resonances`, `hadronic_densities` and
  `rcht_three_pion_axial` locates only current definitions and calls in
  `hazma/axial_vector_mediator/_model.py`, `rust/src/axial.rs` and
  `rust/src/kernels/axial_hadronic_three_body.rs` (KEPT). The two
  superseded tests appear only in the Task 5 historical verification
  table (KEPT).
- Doc citations checked with `scripts/agents/check_doc_citations.py` and
  the explicit changed paths, including this new note. The checker
  reported `docs scanned: 7`, `in-repo citations checked: 0`,
  `external citations skipped: 0`, and
  `out-of-range or ambiguous: NONE`.
- The hidden-aware stale phrase sweep found the implemented Task 11
  coverage in ADR-0004 and the task-notes README (KEPT). The Task 5
  implementation notes document the initial supported theory (KEPT).
  The working handoff covers the remaining mediator-pair work (EDITED).
- The benchmark grid has ten channels and four energies each. The
  focused pytest command reported 61 tests. The public impact script
  reported 164 samples and zero maximum difference.

| Exit criterion | Verification |
| --- | --- |
| Complete hadronic rate channels | Batched reference grid and public model rate and threshold tests |
| Matched vector parity | `test_chpt_vector_pion_widths_and_rate_match_legacy_vector_model` |
| Tau branching ratios and low-energy matching | Rust fitted tau and low-energy checks |
| Thresholds, inputs and observation boundaries | Focused public-model suite |
| Rebuild, preflight and public impact | Round-2 final gate passed; 164 saved outputs unchanged |

The round-2 preflight and public-impact records contain the final gate
results. The refined endpoint sweep and benchmark outputs are retained in
the Task 11 final evidence artifact outside the repository.

## Handoff to next task

Task 12 can pass the flavor-diagonal vector couplings through `gvuu`,
`gvdd` and `gvss`. Task 13 owns the consolidated declaration of each
channel's validity, and Task 16 records separate coverage for rates,
photon lines, continuum and cascades in the generated matrix.

# Task 2: Coherent neutral amplitudes

**Date:** 2026-12-06
**Project:** pseudo-scalar-mediator
**Status:** Complete
**Plan references:** Task 2 in [PLAN.md](../PLAN.md)
**Related ADR:** [ADR-0001](../adrs/ADR-0001-coherent-neutral-source.md)
**Depends on:** Task 1

## Objective and scope

Implement the private real-axis two-state isovector benchmark specified by
[ADR-0001](../adrs/ADR-0001-coherent-neutral-source.md). The leading-cut
photon calculation uses signed source and contact amplitudes up to
400 MeV and below the common-mass three-pion threshold.

## Files changed

- `hazma/pseudo_scalar_mediator/_neutral.py`: `NeutralPionSystem`, the
  coherent photon amplitude and per-pair rate, raw source response,
  inverse propagator and resolved photon/dark cut matrices.
- `test/pseudo_scalar_mediator/test_neutral.py`: independent inversion,
  numerical pins, complex pole windows, analytic limits and validation.
- ADR-0001: action, signs, normalization, cut ownership, domain and poles.

## Decisions and findings

The kinetic matrix contains both `Z_aa=1+eps^2` and `Z_a,pi=-eps`.
Keep the full off-diagonal photon Gram cut and the diagonal dark-pair cut
in one inverse. Do not append an isolated measured pion total width.
Evaluate the coherent photon numerator before squaring, since a quadratic
cut contraction loses digits at destructive interference.

The independent reference card uses explicit `f=92.2 MeV` and
`alpha=1/137.035999`. The implementation defaults reuse Hazma's existing
constants. The card and defaults therefore remain distinct inputs.

The bare inputs `m_pi=134.9768 MeV` and `m_a=320 MeV` differ from the
complex pole locations. Independent 70-digit complex root finding pins
real-axis rates at the centers and half-width offsets of both dressed
poles. Generalized real-mode checks separately enforce the noncanonical
kinetic normalization. The complex poles are properties of the declared
leading-cut model, not a precision prediction for measured resonances.

The optical identity is tested with the photon and dark elastic channels.
At the exact dark threshold the imaginary forward response is approximately
16 orders below its real part, and complex division loses relative digits.
Only that comparison uses `2e-7`, with margin for platform-dependent
cancellation; other optical points use `3e-13`.
The exclusive photon rate retains its cancellation-stable evaluation.
Ultra-narrow complex-pole window pins use `3e-8`, allowing a fewfold margin
over the observed several-`1e-9` binary64 coordinate-rounding differences.
The independently pinned one-ULP threshold response remains at `3e-14`
relative tolerance, and the exact interference-zero criterion is unchanged.

### Stability immediately above the dark threshold

The dark cut reuses the elementary rate kernel's stable `_beta` helper.
It forms `(q-2*m_chi)/q` before multiplying the remaining threshold factor;
forming `1-2*m_chi/q` first loses a bit of the tiny kinetic energy when
`q=np.nextafter(2*m_chi, +inf)`. The error changes the absorptive denominator
when the bare mediator pole coincides with that threshold.

The regression uses the same reference card with `m_a=80 MeV` and
`strength=0`, at `q=np.nextafter(80., +inf) MeV`. Independent factorized
phase space, `sqrt((q-2m)*(q+2m))/q`, gives
`B_chi,aa=2.3518861705015812e-8 MeV^2`. A separate linear solve with that
cut gives `sigma*v_M=21.90360908421972 MeV^-2`. The former evaluation gave
`2.629488676291598e-8 MeV^2` and `17.523276338660988 MeV^-2`, respectively.
The regression fails on the former implementation and passes with the
stable cut. It checks scalar and array results and a closed cut at and
immediately below threshold. Its `3e-14` relative tolerance, with zero
absolute tolerance, allows binary64 arithmetic without hiding the lost
threshold precision. This changes the new private coherent calculation;
the recorded 164-value existing public-output grid remains unchanged.

The neutral kernel also reuses the elementary `_real` validator, so both
kernels reject nonnumeric, boolean and object-dtype inputs consistently.
Focused cases cover those failures while existing scalar/array parity and
all numerical pins continue to pass. ADR-0001 makes the flavor generator,
completed kinetic square, signed epsilon, identical phase-space factor,
later photon yield multiplicity and omitted lepton cuts explicit.

### Legacy audit

Read the experimental pseudoscalar `_widths.py`, `_cross_sections.py` and
its package imports. Its photon expressions use an expanded mixing parameter
and a single isolated denominator with a total width. Those expressions do
not establish the full common-channel cut or signed two-state interference
used here, and were not copied. Its package also names obsolete maintained
module imports. The experimental package remains unchanged and unused.

Read `hazma/form_factors/axial/_poles.py`: its Proca-longitudinal contact,
one-insertion expansion and mixing guard describe an axial source. They are
not the propagating spin-zero inverse used here. Shared parameters and the
existing NumPy/SciPy dependencies suffice; no Rust or existing public
calculation changes are required.

## Verification

The editable extension with `test-probes` was installed in the
task worktree and verified before Python tests:

```sh
uv venv .venv
uv pip install --python .venv/bin/python -e . --group dev --group lint --config-settings build-args='--features test-probes'
```

Import checks confirmed both `hazma` and `hazma._core` resolve inside this
worktree. The verification source is `da0460b658df67367662c9168b379495e24e057f`
plus the threshold cut, shared validation, regression and documentation
changes described here. Final checks:

| Command | Result |
| --- | --- |
| `.venv/bin/pytest -n 0 test/pseudo_scalar_mediator/test_neutral.py -q` | 36 passed |
| `.venv/bin/black --check --diff hazma/pseudo_scalar_mediator/_neutral.py test/pseudo_scalar_mediator/test_neutral.py` | Passed; two files unchanged |
| `.venv/bin/isort --check-only --diff hazma/pseudo_scalar_mediator/_neutral.py test/pseudo_scalar_mediator/test_neutral.py` | Passed |
| `.venv/bin/ruff check hazma/pseudo_scalar_mediator/_neutral.py test/pseudo_scalar_mediator/test_neutral.py --output-format concise` | All checks passed; existing top-level configuration deprecation warning |
| `.venv/bin/python -m compileall -q hazma/pseudo_scalar_mediator/_neutral.py test/pseudo_scalar_mediator/test_neutral.py` | Passed |
| `.venv/bin/python projects/visible-axial-spectra/references/check_public_impact.py` | 164 existing public-output samples unchanged; maximum absolute difference 0.0 |
| `git diff --check` | Passed; new files additionally read and checked by format/lint commands |

### Visual evidence

The PR figure compares the photon rate with an independent GeV matrix
solve. A 70-digit root solve locates the pion-like and mediator-like
modes and sets the fine energy windows. The panels label both modes and
the exact interference zero. Residuals use the incoherent intensity as
their denominator so they remain defined at the zero. The plotted
maximum normalized discrepancy is 7.56e-9 near the narrow pion mode.
The PR records the evaluated implementation commit and reproduction
command. The registered [PR #144 visual evidence script](https://github.com/LoganAMorrison/Hazma/blob/51efaba274539c044719c25ed457f3e13a12e68c/task-2-coherent/coherent_figure.py)
contains the independent GeV evaluation and 70-digit pole construction;
use that committed script to regenerate the comparison.

## Exit criteria mapping

| Criterion | Evidence |
| --- | --- |
| Basis, signs, photon contact and cuts | ADR-0001; photon polarization/width test; explicit cut matrices |
| Independent neutral inversion and channel cuts | `test_independent_solve_across_poles_and_zero`; `test_optical_identity_and_resolved_cut_sum` |
| Analytic small mixing and zero source limits | `test_small_mixing_limit`; `test_threshold_scalar_array_and_zero_sources`; zero-contact and zero-kinetic-mixing tests |
| Two dressed poles | `test_two_generalized_modes_and_near_pole_responses`; `test_complex_pole_window_pins`; pole table in ADR-0001 |
| Destructive interference and common-cut ownership | `test_interference_zero_and_adjacent_ratios`; optical test; four-window comparison |
| Scalar/array behavior, thresholds and input errors | Scalar/array, invalid-energy, common-threshold and invalid-parameter tests; `test_dark_cut_and_photon_rate_one_ulp_above_threshold` |
| Existing public numerical outputs preserved | 164-sample baseline above |
| Integration gate | Full preflight recorded below |

## Integrated preflight

Run from the task worktree with its editable `test-probes` build.

```sh
PATH="$PWD/.venv/bin:$PATH" scripts/agents/preflight.sh --paths 'hazma/pseudo_scalar_mediator test/pseudo_scalar_mediator' --md 'projects/pseudo-scalar-mediator/task-notes/task-2-coherent-neutral-amplitudes.md projects/pseudo-scalar-mediator/adrs/ADR-0001-coherent-neutral-source.md'
```

```text
PASS   pytest                  3529 passed, 16 skipped, 16 warnings, 127 subtests passed in 53.02s
RESULT: PASS
```

Formatting, lint, Rust, Python import, and Markdown checks passed. The
legacy audit matched all 164 values exactly.

## Stale-state sweep

The live task status, ADR, and exclusive-channel support agree.
The threshold identifier and numerical-result sweep found the regression
and its evidence in this note; prior verification counts were updated to
36 focused tests; full-suite results are recorded above. Project Markdown,
citation bounds
and `git diff --check` passed. The focused regression was confirmed red on
the preceding implementation before the stable helper was connected.

## Handoff to next task

Task 3 uses `source_response(q)` in MeV^-2 and `cut_matrices(q)` in
MeV^2 with trailing `(a, pi0)` field axes. Its bare three-pion
amplitudes and full channel matrix enter the same inverse. Extending
the calculation above the common-mass pion threshold requires the
same matrix contribution in the dressed propagator and decay rates.

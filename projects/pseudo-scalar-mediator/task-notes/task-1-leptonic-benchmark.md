# Task 1 Leptonic benchmark

**Date:** 2026-12-06
**Project:** pseudo-scalar-mediator
**Status:** Complete
**Plan References:** Task 1 and Numerical impact in `../PLAN.md`
**Related ADRs:** Axial ADR-0005 (rate conventions)
**Depends On:** Visible axial spectra project

## Objective

Establish the spin-zero rate and width normalization for Dirac initial states
and charged-lepton final states.

## Exit criteria

- Reproduce independent tree-level decay widths and per-pair Møller rates
  at the declared card inputs.
- Check both incoming and outgoing thresholds, zero couplings, invalid
  input, and scalar and array results. Check that the incoming
  threshold retains a finite rate when an s-wave channel is open.
- Reproduce the existing public-output baseline and pass preflight.
- Record and render the width and annihilation-rate comparisons for review.

## Inputs reviewed

- [Project plan](../PLAN.md).
- [Axial rate convention](../../visible-axial-spectra/adrs/ADR-0005-rates-per-pair-in-sigma-v-moller.md),
  for units, exact threshold behavior, and the one-time population factor.

## Findings

The private Python implementation in `hazma/pseudo_scalar_mediator/_rates.py`
uses NumPy broadcasting and adds no public exports. Its functions are
`partial_width`, `leptonic_widths`, `annihilation_rate`, and `cross_section`.
Widths use MeV and rates and cross sections use MeV^-2. Real signed
couplings are dimensionless. The width sum contains electron, muon and
invisible Dirac pairs and is evaluated at the mediator mass, giving a
fixed on-shell width in the isolated-pole denominator. Additional channels
must be supplied before using this width outside the leptonic benchmark.

The independent `test/pseudo_scalar_mediator/leptonic_spinor_oracle.py`
constructs explicit complex Dirac matrices with metric (+---) and computes
both spin traces and two-body phase space. The unaveraged pair trace is
2s; dividing the incoming trace by four gives s/2. Their product gives
`g_chi^2 g_lepton^2 s beta_lepton / (8 pi |D|^2)` for the per-pair
Møller rate. No Dirac population factor is included. The cross section
divides this rate by `2 beta_chi`.

Closed outgoing channels and zero couplings return zero even at a
zero-width pole. A coupled open zero-width pole returns infinity. The
incoming threshold retains a finite s-wave rate, and its cross section
is infinite only when that rate is nonzero. The velocity factor computes
the energy excess before dividing, preserving relative accuracy one
representable energy above threshold. Invalid masses, widths, nonfinite
values and nonnumeric or complex arrays raise ValueError.

## Decisions and implementation notes

`cross_section` promotes the already validated input energies and masses to
float64 before computing the incoming flux factor, matching the rate path.
Float32 inputs describe their exactly represented values; the kernel does
not round intermediate kinematics back to float32. This corrects a maximum
relative discrepancy of 1.44e-8 on the regression grid.

The independent spin-zero Breit-Wigner relation at the pole is
`pi B_chi B_lepton / k_chi^2 = 4 pi B_chi B_lepton / (s beta_chi^2)`.
The cross-section test uses independently pinned electron, muon, invisible
and total widths to evaluate this relation, without the production rate
or width functions. A separate test covers an open zero-width pole,
including coincident incoming threshold and mediator pole.

## Verification

### Review-response verification

Run commands from the task worktree with its `.venv/bin` on PATH.

```text
pytest -n 0 test/pseudo_scalar_mediator -q
78 passed in 0.26s

ruff check hazma/pseudo_scalar_mediator test/pseudo_scalar_mediator
All checks passed!
```

The test module `test/pseudo_scalar_mediator/test_rates.py` checks independent
Dirac traces, decay phase space, incoming and outgoing threshold edges,
zero coupling and singular-pole masking, massless and equal-mass limits,
scalar and array parity, integer and float32 inputs, signed couplings, width
conservation, invalid inputs, independent cross-section normalization and
pinned values. Traces and decay widths
use roundoff budgets of 2e-15 to 3e-15. Pole-neighbor comparisons use
2e-12 because the oracle subtracts squared masses directly.
The independent high-precision pins use 60-digit decimal card inputs and
a 3e-15 float64 budget. Regenerate them with:

```sh
python test/pseudo_scalar_mediator/high_precision_pins.py
```

This script imports mpmath and the standard library only. Its explicit
inputs are `m_a=250`, `m_chi=55`, `m_e=0.5109989461`,
`m_mu=105.6583745` MeV and dimensionless `g_chi=0.2`, `g_e=0.008`,
`g_mu=-0.025`. It evaluates the trace-derived formulas
`Gamma_f = g_f^2 M sqrt(1-4m_f^2/M^2)/(8 pi)` and
`rate_f = g_chi^2 g_f^2 s sqrt(1-4m_f^2/s)/(8 pi |D|^2)` with
`D = s-m_a^2+i m_a sum_f Gamma_f(m_a)`, masking closed channels to zero.
It prints 30 significant digits for widths and rates at
110, 220, 250 and 300 MeV. These reproduce the literals in the tests.

At the plan's card, electron, muon and invisible widths are respectively
0.0006366144528539684, 0.003322012420796685 and
0.3573019610768259 MeV, totaling 0.3612605879504765 MeV.
At 250 MeV center-of-mass energy, the electron and muon Møller rates
are 7.804683713783508e-7 and 4.072677916963002e-6 MeV^-2.

### Rendered comparison provenance

Visual evidence in this task's PR: the accepted figure was rendered and
inspected against committed head
`135cd16b6b4dd3f4f45e9ab6287d48bcfa7529c8`, with maximum relative
residuals of 8.89e-16 for widths and 3.91e-14 for rates, and fixed total
width 0.361260587950477 MeV. The earlier working-tree draft had width
residual 5.62e-12 and rate residual 3.91e-14; it is historical evidence,
separate from the accepted committed-head figure. The scalar/float64
benchmark curves are unaffected by the float32 flux correction.

### Prior implementation gate

```text
scripts/agents/preflight.sh --paths "hazma/pseudo_scalar_mediator test/pseudo_scalar_mediator"
PASS black --check
PASS isort --check-only: 0 new (0 pre-existing at a78051e8eaa6)
PASS ruff check: 0 new (0 pre-existing at a78051e8eaa6)
PASS cargo fmt --check
PASS cargo clippy
PASS cargo test
PASS pytest: 3487 passed, 16 skipped, 16 warnings, 127 subtests passed in 52.03s
PASS import hazma: version 2.4.0
SKIP markdownlint: no --md files given
SKIP version bump: not a closing PR
PASS forbidden tokens: none added
RESULT: PASS
```

This prior gate tested the uncommitted implementation on base
`a78051e8eaa6d9751f6533a54fabca5f3e243f62`. An earlier development
run failed new Python lint findings; all were corrected before this pass.
The review-response gate below supersedes this prior gate for current changes.

### Review-response full gate

```text
scripts/agents/preflight.sh --paths "hazma/pseudo_scalar_mediator test/pseudo_scalar_mediator" --md "projects/pseudo-scalar-mediator/task-notes/task-1-leptonic-benchmark.md"
PASS black --check
PASS isort --check-only: 0 new (0 pre-existing at a78051e8eaa6)
PASS ruff check: 0 new (0 pre-existing at a78051e8eaa6)
PASS cargo fmt --check
PASS cargo clippy
PASS cargo test
PASS pytest: 3493 passed, 16 skipped, 16 warnings, 127 subtests passed in 50.16s
PASS import hazma: version 2.4.0
PASS markdownlint: projects/pseudo-scalar-mediator/task-notes/task-1-leptonic-benchmark.md
SKIP version bump: not a closing PR
PASS forbidden tokens: none added
RESULT: PASS
```

This gate tested the review-response working tree based on
`135cd16b6b4dd3f4f45e9ab6287d48bcfa7529c8`. Markdown and citation checks
were repeated after inserting these evidence lines.

## Numerical impact

```text
python projects/visible-axial-spectra/references/check_public_impact.py
existing_output_samples: 164
photon_positron_neutrino_grid_points: 32
energy_grid_mev: [0.6, 49.0]
vector_width_grid_mev: [300.0, 450.0, 600.0, 1000.0]
maximum_absolute_difference: 0.0
status: unchanged on the recorded grid
```

Both `hazma` and `hazma._core` imports resolved inside the task worktree.
No existing library path was edited, and no released numerical value moved
on the recorded grid.

## Files changed

- `hazma/pseudo_scalar_mediator/__init__.py`: package docstring only.
- `hazma/pseudo_scalar_mediator/_rates.py`: private leptonic kernels.
- `test/pseudo_scalar_mediator/leptonic_spinor_oracle.py`: independent oracle.
- `test/pseudo_scalar_mediator/test_rates.py`: benchmark and edge tests.
- `test/pseudo_scalar_mediator/high_precision_pins.py`: reproducible decimal pins.
- This task note: verification and normalization evidence.

## Open questions

None for the private leptonic benchmark. The supported public numerical
range remains a later model-level decision; extreme unphysical arithmetic
conditioning is outside this benchmark scope.

## Plan impact

**Impact Level:** None. The public model, neutral amplitudes and hadronic
channels remain
outside the leptonic primitive scope.

## Stale-state sweep

The following summaries are folded from the actual commands; dispositions
refer to the task scope. Source and test files were inspected in full.

```text
python scripts/agents/check_doc_citations.py projects/pseudo-scalar-mediator/task-notes/task-1-leptonic-benchmark.md
docs scanned: 1
in-repo citations checked: 0
external citations skipped: 0
out-of-range or ambiguous: NONE
```

| Sweep | Command | Actual and disposition |
| --- | --- | --- |
| Identifiers | `rg -n --hidden 'partial_width\|leptonic_widths\|annihilation_rate\|cross_section\|leptonic_spinor_oracle' projects/pseudo-scalar-mediator/ docs/ README.md hazma/pseudo_scalar_mediator test/pseudo_scalar_mediator .claude/ .codex/` | KEPT: private implementation, tests and this note; unrelated existing cross-section mentions remain valid. |
| Line citations | `rg -n '(_rates\|test_rates\|leptonic_spinor_oracle)\.py:[0-9]+' projects/pseudo-scalar-mediator/ docs/` | No occurrences. |
| Forward claims | `rg -n '(Task [0-9]+ will\|will be added\|still pending\|today: ?stub\|currently\|In Progress)' projects/pseudo-scalar-mediator/ hazma/pseudo_scalar_mediator/` | KEPT: project PLAN remains In Progress; task table is orchestrator-owned; template status choices are not live state. This sweep command also matches itself. |
| Focused count | `pytest -n 0 test/pseudo_scalar_mediator -q` | 78 passed. |
| Full count | Review-response preflight above | 3493 passed, 16 skipped, 127 subtests passed. |
| Numerical impact | Public-impact command above | 164 samples; maximum absolute difference 0.0. |

| Exit criterion | Evidence |
| --- | --- |
| Independent widths and rates | Explicit Dirac-trace oracle and reproducible high-precision pins; independent branching-width cross-section check. |
| Thresholds, zero/invalid inputs, scalar/array parity | Threshold, masking, broadcasting and validation tests in the focused suite. |
| Existing public values and preflight | Public-impact result and full gate above. |
| Rendered comparisons | Accepted committed-head figure in this task's PR, distinct from the earlier draft; provenance above. |

The pre-fix sweep used
`rg -n --hidden '5\.62e-12|to be rerendered|72 passed|3487 passed'`
over `projects/pseudo-scalar-mediator/ docs/ hazma/ test/ .claude/ .codex/`
and `README.md CHANGELOG.md`. All hits were in this note. The forward
rerender claim was replaced with accepted committed-head provenance;
the first-draft residual and prior gate count are retained as history.
The current focused and full counts are recorded separately. Post-fix
hits are the explicitly historical residual and gate count, and this
sweep's quoted pattern. The sweeps were repeated on the frozen note.

The note status is Complete and each exit criterion has evidence above.
The package and test paths were introduced by this task. The review-response
diff edits the private rate module, test module and this note, and adds the
standalone pin-generation script. No existing public source was modified.

## Handoff to next task

Carry the explicit Dirac spin normalization and per-pair Møller convention
into the coherent propagator. The private rates accept an explicit fixed
on-shell width; the leptonic width sum omits hadronic contributions.

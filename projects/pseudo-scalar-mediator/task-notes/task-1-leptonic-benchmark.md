# Task 1 Leptonic benchmark

**Status:** Complete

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

## Findings and implementation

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

## Verification

Run commands from the task worktree with its `.venv/bin` on PATH.

```text
pytest -n 0 test/pseudo_scalar_mediator -q
72 passed in 0.29s

ruff check hazma/pseudo_scalar_mediator test/pseudo_scalar_mediator
All checks passed!
```

The test module `test/pseudo_scalar_mediator/test_rates.py` checks independent
Dirac traces, decay phase space, incoming and outgoing threshold edges,
zero coupling and singular-pole masking, massless and equal-mass limits,
scalar and array parity, integer inputs, signed couplings, width
conservation, invalid inputs and pinned values. Traces and decay widths
use roundoff budgets of 2e-15 to 3e-15. Pole-neighbor comparisons use
2e-12 because the oracle subtracts squared masses directly.
The independent high-precision pins use 60-digit decimal card inputs and
a 3e-15 float64 budget.

At the plan's card, electron, muon and invisible widths are respectively
0.0006366144528539684, 0.003322012420796685 and
0.3573019610768259 MeV, totaling 0.3612605879504765 MeV.
At 250 MeV center-of-mass energy, the electron and muon Møller rates
are 7.804683713783508e-7 and 4.072677916963002e-6 MeV^-2.

Visual evidence in this task's PR: the width and rate comparisons were
rendered and inspected before commit and are to be rerendered against
the PR head. Maximum plotted relative residuals were 5.62e-12 for
widths and 3.91e-14 for rates, using the fixed benchmark total width
0.361260587950477 MeV.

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

The final gate tested the uncommitted source on base
`a78051e8eaa6d9751f6533a54fabca5f3e243f62`. An earlier development
run failed new Python lint findings; all were corrected before this pass.
The orchestrator owns the final Markdown gate and task-status table update.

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
- This task note: verification and normalization evidence.

## Plan impact

None. The public model, neutral amplitudes and hadronic channels remain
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
| Focused count | `pytest -n 0 test/pseudo_scalar_mediator -q` | 72 passed. |
| Full count | Preflight command above | 3487 passed, 16 skipped, 127 subtests passed. |
| Numerical impact | Public-impact command above | 164 samples; maximum absolute difference 0.0. |

| Exit criterion | Evidence |
| --- | --- |
| Independent widths and rates | Explicit Dirac-trace oracle and high-precision pins in the focused tests. |
| Thresholds, zero/invalid inputs, scalar/array parity | Threshold, masking, broadcasting and validation tests in the focused suite. |
| Existing public values and preflight | Public-impact result and full gate above. |
| Rendered comparisons | Visual evidence in this task's PR, rendered and inspected before commit. |

The note status is Complete and each exit criterion has evidence above.
All listed implementation and test paths are newly created in this diff;
this note is also newly created. No existing public source was modified.

## Handoff to next task

Carry the explicit Dirac spin normalization and per-pair Møller convention
into the coherent propagator. The private rates accept an explicit fixed
on-shell width; the leptonic width sum omits hadronic contributions.

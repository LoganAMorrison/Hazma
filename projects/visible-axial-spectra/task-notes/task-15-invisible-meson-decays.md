# Task 15: Invisible meson decays

**Date:** 2026-12-06
**Project:** visible-axial-spectra
**Status:** Complete
**Plan References:** Task 15; Task 4; numerical-impact contract
**Related ADRs:** ADR-0003 (project-scoped)
**Depends On:** Tasks 4 and 5

## Objective

Expose invisible pi0, eta and eta-prime branching fractions and comparisons
with caller-supplied limits in the simplified axial-vector mediator model.

## Exit Criteria

- Reuse the maintained longitudinal residues and invisible widths.
- Preserve the distinction between visible and total meson widths.
- Verify threshold closure, helicity suppression, shapes and invalid inputs.
- Recover the 60 MeV aligned-current kappa bound and both ends of the
  illustrative hypercharge exclusion window.
- Existing recorded public values remain unchanged.

## Inputs Reviewed

- `../PLAN.md`, Tasks 4 and 15 and numerical-impact requirements.
- `../adrs/ADR-0003-proca-embedding-of-longitudinal-meson-poles.md`.
- `task-4-coherent-longitudinal-poles.md` and maintained pole code/tests.
- Research commit `3d9c6c7`, `version3/note_v3/sec_ax_inv.tex`.
- Research commit `3d9c6c7`, integrated `extensions/meson_cosmology.py`.

## Findings

- The existing Rust-backed pole API already provides the required widths.
- Experimental limits are caller inputs, with no runtime research dependency.
- The simplified contact excludes physical-pseudoscalar interference in a
  UV completion; callers need that completion's total residue.

## Decisions and Implementation Notes

- A frozen public `InvisibleMesonDecays` card holds existing current, cut
  and pole inputs; outputs follow (pi0, eta, eta-prime).
- Positive supplied pole widths are interpreted as visible widths, and
  the invisible channel is added in the branching-fraction denominator.
- The branching ratio uses scaled widths to avoid an overflowing sum.
- No model-class change or new Rust numerical work is needed.

## Files Changed

- `hazma/axial_vector_mediator/_invisible.py`: public decay card.
- `hazma/axial_vector_mediator/__init__.py`: public export, retaining
  UV/domain APIs.
- `test/axial_vector_mediator/test_invisible.py`: independent references and edges.
- `docs/source/axial_vector_mediator.rst`, `CHANGELOG.md`: public contract.
- This task note and `README.md`: completion and next-task handoff.

## Verification

Integrated on Task 14 commit `f4e63161c69445f94ef2890c14846b955cf46ee2`.
The editable extension was rebuilt with `--features test-probes` in a dedicated
Python 3.13.7 environment and Cargo target. Both `hazma.__file__` and
`hazma._core.__file__` resolve inside the integration worktree.
No numerical kernel changed; the public card reuses the maintained Rust path.

Commands run from the repository root with that environment active:

```text
pytest -q test/axial_vector_mediator/test_invisible.py
48 passed in 5.98s

python projects/visible-axial-spectra/references/check_public_impact.py
existing_output_samples: 164
maximum_absolute_difference: 0.0
status: unchanged on the recorded grid

scripts/agents/preflight.sh
PASS black --check: hazma test
PASS isort --check-only: 0 new (68 pre-existing at af324a24e63e)
PASS ruff check: 0 new (6046 pre-existing at af324a24e63e)
PASS cargo fmt --check
PASS cargo clippy
PASS cargo test
PASS pytest: 3398 passed, 16 skipped, 19 warnings, 127 subtests passed
  in 47.37s
PASS import hazma: version 2.3.0
PASS forbidden tokens: none added
RESULT: PASS
```

Markdown was checked separately after the prose was finalized. The project
is not closing, so the version-bump gate was intentionally skipped.
The focused tests independently pin the aligned-current bound to
`5.3391421468426066e-6 GeV^-2`, the lower exclusion edge to
`1.354867666272983 MeV`, and the upper gap to `5.478923196388618 eV`.
These reproduce the rounded Task 15 gates in the research note
`sec:ax-inv` and `sec:ax`, commit `3d9c6c7`.

## Open Questions

None.

## Plan Impact

**Impact Level:** None

No change to task ordering or canonical physics contracts.

## Stale-state sweep

Folded dispositions from the identifier, forward-phrase, cross-document and
line-citation searches over the project, docs, source, tests and agent skills:

- KEPT: `InvisibleMesonDecays`, `limit_ratios` and `invisible_widths` match
  their public implementation, Sphinx entry, tests and handoff. All 12 prior
  package exports and all Task 14 Sphinx/changelog lines remain present.
- EDITED: the task table and handoff now identify Task 15 as complete and
  Task 16 as next. The project remains open; prior completed-task notes and
  stored sweep artifacts remain historical records.
- KEPT: no new source line-number citations. Mechanical citation check:

```text
python scripts/agents/check_doc_citations.py --changed-vs origin/master
docs scanned: 6
in-repo citations checked: 0
external citations skipped: 0
out-of-range or ambiguous: NONE
```

| Claim | Command or test | Actual |
| --- | --- | --- |
| Focused coverage | `pytest -q test/axial_vector_mediator/test_invisible.py` | 48 passed |
| Full suite | `scripts/agents/preflight.sh` | 3398 passed, 16 skipped, 127 subtests |
| Existing outputs | `check_public_impact.py` above | 164 samples; maximum difference 0.0 |
| Residues and total-width denominator | `test_all_three_widths_and_branching_fractions_match_independent_reference`, `test_branching_fraction_adds_the_invisible_width_to_the_total` | passed |
| Thresholds and helicity suppression | `test_each_meson_closes_at_and_above_threshold`, `test_helicity_suppression_and_closed_channels` | passed |
| Scalar/array limits and invalid inputs | `test_caller_limits_scalar_array_shape_and_exact_equality`, `test_invalid_limits_are_rejected` | passed |
| NA62 inversion | `test_na62_aligned_current_bound_at_60_mev` | passed |
| Both exclusion endpoints | `test_hypercharge_exclusion_window_including_the_ev_endpoint` | passed |

The task header, status table, exit criteria and handoff agree. No change
to the plan, ADR-0003, or the simplified-model physics contract is needed.

## Handoff to Next Task

Task 16 is next. Preserve the visible-width denominator contract and the
caller-supplied limit policy in benchmark cards and the support matrix.
This simplified contact prediction excludes UV physical-pseudoscalar
interference; no new Rust kernel or experimental-limit table is needed.

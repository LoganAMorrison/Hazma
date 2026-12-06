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
- The model factory reuses the existing pole card and invisible cut; no new
  Rust numerical work is needed.

## Files Changed

- `hazma/axial_vector_mediator/_invisible.py`: public decay card.
- `hazma/axial_vector_mediator/_model.py`: `invisible_meson_decays` factory.
- `hazma/form_factors/axial/_poles.py`: line-shape guard scope in module docs.
- `hazma/axial_vector_mediator/__init__.py`: public export, retaining
  UV/domain APIs.
- `test/axial_vector_mediator/test_invisible.py`: independent references and edges.
- `docs/source/axial_vector_mediator.rst`, `CHANGELOG.md`: public contract.
- `../adrs/ADR-0003-proca-embedding-of-longitudinal-meson-poles.md`: guard scope.
- This task note and `README.md`: completion and next-task handoff.

## Verification before review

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

The task header, status table, exit criteria and handoff agree. The review
response below clarifies ADR-0003 without changing the leading-contact
numerical prediction.

## Review response: guard, limits and model reuse

Reviewed Task 13's source-domain contract and ADR-0003 against the pinned
research note `sec:ax-inv`, `eq:ax-inv` at commit `3d9c6c7`.
Contracting the external meson momentum into the Proca propagator removes
its transverse pole and gives `k_nu/M^2`. The on-shell Dirac identity then
gives `y_P = 2 m_chi g_A^chi c_P/M^2` and
`Gamma_inv = m_P beta_chi |y_P|^2/(8 pi)` at the supplied physical pole mass.
This is the leading contact prediction, without higher-order mixing or
external-state residue corrections.

**F1 decision:** retain the timelike rate guard and do not apply its q-point
value as an eligibility cut on this standalone on-shell width. ADR-0003's
`epsilon_P` measures the Schur correction dropped from the timelike source
denominator, containing `D^-1(s)`. At `q = m_P` it scales as
`1/Gamma_visible`, while the external-meson partial width contains neither
that denominator nor a mediator pole at `M = m_P`. The pinned on-shell
derivation supplies no separate numerical eligibility cap. ADR-0003, the
API notes and published docs now state this distinction explicitly; no
resummation, new cutoff, or altered timelike guard is introduced.

`test_timelike_mixing_guard_is_not_an_external_meson_width_cut` compares
`epsilon_pi = 32.29744021346726` with `3.229744021346727e-5` after widening
only the visible pion width by a factor of one million. Both give the same
leading invisible width, `3.6271691003953195e-6 MeV`, at `M = m_pi0`.
The existing `test_the_contact_has_no_mediator_pole` independently pins the
`M^-4` width at each meson mass. These are regression checks on the defined
leading observable, not certification of arbitrary parameters in a full
mixed-system calculation.

**F2:** scalar limits intentionally assert the same bound for all three
mesons. A caller with only a pi0 limit `L` passes `[L, 1.0, 1.0]`: `1.0` is
the documented non-excluding value for a species without a supplied bound.
The new single-meson regression checks this distinction; the NA62 gate tests
now use that vector. No experimental inputs were added.

**F3:** `AxialVectorMediator.invisible_meson_decays()` returns an immutable
snapshot using the instance's actual `_gamma_gamma.poles`, axial quark card
and `_invisible_cut()`. The factory regression checks object identity for
the non-default poles and current, exact dark parameters, exact equality to
the existing pole width calculation, and snapshot behavior after mutation.
There is no duplicate numerical implementation.

**F4:** no validation gap exists. `AxialMesonPoles.__post_init__` passes every
width through `_scalar`, which calls `_real_array` and rejects NaN and either
infinity before positivity checks. A direct construction check rejected all
nine combinations of the three widths with those nonfinite inputs. No
redundant validation or additional test was added.

**F6 provenance:** the Task 14 candidate
`f4e63161c69445f94ef2890c14846b955cf46ee2` and its squash merge
`ae58ef92ac555b74645e56a76158715b16902fb2` have the identical Git tree
`adcad6f0f3d4d4f24bca5d1ca1dc518f3d554555`.
`git diff --exit-code f4e63161 ae58ef92 --` exits zero. Thus the earlier
Task 15 verification receipt refers to the same source tree as the actual
PR parent; its literal candidate SHA remains a historical run record.
The response starts from Task 15 head
`c26c8bb2c1c26f223d6388a72a2c914279680b10`.

## Review response verification

With the existing test-probe environment active, from the repository root:

```text
pytest -q test/axial_vector_mediator/test_invisible.py \
  test/form_factors/axial/test_poles.py
99 passed in 1.53s

python projects/visible-axial-spectra/references/check_public_impact.py
existing_output_samples: 164
maximum_absolute_difference: 0.0
status: unchanged on the recorded grid
```

Final response checks also passed:

```text
black --check <the four changed Python files>: 4 files unchanged
isort --check-only <the four changed Python files>: exit 0
python scripts/agents/lint_delta.py --linter ruff --base HEAD <those files>
SUMMARY: 0 new (0 pre-existing at c26c8bb2c1c2)
markdownlint --dot <the four changed Markdown files>: exit 0
python scripts/agents/check_doc_citations.py --changed-vs origin/master
docs scanned: 3
in-repo citations checked: 0
external citations skipped: 0
out-of-range or ambiguous: NONE
```

The Python paths are `_model.py` and `_invisible.py` in
`hazma/axial_vector_mediator`, `hazma/form_factors/axial/_poles.py`, and
`test/axial_vector_mediator/test_invisible.py`. Markdown paths are
`CHANGELOG.md`, this note, its `README.md`, and ADR-0003. Repeated sorted
identifier, forward-phrase, cross-document and line-citation sweeps retain
the pre-review test counts as historical run records and confirm the new
factory, limit-vector convention and guard distinction in the live docs.
The note itself is included in those matches.

The orchestrator's final full-suite preflight passed on the frozen response:

```text
PASS black --check
PASS isort --check-only: 0 new (0 pre-existing at ae58ef92ac55)
PASS ruff check: 0 new, 9 fixed (0 pre-existing at ae58ef92ac55)
PASS cargo fmt --check
PASS cargo clippy
PASS cargo test
PASS pytest: 3401 passed, 16 skipped, 16 warnings, 127 subtests passed
  in 96.01s (0:01:36)
PASS import hazma: version 2.3.0
PASS markdownlint
PASS forbidden tokens
RESULT: PASS
```

The format/lint paths were `hazma/axial_vector_mediator`,
`hazma/form_factors/axial` and `test/axial_vector_mediator`; pytest ran the
full suite. Markdown paths were the four files listed above. The matching
final `check_public_impact.py` run again recorded 164 unchanged samples with
maximum absolute difference 0.0. Source and tests remained frozen across
the gate and receipt update. The version gate was skipped because this is
not the closing task. No Rust source changed, so no extension rebuild was
required for the response. Final independent reviews remain with the
orchestrator; the pre-review full-gate receipt remains historical.

## Handoff to Next Task

Task 16 is next. Preserve the visible-width denominator contract and the
caller-supplied limit policy in benchmark cards and the support matrix.
Use the model factory to share the pole card, and keep the on-shell contact
separate from timelike line-shape guard eligibility.
This simplified contact prediction excludes UV physical-pseudoscalar
interference; no new Rust kernel or experimental-limit table is needed.

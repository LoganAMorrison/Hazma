# Task 16: benchmarks, documentation and closing

**Status:** Complete.

## Exit criteria

- [x] Six packaged cards reconstruct intended currents and state units,
  reference lineage, physics approximations and provenance limitations.
- [x] The resonance comparison calculates named corrections on actual model
  partial widths and independently reproduces the like-for-like total/BR.
- [x] The public UV-matched secluded model calculates the pair rate and
  on-shell deposition; available line and cascade ingredients are tested.
- [x] Generate support documentation from declarations, with a stale-file check.
- [x] All doctests, full closing preflight and legacy audit pass.
- [x] Record project closure, minor version and canonical deferred-work handoff.

## Findings and decisions

The six JSON cards live under `hazma/axial_vector_mediator/benchmarks/`.
The public model returns tree widths in MeV; the verifier reports GeV and a
separate inclusive-QED/matched-pion-photon/pointlike-mediator-Dalitz budget.
No fitted ratio, imposed total, physics override or companion runtime import
is used. Invisible branching includes dark matter and all three neutrino
flavors. The combined PrimEx normalization is 7.802 eV quoted in the PrimEx-II
abstract; NA60 Eq. (3) supplies an omega-Dalitz kinematic analogue, adapted to
the mediator and electrons. The source assumptions and domains are explicit.
The external relic 0.119307 ± 0.000030 has an unresolved upstream receipt and
is not independently reproduced. Kinetic equilibrium is not applicable at
this narrow pole.

The hypercharge card now includes its closed muon/tau currents and charm
triangle, with signed neutrino charges checked against the UV constructor.
The secluded archived-input card includes the induced electromagnetic quark
current. The current UV constructor's slightly different constants are tested
with explicit tolerances; the exact pair rate is unaffected. Automatic pair
densities and their validity guard remain separate from exact rates.
The dedicated pair CMB budget stays no-prompt at 1.287792% of Planck;
normal photon spectra and generic `f_eff` include supported resolved decay
photons with `2B` weighting. The latter is about 1.90789e-5. The tutorial
and verifier calculate and label both conventions.

The tutorial covers packaged inputs, actual UV matching, rate/deposition,
conditional cascades and lines, and caller-supplied invisible-meson limits.
The generated matrix separates rates, continuum, lines, resolved radiation,
cascades and cascade radiation. Missing providers remain explicit.
Sphinx doctest exposed stale Rambo docstrings; the authorized corrections
only fix imports, the public class/method, and averaging the generated weights.
No phase-space algorithm or released numerical behavior changed.

## Plan and backlog impact

Task 10 is optional and deferred to the fitted-input-overlay follow-on.
The missing phi three-pion amplitude has its own canonical follow-up.
The retrospective cross-checks every open project-sourced follow-up,
including Dalitz e±, polarized radiative muon photons, signed radiative-muon
endpoints, soft neutrino rounding residue and an error-bounded cold thermal
window for negligible pair thresholds. Their existing scopes remain
open and do not become implied capabilities of the new model.

Pair muon photons retain the existing collinear approximation, whose
soft-photon error grows near the dimuon threshold. No runtime behavior is
changed by the new thermal-window backlog entry or approximation caveat.

The invisible-width guide states the small-kinetic-mixing assumption of the
leading external-pole estimate and the need for a dressed external-meson
treatment at large mixing. This is distinct from the timelike line-shape
guard and adds no arbitrary numerical cap or runtime change.

## Files changed

- Six benchmark JSON cards, verifier/example README and benchmark tests.
- `references/generate_support_matrix.py` and generated Sphinx matrix.
- `docs/source/axial_benchmarks.rst`, model page and Sphinx configuration.
- Rambo docstrings only, optional-overlay/phi follow-ups and backlog index.
- Project retrospective, working-memory/index/status and 2.4.0 changelog/version.

## Verification

Historical implementation-closing source: Task 15 commit
`1adef8ce8bb173b085b1d93afdece741d2b0aa2d`, including exact UV anomaly
checks, the final public-yield guards and supported pair resolved photons.
Its on-shell invisible-factory response, implementation, ADR/docs and task evidence
are preserved. The support-matrix generator emits exactly one final newline.

The following initial receipts precede the PR #142 response recorded below.
Commands use the dedicated rebuilt Python environment and its pinned test
requirements. Both package and core import paths were verified inside this
worktree before the checks; the installed-wheel smoke ran outside the checkout.

```text
scripts/agents/preflight.sh --closing
RESULT: PASS
pytest: 3412 passed, 16 skipped, 32 warnings, 127 subtests passed
cargo fmt / clippy / test: PASS
black / isort delta / ruff delta / import / version bump: PASS

python -m sphinx -E -b doctest docs/source <scratch-output>
49 tests; 0 failures in tests/setup/cleanup

python projects/visible-axial-spectra/references/check_public_impact.py
164 existing-output samples; maximum absolute difference 0.0

python projects/visible-axial-spectra/references/generate_support_matrix.py --check
Support matrix matches runtime declarations.
```

HTML documentation builds successfully; legacy warnings in other documentation
remain and are not suppressed. Production wheel and sdist inspection finds all
six JSON cards in both artifacts. The freshly installed production wheel
constructs every explicit model, checks its invisible-decay factory snapshot
and runs both correction and UV-matched pair budgets without test probes or
checkout imports. Separate black/isort/ruff
checks cover the example and generator, outside the default library/test paths.
The final closing run also checks every changed Markdown file.

| Numerical quantity | Measured result |
| --- | --- |
| Actual raw model total | 1.9128424764844616e-15 GeV |
| Corrected comparison total | 1.9129256949845802e-15 GeV |
| Corrected invisible branching | 0.9749965434805845 |
| Pointlike mediator Dalitz width | 1.4449329237461261e-24 GeV |
| UV-matched secluded pair rate | 4.3552308260023526e-26 cm³/s |
| UV-matched dedicated no-prompt p_ann | 4.1209355585414454e-30 cm³/s/GeV |
| Dedicated no-prompt Planck ratio | 0.012877923620442015 |
| Dedicated no-prompt pair f_eff | 1.89240741681838e-5 |
| Generic f_eff with supported prompt pair photons | 1.9078900681667963e-5 |

Tolerances and independent reference origins are next to the scientific
assertions. No released public value moves on the 164-sample audit grid.
The Rambo change is limited to reproducible documentation examples. The UV
charge-input caveat remains, and the guide explicitly states that an active
open unavailable source can refuse a whole rest-frame yield dictionary while
supported modeled per-channel rates remain callable.

## Exit criteria and canonical gate mapping

| Plan gate | Executable evidence |
| --- | --- |
| 1: traceful currents, input validation, scalar/array units | `test/form_factors/axial/test_sources.py`, `test_units.py` |
| 2: Ward/symmetry/Lorentz, phase-space normalization, thresholds | `test_three_pi.py`, `test_tensors.py`; Rust axial unit tests |
| 3: unchanged oracle surface, kernel identities, impact, performance | `test_oracle.py`; cargo tests; public-impact audit; performance receipt in `task-3-rust-port.md` |
| 4: Proca/Ward cancellation, Schur inverse, ABJ, residues, single cut | `test_poles.py` |
| 5: independent spinors, zero-width identity, sigma/v threshold and population conventions | `test_axial_vector_mediator.py`, explicit spinor oracle |
| 6: Michel multiplicities, e+/e±, flavor counts, mean energies, count bins | `test_axial_vector_mediator.py`; polarized-muon kernel tests |
| 7: density trace/positivity, boost limits, energy sums, cascade points | `test_cascades.py`, benchmark and observation-adapter tests |
| 8: Ward/soft limits, overlap bookkeeping, restricted resolved fractions | `test_radiation.py`; axial-radiation kernel tests |
| 9: lines/boxes, linear-energy tables and cascade efficiencies | `test_observation_adapters.py`, benchmark tests |
| 10: optional overlays | Deferred canonical follow-up; explicitly optional in PLAN |
| 11: matched pure-vector widths/rates, chiral thresholds and declared resonance currents | `test_axial_vector_mediator.py`, hadronic Rust tests and Task 11 note |
| 12: anomalies, single-doublet cancellation, secluded mixing, H1H2S bounds | `test_uv.py` and UV Rust tests |
| 13: per-guard tests, immutable flags and generated support matrix | `test_domains.py`; benchmark stale-matrix test |
| 14: secluded sigma v/Planck ratio, pair spinor and density checks | `test_mediator_pairs.py`, `test_pair_bindings.py`, benchmark public-API test |
| 15: NA62 coupling limit, exclusion endpoints and caller bounds | `test_invisible.py` |
| 16: corrected width/BR, shipped cards, doctests, version/changelog | `test_benchmark_cards.py`; Sphinx, packaging and closing-preflight receipts |

## PR #142 review response

Canonical references, independent archived loop inputs and Hazma regression
pins now have separate card fields. Report keys label no-prompt deposition
explicitly. Model outputs and regression values are unchanged. Tests pin
the rounded canonical pair rate separately from implementation regressions,
and check all hypercharge current/charm/dark inputs directly.

Doctests use scientific tolerances, derive source paths independently of the
working directory and retain the global Sphinx command as a separate closing
check. Focused verification passes 14 tests; global documentation passes 51
examples. Full review-response closing preflight passed with `3415 passed,
16 skipped, 32 warnings, 127 subtests passed`. Review receipts also cover
generator reproduction, installed
wheel/sdist data and the unchanged legacy numerical grid.

The guide explains common versus physical pion thresholds, true longitudinal
width zeros versus missing-source bits, omitted Dalitz products and polarized
muon decay in the mass hybrid. The grouped hadronic-kernel follow-up owns the
missing polarized pi0-gamma/RChT three-pion providers and related mass/bin
normalization work. Explicit exclusions and external relic provenance remain
in the retrospective. Live completion status follows repository version
conventions; historical receipts retain actual tree-equivalent parents.

## Stale-state sweep

The following is a folded disposition summary, not a verbatim grep transcript.
Raw receipts are retained with the orchestration validation artifacts.

| Check | Command / scope | Disposition |
| --- | --- | --- |
| Changed identifiers and source docs | `rg -n --hidden -e secluded_report -e domain_declarations -e benchmark projects/visible-axial-spectra docs/source examples/axial_vector_mediator test/axial_vector_mediator` | Current APIs and separate benchmark corrections agree |
| Forward-looking phrases | `rg -n -e 'Task [0-9]+ will' -e 'will be added' -e 'still pending' -e 'today: ?stub' -e currently -e 'In Progress' projects/visible-axial-spectra hazma/axial_vector_mediator` | Historical completed-task records retained; live status/handoff rewritten |
| Line citations | `python scripts/agents/check_doc_citations.py --changed-vs origin/master` | No out-of-range or ambiguous citations |
| Counts | Runtime declarations and wheel/sdist inventories | 22 ChPT + 23 RChT rows; six JSON cards in each artifact |
| Project-sourced backlog | `rg -l 'visible-axial-spectra' docs/followups/todo` | Eight open entries, all represented in retrospective §5 |
| Status/version | PLAN, working memory, project index, pyproject and changelog | Complete; hazma 2.4.0; optional Task 10 deferred |
| Numerical impact | Recorded legacy public-output grid | 164 unchanged samples, maximum absolute difference 0.0 |
| Exit criteria | Mapping above | Every required gate has executable evidence; optional overlay deferred |

These sweeps include the task note itself and were repeated after the final
prose updates; dispositions preserve historical evidence without treating it
as current work status.

## Handoff

The project is complete for hazma 2.4.0. Historical verification used parent
`1adef8ce8bb173b085b1d93afdece741d2b0aa2d`, whose tree equals squash
`ebfde024` (both `959b6a30e718dd261ca330173917f89235101941`). That historical
receipt does not require retaining an unmerged branch or publishing to PyPI.
The retrospective and canonical backlog own deferred work.

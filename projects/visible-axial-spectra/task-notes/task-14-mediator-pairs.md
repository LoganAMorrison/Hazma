# Task 14: Mediator pair channels

**Date:** 2026-12-06
**Project:** visible-axial-spectra
**Status:** Complete
**Plan References:** `../PLAN.md`, Task 14
**Related ADRs:** ADR-0002, ADR-0004, ADR-0005 (project-scoped)
**Depends On:** Tasks 5, 12, 13; Tasks 7 and 9 for inclusive cascades

## Objective and Exit Criteria

Implement exact simplified t/u chi chibar -> Z'Z' production and its
threshold density, connect existing cascades and deposition without
multiplicity/population duplication, and pass the secluded benchmark,
public-impact audit and full preflight.

## Inputs Reviewed

- PLAN Task 14, current task-note index, ADR-0002/0004/0005.
- Task 7/9 cascade and deposition contracts; Task 12 cards; Task 13 domains.
- `axial_rates`, `polarized_cascade`, `polarized_muon`, `vector_xs` kernels.
- Companion commit `3d9c6c7`, `version3/note_v3/sec_cascade.tex`, `eq:vv-threshold`.
- Same commit, `version3/integrated/dm_annihilation.py` and
  `version6/axial_secluded/{README.md,cmb.py,cmb_results.json}`.
- Engineering standard, repository environment/lessons/doc-consistency rules.

## Findings

- Independent Dirac traces give 3.730933723131502e-15 MeV⁻² for m=100 MeV,
  M=75 MeV, gV=0, gA=0.00760666. Conversion with the source's
  hbar*c=0.1973269804 GeV fm gives 4.355230826002354e-26 cm³/s.
- Pure-vector and pure-axial threshold production is transverse. Mixed
  gV=0.3, gA=-0.7 at M/m=0.75 gives Fzero=0.22462344466273756.
- The note's finite-speed examples use Møller speed (twice each incoming
  particle's speed). Its v << r condition, r=M²/m², also needs v² << 1-r
  near equal masses. The chosen guard is v <= 0.01 min(r,sqrt(1-r)).
- A 70-point independent trace scan at that guard, M/m from 0.001 to
  0.9999 and seven vector/axial ratios including both pure limits, found
  maximum absolute Fzero error 1.82928e-4. This is empirical coverage,
  not a universal bound. Without the equal-mass condition, beta/r=0.01
  gives Fzero=0.00992148 at M/m=0.99 for a pure axial current.
- Gauge cards carry no scalar spectrum or signed pole residues. A named
  scalar completion needs masses, widths and signed y_chi*hVV products,
  coherently added as -C(s) bar(v)u epsilon1*.epsilon2*. CP-even scalar
  exchange vanishes at initial threshold; no scalar amplitude is inferred.
- The secluded card has a tiny direct pi0 g contribution at nonzero CMB
  speed. Its missing continuum prevented the full adapter from evaluating.
  Reusing the neutral-pion box resolves this without dropping that channel.

## Decisions and Implementation Notes

- Rust `MediatorPair` validates masses/couplings and computes sigma v_Møller
  in MeV⁻² per annihilating pair. It includes identical bosons 1/2!, no
  population factor and no cascade multiplicity. The finite-energy result
  sums explicit spinors with coherent t/u terms, integrated by existing
  QUADPACK at epsrel=1e-9; nonconvergence raises rather than returning a rate.
- Threshold is analytic; density is undefined for M>=m or zero couplings.
  Weak-coupling normalization, factored threshold differences and spacelike
  propagator denominators avoid the tested cancellation/zero-rate defects.
- Bindings take `dark=(m,gV,gA,M)`: `mediator_pair_sigma_v` accepts flat
  batches, `mediator_pair_threshold_helicities` returns `(Fplus,Fzero,Fminus)`
  or None. No width enters on-shell t/u production.
- Public `mediator_pair_density(e_cm=None)` returns the 3x3 marginal with the
  empirical guard. Pair yields/counts/f_eff use it when density is omitted;
  explicit conditional densities retain their prior kinematic use.
- The `v v` rate enters totals, cross sections, branching fractions and the
  real 2M thermal threshold. No VV mediator width is added. It has no meson
  mixing contact. Rates remain available when the spin approximation fails;
  model-produced spectra/limits raise instead of fabricating a zero.
- Inclusive pair continua use 2 sum B_decay K_decay; TheoryAnn applies the
  production branching fraction once. They have no primary lines or pair
  prompt radiation. Explicit pair resolved-photon requests raise.
- Direct pi0 g now has the existing pi0 -> gamma gamma box at exact recoil
  energy, separate from its primary line. Dalitz e± remain omitted as for
  three pions. The vector-current correction to this modeled channel has
  no pi0 gamma gamma prompt emission by C; no unrelated axial amplitude is
  claimed. Polarized pi0 g mediator cascades remain unsupported.
- A real 2M threshold can extend a thermal window beyond an active hadronic
  ceiling. Such averages correctly raise. A fully supported leptonic/pair
  model still reaches the cold limit; no threshold is hidden to force it.

## Numerical Impact

The released-output audit covers 164 samples: 32 photon/positron/neutrino
energies from 0.6 to 49 MeV and vector widths at 300, 450, 600 and 1000 MeV.
Every sample remains bit-identical, maximum absolute difference 0.0.

New public values from the secluded `UVModelCard` (100/75 MeV):

| Quantity | Value |
| --- | --- |
| sigma v(v v), MeV⁻² | 3.7309337231314995e-15 |
| sigma v(v v), cm³/s | 4.3552308260023526e-26 |
| BR(e e) | 1.982686736838471e-5 |
| Conditional electron efficiency | 0.954466170402669 |
| Pair efficiency | 1.89240741681838e-5 |
| Ordinary full f_eff | 1.892351589220954e-5 |
| Pair p_ann, cm³/s/MeV | 4.120935558541445e-33 |
| Fraction of 3.2e-31 Planck bound | 0.012877923620442015 |
| Full cmb_limit at that bound, cm³/s | 3.382035366184125e-24 |

The full adapter's generic epsrel=1e-3 quadrature differs from the dedicated
pair fold by 2.95e-5 relative. The dedicated fold splits at table nodes and
box edges and is pinned to 5e-8 absolute conditional efficiency; the generic
adapter is checked at 3e-3 relative, covering its epsrel=1e-3 integration.
The direct pi0 g rate is retained
(2.2444857938082224e-40 MeV⁻² at CMB q=200.000000002209 MeV).
The symmetric-Dirac factor 1/(2m) occurs once. The on-shell result is
1.287792%, meeting the plan's rounded about-1.288% gate. The research
ratio 0.012861936 includes an additional conservative off-shell VVee bound
3.92456e-34 cm³/s, and slightly different visible-input constants. Scaling
that entire research number by the table-interpolation ratio is not an
exact on-shell target. No unimplemented off-shell bound is added here.

Existing axial-model behavior intentionally changes: open pairs now supply
rates instead of an unavailable-channel error; direct pi0 g photons/counts
now return a box plus the separate line instead of an unavailable-yield
error. The corresponding rates and primary line are unchanged.

## Files Changed

- `rust/src/kernels/axial_pairs.rs`, registry and `testdata/axial_pairs.csv`.
- Pair bindings and parent registration in `rust/src/axial_vector_mediator/`.
- `axial_domains.rs`, `axial_yields.rs`: support flags and neutral-pion reuse.
- Python axial model/domain declarations; focused binding/model/domain tests.
- Sphinx axial guide, changelog, ADR-0004, task note and working-memory index;
  existing Dalitz follow-up/index now include the direct pi0 g omission.

## Verification

Final verification uses the Task 13 review candidate
`8b13d71209d174077a8341c00d4f466f2aba65b3`, including exact-rational anomaly
checks and the reviewed public yield guards. The verified Task 14 patch
applied three-way without conflicts. `_require_channel_yield`,
`_yield_vanishes`, `_open_final_states`, `_guarded_spectrum`, `spectrum_funcs`
and `positron_spectrum_funcs` are unchanged from that base. Both low-level
yield paths retain their predicate before Task 14 handling; the public
callables retain the `e_gams` keyword and array shapes.

All missing-eta/phi, modeled-zero and closed/inactive-source regressions
remain intact. The seven public-path cases that asserted `v v` was absent
and unmodeled necessarily changed: the rate is now available, unrelated
per-channel callables and primary-line queries stay usable, and requests
for unavailable pair densities or prompt radiation still raise. This
preserves their guard coverage without reintroducing an obsolete channel
restriction. No optional feature changes were added. Upstream UV code,
Cargo dependencies, domain documentation and Task 12/13 evidence are preserved.

- Independent trace fixtures and the 70-point density scan are historical
  isolated-kernel evidence, pinned to companion commit 3d9c6c7.
- `python -m pip install -e . --config-settings build-args="--features test-probes"`:
  passed in a fresh dedicated environment. Both `hazma` and `hazma._core`
  import from the tested Task 14 worktree; the extension is `_core.abi3.so`.
- `python -m pytest -n 0 test/axial_vector_mediator -q`:
  `424 passed, 9 warnings in 19.99s`, including all latest Task 13 public-path
  regressions, pair benchmark and refined exact-anomaly tests.
- `python -m pytest -n 0 test/axial_vector_mediator/test_domains.py`
  with `-k public_yields_do_not_add_unmodeled_pair_condition -q`:
  `7 passed, 243 deselected in 4.51s`.
- `python projects/visible-axial-spectra/references/check_public_impact.py`:
  164 released-output samples remain bit-identical; maximum absolute
  difference 0.0.
- Integration probes call the positive public `v v` spectrum functions
  with `e_gams` and `e_cm` keywords and a 2x2 energy array. Results preserve
  shape and match the conditional pair yield. The guard suite retains
  closed/below-threshold/inactive zeros without mistaking open modeled pairs
  for missing sources. The secluded public `f_eff` is 1.892351589220954e-5;
  the dedicated pair fold
  is 1.89240741681838e-5. The benchmark rate and Planck fraction retain the
  values tabulated above under the updated guard.
- The full gate below returned RESULT: PASS. Black, isort, Ruff, all three
  cargo gates, import, Markdown and forbidden-token checks passed.
  `3341 passed, 16 skipped, 12 warnings, 127 subtests passed in 96.05s (0:01:36)`.
  Version-bump checking was skipped because this is not project closeout.

```sh
task_md="CHANGELOG.md docs/followups/README.md"
task_md+=" docs/followups/todo/axial-mediator-pi0-dalitz-positrons.md"
task_md+=" projects/visible-axial-spectra/adrs/ADR-0004-one-hadronic-theory-and-declared-channel-coverage.md"
task_md+=" projects/visible-axial-spectra/task-notes/README.md"
task_md+=" projects/visible-axial-spectra/task-notes/task-14-mediator-pairs.md"
PYTEST_XDIST_AUTO_NUM_WORKERS=4 scripts/agents/preflight.sh \
  --paths "hazma/axial_vector_mediator test/axial_vector_mediator" \
  --md "$task_md"
```

- After refreshing these verification counts, `markdownlint --dot` on the
  Task 14 note and working-memory README and `git diff --check` passed.
  No source changed after the full gate. Task 14 remains Complete; the
  project remains In Progress, with the live handoff directed to Tasks 15/16.
  Original closed-task evidence in Task 5/7/9 notes remains historical.

## Stale-state Sweep

### Pre-fix occurrences

The sweep for `totals also raise while`, `density waits`, `Task 14 supplies`,
`Until Task 14`, `Task 14 can route`, `Task 14 should pass`,
`Task 14 replaces`, `Task 14 must update`, `Task 14 can build` and
`unavailable mediator-pair` covered projects, docs,
hazma, test, hidden skill directories, README and CHANGELOG. Live occurrences
were in the guide, changelog, ADR-0004 and working-memory README.

### Post-fix occurrences

The same sweep leaves only Task 5/7/9 notes describing their completed
historical runs and handoffs. Those records are preserved. Live instructions
and API documentation now point to the implemented pair interface.

## Plan Impact and Handoff

ADR-0004 now distinguishes single-mediator mixing checks from t/u production
and records the implemented rate. The plan's rounded benchmark is unchanged.
No scalar completion, pair prompt radiation or polarized pi0 g cascade is
claimed. Task 15 can proceed with its existing pole inputs; Task 16 should
retain these support limits in its generated matrix and benchmark cards.

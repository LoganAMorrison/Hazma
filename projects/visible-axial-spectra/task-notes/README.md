# Visible axial spectra working memory

**Status:** Complete on the local closing candidate; review/merge and
publication remain separate.
**Project:** visible-axial-spectra
**Date:** 2026-12-06

## Tasks

| # | Task | Depends on | Status | Task note |
| --- | --- | --- | --- | --- |
| 1 | Current and unit contracts | — | Complete | `task-1-contracts.md` |
| 2 | Axial tensors and LO three pion amplitudes | 1 | Complete | `task-2-lo-three-pion.md` |
| 3 | Rust port of the Task 1-2 numerics | 1, 2 | Complete | `task-3-rust-port.md` |
| 4 | Coherent longitudinal poles | 3 | Complete | `task-4-coherent-longitudinal-poles.md` |
| 5 | Rates and mediator model | 3, 4 | Complete | `task-5-rates-and-mediator-model.md` |
| 6 | Rest frame yields | 5 | Complete | `task-6-rest-frame-yields.md` |
| 7 | Polarized cascades | 6; 14 for model-generated pair densities | Complete | `task-7-polarized-cascades.md` |
| 8 | Resolved photons | 6; 7 for polarized boosts | Complete | `task-8-resolved-photons.md` |
| 9 | Observation adapters | 6, 7; standalone `_f_eff_helper` PR | Complete | `task-9-observation-adapters.md` |
| 10 | Fitted input overlays (optional) | 5; 6-9 for derived yields | Deferred | `docs/followups/todo/axial-mediator-fitted-input-overlays.md` |
| 11 | Remaining hadronic channels | 5 | Complete | `task-11-remaining-hadronic-channels.md` |
| 12 | UV model cards | 3, 11 for model handoff | Complete | `task-12-uv-model-cards.md` |
| 13 | Validity and domain guards | 5, 11 | Complete | `task-13-validity-and-domain-guards.md` |
| 14 | Mediator pair channels | 5, 12, 13 | Complete | `task-14-mediator-pairs.md` |
| 15 | Invisible meson decays | 4, 5 | Complete | `task-15-invisible-meson-decays.md` |
| 16 | Benchmarks, documentation and closing | 6-9, 11-15 | Complete (local candidate) | `task-16-benchmark-cards.md` |

## Findings and decisions

- [ADR-0001](../adrs/ADR-0001-current-and-tensor-contracts.md) defines the
  normalization, units and source-longitudinal versus helicity distinction.
- [ADR-0002](../adrs/ADR-0002-rust-kernels-and-numpy-oracle.md) fixes the Rust
  kernels in `hazma._core.axial` as the compute path and keeps the NumPy
  implementation as the test oracle.
- [ADR-0003](../adrs/ADR-0003-proca-embedding-of-longitudinal-meson-poles.md)
  records the Proca embedding of the longitudinal meson poles (Task 4).
- Exact isospin LO three-pion coverage is distinct from a fitted physical
  charged/neutral mass prescription or a general singlet source.
- Scope extended on 2026-10-17 with Tasks 10-15 and gates for Tasks 3-9.
  Reference values and their note labels are in
  [`scope-and-acceptance.md`](../references/scope-and-acceptance.md). The
  version bump stays `minor`.
- Restructured on 2026-10-17: compute moves to Rust kernels behind `hazma._core`
  with Python as the public surface (`PLAN.md` Implementation layering). The new
  Task 3 ports the Task 1-2 numerics and keeps the NumPy code as the test
  oracle; former Tasks 3-15 are now Tasks 4-16.
- `rust/src/kernels/axial_yields.rs` is a module the plan's layering table
  did not name. It folds the three-pion parents and the muon-pair and
  three-pion decays into yields, while `polarized_muon` was the named module.
  The neutrino paths of `polarized_muon` are closed forms, and the adaptive
  quadrature stays as the test oracle and integrates the endpoint layer,
  where the closed forms' terms cancel.
- Task 7 adds `rust/src/kernels/polarized_cascade.rs`, whose `Cascade` and
  `Yields` impl fold polarized parents into spectra. The pair yield takes its
  branching fractions from `partial_widths`, so it inherits ADR-0004's
  refusal while an unmodeled final state is open.
- Task 8 adds `rust/src/kernels/axial_radiation.rs`: exact LO `pi pi pi0`
  photons (eikonal for both densities) and Altarelli-Parisi `e e` and `mu mu`
  photons, each state taking one path. Its reference fractions need the
  physical pion masses, while the model keeps its common π⁰ mass.
- Task 9 adds `rust/src/kernels/deposition.rs` and the observation adapters
  (CMB `f_eff`, gamma-ray limits and the spectra hook) on
  `AxialVectorMediator`. The `_spectrum_funcs` photons now include prompt
  radiation. Task 11 adds hadronic rates and primary radiative lines.
  Open channels need their own normalized continuum and cascade kernels
  before those observation paths can use them.

- Task 12 matches gauge-basis charges onto the low-energy model. Gauge
  anomaly cancellation and the minimal H1H2S mass relation are independent
  checks. The secluded card freezes the real photon loop at the mediator
  pole below dimuon threshold.
- Task 13 declares source thresholds, inclusive caps, quality and distinct
  yield stages in `axial_domains::DOMAINS`. `domain_flags` uses sqrt(s) for
  annihilation and the on-shell mediator mass for decays. Missing source
  contributions and unavailable yield kernels remain explicit hard errors.

- Task 14 adds exact simplified t/u pair rates and the guarded production
  density, with an on-shell secluded CMB contribution of 1.287792% of Planck.
  The direct `pi0 g` continuum reuses the neutral-pion box, retaining its
  primary line and the existing Dalitz omission. Normal pair photon spectra
  include supported prompt decay radiation; named-completion scalar exchange
  remains unavailable. The dedicated pair CMB fold stays no-prompt.

## Numerical impact so far

The first cluster adds public primitives, Task 5 adds the
`AxialVectorMediator` model, Task 6 adds its public yields, Task 7 adds its
polarized cascades, Task 8 adds its resolved photons, and Task 9 adds its
observation adapters; none of them changes an existing function. The recorded
existing-output grid contains 164 values and is bit-identical after
integration, including after the Task 3 Rust port and after Tasks 5, 6, 7, 8,
9, 11, 12, 13, 14, 15 and 16 (`check_public_impact.py`: maximum absolute
difference 0.0).
Reproduce
it with
`.venv/bin/python
projects/visible-axial-spectra/references/check_public_impact.py`.

## Verification

After Task 5 the model suite `test/axial_vector_mediator` passed 40 tests
and the `axial_rates` Rust unit tests passed 9. Path-scoped preflight passed
with 2,920 tests, 16 skips and 127 subtests. Exact commands and literal
summaries are in the completed task notes. The literal gate output for Tasks
1-2 is `projects/visible-axial-spectra/task-notes/preflight.txt`, for Task 4
it is `projects/visible-axial-spectra/task-notes/preflight-task-4.txt`, and
for Task 5 it is
`projects/visible-axial-spectra/task-notes/preflight-task-5.txt`.

After Task 6 the path-scoped preflight on the final tree passed with `2932
passed, 16 skipped, 20 warnings, 127 subtests passed`. The model suite
`test/axial_vector_mediator` has 52 tests, and `polarized_muon` and
`axial_yields` carry 25 Rust unit tests. The literal commands and the timings
(neutrino yields 2.36 s to 0.22 s over 40 energies, neutrino counts 24.6 s to
2.5 s over 300 bins at 500 MeV) are in `task-6-rest-frame-yields.md`.

After Task 7 the path-scoped preflight passed with `2957 passed, 16 skipped,
127 subtests passed`. The cascade suite
`test/axial_vector_mediator/test_cascades.py` has 24 tests, and
`polarized_cascade` and `axial_yields` carry 25 Rust unit
tests. The literal commands are in `task-7-polarized-cascades.md` and the
gate output is `projects/visible-axial-spectra/task-notes/preflight-task-7.txt`.

After Task 8 the path-scoped preflight passed with `2978 passed, 16 skipped,
127 subtests passed`. The radiation suite
`test/axial_vector_mediator/test_radiation.py` has 21 tests, and
`axial_radiation` carries 17 Rust unit tests. The literal commands are in
`task-8-resolved-photons.md`.

After Task 9 the path-scoped preflight passed with `3026 passed, 16 skipped,
127 subtests passed`. The adapter suite
`test/axial_vector_mediator/test_observation_adapters.py` has 11 tests, and
the `deposition` and `box_edges` Rust unit tests number 5. The literal
commands are in `task-9-observation-adapters.md`.

Task 12's full preflight after review fixes passed with `3070 passed, 16
skipped, 4 warnings, 127 subtests passed`. The rebuilt extension passed all 28
focused UV tests. The commands and numerical results are in `task-12-uv-model-
cards.md`.

Task 13's full preflight on the integrated Task 12 head passed with
`3320 passed, 16 skipped, 12 warnings, 127 subtests passed`. The combined
axial, UV-card and domain suite passed 403 focused tests. The commands and
invariant-mass, threshold and support contracts are recorded in
`task-13-validity-and-domain-guards.md`.

Task 14's full preflight on the reviewed Task 13 public-yield-guard base passed
with `3341 passed, 16 skipped, 12 warnings, 127 subtests passed in 96.05s (0:01:36)`.
The focused axial suite passed 424 tests; the 164-sample released-output
audit was bit-identical. Exact commands, benchmark values and remaining
support limits are in `task-14-mediator-pairs.md`.

PR #140 round 1 adds supported boosted prompt decay photons to normal pair
spectra/limits while preserving the dedicated no-prompt CMB comparison.
The generic secluded `f_eff` is about 1.90789e-5. The response-focused suite
passed 433 tests. The final response gate passed with `3350 passed, 16 skipped,
16 warnings, 127 subtests passed in 95.79s (0:01:35)`, with unchanged source
hashes across the run. The full-gate count above records the earlier
implementation head; the 164-sample released-output audit stays bit-identical.

Task 15's full preflight on the Task 14 base passed with
`3398 passed, 16 skipped, 19 warnings, 127 subtests passed in 47.37s`.
Its 48 focused tests reproduce the NA62 bound and both exclusion endpoints;
the 164-output legacy audit remains bit-identical. See
`task-15-invisible-meson-decays.md` for the public width and limit contracts.

Task 15's review response adds the exact model-card factory, documents the
standalone on-shell contact's guard scope, and tests single-meson limits.
Its final full-suite gate on frozen source passed with
`3401 passed, 16 skipped, 16 warnings, 127 subtests passed in 96.01s (0:01:36)`.
The focused invisible-decay and pole suites passed 99 tests, and the matching
final 164-output legacy audit remained bit-identical. The earlier Task 15
receipt above records the pre-review implementation.

## Open questions

Later tasks must reconcile external photon source prescriptions and identify
missing singlet input directions. These do not block LO isovector currents.

Over 704 bins of 0.1 MeV just above the three-pion threshold, the `pi pi pi0`
e⁺ counts sum to `1 − 5.4e-8`, while 353 bins of 0.2 MeV sum to one within
1e-12. The cause is not understood, so later tasks should check fine-grid bin
sums at threshold.

## Preserved upstream implementation context

Task 12 anomaly checks now use exact rational sums; generic rounded decimal
identities can leave a residual and strict mode rejects those supplied
values. Named cards preserve their analytic charge basis. Do not introduce
a tolerance into zero certification.

Task 15 exposes `InvisibleMesonDecays` using the maintained
longitudinal residues for invisible pi0, eta and eta-prime widths and branching
fractions. Limits remain caller inputs, and supplied pole widths are visible
widths. Read `task-15-invisible-meson-decays.md` for the NA62 inversion and
exclusion-window gates. Physical-pseudoscalar interference in a UV completion
is outside this simplified contact prediction.
`model.invisible_meson_decays()` reuses that instance's poles and couplings.
The standalone leading on-shell width has no timelike meson propagator;
ADR-0003 explains why the q-point mixing guard remains a line-shape guard.
For a single pi0 limit `L`, use `[L, 1.0, 1.0]` to leave eta and eta-prime
unconstrained.

Task 14 is complete. The `v v` declaration has rate support and the actual
`2 mv` threshold. Its exact t/u rate and guarded model-produced density feed
the pair spectra and `mediator_pair_f_eff` fold. Explicit conditional densities
remain supported. Read `task-14-mediator-pairs.md` for the production-density
guard and the completed `UVModelCard.secluded_lmu_ltau` benchmark; Task 12's
note records the other card inputs.

Task 16 generates its support matrix from `domain_declarations`, keeping
rates, primary lines, continuum, resolved photons and cascades separate.
The table's pair-continuum capability also requires the documented density
guard and supported mediator decays. Preserve the explicit omissions:
named-completion scalar exchange, neutral-pion Dalitz e± and polarized
`pi0 g` mediator cascades. Pair real-emission photons retain the existing
collinear approximation without virtual/recoil corrections. The on-shell pair CMB
benchmark does not include the research note's off-shell `VVee` bound.
Task 10 is optional and is deferred to the fitted-input-overlay follow-up.

The public contract of the cascades is the "Polarized cascades" section of
`docs/source/axial_vector_mediator.rst`. A new channel needs an `Analyzer`
(or, for a multibody decay, energy and alignment densities) and a `Decay` arm
in `polarized_cascade::Cascade`, and an applicable
`AxialVectorMediator._radiation` implementation. Binned three-pion photons
are slow because radiative charged-pion photons are integrated over each
bin inside the fold:
about 20 ms per bin for 500 bins of 1.8 MeV and about 150 ms per bin for wide
bins, with timings that vary with machine load. The model's threshold density
is `numpy.diag([F₊, F₀, F₋])`; explicit conditional densities remain supported.

Earlier handoffs still apply. `polarized_muon.rs` takes the effective
polarization `P`: the μ⁻ helicity, which is minus the μ⁺ helicity, pinned by
`spinor_oracle.fermion_polarization`. Two follow-ups sit under
`docs/followups/todo/`: `axial-mediator-pi0-dalitz-positrons.md` and
`axial-mediator-polarized-radiative-muon-photons.md`. The mediator-pair
declaration in `axial_domains::DOMAINS` has rate support;
`list_annihilation_final_states` includes `v v`. The
`hazma._core.axial_vector_mediator` submodule is exempt from the parity
corpus through
`test/parity/cases.py::_CORE_NEW_PHYSICS_MODULES`. Task 15 uses
`AxialMesonPoles.invisible_widths` as its residue input; see "Handoff to Next
Task" in `task-4-coherent-longitudinal-poles.md`. Neutral poles require the
axial embedding and cannot use a spin-zero mediator Breit-Wigner replacement.

Task 16's full closing preflight on the locally integrated candidate passed
with `3412 passed, 16 skipped, 32 warnings, 127 subtests passed`. Global Sphinx
doctest passes all 49 examples. The six-card wheel/sdist and installed-wheel
checks pass; the runtime support matrix is reproducible. Detailed numerical
budgets and gate mapping are in `task-16-benchmark-cards.md`.

## Handoff after local closure

The Task 16 closing candidate integrates local Tasks 12–15 and passes the
closing verification recorded in `task-16-benchmark-cards.md`. The complete
status describes this candidate, not master merge or release publication.
Read `../learnings/project-retrospective.md` for the durable implementation
contracts and all seven project-sourced open follow-ups. Task 10 is deferred;
no required implementation task remains. The orchestrator owns final
acceptance, commits, review, merge and any separately authorized publication.

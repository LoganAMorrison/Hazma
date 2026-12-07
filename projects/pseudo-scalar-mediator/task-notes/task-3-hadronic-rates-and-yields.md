# Task 3: Hadronic rates and yields

**Date:** 2026-12-06
**Project:** pseudo-scalar-mediator
**Status:** Complete
**Branch:** `codex/pseudo-scalar-mediator/three-pion-rates`
**Plan references:** Task 3 in [PLAN.md](../PLAN.md)
**Depends on:** Tasks 1 and 2; the basis and signs in
[ADR-0001](../adrs/ADR-0001-coherent-neutral-source.md)
**Technical reference:** [Three-pion cuts](../references/three-pion-cuts.md)

## Objective and scope

Implement the SU(2) O(p²) isovector source's charged and neutral three-pion
cuts, exclusive per-pair rates and conditional stable-particle yields.
External pions share the neutral-pion mass by default. The domain extends
through 600 MeV; it is a restricted tree-level model, without a precision
error bound or a claim of inclusive hadronic coverage.

The neutral integration retains the implementation from Task 2 commit
`86b09192dae34e96ffeb9e785abdc72715a375eb`. It retains that source's
shared `_rates._beta` and `_rates._real` helpers and the full inherited
regression suite, including the one-ULP dark-threshold check.
The integrated verification is recorded below.

## Files and decisions

- `_three_pion.py`: `ThreePionCuts`, dimensionless bare source columns,
  integrated vertices, full Gram matrices, pointwise conditional
  marginals, labeled quadratures and stable decay folds.
- `_neutral.py`: both three-pion cuts enter the same inverse as photons
  and dark pairs, once each. Stable amplitude projections supply
  `three_pion_amplitude` and both `three_pion_rates`.
- `test_three_pion.py`: independent phase-space pins, first and second
  energy moments, labels, normalization, limits and stable folds.
- `test_three_pion_neutral.py`: independent four-cut inversion,
  exclusive rates, optical identity, phases and production conditioning.
- `test_neutral.py`: the energy ceiling changes from 400 to 600 MeV;
  a three-pion threshold opens continuously instead of being rejected.
  The remaining Task 2 regressions retain their existing assertions.

The sigma-coordinate bare columns are `V_f*(-epsilon,1)`, without a
pion propagator. The charged vertex is `(x-m²)/F²` and the neutral
vertex is `q²/F²`. With `I_f=integral dPhi3 V_f²/S_f`, each matrix is
`B_f=I_f*outer((-epsilon,1),(-epsilon,1))/2`. The neutral identity factor
is `S_f=3!=6`, applied once to the cut and never to the decay multiplicity.

Both photon and three-pion projections are evaluated at amplitude level.
Their analytic numerators retain the direct/pion interference and the
imaginary shared-cut terms. The derivation and rate normalization are in
the technical reference. No separate hadronic total width is added.

Every labeled pion marginal integrates to one. The charged labels carry
charges `(1,-1,0)` and the neutral channel has three separate neutral
labels. Their means sum to the parent energy. Kinetic-energy variables
and a cosine quadrature map keep the cuts and marginal weights stable
at the nearest representable open threshold.

## Yield support and approximation

The existing compiled axial decay fold at zero transverse fraction has
the same scalar conditional distributions. It supplies photon, positron,
charge-summed electron/positron and flavor-resolved neutrino yields,
including polarized Born V-A pion/muon leptonic cascades. The per-event
fold counts all three pions and applies no channel rate or branching
fraction.

Pions decay at their production Lorentz factor using physical decay
masses. Consequently the daughter energy changes by
`gamma*(m_physical-m_common)` per pion. This is the existing axial
approximation and remains relevant to leptonic or deposition uses.
Neutral-pion Dalitz decay and prompt production radiation are excluded.
No neutral-decay positron or deposition acceptance card requires Dalitz
support here. Closed event yields are zero; closed conditional queries
raise because no normalized conditional distribution exists.

Omitted source directions, higher multiplicities, radiative production,
rescattering, dispersive corrections and finite-mixing external-pion
LSZ/mass corrections remain outside this provider. Exclusive rates and
yields must not be presented as a complete inclusive prediction.

## Numerical evidence

The independent card uses `m=134.9768 MeV`, `F=92.2 MeV` and
`epsilon=0.01`. Adaptive two-invariant Dalitz integration pins both cuts
and every pion's first and second energy moments at threshold plus
0.01 MeV, 420, 450, 500 and 600 MeV. The maximum relative cut-pin
discrepancy is `1.65e-11`, below the `2e-10` relative tolerance with no
absolute zero floor. A separate general-purpose `ThreeBody` integration
uses `3e-8` near threshold because its scaled bounds lose relative digits.

At 450 MeV the charged and neutral integrals are respectively
`37.39488105744086` and `55.56253802117233 MeV²`; at 600 MeV they are
`2090.3608447669694` and `2878.773154432731 MeV²`. The massless analytic
limit independently checks the neutral identity factor. Ward identities,
exponential/sigma coordinate agreement and canonical basis covariance
check the source signs independently of an integrated rate fit.

The matched inverse passes a direct dense solve with independently
integrated cuts, the complete photon/dark/three-pion optical sum, a lifted
photon interference zero, and a tiny-mass canonical inversion that tests
the cancellation-safe hadronic projection. A production-weighted Dalitz
fold checks neutral-photon conditioning and all three decay multiplicities.

For the original Task 2 card, 1,087 energies across its former support,
both pole windows and the interference zero retain bit-identical inverse,
source response, photon amplitude and photon rate. Including the
one-ULP threshold-resonance card, all 8,720 compared scalar entries are
identical to the stated Task 2 source. The threshold dark cut remains
`2.3518861705015812e-8 MeV²`, and its photon rate remains
`21.903609084219706 MeV^-2` within the independently pinned tolerance.

The new cuts change the new private photon calculation when the matched
three-pion channels open. All 164 samples in the axial project's original
public-output baseline remain bit-identical. That grid does not cover
the shared charged-pion photon boundary correction described below.

### Charged-pion physical rest-energy boundary

The shared `ThreePionParents::charged_decay_energy` conversion evaluates
`(m+u)*(m_pi_charged/m)` for nonnegative production kinetic energy `u`.
At very small `u`, floating-point multiplication can put the physical
decay energy one ULP below `m_pi_charged`, causing the radiative photon
kernel to reject that pion. The conversion retains its existing formula
and clamps its result to at least the physical rest mass. Every
above-rest converted value is preserved exactly.

At `q=nextafter(3*m_pi0,+inf)` and photon energy 10 MeV, the scalar
charged-channel yield changes from `0.0017261786042650786` to
`0.0026254418529715715 MeV^-1`. The independent rest limit is
`2*dnde_photon_charged_pion(10,m_pi_charged)`
`=0.0026254418529715736 MeV^-1`. The new Python regression fails on
the preceding implementation and passes after the rebuilt extension.
A Rust test checks the same limit for transverse, mixed and longitudinal
parent weights. An additional 450 MeV photon test directly folds both
labeled charged-pion marginals with the physical pion kernel, independently
of the shared adaptive parent's analytic marginal primitives.

The shared correction changes released axial photon predictions near
the common-mass opening. Public `AxialVectorMediator` observations use
`mx=150 MeV`, `mv=500 MeV`, fixed width 1 MeV, isovector quark couplings
`(0.001,-0.001,0)`, zero elementary lepton/vector-quark/charm couplings
and `theory="chpt"`. At the second representable increment above
`3*m_pi0`, the charged-channel `rest_frame_yields` at 10 MeV changes:

| Dark couplings | Before [MeV^-1] | After [MeV^-1] |
| --- | --- | --- |
| `gvxx=1, gaxx=0` | 0.0021521502578524987 | 0.0026254418529715736 |
| `gvxx=0, gaxx=1` | 0.002284663178559144 | 0.0026254418529715706 |

The vector-dark example increases by 22.0%. The first representable
increment has an omitted charged channel in the existing public rate
path both before and after this correction; the private scalar fold
provides the independent adjacent-threshold test.

The public comparison covers ten production energies from the adjacent
opening through 600 MeV, photon/lepton/neutrino energies
`[1,10,30,70,100] MeV` and bin edges `[1,5,15,40,80,150,300] MeV`.
It checks `rest_frame_yields`, `rest_frame_counts` and the charged
`spectrum_funcs` photon observation. Forty of 507 public photon samples
change, all close to the opening; 2,035 sampled positron, charge-summed
electron/positron and per-flavor neutrino values are bit-identical.
All 822 public values at the representative 450, 500 and 600 MeV energies
are bit-identical, including photons. This is a measured shared-path
behavior correction, separate from the unchanged original 164-value grid.

## Verification

The dedicated editable build enables `test-probes`; imports of `hazma`
and `hazma._core` resolve inside the development worktree. The verification
source is the stated Task 2 commit plus the Task 3 implementation and
the two support-test updates described above. The focused overlay contains
the complete inherited neutral test module and both new three-pion test
modules; it does not replace the final merged-source suite.

| Command | Result |
| --- | --- |
| `.venv/bin/python -m pytest -n 0 -q test/pseudo_scalar_mediator/test_neutral.py test/pseudo_scalar_mediator/test_three_pion.py test/pseudo_scalar_mediator/test_three_pion_neutral.py` | 88 passed; no deselections |
| `.venv/bin/python -m black --check hazma/pseudo_scalar_mediator test/pseudo_scalar_mediator` | Passed |
| `.venv/bin/python -m isort --check-only hazma/pseudo_scalar_mediator test/pseudo_scalar_mediator` | Passed |
| `.venv/bin/python -m ruff check hazma/pseudo_scalar_mediator test/pseudo_scalar_mediator` | Passed; existing configuration deprecation warning |
| `.venv/bin/python projects/visible-axial-spectra/references/check_public_impact.py` | 164 values unchanged |
| `markdownlint --dot projects/pseudo-scalar-mediator/references/three-pion-cuts.md projects/pseudo-scalar-mediator/task-notes/task-3-hadronic-rates-and-yields.md` | Passed |

## Initial integrated preflight

Run from the worktree with its editable `test-probes` build.

```sh
scripts/agents/preflight.sh --paths 'hazma/pseudo_scalar_mediator test/pseudo_scalar_mediator' --md 'projects/pseudo-scalar-mediator/task-notes/README.md projects/pseudo-scalar-mediator/task-notes/task-3-hadronic-rates-and-yields.md projects/pseudo-scalar-mediator/adrs/ADR-0001-coherent-neutral-source.md projects/pseudo-scalar-mediator/references/three-pion-cuts.md'
```

```text
PASS   pytest                  3581 passed, 16 skipped, 25 warnings, 127 subtests passed in 64.62s (0:01:04)
RESULT: PASS
```

Formatting, lint, Rust checks, Python import and Markdown all passed.
The legacy public-output audit matched all 164 values exactly.

## Stale-state sweep

The current domain, earlier coherent benchmark domain, live task table
and individual task status agree. The staged Markdown and whitespace
checks passed.

## Handoff

The matched three-pion cuts and conditional decay folds are available
for model integration. Task 4 handles isolated spin-zero pair production
and on-shell decay kinematics.

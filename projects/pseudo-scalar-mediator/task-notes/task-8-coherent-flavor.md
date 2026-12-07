# Task 8: Coherent flavor and singlet matching

**Date:** 2026-12-06
**Project:** pseudo-scalar-mediator
**Status:** Complete
**Plan References:** [Project plan](../PLAN.md); generic coherent flavor
and singlet scope
**Related ADRs:** [ADR-0002](../adrs/ADR-0002-common-neutral-flavor-action.md)
for generic coherent matching. ADR-0001 covers the restricted source.
**Depends On:** Tasks 2, 3, 6 and 7

## Objective

Provide a private local LO four-state neutral action with signed source
matching, coherent exclusive cuts and representative-covariant responses.
Keep engine coverage, physical channel support and narrow-mode estimates
explicitly distinct from inclusive hadronic predictions.

## Exit Criteria

- Independently pin complex photon amplitudes, widths and pole-window rates.
- Verify Q_a and representative transforms, including the induced scalar
  spurion, noncanonical kinetic metric and signed photon contact.
- Verify Hermitian cuts, their single ownership in the inverse, the optical
  identity and mixed-CP incoming normalization.
- Supply guarded raw responses and compatible bare-provider inputs, then
  complete integrated verification before accepting the task.

## Inputs Reviewed

- [Coherent flavor reference](../references/coherent-flavor.md) defines the
  action, public-paper conventions and independent numerical card.
- [Elementary matching reference](../references/elementary-matching.md)
  defines the local invariants, charged triangles and heavy thresholds.
- [Mixed-CP reference](../references/mixed-cp-rates.md) fixes the dark width
  and incoming spin density; ADR-0001 fixes the restricted pion phase.

## Findings

The real basis is `(a,pi3,eta8,eta0)`, with `U=exp(-2i T.phi/f)` and
`Tr(T_i T_j)=delta_ij/2`. The meson phase retains the positive pion photon
residue. Shared light matter masses, f, B0 and an explicit singlet anomaly
mass define the action; measured eta/eta-prime masses are not substituted.
The original density source is linear, with scalar a-squared spurion R=0.
It is not an exponential mass-spurion completion.

For a diagonal rotation d, A and P transform as `A'=A+d`, `P'=P-2m*d`;
G and K transform as `G'=G-2Tr(d)`, `K'=K-12Tr(d Q²)`. The induced term
`R'=R+2P*d-2m*d²` must be transported. Resetting it changes the action.
With `delta_i=2f Tr(T_i d)` and `S=[[1,0],[-delta,I]]`, the selected
coordinates obey `K'=S^T K S`, `b'=S^T b` and `B'=S^T B S`.
The invariants are `P+2mA`, `Tr(A)+G/2` and `K+12Tr(AQ²)`.
Canonical coordinates are used for the solve; returned responses retain
the selected exponential basis and its noncanonical metric.

An independent 70-digit calculation differentiates the flavor potential
and applies separate rank-one inverse updates. For the reference card at
q=500 MeV it pins the signed complex amplitude
`g_p*h^T*K^-1*e_a = 3.119144727069978188e-15 + 6.624625678367323286e-19 i`
MeV^-3 and the per-pair photon rate `3.024274745691347232e-21` MeV^-2.
The tests also pin generalized mode masses, photon widths and rates across
independently located complex-pole windows. The complex amplitudes and
rates allow 2e-10 relative arithmetic error.
The width pins allow 3e-10. The narrowest windows allow 5e-8 for binary64
squared-mass subtraction. The bounds describe arithmetic error.

## Decisions and Implementation Notes

The strong quadratic action uses the fixed local
`C_G(0)=c_G-sum_heavy(Lambda*g_Q/m_Q)`, with `G=C_G(0)/Lambda`.
Finite q-dependent heavy matching does not make that action momentum
dependent. Exact regular heavy-quark and charged-lepton photon triangles
are included once, with the matched anomaly subtraction. Free light-quark
triangles are not added to the chiral photon contribution.

For outgoing photon coefficients h, `B_gamma,ij=s²*h_i.conj()*h_j/(64pi)`.
The first-index conjugation matters when a charged triangle is complex.
With `K=K0+i*sum(B_F)` and `y=K^-1*g`, the resolved cuts satisfy
`-Im(g†*y)=y†*sum(B_F)*y`. The photon determinant numerator excludes its
own rank-one cut, which cancels algebraically; the denominator retains
every owned cut once. No empirical residual or second total width is
inserted.

`unit_response` returns `K^-1*e_a` in MeV^-2; `source_response` returns
only `g_p*K^-1*e_a`. `photon_vertex` returns the complex unit-source
contraction in MeV^-3. Mixed-CP photon rates use
`2*incoming_density/s=g_p²+g_s²*beta_chi²`, with the identical-photon factor
and no Dirac population factor. Dark cuts use `q*Gamma_chichi(q)`; lepton
cuts use the matched `g_eff=g_f+m_f*c_f/Lambda`.

Bare providers receive `local_chiral_source` at q=0 in the selected
representative, `light_quark_masses`, f, B0 and the transported
`scalar_spurion`. A and K have units MeV^-1; P is dimensionless.
Compatible common-pion vertices satisfy `m_pi²=B0*(mu+md)`.
For the paper-positive HLS insertion, `hls_flavor_columns` has rows
`(A,-T3/f,-T8/f,-T0/f)` in MeV^-1. The mediator is unflipped and the direct
row is A, not 2A. The isovector Ward cancellation, WZW residue/contact
signs and real field congruence are independently checked. No physical
ALP mixing coefficient or neutral propagator belongs in these columns.

## Files Changed

- `hazma/pseudo_scalar_mediator/_coherent_flavor.py` supplies
  `CoherentFlavorSystem`, `NarrowNeutralModes` and the restricted
  `projected_isovector_system` selector.
- `test/pseudo_scalar_mediator/test_coherent_flavor.py` supplies complex
  numerical pins, transform, cut, normalization and guard regressions.
- `projects/pseudo-scalar-mediator/references/coherent-flavor.md` records
  the local action, source conventions and numerical limitations.

## Verification

Provider evidence covers both representatives, four Q_a choices, induced
R, dense independent inversion, complex Gram orientation, the optical
identity, scalar/array parity, mixed-CP thresholds, adjacent-open floats,
additional-cut covariance, singular-response rules and pole windows.
The HLS engine extension has independently pinned real-vertex rates at
600, 1000, 1050 and 1100 MeV and preserves the prior 600/1000 MeV results.
Its synthetic phi-gamma cut checks the interface, not a physical vertex fit.

The integrated gate runs the full Hazma tests, all three Rust gates,
import and Markdown checks. The rebuilt test-probes extension is
imported from the task checkout. The dedicated coherent-flavor suite
runs all 60 independent-reference and invariant checks.

## Numerical Impact

This additive private provider leaves 164 captured released-output
values bitwise unchanged in the visible-axial audit.

## Open Questions

The engine covers `0 <= q <= 1000 MeV` for ChPT and up to 1100 MeV for
HLS, below every active heavy-pair threshold. This is engine coverage,
not a precision or physical-channel validity bound. Additional cuts must
be finite, broadcastable Hermitian positive semidefinite bare matrices;
owned names cannot be overwritten, and distinct names do not authorize
duplicating one final state. Callers own thresholds and coordinate matching.

At an individual energy a zero direct photon coefficient and an exact
zero sourced meson column give zero photon response even at an
undamped dark pole. A valid closed or spectator cut preserves this
limit. The raw unit inverse still raises there. A switched-on sourced
cut is checked against a separate dense solve and can induce photons.

Closed cuts vanish at and below threshold. Incoming rates vanish below
`2m_chi` before inversion. A nonzero unit source at an undamped singular
inverse raises; no arbitrary regulator is inserted. Documented zero-source
and decoupled-channel cases return zero. The quadratic action must have
positive finite mode masses. Propagator-width overrides, including an
explicit zero override, are rejected by this coherent action.

`narrow_modes` reports generalized real modes and `m-i*Gamma/2` narrow-width
estimates, not exact complex roots. Unsupported widths are NaN and marked
by `in_domain`; that flag does not validate isolated-resonance treatment.
Broad or overlapping modes require the coupled inverse. Dispersive
self-energies, fitted meson line shapes, inclusive hadronic widths and
finite-mixing external-state corrections remain outside this provider.

## Plan Impact

**Impact Level:** Additive private provider and a fixed bare-coordinate contract.

Differential hadronic/radiative channels must use the same matched action
and full signed cuts. Existing sigma-coordinate three-pion cuts cannot be
inserted into this exponential resummation without nonlinear matching.
The public source model still owns channel completeness and unsupported
active totals; later yields and observation folds require physical decay
support. This task does not establish complete hadronic observables.

## Handoff to Next Task

Use the exact source, elementary matching and mixed-CP dependencies with
the local neutral action. Preserve first-index Gram conjugation, the HLS
source/meson sign conversion and the separation of unit response from
incoming spin normalization. The restricted isovector selector delegates
to its accepted two-state theory before spectator cuts are constructed;
full U(3) photon spectators do not disappear merely because a source is
isovector. Supply compatible exclusive channels, guard missing coverage,
and complete the integrated gate before public-model acceptance.

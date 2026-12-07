# Task 9: Differential hadronic and radiative providers

**Date:** 2026-12-06
**Project:** pseudo-scalar-mediator
**Status:** Complete
**Plan references:** Original PS-1 differential hadronic and radiative scope
**Depends on:** Tasks 3 and 8

## Objective and scope

Provide flavor three-pion and radiative cuts and check their common
exclusive Gram assembly against the matched four-state neutral action.
The source model will use their declared domains to guard inclusive
predictions.

## Exit criteria and evidence

- [x] Bare flavor three-pion amplitudes, cuts and conditional pion marginals
  have independently differentiated action and numerical tests.
- [x] Exclusive pi+ pi- gamma includes the anomalous contact and all three
  rho-exchange diagrams, with no separately counted rho gamma channel.
- [x] Omega/phi gamma cuts have signed bare couplings, independently checked
  polarization normalization, physical thresholds and primary line energies.
- [x] A bounded integration regression uses the exact matched source and
  meson conventions, a QCD-only neutral-pion projection, and common cuts
  at 450, 850 and 1050 MeV.
- [x] Document the theory and channel domains, verify integration and
  pass Hazma preflight.

## Files changed

- `hazma/pseudo_scalar_mediator/_flavor_three_pion.py` and
  `test/pseudo_scalar_mediator/test_flavor_three_pion.py`: flavor-resolved
  LO exponential-coordinate amplitudes, coherent cuts and pion marginals.
- `test/pseudo_scalar_mediator/flavor_three_pion_pins.json`: independent
  high-precision extrapolated integrals and moments.
- `hazma/pseudo_scalar_mediator/_radiative.py`,
  `test/pseudo_scalar_mediator/test_radiative.py` and
  `test/pseudo_scalar_mediator/radiative_oracle.py`: radiative vertices,
  polarization sums, cuts, production quadrature and independent traces.
- `test/pseudo_scalar_mediator/test_hadronic_radiative_integration.py`:
  common-action regression and unit-response normalization.
- [Flavor three-pion reference](../references/flavor-three-pion.md) and
  [radiative reference](../references/radiative-cuts.md): equations,
  numerical inputs, approximation boundaries and source ownership.

## Matching and normalization

The common real basis is `(a,pi3,eta8,eta0)` with
`U=exp(-2i T.phi/f)`. The neutral system supplies the matched local A and P
and fixed light masses. `hls_flavor_columns` gives `d_a=A` and
`d_mesons=-T_i/f`, in MeV^-1. The source row is A, with no extra factor of
two. Flipping the paper's meson fields preserves the relative source sign.
Neither provider contains a neutral propagator or a physical ALP mixing
matrix. All five additional matrices enter the inverse once.

The neutral external pion is the lowest eigenvector of the QCD-only
three-meson mass matrix, with its pi3 component positive. It has no
mediator admixture. Three-pion kinematics retain the common mass
`sqrt(B0*(mu+md))`, rather than substitute the QCD eigenvalue. The resulting
external-state treatment is a leading-isospin approximation; it does not
establish exact finite-isospin representative covariance or finite-mixing
LSZ corrections.

Outgoing radiative A uses the positive-imaginary rho-width prescription;
the optical column is `h=A.conj()`, so `B=int(h h† dPhi)/2` and the
physical projection is `h†y=A^T y`. Three-pion columns are real.
`unit_response=K^-1 e_a` contains no incoming dark coupling. The
pseudoscalar response is `g_p*unit_response`; mixed-CP rates instead use
`2*rho_in/q²` times the unit Gram projection. This supplies no Dirac
population factor.

The integration regression independently solves the selected-basis dense
kernel, checks its optical identity, compares three-body phase integrals
with twice the corresponding unit Gram projections, and verifies labeled
production counts and energy conservation. The pointlike WZW coefficient
`-e*d_u/(2*pi²*f²)` agrees with the full HLS universal-mass soft limit for
all four supplied bare columns.

## Approximation and channel limits

The three-pion default ceiling remains 600 MeV. The 850 and 1050 MeV
assembly checks explicitly set `allow_lo_extrapolation=True`, whose
ceiling is 1100 MeV. This retains the LO amplitudes and omits even-parity
vector-exchange contributions and their companion contacts. It is an
indicative extrapolation, not a matched HLS three-pion prediction.

Radiative amplitudes use unit low-energy form factors and a specified
running-width rho approximation, without its real dispersive correction.
The common neutral engine and extrapolated three-pion domain end at
1100 MeV. Omega/phi gamma opens only above each measured vector mass.
The calculation does not supply polarized vector decays or complete
stable-particle yields. Eta/kaon and higher-multiplicity hadronic channels
are not covered by this exclusive assembly. Missing active channels must
remain a model-support boundary rather than an inferred zero width.

## Verification and numerical impact

The neutral diagonal trace combines symmetry-related up/down terms
before applying generator weights. The isospin G-parity amplitude
and its forbidden conditional remain exactly zero across BLAS kernels.

The review regressions cover a zero-width rho at its first accessible
pole, extreme finite response rescaling, and the first open representable
dipion invariant at a custom mass. The common-inverse check keeps the
supplied complex radiative Gram through the selected-to-canonical solve.
Conjugating the radiative cut in the independent control shifts the
resolved projection by 6.94e-8 to 4.36e-5 across the selected cards.

The integrated provider suites pass 117 focused tests, covering the
radiative, flavor-three-pion, and common-cut cases. The repository
preflight includes full pytest, Rust checks, import tests and Markdown.
The editable test-probes extension imports from the task worktree.

`python projects/visible-axial-spectra/references/check_public_impact.py`
compares all 164 captured released outputs bitwise. The maximum absolute
difference is zero. This task adds private cuts and conditional weights.

## Handoff

Read both provider references before constructing the model's support and
yield table. Keep the original sigma-coordinate benchmark separate from
the exponential-coordinate flavor provider. Preserve the full signed
Gram matrices and exact source/meson sign conversion. Establish missing
HLS even-parity terms, channel coverage and polarized decay folds before
claiming complete supported hadronic predictions or totals.

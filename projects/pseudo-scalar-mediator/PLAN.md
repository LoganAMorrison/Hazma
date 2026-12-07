---
status: In Progress
phased: false
version_bump: minor
deliverable: Dirac dark matter with a spin-zero pseudoscalar mediator
created: 2026-12-06
---

# Pseudoscalar mediator

**Structure:** Flat task list.

## Goal

Add a maintained spin-zero model for Dirac dark matter with an explicit
low-energy source and channel domain. Predict per-pair annihilation rates,
mediator widths, and stable particle yields that can be used with Hazma's
observation interfaces.

## Scope

The historical PS-0 contract covers generic source cards and matching.
PS-1 covers the full supported model, channel rates, widths and
benchmark families. PS-2 covers stable yields and primary lines. Tasks
1 through 4 establish the low-energy numerical foundation before the
generic model and the full acceptance checks.

- Begin with one Dirac benchmark with real pseudoscalar lepton couplings.
- Validate coherent neutral-meson and two-photon amplitudes before using
  them in the model. Test an interference zero as well as resonant rates.
- Expand to independently checked leading hadronic channels within the
  declared source and energy domain. Record channel, yield and approximation
  limits, including the effect of unavailable channels on totals.
- Expose a supported benchmark model and stable spectra. Keep primary
  lines separate from continua and apply the Dirac population factor once
  in the observable.
- Implement the generic ALP source contract and physical matching for
  derivative, Yukawa, gluonic, photon and mixed-CP dark couplings. Validate
  the five benchmark families and support domains independently.
- Include the matched non-indicative hadronic and radiative channels,
  including charged-pion pairs with a photon and omega/phi plus photon,
  within the selected theory's declared energy range. The rho-photon
  narrow-width result is a reference for the resonant radiative channel.
- Indicative eta/kaon channels and the kinetic-equilibrium relic
  calculation remain optional. Declare any missing rates or yields that
  would invalidate an inclusive result. Apply a shared decay correction
  when the scheduled acceptance criteria require it.

## Numerical impact

The model is additive. Task 3 also corrects a shared charged-pion
decay-energy rounding error directly at the three-pion threshold.
The [changelog](../../CHANGELOG.md) records the measured change.
Every task runs the axial project's public-output baseline.
For a new calculation, pin analytic limits or independent numerical
values at thresholds, off resonance, and near poles as applicable. Record
units, relative and absolute tolerances, and benchmark inputs. A change
that reaches an existing shared path also needs direct before/after
measurements of that path and a changelog entry if released values move.
The planned minor version is 2.5.0.

## Tasks

[Task notes and status](task-notes/README.md) track work in progress.

## Task details

### Task 1 Leptonic benchmark

Implement private vectorized spin-zero rate and width primitives for
electron, muon and invisible Dirac pairs with
`L_int = -i a sum_f g_f fbar gamma5 f`. The reference card uses
`m_chi = 55 MeV`, `m_a = 250 MeV`, `g_chi = 0.2`,
`g_e = 0.008` and `g_mu = -0.025`.

Check widths against the decay matrix element and rates against an
independent spin sum and phase space. Pin the muon threshold, incoming
threshold, on-pole and off-pole values. Check zero couplings, invalid
inputs, and scalar and array parity. Use the on-shell width for the
isolated-pole benchmark. Compute the cross section from the per-pair
Møller rate. Reserve the public model for the task that provides its
complete declared rates and yields.

### Task 2 Coherent neutral amplitudes

Specify the basis, mixing signs, photon contact normalization and cuts
for a restricted neutral-meson benchmark. First validate the isovector
mediator and neutral-pion system with an independent inversion and
channel cuts. Check the analytic small-mixing and zero-coupling limits,
the two dressed poles, and destructive interference. The rate must
contain each common final-state cut once. Specify the supported
expansion and any additional neutral directions separately in the task
note. The acceptance figure compares the amplitudes or cross sections
against the independent calculation across interference and pole windows.

### Task 3 Hadronic rates and yields

Implement the supported leading hadronic coverage of the named source.
Derive spin-zero production amplitudes and phase-space marginals, and
reuse existing decay spectra and stable-particle conventions where they
apply. Pin physical thresholds, identical-particle factors and marginal
normalizations against independent quadrature or published inputs.
Separate channel rates from yield support. Refuse inclusive requests
when an active unavailable contribution would invalidate the answer.
Evaluate the neutral-pion Dalitz follow-up only if a planned positron
or deposition benchmark requires it.

### Task 4 Mediator-pair production and decay

Derive the two exchange diagrams for pure pseudoscalar coupling to the
Dirac particle and the production kinematics for two identical mediators.
Pin the initial-velocity and final-state threshold behavior against
independent spin sums and angular quadrature. Validate isotropic
spin-zero decay in flight and the inclusive two-decay multiplicity on
a separate pair-open card. Declare the on-shell and narrow-width
domain and the boundary for unavailable higher multiplicities.

### Task 5 Neutral-pion Dalitz spectra

Implement the finite-electron-mass neutral-pion Dalitz response. Pin
positron and photon counts, rest and boosted energy moments, endpoints
and the deposition-weighted positron integral against an independent
invariant-mass calculation. Expose additive providers for the new model
and measure any changes to released paths.

### Task 6 Generic ALP source cards

Define immutable source inputs with explicit MeV conventions for masses,
scale and widths. Declare the scalar and pseudoscalar dark couplings,
fermion density and derivative sources, gluon and photon contacts,
chiral rotation, representative, and theory. Provide canonical
serialization and fingerprints for Yukawa, gluonic, isovector,
electron-only and mixed-CP cards. Test invalid input, immutability and
card reproduction. Record each card's physical matching prerequisites.

### Task 7 Matched elementary and mixed-CP rates

Validate finite fermion loops, heavy-quark gluon matching, and the regular
photon contact with independent sign and operator-basis checks. Pin
the mixed scalar/pseudoscalar dark widths and s-channel rates against
spin traces. Derive and verify coherent t/u pair rates with an independent
spin sum and angular integral. Check pure and mixed threshold limits.

### Task 8 Coherent flavor and singlet amplitudes

Extend neutral mixing to the supported pion, eta and eta-prime sources.
Validate the rotation and representative invariants, regular photon
contact, coherent phase and pole prescriptions against independent
amplitudes. Add matched cuts once and pin the physical-mode or
propagator observables in their validity ranges. Establish mixing,
threshold and missing-provider guards before enabling new sources.

### Task 9 Differential hadronic and radiative channels

Extend the leading source channels required by the declared theory.
Verify three-body and radiative amplitudes, including charged-pion pairs
with a photon and omega/phi plus photon, using independent amplitude
and integrated-rate references. Specify threshold and energy support,
phase-space symmetry, resonance interference and conditional production
weights. Account for the rho contribution inside its radiative final
state.

### Task 10 Public source model and rates

Connect the verified source card, matched channels, and production kernels
to `PseudoScalarMediator(TheoryAnn)`. Check vectorized cross sections,
per-pair rates, finite threshold branching, partial and total widths,
invisible decay and dressed resonance metadata. Document width-override
semantics for the supported propagator, with independent physical decay
branching. Run acceptance checks for all five source families and refuse
inclusive rates with active unavailable contributions.

### Task 11 Stable yields and observations

Connect the verified stable decay responses to every claimed active
production channel. Apply the neutral-pion Dalitz response and keep
pion production weights and secondary decays distinct. Pin charge/particle
counts, neutrino flavors, lines, continuum, endpoint support and pair
multiplicity. Validate photon observations and CMB deposition against
independent folds for leptonic, hadronic and pair benchmarks.

### Task 12 Benchmarks and closeout

Package the supported benchmark cards with reproducible physics checks,
the source/channel support table, and public examples. Record remaining
indicative or unavailable domains and follow-ups. Mark the project
complete, update the project index and include the planned minor version
and measured changelog. Run closing preflight, Sphinx HTML and doctests,
and clean wheel and sdist builds and import smokes.

## Dependencies

- The [visible axial spectra project](../visible-axial-spectra/PLAN.md)
  supplies rate conventions, stable yields, observation interfaces and
  support guards through Tasks 9 and 13.
- Publish Tasks 1 through 12 in dependency order. Prepare independent
  oracles and fixtures once their inputs and interfaces are fixed.

## Change control

Write project ADRs for decisions that constrain future implementations,
including the coherent source and channel domain. Record accepted input
provenance and reproducible checks in the relevant task note.

## Closing this project

Follow [Hazma versioning](../../docs/versioning.md) and run
`scripts/agents/preflight.sh --closing`. Record benchmark results and
remaining follow-ups in the project retrospective.

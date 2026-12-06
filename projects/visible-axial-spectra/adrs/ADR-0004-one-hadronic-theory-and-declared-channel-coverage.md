# ADR 0004 Use one hadronic theory per model and refuse totals it cannot complete

**Date:** 2026-10-17
**Status:** Accepted
**Scope:** Project-scoped within visible-axial-spectra.

## Context

`AxialVectorMediator` (Task 5) takes a hadronic theory selector: `chpt`, U(3)
LO ChPT with the WZW action, or `rcht`, HLS with an `a1` nonet. The two
describe the same final states with different dynamics, so a sum over them
double counts. Task 5 implemented `chpt`. Task 11 adds the resonance
provider and the remaining declared single-mediator hadronic rates.
The mediator-pair rate is supplied separately by t/u fermion exchange. The
Task 5 gate
requires every open channel to contribute to a total. ADR-0001 defines
the pure isovector contract for the LO three-pion provider,
while the hypercharge-aligned benchmark has both.

## Decision

- **One theory per instance.** The selector is a required keyword fixed at
  construction. The model accepts `chpt` and `rcht`. An unknown name raises
  `ValueError`. All densities use the selected theory.
- **Channels read the directions symmetry lets them see.** In the isospin
  limit G parity keeps the octet and singlet directions out of three pions,
  so the chiral provider receives the T3 component of the card with its
  scheme and scale. The resonance amplitude reads the same isovector
  combination of the flavor couplings. A source that vanishes by
  symmetry contributes exactly zero throughout the energy domain.
- **A channel with no density is an exact zero.** A final state whose
  couplings make its rate identically zero, such as a lepton with zero
  couplings, returns zero without a range check and is omitted from
  `annihilation_thresholds`, so it cannot close the generic thermal window.
  `g g` (Landau-Yang), `pi0 pi0 pi0` and `eta pi0 pi0` are purely
  longitudinal, so their annihilation rates and associated resonance
  metadata require an axial dark-matter coupling.
- **A rate past its provider's range raises.** Each channel rate raises
  where an active source has no declared support. ChPT vector point
  currents warn above 600 MeV within the hard channel ceilings. A partial
  width needs every active transverse source. An explicit `width` supplies
  the propagator width when a transverse contribution is unmodeled. A rate at an
  exact pole of zero width, where it is infinite, raises `ValueError`
  rather than returning `inf` or NaN.
- **Totals require every active contribution.** `annihilation_cross_sections`
  and `annihilation_sigma_v` raise when a missing contribution opens at a
  physical energy, `e_cm >= 2 mx`. The `v v` t/u rate opens above `2 M`.
  An active isoscalar axial source also needs the transverse eta-pion
  contributions. The individual eta-pion functions give the declared
  pole and box components. RChT gives the omega and axial charged
  three-pion currents. A strange vector source needs the physical phi
  contribution above the charged three-pion threshold. Computed decay
  widths and cascade weights also require these open transverse currents.
  Decay and limit adapters require a corresponding yield kernel for
  every channel with a positive contribution. Photon-line queries also
  support the primary photon of each radiative meson channel.
- **The mixing guard binds the axial dark-matter coupling.** With
  `gaxx != 0`, a point where `AxialMesonPoles.mixing_expansion` exceeds
  `MIXING_GUARD` is rejected for single-mediator rates, leptons included,
  because the dropped second insertion rescales the longitudinal contact
  (ADR-0003). With `gaxx = 0` the contact is absent and the rates are
  unaffected, so the guard does not run. The t/u mediator-pair production
  has no such longitudinal meson contact and is also unaffected.

## Consequences

- **Positive:** No public total can understate an open channel, and a later
  provider widens the model by removing an entry from the unmodeled set
  rather than by changing a number that was already returned.
- **Negative:** Model-produced pair spectra require a checked threshold
  helicity approximation, although the rate is available beyond it. Missing
  decay kernels still prevent complete limit predictions. The `chpt`
  axial three-pion rate is limited
  to 600 MeV, and an isovector mediator above that range may need an
  explicit width. A thermal average whose window crosses an active
  source's declared range raises.
- **Mitigation:** The error names the missing final state. Task 13's
  domain table owns the declared ranges. Pair rate support and the
  threshold-density approximation are separate contracts.

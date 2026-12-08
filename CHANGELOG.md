# Changelog

All notable user-facing changes to Hazma are recorded here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the
project adheres to [Semantic Versioning](https://semver.org/) over the
public Python API as defined in [`docs/versioning.md`](docs/versioning.md).

Sections: `Added`, `Changed`, `Deprecated`, `Removed`, `Fixed`,
`Security`, and `Known issues`. The last one is outside Keep a Changelog's
set and exists because a release can *measure* a defect without repairing
it: an entry there names a wrong number the release ships knowingly, with
its magnitude and a pointer to the tracked repair. **Numerical changes go
under `Changed` with the magnitude stated** — a spectrum that moves is a
user-facing change even when no signature did.

## [Unreleased]

### Changed

- **The mediator decay photon spectra break their boost integral at
  channel edges.** `ScalarMediator` and `VectorMediator` decay photon
  spectra sum channels that end or change form at different rest-frame
  energies: each narrower channel's endpoint, the bottom of the `π⁰`
  box, and the first energy of a tabulated spectrum. QUADPACK's error
  estimate does not hold across such a kink, so the `cos θ` integral
  could stop short of its `1e-5` tolerance; each kink is now a break
  point. Against an independent integral over rest-frame energy, the
  scalar spectrum's worst error falls from 5.0e-4 to 2.4e-5. The vector
  spectrum moves by up to 4.8e-4 where its partial widths are of order
  one, and by up to 1.56% where a tiny width puts the quadrature on its
  absolute floor, as for `pi0 g` at `m_V = 250` MeV and `γ = 2`, which
  now agrees with that integral. The positron spectra are unchanged.
  Details:
  `docs/followups/done/mediator-decay-boosts-lack-channel-break-points.md`.

## [2.5.0] — 2026-12-06

### Added

- `hazma.pseudo_scalar_mediator` exposes `PseudoScalarMediator` and
  the immutable `PseudoScalarSource`. The model includes matched
  scalar/pseudoscalar dark rates, coherent neutral-meson mixing,
  supported three-pion and radiative channels, and conditional
  stable yields with detector and CMB folds in their declared domains.
  Five reproducible source cards and four independent benchmark
  examples are included.

- Neutral-pion Dalitz spectra with finite electron mass, a measured
  transition form factor, and isotropic boosts.
  `dnde_positron_neutral_pion` and `dnde_photon_neutral_pion_dalitz`
  each integrate to 0.01174 daughters per pion. The positron argument
  is total energy in MeV.

### Changed

- **Charged-pion photons at the axial three-pion threshold.** Roundoff
  could put a charged pion below its physical rest energy and drop
  part of its decay spectrum. At center-of-mass energy
  404.93040000000008 MeV, the charged-channel photon yield at 10 MeV
  rises by 22.0%, from 0.0021521503 to 0.0026254419 MeV⁻¹, for a
  benchmark with a pure vector dark-matter coupling. The audited
  450, 500, and 600 MeV cases and all
  sampled positron and neutrino yields match bit for bit.

### Known issues

- **Axial charged three-pion rates at the first open float.** On the
  recorded card, the charged rate and observation channel are absent
  at 404.9304 MeV, the first representable energy above the common
  threshold. The next float gives a positive rate for both dark
  currents. [Threshold follow-up](docs/followups/todo/axial-three-pion-first-open-omission.md)
  records the reproduction.

## [2.4.0] — 2026-12-06

### Added

- **visible-axial-spectra project.** New axial-vector model, currents, rates,
  polarized stable-particle yields, observation adapters, UV matching and
  invisible meson decays, with six packaged benchmark cards, an executable
  tutorial and a support matrix generated from runtime declarations. The
  resonance verifier distinguishes actual tree-level widths from the
  independently corrected comparison; its relic value is external with an
  unresolved upstream receipt. Existing released-output audit samples are
  unchanged.

- **Invisible neutral-meson decays.** `InvisibleMesonDecays` returns pi0, eta
  and eta-prime invisible widths and branching fractions from the existing
  longitudinal residues, and compares them with caller-supplied limits.
  Supplied meson widths are visible widths; the invisible channel enters
  the total denominator. Existing released-output audit samples are unchanged.
  `AxialVectorMediator.invisible_meson_decays()` reuses the model's pole card
  and couplings. A value of `1.0` marks a meson without a supplied limit.

- **Axial-mediator pair production.** Exact coherent t/u ``v v`` rates enter
  annihilation totals and thermal thresholds, with finite per-pair Møller
  rates at initial threshold. Model-produced helicity densities feed the
  existing pair cascades and CMB fold under a checked threshold approximation;
  explicit conditional densities remain supported. The secluded benchmark
  gives 4.355230826e-26 cm³/s and an on-shell deposition contribution of
  1.287792% of the stated Planck bound in the dedicated no-prompt budget.
  Normal photon spectra also include boosted prompt decay radiation;
  scalar completion exchange is not included. Existing released-output audit
  samples remain bit-identical.
- **Direct axial-model `pi0 g` continuum photons** reuse the neutral-pion
  two-photon box, preserving the separate primary photon and the declared
  omission of Dalitz e±. This allows the secluded card's small direct channel
  to enter the normal CMB adapter. Boosted `pi0 g` mediator cascades remain
  unsupported.

- **UV model cards for `AxialVectorMediator`.** `UVModelCard` matches generic
  chiral U(1)' charges, a single Higgs doublet, the hypercharge-aligned type-I
  two-doublet assignment, and the secluded L-mu minus L-tau portal. The
  cards report gauge and gravitational anomaly coefficients using exact
  rational sums of supplied binary charges, retaining small residuals even
  between arbitrarily large cancelling sectors. Rounded decimal identities
  can therefore have nonzero residuals; named cards preserve their analytic
  charge basis. The cards can build
  the low-energy model with their matched couplings. The minimal H1H2S
  mass relation is reported separately. The secluded card evaluates the
  real photon loop at the mediator pole below dimuon threshold.

- **Axial-mediator domain declarations and flags.** Immutable source records
  expose rate, line, continuum, resolved-photon and cascade coverage, quality
  labels and hard ceilings. `domain_flags` uses the annihilation invariant
  energy or the on-shell mediator mass for decays. Unsupported descriptions
  raise `UnsupportedDomainError`, a `ValueError` subclass. Couplings above
  `sqrt(4 pi)` emit `PerturbativityWarning`. Closed and inactive channels
  retain exact zeros before domain and unavailable-yield checks.

- **Hadronic axial-mediator rates and widths** for light-meson pairs,
  neutral pseudoscalar plus photon, and eta plus two pions. The model
  accepts light-quark vector couplings and a resonance theory with an
  axial `a1` contribution to the charged three-pion current. The radiative
  meson channels include primary photon lines. Continuum and cascade
  calculations raise when a contributing channel needs an unavailable
  decay kernel. ChPT vector extrapolations above 600 MeV warn. Inclusive
  rates and computed widths require the phi contribution when a
  strange-vector source reaches the RChT charged three-pion threshold.
  Rates and widths from previously released models are unchanged.

- **Neutral axial source primitives** under `hazma.form_factors.axial`:
  immutable current, matching and coverage cards; explicit GeV/MeV conversion;
  covariant hadronic tensors and transverse/source-longitudinal projections;
  and charged/neutral three-pion currents in the exact isospin LO action.
  The default support is restricted to center-of-mass energies at most
  600 MeV. The pion-pole term is retained for the longitudinal Ward identity;
  the neutral channel has longitudinal density but zero on-shell spin-one
  width. This is the first task cluster of `visible-axial-spectra`, not a
  complete mediator model or stable-particle spectrum implementation.
- **Coherent longitudinal meson poles and the `gamma gamma` source density**
  under `hazma.form_factors.axial`: `AxialMesonPoles` resums the LO U(3)
  `pi0`, `eta` and `eta'` block with single-angle mixing and returns the
  source mixing strengths, the pole self-energy, the first-order mixing
  guard `MIXING_GUARD = 0.1`, and invisible `chi chibar` widths from one
  inserted pair cut. `AxialFormFactorGammaGamma` returns `A_L` in MeV^2 from
  the poles plus lepton and charm triangles, with `A_T = 0`, through
  1600 MeV. Existing public values are unchanged.
- **`hazma.axial_vector_mediator.AxialVectorMediator`**, a `TheoryAnn` model
  of a spin-1 mediator with vector and axial couplings to Dirac dark matter,
  axial light-quark couplings from an `AxialCurrent`, and charged-lepton and
  neutrino couplings from the new `LeptonCouplings`. It returns
  `sigma v_Moller` and `sigma` in MeV^-2 per `chi chibar` pair for `e e`,
  `mu mu`, `tau tau`, the three neutrino pairs, `pi pi pi0`, `pi0 pi0 pi0`
  and `g g`, together with partial widths, thresholds and resonances.
  The initial implementation supported `theory="chpt"`. It raised for
  a total that required an open channel without a rate, including
  the mediator pair and the eta-pion channels at that stage.
- **Rest-frame stable-particle yields of `AxialVectorMediator`.**
  `rest_frame_yields`, `rest_frame_counts` and `rest_frame_lines` return,
  per annihilation into each open final state in the center-of-mass frame,
  the photon, e⁺-only, charge-summed e± and per-flavor neutrino yields as
  densities in MeV⁻¹, as counts per bin, and as lines; `spectra()` and
  `positron_spectra()` are built from them. Muons from `mu mu` decay with
  the effective polarization set by the chiral couplings, and the muon of
  `π → μν` decays fully polarized; the mean e⁺ energy per π⁺ at rest is
  36.94069 MeV with the spin against 38.43022 MeV without it. The π⁰
  Dalitz e± and the polarization of the radiative-muon photons are not
  included (`docs/followups/todo/axial-mediator-pi0-dalitz-positrons.md`
  and `axial-mediator-polarized-radiative-muon-photons.md`). `"tau tau"`
  yields raise while that state is open. Existing public values are
  unchanged.
- **Polarized cascades of `AxialVectorMediator`.**
  `mediator_decay_yields` and `mediator_decay_counts` return the lab photon,
  e⁺-only, charge-summed e± and per-flavor neutrino yields of one moving
  mediator's decay into each open visible state (`e e`, `mu mu`, the three
  neutrino pairs and `pi pi pi0`), from a declared 3×3 helicity density.
  `mediator_pair_yields` and `mediator_pair_counts` give the inclusive yield
  `2 Σ_f B_f K_f` of a mediator pair, with `B_f` from `partial_widths`.
  Muons decay with their lab helicity, and `pi pi pi0` comes from the
  transverse LO current. The radiative photons of muons and charged pions
  stay unpolarized
  (`docs/followups/todo/axial-mediator-polarized-radiative-muon-photons.md`),
  and the mediator-pair channel supplies the guarded model-generated density. The
  rest-frame `pi pi pi0` photon fold gains the same break point at the
  charged pions' photon edge, which moves those yields by at most 5e-10 of
  their peak and restores the sliver just inside the edge. Released public
  values are unchanged.
- **Resolved prompt photons of `AxialVectorMediator`.**
  `rest_frame_resolved_photons`, `rest_frame_resolved_photon_counts`,
  `mediator_decay_resolved_photons` and `mediator_decay_resolved_photon_counts`
  return the real-emission photons at O(α) per Born annihilation or decay,
  above a required infrared `cut` in MeV on the rest-frame photon energy, as
  densities in MeV⁻¹ and counts per bin. `pi pi pi0` is exact at tree level
  within the LO current, for both the transverse and the source-longitudinal
  densities, and keeps its helicity alignment in a moving mediator's decay;
  with physical pion masses it reproduces the mediator note's resolved
  fractions, about 9.1e-4 at 450 MeV and 3.1e-3 at 500 MeV. `e e` and `mu mu`
  take the Altarelli-Parisi leading-log approximation, valid for `√s ≫ 2m`.
  No final state takes both, and virtual corrections are not included.
  Existing yields and public values are unchanged.
- **Gamma-ray and CMB adapters of `AxialVectorMediator`.** The photon
  `spectra`, and so `total_spectrum`, `total_conv_spectrum_fn`, `binned_limit`,
  `unbinned_limit` and `f_eff`, now add the resolved prompt photons to each
  final state's continuum; the `e e` photons equal those of
  `SingleChannelAnn("e e")`. `mediator_pair_f_eff(density=..., x_kd=...)` is the
  CMB deposition efficiency of annihilation into a mediator pair, folded in
  Rust from `mediator_pair_yields` as `f_eff` folds the annihilation spectra:
  0.4021864 for a transverse pair decaying into `pi pi pi0` at 600/450 MeV and
  0.3750662 at 900/500 MeV. Existing public values are unchanged.

- **`TheoryAnn.annihilation_resonances()`** lists the `(mass, width)`
  of each resonance in a model's annihilation cross sections, in MeV.
  The default lists none. `ScalarMediator`, `VectorMediator` and
  `VectorMediatorGeV` return their mediator. A model that relies on the
  generic thermal average, because it defines no `thermal_cross_section`
  of its own, should override it when it has an `s`-channel mediator.
- **`TheoryAnn.annihilation_thresholds()`** maps each annihilation final
  state to the center-of-mass energy, in MeV, at which it opens. The
  default is empty. `ScalarMediator`, `VectorMediator` and
  `VectorMediatorGeV` list every channel of
  `annihilation_cross_section_funcs`. A model that relies on the generic
  thermal average should override it when a channel opens above the dark
  matter pair threshold, such as annihilation into two mediators.
- **`hazma.spectra.dnde_boost_array` takes `rest_energies`.** The
  keyword-only argument samples the rest-frame spectrum on its own grid,
  so the boosted values no longer depend on the lab energies requested.
  With it, `energies` may also be a scalar, and a float is returned.
  Without it the function behaves as before.
- **The Altarelli-Parisi FSR functions take `partner_mass`.**
  `dnde_photon_ap_fermion`, `dnde_photon_ap_scalar` and their `dndx_*`
  counterparts accept the mass, in MeV, of the particle the radiator
  recoils against, which sets the photon endpoint
  `x = 1 - (mass + partner_mass)²/s`. The default, `None`, takes the
  partner to have the radiator's own mass. A negative or nonfinite
  `partner_mass` raises `ValueError`. The change to their values is
  listed under `Changed`.

### Changed

- **Axial-mediator pair photon spectra and limits** include the existing
  resolved-photon decay cascades with `2 sum B_f` weighting. Electron-decaying
  pairs no longer silently return zero photons in the normal spectrum path.
  Explicit pair cuts are in each mediator's rest frame; automatic spectrum
  cuts retain every contributing boosted photon. The secluded generic
  `f_eff` rises from about 1.89235e-5 to 1.90789e-5. The dedicated no-prompt
  pair fold and its 1.287792%-of-Planck comparison are unchanged. Real emission
  retains the existing collinear approximation, without virtual/recoil
  corrections to Born charged-lepton yields.
- Pure-vector mediator-pair rates use a Ward-equivalent longitudinal basis
  to avoid cancellation at small mediator mass, preserving the amplitude.

- **CMB limits carry the Dirac population factor, and `f_eff_ep` reads its
  table at kinetic energy.** `TheoryCMB.cmb_limit` required
  `f_eff <σv> / m_χ < p_ann`, the condition for self-conjugate dark matter,
  while every Hazma model is symmetric Dirac dark matter, as the gamma-ray
  limits already assume. It now requires `f_eff <σv> / (2 m_χ) < p_ann`, so
  every CMB bound on `<σv>` is twice as weak. `f_eff_ep` evaluated the
  electron-positron deposition curve of arXiv:1506.03811 at the total
  energy of each particle, but that curve is tabulated in kinetic energy;
  it now reads the curve at `E - m_e`, still weighting by the total energy,
  and at the curve's first point, 5 keV, for the kinetic energies below it.
  Both `f_eff_g` and `f_eff_ep` are normalized to `2 m_χ` rather than to
  `e_cm`, which differ by `v²/2` at recombination. For `KineticMixing` and
  `HiggsPortal` with a 1 GeV mediator, `f_eff_ep` falls by 5.4% at
  `m_χ` = 1 to 5 MeV and moves by at most 0.11% from 20 to 400 MeV,
  `f_eff_g` moves by at most 1.1e-7, and `cmb_limit` rises by a factor of
  2.11 at 1 to 5 MeV and 1.998 to 2.002 from 20 MeV up. `f_eff` now states
  the fold it computes.
- **The Altarelli-Parisi FSR spectra stop at the photon endpoint.**
  `dnde_photon_ap_fermion` and `dnde_photon_ap_scalar` kept the spectrum
  wherever the bracket `ln(s(1 - x)/m²) - 1` was positive, out to
  `x = 1 - e m²/s`, which lies past the endpoint `x = 1 - 4m²/s` of an
  equal pair. A muon pair at `sqrt(s) = 300` MeV radiated out to
  99.42 MeV rather than 75.58 MeV. They now stop at
  `x = 1 - (m + m_Y)²/s` for a partner of mass `m_Y` (by default the
  radiator's own mass), or at the bracket's zero when that comes first,
  so an equal pair's spectrum ends in a step of height `ln 4 - 1`. The
  share of one leg's photon energy removed is 5.8% for muons at 300 MeV
  and 8.2e-4 at 1 GeV, 1.1% for pions at 500 MeV, 5.3e-3 for kaons at
  2 GeV, under 2e-8 for electrons above 500 MeV, and about a third
  just above threshold. `hazma.spectra.dnde_photon` now pairs each
  radiator with its partner's mass, both for two-body states and for
  each pair of a many-body state. The FSR of a radiator paired with a
  light partner, such as a muon with a neutrino, is unchanged. The
  photon energy per event falls by 0.96% for `mu mu` at 300 MeV, 1.0%
  for `mu pi` at 400 MeV and 6.3% for `e mu pi` at 600 MeV, where the
  electron now stops at its endpoint against the heavier pair. For
  `VectorMediatorGeV` (`m_x = 100` MeV, `m_V = 1` GeV, unit quark and
  lepton couplings) the total photon energy falls by 2.9e-3 at
  `e_cm = 250` MeV and by 5.8e-5 at 1 GeV. For `RHNeutrino` with
  `theta = 1e-3` it falls by 1.9% at `m_N = 300` MeV mixing with `e`,
  by 0.25% mixing with `mu`, and by 0.23% at 600 MeV mixing with `mu`.
  No parity-corpus value moves. Details:
  `docs/followups/done/altarelli-parisi-fsr-runs-past-its-endpoint.md`.
- **Every thermal average now integrates at the true `x` past
  `x = 300`.** Above `x = m_x / T = 300` the `ScalarMediator` kernel
  behind `thermal_cross_section` returned exactly `0.0`, the
  `VectorMediator` kernel held its value at 300, and the generic fallback
  in `hazma.relic_density` and `VectorMediatorGeV.relic_density` returned
  `0.0`. None of these rules was physics; they kept the Bessel factors
  from overflowing. All four now evaluate those factors exponentially
  scaled, so ⟨σv⟩ tends to its `v → 0` limit as `x` grows: the s-wave
  cross section, or zero as `1/x` when nothing is s-wave. The averages
  are supported up to `x = 1e7` and raise `ValueError` past it, where
  their integration window above threshold is no longer resolved and
  they returned `0.0`, `NaN` or a negative value, or raised `TypeError`,
  from about `x = 5e8`. A model's
  abundance therefore no longer depends on which path computes its ⟨σv⟩;
  the fallback and the vector kernel had sat 8% apart in `relic_density`.
  Below `x = 300` the values move by at most 1.4e-11. Above
  it, the scalar average at `x = 1000` is about 0.3 of its value at 300
  rather than zero, and the vector average falls by up to 9.4e-3 from
  the held value. `relic_density` for the six parity model points moves
  as a result: the `HiggsPortal` abundances fall by up to 1.26%
  (`mx=300, ms=200, stheta=1e-2`) and the `KineticMixing` abundances rise
  by 1.4e-4 to 6.2e-4. Details:
  `docs/followups/done/thermal-kernels-disagree-above-x-300.md`.
- **`VectorMediatorGeV` counts positrons and neutrinos only, not their
  antiparticles.** Its continua counted both, so a `μ⁺μ⁻` pair yielded
  two positrons, while its `e e` and `ν ν̄` lines, weighted by branching
  fraction alone, counted one lepton. Each final state is either its own
  charge conjugate or summed with its conjugate, so the continua now
  report half their former value: `positron_spectra` and
  `neutrino_spectra` fall by exactly a factor of two in every channel but
  two. The convolved positron spectrum halves only where the continuum
  dominates, since its `e e` line is unchanged. For a leptophilic model
  (`m_x = 200` MeV, `m_V = 1` GeV, `g_ee = g_μμ = 1`) at `e_cm = 500`
  MeV with 5% resolution, it falls to 0.500 of its former value at
  100 MeV and to 0.999 at the line, 250 MeV. The `k k` channel is
  unchanged, because it already counted one kaon's leptons, which is the
  positron count of a `K⁺K⁻` pair. The `v v` channel, whose repair is
  listed below, falls by 0.50 to 0.57 times rather than exactly half,
  because its rest-frame sum counts the `K⁺K⁻` decays in full. The lines
  are unchanged. `TheoryCMB`'s `f_eff` doubles the positron spectrum to
  count e±, so the model's continuum e± energy had been counted twice:
  `f_eff_ep` for `KineticMixingGeV(mv=1000, eps=1e-3)` with
  `mode="interp"` falls from 0.5517 to 0.3726 at `m_x = 300` MeV and from
  0.3746 to 0.2716 at `m_x = 600` MeV. The model now matches
  `ScalarMediator` and `VectorMediator`, whose `mu mu` and `pi pi`
  channels yield one positron per annihilation. Details:
  `docs/followups/done/vector-mediator-gev-lines-count-one-particle.md`.
- **The `ScalarMediator` and `VectorMediator` thermal averages now
  resolve narrow mediator resonances.** The `hazma._core` kernels behind
  `thermal_cross_section` and `relic_density` placed a quadrature break
  point at the mediator peak. Gauss–Kronrod nodes are interior, so once
  the resonance was narrower than the node spacing no node sampled it,
  and QUADPACK reported convergence anyway. For `HiggsPortal(mx=200,
  ms=550, gsxx=1e-2, stheta=1e-3)`, whose width is 3.5e-6 of `mx`, ⟨σv⟩
  lost more than 90% of its value on most of `x` from 2.2 to 4.4. For
  `KineticMixing(mx=200, mv=550, gvxx=1e-2, eps=1e-3)` it did so on most
  of `x` from 0.12 to 1.0, and kept only 2.6e-4 of its value at `x = 1`.
  Both kernels
  now bracket the resonance with the break points
  `m/mx ± (w/mx) 4^k` that the pure-Python sites use, which holds both
  models within 3e-9 of an independent reference for `x` from 0.1 to
  300. Away from narrow resonances the values barely move: at the parity
  corpus's 570 thermal positions ⟨σv⟩ moves by at most 5.7e-10, and at
  `HiggsPortal(mx=100, ms=300, gsxx=1, stheta=0.1)` by at most 7.0e-9.
  Details:
  `docs/followups/done/thermal-kernels-miss-narrow-mediator-resonances.md`.

- **The rho neutrino spectra are no longer swapped, and `ρ⁰` final states
  keep their positrons and neutrinos.** The charged and neutral rho
  neutrino tables were filed under each other's names, so
  `dnde_neutrino_charged_rho` returned the `ρ⁰ → π⁺π⁻` spectrum and
  `dnde_neutrino_neutral_rho` the `ρ± → π± π⁰` one. Integrated at
  `E_ρ = 1.5 m_ρ`, the charged rho's `e`- and `μ`-flavor neutrinos go
  from 2.000 and 3.996 to 1.000 and 1.998, one charged pion's yield, and
  the neutral rho's go from 1.000 and 1.998 to 2.000 and 3.996.
  Separately, `hazma.spectra.dnde_positron` and `dnde_neutrino` returned
  zero for a `"rho0"` in the final state; they now use the neutral rho's
  spectra, so a `("rho0", "pi0")` state at 1.5 times threshold goes from
  zero to 0.9997 positrons and 2.000 and 3.996 neutrinos. `RHNeutrino`
  moves through its `ν ρ⁰` and `ℓ ρ` channels: per
  `RHNeutrino(1000, 1e-3, "e")` decay, the `e`- and `μ`-flavor neutrinos
  fall from 2.956 and 4.585 to 2.503 and 3.680 and the positrons rise
  from 1.440 to 1.460. Photon spectra do not move, and the parity corpus
  pins no affected spectrum. The positron and neutrino spectra of every
  table-backed parent (kaons, `η`, `η′`, `ω`, `φ` and both rhos) are now
  exactly zero outside their table at rest, as they already were in
  flight. At rest they had extrapolated the table past the decay's
  endpoint: `("rho0", "pi0")` at threshold gave `-5.07e-5` positrons and
  `-2.09e-5` and `-1.90e-4` `e`- and `μ`-flavor neutrinos per MeV at
  500 MeV. Array positron energies below `m_e`, which gave `nan`, give
  zero, and rest-frame neutrinos below each table's first energy, 0.023
  to 0.050 MeV for the mesons and 0.511 MeV for the rhos, give zero
  rather than an extrapolation. Details:
  `docs/followups/done/rho-neutrino-tables-are-swapped.md`.

- **`VectorMediatorGeV`'s `v v` photon lines carry their branching
  fractions.** The boosted `V → π⁰γ` and `V → ηγ` lines each added one
  photon per decay whatever the mediator's branching fractions, and the
  `π⁰γ` line sat at `(m_V − m_π±² / m_V) / 2`, with the charged pion's
  mass. Each line is now weighted by its branching fraction and the `π⁰γ`
  line uses the neutral pion's mass. At `m_x = 5` GeV, `m_V = 1` GeV,
  `e_cm = 10.1` GeV and every coupling 1, the two lines carry 0.023
  photons per annihilation where they carried 4.00, and the `v v` photon
  energy falls from 9,418 to about 973 MeV, within 1.7e-4 of the
  branching-weighted channel sum. For a 200 MeV mediator that decays only
  to `π⁰γ`, the photon energy rises 1.5%, to within 4.2e-4 of the decay's
  own. A mediator with no open decay now yields zeros rather than `NaN`.
  A mediator without hadronic couplings loses the lines entirely: for
  `m_V = 300` MeV with only lepton couplings, the `v v` photon energy at
  `e_cm = 10.1` GeV falls from 4,018 to 62.9 MeV.
  The continuum is still tabulated on the requested energies, a
  [separate follow-up](docs/followups/todo/vector-mediator-gev-vv-photon-continuum-uses-caller-energies.md).
  Details:
  `docs/followups/done/vector-mediator-gev-vv-photon-lines-ignore-branching-fractions.md`.
- **`VectorMediatorGeV`'s `v v` positron and neutrino spectra are no
  longer zero.** Both inverted the mediator's boost, `γ = 2 m_V / e_cm`,
  and returned zeros wherever `χχ → VV` is open. Behind that guard they
  also evaluated the decay channels at `e_cm` instead of `m_V` and summed
  them without branching fractions. Both now tabulate one mediator's
  branching-weighted decay spectrum at rest, double it, and boost it by
  `γ = e_cm / (2 m_V)`. The `V → e⁺e⁻` and `V → νν̄` lines enter as
  boosted boxes carrying one particle per decay, since the model counts
  positrons and neutrinos only. At `m_x = 5` GeV, `m_V = 1` GeV,
  `e_cm = 10.1` GeV and every coupling 1, the spectra carry 1.49
  positrons and 1.31 electron-, 1.78 muon- and 0.187 tau-flavored
  neutrinos per annihilation, peaking at 2.2e-3, 2.6e-3, 3.5e-3 and
  3.8e-5 MeV⁻¹; all were `0.0`. With only leptonic decays open, each
  count matches twice the exact per-decay yield within 1.8e-5, at
  `γ = 5.05` and `γ = 20`. The rest-frame grid also brackets
  the edges of the charged pion's boosted decay lines, which shrink to
  zero width at the `π⁺π⁻` threshold. At `m_V = 2 m_π± (1 + 1e-6)` the
  muon-flavored count is within 2.4e-6 of exact, where a plain log grid
  lost half of it. Both spectra accept scalar and integer energies, and
  return zeros for a mediator with no open decay and, for positrons, one
  lighter than `2 m_e`. The private `method` keyword of both functions is
  gone, since nothing is integrated by quadrature.
  Details:
  `docs/followups/done/vector-mediator-gev-vv-positron-and-neutrino-are-zero.md`.
- **`hazma.spectra`'s boost functions accept integer energies.**
  `boost_delta_function`, `double_boost_delta_function` and
  `dnde_boost_array` allocated their output with the dtype of the
  energies passed in, so an integer array returned all zeros.
  `make_boost_function`'s boosted function raised `ValueError` for one.
  All four now compute in floating point, and float inputs give the same
  values as before.

- **The pure-Python thermal averages now integrate past the last channel
  threshold.** The generic fallback in `hazma.relic_density` and
  `VectorMediatorGeV.relic_density` integrated ⟨σv⟩ over
  `z = sqrt(s)/mx` from 2 to `2 + 100/x`, which drops a channel that
  opens beyond that window. For `HiggsPortal(mx=200, ms=550, gsxx=1)`,
  whose only open channel at `stheta = 0` is `S S` at `z = 5.5`, ⟨σv⟩ was
  `0.0` at `x = 30`; at `stheta = 1e-20` it was 99.0% low there and a
  factor 21.6 low at `x = 30.5`. Both sites now take each model's
  `annihilation_thresholds()` and `annihilation_resonances()` and follow
  the rule of the `hazma._core` kernels: the integral runs 100 decay
  lengths `1/x` past the last threshold or resonance, with break points
  at each threshold and at 1, 4, 16 and 50 decay lengths past it. Against
  the parity suite's converged reference, that `HiggsPortal` is now
  within 3.5e-9 for `x` from 0.1 to 300 at `stheta` of 0, 1e-20 and 1e-4.

  Elsewhere the values barely move. At the six `HiggsPortal` and
  `KineticMixing` points of `test/test_relic_density.py`, and at the
  narrow `HiggsPortal(mx=200, ms=550, gsxx=1e-2, stheta=1e-3)`, ⟨σv⟩
  moves by at most 6.3e-8 for `x` from 0.1 to 300 and the semi-analytic
  abundance by at most 9.6e-9. The abundance of the `stheta = 0` and
  `1e-20` model moves by 2.9e-10, because freeze-out lies where the old
  window still reached `S S`. `VectorMediatorGeV.relic_density`'s ⟨σv⟩
  moves by at most 8.2e-10 at `mx = 5 GeV`, `mv = 2 GeV`, for a fixed
  mediator width. A model that defines neither hook keeps the window
  `[2, 2 + 100/x]` and gains only the splits past `z = 2`. Those move its
  ⟨σv⟩ by up to 1.4e-4, and its largest moves are corrections: with both
  hooks hidden, the `HiggsPortal(mx=200, ms=550, gsxx=1, stheta=1e-4)`
  average's worst error falls from 2.6e-5 to 8.3e-8. The `ScalarMediator` and
  `VectorMediator` families define their own `thermal_cross_section` and
  do not move. Details:
  `docs/followups/done/python-thermal-sites-cannot-see-channel-thresholds.md`.

- **The pure-Python thermal averages now bracket mediator resonances
  with quadrature break points.** The generic fallback in
  `hazma.relic_density` and `VectorMediatorGeV.relic_density` split
  their integral only at threshold. QUADPACK's error estimate then
  missed a resonance at isolated `x` and reported convergence anyway.
  For `HiggsPortal(mx=200, ms=550, gsxx=1, stheta=1e-4)`, with a 7 MeV
  resonance, ⟨σv⟩ was 4.0e-4 low at `x = 0.891` and 9.2e-6 low at
  `x = 0.223`. At narrow resonances the error was unbounded: for
  `gsxx=1e-2, stheta=1e-3` (width 7e-4 MeV) ⟨σv⟩ was 16% low at
  `x = 5.818` and lost all but 1.4e-4 of its value at `x = 11.07`, and
  for `KineticMixing(mx=200, mv=550, gvxx=1e-2, eps=1e-3)` it lost all
  but 3.8e-4 at `x = 11.07`. Both sites now take
  each resonance from `annihilation_resonances()` and place break points
  at `m/mx ± (w/mx) 4^k`, which holds ⟨σv⟩ within 1.5e-6 of an
  independently split reference for `x` from 0.1 to 300. Break points
  placed only at the peak, as the `hazma._core` kernels place them,
  fail at narrow resonances. That defect is
  `docs/followups/done/thermal-kernels-miss-narrow-mediator-resonances.md`,
  since repaired in the `hazma._core` kernels as well.

  Away from narrow resonances the semi-analytic `relic_density` barely
  moves. At the six `HiggsPortal` and `KineticMixing` points of
  `test/test_relic_density.py`, the 7 MeV one among them, it moves by at
  most 1.1e-9, and at `VectorMediatorGeV(mx=5 GeV, mv=2 GeV)` by at most
  1.2e-14 for a fixed mediator width. That model's width sums Monte
  Carlo phase-space integrals, so its abundance, about 1.65440e-4,
  varies by 1.3e-6 between runs either way. At the same six points the
  Boltzmann solve at its default `rtol=1e-5`, `atol=1e-3` moves by up to
  2.0e-3, because its adaptive steps amplify even the 1.1e-11 shift ⟨σv⟩
  takes at `HiggsPortal(mx=300, ms=200)`. At `rtol = atol = 1e-9` the
  same solve moves by at most 3.2e-8. At narrow resonances the old
  values were wrong. The semi-analytic abundance falls from 2659 to 935
  for the narrow `HiggsPortal` point and from 6.10 to 1.40 for the
  narrow `KineticMixing` one. For `VectorMediatorGeV(mx=1 GeV, mv=2.75
  GeV)` with `gvxx`, `gvuu` and `gvdd` at 1e-2 and the other couplings
  zero, it now lands between 1.0310 and 1.0325, the run-to-run scatter
  of its width. In three runs that each shared one width between the old
  and new averages, the old abundance sat 8.8e-4, 8.9e-4 and 83% above
  the new one. Models without a resonance integrate exactly as before,
  and the `ScalarMediator` and `VectorMediator` families, which define
  their own `thermal_cross_section`, do not move.
- **The generic thermal average and `VectorMediatorGeV.relic_density`
  now integrate ⟨σv⟩ past `x = 25`.** Both pure-Python
  `thermal_cross_section` sites integrated over `z` from 2 to `50/x`, an
  interval that closes at `x = 25` and inverts above it. They returned
  zero there, or `NaN` for the GeV model, whose cross sections are `NaN`
  below threshold. They also truncated below it: 19% of ⟨σv⟩ was lost at
  `x = 20`, and 24% to 100% at `x = 24`. Freeze-out sits at `x ~ 20`–`30`,
  so both reached `relic_density` directly. Both sites now integrate to
  an upper limit that scales with `1/x`, `2 + 100/x` since the thermal
  kernel entry above.

  `hazma.relic_density.relic_density` moves for any model that supplies
  `annihilation_cross_sections` but no `thermal_cross_section`. At four
  mediator parameter points the semi-analytic abundance moved from
  27.19 to 26.67, and fell from 4.2e-3 to 9.36e-8, from 1.41e-3 to
  6.64e-7, and from 4.1e-3 to 6.25e-9; the Boltzmann solve moves
  likewise. It now matches the Rust scalar kernel to 7.6e-8.
  `VectorMediatorGeV.relic_density` returned `NaN` and now returns a
  value, 1.654e-4 at `mx = 5 GeV`, `mv = 2 GeV`. The `ScalarMediator`
  and `VectorMediator` families define their own `thermal_cross_section`
  and do not move. Details:
  `docs/followups/done/thermal-fallback-upper-limit-collapses-at-x-25.md`.
- **The `e⁺e⁻` line in every mediator positron spectrum now carries one
  positron per decay.** `S/V → e⁺e⁻` is a two-body decay, so the boost
  spreads the rest-frame line into a box `E r β` wide, where
  `r = sqrt(1 − 4 m_e²/m²)` is the electron's rest-frame velocity. The
  shipped box was `pw_ee / (E β)` tall, so it integrated to `pw_ee · r`
  rather than `pw_ee`. It is now `pw_ee / (E r β)`. Inside the line window
  `dnde_decay_s`, `dnde_decay_v` and their `_pt` twins rise by `1/r − 1`
  of the line in every recognised mode string, since each of them adds
  the line; an unrecognised mode still returns `0.0`. That is 3.3e-5 at
  `m = 125` MeV, 8.4e-6 at 250 MeV, 1.7e-6 at 550 MeV and 6.4e-7 at
  900 MeV. The shift grows without bound as `m → 2 m_e`, where the shipped
  height stayed finite. A closed `e⁺e⁻` channel (`pw_ee = 0`) now adds no
  line at all. That changes one point: where the box has no width, at
  `E = m` or exactly at `m = 2 m_e`, `E_e = E/2` returned `NaN` and now
  returns `0.0`. The scalar and vector models'
  `χχ → SS` and `χχ → VV` positron spectra are built on these kernels, so
  they move by the same factor on the line, and so does everything
  downstream of them.
  This was
  [a known issue in 2.2.0 and 2.3.0](docs/followups/done/mediator-positron-line-misses-the-electron-velocity.md).
  The corpus arrays that pinned it stay committed, with 8,912 moved
  positions declared as parity roster entry `C1`. That is the first
  label issued under
  [ADR-0003](docs/adrs/ADR-0003-corpus-repairs-are-declared-deltas.md),
  which now governs corpus repairs made outside a project.

- **The charged pion's neutrino spectrum keeps its muon-decay continuum
  at high boost.** `dnde_neutrino_charged_pion` builds the continuum by
  boosting the muon's neutrino spectrum out of the pion frame, and it
  integrated over the whole boost window `[γE(1−β), γE(1+β)]`. The
  integrand is zero above the muon spectrum's endpoint, 69.7836 MeV in
  the pion frame, and for a boosted pion the window runs hundreds of
  times past it. QUADPACK then sampled only those zeros and returned
  `0.0` as converged. The window now stops at the endpoint. Both
  neutrino rows move, always upward where the continuum had been lost.
  Integrated over energy, the shipped continuum held 94% of its electron
  neutrinos and 89% of its muon neutrinos at `E_π = 10 m_π`, and 21% and
  18% at `E_π = 5` GeV. It now holds all of them at every boost. Pointwise,
  `dnde_neutrino_charged_pion(798.21, 1395.7039)` goes from
  `(8.857e-8, 0, 0)` to `(3.049e-4, 4.737e-4, 0)` MeV⁻¹. Where the
  continuum was not lost, values still move by up to 9.3e-4 relative at
  `E_π = 2 m_π`, because the narrower interval changes how the
  quadrature subdivides. Everything built on this kernel moves with it:
  the N-body neutrino spectra with a charged pion in the final state,
  and the neutrino spectra of `hazma.vector_mediator._gev`. This was
  [a defect 2.3.0 measured without repairing](docs/followups/done/neutrino-pion-continuum-loses-its-quadrature-support.md).
  The corpus arrays that pinned it stay committed, with 430 moved
  positions declared as parity roster entry `C2`, composed with `B5` in
  all six arrays.

- **Both rho photon spectra keep the top of their spectrum at high
  boost.** `dnde_photon_charged_rho` and `dnde_photon_neutral_rho` boost
  the daughter pions' photon spectra out of the rho frame, and they
  integrated over the whole boost window. The integrand is zero above
  the rho's rest-frame photon endpoint, 375.47 MeV for the charged rho
  and 374.63 MeV for the neutral one. Near the lab-frame endpoint only a
  sliver at the bottom of the window survives, and QUADPACK returned
  `0.0` as converged. The window now stops at the endpoint. With the
  charged pion already repaired in 2.3.0, both spectra were exactly zero
  over the top 0.2% of their range at `E_ρ = 1.05 m_ρ`, the top 2.7% at
  `2 m_ρ` and the top 46% at `10 m_ρ`. They now reach the kinematic
  endpoint at every boost. Integrated over energy, the charged rho had
  lost 0.13% of its photon energy at `2 m_ρ` and 35% at `10 m_ρ`, most
  of it the top of the `π⁰ → γγ` box; the neutral rho had lost 0.63% at
  `10 m_ρ`. Both now carry `γ` times their rest-frame photon energy to
  within 1e-6. Pointwise, at `E_ρ = 10 m_ρ` and `E_γ = 6` GeV the
  charged rho goes from `0` to 6.020e-5 MeV⁻¹ and the neutral rho from
  `0` to 7.976e-10 MeV⁻¹. Where the tail was not lost, values still move
  by up to 4.8e-2 relative, because the narrower interval changes how
  the quadrature subdivides. Everything built on these kernels moves
  with them: `hazma.spectra.dnde_photon` with a `"rho"` or `"rho0"`
  final state, and `RHNeutrino`'s `ν ρ⁰` photon spectrum, pointwise by
  up to 9.9e-2 at `m_N = 2` GeV. The rest-frame values, at
  `E_ρ = m_ρ`, do not move. This was
  [a defect 2.3.0 measured without repairing](docs/followups/done/rho-photon-outer-boost-misses-support.md).
  The corpus arrays that pinned it stay committed, with 382 moved
  positions declared as parity roster entry `C3`, composed with `A3` in
  all twelve arrays.

- **`RHNeutrino` positron spectra are no longer zero.**
  `TheoryDec.positron_spectrum_funcs` built its per-channel wrappers in a
  loop whose closures read the loop variables when called, so every
  channel evaluated the last one in `_positron_spectrum_funcs`. For
  `RHNeutrino` that is a three-neutrino decay with no positron, so
  `positron_spectra`, `total_positron_spectrum` and
  `total_conv_positron_spectrum_fn` returned zeros for every channel and
  for the total. Each channel now evaluates its own kernel. For
  `RHNeutrino(500, 1e-3, "e")` at `E = 1, 3.0, 9.1, 27, 83, 250` MeV the
  total goes from zero to
  `(4.75e-5, 4.64e-4, 3.41e-3, 7.64e-3, 6.37e-3, 0)` MeV⁻¹; `e pi`, the
  largest channel, has branching fraction 0.41. `SingleChannelDec` does
  not move, since its only channel is also its last.
  The parity corpus pins no decaying-theory positron spectrum. Details:
  `docs/followups/done/decaying-theory-positron-channels-share-the-last-closure.md`.

- **The φ and η′ photon spectra now carry the direct photon of every
  `X → Y γ` mode.** The tabulated spectra hold only the photons of each
  mode's decay products, so a mode's own photon has to come from a
  monochromatic line. Three modes had none: `φ → π⁰γ` (BR 1.32e-3), and
  `η′ → ρ⁰γ` (29.5%) and `η′ → ωγ` (2.52%). They now sit at 500.795,
  165.129 and 159.111 MeV in the parent's rest frame. The ρ⁰ line is at
  the ρ⁰ pole mass, as the table treats it, although the ρ⁰ is 149 MeV
  wide. For a parent in flight, `dnde_photon_phi` gains 1.32e-3 photons
  per decay, +0.061% of its yield, and `dnde_photon_eta_prime` gains
  0.3202, +8.8%. At rest both return the tabulated continuum alone, which
  carries no line, so their rest-frame values do not move.
  Pointwise at twice the parent mass, `dnde_photon_phi(500, 2038.922)`
  goes from 1.033088e-3 to 1.033849e-3 MeV⁻¹ and
  `dnde_photon_eta_prime(160, 1915.56)` from 8.451172e-3 to 9.012606e-3
  MeV⁻¹. Everything built on these kernels moves with them wherever the
  φ or η′ is in flight: the N-body photon spectra with a φ or an η′ in
  the final state, and the photon spectra of
  `hazma.vector_mediator._gev`. A final state that puts every φ and η′
  exactly at rest, such as `["phi", "phi"]` at `cme = 2 m_φ`, does not
  move. This was
  [a defect 2.3.0 measured without repairing](docs/followups/done/phi-omits-its-direct-pi0-photon-line.md),
  widened to the η′ by the sweep that repair asked for. The corpus arrays
  that pinned it stay committed, with the moved positions declared as
  parity roster entries `C4` (179 positions, composed with `A1+B2`) and
  `C5` (164 positions, composed with `A1+B1` or `A1`).

- **`RHNeutrino`'s `ℓ ρ` channel now carries the charged rho's spectra.**
  `hazma.rh_neutrino`'s `dnde_l_rho` evaluated the `(ℓ, K)` final state,
  so the `ℓ ρ` channel was weighted by the rho's width but shaped like the
  kaon's spectrum, and the charged rho's photon, positron and neutrino
  spectra never reached the model. It now evaluates `(ℓ, ρ)`. Per `ℓ ρ`
  decay with `ℓ = e`, the channel's photon energy goes from 104.2 to
  406.3 MeV at `m_N = 1` GeV and from 453.7 to 1,330.4 MeV at 5 GeV, as
  the rho's `π⁰ → γγ` box replaces the kaon's mostly photon-free modes.
  Its positrons go from 1.111 to 1.000 and its neutrinos from 2.598 to
  5.996 at every mass. The rho carries less momentum than the kaon, so
  the positron and neutrino spectra end lower. At `m_N = 1` GeV the
  channel's branching fraction is 0.246 for `ℓ = e` and 0.229 for
  `ℓ = μ`, and every `RHNeutrino` total moves at 359 or 360 of 400
  log-spaced energies. Per heavy-neutrino decay with `ℓ = e`, the photon
  energy rises from 244.1 to 393.0 MeV, the positrons fall from 1.468 to
  1.440 and the neutrinos rise from 6.65 to 8.33.
  `RHNeutrino(1000, 1e-3, "e").total_spectrum` at 300 MeV goes from
  2.390e-3 to 4.536e-3 MeV⁻¹. The neutrino figures inherit a separate
  defect: `dnde_neutrino_charged_rho` yields twice the neutrinos a
  `ρ± → π± π⁰` decay holds, because the charged and neutral rho neutrino
  tables are swapped
  ([since repaired](docs/followups/done/rho-neutrino-tables-are-swapped.md)).
  The parity corpus pins no `rh_neutrino` spectrum. Details:
  `docs/followups/done/rhn-charged-rho-channel-evaluates-the-kaon.md`.

- **The mediator decay spectra keep the top of their spectrum at high
  boost.** `scalar_mediator_decay_spectrum`, `dnde_decay_v` and the four
  mediator positron spectra boost a rest-frame spectrum into the lab by
  integrating over `cos θ`. Every channel is zero above a rest-frame
  endpoint at or below `m/2`, so near the top of the lab spectrum only a
  forward cone about `1/(2γ²)` wide survives. Over the whole range
  QUADPACK sampled only zeros there and returned `0.0` as converged. The
  integral now starts at the cone's edge, taken from the widest channel
  the mode selects.

  In flight every channel of all three kernels moved:

  - **Tails.** At `m_s = 550` MeV and `γ = 30` the scalar's `mu mu`
    positron spectrum ended at 1.8 GeV and now ends at 15.7 GeV. The
    scalar's photon continua carried 8.1% of their photon energy and now
    carry `γ` times their rest-frame energy to within 2e-6. The positron
    continua carried 48% of their positrons and now carry all of them to
    within 5e-6. At `γ = 10` the losses were 30% and 4%.
  - **Other values.** Short of the lost tails, values move either way
    by up to 0.97 relative. Partly lost tails recover, and elsewhere the
    narrower interval changes how the quadrature subdivides. The largest
    fall, 10.5%, is where 2.3.0 sat 11.6% above an independent
    reference.
  - **Downstream.** Everything built on these kernels moves with them:
    `ScalarMediator`'s `s s` photon and positron spectra, and
    `VectorMediator`'s `v v` and `π⁰ v` spectra. Those channels boost by
    `γ ≈ m_x / m_med`. At `m_x = 5.5` GeV and `m_med = 550` MeV,
    `HiggsPortal`'s `s s` photon energy per annihilation rises 52%, from
    2,273 to 3,460 MeV. `KineticMixing`'s `v v` photon energy rises 13%
    and its positrons 2.4%.
  - **What does not move.** A mediator exactly at rest does not move.
    Neither does any energy whose window already lay inside the support.

  This was
  [a defect 2.3.0 measured without repairing](docs/followups/done/mediator-decay-angular-windows-miss-their-support.md).
  The corpus arrays that pinned it stay committed, with 14,580 moved
  positions in 265 arrays declared as parity roster entry `C6`. Of those
  arrays, 144 are composed with `A3`, `B4` or `A4+C1`.
- **Both mediator `thermal_cross_section` kernels resolve ⟨σv⟩ at large
  `x`.** The scalar and vector kernels integrated over `z` from 2 to
  `max(50/x, 100)` and `max(50/x, 150)`. Above `x ~ 200` the integrand
  sits within a few `1/x` of `z = 2`, so on that fixed interval
  QUADPACK's first nodes all landed in the tail and its error estimate
  missed the peak. Both kernels now integrate to 100 decay lengths `1/x`
  past their last channel threshold, with break points at every
  threshold, at the resonance and at decay lengths past each. The Bessel
  kernel drops at most 3.0e-38 of its integral past that limit. The
  limit has to count from the last threshold: `HiggsPortal(mx=200,
  ms=550, stheta=0)` has only `S S`, which opens at `z = 5.5`, and at
  `x = 30` a limit of `2 + 100/x` returns `0.0`. The generic thermal
  average and `VectorMediatorGeV.relic_density` cannot see channel
  thresholds and move from `2 + 50/x` to `2 + 100/x`; at
  `HiggsPortal(mx=200, ms=550, stheta=1e-4)` the old cut lost 1.2e-7 of
  ⟨σv⟩ near `x = 12`. The entry on channel thresholds above extends
  their window past the last channel that opens.

  - **Vector kernel.** At `KineticMixing(mx=300, mv=200, gvxx=1,
    eps=1e-2)` ⟨σv⟩ falls by 1.1e-4 at `x = 210`, 1.8e-4 at `x = 287`,
    and 1.9e-4 from the `x = 300` clip up, where it saturates. Its
    abundance rises by 2.65e-5 semi-analytically and 2.50e-5 from the
    Boltzmann solve.
  - **Everything else.** At the other five pinned mediator points,
    ⟨σv⟩ moves by at most 1.8e-8 and the abundance by at most 2.1e-8.
    The generic thermal average moves by up to 4.2e-7 at the same six
    points, and by up to 2.4e-6 at isolated `x` where the longer interval
    changes how QUADPACK partitions a resonance that site passes no
    break point for. `relic_density` through it moves by at most 9.3e-9.
    `VectorMediatorGeV.relic_density` does not move at `mx = 5 GeV`,
    `mv = 2 GeV`.

  This was
  [a defect measured while fixing the generic thermal average](docs/followups/done/vector-thermal-kernel-fixed-floor-loses-accuracy-at-large-x.md).
  The corpus arrays that pinned it stay committed. Its six arrays are
  declared as parity roster entry `C7`, composed with `B6`.

### Fixed

- **`f_eff` and `cmb_limit` evaluate for real models on current NumPy.** The
  continuum integrand passed `quad` the one-element array that
  `total_spectrum` returns for a single energy. NumPy 2.5 refuses to convert
  it to a scalar, so there every model's `f_eff`, `f_eff_g`, `f_eff_ep` and
  `cmb_limit` raised `TypeError`. Where the annihilation products deposit no
  energy, as below the electron mass with no photon above 5 keV,
  `cmb_limit` returns `inf` rather than raising `ZeroDivisionError`.
- **`hazma.limits.CMBLimit` constrains models.** Its `_constrain` passed
  `x_kd` where `f_eff` expected a model and raised `AttributeError`, and its
  private copy of the deposition fold squared the recombination velocity
  twice. `CMBLimit` now calls the model's own `cmb_limit`, `f_eff`, `f_eff_g`
  and `f_eff_ep` with its `x_kd` and `p_ann`.

## [2.3.0] — 2026-09-24

**This release repairs nine of the twelve numerical defects 2.2.0 listed
under `Known issues`, and every one of them moves published numbers.**
Delivered as the `parity-pinned-defect-repair` project
([`projects/parity-pinned-defect-repair/PLAN.md`](projects/parity-pinned-defect-repair/PLAN.md)),
whose roster holds ten defects. The tenth, `B4` (the scalar mediator's
decay FSR, a factor of 2 low), shipped in 2.2.0. No public name,
signature, keyword, return shape or documented unit changes, which is
why a release that moves this many numbers is `minor`
([`docs/versioning.md`](docs/versioning.md)). If you have published a
result that reads any spectrum or cross section in the table below,
recompute it. **Start with `relic_density`**: it is the one quantity
here that is not a spectrum, and at the model points the test suite
pins it moves by as much as −99.9%.

| Roster | What moves | Measured shift | Corpus values moved |
| --- | --- | --- | --- |
| `B6` | both mediator `thermal_cross_section` implementations, and `relic_density` through them | ⟨σv⟩ was wrong by up to 100% (per-block medians 7.2e-6 to 8.1e-2). Over the six pinned model points `relic_density` moves −91.85% to +2.04% (semi-analytic) and −99.88% to +2.40% (Boltzmann) | 539 of 570 |
| `A1` | the seven tabulated photon spectra (`eta`, `eta_prime`, `omega`, `phi`, three kaons) | the sign depends on the regime. One part in 1e12 above rest they fall from a median 9,768x too high. In flight they rise, by a median 3.3% at `γ = 1.05`, 0.22% at `γ = 2` and 7.1e-5 at `γ = 10`, and by at most 98.7% | 4,154 of 10,045 |
| `A3` | `dnde_photon_charged_pion`, both rhos, and the mediator decay photon spectra | `dnde_photon_charged_pion(900, 1396)` goes from 0 to 3.585860e-7 MeV⁻¹; at most 2.540805e-5 MeV⁻¹ on grids up to a 5 GeV parent | 6,359 |
| `A4` | `dnde_positron_muon` and every positron spectrum built on it | a factor of up to `N² = 1.000374206647938` (+0.0374%), exactly `N²` wherever the muon is the only contributor. The Michel spectrum now integrates to 1 (it was 0.999626) | 21,975 |
| `B1` | `dnde_photon_eta_prime` | the yield rises by exactly `BR(η′ → γγ) = 0.02307` photons per decay at any boost; pointwise from 7.7e-4 up to a factor of 2 | 189 |
| `B2` | `dnde_photon_phi` | the yield does not change (0.013092 per decay); both lines move, 656.942 → 362.519 MeV and 959.646 → 59.815 MeV in the φ rest frame | 305 |
| `B3` | both rho photon spectra at exactly `E_ρ = m_ρ` | each nonzero value is multiplied by `E_γ` in MeV | 350 |
| `B5` | the electron-neutrino row of `dnde_neutrino_charged_pion` | it loses exactly `BR(π → e ν_e) = 1.230e-4` per pion (0.0123%); pointwise the drop is about 5e-5 on the plateau and a factor of 2 above the muon-decay continuum | 215 |
| `A2` | `dnde_photon_muon` at rest | 0.254 MeV of support is restored, adding a net 5.445e-8 photons per decay; at most 5.336e-7 MeV⁻¹ | 4 |

A parent **exactly at rest** is unaffected by `A1`, `B1`, `B2` and `B5`,
and a pion exactly at rest is unaffected by `A3`. A rho at rest is not,
because its daughter pions are in flight. `A2` and `B3` act *only* at
rest. "Corpus values moved" counts positions
in hazma's parity corpus (`test/parity/data/`), which still holds the
pre-repair arrays from 2.1.0. Each repair declares the positions it
moves in `test/parity/deltas.py` and checks them against an independent
oracle, and every other position is still held to its original stored
value. Each entry below gives the per-function detail.

Three of 2.2.0's known issues remain open:
[the scalar elastic cross sections' cancellation](docs/followups/todo/scalar-elastic-cross-sections-cancel-in-atan-difference.md),
[the mediator positron line's missing electron velocity](docs/followups/done/mediator-positron-line-misses-the-electron-velocity.md),
and [the vector cross sections' `TypeError` at `e_cm = 2 m_x`](docs/followups/todo/vector-cross-sections-raise-at-the-two-mx-threshold.md).
The repairs also surfaced three new defects, which this release does not
fix:
[the rho's outer boost can miss its support](docs/followups/done/rho-photon-outer-boost-misses-support.md),
[the charged pion's neutrino continuum loses its quadrature support](docs/followups/done/neutrino-pion-continuum-loses-its-quadrature-support.md),
and [the φ omits its direct `φ → π⁰γ` line](docs/followups/done/phi-omits-its-direct-pi0-photon-line.md).

The release carries one change from outside that project: the first
entry under `Changed`, the vector mediator's `mu mu` positron channel.

### Changed

- **The vector mediator's `mu mu` positron channel now returns positrons.**
  `VectorMediatorPositronSpectra.dnde_pos_mumu`, which `VectorMediator`
  and `KineticMixing` use for the `"mu mu"` entry of `positron_spectra`
  and `total_positron_spectrum`, called `dnde_photon_muon` instead of
  `dnde_positron_muon`, so the channel carried the radiative muon-decay
  photon spectrum. Integrated from the electron mass to `e_cm / 2`, it
  held 0.062 positrons per annihilation at `e_cm = 1.05 × 2 m_mu`, rising
  to 0.085 at `e_cm = 1000` MeV. It now holds one positron per
  `mu+ mu-` pair, as `ScalarMediator`'s channel does. The old and
  new spectra differ in shape, so no constant factor relates them. The legacy
  channel counts positrons only and carries no factor of two, unlike the
  GeV model in `hazma.vector_mediator._gev`, which counts both charges.
  The parity corpus does not pin this channel.

- **The muon positron spectrum now integrates to one positron per
  decay.** `dnde_positron_muon` multiplies the Michel spectrum by its
  normalization `N = 1.0001870858234163` where it divided by it, so every
  nonzero value rises by exactly `N² = 1.000374206647938` (+0.0374%), at
  rest and in flight; the integral moves from 0.999626 to 1. The change
  is a constant factor, so spectral shapes and ratios do not move and
  absolute rates do. It reaches every spectrum built on the muon's:
  `dnde_positron_charged_pion` (up to the same factor, less where the
  `π → e ν` line contributes; a pion exactly at rest still returns zero),
  `dnde_positron` for final states containing a muon or charged pion,
  both mediator models' positron spectra (the `mu mu`, `pi pi` and total
  channels, not `e e`), and anything computed from those spectra. That
  includes `SingleChannelAnn` with `fs="mu mu"`, whose positron spectrum
  rises by exactly `N²`, and `KineticMixingGeV`, whose `mu mu` channel
  rises by exactly `N²` and whose total rises by at most that factor,
  inside the total's Monte Carlo run-to-run noise.
  The tabulated meson positron spectra and every neutrino spectrum are
  unchanged. Task 10 moves 21,975 corpus values across six cases,
  reproducing Task 2's patched-Cython capture bit for bit for the muon
  on the capturing platform (within 6.8e-12 relative on Linux) and
  within 6.4e-12 relative for its consumers, with the stored arrays
  and their tolerances unchanged.
  Details: `projects/parity-pinned-defect-repair/task-notes/task-10-positron-muon-norm.md`.

- **Rho photon spectra at rest now return the daughter spectrum.**
  `dnde_photon_charged_rho` and `dnde_photon_neutral_rho` remove the
  erroneous boost-integrand factor `1/E_gamma` at exactly
  `E_rho = m_rho = 775.26 MeV`. Relative to the preceding implementation,
  every nonzero rest value is multiplied by the photon energy in MeV;
  for example, values at 13, 50, 200 and 300 MeV gain factors of
  13, 50, 200 and 300. All other parent energies are unchanged.
  The generic `dnde_photon` spectrum for two rho particles inherits
  this correction exactly at production threshold; the measured
  `1.05` and `2` times threshold grids are unchanged. Task 9 changes
  350 corpus values, composing with the earlier pion repair while
  preserving the stored arrays and their tolerances. The separate rho
  outer-boost support defect remains open.
  Details: `projects/parity-pinned-defect-repair/task-notes/task-9-rho-rest-frame.md`.

- **Charged-pion photons now retain their forward cone.** The angular
  integral follows the physical support, including the electron
  radiative channel's final sliver. At a pion energy of 1396 MeV,
  `dnde_photon_charged_pion(900, 1396)` changes from zero to
  3.585860e-7 MeV^-1. Across 2,001-point logarithmic grids from
  0.01 MeV to 1.01 times the parent energy, the largest measured change
  is 2.540805e-5 MeV^-1 at a 5 GeV parent. The pion rest spectrum is
  unchanged. Rho and mediator decay spectra inherit the correction;
  the generic two-pion spectrum and scalar/vector pion-decay channels
  move by up to 2.230014e-6 MeV^-1 on a 301-point grid at
  `cme = 2792 MeV`, while their production-threshold grids are unchanged.
  The separate rho outer-integral support defect remains open.
  Details: `projects/parity-pinned-defect-repair/task-notes/task-8-charged-pion-cone.md`.

- **The muon photon spectrum at rest now reaches its kinematic endpoint.**
  `dnde_photon_muon` restores 0.254263793 MeV of support up to
  52.827951570 MeV, adding a net 5.44538e-8 photons per decay. The largest
  pointwise change is approximately 5.33561e-7 MeV^-1. The analytic
  approximation remains signed in the last 0.0197755 MeV, reaching
  -6.43368e-9 MeV^-1; the public docstring now states this limitation.
  Retaining that tail keeps the rest and boosted formulas consistent.
  Muons in flight are unchanged. `hazma.spectra.dnde_photon` inherits
  the correction for two muons exactly at production threshold
  (`cme = 2 m_mu`); above threshold both are in flight and do not move.
  The six candidate composed corpus cases are unchanged. Details:
  `projects/parity-pinned-defect-repair/task-notes/task-7-photon-muon-endpoint.md`.
- **Both φ photon lines sat at the daughter meson's energy instead of the
  photon's, and `dnde_photon_phi` moves.** In the two-body decay
  `X → Y γ` the photon carries `(M² − m²) / (2 M)` and the meson
  `(M² + m²) / (2 M)`; the two sum to `M`. The φ kernel used the meson's
  expression for both of its lines and then boosted the result as a
  photon energy. In the φ rest frame `φ → ηγ` sat at 656.942 MeV where
  362.519 belongs, a factor of 1.81, and `φ → η′γ` at 959.646 MeV where
  59.815 belongs, a factor of 16.0 — the second putting 94% of the φ's
  whole rest mass into a photon that carries 5.9% of it. Both now sit at
  `(M_φ² − m²) / (2 M_φ)`. **This relocates a feature rather than
  rescaling the spectrum: the yield is unchanged at
  `BR(φ → ηγ) + BR(φ → η′γ) = 0.013092` photons per decay** — a boosted
  δ-function integrates to its own weight wherever it sits — so a band
  containing the old line and not the new one loses that yield outright,
  a band containing neither does not move, and no downstream result can
  be corrected by a constant factor. Pointwise on a 601-point grid over
  `1 ≤ E_γ ≤ 5 M_φ`, 331 of 601 values move at `E_φ = 1.5 M_φ` and 474 at
  `E_φ = 5 M_φ`, most of them up; a φ **exactly** at rest is unaffected,
  because that branch adds no line. `hazma.spectra.dnde_photon` inherits
  both halves: it moves for a final state whose φ is in flight, and not
  at the production threshold `cme = Σm`, where the φ is at rest — so
  `dnde_photon(E, 2 M_φ, ["phi", "phi"])` is bit-identical across this
  change while `dnde_photon(E, 2.5 M_φ, ["phi", "phi"])` moves at 98 of
  201 grid points. `dnde_photon_omega`, whose two `ω → Y γ` lines were
  always the photon's, does not move, and neither do the five other
  tabulated photon spectra. Details:
  `docs/followups/done/phi-photon-lines-use-the-daughter-meson-energy.md`.
- **The η′'s two-photon line carried one photon per decay instead of
  two, and `dnde_photon_eta_prime` rises.** Five tabulated photon spectra
  add a monochromatic line on top of a CSV continuum, and for the four
  whose mode is `X → γγ` the line's weight is `2 BR`, because two photons
  leave the decay. The η′ shipped a bare `BR`; the η, `K_L` and `K_S` did
  not. The weight is now `2 BR(η′ → γγ)` like its three siblings.
  **The yield rises by exactly `BR(η′ → γγ) = 0.02307` photons per decay,
  at every boost** — a boosted δ-function integrates to its own weight —
  which is 0.603% of the repaired total of 3.829 photons per decay
  integrated over `1e-3 ≤ E_γ ≤ E_η′` at `E_η′ = 2 M_η′`. All of it lands
  in the line, at `M_η′/2 = 478.89` MeV in the η′ rest frame and spread
  across that energy's boosted window otherwise, so a band excluding it
  does not move at all; the continuum is unchanged. An η′ **exactly** at
  rest is unaffected, because that branch adds no line. Pointwise the
  rise runs from 7.7e-04 to a factor of two, the latter where the line
  was the whole spectrum. `hazma.spectra.dnde_photon` moves for a final
  state whose η′ is in flight, and not at the production threshold,
  where the η′ is at rest. `dnde_photon_eta`, `dnde_photon_long_kaon` and
  `dnde_photon_short_kaon` — whose weights were already right — do not
  move, and neither do `dnde_photon_omega` or `dnde_photon_phi`, whose
  `X → Yγ` lines are correctly un-doubled. Details:
  `docs/followups/done/eta-prime-two-photon-line-missing-factor-two.md`.
- **The boost integral mis-covered its window at both ends, and all seven
  tabulated photon spectra move.** `hazma.spectra.dnde_photon_eta`,
  `dnde_photon_eta_prime`, `dnde_photon_omega`, `dnde_photon_phi`,
  `dnde_photon_charged_kaon`, `dnde_photon_long_kaon` and
  `dnde_photon_short_kaon` boost a tabulated rest-frame spectrum by
  integrating it over the window the boost opens. Two errors in that
  coverage, both now repaired. Its interior trapezoid ran to an exclusive
  upper index while the upper partial-cell term began at the inclusive
  one, so one whole cell was covered by nothing — and under the clamp
  that applies when the window reaches past the table, the table's final
  row contributed to no term at all. Where **both** bounds fell inside a
  single cell the two partial-cell terms overlapped instead, covering
  about two whole cells rather than the sliver between the bounds; that
  over-count is `cell width / window width` and diverges as the parent
  slows. **The sign therefore splits by regime rather than being
  uniform.** Near threshold the spectra were far too high and now
  converge: at a parent one part in 1e12 above rest they returned 6,500x
  to 33,000x their own rest-frame value at `E_γ = m/10`, and now agree
  with it to better than 1% over `E_γ` from `m/20` to `3m/10`. Away from
  threshold they were slightly low and now rise — over the 10,045 values
  the parity corpus pins, by a median 3.3% at `γ = 1.05`, 0.22% at
  `γ = 2` and 7.1e-5 at `γ = 10`, and by up to 98.7%. In total 4,154 of
  those 10,045 values move. A parent **exactly** at rest is unaffected:
  all seven kernels short-circuit to the rest-frame spectrum before the
  integral, so it never runs at `β = 0`. `hazma.spectra.dnde_photon` and
  every model `total_spectrum` inherit that: they move for a final state
  whose parent is in flight, and not at the production threshold, where
  it is at rest. Details:
  `docs/followups/done/boost-integral-drops-last-interior-cell.md`.
- **The charged pion's prompt `π → e ν` neutrino line was counted twice.**
  `hazma.spectra.dnde_neutrino_charged_pion` summed two contributions that
  were meant to partition the pion's decay modes, and both carried the
  boosted `π → e ν_e` line, so the electron-neutrino row shipped
  `2 BR(π → e ν_e)` where physics wants one. The muon row was never
  affected — the `π → e ν_e` half writes nothing there. The line now comes
  from that half alone. **Only the electron-neutrino row moves, and only
  downward.** Integrated, the yield falls by exactly
  `BR(π → e ν_e) = 1.230e-4` neutrinos per pion, 0.0123% of the row.
  Pointwise the drop is about 5e-5 relative on the plateau where the
  muon-decay continuum dominates, and **exactly a factor of two** at
  energies above that continuum's support, where the doubled line was the
  whole spectrum — at `E_π = 1000` MeV that band runs from 692 to 994 MeV.
  A pion exactly at rest is unaffected: that branch drops both prompt
  lines already. `hazma.spectra.dnde_neutrino` moves for any final state
  containing a charged pion. Details:
  `docs/followups/done/neutrino-pion-electron-line-counted-twice.md`.
- **Both mediator `thermal_cross_section` implementations now converge,
  and `relic_density` moves with them — by up to two orders of
  magnitude.** ⟨σv⟩ was computed by a quadrature that never subdivided:
  `scipy.integrate.quad` was given neither `epsabs` nor `epsrel`, and its
  default `epsabs` of 1.49e-8 is twenty decades above an integral of
  order 1e-27, so QUADPACK met the absolute criterion on its first
  Gauss–Kronrod pass and returned its initial three-interval partition
  unrefined. Measured against scipy's own QUADPACK at `epsrel = 1e-12`
  over the 570 points the parity corpus pins, the shipped ⟨σv⟩ was wrong
  by **up to 100%** — at the two closed-resonance model points it
  retained none of the true value — with per-block median errors from
  7.2e-6 to 8.1e-2. Freeze-out abundance goes as 1/⟨σv⟩, so
  `relic_density` for any `ScalarMediator`- or `VectorMediator`-family
  model moves too: over the six model points `test/test_relic_density.py`
  pins, between **−99.9% and +2.4%**. If you have published a relic
  density, a thermally averaged cross section, or a coupling solved for
  by matching one, recompute it.

  The repair passes `epsabs = 0` at all four affected call sites — both
  Rust kernels plus `hazma.relic_density._thermal_functions` and the GeV
  vector model's own implementation, neither of which was ever ported —
  and raises the two kernels' subdivision limit from 50 to 100, without
  which the criterion they now bind to could not be reached at 33 of the
  540 corpus positions. Converged values cost more: one
  `thermal_cross_section` call goes from 4.6–48 µs to 21–136 µs, and six
  `relic_density` model points solved both ways from 1.31 s to 5.4 s.
  This was
  [a known issue in 2.2.0](docs/followups/done/thermal-cross-section-quadrature-never-converges.md);
  the corpus arrays that pinned it stay committed, with the moved
  positions declared as roster entry `B6` of
  [`projects/parity-pinned-defect-repair`](projects/parity-pinned-defect-repair/PLAN.md).

## [2.2.0] — 2026-09-06

**Hazma's compiled layer is now Rust.** The twenty Cython extension
modules are gone, replaced by a single abi3 extension, `hazma._core`,
built by [maturin](https://www.maturin.rs/); no `.pyx`, no `.pxd`, and no
transpiler remain in the tree. Wheels are tagged `cp310-abi3` — one per
platform, valid on every CPython from 3.10 onward, instead of one per
(CPython, platform) pair — and a source build now needs a Rust toolchain
on `PATH` rather than Cython, NumPy and SciPy build-time headers. The
port changes no signature it touched: all 41 compiled entry points keep
their module paths, names, keyword arguments, return shapes and units.
Two public names are removed, but by Phase 00's dead-code purge rather
than by the port — see `Removed`. Delivered as the `cython-to-rust`
project
([`projects/cython-to-rust/PLAN.md`](projects/cython-to-rust/PLAN.md)).

**Two public names are gone, and neither removal can break working
code.** `hazma.gamma_ray` could not be imported in any released version,
and `hazma.deprecated.rambo` shipped an import-time warning naming
`hazma.phase_space` as its replacement. Both meet the reachability
carve-out in [`docs/versioning.md`](docs/versioning.md), which is why a
release that removes two public names is `minor`; check your imports
against `Removed` before upgrading anyway.

**Two physics repairs move published numbers, and neither comes from the
port.** The scalar mediator's decay photon spectrum was a factor of 2 low
in FSR since 2018 and is now correct — photon yield per scalar decay
rises 1.7%–2.9%, and pointwise by up to a factor of two where FSR is the
only open channel. The two-body threshold repair changes
`cross_section_prefactor` near threshold and makes the below-threshold
region NaN. Both are under `Changed`; **read them before reusing a
published `ScalarMediator` result.**

**The port itself changes no number by more than roundoff.** Of the 41
compiled entry points it moved, 27 reproduce 2.1.0 **bit-for-bit** and
the other 14 move by at most **5.4e-12** relative — see the table under
`Changed`. That table measures the port alone; where an entry point also
appears in a repair above, the repair is much the larger move.

**Read `Known issues` before upgrading a published analysis.** Porting
each kernel meant stating what it computes precisely enough to check, and
that surfaced twelve live numerical defects that hazma 2.1.0 already had.
This release **reproduces all twelve deliberately** — a port that quietly
changed numbers would have had no way to prove it changed only the ones
it meant to — so no result moves because of them here. Several of them do
affect published numbers, one by percent-level amounts across the whole
freeze-out region, and two change the *shape* of a spectrum rather than
its normalization.

### Added

- **`hazma.utils.two_body_momentum(cme, m1, m2)` — the common
  center-of-mass three-momentum of a two-body state, in MeV.** Evaluates
  the factored form of the Källén polynomial with the heavier mass
  subtracted first, which is algebraically identical to
  `sqrt(kallen_lambda(cme**2, m1**2, m2**2)) / (2 * cme)` but does not
  cancel at threshold. Broadcasts over `cme` and the masses. This is now
  the single definition of that momentum inside hazma; see `Changed`
  below for the values it moves.

- **`hazma.spectra.dnde_photon_fsr` — exact FSR photon spectra from a
  user-supplied squared matrix element.** The maintained replacement for
  the removed `hazma.gamma_ray.gamma_ray_fsr` (cython-to-rust ADR-0003),
  designed per [`docs/adrs/ADR-0001`](docs/adrs/ADR-0001-fsr-generator-takes-both-matrix-elements.md)
  and resolving
  [`docs/followups/done/msqrd-driven-fsr-generator.md`](docs/followups/done/msqrd-driven-fsr-generator.md).
  The caller supplies the squared matrix elements of both the radiative
  and the non-radiative process; every initial-state factor cancels in
  the ratio, so there is no rate float, no `isp_masses`, and no
  decay/annihilation branch. A two-body non-photon final state is
  integrated by deterministic Dalitz-strip quadrature; higher
  multiplicities run seeded RAMBO Monte Carlo at the reduced invariant
  mass, built on `hazma.phase_space`. Returns the new
  `hazma.spectra.FSRSpectrum` NamedTuple `(dnde, error)` in MeV⁻¹, with
  the one-sigma integration error a first-class output. Validated in
  `test/spectra/test_dnde_photon_fsr.py` against exact tree-level matrix
  elements (numerical Dirac traces / scalar QED) pinned to the analytic
  mediator-model spectra `dnde_xx_to_v_to_ffg`, `dnde_xx_to_s_to_ffg`,
  and `dnde_xx_to_v_to_pipig` at `rtol=1e-5`, plus Ward-identity,
  soft-photon, Altarelli-Parisi, and flat-matrix-element phase-space
  checks.

### Removed

- **`hazma.gamma_ray` — the whole module.** It could not be imported in
  any released version — `hazma/gamma_ray.py` opened with
  `from hazma import rambo`, and `hazma/rambo.py` is in no released tag —
  so no working user code depended on it, which is the other half of the
  reachability carve-out in
  [`docs/versioning.md`](docs/versioning.md). Decided in
  [`projects/cython-to-rust/adrs/ADR-0003`](projects/cython-to-rust/adrs/ADR-0003-remove-gamma-ray-module.md).
  Both public functions have a named replacement, **neither a drop-in**:
  - `gamma_ray_decay` → `hazma.spectra.dnde_photon`, the live n-body
    path over `hazma.phase_space`. Argument order and keywords differ,
    and it includes FSR by default (`include_fsr=True`).
  - `gamma_ray_fsr` → `hazma.spectra.dnde_photon_fsr` (see `Added`
    above). It takes the non-radiative squared *matrix element* rather
    than a rate float, and has no `isp_masses`.

- **`hazma.deprecated.rambo`.** The last module under
  `hazma/deprecated/`, superseded by the pure-NumPy `hazma.phase_space`
  it already warned users toward on import. That warning shipped in
  2.1.0 and named the replacement, which is what puts this removal under
  the reachability carve-out in
  [`docs/versioning.md`](docs/versioning.md) rather than in `major`; the
  package is now empty.

- **The `hazma._gamma_ray` and `hazma._phase_space` Cython extensions**
  (private, never re-exported, and the only C++ in the tree) and the
  never-built `hazma/rh_neutrino/_rh_neutrino_fsr_four_body.pyx`. This cut
  the extension count from 25 to 20 before the Rust port took it the rest
  of the way to one; see `Changed`. No public value changes: every
  compiled-backed public entry point is bit-for-bit identical across the
  deletion (159 arrays over `np.logspace(-2, 3, 200)` MeV).

- **The Cython build machinery, and with it the build-time dependency on
  Cython, NumPy and SciPy.** `setup.py`, `MANIFEST.in`, `setup.cfg`'s
  `[aliases]` section, `requirements.txt` and the `Dockerfile` are
  deleted; `pyproject.toml` is the only build entry point and
  `[build-system] requires` is `["maturin>=1.5,<2.0"]`. The now-empty
  private `hazma/_utils/` package is deleted too — it held only Cython
  headers. Nothing public imported any of it.

### Changed

- **The scalar mediator's decay photon spectrum was a factor of 2 low
  in FSR.** The rest-frame `e⁺e⁻γ`, `μ⁺μ⁻γ` and `π⁺π⁻γ` coefficients of
  `scalar_mediator_decay_spectrum` (the kernel behind
  `ScalarMediator.dnde_ss`, the `s s` channel of `χχ → SS`) returned half
  the pair-summed spectrum, at every energy, since the file was written
  in 2018; the annihilation-side `dnde_xx_to_s_to_ffg` /
  `dnde_xx_to_s_to_pipig` and the vector mediator's decay kernel were
  right. Both coefficients are now doubled and pinned against those
  closed forms and against the Altarelli-Parisi pair limit. The `s s`
  spectrum's FSR components **double**; its meson- and muon-decay photons
  and the `γγ` line do not move. Photon yield per scalar decay rises by
  1.7% to 2.9% with the couplings in `test/parity/cases.py`, and
  pointwise by up to a factor of two at energies where FSR is the only
  open channel. A decaying scalar and a decaying vector of the same mass
  now give the same `e⁺e⁻` FSR to within a percent. Details:
  `docs/followups/done/scalar-decay-fsr-half-normalized.md`.

- **Two-body kinematics near threshold move; everything else moves by
  roundoff at most.** `hazma.utils.cross_section_prefactor` and the
  two-body branches of `hazma.phase_space` (`Rambo.cross_section`,
  `Rambo.integrate`, `TwoBody.integrate`) and `hazma.deprecated.rambo`
  built the incoming momentum as
  `sqrt(kallen_lambda(cme**2, m1**2, m2**2)) / (2 * cme)`. The Källén
  polynomial sums four terms of size `cme**4` that cancel to zero at the
  threshold `cme = m1 + m2`, so close to threshold the result was
  dominated by roundoff. All of these now call the new
  `hazma.utils.two_body_momentum`, whose factored form has no such
  cancellation. Measured over 21 mass pairs from {e, μ, π⁰, π±, K±, p},
  `cross_section_prefactor` moves by ≤2e-15 relative at
  `cme ≥ 1.1 ×` threshold (≤5e-16 at `≥ 2 ×`), 2.0e-13 at `1.01 ×`, 1.3e-8 at
  `1 + 1e-6`, and 1.3e-4 within 1e-10 of threshold; `TwoBody.integrate`
  moves by ≤4e-15 at `1.01 ×` threshold and 2.7e-9 at `1 + 1e-10`. The
  new values are the accurate ones — relative error against an
  exact-rational reference is ≤4.4e-16 everywhere, where the old form
  reached 4.0e-2 within 1e-12 of threshold. **Three behavior changes at
  the edges of the physical domain:** (1) exactly at threshold `cross_section_prefactor`
  now returns `+inf` (the physical divergence of the flux factor as the
  relative velocity vanishes) rather than a large finite number; (2) for
  unequal masses, where `m1 + m2` rounds, the threshold is now resolved
  to the last bit, so a `cme` that rounds just below it returns NaN
  instead of a plausible-looking number; and (3) **the whole
  below-threshold region is now NaN.** `kallen_lambda` is negative only
  *between* its two roots `|m1 - m2|` and `m1 + m2`, and turns positive
  again below the lower one, so for `cme < |m1 - m2|` the old form
  returned a finite, physically meaningless momentum — for example
  `two_body_momentum(1.0, 10.0, 1.0)` would have given `48.98979…` and
  `cross_section_prefactor(10.0, 1.0, 1.0)` `0.005103…`, despite a
  threshold of 11. Both are NaN now. Every current caller integrates by
  Monte Carlo with a percent-level statistical error and none evaluates
  below threshold, so no published result is affected. Resolves
  [`docs/followups/done/cross-section-prefactor-threshold-cancellation.md`](docs/followups/done/cross-section-prefactor-threshold-cancellation.md).

- **Every compiled spectrum and cross section is now computed in Rust,
  and 27 of the 41 entry points return the identical double.** The
  fourteen that move are listed below with the worst relative shift
  measured against the values 2.1.0 produced, over the reference grids in
  `test/parity/cases.py` on the platform they were captured on
  (macOS/arm64). Each figure is the largest single-value disagreement
  anywhere in that entry point's grid, not a typical one; the median
  value in every case is unchanged bit-for-bit.

  | Entry point | Worst relative shift | Cause |
  | --- | --- | --- |
  | `scalar_mediator_decay_spectrum` | 5.3e-12 | boost quadrature |
  | `dnde_decay_s`, `dnde_decay_s_pt` (positron) | 2.3e-12 | boost quadrature |
  | `dnde_decay_v`, `dnde_decay_v_pt` (positron) | 1.5e-12 | boost quadrature |
  | `dnde_decay_v`, `dnde_decay_v_pt` (photon) | 1.2e-12 | boost quadrature |
  | `hazma.spectra.dnde_photon_charged_rho` | 1.5e-13 | boost quadrature |
  | `VectorMediator.thermal_cross_section` | 2.1e-14 | Bessel-`K` prefactor |
  | `hazma.spectra.dnde_positron_charged_pion` | 5.5e-15 | quadrature |
  | `hazma.spectra.dnde_photon_neutral_rho` | 3.2e-15 | boost quadrature |
  | `ScalarMediator.thermal_cross_section` | 3.1e-15 | Bessel-`K` prefactor |
  | `hazma.spectra.dnde_photon_charged_pion` | 2.6e-15 | quadrature |
  | `hazma.spectra.dnde_neutrino_charged_pion` | 9.7e-16 | quadrature |

  The four mediator decay entry points are what
  `ScalarMediator`/`VectorMediator` (and their `HiggsPortal`,
  `HeavyQuark`, `KineticMixing` and `QuarksOnly` subclasses) call from
  `total_spectrum`, `spectra`, `total_positron_spectrum` and
  `positron_spectra`; each `_pt` twin is bit-for-bit identical to its
  array form. **"Quadrature" means one specific thing:** hazma no longer
  calls `scipy.integrate.quad`, which binds Fortran QUADPACK, but an
  in-tree Rust translation of the same netlib QUADPACK routines. It is
  the same algorithm reaching a different-by-one-bit interval-bisection
  decision, not a different method — established by driving the boost
  integrand to a constant, at which point every mediator channel agrees
  with 2.1.0 **to within one ulp**. The remaining 27 entry points — the
  seven tabulated meson photon spectra, both muon spectra, the neutral
  pion, the neutrino muon, and all 16 mediator cross sections other than
  the two ⟨σv⟩ above — are bit-for-bit identical.

  This is a *tightening*, not a loosening: the parity suite's tolerance
  budgets were narrowed for all fourteen of these entry points on the
  measurements above and widened for none, and neither of the two
  as-ported opening budgets (`QUAD` at 1e-8, `NESTED` at 1e-6) is claimed
  by any entry point any more.

- **Four behavior changes at invalid or degenerate inputs.** No valid
  call is affected by any of them.
  1. The seven tabulated meson photon spectra return `NaN` for a `NaN`
     photon energy where they raised `IndexError`, and raise `ValueError`
     for a `NaN` parent energy where they raised `AssertionError`. Cython
     `assert`s became unconditional raises across the port; every
     exception the old code raised *explicitly* keeps its type.
  2. The array-argument mediator decay spectra (`dnde_decay_v`,
     `dnde_decay_s` and their positron twins) raise `ValueError` rather
     than `TypeError` for a scalar energy, and now accept a `list` where
     they refused one. The Python wrappers dispatch a scalar to the `_pt`
     form, so no working call reaches either path.
  3. Two `TypeError` messages lost their Cython wording, which advised
     `use 'cython.cpow(True)'` — a compiler directive that no longer
     exists. Raised at the degenerate masses `e_cm = 2 m_x`, `m_s = 2 m_l`
     and `m_v = 2 m_π`; the type is unchanged.
  4. The mediator decay spectra no longer emit `scipy`'s
     `IntegrationWarning`. The Cython discarded the error estimate the
     warning refers to, so no value ever depended on it.

- **Packaging: one abi3 wheel per platform, built by maturin.** A release
  publishes two wheels (`cp310-abi3` for macOS arm64 and manylinux
  x86_64) plus an sdist, replacing a ten-wheel matrix of cp310–cp314 ×
  two platforms. The sdist carries `hazma/` and `rust/` only — 264 files
  against 2.1.0's 415 — and building from it requires `cargo` on `PATH`,
  because `pip` cannot install a Rust toolchain for you. Windows and
  linux-aarch64 wheels are still not built; see
  [`docs/followups/todo/wheels-for-aarch64-and-windows.md`](docs/followups/todo/wheels-for-aarch64-and-windows.md).

### Fixed

- **The mediator positron spectra no longer return `NaN` at exactly
  0.510998928 MeV.** At that one positron energy — the legacy electron
  mass, and the first abscissa of the shipped positron tables — every
  continuum mode of `dnde_decay_s`, `dnde_decay_v` and their `_pt` twins
  returned `NaN`, because the C compiler contracted
  `sqrt(eng_p*eng_p - me*me)` into a fused multiply-add whose radicand
  rounds negative by 1.45e-17. The port keeps the fused spelling and
  clamps the radicand at zero, which moves that single double from `NaN`
  to `0.0` — the value both of its neighbors already returned — and no
  other energy's arithmetic. Resolves
  [`docs/followups/done/positron-spectrum-nan-at-legacy-electron-mass.md`](docs/followups/done/positron-spectrum-nan-at-legacy-electron-mass.md).

### Known issues

Twelve defects that hazma 2.1.0 already had, found while porting and
**reproduced here rather than repaired**. None is new in 2.2.0 and none
changes a number relative to 2.1.0. The FSR repair under `Changed` is
not one of them — it was found after the port closed and repaired
through the declared-delta mechanism, which is what lets a fix land
without dissolving the parity evidence. Each is tracked in
[`docs/followups/todo/`](docs/followups/todo/) and most are sequenced for
repair in
[`projects/parity-pinned-defect-repair/`](projects/parity-pinned-defect-repair/PLAN.md).
Repairing them here would have destroyed the port's only evidence that it
changed nothing else. Ordered by how much they can move a published
result:

- **[The boost integral mis-covers its window at both ends.](docs/followups/done/boost-integral-drops-last-interior-cell.md)**
  The worst defect in the list. When the boosted window falls inside a
  single table cell — the regime every model spectrum passes through near
  threshold — two partial-cell terms overlap and cover about two whole
  cells instead of the sliver between the bounds, and the over-count
  diverges as the parent slows. All seven tabulated photon spectra
  therefore **diverge** instead of converging to their own rest-frame
  value as the parent approaches rest: at `E_γ = m/10` and a parent one
  part in 1e12 above rest, `dnde_photon_eta` returns 767.2 against the
  0.02313 it returns exactly at rest. Separately, when the window reaches
  past the table the final row contributes to nothing at all. Repaired
  after this release — see `Unreleased`, which carries the measurement
  over the parity corpus and the fix.
- **[`thermal_cross_section` returns its integrator's initial estimate.](docs/followups/done/thermal-cross-section-quadrature-never-converges.md)**
  The quadrature never converges, so ⟨σv⟩ is off the true integral for
  every `x = m_χ/T` above about 5 — that is, across the entire freeze-out
  region. Relic abundance goes as 1/⟨σv⟩, so any `relic_density` computed
  for a `ScalarMediator`- or `VectorMediator`-family model inherits that
  error roughly linearly. **The 0.5%–5% this entry originally quoted was
  measured at one model point and understates it badly**: swept over the
  parity corpus during the repair, the error reaches 100% — see
  `Unreleased`, which carries the measurement and the fix.
- **[Four scalar elastic cross sections cancel away every significant bit.](docs/followups/todo/scalar-elastic-cross-sections-cancel-in-atan-difference.md)**
  `sigma_xl_to_xl`, `sigma_xpi_to_xpi`, `sigma_xpi0_to_xpi0` and
  `sigma_xs_to_xs` form a difference of two `atan`s that cancels
  completely near `e_cm = 2 m_x` at small width, returning the wrong sign
  and a fabricated pole. The returned value there is the platform's
  rounding residue, not a number any implementation reproduces.
- **[The charged-pion photon spectrum returns zero in the forward cone.](docs/followups/done/charged-pion-photon-spectrum-misses-the-forward-cone.md)**
  A hard zero over the top ~25% of the support at `γ_π = 10`, worth 0.041%
  of the yield there and 2.96% at `γ_π = 36`. It **compounds** through the
  ρ rather than merely propagating — the charged ρ keeps only 0.5366 of
  its endpoint at `γ_ρ = 10` where a pure boost predicts 0.945 — and
  reaches the mediator photon spectra, where repairing it would move 2,013
  of 29,295 reference values by up to a factor of 8.8 (at an absolute
  7.3e-10). This one changes the *shape* of a low-energy tail, which is
  the kind of error a limit calculation notices.
- **[The muon positron spectrum divides by its normalization.](docs/followups/done/positron-muon-spectrum-normalization-inverted.md)**
  `dnde_positron_muon` integrates to 0.0374% below one positron per muon.
  Its neutrino sibling applies the same Michel normalization the right way
  round, so the two files genuinely disagree and only one is wrong.
- **[The mediator positron line misses the electron velocity.](docs/followups/done/mediator-positron-line-misses-the-electron-velocity.md)**
  The `e⁺e⁻` line integrates to `pw_ee · r` rather than `pw_ee`, `r` being
  the positron's rest-frame velocity: the box's edges carry the factor and
  its height does not. Worth 3.3e-5 at `m = 125` MeV, 1.4e-6 at 600 MeV,
  and divergent as `m → 2 m_e`.
- **[The η′ two-photon line carries one photon instead of two.](docs/followups/done/eta-prime-two-photon-line-missing-factor-two.md)**
  A missing factor of 2 on the `η′ → γγ` line of `dnde_photon_eta_prime`.
- **[The φ photon lines sit at the daughter meson's energy.](docs/followups/done/phi-photon-lines-use-the-daughter-meson-energy.md)**
  `dnde_photon_phi`'s lines are placed using the daughter meson's energy
  where the photon's is meant, so they land at the wrong energies.
- **[The charged pion's `π → e ν` neutrino line is added twice.](docs/followups/done/neutrino-pion-electron-line-counted-twice.md)**
  `dnde_neutrino_charged_pion` sums two contributions and both carry the
  line, measured by continuum subtraction at exactly 2.0000 copies. The
  electron-neutrino yield is 0.0123% high integrated, 0.062% high locally
  on the plateau at `E_π = 200` MeV.
- **[The muon photon spectrum's rest frame stops short of the endpoint.](docs/followups/done/photon-muon-rest-frame-endpoint-uses-the-wrong-power-of-r.md)**
  `dnde_photon_muon` cuts the rest-frame spectrum at `y = 1 − √r` where the
  kinematic endpoint is `y = 1 − r`, leaving a hard zero over the top
  0.2543 MeV of the support (where the spectrum is 5.34e-7 MeV⁻¹) and a
  discontinuity in `E_μ` at rest.
- **[Both rho photon spectra return the boost integrand at rest.](docs/followups/done/rho-rest-frame-branch-returns-the-integrand.md)**
  At exactly `E_ρ = m_ρ` the rest-frame branch returns the integrand
  rather than the integral, so the result is short by a factor of `E_γ`
  and carries MeV⁻² where the spectrum is MeV⁻¹. The guard is absolute, so
  it fires at that one double and no other.
- **[Two vector cross sections raise `TypeError` at `e_cm = 2 m_x`.](docs/followups/todo/vector-cross-sections-raise-at-the-two-mx-threshold.md)**
  Two of the six vector channels raise at the annihilation threshold where
  the other four return `inf` or `nan`. Inconsistent rather than wrong,
  but it makes a threshold scan fail on channel choice.

Two further items are contract rather than arithmetic problems and are
tracked the same way:
[the model spectrum dicts reject the scalar energies their docstrings advertise](docs/followups/todo/model-spectra-reject-scalar-energies.md),
and
[the mediator spectra return `0.0` for an unrecognised mode string](docs/followups/todo/mediator-spectra-accept-unknown-mode-strings.md)
instead of raising.

## [2.1.0] — 2026-08-03

**This release changes numbers.** Gamma-ray spectra from the GeV
vector-mediator models and every detector-convolved spectrum move. Plots
and limits produced with 2.0.2 will not reproduce exactly. Read the
`Changed` section before upgrading a published analysis.

### Changed

- **Detector-convolved spectra move everywhere.**
  `hazma.parameters.convolved_spectrum_fn`, and with it
  `Theory.total_conv_spectrum_fn` and
  `Theory.total_conv_positron_spectrum_fn`, built the Gaussian detector
  response with a width set by the *reconstructed* energy rather than the
  true energy, then normalized over the true energy. Where a detector's
  resolution degrades with energy this leaked sharp spectral features to
  arbitrarily high reconstructed energies. For a 10 MeV scalar decaying to
  e⁺e⁻ observed by e-ASTROGAM — resolution 0.5% at 10 MeV rising to 20% at
  30 MeV — the FSR spectrum cuts off at ~4.95 MeV, but the convolved
  spectrum carried a spurious ~1e-7 tail from 25 MeV out to 1 GeV. That
  tail is now identically zero and total photon number is conserved to
  3e-5. The response is now R(e | e′) with width set by the true energy
  e′, normalized over the reconstructed energy and not renormalized
  afterwards. The old normalization was incidentally cancelling grid
  undersampling error; removing it exposed an 8% pointwise error at the
  default `n_pts=1000`, so the convolution integral now runs on its own
  grid sized from the finest resolution in range (capped at 200k points).
  This converges to better than 0.05% at a cost of roughly 6× runtime per
  call.

- **GeV vector-mediator photon spectra were a factor of 2 low in FSR.**
  The Altarelli-Parisi functions in `hazma.spectra`
  (`dnde_photon_ap_fermion`, `dnde_photon_ap_scalar`) give the spectrum
  radiated by a *single* particle (α/2π), whereas Eq. 4.6 of
  [arXiv:1907.11846](https://arxiv.org/abs/1907.11846) and the deprecated
  `hazma.utils` implementations give the pair-summed result (α/π). This
  convention is now documented, and five call sites in `VectorMediatorGeV`
  (and `KineticMixingGeV`, `BLGeV`) that applied the per-leg spectrum once
  for a charged pair were corrected: the FSR component of
  `dnde_photon_e_e`, `dnde_photon_mu_mu`, `dnde_photon_pi_pi`,
  `dnde_photon_k_k`, and `dnde_photon_pi_pi_pi0_pi0` **doubles**. The
  corrected e⁺e⁻ result now agrees exactly with the pair-summed
  `hazma.utils.dnde_altarelli_parisi_fermion`.

- **Minimum dependency versions raised** to `numpy>=2.0` and
  `scipy>=1.13`, and `scikit-image` is now a declared runtime dependency.
  The `requires-python` upper bound (`<3.13`) is removed; Python 3.10
  through 3.14 are supported and tested.

- `hazma.spectra.boost` no longer offers SciPy's removed
  `scipy.integrate.quadrature`. The `"quadrature"` method name is retained
  as a backwards-compatible alias for `"quad"`, and the default method is
  now `"quad"`. Results change where `"quadrature"` was previously
  selected.

### Fixed

- `VectorMediatorGeV.dnde_photon_k_k` counted the charged-kaon decay
  spectrum once for a K⁺K⁻ final state; it is now counted twice. The
  decay component of this channel **doubles**, independently of the FSR
  fix above.

- `VectorMediatorGeV.dnde_photon_pi_pi_pi0_pi0` used charged-*kaon* decay
  spectra for a π⁺π⁻π⁰π⁰ final state, copy-pasted from a neighboring
  function. It now uses charged-pion spectra. This channel's decay
  contribution changes shape entirely, not by a constant factor.

- `energy_res` callbacks that accept only scalars (for example
  `lambda e: 0.1 if e < 10 else 0.2`) raised when passed an array. Both
  call sites now route through a helper that uses the vectorized call when
  the callback supports it and falls back to element-wise evaluation
  otherwise. A callback returning a single value for an array input is
  treated as a constant resolution. The convolution grid is also now built
  only when there is a continuum spectrum to convolve, so line-only
  convolutions no longer fail.

- `hazma.limits` now works from a wheel: `hazma/limits/data` was missing
  from the packaged distribution.

- Migrated off APIs removed in NumPy 2.0 and SciPy 1.14/1.15
  (`scipy.integrate.trapz`/`simps`, `np.trapz`, `np.float_`,
  `np.complex_`, `pkg_resources`). User-facing `"trapz"` and `"simps"`
  method names are unchanged.

Thanks to Chris Cappiello for reporting the energy-resolution and
Altarelli-Parisi issues.

## [2.0.2] — 2024-07-30

Baseline. This changelog was introduced after 2.0.2 shipped; earlier
releases are not itemized here. See the
[release history](https://github.com/LoganAMorrison/Hazma/releases) and
the git log for changes prior to this entry.

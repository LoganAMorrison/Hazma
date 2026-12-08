# Project learnings: visible axial spectra

The project is complete for hazma 2.4.0. This retrospective records its
implementation contracts, approximation limits and deferred work.

## 1. Implementation reality check

The public model and matching/diagnostic cards remain Python; numerical kernels
live in Rust behind `hazma._core`, with an independent NumPy/spinor oracle under
`test/`. The planned modules grew separate yield, cascade, radiation, deposition
and domain kernels. The fixed hadronic-theory selector and missing-provider
errors matter more than that internal file split.

The required physics and documentation gates are mapped to executable checks in
`../task-notes/task-16-benchmark-cards.md`. Optional fitted inputs are deferred.
The six benchmark cards separate reference values from actual model outputs.
The resonance budget reproduces the comparison with explicit QED, empirical
radiative and pointlike Dalitz ingredients; it does not imply that the default
model emits corrected partial widths. The narrow-pole relic remains external,
with an unresolved upstream numerical receipt.

## 2. Critical context for future work

- Preserve the current/tensor normalization in ADR-0001 and the Proca contact
  and single-cut insertion in ADR-0003. Source longitudinal response is not a
  physical helicity-zero fraction; a mediator width dresses only the transverse
  pole. Invisible meson branching adds the invisible width to the visible-width
  denominator and has no mediator Breit-Wigner enhancement. Use
  `model.invisible_meson_decays()` to snapshot its actual poles and couplings.
  The timelike source mixing guard does not define the standalone leading
  on-shell contact width's eligibility; ADR-0003 explains the distinction.
- Rates use MeV^-2 per chi/chibar pair. Yields count e+ separately from e±,
  neutrinos plus antineutrinos per flavor, and primary lines separately from
  continua. The symmetric-Dirac population factor belongs in the observable
  once. An inclusive pair decay carries 2B, never B squared. Supported pair
  resolved decay photons enter the normal spectrum and generic CMB adapter.
  The dedicated pair deposition comparison remains no-prompt; do not compare
  its Planck ratio to the full generic efficiency as if they were the same fold.
- Source declarations own rates and distinct yield stages. The generated matrix
  must be regenerated from `domain_declarations`, not edited by hand. A valid
  rate does not supply a missing continuum or polarized decay analyzer. An
  active open unavailable source can refuse an entire rest-frame yield
  dictionary while supported modeled per-channel rates remain available.
- UV anomaly cancellation, low-energy matching and scalar-completion mass bounds
  are independent checks. Generic supplied charges are exact binary inputs to
  the rational anomaly certificate; use consistently rescaled integer charges
  and a compensating gauge coupling for intended exact analytic ratios.
  The secluded photon loop is frozen at the mediator
  pole; the pair amplitude contains coherent t/u exchange only.

## 3. Quirk log and edge cases

- Pair rates are exact in the simplified model, but automatic helicity densities
  use a guarded threshold approximation. Conditional caller densities cannot
  turn missing decay providers into supported predictions.
- The charged-pion mass-hybrid cascade injects approximately 2% excess energy
  relative to the common-mass parents. Its benchmark is not the note's
  energy-conserving spin-corrected generator. Deposition tables interpolate in
  energy, while older research values interpolated in log energy.
- Archived and public-card physical constants differ slightly. Test their loop
  mixing/branching agreement with a stated budget, without tuning couplings.
  The resonance correction is calculated from physical inputs, never from a
  source-width/model-width ratio chosen to force a target total.
- A propagator-width override does not replace `partial_widths`, supply missing
  channel branching, or remove support checks on rates and cascades.

## 4. Test infrastructure state

Use the independent axial oracle, explicit spinors and pinned phase-space
checks alongside kernel unit tests. Rebuild the editable extension with
`test-probes` before Python checks. The benchmark test runs all tutorial
examples, verifies analytic tree widths and independent radiative/Dalitz pins,
and rejects a stale generated matrix. The legacy public-impact audit records
bit-identical existing spectra and vector widths. Sphinx doctest is enabled;
two stale Rambo examples now use the current public class and API, seeded
weights, and assertions tolerant of roundoff without changing implementation.

## 5. Follow-on seeds

The full open backlog was cross-checked for project-sourced entries:

- [Fitted input overlays](../../../docs/followups/todo/axial-mediator-fitted-input-overlays.md):
  optional Task 10 moves to a follow-on project with data provenance and full
  covariance rather than an unqualified central-value replacement.
- [Missing phi three-pion amplitude](../../../docs/followups/todo/axial-mediator-phi-three-pion-current.md):
  retain the active strange-vector guard until the coherent rate is supplied;
  continuum and moving-decay kernels remain separate capabilities.
- [Neutral-pion Dalitz e±](../../../docs/followups/todo/axial-mediator-pi0-dalitz-positrons.md):
  remains absent from the stable-particle yields, including direct pi0-gamma.
  This secondary pion decay differs from the mediator Dalitz width benchmark.
- [Polarized radiative muon photons](../../../docs/followups/todo/axial-mediator-polarized-radiative-muon-photons.md):
  preserve the explicitly documented unpolarized photon approximation pending
  a finite-mass polarized kernel.
- [Signed radiative-muon endpoint](../../../docs/followups/todo/muon-photon-endpoint-approximation-is-signed.md)
  and [soft neutrino rounding residue](../../../docs/followups/todo/soft-muon-neutrinos-are-signed-residue.md):
  cross-cutting issues surfaced during project reviews remain open. Fixing
  released functions requires a separately measured numerical-impact change.

- [Error-bounded thermal windows](../../../docs/followups/todo/axial-thermal-negligible-pair-threshold-window.md):
  a cold partition can reach an unsupported hadronic domain solely to include
  a negligible pair opening. Preserve rejection until an explicit model- and
  temperature-dependent tail bound justifies a narrower integration window.

- [Hadronic decay-kernel completion](../../../docs/followups/todo/axial-hadronic-cascade-kernels.md):
  group the missing polarized pi0-gamma and RChT charged-three-pion kernels
  with the energy-conserving mass-convention alternative and unresolved
  fine-bin threshold e+ normalization issue. Rate and decay support remain
  separate until those independently checked providers exist.

### Declared exclusions and reference limitations

Off-shell `VVee` and scalar-completion exchange are outside the simplified
on-shell prediction. Virtual and recoil corrections are beyond the included
real-emission approximation; its no-prompt Planck comparison is not the full
research-note bound. The external-meson residue estimate retains its stated
small-mixing assumption and excludes higher-order dressed external states.
The narrow-pole relic abundance is external reference only, with an unresolved
upstream numerical receipt. These are explicit scope or reference limitations,
not independently reproduced outputs or unfinished required project gates.

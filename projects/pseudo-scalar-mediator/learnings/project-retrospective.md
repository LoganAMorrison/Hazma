# Pseudoscalar mediator retrospective

## 1. Implementation reality check

The two-state isovector benchmark established the relative phase between
the local photon term and neutral-pion exchange before the generic
flavor action was enabled. The source-backed model adds five immutable
card families, scalar and pseudoscalar Dirac production, coherent
flavor amplitudes and selected differential hadronic cuts. The public
products cover the declared channels and ranges in the model guide.
The package includes five source cards and four numerical benchmark cards.

The hadronic support matrix combines leading-order three-pion production,
pointlike or HLS radiative pion production, and the HLS omega- and
phi-photon channels. The explicitly selected three-pion extrapolation
uses the same leading-order action above 600 MeV.

## 2. Critical context for future work

[ADR-0002](../adrs/ADR-0002-common-neutral-flavor-action.md) fixes the
action, field shear, scalar spurion and single ownership of each
absorptive cut. Preserve the complex photon phase and outgoing
radiative convention in a common frame. The Hermitian cut has entries
proportional to the complex conjugate of the first amplitude times the
second amplitude. Form the photon numerator before squaring at an
interference minimum.

Rates use the per-incoming-pair Møller convention. Apply the population
normalization in the observation layer. Conditional weights count each
labeled daughter once. An on-shell mediator-like pair contributes
twice each physical decay branching fraction, with invisible widths in
its denominator. Keep primary lines separate from the stable continuum.

## 3. Numerical boundaries

Threshold algebra uses the excess above threshold before dividing.
Factored phase space preserves the first representable open channels.
Conditional distributions remove the common complex response scale
before squaring. The photon observable keeps an exact zero when the
canonical sourced column and direct coefficient vanish, including at an
undamped pole where the raw unit response is singular.

The shared charged-pion rest-energy clamp changes existing axial photon
yields at the three-pion opening. The measured pure-vector benchmark
increased by 22.0% at 10 MeV on the second representable open energy.
Photon values on the representative 450, 500 and 600 MeV grid and the
audited positron and neutrino values are bitwise identical.

## 4. Verification infrastructure

Use the independent spinor, complex action, radiative and phase-space
references linked from the task notes. Respect their benchmark inputs
when evaluating narrow pole windows and threshold neighbors. The
published PR plots and residuals identify their evaluated commits and
reproduction commands. Use the explicit constants to independently
reproduce widths and phase-space values for cards L, C, H and P with
the packaged benchmark script.

The closing preflight checks the full Python suite, Rust fmt/clippy/tests,
version, Markdown and import smoke. Sphinx builds HTML and executes the
documented examples. The production wheel is built from the clean source
archive and smoke-tested outside the checkout, including the packaged
cards, the charged-pion neutrino response and neutral-pion Dalitz
positrons. The exact closing PR records the evaluated counts and SHA.

## 5. Follow-on seeds

- [Indicative eta multimeson channels](../../../docs/followups/todo/pseudoscalar-eta-multimeson-channels.md).
  Verify the eta pi pi, eta eta pi0 and three-eta amplitudes and
  conditional decay yields before extending inclusive support.
- [Indicative kaon multimeson channels](../../../docs/followups/todo/pseudoscalar-kaon-multimeson-channels.md).
  Establish the strange-source amplitudes, resonance ownership and
  kaon decay folds for K Kbar pi and K Kbar eta.
- [Kinetic-equilibrium relic density](../../../docs/followups/todo/pseudoscalar-kinetic-equilibrium-relic.md).
  Verify the thermal average around resonances and thresholds and
  bound its sampling of unavailable channels.
- [Axial charged-three-pion first-open omission](../../../docs/followups/todo/axial-three-pion-first-open-omission.md).
  Diagnose the upstream charged production rate on the first open
  float. The existing [axial pi0 Dalitz integration](../../../docs/followups/todo/axial-mediator-pi0-dalitz-positrons.md)
  remains the separate consumer task for the newly available kernel.

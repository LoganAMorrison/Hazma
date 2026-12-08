# Axial mediator benchmark verification

The six JSON cards in `hazma/axial_vector_mediator/benchmarks/` contain explicit
low-energy currents, units and references. Load them with `importlib.resources`
through `load_card` in `verify_benchmarks.py`; `make_model` constructs the
current
public model without an external propagator-width override. No companion
research repository is imported.

Run `python examples/axial_vector_mediator/verify_benchmarks.py` to print the
resonance width budget. `raw_model_GeV` contains actual model widths, converted
from MeV; `corrected_components_GeV` is a separate comparison calculation. The
latter retains the model dark-matter and neutrino widths, multiplies its
electron
width by the massless inclusive vacuum O(alpha) factor, replaces its pion-photon
width with the empirical equation documented in the script, and adds the
pointlike mediator Dalitz width. The total is the sum of these components;
BR_inv counts dark matter and all three neutrino flavors. The corrected total
is approximately 1.9129256950e-15 GeV and BR_inv is 0.9749965435. These
corrections
are not included in the default model partial widths.

The empirical normalization uses the combined PrimEx 7.802 eV value quoted in
the abstract of [PrimEx-II](https://doi.org/10.1126/science.aay6641)
and the transition polynomial uses the
[dispersive expansion](https://arxiv.org/abs/1410.4691). The explicitly stated
rho/omega flavor split is a model assumption. The formula is limited to
s <= 0.04 GeV². The pointlike vector Dalitz integral adapts the omega-decay
kinematics in
[NA60 Eq. (3)](https://arxiv.org/abs/0902.2547), with coefficient alpha/(3 pi),
not the factor of two of a pseudoscalar Dalitz decay. The independent equation
pins follow the companion integration reference commit `3d9c6c7`,
`version8/hadronic/on_shell.py`, and the corrected Dalitz receipt described by
the project's canonical acceptance reference. These are benchmark ingredients,
not a precision uncertainty analysis; the inclusive QED approximation omits
mass-dependent radiative corrections.

The resonance relic value 0.119307 +/- 0.000030 is **external only**, from
[`scope-and-acceptance.md`, sec:n9](../../projects/visible-axial-spectra/references/scope-and-acceptance.md).
Its upstream numerical receipt remains unresolved. This example does not
independently reproduce it. Hazma's kinetic-equilibrium relic calculation is
not applicable at this narrow resonance.

The secluded card records exact loop-induced electron and opposite muon/tau
couplings at M=75 MeV with zero independent kinetic contact. Its conditional
pair efficiency divides out the small electron branching fraction.
`secluded_report` evaluates the UV-matched public pair rate and on-shell
deposition, including the induced electromagnetic quark current. It separates
the dedicated no-prompt pair budget (1.287792% of Planck) from the generic
`f_eff` (about 1.90789e-5), which includes supported prompt decay photons
with inclusive `2B` weights and direct channels. The archived
loop values differ slightly from the public card because physical constants
differ.
The three-pion cards use a conditional transverse pair density in helicity order
(+, 0, -), Hazma's pion mass-hybrid convention, and linear-energy efficiency
tables. The pi0 and eta cards represent gamma-gamma-only line injection at the
specified energies, not complete meson production predictions. The tests verify
these available efficiencies; they do not imply additional continuum providers
or independently reproduce
relic evolution. See the executable `docs/source/axial_benchmarks.rst` tutorial.

Card value categories are explicit: `references` hold canonical external
comparison inputs, `archived_loop_inputs` hold independent companion loop
calculations, and `hazma_regressions` hold implementation regression values.
Full-precision rate, efficiency and no-prompt deposition pins are regression
checks, not additional published measurements. The secluded UV recipe states
`visible_coupling = gaxx / 256`. The report uses
`dedicated_no_prompt_p_ann_cm3_per_s_per_GeV` and
`dedicated_no_prompt_planck_ratio`; `generic_f_eff` includes supported prompt
photons and direct channels. The helper's resonance correction accepts only
the stated hypercharge card and positive pion/electron phase space.
The historical `version8` equation receipt identifies the implemented recipe;
it does not resolve the missing version-11 relic receipt.

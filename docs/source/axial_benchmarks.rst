Axial mediator benchmarks
=========================

The six packaged JSON cards contain explicit low-energy model inputs, units,
current references and limitations. Read them with ``importlib.resources``;
no companion research repository is needed at runtime. This tutorial runs
from an editable source checkout. Its verifier prints an independently checked
component budget without modifying model physics.

.. doctest::

   >>> import json
   >>> import runpy
   >>> from pathlib import Path
   >>> import hazma
   >>> from importlib.resources import files
   >>> import numpy as np
   >>> from hazma.axial_vector_mediator import UVModelCard, InvisibleMesonDecays
   >>> from hazma.form_factors.axial import AxialCurrent, InvisibleCut
   >>> helper = runpy.run_path(str(Path(hazma.__file__).resolve().parents[1] / "examples/axial_vector_mediator/verify_benchmarks.py"))
   >>> card = helper["load_card"]("hypercharge-resonance")
   >>> explicit = json.loads(files("hazma.axial_vector_mediator").joinpath("benchmarks", "hypercharge-resonance.json").read_text())
   >>> explicit == card
   True
   >>> budget = helper["resonance_budget"](card)
   >>> bool(np.isclose(budget["raw_model_GeV"]["total"], 1.9128424764844616e-15, rtol=2e-11, atol=0.))
   True
   >>> bool(np.isclose(budget["corrected_total_GeV"], card["references"]["corrected_total_GeV"], rtol=1e-10, atol=0.))
   True
   >>> bool(np.isclose(budget["corrected_BR_inv"], card["references"]["corrected_BR_inv"], rtol=0., atol=5e-11))
   True

The raw model widths are tree level. The separate corrected benchmark keeps
its dark-matter and neutrino widths, applies the massless inclusive vacuum
:math:`1+3\alpha/(4\pi)` electron correction, uses an empirically normalized
pion-photon width, and adds the pointlike mediator Dalitz width. The total is
summed from these components. Invisible branching includes dark matter and
all three neutrino flavors. The raw total and deposition efficiencies are Hazma regression checks,
not independent published predictions. Card ``references`` contain canonical
external comparison inputs; ``archived_loop_inputs`` contain independent
companion calculations, and ``hazma_regressions`` contain implementation
regression pins. The full-precision rate pin is also a regression; the
rounded canonical rate is checked separately. Doctest tolerances match the
threshold-subtraction budget (2e-11), rounded references (1e-10 or stated
absolute precision), and generic deposition quadrature (2e-3).
None of these corrections is a model option or
an external total-width override.

The radiative width uses the **combined PrimEx value 7.802 eV** quoted in the
`PrimEx-II abstract <https://doi.org/10.1126/science.aay6641>`_, rather than
its single-experiment 7.798 eV result, with the pinned benchmark's
`dispersive transition polynomial <https://arxiv.org/abs/1410.4691>`_.
The stated rho/omega flavor split is a model assumption and is restricted to
:math:`s\leq0.04` GeV². The vector-to-pseudoscalar pointlike conversion
adapts the **omega Dalitz kinematic analogue** in
`NA60 Eq. (3) <https://arxiv.org/abs/0902.2547>`_ to a mediator and electrons;
it is not an experimental mediator measurement. The code states the explicit
normalization and integration range, with independent numerical pins in
``test_benchmark_cards.py``. This comparison is not an uncertainty analysis.

The resonance relic abundance **0.119307 ± 0.000030 is external only**, from
``projects/visible-axial-spectra/references/scope-and-acceptance.md``, label
``sec:n9``. Its upstream numerical receipt remains unresolved; it is not
independently reproduced here. Hazma's kinetic-equilibrium relic calculation
is not applicable at this narrow pole.

Secluded pair production
------------------------

Use the UV matching constructor to include the pole-evaluated photon loop
and its electromagnetic quark current with zero independent UV kinetic
contact. The explicit packaged low-energy card records the archived loop
inputs; ``secluded_report`` evaluates the current constructor's physical
constants. The small difference in loop mixing and electron branching is
checked separately from the identical dark pair-production rate.

.. doctest::

   >>> uv = UVModelCard.secluded_lmu_ltau(mediator_mass=75., visible_coupling=.00760666/256, dark_axial=.00760666, qcd_scheme="MSbar", scale_mev=2000.)
   >>> model = uv.build_model(100., theory="chpt")
   >>> uv.anomaly_report.is_anomaly_free
   True
   >>> np.allclose(model.mediator_pair_density(), np.diag([.5, 0., .5]))
   True
   >>> secluded = helper["secluded_report"]()
   >>> bool(np.isclose(secluded["sigma_v_cm3_per_s"], 4.35523e-26, rtol=2e-6, atol=0.))
   True
   >>> bool(np.isclose(secluded["dedicated_no_prompt_planck_ratio"], 0.012877923620442, rtol=2e-8, atol=0.))
   True
   >>> bool(np.isclose(secluded["conditional_f_eff"], 0.9544662, rtol=0., atol=5e-8))
   True
   >>> bool(np.isclose(secluded["generic_f_eff"], 1.907890068e-5, rtol=2e-3, atol=0.))
   True

The dedicated no-prompt on-shell pair contribution is :math:`p_{\rm ann}=4.1209355585\times10^{-30}`
cm³/s/GeV, including the symmetric-Dirac :math:`1/(2m_\chi)` once. The stated
Planck comparison is 3.2e-28 cm³/s/GeV. Off-shell ``VVee`` and scalar-completion
exchange are not included. Ordinary ``f_eff`` and ``cmb_limit`` also include
available direct channels and supported pair prompt decay photons. The full
generic efficiency is approximately 1.907890068e-5, while the dedicated
no-prompt pair efficiency is approximately 1.892407417e-5. Supported pair
resolved photons enter the normal spectrum with inclusive ``2B`` weighting,
using the existing collinear emission approximation without virtual or recoil
corrections. Automatic pair densities require the checked
threshold approximation; exact pair rates remain available away from it.

Conditional cascades and line energies
--------------------------------------

The three-pion cards use a transverse conditional pair density and Hazma's
pion mass-hybrid convention. Charged-pion muon decays retain polarization.
The common production mass followed by physical charged-pion decay injects
about 2% excess energy; its near agreement with older unpolarized efficiencies
is coincidental, because that excess offsets much of the polarization effect.
These cards do not
reproduce the note's energy-conserving spin-corrected values. Inclusive pair
yields carry ``2B``, not ``B²``. The line cards are gamma-gamma-only injection
at the named meson line energies, not meson production-rate predictions.
All efficiencies use tables interpolated linearly in energy.

.. doctest::

   >>> cascade = helper["load_card"]("three-pion-600-450")
   >>> pair = helper["make_model"](cascade)
   >>> bool(np.isclose(pair.mediator_pair_f_eff(density=np.diag(cascade["density_diagonal"])), cascade["hazma_regressions"]["conditional_f_eff"], rtol=0., atol=5e-8))
   True
   >>> line = helper["make_model"](helper["load_card"]("pi0-line"))
   >>> bool(np.isclose(line.f_eff(), 0.7241273, rtol=0., atol=5e-8))
   True

Invisible meson limits
----------------------

The invisible-decay API uses caller-supplied experimental bounds and the
simplified longitudinal residue, with no mediator Breit-Wigner enhancement.
This example is the illustrative 2.5 GeV hypercharge point, distinct from
the narrow-resonance card. Its scalar-completion validity remains a separate
check, as described on the model page.
When starting from an existing model, use ``model.invisible_meson_decays()``
to snapshot its actual pole card and couplings; construct a new snapshot after
changing the model. The standalone on-shell contact does not acquire the
timelike source mixing guard, as explained in ADR-0003.

.. doctest::

   >>> current = AxialCurrent(.001, -.001, -.001, qcd_scheme="MSbar", scale_mev=2000., provenance="illustrative hypercharge")
   >>> decays = InvisibleMesonDecays(couplings=current, invisible=InvisibleCut(dm_mass=60., dm_axial=1., mediator_mass=2500.))
   >>> bool(np.isclose(decays.branching_fractions()[0], 3.9513724e-6, rtol=1e-7, atol=0.))
   True
   >>> bool(decays.excluded([4.4e-9, 1., 1.])[0])
   True

Declared support
----------------

The following matrix is generated from ``domain_declarations`` for both
hadronic theories. Reproduce it with
``python projects/visible-axial-spectra/references/generate_support_matrix.py``;
add ``--check`` to reject stale documentation. Thresholds and ceilings are
in MeV; a dash means no ceiling or no warning boundary. The pair threshold shown as zero is replaced by ``2 mv`` in
``domain_flags``. A missing provider remains an error for an active open
source. Boolean yield fields mean a kernel is available, including known
zero products; they do not guarantee a nonzero spectrum. Continuum, primary
lines, resolved photons, moving-mediator cascades and cascade resolved photons
are distinct stages. Pair yields additionally require supported mediator
decays and the threshold-density guard. Pair resolved photons require supported
polarized decay-radiation kernels and carry inclusive ``2B`` weights.
RChT charged-three-pion continua/cascades and the missing strange-vector
phi amplitude remain outside the supported predictions.

ChPT uses the common neutral-pion mass: its charged three-pion threshold is
:math:`3m_{\pi^0}\simeq404.930` MeV. RChT uses physical charged masses:
:math:`2m_{\pi^\pm}+m_{\pi^0}\simeq414.118` MeV. A ChPT result in the
interval between them belongs to the exact-isospin approximation, not the
physical charged-pion phase space.

``Rate=no`` means a missing source provider; the ``axial_transverse`` and
``vector_strange`` records explicitly represent those missing components.
``Transverse=no`` on a modeled longitudinal source instead describes a true
zero on-shell spin-one width, as for the axial three-neutral-pion source.
Yield bits describe implemented product kernels, including declared zeros;
they are distinct from rate and width bits. In particular ``Continuum=yes``
for ``pi0 g`` or three-neutral-pion states does not supply the missing pi0
Dalitz e±: their zero e± yield is an explicit modeling omission, not a
physical absence. Missing provider bits refuse requests for active open
sources rather than manufacturing zero spectra.

.. include:: axial_support_matrix.rst

Verification commands
---------------------

Closing verification includes both ``scripts/agents/preflight.sh --closing``
and the separate global documentation command
``python -m sphinx -b doctest docs/source <output-directory>``. The latter
also exercises examples outside this tutorial, including phase space. Use
an installed editable development environment so Sphinx reads the same
package metadata and compiled extension as the tests.

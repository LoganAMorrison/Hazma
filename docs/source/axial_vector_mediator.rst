Axial-vector mediator
=====================

Overview
--------

The ``axial_vector_mediator`` module contains a model in which dark matter
couples to a spin-1 mediator :math:`Z'` through vector and axial currents.

.. math::

    \mathcal{L} \supset Z'_\mu \bar{\chi}\gamma^\mu
    \left(g_{V}^{\chi} + g_{A}^{\chi}\gamma_5\right)\chi,

The Standard Model couples through the axial light-quark current of an
:class:`~hazma.form_factors.axial.AxialCurrent`, optional vector
light-quark couplings, and the lepton and neutrino couplings of
:class:`~hazma.axial_vector_mediator.LeptonCouplings`. The required
``theory`` argument chooses U(3) leading-order chiral perturbation theory
with the Wess-Zumino-Witten action (``"chpt"``) or hidden local symmetry
with vector resonances and the fitted axial :math:`a_1` (``"rcht"``).

The missing isoscalar-axial transverse eta-pion-pair descriptions have
separate ``axial_transverse`` records with ``rate=False``. Their open
thresholds prevent complete annihilation totals and visible-width sums;
per-channel modeled poles and the charged box contribution stay available.
The RChT charged three-pion ``vector_strange`` record similarly marks the
unavailable strange-vector phi contribution; the implemented omega and
axial per-channel pieces remain available. This does not affect the ChPT
exact-isospin vector point current.

The model parameters are:

1. :math:`m_{\chi}`: dark matter mass, in MeV,
2. :math:`M_{Z'}`: mediator mass, in MeV,
3. :math:`g_{V}^{\chi}`, :math:`g_{A}^{\chi}`: vector and axial couplings to
   dark matter,
4. ``quarks``: the axial light-quark current,
5. ``leptons``: the charged-lepton and neutrino couplings,
6. ``gacc``: the charm axial coupling, which enters only the two-photon
   triangle,
7. ``width``: an optional total width that replaces the sum of partial widths,
8. ``gvuu``, ``gvdd``, ``gvss``: dimensionless vector couplings to the three
   light quarks, each defaulting to zero.

Rates
-----

Each final state returns :math:`\sigma v_{\mathrm{Mol}}` and the cross section
:math:`\sigma = \sigma v_{\mathrm{Mol}} / v_{\mathrm{Mol}}` in
:math:`\mathrm{MeV}^{-2}` per dark matter pair, with
:math:`v_{\mathrm{Mol}} = 2\sqrt{1 - 4 m_\chi^2/s}`. Neither includes the
dark matter population factor or the number of identical particles in the
final state; the thermal-average, gamma-ray and CMB code apply those. The
mediator width dresses only the transverse pole, and the source-longitudinal
density contributes a non-resonant contact term.

The hadronic channels include charged pion pairs, charged and neutral kaon
pairs, a neutral pseudoscalar with a photon, charged and neutral three-pion
states, and both charge modes of :math:`\eta\pi\pi`. The latter two modes carry
the coherent :math:`\eta,\eta'` longitudinal residues. The charged mode also
has a transverse box-anomaly term. These individual eta-pion rates give
the declared contributions. When an isoscalar axial source opens the
unmodeled transverse :math:`\eta\pi\pi` contributions, annihilation
totals and computed widths raise. The RChT charged three-pion
calculation gives the omega and axial currents. The physical phi also
feeds this final state, so an active strange vector coupling makes
totals and computed widths undefined above its three-pion threshold.
An explicit ``width`` supplies the propagator width. Partial widths and
decay branching fractions still require the full transverse currents.
The mediator-pair channel ``v v`` contributes its exact coherent t/u rate
and threshold ``2 mv`` to totals and thermal integration. It is not a
mediator decay width. A thermal window crossing any other active source's
ceiling still raises, even when the high-energy tail is very small.

Each active source has its own energy range. The chiral axial
three-pion currents and the chiral vector charged three-pion box use
three neutral-pion masses at threshold. The chiral axial currents go up
to 600 MeV. The resonance calculation uses the physical pion masses,
with the axial currents evaluated through 1600 MeV. The vector charged-pion pair rate goes up to 1000 MeV. The vector
charged three-pion and pseudoscalar-photon rates go up to 1100 MeV. The kaon
and :math:`\eta\pi\pi` rates are evaluated through 1600 MeV. Those
ceilings bound the evaluations. Active ChPT vector point-current results
above 600 MeV are qualitative extrapolations and issue ``UserWarning``.
The RChT kaon rates are indicative. The :math:`\eta'\gamma` rate is an
order-of-magnitude result, and the declared :math:`\eta\pi\pi` rates are
qualitative.
``annihilation_resonances`` reports poles of active currents within the
range of their final state for thermal quadrature.

A channel whose couplings make its rate identically zero returns zero
without a range check. The first-order meson-mixing guard applies to single-mediator rates when
the dark matter has an axial coupling. A singular rate at a pole of
zero width raises.

Domain declarations and guards
------------------------------

``domain_declarations(theory)`` returns immutable records from the Rust
channel table, with thresholds and inclusive hard ceilings in MeV. Each
record identifies one source in one final state and separates rate
availability from continuum, primary-line, resolved-photon, moving-mediator
cascade and cascade-radiation kernels. A known zero continuum counts as
implemented; a missing decay kernel does not. Kaon records are
``indicative``, eta-prime photon records are ``order_of_magnitude``, and
eta plus two pions are ``qualitative``. Other labels distinguish exact
fermion rates, LO descriptions and resonance descriptions; none guarantees
precision near a ceiling. The ChPT vector records separately identify the
600 MeV point-current quality boundary with ``warning_above_mev``; it does
not replace the channel's hard ceiling or switch to a resonance theory.
Active, open ChPT vector evaluations above 600 MeV emit ``UserWarning``
for this qualitative extrapolation.

``model.domain_flags(e_cm)`` evaluates the source gates at
:math:`q=\sqrt{s}` in MeV and preserves scalar or array shape. Each
channel maps to a tuple of source flags: ``active`` for the couplings and
symmetry direction, ``open`` for the kinematics, ``within_range`` for the
hard ceiling, ``mixing_supported`` for the pole expansion, and
``supported`` for the rate domain including closed and inactive exact
zeros. ``extrapolated`` identifies an active, open ChPT vector description
above its quality boundary. ``indicative`` and ``qualitative`` combine
the quality caveats with source activity and opening; ``qualitative`` also
includes point-current extrapolation. These flags do not test an exact zero-width
pole or guarantee a nonzero amplitude. Kernel availability remains in the
associated ``declaration``.

The flags describe individual sources. A channel is supported only when
**every active open component** in its tuple is supported; a total requires
this across all channels. Reading one supported row does not authorize a
channel with another unsupported component. Yield-stage kernel support
must also be checked separately in each declaration.

A dictionary-valued rest-frame yield request can be refused as a whole when
any active open source requires an unavailable yield provider. Supported,
modeled per-channel rates remain callable; a successful rate calculation
does not guarantee that the corresponding yield dictionary is available.

``model.domain_flags(stage="decay")`` instead uses :math:`q=M_{Z'}` and
transverse sources alone. It rejects an ``e_cm`` argument: a mediator's
lab energy does not change the invariant mass of its decay. An explicit
``width`` replaces the total propagator width, but does not authorize an
out-of-range partial width, an unavailable decay kernel or branching
fractions inferred from an incomplete set of partial widths.

An active rate above its hard ceiling, a failed first-order mixing guard,
a total requiring an unmodeled open channel, or a requested unavailable
yield raises ``UnsupportedDomainError`` (also a ``ValueError``). The
mixing guard applies to single-mediator rates only with an axial dark-matter
coupling and rejects
:math:`\max_P\epsilon_P>0.1`; equality is allowed. It is independent of
perturbativity. Construction and successful parameter changes emit
``PerturbativityWarning`` when any user coupling has
:math:`|g|>\sqrt{4\pi}`, the estimate :math:`g^2/(4\pi)>1`. This warning
does not change the computation or hard domains. Invalid input and a
singular zero-width pole remain ``ValueError`` exceptions.

Yields
------

``rest_frame_yields``, ``rest_frame_counts`` and ``rest_frame_lines`` return
the stable-particle yields of each open final state per annihilation into
it, in the center-of-mass frame: ``product="photon"``, ``"positron"`` for
e⁺ alone, ``"electron_positron"`` for the charge-summed e± injection, and
``"neutrino"`` for ν + ν̄ per flavor with shape ``(3, N)``. Densities are in
:math:`\mathrm{MeV}^{-1}`, counts are particles per bin between consecutive
edges, and a line is an ``"energy"`` in MeV with a ``"multiplicity"``, the
particles per annihilation. ``spectra()`` and ``positron_spectra()`` weight
the continua by the branching fractions, and the photon ``spectra()`` also
add the resolved prompt photons described in
:ref:`axial-gamma-ray-limits-and-the-cmb`.

The muons of ``mu mu`` decay with the effective polarization their chiral
couplings give them, and the muon of :math:`\pi \to \mu\nu` fully polarized,
so the e⁺ and neutrino spectra carry the spin's angular correlation. The
chiral three-pion states are produced at the common pion mass of the
leading-order action. A charged pion then decays with its physical mass at
its production Lorentz factor. Photons come from the unpolarized radiative
muon and pion kernels and from the :math:`\pi^0 \to \gamma\gamma` box. The
neutral-pion yield includes only the two-photon decay of each pion.

``rest_frame_lines`` and ``gamma_ray_lines`` give one primary photon per
annihilation into a pseudoscalar-photon state, with energy
:math:`(s-m_P^2)/(2\sqrt{s})`. Continuum, resolved-photon and cascade
calculations currently require a supported decay kernel for every
contributing final state. They raise ``UnsupportedDomainError`` for the tau pair, the
charged pion or either kaon pair, the eta/eta-prime-photon states, and
both charge modes of :math:`\eta\pi\pi`. The charged three-pion yield
uses the chiral axial current. A contribution from the vector current or
the resonance axial current also raises. The direct ``pi0 g`` continuum
includes the existing neutral-pion two-photon box at its exact recoil
energy, separately from its primary photon. Dalitz e± are omitted as for
three neutral pions. The vector-current correction to this modeled channel
has no prompt ``pi0 gamma gamma`` emission by charge conjugation; this says
nothing about an unrelated axial-current amplitude. Polarized mediator
``pi0 g`` decay cascades remain unavailable.

Mediator-pair production
------------------------

``annihilation_sigma_v_funcs()["v v"]`` gives the t/u-only rate in MeV⁻²
per annihilating pair, with the identical-boson factor included and no
population factor. It remains available outside the spin approximation.
``mediator_pair_density(e_cm=None)`` gives the diagonal 3×3 marginal of
either mediator, defaulting to ``e_cm=2 mx``. Pure-vector and pure-axial
couplings produce transverse vectors there; mixed couplings can produce a
physical helicity-zero fraction. This is distinct from the source-longitudinal
single-mediator response. The pair declaration's ``transverse=False`` means
it does not define a single-mediator partial width, not that its vectors lack
transverse helicities. Closed or zero-coupling threshold production has
no normalized density and raises ``UnsupportedDomainError``.

For nonzero velocity the density is a threshold approximation. Its guard is
:math:`v_{\rm Moller} \leq 0.01\min(r,\sqrt{1-r})`, with
:math:`r=M^2/m_\chi^2`. An independent 70-point trace scan found a maximum
absolute longitudinal-fraction discrepancy of 1.82928e-4 at this guard;
this empirical coverage is not a universal error bound. Physical spectra
and limits raise outside the guard rather than setting the production rate
to zero. ``mediator_pair_yields``, ``mediator_pair_counts`` and
``mediator_pair_f_eff`` use the guarded density when ``density`` is omitted.
An explicit density retains the conditional cascade API at other energies.

Named gauge cards do not supply scalar pole masses, widths or signed
Yukawa-times-vector residues, so they do not add dark-Higgs exchange.
CP-even scalar exchange vanishes at initial threshold. Finite-energy
predictions here remain the simplified t/u model, not a completed gauge
amplitude.

Polarized cascades
------------------

``mediator_decay_yields`` and ``mediator_decay_counts`` return the same
products in the lab for one mediator of lab energy ``mediator_energy``,
above its mass, per decay into each supported open final state. The mediator's spin
state is a 3×3 helicity ``density`` in the basis (+1, 0, −1) along its
flight direction, Hermitian, positive semidefinite and of unit trace;
``numpy.eye(3) / 3`` is unpolarized, and a pair produced at threshold by
pure-vector or pure-axial dark couplings is transverse, ``numpy.diag([0.5, 0.0, 0.5])``. Only the diagonal, the helicity
fractions :math:`F_\lambda`, reaches these yields, and each daughter's
angular density about the flight direction is
:math:`[1 + g(F_+ - F_-)P_1 + h(3F_0 - 1)P_2]/2` with the analyzing powers
of its decay.

The fermion pairs take their analyzing powers and spins from the tree-level
helicity amplitudes, and each muon decays with its lab helicity, which the
boost mixes with its spin in the decay plane. For the chiral charged
three-pion cascade, the transverse axial current aligns the
:math:`\pi^0` with the mediator's polarization and the charged pions
through their angle to it. ``mediator_pair_yields`` and ``mediator_pair_counts`` give the inclusive
yield :math:`2\sum_f B_f K_f` of a mediator pair sharing one density, with
the branching fractions of ``partial_widths``; the probability that both
mediators decay into :math:`f` is :math:`B_f^2`, which is not that yield.

Resolved photons
----------------

``rest_frame_resolved_photons``, ``rest_frame_resolved_photon_counts``,
``mediator_decay_resolved_photons`` and
``mediator_decay_resolved_photon_counts`` return the prompt real-emission
photons at :math:`O(\alpha)` per Born annihilation or decay into each open
final state, above an infrared ``cut`` in MeV on the photon energy in the
annihilation frame for direct states or mediator rest frame for decays,
including each mediator of ``v v``. They add to the photons of the continuum
yields above. Supported nonradiating decay chains, such as neutrinos, have
zero resolved emission; a neutral mediator with charged decay products can
radiate through those products.

``pi pi pi0`` is exact at tree level within the leading-order current: in
sigma-model coordinates the photon couples only to the external charged
pions, so the amplitude is the Born current at :math:`\tilde s = (q - p_0)^2`
times the eikonal factor, for the transverse and source-longitudinal densities
alike. A photon from a moving mediator keeps its
:math:`(3F_0 - 1)P_2` alignment. ``e e`` and ``mu mu`` take the
Altarelli-Parisi leading-log spectrum of each lepton, an approximation that
needs :math:`\sqrt{s} \gg 2m` and whose photons follow their leptons' angular
density. Each final state takes exactly
one of the two contributions where applicable. The virtual corrections that
cancel the logarithm of the cut, and the :math:`O(\alpha)` recoil and virtual
corrections to the decay yields, are not included. With the physical pion
masses of the mediator note, the exact emission reproduces its restricted LO
fractions above 1 MeV, :math:`9.1\times10^{-4}` at 450 MeV and
:math:`3.1\times10^{-3}` at 500 MeV; the model's common pion mass gives
larger fractions near threshold.

.. _axial-gamma-ray-limits-and-the-cmb:

Gamma-ray limits and the CMB
----------------------------

The photon ``spectra`` add each direct final state's resolved prompt photons
to its continuum. For ``v v`` they also add the boosted real emission from
supported mediator decays, with weight :math:`2\sum_f B_f K_f^\gamma`.
Each mediator has energy ``e_cm/2`` and the guarded production marginal.
The underlying ``mediator_pair_yields`` continuum remains unchanged.
Normal differential spectra use a mediator-rest cut equal to the lowest
requested lab photon energy divided by :math:`\gamma(1+\beta)`, so no
contributing forward-boosted photon is excluded. Explicit resolved APIs
interpret ``cut`` in each mediator's rest frame for ``v v`` (in the
annihilation frame for direct final states).
Neutrino decays remain exact photon zeros; unavailable decay contributions
raise rather than silently disappearing. In the centre-of-mass frame the resolved density at a photon energy
does not depend on a cut below that energy, so these spectra need no cut, and
``total_spectrum``, ``total_conv_spectrum_fn``, ``binned_limit``,
``unbinned_limit``, ``f_eff`` and ``cmb_limit`` use them as they use any
``TheoryAnn`` model's. A positive branching fraction into a channel
without its continuum or resolved-photon calculation also prevents these
limits from evaluating. The ``e e`` photons are those of
``SingleChannelAnn("e e")``.

``mediator_pair_f_eff`` is the CMB deposition efficiency of annihilation into
a mediator pair alone. It folds the photons and charge-summed e± of
``mediator_pair_yields``, for two mediators of half the centre-of-mass energy
``f_eff`` uses, with the deposition curves of arXiv:1506.03811, reads the
tables as ``f_eff`` does, and normalizes to :math:`2m_\chi`. Like the pair
yields, it holds no prompt radiation. A transverse pair decaying into
``pi pi pi0`` deposits 0.4021864 of its energy at
:math:`m_\chi/M = 600/450` MeV and 0.3750662 at 900/500 MeV.
The charged pions of ``pi pi pi0`` decay at their physical mass from a
common-mass production, as ``rest_frame_yields`` documents, so a ``pi pi pi0``
pair injects about 2% more than its rest energy (1224.6 MeV per 1200 MeV at
600/450 MeV) and its efficiency is correspondingly high against an
energy-conserving cascade.

The secluded card at 100/75 MeV and ``gaxx=0.00760666`` gives
:math:`\sigma v=4.3552308260\times10^{-26}` cm³/s and the on-shell pair
contribution :math:`p_{\rm ann}=4.1209355585\times10^{-33}` cm³/s/MeV,
with the symmetric-Dirac factor :math:`1/(2m_\chi)` applied once. This is
1.287792% of the 3.2e-31 cm³/s/MeV Planck bound. The conditional electron
cascade efficiency is 0.9544662 with Hazma's linear-in-energy deposition
tables. The research note's total also includes a conservative off-shell
``VVee`` bound, which is not an on-shell prediction of this implementation.
The dedicated ``mediator_pair_f_eff`` budget remains no-prompt and retains
that comparison. The ordinary ``f_eff``/``cmb_limit`` adapters include the
available direct channels and boosted prompt decay photons; the secluded
full ``f_eff`` is about 1.90789e-5, versus the dedicated pair value
1.89241e-5. Real emission is normalized per Born decay. Virtual corrections
and the compensating recoil correction to the charged-lepton spectra are
not included; the lepton emission retains the existing collinear
Altarelli-Parisi approximation. Pair muon photons reuse that approximation;
its soft-photon error grows near the dimuon threshold.

UV model cards
--------------

:class:`~hazma.axial_vector_mediator.UVModelCard` holds the matched couplings
of a chiral U(1)' as an immutable snapshot. Call ``build_model`` with the
dark-fermion mass in MeV and a hadronic theory. The card supplies the mediator
mass and couplings. Select the QCD scheme and scale when constructing the
card. The matching does not evolve the hadronic current.

If the chosen hadronic theory cannot compute a complete width at the
mediator mass, pass an externally supplied ``width`` in MeV to
``build_model``. The computed width assumes extra sterile fermions and
spectators are above the decay threshold. Use a supplied total width
when the UV spectrum includes additional open decays. The override sets
the propagator width, while partial widths and annihilation totals
retain the model's domain checks.

``from_charges`` takes one :class:`~hazma.axial_vector_mediator.GenerationCharges`
per generation and optional SM-singlet Dirac spectator charge pairs.
``GenerationCharges.from_vector_axial`` converts gauge-basis vector and axial
charges and checks that both members of each doublet share their left charge.
The anomaly report uses the unrotated charges, subtracts right-handed
fermions, and includes the chiral dark fermion and any declared spectators.
An anomalous assignment emits a warning, or raises with ``strict=True``.
Anomaly sums use exact rational arithmetic on the supplied binary floats,
with exact Standard Model hypercharges. Only an exactly zero sum certifies
cancellation. For example, generic lepton charges ``0.1, 0.2, -0.3`` leave
a small nonzero residual because those binary floats do not sum to zero;
strict mode rejects the supplied values, without making a claim about the
intended decimal identity. Named constructors evaluate their stated analytic
charge basis before rounding derived charges, while still checking every
dark and spectator charge. A nonzero exact coefficient that overflows or
rounds to zero in binary64 is reported as ``None`` and prevents an
anomaly-free verdict.
Right-handed neutrinos enter the UV anomaly sum. The low-energy model
takes only the active left-handed neutrino coupling.

For generic and single-doublet inputs, treat supplied charges as exact binary
values. To express an intended exact ratio such as
:math:`(q,L)=(1/6,-1/2)`, rescale to integer charges :math:`(1,-3)` and divide
``gauge_coupling`` by six, rescaling the Higgs and every other charge
consistently. This preserves the intended couplings without hiding a genuine
residual in an approximately represented charge assignment.

The neutral mixing treats the photon as massless and chooses the lighter
massive state with positive new gauge-field component. Supply its physical
mass below the unmixed Z mass. The generic card uses the VEV-squared-weighted
doublet charge, so it does not require a scalar potential. The dedicated
``single_doublet`` constructor enforces Yukawa invariance and retains the
term proportional to :math:`M_{Z'}^2/M_Z^2` after cancellation of the leading
visible axial couplings.

``hypercharge_aligned`` selects the type-I two-doublet assignment
:math:`2 z_{H_1}Y+z_{B-L}(B-L)`. The fermiophobic second doublet cancels
the weighted doublet charge and the constructor takes zero tree kinetic
mixing. It includes right-handed neutrinos and a reversed-charge dark
spectator in the anomaly report. The distinct
:func:`~hazma.axial_vector_mediator.minimal_h1h2s_bounds` evaluates the
mass relation for the phase-locking operator :math:`\mu S H_1^\dagger H_2`.
For :math:`|g_A^u|=10^{-3}`, :math:`|g_A^\chi|=1` and
:math:`M_{Z'}=2500\,\mathrm{MeV}`, the lower mass bound is about 15.6 GeV
and the upper dark axial coupling at the supplied mass is 0.0268. The
illustrative point can be used as a simplified card. Its anomaly cancellation
does not make it compatible with this scalar mass relation.

``secluded_lmu_ltau`` takes opposite vector currents for muon and tau
and their corresponding active neutrino flavors. The real muon-minus-tau
photon loop is evaluated at the supplied mediator mass and requires
:math:`M_{Z'}<2m_\mu`. It gives the electron vector coupling and the
associated quark electromagnetic currents. The card fixes those on-shell
values in the low-energy model. The reported photon-loop parameter
:math:`\epsilon_\gamma` contributes :math:`-e\epsilon_\gamma Q_f` to the
vector coupling. Generic hypercharge kinetic mixing :math:`\epsilon_B`
projects onto :math:`+e\epsilon_B\cos\theta_W Q_f` for a light mediator
in the specified current convention. Equating the electromagnetic
terms gives :math:`\epsilon_\gamma\simeq-\epsilon_B\cos\theta_W`.
Running off shell, absorptive contributions
above dimuon threshold, and an independent UV contact are outside this
matching prescription.

Invisible meson decays
----------------------

:class:`~hazma.axial_vector_mediator.InvisibleMesonDecays` returns the
invisible widths in MeV and dimensionless branching fractions of
:math:`\pi^0,\eta,\eta' \to \chi\bar\chi` for stable Dirac dark matter.
It takes the existing ``AxialCurrent``, ``InvisibleCut`` and optionally
``AxialMesonPoles`` cards. Outputs have shape ``(3,)`` in the order
``("pi0", "eta", "eta'")``. The supplied pole widths are visible widths;
``branching_fractions()`` adds the invisible widths to the denominator.
``limit_ratios(upper_limits)`` returns BR divided by caller-supplied bounds,
and ``excluded(upper_limits)`` identifies BR strictly above those bounds.
A scalar bound applies to all mesons, or a length-three array supplies
individual bounds. Scalar broadcasting deliberately asserts a common bound
for all three species. Use ``1.0`` for each meson with no supplied limit:
for a caller's pi0-only bound ``L``, pass ``[L, 1.0, 1.0]``. The other two
mesons then cannot be excluded. No experimental table or detector acceptance
is included.

Call ``model.invisible_meson_decays()`` to obtain an immutable snapshot using
that model's actual pole card, axial quark current and dark parameters.
Construct a new snapshot after changing the model. This avoids silently
substituting default pole inputs for a model with different residues.

The residue is the simplified mediator's longitudinal contact, independent
of the dark matter vector coupling and mediator width, with no enhancement
at the mediator pole. A UV completion with a physical pseudoscalar can
interfere with it and requires its total residue; this API does not apply
that completion's interference factor.

These are leading-order on-shell partial widths at the supplied physical
meson masses, not a resummed mixed-system line shape. Contracting the meson
momentum into the Proca propagator leaves :math:`k_\nu/M^2`; the on-shell
Dirac identity gives :math:`y_P=2m_\chi g_A^\chi c_P/M^2` and
:math:`\Gamma_P=m_P\beta_\chi|y_P|^2/(8\pi)`. This is the mediator note's
``sec:ax-inv``, ``eq:ax-inv`` (research commit ``3d9c6c7``).
The ``mixing_expansion(q)`` guard instead measures the dropped Schur
correction in the timelike source denominator. Its enhancement by
:math:`1/\Gamma_{P,\mathrm{visible}}` at :math:`q=m_P` is absent from this
external-meson width, so it does not define this observable's eligibility.
No separate numerical on-shell cap is specified by that derivation.
The leading external-pole result assumes small kinetic mixing,
:math:`\sum_P c_P^2/M_{Z'}^2\ll1`, in this simplified description. At large
values, leading estimates require a dressed external-meson treatment; this
assumption is distinct from the timelike narrow-line-shape guard.
Higher-order mixing and external-state residue corrections are not included;
timelike annihilation line shapes retain their existing guards. The full
decision and derivation are recorded in the project's ADR-0003.

Classes
-------

.. autoclass:: hazma.axial_vector_mediator.AxialVectorMediator
    :members:

.. autoclass:: hazma.axial_vector_mediator.LeptonCouplings

.. autoclass:: hazma.axial_vector_mediator.UVModelCard
    :members:

.. autoclass:: hazma.axial_vector_mediator.GenerationCharges
    :members:

.. autoclass:: hazma.axial_vector_mediator.AnomalyReport
    :members:

.. autoclass:: hazma.axial_vector_mediator.H1H2SBounds

.. autofunction:: hazma.axial_vector_mediator.minimal_h1h2s_bounds

.. autoclass:: hazma.axial_vector_mediator.DomainDeclaration
    :members:

.. autoclass:: hazma.axial_vector_mediator.DomainFlags
    :members:

.. autofunction:: hazma.axial_vector_mediator.domain_declarations

.. autoclass:: hazma.axial_vector_mediator.InvisibleMesonDecays
    :members:

Benchmark tutorial and generated coverage
-----------------------------------------

.. toctree::
   :maxdepth: 1

   axial_benchmarks

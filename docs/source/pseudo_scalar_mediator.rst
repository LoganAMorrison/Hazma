Pseudoscalar mediator
=======================

Generic source cards
----------------------

The source-backed entry point retains the request separately from physical
evaluation::

    PseudoScalarMediator.from_source(source, *, anomaly_mass=None,
                                    allow_lo_extrapolation=False)

``source`` is an immutable ``PseudoScalarSource``. Its masses,
``scale_mev`` and optional ``width_override_mev`` use MeV. Its signed
``g_s`` and ``g_p`` multiply ``-a*chibar*(g_s+i*g_p*gamma5)*chi``.
The nine-flavor maps ``g_f`` and ``c_f`` cover u, d, s, c, b, t, e, mu,
tau, with missing entries set to zero. There is no implicit mass in
``g_f``. The Standard Model convention is

.. math::

   -ia\sum_f g_f\bar f\gamma_5 f+
   \frac{\partial_\mu a}{2\Lambda}\sum_f c_f\bar f\gamma^\mu\gamma_5 f
   +\frac{\alpha_s c_G}{8\pi\Lambda}aG\widetilde G
   +\frac{\alpha c_\gamma}{8\pi\Lambda}aF\widetilde F.

Here ``Lambda=scale_mev`` is an operator suppression scale, not a running
QCD scale. The metric is (+---), epsilon^{0123}=+1 and the dual tensor
includes 1/2. No renormalization-group evolution, QCD mass scheme or
ultraviolet completion is inferred. Unknown flavors, complex/nonfinite
values and invalid masses are rejected; flavor maps are copied read-only.

``source.to_json()`` emits canonical schema-versioned JSON and
``PseudoScalarSource.from_json(text)`` validates it. ``source.fingerprint``
is the SHA-256 of canonical UTF-8 JSON. Map order, omitted zeros and signed
zero canonicalize; different rotation prescriptions, representatives,
theories and width overrides remain distinct requests. A fingerprint
identifies an input request, not a physical equivalence class.

``qa="minv"`` requests inverse-light-mass weights; an explicit trace-one
(u,d,s) tuple is also accepted. ``representative`` selects
``"no-mass-mixing"`` or ``"inverse-mass-singlet"``. These metadata do not
transform the stored coefficients. ``model.source`` preserves the original
request. Public physical evaluation uses the fixed canonical
no-mass-mixing chart, recorded by ``model.evaluation_source``, with every
vertex and cut in the same coordinates. It does not independently evaluate
the raw requested Q_a chart. In that chart the light density spurion is
flavor-universal; singlet mass mixing can remain.

The neutral action uses exponential U(3) coordinates
``(a, pi3, eta8, eta0)``. Rotating the source transports its quadratic
scalar spurion as well as kinetic, mass and cut matrices. The three-pion
external neutral state is the lightest QCD-only neutral mode, with common
external mass ``sqrt(B0*(mu+md))``. This is a narrow/common-mass,
leading-isospin approximation. Residual representative dependence of
projected charged amplitudes starts at second order in light-quark
isospin breaking; exact finite-isospin kinematics and mediator-admixed
external-pion LSZ factors are not supplied. The separate restricted
sigma-coordinate construction below is not interchangeable with these
bare exponential-coordinate cuts inside a resummed inverse.

Matching and channel support
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The finite matched fermion coupling is ``g_eff=g_f+m_f*c_f/Lambda``.
The regular photon amplitude retains the exact complex mass-basis loop
``F_m=-tau*f(tau)**2`` and derivative loop ``F_d=1+F_m``. The anomalous
local contact shifts with the operator basis; it is never inferred from
a positive width. Heavy-quark gluon matching retains finite loops below
each active heavy-pair threshold. The quadratic chiral action uses its
local zero-energy coefficient, rather than a q-dependent mass matrix.
Light quarks enter the chiral sector and are not added again as free
photon triangles. See `Bauer et al., 2012.12272
<https://arxiv.org/abs/2012.12272>`_ and `Balkin et al., 2506.15637
<https://arxiv.org/abs/2506.15637>`_ for operator and chiral conventions.

Exact regular triangles do not make the whole calculation exact. Photon,
lepton, dark, differential three-pion and radiative absorptive cuts are
matched to the same action and added once to ``K=s*Z-M2+i*sum(B)``.
For an outgoing column amplitude ``b.T*y``, the Gram matrix has entries
proportional to ``conj(b_i)*b_j`` and the rate uses ``y.conj().T*B*y``.
All signed off-diagonal terms remain. The initial mixed-CP factor is
``g_p**2+g_s**2*beta_chi**2``. Invisible ``x x`` is a propagator cut and
physical decay channel, excluded from annihilation depletion totals.

.. list-table:: Source-backed rate channels
   :header-rows: 1
   :widths: 25 35 40

   * - Channel
     - Provider
     - Domain and interpretation
   * - ``g g``, ``e e``, ``mu mu``, ``tau tau``
     - Matched elementary/coherent action
     - Active thresholds and common inverse domain apply
   * - ``pi pi pi0``, ``pi0 pi0 pi0``
     - Differential common-mass LO action
     - Through 600 MeV by default; coherent amplitudes condition each labeled pion distribution
   * - ``pi pi g``
     - ChPT pointlike WZW or HLS contact plus coherent rho exchanges
     - HLS includes neutral and crossed charged rho terms; rho-gamma is not a separate additive final state
   * - ``omega g``, ``phi g``
     - HLS anomalous vector-photon vertices
     - Exclusive physical vector thresholds; no extra rho-gamma channel
   * - ``a a``
     - Coherent t/u production of the selected narrow mediator-like mode
     - Does not include all other mixed neutral-mode pairs

``theory="chpt"`` selects the pointlike chiral radiative description;
``"hls"`` selects the specified anomalous vector model with physical vector
masses and running rho widths. Unit vertex form factors and the specified
running-width prescription are phenomenological; higher resonances, real
dispersive corrections and photon-contact-induced vector-photon terms of
relative order e^2/g^2 are omitted. A large photon-only contact therefore
does not establish a complete vector-photon prediction. HLS does not replace the even-parity
three-pion action with a precision resonance model. The neutral engine
ends at 1000 MeV for ChPT and 1100 MeV for HLS. Its common inverse also
needs every active cut: the default 600 MeV three-pion ceiling can refuse
an otherwise valid exclusive high-energy channel because missing absorption
cannot be zeroed. ``allow_lo_extrapolation=True`` permits unchanged LO
three-pion evaluation through the engine ceiling. Results above 600 MeV
are indicative, without a precision error bound, rescattering or matched
even-parity resonance corrections. The standalone radiative provider's
larger numerical range does not enlarge the public common-inverse domain.

Physical ``partial_widths()`` and ``decay_branching_fractions()`` use the
mediator-like generalized real mode, normalized by ``v.T*Z*v=1``, and
``Gamma_F=v.conj().T*B_F*v/m``. They retain invisible decays in the total,
require supported decay coverage, unambiguous mode assignment, narrow
width and separated modes, and reject missing higher-multiplicity decays
above four common pion masses.
``neutral_mode_metadata()`` exposes resolved mode estimates and domain
flags; unsupported widths are NaN. The estimates ``m-i*Gamma/2`` are not
roots of the full complex pole equation, fitted eta/eta-prime widths or
exact finite-mixing external-state residues. Hadronic sources require an
explicit ``anomaly_mass`` (m0, MeV); it is not a fit to the eta-prime mass.

An isolated source permits ``width_override_mev`` to replace only the fixed
propagator width. Physical partial widths and decay branching fractions
remain calculated independently. ``None`` requests that calculated width;
zero is an off-pole diagnostic, with an active exact coupled zero-width
pole rejected rather than regulated. Coherent overrides are refused:
a scalar override is not a physical positive common-basis channel cut.

Exclusive functions can be valid when a complete total is unavailable.
Complete source-backed results reject other active open mixed-mode pairs,
open three-neutral-mode production and omitted higher-multiplicity hadrons.
At exactly the incoming rest threshold, pure scalar or pure pseudoscalar
t/u pair production vanishes; that exact zero does not open an omitted-pair
rate. Simultaneous scalar and pseudoscalar couplings can give a nonzero
s-wave pair rate and retain the missing-pair guard even at exact rest.
The selected mediator-like ``a a`` contribution does not fill those gaps.
Isolated complete totals stop above ``3*ma``. Accidental amplitude zeros
never establish completeness. Eta/kaon higher-multiplicity channels have
no complete public provider; neither an indicative channel estimate nor a
missing stable yield can be silently inserted as zero.

Stable decay conventions and observation availability
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The generic stable-response providers distinguish differential production
weights from secondary pion Dalitz decay. Three-pion distributions are
weighted by the full coherent amplitude, with the neutral ``1/3!`` event
factor applied once, and all three labeled pions decay per event. The
neutral pion includes two-photon and finite-electron-mass
``pi0 -> gamma e+ e-`` responses, without renormalizing the measured
branches to unity. Dalitz decay contributes one positron per decay and
no neutrinos; it is distinct from a three-body production Dalitz plot.
Charged pions supply charge-resolved decay chains. The common-mass to
physical-decay fold preserves pion boost, rather than treating its source
energy as an unequal physical-mass on-shell energy.

For ``pi pi g``, the production photon has a continuous distribution;
it is added once to secondary charged-pion photons. For ``omega g`` and
``phi g``, the production photon is a separate line at
``(q*q-m_V*m_V)/(2*q)``. The vector's secondary continuum includes its
physical decay branching fractions. It uses an unpolarized-vector decay
approximation despite the transverse production spin density. Primary
``g g`` and ``e e`` lines and leptonic continua follow the counting
conventions below; there are no direct neutrino, pi0-gamma or eta-gamma
primary channels in this pseudoscalar source registry.

Per-event stable responses use MeV^-1, positrons count e+ only, and
neutrinos count nu plus antinu with leading flavor axis (e, mu, tau).
Inclusive pair injection is ``2*sum(B_decay*yield_decay)``, with physical
invisible widths retained in the denominator, rather than squared decay
branching fractions. Promptness, narrow-width, on-shell separation and
complete-production guards still apply to observation use.

The source-backed model supplies exclusive photon, positron and neutrino
continua for the supported leptonic, three-pion, pion-pair-photon and
vector-photon channels. ``dnde_photon(energies, cme, final_state)`` excludes
primary delta functions. ``gamma_ray_lines(cme, final_state="omega g")``
or ``"phi g"`` returns that exclusive event's separate production line;
``"g g"`` carries two primary photons. Exclusive line dictionaries use
``bf=1``; the default line dictionaries require complete rates and carry
annihilation branching fractions. ``positron_lines(cme, final_state="e e")``
represents one primary positron. These APIs do not introduce direct
neutrino, pi0-gamma or eta-gamma primary entries.

Weighted spectra, detector convolutions and CMB deposition require
complete production rates and every active requested decay response.
The direct hadronic folds use the actual coherent production marginals,
including neutral-pion Dalitz pairs. Charged-pion chains retain the
polarized muon response; neutrinos count both charged pions and have
leading (e, mu, tau) flavor axis. Active tau spectra remain unavailable.
Zero-rate channels return zero without constructing a conditional decay
distribution. The conditional weights retain each pion's kinetic
excess through the first open float. A genuinely resting secondary
pion produces a delta function that requires a line or bin response.

The complete hadronic deposition example is an exact-rest limit:
``f_eff(x_kd=np.inf)`` evaluates at ``q=2*mx``. A pure-pseudoscalar model at the incoming rest threshold can be supported
there even with kinematically open omitted mixed-mode pairs, because their
t/u rate vanishes at rest. Its default finite recombination velocity makes
that omitted rate active and raises, even at the first representable energy
above rest. Adding a scalar coupling can also make it active at exact rest. This is
not a finite-velocity hadronic CMB acceptance claim. Energy deposition
uses the same continuum-plus-primary-line bookkeeping, divides by
``2*mx``, counts both electron charges, and reads electron efficiencies
at kinetic energy while weighting deposited energy by total energy.
Primary pair boxes are integrated on their finite energy support in
the detector and CMB folds, including narrow boxes. The model applies
the charge and particle-count factors.

For a physical mediator-like pair, hadronic decay marginals are conditioned
by the decay-mode eigenvector at its physical mass, rather than the
scattering response at the pair-production energy. The pion-rest response
is boosted first through the pion distribution and then through the
mediator motion. Prompt pion lines retain their two-boost support;
continuum preparation uses numerical rest-frame tables and production
quadrature. Count and first-moment checks constrain that approximation;
they do not establish a uniform pointwise error bound at every endpoint. The pair uses inclusive ``2*B_decay`` weighting, keeping
invisible widths in the denominator. Neutral-pion Dalitz pairs, charged
polarized decay chains and radiative production photons each enter once.
Vector-open pair decays require complete high-energy physical widths and
are unavailable. Higher-multiplicity production, unsupported decay widths,
active tau decays, or violation of the stated prompt/narrow/on-shell
conditions prevent an inclusive observation. Specifically, pair injection
requires a positive physical width, ``Gamma/m_mode < 1e-3``,
``c*tau < 1 mm`` and ``q-2*m_mode > 10*Gamma``. Coherent on-shell pair
production itself also enforces the ten-width threshold separation.
These cuts restrict the approximation; they are not a derived accuracy
guarantee. An isolated off-pole width override does not replace the physical
width used for these decay and promptness checks. Two independent on-shell
decays and isotropic boosts are narrow-width approximations; they do not
supply finite-width correlations, higher chiral orders or a precision
high-energy hadronic model. Supported exclusive ``a a`` injection can
remain available when other open modes prevent a complete annihilation
spectrum or a CMB/detector total.

The model's common-inverse and completeness guards also apply to
observation calls. ``allow_lo_extrapolation=True`` authorizes only the
specified indicative common-mass LO evaluation; it does not fill missing
production channels or enlarge the stable-decay and physical-width domains.
An exclusive hadronic spectrum or primary line remains useful even when
a branching-weighted total is refused. In particular, success for an
exclusive vector-photon channel is not permission to construct an
inclusive high-energy photon or deposition total.

Five source families and a low-mass rate example
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``PseudoScalarSource.yukawa(strength, ...)`` sets
``g_f=strength*m_f/vh`` using Hazma's masses; ``gluonic(strength, ...)``
sets ``c_g``; ``isovector(strength, ...)`` sets the light density source;
``electron_only(strength, ...)`` sets ``g_e``; and
``mixed_cp(g_s=..., g_p=..., g_e=..., ...)`` specifies scalar/pseudoscalar
Dirac couplings and an electron source. The five packaged
``source-yukawa.json``, ``source-gluonic.json``, ``source-isovector.json``,
``source-electron-only.json`` and ``source-mixed-cp.json`` files reproduce
these input families. They are illustrative serialized requests, distinct
from the numerical L/C/H/P acceptance cards below. Loading a card does
not establish every observable's physical support.

The electron-only card gives an isolated low-mass example, with no anomaly
mass input required. Independent two-body phase space and the finite
triangle give ``Gamma_ee=0.0007957643257600345 MeV``,
``Gamma_gg=8.138846374672187e-11 MeV`` and
``Gamma_xx=0.2756644477108961 MeV`` for alpha=1/137.04 and
m_e=0.5109989461 MeV. The total is 0.2764602121180446 MeV.
At q=100 MeV its electron Møller rate is
``1.7682898951800819e-12 MeV^-2``. These are rates and physical widths,
not a generic observation acceptance claim.

.. doctest::

    >>> from hazma.pseudo_scalar_mediator import PseudoScalarSource, PseudoScalarMediator
    >>> source = PseudoScalarSource.electron_only(
    ...     0.01, dm_mass_mev=50, mediator_mass_mev=200, scale_mev=1e6, g_p=0.2)
    >>> restored = PseudoScalarSource.from_json(source.to_json())
    >>> restored.fingerprint == source.fingerprint
    True
    >>> generic = PseudoScalarMediator.from_source(source)
    >>> round(float(generic.partial_widths()["total"]), 9)
    0.276460212
    >>> format(generic.annihilation_sigma_v(100.)["e e"], ".8e")
    '1.76828990e-12'

Restricted constructor
------------------------

The direct constructor is a separately bounded convenience interface.
The restrictions and numerical L/C/H/P cards in the remaining sections
refer to this interface, rather than the generic source-card family.

``hazma.pseudo_scalar_mediator.PseudoScalarMediator`` describes Dirac dark
matter coupled to a real spin-zero pseudoscalar. Its immutable constructor is::

    PseudoScalarMediator(mx, ma, g_chi, *, g_e=0.0, g_mu=0.0,
                        isovector=0.0, scale=1e6, photon_contact=0.0)

Masses and ``scale`` are in MeV; all couplings are signed, real and
dimensionless. Inputs must be finite scalars, with positive masses and scale,
``mx, ma <= 600``, and ``abs(g_chi), abs(g_e), abs(g_mu) <= 1``.
There is no arbitrary width override. This is a restricted low-energy
model, without a specified ultraviolet completion.

Sources and validity
----------------------

With ``isovector=0``, the isolated mass-basis interactions use the convention

.. math::

   \mathcal L\supset-i a\left(g_\chi\bar\chi\gamma_5\chi+
   g_e\bar e\gamma_5 e+g_\mu\bar\mu\gamma_5\mu\right)
   +\frac{h_{\rm local}}4aF_{\mu\nu}\widetilde F^{\mu\nu},
   \qquad h_{\rm local}=\frac{\alpha c_\gamma}{2\pi\Lambda}.

Here ``photon_contact`` is :math:`c_\gamma` and ``scale`` is
:math:`\Lambda` in MeV. The electron/muon triangles interfere with this
signed contact. In the nonderivative mass basis their form factor is
``B1(tau)-1``, with
``tau=4*m_l**2/q**2``, and tends to -1 for a heavy lepton. Using the
derivative-basis ``B1`` instead requires the corresponding anomalous contact
shift. See `Bauer et al., 1708.00443, equations 12–15
<https://arxiv.org/abs/1708.00443>`_ and `Bauer et al., 2012.12272,
section 2.3 <https://arxiv.org/abs/2012.12272>`_. The isolated propagator uses
the fixed physical on-shell total width, including photons and invisible
``x x`` decays, and an off-shell photon numerator.

Nonzero ``isovector`` selects only the real derivative light-quark source
``isovector*(1,-1,0)`` and requires ``g_e=g_mu=0``. It uses a common dressed
``(a, pi0)`` inverse with signed photon, dark and three-pion cuts included
once each. The kinetic matrix is
``[[1+epsilon**2, -epsilon], [-epsilon, 1]]``, where
``epsilon=isovector*fpi/scale``. Here ``ma`` is a bare quadratic-action
parameter, rather than a physical pole mass. The isolated model removes
the pion field at its declared order; it is not the zero-mixing limit of
the full two-field inverse, which retains a common photon cut.

The chosen approximation bounds are ``abs(epsilon) <= 0.1`` and
``abs(h_local)*600 MeV <= 0.1``. Active production is evaluated only through
600 MeV. These bounds do not guarantee precision. The hadronic calculation
uses leading-order SU(2) chiral vertices with all external pion masses set
to the neutral-pion mass. Three-body phase space is weighted by those
vertices, rather than a flat phase-space decay. The neutral event rate
includes ``1/3!`` once; its yield sums three labeled pion distributions.

.. list-table:: Support by observable
   :header-rows: 1
   :widths: 27 36 37

   * - Observable
     - Isolated lepton/contact source
     - Real isovector source
   * - Exclusive rates
     - ``e e``, ``mu mu``, ``g g``, ``a a`` through 600 MeV
     - ``g g``, ``pi pi pi0``, ``pi0 pi0 pi0`` through 600 MeV
   * - Complete rates and branching fractions
     - Refused for ``q > 3*ma`` because three-mediator production is missing
     - Refused above twice the lightest physical quadratic-mode mass because mixed-mode pairs are missing
   * - Physical widths and resonance metadata
     - Physical isolated widths, including invisible decays
     - Narrow separated quadratic-mode projections; every mode must be below the three-pion threshold
   * - Prompt moving-mediator yields
     - Independent on-shell ``a a`` decays with physical decay branching fractions
     - Mixed physical-mode cascades unavailable
   * - Hadronic photons and neutrinos
     - Inactive channels return zero
     - Exclusive common-mass pion-decay approximation
   * - Hadronic positrons and deposition
     - Inactive channels return zero
     - Refused when active: neutral-pion Dalitz pairs are unavailable

Coherent widths use generalized real modes normalized by ``v.T Z v=1``,
with cut projection ``Gamma_F=v.T B_F v/m``. They require
``Gamma/m < 1e-3`` and mode separation greater than ten times the summed
widths. An ambiguous mediator-like mode assignment raises. These are
narrow real-mode approximations, not full complex-pole determinations;
finite-mixing external-pion LSZ residues above three-pion threshold are
unavailable. ``annihilation_resonances()`` reports these physical-mode
masses and widths in MeV, while ``partial_widths()`` selects the
mediator-like mode and includes ``x x`` and ``total``.

Missing mixed-mode pairs block aggregate results even at an interference
zero of a modeled channel. An exclusive function from
``annihilation_sigma_v_funcs()`` can remain valid when a total is refused.
Exact inactive or closed channels return zero. An array request raises if
any accessible active entry is unsupported. Detector convolutions, line
dictionaries, weighted spectra and CMB helpers inherit these aggregate
guards; successful exclusive rate evaluation does not establish their
availability.

Radiative hadronic production, direct Dalitz channels, isospin breaking,
rescattering, dispersive self-energies, higher multiplicities and strange,
singlet, gluon and tau sources are omitted. Hadronic photon yields use the
existing neutral-pion two-photon approximation. Neutral-pion Dalitz
positrons are absent, including in the charged-three-pion channel that
contains a neutral pion. Its exact zero from a two-photon-only pion decay
must not be interpreted as a complete physical positron yield. Hadronic
CMB acceptance is consequently unavailable. The 600 MeV exclusive kernel
ceiling is not an inclusive physics-validity claim.

Rates, spectra and observations
---------------------------------

``annihilation_sigma_v(e_cm)`` returns exclusive rates and ``total`` in
MeV^-2 per chi–antichi pair, without a population factor. The velocity is
``v_Moller=2*sqrt(1-4*mx**2/e_cm**2)``. Cross sections in
``annihilation_cross_sections(e_cm)`` divide by this velocity and can
diverge at incoming threshold while the s-wave rate remains finite.
``annihilation_branching_fractions(e_cm)`` uses rates, including ``a a``
but excluding elastic ``x x``; a zero total gives zero fractions.
Rate inputs accept scalars or NumPy arrays and preserve their shapes.

The exclusive labels are ``e e``, ``mu mu``, ``g g``, ``pi pi pi0``,
``pi0 pi0 pi0`` and ``a a``. For scalar CM energy ``cme``,
``dnde_photon(energies, cme, final_state)``, ``dnde_positron(...)`` and
``dnde_neutrino(...)`` return unweighted yields per annihilation event in
MeV^-1. Product energies are nonnegative MeV; positron energies are total
energies. Photon/positron scalar input returns a scalar; arrays preserve
shape. Neutrinos count nu plus antinu, without oscillations, with shape
``(3, *energies.shape)`` in electron, muon, tau order, including ``(3,)``
for scalar input.

``spectra(e_gams, e_cm)`` and ``positron_spectra(e_ps, e_cm)`` return
annihilation-branching-weighted continuum dictionaries with ``total``.
``total_spectrum``, ``total_positron_spectrum`` and
``total_neutrino_spectrum(energies, cme)`` give their respective totals.

Primary ``g g`` gives two photons at ``e_cm/2`` and primary ``e e`` gives
one positron there. These delta functions are excluded from pointwise
continua and supplied separately by ``gamma_ray_lines(e_cm)`` and
``positron_lines(e_cm)``. Their ``bf`` is a channel branching fraction,
not a particle count; inherited consumers apply multiplicity. There are
no primary neutrino lines. Electron-pair continuum positrons are zero;
muon pairs give one muon-decay positron and two muon-decay neutrino
spectra. Positrons count e+ only; charge-summed e± is twice the e+ yield.
Photon production radiation uses collinear Altarelli–Parisi radiation,
not an exact pseudoscalar hard-photon matrix element.

For ``a a``, two independent mediator decays contribute
``2*sum(B_decay*yield_decay)``. Invisible decays stay in the physical
total-width denominator and give zero visible yield. Boosted decay lines
are boxes in the continuum: the photon box integrates to ``4*B_gamma``
and the electron-decay positron box to ``2*B_e``. Prompt cascades require
positive width, ``Gamma/ma < 1e-3``, ``c*tau < 1 mm`` and
``cme-2*ma > 10*Gamma``. These chosen narrow-width and promptness cuts
are approximation domains, not error estimates.

The inherited ``total_conv_spectrum_fn`` and ``binned_limit`` include
primary lines and continua. The symmetric Dirac gamma-ray flux uses
``J*dOmega/(16*pi*mx**2)``. ``f_eff(x_kd=1e-4)`` deposits energy per
annihilating pair divided by ``2*mx``; ``cmb_limit(x_kd=1e-4, p_ann=...)``
returns ``2*p_ann*mx/f_eff`` in cm^3/s when ``p_ann`` is in
cm^3/s/MeV. The CMB helper counts both charges and evaluates electron
response tables at kinetic energy; do not add another factor of two.
A supported isolated source permits these calculations; active missing
channels or unsupported cascades cause them to raise.

Reproducible cards and example
--------------------------------

Four JSON cards are installed in ``hazma/pseudo_scalar_mediator/benchmarks``.
Each records explicit constants, MeV units, constructor arguments,
independent references and its support scope. They use Hazma's
``alpha=1/137.04`` and ``fpi=92.2138 MeV``; substituting other constants
changes loop widths and chiral phase-space integrals.

* ``card-l.json``: isolated widths and threshold rates, plus separately
  labeled full-CMB implementation regressions. The independent detector
  check folds AP photons and two primary photons with a Gaussian response;
  the inherited 1000-point grid agrees within 0.6% for the 45–65 MeV bin.
  A direct deposition-table/AP fold agrees with full ``f_eff`` within
  2e-4 relative.
* ``card-c.json``: coherent photon cancellation at ``sqrt(3)*m_pi0`` and
  generalized quadratic modes. ``q=180 MeV`` is below missing pair opening;
  the 320 MeV pole neighborhood is exclusive evidence only.
* ``card-h.json``: adaptive three-body phase-space integrals at 450 and
  600 MeV for charged and neutral modes; exclusive evidence only.
* ``card-p.json``: physical decay widths, photon-box edges and two-decay
  counts at 310 MeV. Its separately labeled t/u spin-sum production pin
  includes the identical-particle phase-space factor once.

From a source checkout, reproduce the independent decay, mode and
phase-space values without importing the production model::

    python hazma/pseudo_scalar_mediator/benchmarks/reproduce.py

The reference script checks float64/adaptive-quadrature agreement at
2e-11 relative. The CMB values are implementation regressions, not
published independent predictions. The script does not reproduce the
separately labeled pair spin-sum pin or the detector/CMB folds.

The following uses the public API and keeps primary lines separate:

.. doctest::

    >>> import numpy as np
    >>> from hazma.pseudo_scalar_mediator import PseudoScalarMediator
    >>> model = PseudoScalarMediator(55, 250, 0.2, g_e=0.008, g_mu=-0.025)
    >>> rates = model.annihilation_sigma_v(np.array([109., 110., 111.]))
    >>> bool(rates["total"][0] == 0 and rates["total"][1] > 0)
    True
    >>> model.dnde_photon(10., 110., "g g")
    0.0
    >>> model.gamma_ray_lines(110.)["g g"]["energy"]
    55.0
    >>> model.total_spectrum(np.array([1., 10.]), 110.).shape
    (2,)
    >>> round(float(model.f_eff()), 3)
    0.977

API reference
-----------------

.. autoclass:: hazma.pseudo_scalar_mediator.PseudoScalarMediator
   :members:
   :show-inheritance:

.. autoclass:: hazma.pseudo_scalar_mediator.PseudoScalarSource
   :members:

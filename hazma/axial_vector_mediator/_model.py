"""The axial-vector mediator model, its annihilation rates and its yields."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import fields
from functools import partial

import numpy as np

from hazma import parameters
from hazma._core import axial as _axial
from hazma._core import axial_vector_mediator as _rates
from hazma.cmb import f_eff_ep, f_eff_g, vx_cmb
from hazma.form_factors.axial import (
    MIXING_GUARD,
    AxialCurrent,
    AxialFormFactorGammaGamma,
    AxialFormFactorPi0Pi0Pi0,
    AxialFormFactorPiPiPi0,
    InvisibleCut,
    TriangleCouplings,
)
from hazma.form_factors.axial._sources import _finite_real
from hazma.form_factors.axial._three_pi import _real_array
from hazma.hazma_errors import PerturbativityWarning, UnsupportedDomainError
from hazma.theory import TheoryAnn
from hazma.utils import RealOrRealArray  # noqa: TC001 - annotations resolve at runtime

from ._couplings import LeptonCouplings
from ._domains import DomainFlags, domain_declarations
from ._invisible import InvisibleMesonDecays

_FERMION_PAIRS = ("e e", "mu mu", "tau tau", "ve ve", "vm vm", "vt vt")
_THREE_PIONS = ("pi pi pi0", "pi0 pi0 pi0")
_ETA_PION_PAIRS = ("eta pi pi", "eta pi0 pi0")
_RADIATIVE_MASSES = {
    "pi0 g": parameters.neutral_pion_mass,
    "eta g": parameters.eta_mass,
    "etap g": parameters.eta_prime_mass,
}
_HADRONIC_THRESHOLDS = {
    d.channel: d.threshold_mev
    for d in domain_declarations("chpt")
    if d.channel
    in ("pi pi", "k k", "k0 k0", "pi0 g", "eta g", "etap g", "eta pi pi", "eta pi0 pi0")
}
_VECTOR_CHANNELS = frozenset(
    d.channel for d in domain_declarations("chpt") if d.source == "vector"
)
_RCHT_CHARGED_THREE_PION_THRESHOLD = (
    2.0 * parameters.charged_pion_mass + parameters.neutral_pion_mass
)
#: Final states with only a source-longitudinal response.
_LONGITUDINAL_ONLY = ("pi0 pi0 pi0", "eta pi0 pi0", "g g")
_PRODUCTS = ("photon", "positron", "electron_positron", "neutrino")
_NEUTRINO_FLAVORS = {"ve ve": 0, "vm vm": 1, "vt vt": 2}
#: The fermion-pair decays with a cascade kernel, by the kernel's lepton name.
_CASCADE_LEPTONS = {
    "e e": "e",
    "mu mu": "mu",
    "ve ve": "ve",
    "vm vm": "vm",
    "vt vt": "vt",
}
#: The lepton pairs whose prompt photons take the Altarelli-Parisi
#: approximation; ``"pi pi pi0"`` radiates exactly.
_RADIATING_PAIRS = ("e e", "mu mu")
#: The π⁰ and π± masses of the LO three-pion current, one common mass.
_PION_MASSES = (parameters.neutral_pion_mass, parameters.neutral_pion_mass)
#: Absolute tolerance of a helicity density's Hermiticity, trace and spectrum.
_DENSITY_ATOL = 1e-12
#: The deposited products of a cascade, each with its efficiency table, rest
#: mass in MeV and lower limit in MeV, as `TheoryCMB.f_eff` folds them:
#: photons below the photon table are not counted, and an electron below the
#: e± table's first kinetic energy takes its first fraction.
_DEPOSITED = (
    (
        "photon",
        (np.ascontiguousarray(f_eff_g.x), np.ascontiguousarray(f_eff_g.y)),
        0.0,
        float(f_eff_g.x[0]),
    ),
    (
        "charged_lepton",
        (np.ascontiguousarray(f_eff_ep.x), np.ascontiguousarray(f_eff_ep.y)),
        parameters.electron_mass,
        parameters.electron_mass,
    ),
)


def _line_multiplicity(final_state: str, product: str) -> float | np.ndarray | None:
    """Return a final state's primary-line multiplicity of ``product``, if any."""
    if product == "photon":
        if final_state == "g g":
            return 2.0
        if final_state in _RADIATIVE_MASSES:
            return 1.0
    if product == "positron" and final_state == "e e":
        return 1.0
    if product == "electron_positron" and final_state == "e e":
        return 2.0
    if product == "neutrino" and final_state in _NEUTRINO_FLAVORS:
        multiplicity = np.zeros(3)
        multiplicity[_NEUTRINO_FLAVORS[final_state]] = 2.0
        return multiplicity
    return None


def _line_energy(final_state: str, e_cm: float) -> float:
    """Return the energy of a primary line in MeV."""
    recoil_mass = _RADIATIVE_MASSES.get(final_state, 0.0)
    return (
        0.5 * (e_cm - recoil_mass) * (1.0 + recoil_mass / e_cm)
        if recoil_mass
        else e_cm / 2.0
    )


def _scalar_or_array(value: np.ndarray) -> float | np.ndarray:
    return value.item() if value.ndim == 0 else value


def _helicity_fractions(density: np.ndarray) -> tuple[float, float, float]:
    """Validate a mediator's helicity density and return its diagonal.

    The density is a 3x3 matrix in the helicity basis (+1, 0, -1) along the
    mediator's flight direction; the diagonal is ``(F₊, F₀, F₋)``.
    """
    rho = np.asarray(density)
    if rho.shape != (3, 3) or not np.issubdtype(rho.dtype, np.number):
        raise ValueError("density must be a 3x3 numeric matrix.")
    rho = rho.astype(complex)
    if not np.all(np.isfinite(rho)):
        raise ValueError("density must be finite.")
    if np.max(np.abs(rho - rho.conj().T)) > _DENSITY_ATOL:
        raise ValueError("density must be Hermitian.")
    if abs(np.trace(rho) - 1.0) > _DENSITY_ATOL:
        raise ValueError("density must have unit trace.")
    if np.linalg.eigvalsh(rho).min() < -_DENSITY_ATOL:
        raise ValueError("density must be positive semidefinite.")
    plus, zero, minus = np.clip(np.diag(rho).real, 0.0, 1.0)
    return float(plus), float(zero), float(minus)


def _parameter(name: str, doc: str, *, positive: bool = False) -> property:
    """A validated scalar parameter whose change recomputes the width."""
    attribute = f"_{name}"

    def get(self: AxialVectorMediator) -> float:
        return getattr(self, attribute)

    def set_(self: AxialVectorMediator, value: float) -> None:
        self._assign(attribute, _finite_real(value, name, positive=positive))

    return property(get, set_, doc=doc)


class AxialVectorMediator(TheoryAnn):
    r"""Spin-one mediator with vector and axial couplings to Dirac dark matter.

    The mediator couples as
    :math:`Z'_\mu\bar\chi\gamma^\mu(g_V^\chi + g_A^\chi\gamma_5)\chi`
    to the dark matter, through vector and axial light-quark currents
    to hadrons, and through ``leptons`` to the leptons.

    Parameters
    ----------
    mx : float
        Dark-matter mass in MeV, positive.
    mv : float
        Mediator mass in MeV, positive.
    gvxx, gaxx : float
        Dimensionless dark-matter vector and axial couplings.
    quarks : AxialCurrent
        Axial light-quark source :math:`G_A`.
    gvuu, gvdd, gvss : float, optional
        Dimensionless vector couplings to the up, down and strange quarks.
        Each defaults to zero.
    leptons : LeptonCouplings
        Charged-lepton and neutrino couplings.
    gacc : float
        Dimensionless charm axial coupling, which enters only the
        :math:`\gamma\gamma` triangle.
    theory : {"chpt", "rcht"}
        ``"chpt"`` uses U(3) LO chiral perturbation theory with the WZW
        action. ``"rcht"`` uses HLS with an :math:`a_1` nonet. Each instance
        uses one theory.
    width : float, optional
        Total mediator width in MeV that replaces the sum of
        `partial_widths`, nonnegative. Required when the mediator mass
        lies beyond the range of a partial-width calculation or an open
        mediator decay has an unmodeled contribution.

    Notes
    -----
    Single-mediator rates follow the master formula of the mediator note
    (``eq:ax-master``),

    .. math::

        \sigma v = \frac{[g_V^{\chi2}(s + 2m_\chi^2)
        + g_A^{\chi2}(s - 4m_\chi^2)]A_T(s)}{s|s - M^2 + iM\Gamma|^2}
        + \frac{2m_\chi^2g_A^{\chi2}A_L(s)}{sM^4},

    with the transverse and source-longitudinal densities :math:`A_T`,
    :math:`A_L` of each final state in :math:`\mathrm{MeV}^2`. The width
    dresses only the transverse pole; the :math:`A_L` term is a
    non-resonant contact. A partial width is :math:`A_T(M^2)/(2M)`.

    :math:`\sigma v` is :math:`\sigma v_\mathrm{Mol}` per :math:`\chi\bar\chi`
    pair, and the cross section is :math:`\sigma = \sigma v/v_\mathrm{Mol}`
    with the centre-of-mass :math:`v_\mathrm{Mol} = 2\sqrt{1 - 4m_\chi^2/s}`.
    Neither carries a dark-matter population factor, such as the one a
    Dirac flux needs, nor the multiplicity of a particle in its final
    state, such as the two photons of ``"g g"``; the consumers apply those.

    The three-pion axial channels read the isovector component of
    ``quarks``. The ChPT axial three-pion rates use one common pion mass,
    :data:`hazma.parameters.neutral_pion_mass`, through 600 MeV. The RChT
    charged three-pion current uses physical masses through 1600 MeV.
    The active vector and axial sources of each channel are checked
    against their own support. With an axial dark-matter coupling,
    single-mediator rates raise when a parameter of `AxialMesonPoles.mixing_expansion` exceeds
    `MIXING_GUARD`, outside the first-order treatment of the poles. Rates
    also raise on an exact pole of zero width. ChPT vector point-current
    results above 600 MeV are qualitative extrapolations and issue a
    warning. The individual eta-pion rates include the axial longitudinal
    poles and the charged mode's vector box anomaly. The resonance
    charged three-pion rate includes the omega and axial currents.
    Totals and computed widths require the transverse isoscalar axial
    eta-pion currents and the resonance strange-vector three-pion
    current when the respective sources and channels are open.
    The ``"v v"`` rate uses exact coherent t/u fermion exchange and no
    dark-Higgs exchange. Gauge cards alone do not specify scalar masses,
    widths or signed residues. Its production has no mediator-width factor
    or meson-mixing insertion.

    `rest_frame_yields`, `rest_frame_counts` and `rest_frame_lines` give the
    photon, e⁺, e± and neutrino yields of each final state in the
    centre-of-mass frame. `spectra` and `positron_spectra` weight their
    photon and e⁺ continua by the branching fractions, the photons with the
    resolved prompt photons of `rest_frame_resolved_photons` added, and so
    feed the gamma-ray limits and `f_eff` of `TheoryAnn`.
    `mediator_decay_yields` and `mediator_decay_counts` give the same
    products of a moving mediator's decays from its helicity density, and
    `mediator_pair_yields` and `mediator_pair_counts` the inclusive yield of
    a mediator pair. The yields and cascades hold no prompt radiation, and
    `spectra` adds it for direct states and boosted mediator decays:
    `rest_frame_resolved_photons`,
    `mediator_decay_resolved_photons` and their counts give the
    real-emission photons above an infrared cut.
    `mediator_pair_f_eff` is the CMB deposition efficiency of a mediator
    pair. The hadronic rates include two mesons, meson-photon final states,
    and eta plus two pions. `rest_frame_lines` gives their primary photons where
    present. The corresponding continuum and cascade yields, along with
    charged three-pion yields from the RChT or vector current, require
    decay kernels for those currents and raise while such channels contribute.
    """

    def __init__(  # noqa: PLR0913 - the model's parameters
        self,
        mx: float,
        mv: float,
        gvxx: float,
        gaxx: float,
        *,
        quarks: AxialCurrent,
        leptons: LeptonCouplings,
        gacc: float,
        theory: str,
        width: float | None = None,
        gvuu: float = 0.0,
        gvdd: float = 0.0,
        gvss: float = 0.0,
    ) -> None:
        if theory not in ("chpt", "rcht"):
            raise ValueError("theory must be 'chpt' or 'rcht'.")
        self._theory = theory
        self._mx = _finite_real(mx, "mx", positive=True)
        self._mv = _finite_real(mv, "mv", positive=True)
        self._gvxx = _finite_real(gvxx, "gvxx")
        self._gaxx = _finite_real(gaxx, "gaxx")
        self._gacc = _finite_real(gacc, "gacc")
        self._gvuu = _finite_real(gvuu, "gvuu")
        self._gvdd = _finite_real(gvdd, "gvdd")
        self._gvss = _finite_real(gvss, "gvss")
        self._quarks = self._checked_quarks(quarks)
        self._leptons = self._checked_leptons(leptons)
        if width is not None:
            width = _finite_real(width, "width")
            if width < 0.0:
                raise ValueError("width must be nonnegative.")
        self._width_override = width
        self._three_pion_form_factors = {
            "pi pi pi0": AxialFormFactorPiPiPi0(),
            "pi0 pi0 pi0": AxialFormFactorPi0Pi0Pi0(),
        }
        self._gamma_gamma = AxialFormFactorGammaGamma()
        self._update_width()
        self._warn_perturbativity()

    def __repr__(self) -> str:
        return (
            f"AxialVectorMediator(mx={self.mx} MeV, mv={self.mv} MeV, "
            f"gvxx={self.gvxx}, gaxx={self.gaxx}, quarks={self.quarks!r}, "
            f"gvuu={self.gvuu}, gvdd={self.gvdd}, gvss={self.gvss}, "
            f"leptons={self.leptons!r}, gacc={self.gacc}, theory={self.theory!r}, "
            f"width_v={self.width_v} MeV)"
        )

    mx = _parameter("mx", "Dark-matter mass in MeV.", positive=True)
    mv = _parameter("mv", "Mediator mass in MeV.", positive=True)
    gvxx = _parameter("gvxx", "Dimensionless dark-matter vector coupling.")
    gaxx = _parameter("gaxx", "Dimensionless dark-matter axial coupling.")
    gacc = _parameter("gacc", "Dimensionless charm axial coupling.")
    gvuu = _parameter("gvuu", "Dimensionless up-quark vector coupling.")
    gvdd = _parameter("gvdd", "Dimensionless down-quark vector coupling.")
    gvss = _parameter("gvss", "Dimensionless strange-quark vector coupling.")

    @property
    def quarks(self) -> AxialCurrent:
        """Axial light-quark source."""
        return self._quarks

    @quarks.setter
    def quarks(self, quarks: AxialCurrent) -> None:
        self._assign("_quarks", self._checked_quarks(quarks))

    @property
    def leptons(self) -> LeptonCouplings:
        """Charged-lepton and neutrino couplings."""
        return self._leptons

    @leptons.setter
    def leptons(self, leptons: LeptonCouplings) -> None:
        self._assign("_leptons", self._checked_leptons(leptons))

    @property
    def theory(self) -> str:
        """Hadronic theory, fixed at construction."""
        return self._theory

    @property
    def width_v(self) -> float:
        """Total mediator width in MeV: the override if given, else computed."""
        return self._width_v

    @staticmethod
    def _checked_quarks(quarks: AxialCurrent) -> AxialCurrent:
        if not isinstance(quarks, AxialCurrent):
            raise TypeError("quarks must be an AxialCurrent.")
        return quarks

    @staticmethod
    def _checked_leptons(leptons: LeptonCouplings) -> LeptonCouplings:
        if not isinstance(leptons, LeptonCouplings):
            raise TypeError("leptons must be a LeptonCouplings.")
        return leptons

    def _assign(self, attribute: str, value: object) -> None:
        """Set a parameter and recompute the width, or change neither."""
        previous = getattr(self, attribute)
        setattr(self, attribute, value)
        try:
            self._update_width()
        except ValueError:
            setattr(self, attribute, previous)
            raise
        self._warn_perturbativity()

    def _update_width(self) -> None:
        if self._width_override is None:
            self._width_v = self.partial_widths()["total"]
        else:
            self._width_v = self._width_override

    def _fermion_pair(self, final_state: str) -> tuple[float, float, float]:
        """Return ``(mass in MeV, g_V, g_A)`` of a fermion-pair final state."""
        c = self._leptons
        return {
            "e e": (parameters.electron_mass, c.gvee, c.gaee),
            "mu mu": (parameters.muon_mass, c.gvmumu, c.gamumu),
            "tau tau": (parameters.tau_mass, c.gvtautau, c.gatautau),
            "ve ve": (0.0, 0.5 * c.gnue, -0.5 * c.gnue),
            "vm vm": (0.0, 0.5 * c.gnumu, -0.5 * c.gnumu),
            "vt vt": (0.0, 0.5 * c.gnutau, -0.5 * c.gnutau),
        }[final_state]

    def _isovector_quarks(self) -> AxialCurrent:
        """Return the T3 component of ``quarks``, the only one three pions see."""
        c3, _, _ = self._quarks.generator_coefficients
        return AxialCurrent.from_generator_coefficients(
            c3,
            0.0,
            0.0,
            qcd_scheme=self._quarks.qcd_scheme,
            scale_mev=self._quarks.scale_mev,
            provenance=f"isovector component of: {self._quarks.provenance}",
        )

    def _warn_perturbativity(self) -> None:
        couplings = {
            name: getattr(self, name)
            for name in ("gvxx", "gaxx", "gacc", "gvuu", "gvdd", "gvss")
        }
        couplings.update(
            {name: getattr(self._quarks, name) for name in ("gau", "gad", "gas")}
        )
        couplings.update(
            {f.name: getattr(self._leptons, f.name) for f in fields(self._leptons)}
        )
        large = [
            name
            for name, value in couplings.items()
            if abs(value) > np.sqrt(4.0 * np.pi)
        ]
        if large:
            warnings.warn(
                "Couplings exceed sqrt(4 pi), outside the perturbative estimate: "
                + ", ".join(large),
                PerturbativityWarning,
                stacklevel=3,
            )

    def _check_support(self, final_state: str, q: np.ndarray, source: str) -> None:
        declaration = next(
            d
            for d in domain_declarations(self._theory)
            if d.channel == final_state and d.source == source
        )
        if declaration.ceiling_mev is not None and np.any(q > declaration.ceiling_mev):
            raise UnsupportedDomainError(
                f"The {final_state} rate is declared only up to {declaration.ceiling_mev:g} MeV "
                f"for the {self._theory} {source} source."
            )
        if declaration.warning_above_mev is not None and np.any(
            (q > declaration.warning_above_mev) & (q > declaration.threshold_mev)
        ):
            warnings.warn(
                f"The {final_state} ChPT vector point-current result above "
                f"{declaration.warning_above_mev:g} MeV is a qualitative "
                "extrapolation. Use theory='rcht' to include resonances.",
                UserWarning,
                stacklevel=3,
            )

    def _source_active(  # noqa: PLR0911 - distinct source symmetry and dark-current gates
        self, channel: str, source: str, *, decay: bool
    ) -> bool:
        if source == "vector_strange":
            return (
                self._theory == "rcht"
                and self._gvss != 0.0
                and (decay or self._gvxx != 0.0 or self._gaxx != 0.0)
            )
        if source == "axial_transverse":
            _, c8, c0 = self._quarks.generator_coefficients
            return (decay or self._gvxx != 0.0 or self._gaxx != 0.0) and (
                c8 != 0.0 or c0 != 0.0
            )
        if source == "dark":
            return not decay and (self._gvxx != 0.0 or self._gaxx != 0.0)
        if not decay and self._rate_vanishes(channel):
            return False
        if source == "fermion":
            return any(self._fermion_pair(channel)[1:])
        if source == "vector":
            return self._hadronic_vector_active(channel)
        if source == "axial":
            return self._hadronic_axial_active(channel) and (
                channel == "pi pi pi0" or (not decay and self._gaxx != 0.0)
            )
        return not decay and not self._rate_vanishes(channel)

    def domain_flags(
        self, e_cm: RealOrRealArray | None = None, *, stage: str = "annihilation"
    ) -> dict[str, tuple[DomainFlags, ...]]:
        """Return source activity, range, mixing and rate support flags.

        Parameters
        ----------
        e_cm : float or array-like, optional
            Nonnegative invariant energy sqrt(s) in MeV for annihilation.
            Required for annihilation and forbidden for decay.
        stage : {"annihilation", "decay"}
            Decay uses this model's mediator mass in MeV, independent of
            its lab energy, and tests transverse sources alone.

        Returns
        -------
        dict of str to tuple of DomainFlags
            Per-source flags, grouped by channel. Arrays retain ``e_cm``'s
            shape; decay flags are scalar. Channel support requires every
            active open component to be supported; total support requires
            this across all channels. Kernel availability is separate.
        """
        if stage not in ("annihilation", "decay"):
            raise ValueError("stage must be 'annihilation' or 'decay'.")
        decay = stage == "decay"
        if decay:
            if e_cm is not None:
                raise ValueError("Decay domain flags use mv; e_cm must be omitted.")
            q = np.asarray(self._mv)
        else:
            if e_cm is None:
                raise ValueError("Annihilation domain flags require e_cm in MeV.")
            q = _real_array(e_cm, "e_cm")
            if np.any(q < 0.0):
                raise ValueError("e_cm must be nonnegative.")
        mixing = np.ones(q.shape, dtype=bool)
        if not decay and self._gaxx != 0.0:
            # q=0 has no physical annihilation phase space for positive mx.
            physical = q >= 2.0 * self._mx
            if np.any(physical):
                epsilon = self._gamma_gamma.poles.mixing_expansion(
                    np.ascontiguousarray(q[physical]),
                    self._quarks,
                    mediator_mass=self._mv,
                )
                mixing[physical] = np.max(epsilon, axis=0) <= MIXING_GUARD
        result = {}
        for declaration in domain_declarations(self._theory):
            channel, source = declaration.channel, declaration.source
            active = self._source_active(channel, source, decay=decay)
            if decay and not declaration.transverse:
                active = False
            threshold = (
                2.0 * self._mv if source == "dark" else declaration.threshold_mev
            )
            open_ = q > threshold
            if not decay:
                open_ = open_ & (q >= 2.0 * self._mx)
            within = (
                np.ones(q.shape, dtype=bool)
                if declaration.ceiling_mev is None
                else q <= declaration.ceiling_mev
            )
            source_mixing = np.ones(q.shape, dtype=bool) if source == "dark" else mixing
            supported = ~(active & open_) | (declaration.rate & within & source_mixing)
            flag = DomainFlags(
                declaration,
                active,
                _scalar_or_array(np.asarray(open_)),
                _scalar_or_array(np.asarray(within)),
                _scalar_or_array(source_mixing.copy()),
                _scalar_or_array(np.asarray(supported)),
                (
                    _scalar_or_array(
                        np.asarray(active & open_ & (q > declaration.warning_above_mev))
                    )
                    if declaration.warning_above_mev is not None
                    else _scalar_or_array(np.zeros(q.shape, dtype=bool))
                ),
            )
            result[channel] = (*result.get(channel, ()), flag)
        return result

    def _hadronic_vector_active(self, final_state: str) -> bool:
        vector = (self._gvuu, self._gvdd, self._gvss)
        return (
            final_state in _VECTOR_CHANNELS
            and any(vector)
            and _axial.hadronic_vector_active(
                final_state,
                vector,
                self._gamma_gamma.poles._block,
                self._theory == "rcht",
            )
        )

    def _hadronic_axial_active(self, final_state: str) -> bool:
        c3, c8, c0 = self._quarks.generator_coefficients
        if final_state in _THREE_PIONS:
            return c3 != 0.0
        return final_state in _ETA_PION_PAIRS and (c8 != 0.0 or c0 != 0.0)

    def _hadronic_densities(
        self, final_state: str, q: np.ndarray, *, decay: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate the active light-quark currents at invariant energies in MeV."""
        transverse, longitudinal = np.zeros_like(q), np.zeros_like(q)
        vector = self._hadronic_vector_active(final_state)
        axial = self._hadronic_axial_active(final_state) and (
            final_state == "pi pi pi0" or (not decay and self._gaxx != 0.0)
        )
        lo_pions = final_state in _THREE_PIONS and self._theory == "chpt"
        if axial and lo_pions:
            form_factor = self._three_pion_form_factors[final_state]
            self._check_support(final_state, q, "axial")
            result = form_factor.spectral_functions(q, self._isovector_quarks())
            transverse += result.transverse
            longitudinal += result.source_longitudinal
        elif axial:
            self._check_support(final_state, q, "axial")
        if vector:
            self._check_support(final_state, q, "vector")
        if vector or (axial and not lo_pions):
            quarks = self._quarks
            kernel_transverse, kernel_longitudinal = _axial.hadronic_densities(
                final_state,
                q,
                (self._gvuu, self._gvdd, self._gvss) if vector else (0.0, 0.0, 0.0),
                (quarks.gau, quarks.gad, quarks.gas) if axial else (0.0, 0.0, 0.0),
                self._gamma_gamma.poles._block,
                None if decay else self._invisible_cut()._kernel,
                self._theory == "rcht",
            )
            transverse += kernel_transverse
            longitudinal += kernel_longitudinal
        return transverse, longitudinal

    def _densities(
        self, final_state: str, q: np.ndarray, *, decay: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(A_T, A_L)`` in MeV² of a final state at 1-D energies ``q``."""
        if final_state in _FERMION_PAIRS:
            mass, vector, axial = self._fermion_pair(final_state)
            return _rates.fermion_pair_densities(q, mass, vector, axial, 1.0)
        if final_state != "g g":
            return self._hadronic_densities(final_state, q, decay=decay)
        self._check_support(final_state, q, "triangle")
        result = self._gamma_gamma.spectral_functions(
            q, self._quarks, self._triangles(), invisible=self._invisible_cut()
        )
        return (
            np.ascontiguousarray(result.transverse, dtype=float),
            np.ascontiguousarray(result.source_longitudinal, dtype=float),
        )

    def _rate_vanishes(self, final_state: str) -> bool:
        """Whether a final state's annihilation rate is identically zero."""
        if final_state == "v v":
            return self._gvxx == self._gaxx == 0.0
        needs_axial = final_state in _LONGITUDINAL_ONLY
        if self._gaxx == 0.0 and (needs_axial or self._gvxx == 0.0):
            return True
        if final_state in _FERMION_PAIRS:
            _, vector, axial = self._fermion_pair(final_state)
            return vector == 0.0 and axial == 0.0
        if final_state == "g g":
            leptons = self._leptons
            quarks = (self._quarks.gau, self._quarks.gad, self._quarks.gas)
            return not any(
                (*quarks, leptons.gaee, leptons.gamumu, leptons.gatautau, self._gacc)
            )
        axial = self._hadronic_axial_active(final_state) and (
            self._gaxx != 0.0 or final_state == "pi pi pi0"
        )
        return not axial and not self._hadronic_vector_active(final_state)

    def _triangles(self) -> TriangleCouplings:
        c = self._leptons
        return TriangleCouplings(
            electron=c.gaee, muon=c.gamumu, tau=c.gatautau, charm=self._gacc
        )

    def invisible_meson_decays(self) -> InvisibleMesonDecays:
        """Return the leading-contact invisible meson decays for this model.

        Returns
        -------
        decays : InvisibleMesonDecays
            Immutable snapshot of the current axial quark couplings, dark
            mass/coupling and mediator mass, using this instance's pole card.
            Its pole widths are interpreted as visible widths in MeV.

        Notes
        -----
        This standalone on-shell observable does not use the timelike
        line-shape mixing guard. See :class:`InvisibleMesonDecays` for the
        leading-order scope and caller-supplied limit convention.
        """
        return InvisibleMesonDecays(
            couplings=self._quarks,
            invisible=self._invisible_cut(),
            poles=self._gamma_gamma.poles,
        )

    def _invisible_cut(self) -> InvisibleCut:
        # Annihilation needs s >= 4 mx², so the dark-matter pair cut is
        # always open beneath the poles that the rate probes.
        return InvisibleCut(
            dm_mass=self._mx, dm_axial=self._gaxx, mediator_mass=self._mv
        )

    def _check_mixing(self, q: np.ndarray) -> None:
        epsilon = self._gamma_gamma.poles.mixing_expansion(
            q, self._quarks, mediator_mass=self._mv
        )
        if np.any(np.max(epsilon, axis=0) > MIXING_GUARD):
            raise UnsupportedDomainError(
                "The meson mixing parameter exceeds MIXING_GUARD at this energy, "
                "outside the first-order treatment of the poles."
            )

    @staticmethod
    def list_annihilation_final_states() -> list[str]:
        """Return the annihilation final states this model computes."""
        return [*_FERMION_PAIRS, *_THREE_PIONS, "g g", *_HADRONIC_THRESHOLDS, "v v"]

    def _sigma_v(self, final_state: str, e_cm: RealOrRealArray) -> float | np.ndarray:
        energies = _real_array(e_cm, "e_cm")
        if np.any(energies < 0.0):
            raise ValueError("e_cm must be nonnegative.")
        flat = energies.reshape(-1)
        rate = np.zeros_like(flat)
        thresholds = [
            2.0 * self._mv if d.source == "dark" else d.threshold_mev
            for d in domain_declarations(self._theory)
            if d.channel == final_state
            and d.rate
            and self._source_active(final_state, d.source, decay=False)
        ]
        if not thresholds:
            return _scalar_or_array(rate.reshape(energies.shape))
        open_ = (flat >= 2.0 * self._mx) & (flat > min(thresholds))
        if np.any(open_) and not self._rate_vanishes(final_state):
            q = np.ascontiguousarray(flat[open_])
            if final_state == "v v":
                dark_pair = (self._mx, self._gvxx, self._gaxx, self._mv)
                values = _rates.mediator_pair_sigma_v(q, dark_pair)
            else:
                if self._gaxx != 0.0:
                    # The dropped second mixing insertion rescales only the
                    # longitudinal contact, which needs an axial coupling.
                    self._check_mixing(q)
                transverse, longitudinal = self._densities(final_state, q)
                dark = (self._mx, self._gvxx, self._gaxx, self._mv, self._width_v)
                values = _rates.sigma_v(q, transverse, longitudinal, dark)
            if not np.all(np.isfinite(values)):
                raise ValueError(
                    f"The {final_state} rate is singular at an exact pole of zero "
                    "width."
                )
            rate[open_] = values
        return _scalar_or_array(rate.reshape(energies.shape))

    def _cross_section(
        self, final_state: str, e_cm: RealOrRealArray
    ) -> float | np.ndarray:
        sigma_v = np.asarray(self._sigma_v(final_state, e_cm), dtype=float)
        energies = np.asarray(e_cm, dtype=float)
        value = _rates.cross_section(
            energies.reshape(-1), sigma_v.reshape(-1), self._mx
        )
        return _scalar_or_array(value.reshape(energies.shape))

    def annihilation_sigma_v_funcs(
        self,
    ) -> dict[str, Callable[[RealOrRealArray], float | np.ndarray]]:
        r"""Return functions of ``e_cm`` (MeV) giving :math:`\sigma v_\mathrm{Mol}`.

        Each takes a scalar or array center-of-mass energy in MeV and returns
        :math:`\sigma v_\mathrm{Mol}` per :math:`\chi\bar\chi` pair in
        :math:`\mathrm{MeV}^{-2}` with its shape, zero below
        :math:`2m_\chi` and finite at threshold. The individual eta-pion
        functions return the declared pole and box contributions. The
        resonance charged three-pion function gives the omega and axial
        contributions.
        """
        return {
            fs: partial(self._sigma_v, fs)
            for fs in self.list_annihilation_final_states()
        }

    def annihilation_cross_section_funcs(
        self,
    ) -> dict[str, Callable[[RealOrRealArray], float | np.ndarray]]:
        r"""Return functions of ``e_cm`` (MeV) giving the cross section.

        Each takes a scalar or array center-of-mass energy in MeV and returns
        :math:`\sigma = \sigma v_\mathrm{Mol}/v_\mathrm{Mol}` in
        :math:`\mathrm{MeV}^{-2}` with its shape: zero below :math:`2m_\chi`,
        and infinite at exactly :math:`2m_\chi` for a nonzero s-wave. The
        individual eta-pion functions give the declared pole and box
        contributions. The resonance charged three-pion function gives
        the omega and axial contributions.
        """
        return {
            fs: partial(self._cross_section, fs)
            for fs in self.list_annihilation_final_states()
        }

    def _unmodeled_thresholds(self) -> dict[str, float]:
        """Return the opening energies in MeV of final states without a rate."""
        return {
            d.channel: (2.0 * self._mv if d.source == "dark" else d.threshold_mev)
            for d in domain_declarations(self._theory)
            if not d.rate and self._source_active(d.channel, d.source, decay=False)
        }

    def _require_complete_annihilation(self, e_cm: RealOrRealArray) -> None:
        energies = _real_array(e_cm, "e_cm")
        physical = energies[energies >= 2.0 * self._mx]
        unmodeled = [
            fs
            for fs, threshold in self._unmodeled_thresholds().items()
            if np.any(physical > threshold)
        ]
        if unmodeled:
            raise UnsupportedDomainError(
                "The total annihilation rate is undefined at this energy: "
                f"unmodeled contributions are open for {', '.join(unmodeled)}."
            )

    def annihilation_cross_sections(
        self, e_cm: RealOrRealArray
    ) -> dict[str, float | np.ndarray]:
        r"""Return each cross section and their ``"total"``, in MeV⁻².

        Parameters
        ----------
        e_cm : float or array-like
            Center-of-mass energy in MeV.

        Raises
        ------
        ValueError
            If an unmodeled annihilation contribution is open.
        """
        self._require_complete_annihilation(e_cm)
        return super().annihilation_cross_sections(e_cm)

    def annihilation_sigma_v(
        self, e_cm: RealOrRealArray
    ) -> dict[str, float | np.ndarray]:
        r"""Return each :math:`\sigma v_\mathrm{Mol}` and their ``"total"``, in MeV⁻².

        Parameters
        ----------
        e_cm : float or array-like
            Center-of-mass energy in MeV.

        Raises
        ------
        ValueError
            If an unmodeled annihilation contribution is open.
        """
        self._require_complete_annihilation(e_cm)
        rates = {fs: fn(e_cm) for fs, fn in self.annihilation_sigma_v_funcs().items()}
        rates["total"] = sum(rates.values())
        return rates

    def annihilation_branching_fractions(self, e_cm: float) -> dict[str, float]:
        r"""Return each final state's share of the annihilation rate.

        Computed from :math:`\sigma v_\mathrm{Mol}`, whose ratios equal the
        cross sections' and stay finite at exactly ``2 mx``.

        Raises
        ------
        ValueError
            If an unmodeled annihilation contribution is open.
        """
        rates = self.annihilation_sigma_v(e_cm)
        total = rates.pop("total")
        if total == 0.0:
            return {fs: 0.0 for fs in rates}
        return {fs: rate / total for fs, rate in rates.items()}

    def annihilation_thresholds(self) -> dict[str, float]:
        """Return the center-of-mass energy in MeV at which each final state opens.

        A final state whose rate vanishes identically for these couplings
        never opens and is omitted.
        """
        thresholds = {}
        for d in domain_declarations(self._theory):
            if d.rate and self._source_active(d.channel, d.source, decay=False):
                thresholds[d.channel] = min(
                    thresholds.get(d.channel, np.inf),
                    2.0 * self._mv if d.source == "dark" else d.threshold_mev,
                )
        return {
            fs: thresholds[fs]
            for fs in self.list_annihilation_final_states()
            if fs in thresholds
        }

    def _rcht_resonances(self) -> list[tuple[float, float]]:
        """Return the resonance-current poles that lie in an open channel's range."""
        if self._gvxx == self._gaxx == 0.0:
            return []
        vector = (self._gvuu, self._gvdd, self._gvss)
        quarks = self._quarks
        if not any(vector) and quarks.gau == quarks.gad:
            return []
        axial = (quarks.gau, quarks.gad, quarks.gas)
        block = self._gamma_gamma.poles._block
        poles = set()
        for fs in _VECTOR_CHANNELS:
            declarations = [
                d for d in domain_declarations(self._theory) if d.channel == fs
            ]
            vector_ceiling = next(
                d.ceiling_mev for d in declarations if d.source == "vector"
            )
            opening = _HADRONIC_THRESHOLDS.get(fs, _RCHT_CHARGED_THREE_PION_THRESHOLD)
            axial_only = fs == "pi pi pi0" and not self._hadronic_vector_active(fs)
            ceiling = (
                next(d.ceiling_mev for d in declarations if d.source == "axial")
                if axial_only
                else vector_ceiling
            )
            poles.update(
                (mass, width)
                for mass, width in _axial.hadronic_resonances(fs, vector, axial, block)
                if opening < mass <= ceiling
            )
        return sorted(poles)

    def annihilation_resonances(self) -> list[tuple[float, float]]:
        """Return ``(mass, width)`` in MeV of the mediator and active hadronic poles.

        The poles guide thermal quadrature around narrow peaks.
        """
        resonances = [(self._mv, self._width_v)]
        if not self._rate_vanishes("g g"):
            poles = self._gamma_gamma.poles
            couplings = poles.source_couplings(self._quarks)
            mesons = [
                (poles.pion_mass, poles.pion_width),
                (poles.eta_mass, poles.eta_width),
                (poles.eta_prime_mass, poles.eta_prime_width),
            ]
            resonances.extend(
                meson for meson, c in zip(mesons, couplings, strict=True) if c != 0.0
            )
        if self._theory == "rcht":
            resonances.extend(
                pole for pole in self._rcht_resonances() if pole not in resonances
            )
        return resonances

    def partial_widths(self) -> dict[str, float]:
        r"""Return the mediator partial widths and their ``"total"``, in MeV.

        Each is :math:`A_T(M^2)/(2M)`, with ``"x x"`` the dark-matter pair.
        ``"g g"`` is absent because Landau-Yang forbids it.

        Raises
        ------
        ValueError
            If the mediator mass is past a channel's declared range or an
            active transverse contribution has no provider. A model in that
            case needs the ``width`` argument to set its propagator width;
            the partial-width sum remains unavailable.
        """
        widths = self._visible_widths()
        dm_pair, _ = _rates.fermion_pair_densities(
            np.array([self._mv]), self._mx, self._gvxx, self._gaxx, 1.0
        )
        widths["x x"] = float(dm_pair[0]) / (2.0 * self._mv)
        widths["total"] = sum(widths.values())
        return widths

    def _visible_widths(self) -> dict[str, float]:
        """Return the partial widths in MeV of the decays into Standard Model states."""
        mv = self._mv
        missing = [
            d.channel
            for d in domain_declarations(self._theory)
            if not d.rate
            and d.transverse
            and mv > d.threshold_mev
            and self._source_active(d.channel, d.source, decay=True)
        ]
        if missing:
            raise UnsupportedDomainError(
                "The partial widths are undefined: unmodeled hadronic "
                f"contributions are open for {', '.join(missing)}."
            )
        q = np.array([mv])
        return {
            fs: float(self._densities(fs, q, decay=True)[0][0]) / (2.0 * mv)
            for fs in (*_FERMION_PAIRS, *_THREE_PIONS, *_HADRONIC_THRESHOLDS)
        }

    def _rate_parts(self, final_state: str, e_cm: float) -> tuple[float, float]:
        r"""Return the transverse and longitudinal rates of an open final state.

        Both are :math:`\sigma v` in MeV⁻² at ``e_cm`` in MeV, and sum to its rate.
        """
        q = np.array([e_cm])
        if self._gaxx != 0.0:
            self._check_mixing(q)
        transverse, longitudinal = self._densities(final_state, q)
        dark = (self._mx, self._gvxx, self._gaxx, self._mv, self._width_v)
        zero = np.zeros_like(q)
        return (
            float(_rates.sigma_v(q, transverse, zero, dark)[0]),
            float(_rates.sigma_v(q, zero, longitudinal, dark)[0]),
        )

    def _muon_polarization(self, e_cm: float) -> float:
        """Return the effective polarization of each muon of ``"mu mu"``.

        It is the μ⁻ helicity, the helicity-weighted rate over the rate,
        and equals minus the μ⁺ helicity (see `rest_frame_yields`).
        """
        q = np.array([e_cm])
        mass, vector, axial = self._fermion_pair("mu mu")
        helicity = _rates.fermion_pair_helicity_density(q, mass, vector, axial, 1.0)
        dark = (self._mx, self._gvxx, self._gaxx, self._mv, self._width_v)
        weighted = float(_rates.sigma_v(q, helicity, np.zeros_like(q), dark)[0])
        return weighted / sum(self._rate_parts("mu mu", e_cm))

    def _open_final_states(self, e_cm: float) -> list[str]:
        """Return the final states with a nonzero rate at ``e_cm`` in MeV."""
        return [
            fs
            for fs in self.list_annihilation_final_states()
            if not self._yield_vanishes(fs, e_cm)
        ]

    def _require_hadronic_yield(
        self,
        final_state: str,
        q: float,
        *,
        cascade: bool = False,
        yield_stage: str = "continuum",
    ) -> None:
        for d in domain_declarations(self._theory):
            if (
                d.channel != final_state
                or q <= d.threshold_mev
                or not self._source_active(final_state, d.source, decay=cascade)
            ):
                continue
            if not getattr(d, "cascade" if cascade else yield_stage):
                detail = (
                    "tau decay kernels are unavailable"
                    if final_state == "tau tau"
                    else "this hadronic current has no decay kernel"
                )
                raise UnsupportedDomainError(
                    f"The {final_state} yields are undefined: {detail}."
                )

    def _require_channel_yield(self, final_state: str, e_cm: float) -> None:
        """Refuse an active open missing contribution to one channel's yield."""
        if e_cm < 2.0 * self._mx:
            return
        for d in domain_declarations(self._theory):
            if (
                d.channel == final_state
                and not d.rate
                and e_cm > d.threshold_mev
                and self._source_active(final_state, d.source, decay=False)
            ):
                raise UnsupportedDomainError(
                    f"The {final_state} yields are undefined: "
                    f"the {d.source} contribution is unmodeled."
                )

    def _yield_vanishes(self, final_state: str, e_cm: float) -> bool:
        """Whether the modeled rate establishes an exact-zero channel yield."""
        vanishes = self._sigma_v(final_state, e_cm) == 0.0
        self._require_channel_yield(final_state, e_cm)
        return vanishes

    def _continuum(
        self,
        final_state: str,
        product: str,
        points: np.ndarray,
        e_cm: float,
        *,
        binned: bool,
    ) -> np.ndarray:
        """Return one open final state's continuum yields as rows.

        The rows are ``[e⁺, e⁻]`` for ``"charged_lepton"``, the flavors for
        ``"neutrino"`` and one row for ``"photon"``, with a column per
        energy in ``points``, or per bin between its edges when ``binned``.
        """
        rows = {"photon": 1, "charged_lepton": 2, "neutrino": 3}[product]
        columns = points.size - 1 if binned else points.size
        if self._yield_vanishes(final_state, e_cm):
            return np.zeros((rows, columns))
        if final_state == "v v":
            density = self.mediator_pair_density(e_cm)
            mediator, helicities, decays = self._mediator_decays(e_cm / 2.0, density)
            branching = self._pair_branching_fractions()
            return sum(
                (
                    2.0
                    * branching[fs]
                    * self._cascade(
                        fs, product, points, (mediator, helicities), binned=binned
                    )
                    for fs in decays
                ),
                np.zeros((rows, columns)),
            )
        self._require_hadronic_yield(final_state, e_cm)
        if final_state == "pi0 g" and product == "photon":
            return np.asarray([_rates.radiative_pion_photons(points, binned, e_cm)])
        if final_state == "mu mu":
            polarization = self._muon_polarization(e_cm)
            return _rates.muon_pair_yields(
                product, points, binned, e_cm / 2.0, polarization
            )
        if final_state in _THREE_PIONS:
            transverse, longitudinal = self._rate_parts(final_state, e_cm)
            parents = (
                final_state == "pi0 pi0 pi0",
                e_cm,
                parameters.neutral_pion_mass,
                transverse / (transverse + longitudinal),
            )
            return _rates.three_pion_yields(product, points, binned, parents)
        # Lepton and neutrino pairs and "g g" are primary lines alone.
        # The neutral-pion Dalitz mode is omitted, as for three pions.
        return np.zeros((rows, columns))

    @staticmethod
    def _product_rows(product: str, rows: np.ndarray) -> np.ndarray:
        """Select ``product``'s yield from a final state's continuum rows."""
        if product == "positron":
            return rows[0]
        if product == "electron_positron":
            return rows[0] + rows[1]
        if product == "photon":
            return rows[0]
        return rows

    @staticmethod
    def _kernel_product(product: str) -> str:
        if product not in _PRODUCTS:
            raise ValueError(f"product must be one of {', '.join(_PRODUCTS)}.")
        if product in ("positron", "electron_positron"):
            return "charged_lepton"
        return product

    @staticmethod
    def _check_energies(points: np.ndarray, product: str, name: str) -> None:
        if product == "photon" and np.any(points <= 0.0):
            raise ValueError(f"Photon {name} must be positive.")
        if np.any(points < 0.0):
            raise ValueError(f"{name} must be nonnegative.")

    @classmethod
    def _checked_edges(cls, edges: np.ndarray, product: str) -> np.ndarray:
        """Validate bin edges for ``product`` and return them contiguous."""
        points = _real_array(edges, "edges")
        if (
            points.ndim != 1
            or points.size < 2  # noqa: PLR2004 - a bin needs two edges
            or np.any(np.diff(points) <= 0.0)
        ):
            raise ValueError(
                "edges must be a strictly increasing 1-D array of two or more."
            )
        cls._check_energies(points, product, "edges")
        return np.ascontiguousarray(points)

    def rest_frame_yields(
        self, energies: RealOrRealArray, e_cm: float, *, product: str
    ) -> dict[str, float | np.ndarray]:
        r"""Return each open final state's continuum yield :math:`dN/dE`.

        The yield is per annihilation into that final state, in the
        :math:`\chi\bar\chi` centre-of-mass frame, with every particle of
        the state and of its decays counted and no branching fraction
        applied; `annihilation_branching_fractions` weights the states.
        Primary lines are excluded and given by `rest_frame_lines`;
        `rest_frame_counts` bins both.

        Parameters
        ----------
        energies : float or array_like
            Particle energies in MeV: total energies for e±, positive for
            photons and nonnegative otherwise.
        e_cm : float
            Center-of-mass energy in MeV.
        product : {"photon", "positron", "electron_positron", "neutrino"}
            ``"positron"`` counts e⁺ only, and ``"electron_positron"`` is the
            charge-summed e⁺ + e⁻ injection. ``"neutrino"`` is
            :math:`\nu + \bar\nu` per flavor (e, μ, τ).

        Returns
        -------
        dict of str to float or numpy.ndarray
            :math:`dN/dE` in MeV⁻¹ for each final state with a nonzero rate
            at ``e_cm``, shaped like ``energies``, with a leading flavor axis
            of length 3 for neutrinos.

        Raises
        ------
        ValueError
            If an open channel has no decay kernel for its current,
            or if a rate raises at ``e_cm``.

        Notes
        -----
        Muons and charged pions decay through the Born V-A muon decay with
        a finite electron mass and the muon spin: fully polarized from
        :math:`\pi\to\mu\nu`, and in a ``"mu mu"`` pair with the μ⁻
        helicity of the chiral couplings, which CP gives the μ⁺ as minus
        its helicity, so the pair's e⁺ and e⁻ yields agree. The three
        pions of the LO currents share one mass,
        :data:`hazma.parameters.neutral_pion_mass`, and each decays at its
        production Lorentz factor with its physical mass. Their energy
        spectra mix the transverse and longitudinal Dalitz weights in
        proportion to each one's :math:`\sigma v`. Photons are
        :math:`\pi^0\to\gamma\gamma` and Hazma's unpolarized radiative
        muon and charged-pion decays; the :math:`\pi^0` Dalitz decay is not
        included, and the prompt radiation is `rest_frame_resolved_photons`.
        """
        kernel_product = self._kernel_product(product)
        values = _real_array(energies, "energies")
        self._check_energies(values, product, "energies")
        e_cm = _finite_real(e_cm, "e_cm", positive=True)
        points = np.ascontiguousarray(values.reshape(-1))
        yields = {}
        for fs in self._open_final_states(e_cm):
            rows = self._continuum(fs, kernel_product, points, e_cm, binned=False)
            selected = self._product_rows(product, rows)
            shape = (*selected.shape[:-1], *values.shape)
            yields[fs] = _scalar_or_array(selected.reshape(shape))
        return yields

    def rest_frame_lines(
        self, e_cm: float, *, product: str
    ) -> dict[str, dict[str, float | np.ndarray]]:
        """Return each open final state's primary lines.

        Parameters
        ----------
        e_cm : float
            Center-of-mass energy in MeV.
        product : {"photon", "positron", "electron_positron", "neutrino"}
            As in `rest_frame_yields`.

        Returns
        -------
        dict of str to dict
            For each final state with a line and a nonzero rate,
            ``"energy"`` in MeV and ``"multiplicity"``, the particles per
            annihilation into that state, an array over the flavors
            (e, μ, τ) for neutrinos.
        """
        self._kernel_product(product)
        e_cm = _finite_real(e_cm, "e_cm", positive=True)
        lines = {}
        for fs in self._open_final_states(e_cm):
            multiplicity = _line_multiplicity(fs, product)
            if multiplicity is not None:
                lines[fs] = {
                    "energy": _line_energy(fs, e_cm),
                    "multiplicity": multiplicity,
                }
        return lines

    def rest_frame_counts(
        self, edges: np.ndarray, e_cm: float, *, product: str
    ) -> dict[str, np.ndarray]:
        """Return each open final state's yield in energy bins, lines included.

        Bin ``i`` is ``[edges[i], edges[i + 1])``, and a line exactly at the
        last edge belongs to the last bin. The continuum of a bin of width
        ``ΔE`` tends to ``rest_frame_yields(E) ΔE`` as it shrinks.

        Parameters
        ----------
        edges : array_like
            Strictly increasing bin edges in MeV, at least two: total
            energies for e±, positive for photons and nonnegative otherwise.
        e_cm : float
            Center-of-mass energy in MeV.
        product : {"photon", "positron", "electron_positron", "neutrino"}
            As in `rest_frame_yields`.

        Returns
        -------
        dict of str to numpy.ndarray
            Particles per annihilation into each final state with a nonzero
            rate, one per bin, with a leading flavor axis of length 3 for
            neutrinos.

        Raises
        ------
        ValueError
            As `rest_frame_yields` does.
        """
        kernel_product = self._kernel_product(product)
        points = self._checked_edges(edges, product)
        e_cm = _finite_real(e_cm, "e_cm", positive=True)
        counts = {}
        for fs in self._open_final_states(e_cm):
            rows = self._continuum(fs, kernel_product, points, e_cm, binned=True)
            selected = np.array(self._product_rows(product, rows))
            multiplicity = _line_multiplicity(fs, product)
            if multiplicity is not None:
                energy = _line_energy(fs, e_cm)
                index = np.searchsorted(points, energy, side="right") - 1
                if energy == points[-1]:
                    index = points.size - 2
                if 0 <= index < points.size - 1:
                    selected[..., index] += multiplicity
            counts[fs] = selected
        return counts

    def _radiation(
        self,
        final_state: str,
        points: np.ndarray,
        e_cm: float,
        cut: float,
        *,
        binned: bool,
    ) -> np.ndarray:
        """Return one open final state's resolved photons, as `_continuum` does."""
        if self._yield_vanishes(final_state, e_cm):
            return np.zeros(points.size - 1 if binned else points.size)
        if final_state == "v v":
            density = self.mediator_pair_density(e_cm)
            mediator, helicities, decays = self._mediator_decays(e_cm / 2.0, density)
            branching = self._pair_branching_fractions()
            return sum(
                (
                    2.0
                    * branching[fs]
                    * self._cascade_radiation(
                        fs, points, (mediator, helicities), cut, binned=binned
                    )
                    for fs in decays
                ),
                np.zeros(points.size - 1 if binned else points.size),
            )
        self._require_hadronic_yield(final_state, e_cm, yield_stage="resolved_photons")
        emission = (parameters.alpha_em, cut)
        if final_state == "pi pi pi0":
            transverse, longitudinal = self._rate_parts(final_state, e_cm)
            fraction = transverse / (transverse + longitudinal)
            return _rates.three_pion_radiation(
                points, binned, e_cm, _PION_MASSES, fraction, emission
            )
        if final_state in _RADIATING_PAIRS:
            mass = self._fermion_pair(final_state)[0]
            return _rates.pair_radiation(points, binned, e_cm, mass, emission)
        return np.zeros(points.size - 1 if binned else points.size)

    def rest_frame_resolved_photons(
        self, energies: RealOrRealArray, e_cm: float, *, cut: float
    ) -> dict[str, float | np.ndarray]:
        r"""Return each open final state's resolved prompt photons :math:`dN/dE`.

        The yield is the real emission at :math:`O(\alpha)` per Born
        annihilation into that final state, in the :math:`\chi\bar\chi`
        centre-of-mass frame. For direct states ``cut`` is in that frame;
        for ``"v v"`` it is in each mediator's rest frame. It adds
        to the photons of `rest_frame_yields`, which hold no prompt
        radiation, and like them carries no branching fraction. `spectra`
        already includes it, so do not add it to `spectra` again.

        Parameters
        ----------
        energies : float or array_like
            Positive photon energies in MeV.
        e_cm : float
            Center-of-mass energy in MeV.
        cut : float
            Positive infrared cut in MeV: in the annihilation rest frame
            for direct states, or each mediator's rest frame for ``"v v"``.

        Returns
        -------
        dict of str to float or numpy.ndarray
            :math:`dN/dE` in MeV⁻¹ for each final state with a nonzero rate
            at ``e_cm``, shaped like ``energies``, and zero for the states
            with no radiating particles in their supported decay chains.

        Raises
        ------
        ValueError
            As `rest_frame_yields` does, or if ``cut`` is not positive.

        Notes
        -----
        ``"pi pi pi0"`` is exact at tree level within the LO current. In
        sigma-model coordinates the photon couples only to the external charged
        pions, whose Born vertex sees only their total momentum, so the
        amplitude is the Born current at :math:`\tilde s = (q - p_0)^2`
        times :math:`e[p_+\cdot\epsilon^*/(p_+\cdot k)
        - p_-\cdot\epsilon^*/(p_-\cdot k)]`, for the transverse and the
        source-longitudinal densities alike and at any photon energy. The
        pions share :data:`hazma.parameters.neutral_pion_mass`, as in
        `rest_frame_yields`, and near threshold the yield is sensitive to
        that choice. ``"e e"`` and ``"mu mu"`` take the Altarelli-Parisi
        spectrum of `hazma.spectra.altarelli_parisi.dnde_photon_ap_fermion`
        for each lepton up to the kinematic endpoint, a leading-log
        approximation that needs :math:`\sqrt{s} \gg 2m`: near the
        ``"mu mu"`` threshold its soft limit exceeds the exact eikonal one
        9.2 times at 215 MeV and 1.67 times at 250 MeV. Every final state
        or mediator decay takes exactly one of the two, and generic final-state
        radiation is never added, so no emission is counted twice. The
        virtual corrections, which cancel the logarithm of ``cut``, and the
        :math:`O(\alpha)` recoil and virtual corrections to the decay
        yields are not included.
        """
        values = _real_array(energies, "energies")
        self._check_energies(values, "photon", "energies")
        e_cm = _finite_real(e_cm, "e_cm", positive=True)
        cut = _finite_real(cut, "cut", positive=True)
        points = np.ascontiguousarray(values.reshape(-1))
        return {
            fs: _scalar_or_array(
                self._radiation(fs, points, e_cm, cut, binned=False).reshape(
                    values.shape
                )
            )
            for fs in self._open_final_states(e_cm)
        }

    def rest_frame_resolved_photon_counts(
        self, edges: np.ndarray, e_cm: float, *, cut: float
    ) -> dict[str, np.ndarray]:
        """Return each open final state's resolved prompt photons in energy bins.

        Bin ``i`` is ``[edges[i], edges[i + 1])``, and a bin of width ``ΔE``
        tends to ``rest_frame_resolved_photons(E) ΔE`` as it shrinks.

        Parameters
        ----------
        edges : array_like
            Strictly increasing positive photon bin edges in MeV, at least
            two.
        e_cm : float
            Center-of-mass energy in MeV.
        cut : float
            Positive infrared cut in MeV: in the annihilation rest frame
            for direct states, or each mediator's rest frame for ``"v v"``.

        Returns
        -------
        dict of str to numpy.ndarray
            Photons per Born annihilation into each final state with a
            nonzero rate, one per bin.

        Raises
        ------
        ValueError
            As `rest_frame_resolved_photons` does.
        """
        points = self._checked_edges(edges, "photon")
        e_cm = _finite_real(e_cm, "e_cm", positive=True)
        cut = _finite_real(cut, "cut", positive=True)
        return {
            fs: self._radiation(fs, points, e_cm, cut, binned=True)
            for fs in self._open_final_states(e_cm)
        }

    def _mediator_decays(
        self, mediator_energy: float, density: np.ndarray
    ) -> tuple[tuple[float, float], tuple[float, float, float], list[str]]:
        """Return ``(mass, energy)``, the helicity fractions and the open decays.

        The open decays are those into Standard Model states with a positive
        partial width; the dark-matter pair leaves nothing visible.
        """
        energy = _finite_real(mediator_energy, "mediator_energy", positive=True)
        if energy <= self._mv:
            raise ValueError(
                "mediator_energy must exceed the mediator mass: a mediator at rest "
                "decays into lines."
            )
        helicities = _helicity_fractions(density)
        decays = [fs for fs, width in self._visible_widths().items() if width > 0.0]
        if "tau tau" in decays:
            raise UnsupportedDomainError(
                "The tau tau cascade is undefined: this model has no tau decay "
                "kernels."
            )
        for fs in decays:
            self._require_hadronic_yield(fs, self._mv, cascade=True)
        return (self._mv, energy), helicities, decays

    def _cascade(
        self,
        final_state: str,
        product: str,
        points: np.ndarray,
        state: tuple[tuple[float, float], tuple[float, float, float]],
        *,
        binned: bool,
    ) -> np.ndarray:
        """Return one decay's yields of ``product`` as rows, as `_continuum` does."""
        mediator, helicities = state
        if final_state == "pi pi pi0":
            return _rates.three_pion_cascade_yields(
                product,
                points,
                binned,
                parameters.neutral_pion_mass,
                mediator,
                helicities,
            )
        return _rates.pair_cascade_yields(
            product,
            points,
            binned,
            _CASCADE_LEPTONS[final_state],
            self._fermion_pair(final_state),
            mediator,
            helicities,
        )

    def mediator_decay_yields(
        self,
        energies: RealOrRealArray,
        mediator_energy: float,
        *,
        product: str,
        density: np.ndarray,
    ) -> dict[str, float | np.ndarray]:
        r"""Return the lab yield :math:`dN/dE` of each open mediator decay.

        The yield is per decay of one mediator of lab energy
        ``mediator_energy`` into that final state, with every particle of
        the state and of its decays counted and no branching fraction
        applied; `mediator_pair_yields` gives the inclusive yield of a
        pair. Each decay is boosted from the mediator's rest frame with the
        angular distribution its helicity density gives each daughter.

        Parameters
        ----------
        energies : float or array_like
            Lab particle energies in MeV: total energies for e±, positive for
            photons and nonnegative otherwise.
        mediator_energy : float
            The mediator's lab energy in MeV, above its mass.
        product : {"photon", "positron", "electron_positron", "neutrino"}
            As in `rest_frame_yields`.
        density : array_like
            The mediator's 3x3 helicity density in the basis (+1, 0, -1)
            along its flight direction: Hermitian, positive semidefinite and
            of unit trace. ``numpy.eye(3) / 3`` is the unpolarized mediator.

        Returns
        -------
        dict of str to float or numpy.ndarray
            :math:`dN/dE` in MeV⁻¹ for each decay with a positive partial
            width, shaped like ``energies``, with a leading flavor axis of
            length 3 for neutrinos.

        Raises
        ------
        ValueError
            If ``density`` is not a helicity density, ``mediator_energy`` is
            not above the mass, ``"tau tau"`` is open, or a partial width
            raises.

        Notes
        -----
        The yields depend on the density only through its diagonal, the
        helicity fractions :math:`F_\lambda`, because the off-diagonal
        elements carry the daughters' azimuth about the flight direction.
        A daughter's angular density about that direction is
        :math:`[1 + g(F_+ - F_-)P_1 + h(3F_0 - 1)P_2]/2`, so
        :math:`F_0 = 1/3` with :math:`F_+ = F_-` boosts an isotropic decay;
        pure-vector or pure-axial pair production at threshold is transverse,
        :math:`F_0 = 0`; mixed couplings can produce longitudinal vectors. The
        fermion pairs take their analyzing powers and each fermion's spin
        from the tree-level helicity amplitudes, and a muon decays with its
        lab helicity, which the boost mixes with its spin in the decay
        plane. ``"pi pi pi0"`` comes from the transverse LO current alone,
        with every pion at :data:`hazma.parameters.neutral_pion_mass` as in
        `rest_frame_yields`. Radiative muon and charged-pion photons stay
        unpolarized, the :math:`\pi^0` Dalitz decay is not included, and
        the prompt radiation is `mediator_decay_resolved_photons`.
        """
        kernel_product = self._kernel_product(product)
        values = _real_array(energies, "energies")
        self._check_energies(values, product, "energies")
        mediator, helicities, decays = self._mediator_decays(mediator_energy, density)
        points = np.ascontiguousarray(values.reshape(-1))
        yields = {}
        for fs in decays:
            rows = self._cascade(
                fs, kernel_product, points, (mediator, helicities), binned=False
            )
            selected = self._product_rows(product, rows)
            shape = (*selected.shape[:-1], *values.shape)
            yields[fs] = _scalar_or_array(selected.reshape(shape))
        return yields

    def mediator_decay_counts(
        self,
        edges: np.ndarray,
        mediator_energy: float,
        *,
        product: str,
        density: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Return each open mediator decay's lab yield in energy bins.

        Bin ``i`` is ``[edges[i], edges[i + 1])``. A moving mediator has no
        lines, and a bin of width ``ΔE`` tends to
        ``mediator_decay_yields(E) ΔE`` as it shrinks.

        Parameters
        ----------
        edges : array_like
            Strictly increasing lab bin edges in MeV, at least two: total
            energies for e±, positive for photons and nonnegative otherwise.
        mediator_energy : float
            The mediator's lab energy in MeV, above its mass.
        product : {"photon", "positron", "electron_positron", "neutrino"}
            As in `rest_frame_yields`.
        density : array_like
            The mediator's helicity density, as in `mediator_decay_yields`.

        Returns
        -------
        dict of str to numpy.ndarray
            Particles per decay into each decay with a positive partial
            width, one per bin, with a leading flavor axis of length 3 for
            neutrinos.

        Raises
        ------
        ValueError
            As `mediator_decay_yields` does.
        """
        kernel_product = self._kernel_product(product)
        points = self._checked_edges(edges, product)
        mediator, helicities, decays = self._mediator_decays(mediator_energy, density)
        return {
            fs: self._product_rows(
                product,
                self._cascade(
                    fs, kernel_product, points, (mediator, helicities), binned=True
                ),
            )
            for fs in decays
        }

    def _cascade_radiation(
        self,
        final_state: str,
        points: np.ndarray,
        state: tuple[tuple[float, float], tuple[float, float, float]],
        cut: float,
        *,
        binned: bool,
    ) -> np.ndarray:
        """Return one decay's resolved photons, as `_cascade` does."""
        mediator, helicities = state
        emission = (parameters.alpha_em, cut)
        if final_state == "pi pi pi0":
            return _rates.three_pion_radiation_cascade(
                points, binned, _PION_MASSES, emission, mediator, helicities
            )
        if final_state in _RADIATING_PAIRS:
            return _rates.pair_radiation_cascade(
                points,
                binned,
                self._fermion_pair(final_state),
                emission,
                mediator,
                helicities,
            )
        if final_state in _NEUTRINO_FLAVORS:
            return np.zeros(points.size - 1 if binned else points.size)
        raise UnsupportedDomainError(
            f"The {final_state} resolved-photon cascade is unavailable."
        )

    def mediator_decay_resolved_photons(
        self,
        energies: RealOrRealArray,
        mediator_energy: float,
        *,
        density: np.ndarray,
        cut: float,
    ) -> dict[str, float | np.ndarray]:
        r"""Return the lab resolved prompt photons :math:`dN/dE` of each open decay.

        The yield is the real emission at :math:`O(\alpha)` per Born decay of
        one mediator of lab energy ``mediator_energy`` into that final
        state, of photons above ``cut`` in the mediator's rest frame. It adds
        to the photons of `mediator_decay_yields`.

        Parameters
        ----------
        energies : float or array_like
            Positive lab photon energies in MeV.
        mediator_energy : float
            The mediator's lab energy in MeV, above its mass.
        density : array_like
            The mediator's helicity density, as in `mediator_decay_yields`.
        cut : float
            Infrared cut on the rest-frame photon energy in MeV, positive.

        Returns
        -------
        dict of str to float or numpy.ndarray
            :math:`dN/dE` in MeV⁻¹ for each decay with a positive partial
            width, shaped like ``energies``, and zero for the decays without
            charged particles.

        Raises
        ------
        ValueError
            As `mediator_decay_yields` does, or if ``cut`` is not positive.

        Notes
        -----
        The emission is that of `rest_frame_resolved_photons` at the
        mediator mass. ``"pi pi pi0"`` comes from the transverse current an
        on-shell mediator has, and a photon of rest-frame energy ω has the
        angular density :math:`[f + (3F_0 - 1)h(\omega)P_2(\cos\theta)]/2`
        about the flight direction, with no :math:`P_1` term because the
        current is a polar vector. The Altarelli-Parisi photons of ``"e e"``
        and ``"mu mu"`` are collinear with their leptons and take the
        pair's angular density, whose :math:`P_1` terms cancel between the
        two leptons; the spin correlations of the emission itself are not
        modeled.
        """
        values = _real_array(energies, "energies")
        self._check_energies(values, "photon", "energies")
        cut = _finite_real(cut, "cut", positive=True)
        mediator, helicities, decays = self._mediator_decays(mediator_energy, density)
        points = np.ascontiguousarray(values.reshape(-1))
        state = (mediator, helicities)
        return {
            fs: _scalar_or_array(
                self._cascade_radiation(fs, points, state, cut, binned=False).reshape(
                    values.shape
                )
            )
            for fs in decays
        }

    def mediator_decay_resolved_photon_counts(
        self,
        edges: np.ndarray,
        mediator_energy: float,
        *,
        density: np.ndarray,
        cut: float,
    ) -> dict[str, np.ndarray]:
        """Return each open decay's lab resolved prompt photons in energy bins.

        Bin ``i`` is ``[edges[i], edges[i + 1])``, and a bin of width ``ΔE``
        tends to ``mediator_decay_resolved_photons(E) ΔE`` as it shrinks.

        Parameters
        ----------
        edges : array_like
            Strictly increasing positive lab photon bin edges in MeV, at
            least two.
        mediator_energy : float
            The mediator's lab energy in MeV, above its mass.
        density : array_like
            The mediator's helicity density, as in `mediator_decay_yields`.
        cut : float
            Infrared cut on the rest-frame photon energy in MeV, positive.

        Returns
        -------
        dict of str to numpy.ndarray
            Photons per Born decay into each decay with a positive partial
            width, one per bin.

        Raises
        ------
        ValueError
            As `mediator_decay_resolved_photons` does.
        """
        points = self._checked_edges(edges, "photon")
        cut = _finite_real(cut, "cut", positive=True)
        mediator, helicities, decays = self._mediator_decays(mediator_energy, density)
        state = (mediator, helicities)
        return {
            fs: self._cascade_radiation(fs, points, state, cut, binned=True)
            for fs in decays
        }

    def _pair_branching_fractions(self) -> dict[str, float]:
        """Return each open decay's partial width over the total `width_v`."""
        widths = {
            fs: width
            for fs, width in self.partial_widths().items()
            if fs != "total" and width > 0.0
        }
        if widths and self.width_v <= 0.0:
            raise ValueError(
                "The pair yield needs a positive total width, but width is zero "
                "while decays are open."
            )
        return {fs: width / self.width_v for fs, width in widths.items()}

    @staticmethod
    def _inclusive_pair(
        per_decay: dict[str, float | np.ndarray],
        branching: dict[str, float],
        shape: tuple[int, ...],
    ) -> np.ndarray:
        """Return ``2 Σ_f B_f K_f`` over the per-decay yields ``K_f``."""
        total = np.zeros(shape)
        for fs, value in per_decay.items():
            total += 2.0 * branching[fs] * np.asarray(value)
        return total

    def mediator_pair_density(self, e_cm: float | None = None) -> np.ndarray:
        r"""Return the near-threshold production helicity density of either mediator.

        Parameters
        ----------
        e_cm : float, optional
            Centre-of-mass energy in MeV; defaults to ``2 mx``.

        Returns
        -------
        numpy.ndarray
            Dimensionless 3x3 diagonal matrix in the (+1, 0, -1) helicity
            basis along each mediator's flight direction.

        Raises
        ------
        UnsupportedDomainError
            If threshold production has zero rate or the energy lies outside
            the checked threshold-density approximation. The exact t/u rate
            remains available through ``annihilation_sigma_v_funcs()["v v"]``.

        Notes
        -----
        The t/u density is exact at ``e_cm=2 mx``. Finite-energy use requires
        ``v_Moller <= 0.01 min(r, sqrt(1-r))``, with ``r=(mv/mx)**2``.
        A 70-point independent trace scan found maximum absolute longitudinal
        fraction error 1.82928e-4 within this empirical guard; it is not a
        rigorous bound. Gauge cards supply no scalar spectrum or signed
        residues, so no dark-Higgs exchange is inferred from them.
        """
        q = (
            2.0 * self._mx
            if e_cm is None
            else _finite_real(e_cm, "e_cm", positive=True)
        )
        dark = (self._mx, self._gvxx, self._gaxx, self._mv)
        fractions = _rates.mediator_pair_threshold_helicities(dark)
        if q < 2.0 * self._mx or fractions is None:
            raise UnsupportedDomainError(
                "The mediator-pair threshold density is undefined for zero-rate "
                "or closed threshold production."
            )
        r = (self._mv / self._mx) ** 2
        gap = (self._mx - self._mv) * (self._mx + self._mv) / self._mx**2
        velocity = 2.0 * np.sqrt((q - 2.0 * self._mx) * (q + 2.0 * self._mx)) / q
        if velocity > 0.01 * min(r, np.sqrt(gap)):
            raise UnsupportedDomainError(
                "The energy is outside the mediator-pair threshold-density "
                "approximation; provide an explicit conditional density or "
                "request the exact production rate alone."
            )
        return np.diag(fractions)

    def mediator_pair_yields(
        self,
        energies: RealOrRealArray,
        mediator_energy: float,
        *,
        product: str,
        density: np.ndarray | None = None,
    ) -> float | np.ndarray:
        r"""Return the inclusive lab yield :math:`dN/dE` of a mediator pair.

        It is :math:`2\sum_f B_f K_f`, with :math:`K_f` the
        `mediator_decay_yields` of decay :math:`f` and :math:`B_f` its
        branching fraction :math:`\Gamma_f` from `partial_widths` over the
        total width `width_v`, for two mediators of lab
        energy ``mediator_energy`` sharing one helicity density, such as the
        pair of :math:`\chi\bar\chi \to Z'Z'` at threshold. It counts the
        pairs in which only one mediator decays into :math:`f`; the
        probability that both do is :math:`B_f^2`, which is not this yield.

        Parameters
        ----------
        energies, mediator_energy, product
            As in `mediator_decay_yields`.
        density : numpy.ndarray, optional
            Explicit conditional helicity density. If omitted, use
            `mediator_pair_density` at twice ``mediator_energy``.

        Returns
        -------
        float or numpy.ndarray
            :math:`dN/dE` in MeV⁻¹ per pair, shaped like ``energies``, with a
            leading flavor axis of length 3 for neutrinos.

        Raises
        ------
        UnsupportedDomainError
            If density is omitted and `mediator_pair_density` rejects the
            production energy or the zero-rate threshold state.
        ValueError
            As `mediator_decay_yields` does, when `partial_widths` raises
            because a decay this model does not compute is open, even when a
            ``width`` override supplies the total, and when a ``width`` of
            zero leaves open decays without a branching fraction.
        """
        if density is None:
            energy = _finite_real(mediator_energy, "mediator_energy", positive=True)
            density = self.mediator_pair_density(2.0 * energy)
        branching = self._pair_branching_fractions()
        per_decay = self.mediator_decay_yields(
            energies, mediator_energy, product=product, density=density
        )
        shape = np.shape(energies)
        if product == "neutrino":
            shape = (3, *shape)
        return _scalar_or_array(self._inclusive_pair(per_decay, branching, shape))

    def mediator_pair_counts(
        self,
        edges: np.ndarray,
        mediator_energy: float,
        *,
        product: str,
        density: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return the inclusive lab yield of a mediator pair in energy bins.

        It weights `mediator_decay_counts` as `mediator_pair_yields` weights
        `mediator_decay_yields`.

        Parameters
        ----------
        edges, mediator_energy, product
            As in `mediator_decay_counts`.
        density : numpy.ndarray, optional
            Explicit conditional helicity density. If omitted, use
            `mediator_pair_density` at twice ``mediator_energy``.

        Returns
        -------
        numpy.ndarray
            Particles per pair, one per bin, with a leading flavor axis of
            length 3 for neutrinos.

        Raises
        ------
        UnsupportedDomainError
            If density is omitted and `mediator_pair_density` rejects the
            production energy or the zero-rate threshold state.
        ValueError
            As `mediator_pair_yields` does.
        """
        if density is None:
            energy = _finite_real(mediator_energy, "mediator_energy", positive=True)
            density = self.mediator_pair_density(2.0 * energy)
        branching = self._pair_branching_fractions()
        per_decay = self.mediator_decay_counts(
            edges, mediator_energy, product=product, density=density
        )
        bins = np.size(edges) - 1
        shape = (3, bins) if product == "neutrino" else (bins,)
        return self._inclusive_pair(per_decay, branching, shape)

    def _cascade_deposition(
        self,
        final_state: str,
        state: tuple[tuple[float, float], tuple[float, float, float]],
    ) -> float:
        """Return the energy in MeV one decay's photons and e± deposit."""
        mediator, helicities = state
        deposited = 0.0
        for product, efficiency, rest_mass, lower in _DEPOSITED:
            if final_state == "pi pi pi0":
                deposited += _rates.three_pion_cascade_deposition(
                    product,
                    parameters.neutral_pion_mass,
                    mediator,
                    helicities,
                    efficiency,
                    rest_mass,
                    lower,
                )
            else:
                deposited += _rates.pair_cascade_deposition(
                    product,
                    _CASCADE_LEPTONS[final_state],
                    self._fermion_pair(final_state),
                    mediator,
                    helicities,
                    efficiency,
                    rest_mass,
                    lower,
                )
        return deposited

    def mediator_pair_f_eff(
        self, *, density: np.ndarray | None = None, x_kd: float = 1e-4
    ) -> float:
        r"""Return the CMB deposition efficiency of a mediator pair.

        It is the :math:`f_\mathrm{eff}` of annihilation into
        :math:`Z'Z'` alone: the photons and charge-summed e± of
        `mediator_pair_yields`, for two mediators of half the
        centre-of-mass energy that `f_eff` uses at ``x_kd``, folded with
        the deposition curves of arXiv:1506.03811 as `f_eff` folds the
        annihilation spectra and normalized to :math:`2m_\chi`. Like
        `mediator_pair_yields`, it holds no prompt radiation.

        Parameters
        ----------
        density : numpy.ndarray, optional
            The mediators' shared 3x3 helicity density, as in
            `mediator_decay_yields`. If omitted, use the guarded model density
            from `mediator_pair_density`. Pure-vector or pure-axial threshold
            production is transverse, ``diag(1/2, 0, 1/2)``.
        x_kd : float, optional
            :math:`T_\mathrm{kd}/m_\chi`, positive, as in `f_eff`.

        Returns
        -------
        float
            The fraction of the pair's rest energy deposited in the plasma,
            dimensionless.

        Raises
        ------
        UnsupportedDomainError
            If density is omitted and `mediator_pair_density` rejects the
            production energy or the zero-rate threshold state.
        ValueError
            If the CMB centre-of-mass energy does not exceed twice the
            mediator mass, or as `mediator_pair_yields` raises.

        Notes
        -----
        The deposited energy is
        :math:`2\sum_f B_f\int dE\,E\,[f_\gamma(E)\,dN^f_\gamma/dE
        + f_{e^\pm}(E - m_e)\,dN^f_{e^\pm}/dE]` over the decays
        :math:`f` of one mediator, with the integral in Rust, broken at
        every table node and at the ends of an e± box.

        The charged pions of ``pi pi pi0`` decay at their physical mass from
        a common-mass production, as `rest_frame_yields` documents, so such a
        pair injects about 2% more than its rest energy (1224.6 MeV per
        1200 MeV at 600/450 MeV) and its efficiency is correspondingly high
        against an energy-conserving cascade.
        """
        x_kd = _finite_real(x_kd, "x_kd", positive=True)
        e_cm = 2.0 * self._mx * (1.0 + 0.5 * vx_cmb(self._mx, x_kd) ** 2)
        if e_cm <= 2.0 * self._mv:
            raise ValueError(
                "The mediator pair is closed: its energy does not exceed twice "
                "the mediator mass."
            )
        if density is None:
            density = self.mediator_pair_density(e_cm)
        branching = self._pair_branching_fractions()
        mediator, helicities, decays = self._mediator_decays(e_cm / 2.0, density)
        deposited = sum(
            2.0 * branching[fs] * self._cascade_deposition(fs, (mediator, helicities))
            for fs in decays
        )
        return deposited / (2.0 * self._mx)

    def _guarded_spectrum(
        self,
        final_state: str,
        function: Callable[[RealOrRealArray, float], float | np.ndarray],
        e_gams: RealOrRealArray,
        e_cm: float,
    ) -> float | np.ndarray:
        e_cm = _finite_real(e_cm, "e_cm")
        self._require_channel_yield(final_state, e_cm)
        return function(e_gams, e_cm)

    def spectrum_funcs(
        self,
    ) -> dict[str, Callable[[RealOrRealArray, float], float | np.ndarray]]:
        """Return per-channel photon spectra with missing-source checks.

        Each callable accepts photon energies and invariant energy in MeV
        and returns dN/dE in MeV⁻¹ with the photon-energy shape. Active open
        missing contributions raise before the inherited rate-zero shortcut.
        """
        return {
            fs: partial(self._guarded_spectrum, fs, function)
            for fs, function in super().spectrum_funcs().items()
        }

    def positron_spectrum_funcs(
        self,
    ) -> dict[str, Callable[[RealOrRealArray, float], float | np.ndarray]]:
        """Return per-channel positron spectra with missing-source checks.

        Callable arguments, units and shapes follow `spectrum_funcs`, with
        positron energies in place of photon energies.
        """
        return {
            fs: partial(self._guarded_spectrum, fs, function)
            for fs, function in super().positron_spectrum_funcs().items()
        }

    def _spectrum_funcs(
        self,
    ) -> dict[str, Callable[[RealOrRealArray, float], float | np.ndarray]]:
        return {
            fs: partial(self._final_state_photons, fs)
            for fs in self.list_annihilation_final_states()
        }

    def _positron_spectrum_funcs(
        self,
    ) -> dict[str, Callable[[RealOrRealArray, float], float | np.ndarray]]:
        return {
            fs: partial(self._final_state_yield, fs, "positron")
            for fs in self.list_annihilation_final_states()
        }

    def _final_state_yield(
        self, final_state: str, product: str, energies: RealOrRealArray, e_cm: float
    ) -> float | np.ndarray:
        """Return one final state's continuum yield, as `rest_frame_yields`."""
        values = _real_array(energies, "energies")
        self._check_energies(values, product, "energies")
        e_cm = _finite_real(e_cm, "e_cm", positive=True)
        points = np.ascontiguousarray(values.reshape(-1))
        rows = self._continuum(
            final_state, self._kernel_product(product), points, e_cm, binned=False
        )
        return _scalar_or_array(self._product_rows(product, rows).reshape(values.shape))

    def _final_state_photons(
        self, final_state: str, energies: RealOrRealArray, e_cm: float
    ) -> float | np.ndarray:
        """Return one final state's continuum and resolved prompt photons.

        In the centre-of-mass frame the resolved density at a photon energy
        does not depend on an infrared cut below it, so the cut is the
        smallest requested energy. For ``v v`` this cut is divided by the
        largest Doppler factor before evaluating the rest-frame emission.
        """
        continuum = self._final_state_yield(final_state, "photon", energies, e_cm)
        points = np.ascontiguousarray(np.reshape(energies, -1), dtype=float)
        if points.size == 0:
            return continuum
        cut = float(points.min())
        if final_state == "v v" and e_cm > 2.0 * self._mv:
            energy = e_cm / 2.0
            momentum = np.sqrt((energy - self._mv) * (energy + self._mv))
            # The most forward photon maximizes the Doppler shift. A rest
            # cut at this inverse shift retains every requested lab energy.
            cut /= (energy + momentum) / self._mv
        radiation = self._radiation(final_state, points, float(e_cm), cut, binned=False)
        return _scalar_or_array(continuum + radiation.reshape(np.shape(continuum)))

    def _gamma_ray_line_energies(self, e_cm: float) -> dict[str, float]:
        """Return the photon energy in MeV of each line final state."""
        return {
            "g g": e_cm / 2.0,
            **{
                fs: _line_energy(fs, e_cm)
                for fs, mass in _RADIATIVE_MASSES.items()
                if e_cm > mass and self._hadronic_vector_active(fs)
            },
        }

    def _positron_line_energies(self, e_cm: float) -> dict[str, float]:
        """Return the positron energy in MeV of each line final state."""
        return {"e e": e_cm / 2.0}

    def constraints(self) -> dict:
        """Return the model's constraints: none are declared."""
        return {}

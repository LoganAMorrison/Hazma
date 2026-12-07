r"""Spin-zero Dirac models with restricted and source-card rate adapters."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import KW_ONLY, dataclass, replace
from functools import cached_property, partial

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import InterpolatedUnivariateSpline, interp1d
from scipy.linalg import eigh

from hazma import parameters, spectra
from hazma.cmb import f_eff_ep, f_eff_g, vx_cmb
from hazma.spectra.altarelli_parisi import dnde_photon_ap_fermion
from hazma.spectra.boost import boost_delta_function
from hazma.theory import TheoryAnn
from hazma.utils import RealOrRealArray  # noqa: TC001 - runtime annotations

from . import _generic_yields, _lepton_photons, _mixed_cp, _pair, _rates
from ._coherent_flavor import NarrowNeutralModes  # noqa: TC001 - runtime annotations
from ._generic_rates import GenericSourceRates
from ._matching import effective_fermion_couplings
from ._neutral import NeutralPionSystem
from ._source import PseudoScalarSource
from ._three_pion import PionMarginal

_CHANNELS = ("e e", "mu mu", "g g", "pi pi pi0", "pi0 pi0 pi0", "a a")
_HADRONIC = {"pi pi pi0": "pi+ pi- pi0", "pi0 pi0 pi0": "pi0 pi0 pi0"}
_MAX_ENERGY = 600.0
_MAX_EXPANSION = 0.1
_MIN_OVERLAP_DIFFERENCE = 0.1
_MAX_WIDTH_RATIO = 1e-3
_HBAR_C_MEV_MM = 1.973269804e-10
_SOURCE_REST_ORDER = 1024
_SOURCE_DEPOSITION_ORDER = 2048
_SOURCE_MARGINAL_TOL = 1e-5


def _real(value: RealOrRealArray, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind not in "iuf" or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite and real.")
    return np.asarray(array, dtype=float)


def _result(value: RealOrRealArray) -> RealOrRealArray:
    array = np.asarray(value)
    return array.item() if array.ndim == 0 else array


def _deposition_floor(fs: str) -> float:
    return float(f_eff_g.x[0]) if fs == "g g" else parameters.electron_mass


@dataclass(frozen=True)
class PseudoScalarMediator(TheoryAnn):
    r"""Nonderivative lepton portal or restricted real isovector source.

    Parameters
    ----------
    mx, ma : float
        Positive Dirac dark mass and mediator mass parameter, in MeV, at most
        600 MeV. ``ma`` is the on-shell mass only in the isolated domain;
        otherwise it is the bare quadratic-action mass.
    g_chi : float
        Signed dimensionless pseudoscalar dark coupling, with absolute value
        at most one.
    g_e, g_mu : float, optional
        Signed nonderivative electron and muon couplings, each at most one in
        absolute value. Both must vanish when ``isovector`` is nonzero.
    isovector : float, optional
        Real coefficient of the derivative source (1,-1,0). The declared
        leading chiral domain requires ``abs(isovector*fpi/scale) <= 0.1``.
    scale : float, optional
        Positive source scale in MeV.
    photon_contact : float, optional
        Signed dimensionless local photon coefficient in the nonderivative
        mass basis, ``h_local=alpha*photon_contact/(2*pi*scale)``. Require
        ``abs(h_local)*600 MeV <= 0.1``.

    Notes
    -----
    The constructor selects the restricted benchmark below. Use
    :meth:`from_source` for the generic matched source-card rate model.

    Queries are limited to CM energies at most 600 MeV. The isolated domain
    removes the pion field at this order, includes electron/muon triangles,
    and uses the physical fixed on-shell total width including photons and
    invisible decays. It differs from the zero-mixing two-field inverse,
    which retains a common photon cut. The real isovector domain uses one
    shared photon, dark and three-pion inverse, without complex lepton loops.
    Radiative hadronic channels, Dalitz decays, isospin breaking, dispersive
    self-energies and higher multiplicities are omitted. Inclusive coherent
    quantities stop at the first missing physical-mode pair threshold.

    Pure-a cascades use independent on-shell decays, require Gamma/ma < 1e-3,
    c*tau < 1 mm and q-2ma > 10 Gamma. These chosen approximation bounds are
    not accuracy guarantees. Inclusive isolated rates stop above 3ma.
    Production photons use collinear Altarelli-Parisi radiation. All rates
    are per chi-chibar pair in MeV^-2, without a population factor; per-event
    continua use MeV^-1, and positron spectra count e+ only. Parameters are
    immutable so widths and propagators cannot become inconsistent.
    """

    mx: float
    ma: float
    g_chi: float
    _: KW_ONLY
    g_e: float = 0.0
    g_mu: float = 0.0
    isovector: float = 0.0
    scale: float = 1e6
    photon_contact: float = 0.0

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = _real(getattr(self, name), name)
            if value.ndim:
                raise ValueError(f"{name} must be scalar.")
            object.__setattr__(self, name, float(value))
        if min(self.mx, self.ma, self.scale) <= 0:
            raise ValueError("mx, ma and scale must be positive.")
        if max(self.mx, self.ma) > _MAX_ENERGY:
            raise ValueError("Masses must be at most 600 MeV.")
        if max(abs(self.g_chi), abs(self.g_e), abs(self.g_mu)) > 1:
            raise ValueError("Fermion couplings must have absolute value at most one.")
        if abs(self.isovector * parameters.fpi / self.scale) > _MAX_EXPANSION:
            raise ValueError("The isovector expansion requires abs(epsilon) <= 0.1.")
        local = parameters.alpha_em * self.photon_contact / (2 * np.pi * self.scale)
        if abs(local) * _MAX_ENERGY > _MAX_EXPANSION:
            raise ValueError("The local photon coupling exceeds the declared domain.")
        if self.isovector and (self.g_e or self.g_mu):
            raise ValueError("Coherent isovector sources require g_e = g_mu = 0.")

    @classmethod
    def from_source(
        cls,
        source: PseudoScalarSource,
        *,
        anomaly_mass: float | None = None,
        allow_lo_extrapolation: bool = False,
    ) -> PseudoScalarMediator:
        """Build the generic source model without changing the restricted constructor.

        Parameters
        ----------
        source : PseudoScalarSource
            Immutable dimensionless couplings, MeV masses and scale. Retained
            as ``model.source`` for provenance. A propagator width override
            is supported only in the isolated sector and never changes the
            independently calculated physical decay branching fractions.
            Explicit zero is an off-pole diagnostic: an active exact coupled
            zero-width pole raises ValueError instead of inserting a regulator.
        anomaly_mass : float or None, optional
            Explicit singlet anomaly parameter m0 in MeV, required for hadronic
            sources. No physical eta/eta-prime mass fit is inferred.
        allow_lo_extrapolation : bool, optional
            Opt into indicative common-mass LO three-pion evaluation above
            600 MeV, through the selected engine's declared range.

        Returns
        -------
        model : PseudoScalarMediator
            Source-backed rate model. Physical hadronic evaluation uses the
            fixed canonical no-mass-mixing chart and QCD-pion projection in
            the narrow/common-mass/leading-isospin approximation. Raw Q_a and
            representative choices remain in ``source``; ``evaluation_source``
            records the chosen representative, evaluated canonically regardless
            of the raw Q_a request. Generic stable yields and observations
            use the selected conditional source-yield providers. Pion decays
            retain their production Lorentz factors when physical decay masses
            are inserted. Charged-pion leptons and neutrinos retain muon
            polarization; radiative photon and vector-decay tables retain their
            declared approximations. In particular transverse V-gamma production
            uses unpolarized inclusive vector-decay tables.
        """
        if not isinstance(source, PseudoScalarSource):
            raise ValueError("source must be a PseudoScalarSource.")
        evaluation = replace(source, representative="no-mass-mixing")
        rates = GenericSourceRates(
            source=evaluation,
            anomaly_mass=anomaly_mass,
            allow_lo_extrapolation=allow_lo_extrapolation,
            canonical_representation=True,
            project_qcd_pion=True,
        )
        return _SourceMediator(source, rates)

    @cached_property
    def _neutral(self) -> NeutralPionSystem:
        return NeutralPionSystem(
            mediator_mass=self.ma,
            dm_mass=self.mx,
            g_chi=self.g_chi,
            scale=self.scale,
            photon_contact=self.photon_contact,
            isovector=self.isovector,
        )

    def _energy(self, cme: RealOrRealArray) -> np.ndarray:
        energy = _real(cme, "cme")
        if np.any(energy < 0):
            raise ValueError("cme must be nonnegative, in MeV.")
        return energy

    @cached_property
    def _modes(self) -> tuple[np.ndarray, np.ndarray]:
        eps = self._neutral.epsilon
        kinetic = np.array([[1 + eps**2, -eps], [-eps, 1]])
        squared, vectors = eigh(
            np.diag([self.ma**2, self._neutral.pion_mass**2]), kinetic
        )
        return np.sqrt(squared), vectors

    def _complete(
        self, cme: RealOrRealArray, *, product: str | None = None
    ) -> np.ndarray:
        energy = self._energy(cme)
        active = (energy >= 2 * self.mx) & (self.g_chi != 0)
        if np.any(active & (energy > _MAX_ENERGY)):
            raise ValueError("Active production is verified only through 600 MeV.")
        if self.isovector:
            if np.any(active & (energy > 2 * self._modes[0][0])):
                raise ValueError("Inclusive rates omit mixed physical-mode pairs.")
            if product == "positron" and np.any(
                active & (energy > self._neutral.three_pion.threshold)
            ):
                raise ValueError(
                    "Physical hadronic positrons require pion Dalitz decays."
                )
        elif np.any(active & (energy > 3 * self.ma)):
            raise ValueError("Inclusive rates omit the open three-mediator channel.")
        if product is not None and not self.isovector:
            pair_active = active & (energy > 2 * self.ma) & (energy > 2 * self.mx)
            for q in energy[pair_active]:
                self._pair_decays(float(q))
        return energy

    @staticmethod
    def list_annihilation_final_states() -> list[str]:
        """Return supported exclusive channel labels."""
        return list(_CHANNELS)

    def partial_widths(self) -> dict[str, float]:
        """Return physical mediator-like widths and total, in MeV.

        Coherent widths use separated narrow real quadratic modes normalized
        with v.T Z v=1 and project each cut as v.T B v/m. They require all
        modes below the three-pion threshold; finite-mixing external-pion LSZ
        factors are unavailable above it. Ambiguous or overlapping modes raise.
        Invisible ``x x`` belongs in the total, but not annihilation depletion.
        """
        if self.isovector:
            modes = self._mode_widths()
            overlap = np.abs(self._modes[1][0])
            if abs(overlap[0] - overlap[1]) < _MIN_OVERLAP_DIFFERENCE:
                raise ValueError("The mediator-like mode assignment is ambiguous.")
            return modes[int(np.argmax(overlap))]
        widths = {
            "e e": _rates.partial_width(self.ma, self.g_e, parameters.electron_mass),
            "mu mu": _rates.partial_width(self.ma, self.g_mu, parameters.muon_mass),
            "x x": _rates.partial_width(self.ma, self.g_chi, self.mx),
            "g g": _lepton_photons.photon_width(
                self.ma, self.g_e, self.g_mu, self.photon_contact, self.scale
            ),
        }
        widths["total"] = sum(widths.values())
        return widths

    def _mode_widths(self) -> list[dict[str, float]]:
        masses, vectors = self._modes
        if np.any(masses >= 3 * self._neutral.pion_mass):
            raise ValueError("Physical mixed hadronic decay residues are unavailable.")
        widths = []
        for i, mass in enumerate(masses):
            cuts = self._neutral.cut_matrices(float(mass))
            vector = vectors[:, i]
            row = {
                "g g": float(vector @ cuts["gamma gamma"] @ vector / mass),
                "x x": float(vector @ cuts["chi chi"] @ vector / mass),
                "e e": 0.0,
                "mu mu": 0.0,
            }
            row["total"] = sum(row.values())
            widths.append(row)
        totals = np.array([row["total"] for row in widths])
        if np.any(totals / masses >= _MAX_WIDTH_RATIO) or (
            masses[1] - masses[0] <= 10 * sum(totals)
        ):
            raise ValueError(
                "Physical mixed modes require narrow separated resonances."
            )
        return widths

    def annihilation_resonances(self) -> list[tuple[float, float]]:
        """Return (mass,width) in MeV; coherent poles use narrow real-mode projection."""
        if not self.isovector:
            return [(self.ma, self.partial_widths()["total"])]
        widths = self._mode_widths()
        return [
            (float(m), w["total"]) for m, w in zip(self._modes[0], widths, strict=True)
        ]

    def annihilation_thresholds(self) -> dict[str, float]:
        """Return implemented final-state thresholds in MeV."""
        return {
            "e e": 2 * parameters.electron_mass,
            "mu mu": 2 * parameters.muon_mass,
            "g g": 0.0,
            "pi pi pi0": 3 * self._neutral.pion_mass,
            "pi0 pi0 pi0": 3 * self._neutral.pion_mass,
            "a a": 2 * self._modes[0][0] if self.isovector else 2 * self.ma,
        }

    def _channel_open(self, final_state: str, energy: np.ndarray) -> np.ndarray:
        active = np.ones_like(energy, dtype=bool)
        if final_state in _HADRONIC:
            active &= (self.isovector != 0) & (energy > 3 * self._neutral.pion_mass)
        elif final_state == "e e":
            active &= (self.g_e != 0) & (energy > 2 * parameters.electron_mass)
        elif final_state == "mu mu":
            active &= (self.g_mu != 0) & (energy > 2 * parameters.muon_mass)
        elif final_state == "g g":
            active &= bool(
                self.isovector or self.g_e or self.g_mu or self.photon_contact
            )
        elif final_state == "a a" and not self.isovector:
            active &= (energy > 2 * self.ma) & (energy > 2 * self.mx)
        return active

    def _rate(self, final_state: str, cme: RealOrRealArray) -> RealOrRealArray:
        energy = self._energy(cme)
        rate = np.zeros_like(energy)
        active = (energy >= 2 * self.mx) & (self.g_chi != 0)
        active &= self._channel_open(final_state, energy)
        if not np.any(active):
            return _result(rate)
        q = energy[active]
        if np.any(q > _MAX_ENERGY):
            raise ValueError("Active production is verified only through 600 MeV.")
        if self.isovector:
            if final_state == "g g":
                rate[active] = self._neutral.photon_rate(q)
            elif final_state in _HADRONIC:
                rate[active] = self._neutral.three_pion_rates(q)[_HADRONIC[final_state]]
            elif final_state == "a a" and np.any(q > 2 * self._modes[0][0]):
                raise ValueError("Mixed physical-mode pair rates are unavailable.")
        elif final_state == "a a":
            rate[active] = _pair.annihilation_rate(q, self.mx, self.ma, self.g_chi)
        elif final_state == "g g":
            rate[active] = _lepton_photons.annihilation_rate(
                q,
                self.mx,
                self.ma,
                self.g_chi,
                self.partial_widths()["total"],
                self.g_e,
                self.g_mu,
                self.photon_contact,
                self.scale,
            )
        elif final_state in ("e e", "mu mu"):
            coupling, mass = (
                (self.g_e, parameters.electron_mass)
                if final_state == "e e"
                else (self.g_mu, parameters.muon_mass)
            )
            rate[active] = _rates.annihilation_rate(
                q,
                self.mx,
                self.ma,
                self.g_chi,
                coupling,
                mass,
                self.partial_widths()["total"],
            )
        return _result(rate)

    def annihilation_sigma_v_funcs(self) -> dict[str, Callable]:
        """Return exclusive per-pair Møller rate functions, in MeV^-2."""
        return {fs: partial(self._rate, fs) for fs in _CHANNELS}

    def annihilation_sigma_v(self, e_cm: RealOrRealArray) -> dict[str, RealOrRealArray]:
        """Return complete per-pair Møller rates and their total.

        Parameters
        ----------
        e_cm : float or ndarray
            Center-of-mass energy in MeV; arrays preserve their shape.

        Returns
        -------
        rates : dict
            Exclusive rates and ``total``, in MeV^-2. Missing active channels
            raise even at an interference zero of the implemented channels.
        """
        self._complete(e_cm)
        rates = {fs: self._rate(fs, e_cm) for fs in _CHANNELS}
        rates["total"] = sum(rates.values())
        return rates

    def _cross_section(self, final_state: str, cme: RealOrRealArray) -> RealOrRealArray:
        q = self._energy(cme)
        rate = np.asarray(self._rate(final_state, q))
        beta = _rates._beta(q, np.asarray(self.mx))
        sigma = np.zeros_like(rate)
        with np.errstate(divide="ignore"):
            np.divide(rate, 2 * beta, out=sigma, where=rate != 0)
        return _result(sigma)

    def annihilation_cross_section_funcs(self) -> dict[str, Callable]:
        """Return exclusive cross-section functions in MeV^-2."""
        return {fs: partial(self._cross_section, fs) for fs in _CHANNELS}

    def annihilation_cross_sections(
        self, e_cm: RealOrRealArray
    ) -> dict[str, RealOrRealArray]:
        """Return complete cross sections and total in MeV^-2."""
        self._complete(e_cm)
        values = {fs: self._cross_section(fs, e_cm) for fs in _CHANNELS}
        values["total"] = sum(values.values())
        return values

    def annihilation_branching_fractions(
        self, e_cm: RealOrRealArray
    ) -> dict[str, RealOrRealArray]:
        """Return depletion branching fractions using finite Møller rates."""
        rates = self.annihilation_sigma_v(e_cm)
        total = np.asarray(rates.pop("total"))
        return {
            fs: _result(
                np.divide(rate, total, out=np.zeros_like(total), where=total != 0)
            )
            for fs, rate in rates.items()
        }

    def _pair_decays(self, q: float) -> dict[str, float]:
        if self.isovector:
            raise ValueError("Pair cascades require the isolated pure-a domain.")
        widths = self.partial_widths()
        width = widths["total"]
        if width <= 0 or width / self.ma >= _MAX_WIDTH_RATIO:
            raise ValueError(
                "Pair cascades require positive narrow physical decay width."
            )
        if width <= _HBAR_C_MEV_MM:
            raise ValueError("Prompt pair cascades require c*tau < 1 mm.")
        if q - 2 * self.ma <= 10 * width:
            raise ValueError("On-shell pair cascades require q-2ma > 10 Gamma.")
        return {fs: value / width for fs, value in widths.items() if fs != "total"}

    @staticmethod
    def _lepton_yield(
        energies: np.ndarray, q: float, fs: str, product: str
    ) -> np.ndarray:
        values = np.asarray(energies)
        shape = (3, *values.shape) if product == "neutrino" else values.shape
        result = np.zeros(shape)
        mass = parameters.electron_mass if fs == "e e" else parameters.muon_mass
        if q <= 2 * mass:
            return result
        if product == "photon":
            positive = values > 0
            result[positive] = 2 * dnde_photon_ap_fermion(values[positive], q * q, mass)
            if fs == "mu mu":
                result += 2 * spectra.dnde_photon_muon(values, q / 2)
        elif fs == "mu mu":
            if product == "positron":
                result = spectra.dnde_positron_muon(values, q / 2)
            else:
                result = 2 * spectra.dnde_neutrino_muon(values, q / 2)
        return result

    @staticmethod
    def _boost_supported(
        fn: Callable[[float], float],
        energies: np.ndarray,
        beta: float,
        endpoint: float,
        mass: float = 0.0,
    ) -> np.ndarray:
        """Boost one component over its physical rest-energy interval, in MeV.

        The isotropic boost integrates dN/dE_rest divided by rest momentum.
        Clipping each component before quadrature prevents a small endpoint
        overlap from disappearing inside a much larger zero-valued interval.
        """
        gamma = 1 / np.sqrt(1 - beta * beta)
        result = np.zeros_like(energies)
        for index in np.flatnonzero(energies > mass):
            energy = energies[index]
            momentum = np.sqrt((energy - mass) * (energy + mass))
            lo = max(mass, gamma * (energy - beta * momentum))
            hi = min(endpoint, gamma * (energy + beta * momentum))
            if hi <= lo:
                continue

            def integrand(rest: float) -> float:
                return fn(rest) / np.sqrt((rest - mass) * (rest + mass))

            result[index] = quad(integrand, lo, hi, epsabs=0, epsrel=1e-7)[0]
        return result / (2 * beta * gamma)

    def _pair_lepton_yield(
        self,
        energies: np.ndarray,
        q: float,
        product: str,
        branching: dict[str, float],
        *,
        decay_mass: float | None = None,
    ) -> np.ndarray:
        mediator_mass = self.ma if decay_mass is None else decay_mass
        _, beta = _pair.pair_kinematics(q, mediator_mass)
        result = np.zeros(
            (3, *energies.shape) if product == "neutrino" else energies.shape
        )
        for fs, mass in (
            ("e e", parameters.electron_mass),
            ("mu mu", parameters.muon_mass),
        ):
            if not branching[fs]:
                continue
            weight = 2 * branching[fs]
            if product == "photon":

                def fsr(rest: float, mass: float = mass) -> float:
                    return (
                        2
                        * dnde_photon_ap_fermion(
                            np.array([rest]), mediator_mass**2, mass
                        )[0]
                    )

                endpoint = mediator_mass / 2 * (1 - (2 * mass / mediator_mass) ** 2)
                result += weight * self._boost_supported(fsr, energies, beta, endpoint)
            if fs != "mu mu":
                continue
            mu_beta = float(_rates._beta(np.asarray(mediator_mass), np.asarray(mass)))
            mu_gamma = mediator_mass / (2 * mass)
            rest_momentum = (mass**2 - parameters.electron_mass**2) / (2 * mass)
            if product == "positron":
                rest_energy = (mass**2 + parameters.electron_mass**2) / (2 * mass)
                endpoint = mu_gamma * (rest_energy + mu_beta * rest_momentum)

                def positrons(rest: float) -> float:
                    return spectra.dnde_positron_muon(rest, mediator_mass / 2)

                result += weight * self._boost_supported(
                    positrons,
                    energies,
                    beta,
                    endpoint,
                    parameters.electron_mass,
                )
            elif product == "photon":
                endpoint = mu_gamma * (1 + mu_beta) * rest_momentum

                def photons(rest: float) -> float:
                    return 2 * spectra.dnde_photon_muon(rest, mediator_mass / 2)

                result += weight * self._boost_supported(
                    photons, energies, beta, endpoint
                )
            else:
                endpoint = mu_gamma * (1 + mu_beta) * rest_momentum
                for flavor in (0, 1):

                    def neutrinos(rest: float, flavor: int = flavor) -> float:
                        return (
                            2
                            * spectra.dnde_neutrino_muon(rest, mediator_mass / 2)[
                                flavor
                            ]
                        )

                    result[flavor] += weight * self._boost_supported(
                        neutrinos,
                        energies,
                        beta,
                        endpoint,
                    )
        return result

    def _pair_yield(self, energies: np.ndarray, q: float, product: str) -> np.ndarray:
        branching = self._pair_decays(q)
        _, beta = _pair.pair_kinematics(q, self.ma)
        result = self._pair_lepton_yield(energies, q, product, branching)
        if product == "photon":
            result += _pair.photon_line_box(energies, q, self.ma, branching["g g"])
        elif product == "positron" and branching["e e"]:
            result += (
                2
                * branching["e e"]
                * boost_delta_function(
                    energies,
                    self.ma / 2,
                    parameters.electron_mass,
                    beta,
                )
            )
        return result

    def _yield(
        self, energies: RealOrRealArray, cme: float, final_state: str, product: str
    ) -> RealOrRealArray:
        if final_state not in _CHANNELS:
            raise ValueError(f"Unknown final state {final_state!r}.")
        energy = self._energy(cme)
        if energy.ndim:
            raise ValueError("Per-event spectra require scalar cme in MeV.")
        q = float(energy)
        values = _real(energies, "energies")
        if np.any(values < 0):
            raise ValueError("Product energies must be nonnegative, in MeV.")
        flat = values.reshape(-1)
        shape = (3, *values.shape) if product == "neutrino" else values.shape
        if self._rate(final_state, q) == 0:
            return _result(np.zeros(shape))
        if final_state in ("e e", "mu mu"):
            result = self._lepton_yield(flat, q, final_state, product)
        elif final_state == "a a":
            result = self._pair_yield(flat, q, product)
        elif final_state in _HADRONIC:
            if product == "positron":
                raise ValueError(
                    "Physical hadronic positrons require pion Dalitz decays."
                )
            result = self._neutral.three_pion.stable_yield(
                q, flat, channel=_HADRONIC[final_state], product=product
            )
        else:
            result = np.zeros((3, *flat.shape) if product == "neutrino" else flat.shape)
        return _result(np.asarray(result).reshape(shape))

    def dnde_photon(
        self, energies: RealOrRealArray, cme: float, final_state: str
    ) -> RealOrRealArray:
        """Return the per-event photon continuum.

        Parameters
        ----------
        energies : float or ndarray
            Photon energies in MeV.
        cme : float
            Center-of-mass energy in MeV.
        final_state : str
            Exclusive label from ``list_annihilation_final_states()``.

        Returns
        -------
        dnde : float or ndarray
            The continuum with the shape of energies; primary lines are separate.
            Units are MeV^-1; no annihilation branching fraction is applied.
        """
        return self._yield(energies, cme, final_state, "photon")

    def dnde_positron(
        self, energies: RealOrRealArray, cme: float, final_state: str
    ) -> RealOrRealArray:
        """Return the per-event e+ continuum.

        Parameters
        ----------
        energies : float or ndarray
            Positron total energies in MeV.
        cme : float
            Center-of-mass energy in MeV.
        final_state : str
            Exclusive label from ``list_annihilation_final_states()``.

        Returns
        -------
        dnde : float or ndarray
            The continuum with the shape of energies; primary lines are separate.
            Units are MeV^-1; no annihilation branching fraction is applied.
        """
        return self._yield(energies, cme, final_state, "positron")

    def dnde_neutrino(
        self, energies: RealOrRealArray, cme: float, final_state: str
    ) -> np.ndarray:
        """Return the per-event nu+antinu continuum.

        Parameters
        ----------
        energies : float or ndarray
            Neutrino energies in MeV.
        cme : float
            Center-of-mass energy in MeV.
        final_state : str
            Exclusive label from ``list_annihilation_final_states()``.

        Returns
        -------
        dnde : float or ndarray
            Flavor-resolved spectrum with shape ``(3, *energies.shape)``, (e,mu,tau).
            Units are MeV^-1; no annihilation branching fraction is applied.
        """
        return self._yield(energies, cme, final_state, "neutrino")

    def _spectrum_funcs(self) -> dict[str, Callable]:
        return {fs: partial(self.dnde_photon, final_state=fs) for fs in _CHANNELS}

    def _positron_spectrum_funcs(self) -> dict[str, Callable]:
        return {fs: partial(self.dnde_positron, final_state=fs) for fs in _CHANNELS}

    def _weighted(
        self, energies: RealOrRealArray, cme: float, product: str
    ) -> dict[str, RealOrRealArray]:
        self._complete(cme, product=product)
        branching = self.annihilation_branching_fractions(cme)
        values = _real(energies, "energies")
        shape = (3, *values.shape) if product == "neutrino" else values.shape
        result = {
            fs: (
                branching[fs] * self._yield(values, cme, fs, product)
                if branching[fs]
                else _result(np.zeros(shape))
            )
            for fs in _CHANNELS
        }
        result["total"] = sum(result.values())
        return result

    def spectra(
        self, e_gams: RealOrRealArray, e_cm: float
    ) -> dict[str, RealOrRealArray]:
        """Return branching-weighted photon continua and total in MeV^-1."""
        return self._weighted(e_gams, e_cm, "photon")

    def positron_spectra(
        self, e_ps: RealOrRealArray, e_cm: float
    ) -> dict[str, RealOrRealArray]:
        """Return branching-weighted e+ continua and total in MeV^-1."""
        return self._weighted(e_ps, e_cm, "positron")

    def total_spectrum(self, e_gams: RealOrRealArray, e_cm: float) -> RealOrRealArray:
        """Return the total photon continuum in MeV^-1, preserving input shape."""
        return self.spectra(e_gams, e_cm)["total"]

    def total_positron_spectrum(
        self, e_ps: RealOrRealArray, e_cm: float
    ) -> RealOrRealArray:
        """Return the total e+ continuum in MeV^-1, preserving input shape."""
        return self.positron_spectra(e_ps, e_cm)["total"]

    def total_neutrino_spectrum(
        self, energies: RealOrRealArray, cme: float
    ) -> np.ndarray:
        """Return weighted nu+antinu in MeV^-1, leading axis (e,mu,tau)."""
        return self._weighted(energies, cme, "neutrino")["total"]

    def _pair_box(self, q: float, product: str) -> tuple[float, float, float]:
        """Return exact lab box edges (MeV) and per-pair multiplicity."""
        branching = self._pair_decays(q)
        _, beta = _pair.pair_kinematics(q, self.ma)
        if product == "photon":
            half_width = q / 4 * beta
            count = 4 * branching["g g"]
        else:
            count = 2 * branching["e e"]
            if count == 0:
                return q / 4, q / 4, 0.0
            half_width = (
                q
                / 4
                * beta
                * np.sqrt(1 - (2 * parameters.electron_mass / self.ma) ** 2)
            )
        return q / 4 - half_width, q / 4 + half_width, count

    def _pair_aware_convolution(  # noqa: PLR0913, PLR0917 - inherited arguments and product
        self,
        e_min: float,
        e_max: float,
        e_cm: float,
        energy_res: Callable,
        n_pts: int,
        product: str,
        *,
        channel_yield: (
            Callable[[np.ndarray, float, str, str], RealOrRealArray] | None
        ) = None,
    ) -> InterpolatedUnivariateSpline | None:
        self._complete(e_cm, product=product)
        bfs = self.annihilation_branching_fractions(e_cm)
        if not bfs["a a"]:
            return None
        lo, hi, count = self._pair_box(e_cm, product)
        if count == 0:
            return None
        branching = self._pair_decays(e_cm)
        exclusive_yield = self._yield if channel_yield is None else channel_yield

        def continuum(energies: np.ndarray) -> np.ndarray:
            # Construct the remainder directly: subtraction would lose small
            # radiative tails against the height of a very narrow primary box.
            result = bfs["a a"] * self._pair_lepton_yield(
                energies,
                e_cm,
                product,
                branching,
            )
            for fs in bfs:
                if fs != "a a" and bfs[fs]:
                    result += bfs[fs] * exclusive_yield(energies, e_cm, fs, product)
            return result

        lines = (
            self.gamma_ray_lines(e_cm)
            if product == "photon"
            else self.positron_lines(e_cm)
        )
        remainder = parameters.convolved_spectrum_fn(
            e_min,
            e_max,
            energy_res,
            continuum,
            lines,
            n_pts,
        )
        energies = remainder.get_knots()
        center, half_width = (lo + hi) / 2, (hi - lo) / 2

        def box_response(energy: float) -> float:
            # The unit interval retains the full box weight as its physical
            # width tends to zero. Breaks resolve a narrow detector response
            # within a broad box as well as a narrow box within that response.
            sigma = energy * float(energy_res(energy))
            points = [
                (value - center) / half_width
                for value in (energy - 8 * sigma, energy, energy + 8 * sigma)
            ]
            points = sorted(value for value in points if -1 < value < 1)
            return (
                count
                / 2
                * quad(
                    lambda t: parameters.spec_res_fn(
                        energy, center + half_width * t, energy_res
                    ),
                    -1,
                    1,
                    points=points,
                    epsabs=0,
                    epsrel=1e-7,
                )[0]
            )

        convolved = remainder(energies) + bfs["a a"] * np.array(
            [box_response(float(energy)) for energy in energies]
        )
        return InterpolatedUnivariateSpline(energies, convolved, k=1, ext="raise")

    def total_conv_spectrum_fn(
        self,
        e_gam_min: float,
        e_gam_max: float,
        e_cm: float,
        energy_res: Callable,
        n_pts: int = 1000,
    ) -> InterpolatedUnivariateSpline:
        """Return the photon detector convolution, resolving exact pair-box support.

        Energies and CM energy use MeV; ``energy_res`` gives the fractional
        Gaussian width at each true energy. The returned linear spline has
        the inherited call/integral methods and raises outside the bounds.
        """
        result = self._pair_aware_convolution(
            e_gam_min,
            e_gam_max,
            e_cm,
            energy_res,
            n_pts,
            "photon",
        )
        if result is not None:
            return result
        return super().total_conv_spectrum_fn(
            e_gam_min,
            e_gam_max,
            e_cm,
            energy_res,
            n_pts,
        )

    def total_conv_positron_spectrum_fn(
        self,
        e_p_min: float,
        e_p_max: float,
        e_cm: float,
        energy_res: Callable,
        n_pts: int = 1000,
    ) -> InterpolatedUnivariateSpline:
        """Return the e+ detector convolution, resolving exact pair-box support.

        Energy bounds and CM energy use MeV; positron energies are total
        energies. Other arguments and spline semantics match the photon API.
        """
        result = self._pair_aware_convolution(
            e_p_min,
            e_p_max,
            e_cm,
            energy_res,
            n_pts,
            "positron",
        )
        if result is not None:
            return result
        return super().total_conv_positron_spectrum_fn(
            e_p_min,
            e_p_max,
            e_cm,
            energy_res,
            n_pts,
        )

    def _f_eff_helper(self, fs: str, x_kd: float = 1e-4, mode: str = "quad") -> float:
        q = 2 * self.mx * (1 + 0.5 * vx_cmb(self.mx, x_kd) ** 2)
        lower = _deposition_floor(fs)
        if q / 2 <= lower:
            return super()._f_eff_helper(fs, x_kd, mode)
        branches = self.annihilation_branching_fractions(q)
        pair_fraction = branches["a a"]
        if not pair_fraction:
            return super()._f_eff_helper(fs, x_kd, mode)
        decay = self._pair_decays(q)
        if not decay.get(fs, 0):
            return super()._f_eff_helper(fs, x_kd, mode)
        product = "photon" if fs == "g g" else "positron"

        def density(energies: np.ndarray) -> np.ndarray:
            # Remove the primary pair box before the whole-range continuum fold.
            result = pair_fraction * self._pair_lepton_yield(
                energies, q, product, decay
            )
            for channel, branch in branches.items():
                if channel != "a a" and branch:
                    result += branch * self._yield(energies, q, channel, product)
            return result

        if mode == "interp":
            grid = np.geomspace(lower, q / 2, 1000)
            continuum = interp1d(
                grid, density(grid), bounds_error=False, fill_value=0.0
            )
        else:

            def continuum(energy: float) -> float:
                return float(density(np.array([energy]))[0])

        return self._fold_deposition(fs, q, pair_fraction, continuum)

    def _fold_deposition(
        self,
        fs: str,
        q: float,
        pair_fraction: float,
        continuum: Callable[[float], float],
        *,
        continuum_breaks: np.ndarray | None = None,
    ) -> float:
        """Fold a smooth spectrum and primary injection features at MeV energies.

        The continuum starts at the photon table floor or the electron rest
        mass and ends at q/2. Electron efficiency is tabulated in kinetic
        energy and the total-energy weight counts both charges. A primary pair
        box is integrated over its support and each line is evaluated directly.
        """
        photon = fs == "g g"
        lower = _deposition_floor(fs)
        table = f_eff_g if photon else f_eff_ep
        product = "photon" if photon else "positron"
        multiplicity = 1 if photon else 2

        def efficiency(e: float) -> float:
            return float(
                table(e)
                if photon
                else table(max(e - parameters.electron_mass, float(table.x[0])))
            )

        knots = table.x if photon else table.x + parameters.electron_mass
        points = (
            None
            if continuum_breaks is None
            else sorted(
                set([*continuum_breaks, *knots[(lower < knots) & (knots < q / 2)]])
            )
        )
        deposited = quad(
            lambda e: e * multiplicity * continuum(e) * efficiency(e),
            lower,
            q / 2,
            points=points,
            limit=50 if points is None else len(points) + 100,
            epsabs=0,
            epsrel=1e-3,
        )[0]
        if pair_fraction:
            lo, hi, count = self._pair_box(q, product)
            box_lower = max(lo, lower)
            if count and hi > box_lower:
                # The full width normalizes each box even when the photon
                # table rejects the portion below its first energy.
                box_knots = knots[(box_lower < knots) & (knots < hi)]
                box = quad(
                    lambda e: e * efficiency(e),
                    box_lower,
                    hi,
                    points=box_knots,
                )[0]
                deposited += multiplicity * pair_fraction * count * box / (hi - lo)
        lines = self.gamma_ray_lines(q) if photon else self.positron_lines(q)
        for channel, line in lines.items():
            energy = line["energy"]
            if energy >= lower:
                deposited += (
                    energy
                    * line["bf"]
                    * efficiency(energy)
                    * (2 if channel == fs else 1)
                )
        return deposited / (2 * self.mx)

    def _gamma_ray_line_energies(self, e_cm: RealOrRealArray) -> dict[str, float]:
        self._complete(e_cm, product="photon")
        return {"g g": e_cm / 2}

    def _positron_line_energies(self, e_cm: RealOrRealArray) -> dict[str, float]:
        self._complete(e_cm, product="positron")
        return {"e e": e_cm / 2}


@dataclass(frozen=True, init=False, repr=False)
class _SourceMediator(PseudoScalarMediator):
    """Bind the generic action to TheoryAnn while retaining the restricted API."""

    _source_card: PseudoScalarSource
    _source_rates: GenericSourceRates

    def __init__(self, source: PseudoScalarSource, rates: GenericSourceRates) -> None:
        effective = effective_fermion_couplings(rates.source)
        for name, value in {
            "mx": source.dm_mass_mev,
            "ma": source.mediator_mass_mev,
            "g_chi": source.g_p,
            "g_e": effective["e"],
            "g_mu": effective["mu"],
            "isovector": 0.0,
            "scale": source.scale_mev,
            "photon_contact": source.c_gamma,
        }.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "_source_card", source)
        object.__setattr__(self, "_source_rates", rates)

    def __repr__(self) -> str:
        return f"PseudoScalarMediator.from_source(source={self.source.fingerprint[:12]!r}, mx={self.mx}, ma={self.ma})"

    @property
    def source(self) -> PseudoScalarSource:
        """Return the unchanged immutable source card used to request this model."""
        return self._source_card

    @property
    def evaluation_source(self) -> PseudoScalarSource:
        """Return the fixed canonical physical-evaluation chart of the source."""
        return self._source_rates.source

    @cached_property
    def _source_modes(self) -> tuple[np.ndarray, np.ndarray]:
        system = self._source_rates.neutral_system
        if system is None:
            raise ValueError("The isolated source has one on-shell mediator.")
        squares, vectors = eigh(system.mass_matrix, system.kinetic_matrix)
        return np.sqrt(squares), vectors

    def _source_mode_index(self) -> int:
        overlap = abs(self._source_modes[1][0])
        ordered = np.sort(overlap)
        if ordered[-1] - ordered[-2] < _MIN_OVERLAP_DIFFERENCE:
            raise ValueError("The physical mediator-like mode assignment is ambiguous.")
        return int(np.argmax(overlap))

    @cached_property
    def _source_pair_mode(self) -> tuple[float, float, float, float]:
        index = self._source_mode_index()
        mass = float(self._source_modes[0][index])
        residue = float(self._source_modes[1][0, index])
        # The physical width routine verifies separated narrow modes, the
        # common provider domain and the chosen physical-pion evaluation chart.
        width = self._source_rates.physical_widths()["total"]
        return mass, residue * self.source.g_s, residue * self.source.g_p, width

    def neutral_mode_metadata(self) -> NarrowNeutralModes:
        """Return LO real modes and resolved width/pole estimates with domain flags.

        Masses and widths use MeV. The pole estimates are m-iGamma/2, not roots
        of a complex pole equation. Physical decay branching additionally
        requires separated narrow modes and complete supported decay coverage.
        """
        return self._source_rates.narrow_modes()

    def partial_widths(self) -> dict[str, float]:
        """Return physical resolved mediator-like partial widths and total in MeV.

        Generic hadronic widths use the fixed canonical physical-pion chart
        in the narrow/common-mass/leading-isospin approximation. Unavailable
        or overlapping mode decays raise; a propagator override adds no decay.
        """
        return self._source_rates.physical_widths()

    def decay_branching_fractions(self) -> dict[str, float]:
        """Return physical decay probabilities, with invisible x x in the total."""
        return self._source_rates.decay_branching_fractions()

    def annihilation_resonances(self) -> list[tuple[float, float]]:
        """Return supported isolated or narrow real-mode (mass,width) metadata, MeV."""
        if not self._source_rates.is_coherent:
            return [(self.ma, self._source_rates.propagator_width())]
        modes = self.neutral_mode_metadata()
        result = []
        totals = sum(modes.partial_widths.values())
        for index in np.flatnonzero(modes.in_domain):
            mass, width = float(modes.masses[index]), float(totals[index])
            distances = abs(modes.masses - mass)
            distances[index] = np.inf
            if width / mass >= _MAX_WIDTH_RATIO or np.min(distances) <= 10 * width:
                raise ValueError(
                    "Real-mode resonance metadata requires narrow separated modes."
                )
            result.append((mass, width))
        return result

    def list_annihilation_final_states(self) -> list[str]:
        """Return registered source channels, including the narrow mediator-like pair."""
        return [*self._source_rates.s_channel_rates(0.0), "a a"]

    def annihilation_thresholds(self) -> dict[str, float]:
        """Return registered thresholds in MeV, with a physical mediator-like aa mass."""
        return self._source_thresholds(include_pair=True)

    def _source_thresholds(self, *, include_pair: bool) -> dict[str, float]:
        thresholds = {
            "g g": 0.0,
            "e e": 2 * parameters.electron_mass,
            "mu mu": 2 * parameters.muon_mass,
            "tau tau": 2 * parameters.tau_mass,
            "a a": 2 * self.ma,
        }
        if self._source_rates.is_coherent:
            thresholds.update(
                {
                    "pi pi pi0": self._source_rates.three_pion.threshold,
                    "pi0 pi0 pi0": self._source_rates.three_pion.threshold,
                    "pi pi g": 2 * self._source_rates.radiative_vertices.pion_mass,
                }
            )
            if include_pair:
                thresholds["a a"] = 2 * float(
                    self._source_modes[0][self._source_mode_index()]
                )
            if self.source.theory == "hls":
                thresholds.update(
                    {"omega g": parameters.omega_mass, "phi g": parameters.phi_mass}
                )
        return thresholds

    def _source_pair_rate(self, q: RealOrRealArray) -> RealOrRealArray:
        energy = self._energy(q)
        result = np.zeros_like(energy)
        active = (energy >= 2 * self.mx) & bool(self.source.g_s or self.source.g_p)
        active &= (energy > 2 * self.mx) | bool(self.source.g_s and self.source.g_p)
        if not np.any(active):
            return _result(result)
        if not self._source_rates.is_coherent:
            return self._source_rates.isolated_pair_rate(energy)
        masses, vectors = self._source_modes
        first_pair = 2 * np.min(masses[vectors[0] != 0])
        if not np.any(energy[active] > first_pair):
            return _result(result)
        mass = float(masses[self._source_mode_index()])
        active &= energy > 2 * mass
        if not np.any(active):
            return _result(result)
        self._source_rates._energies(energy[active])
        mass, scalar, pseudo, width = self._source_pair_mode
        if np.any(energy[active] - 2 * mass <= 10 * width):
            raise ValueError(
                "Coherent on-shell pair production requires q-2m_mode > 10Gamma_mode."
            )
        if scalar == 0:
            result[active] = _pair.annihilation_rate(
                energy[active], self.mx, mass, pseudo
            )
        else:
            result[active] = _mixed_cp.pair_annihilation_rate(
                energy[active], self.mx, mass, scalar, pseudo
            )
        return _result(result)

    def _source_complete(self, energy: np.ndarray) -> None:
        selected = energy[
            (energy >= 2 * self.mx) & bool(self.source.g_s or self.source.g_p)
        ]
        if not len(selected):
            return
        if not self._source_rates.is_coherent:
            self._source_rates._require_complete(selected)
            return
        masses, vectors = self._source_modes
        coupled = np.flatnonzero(vectors[0] != 0)
        if np.any(selected > 4 * self._source_rates.three_pion.pion_mass):
            raise ValueError(
                "Complete rates omit higher-multiplicity hadronic channels."
            )
        pair_energies = selected[
            (selected > 2 * self.mx) | bool(self.source.g_s and self.source.g_p)
        ]
        index = (
            self._source_mode_index()
            if np.any(pair_energies > 2 * np.min(masses[coupled]))
            else None
        )
        for i in coupled:
            for j in coupled[coupled >= i]:
                if i == index and j == index:
                    continue
                if np.any(pair_energies > masses[i] + masses[j]):
                    raise ValueError(
                        "Complete rates omit other mixed physical-mode pairs."
                    )
        if np.any(selected > 3 * np.min(masses[coupled])):
            raise ValueError("Complete rates omit open three-neutral-mode production.")

    def _source_all_rates(
        self, q: RealOrRealArray, *, complete: bool
    ) -> dict[str, RealOrRealArray]:
        energy = self._energy(q)
        rates = self._source_rates.s_channel_rates(energy)
        if complete:
            self._source_complete(energy)
        rates["a a"] = self._source_pair_rate(energy)
        if complete:
            rates["total"] = sum(rates.values())
        return rates

    def _source_photon_rate(self, q: RealOrRealArray) -> RealOrRealArray:
        energy = self._energy(q)
        result = np.zeros_like(energy)
        active = (energy >= 2 * self.mx) & bool(self.source.g_s or self.source.g_p)
        if np.any(active):
            selected = self._source_rates._energies(energy[active])
            # The same inverse owns every cut; the determinant numerator
            # preserves interference zeros without subtracting a photon Gram.
            result[active] = self._source_rates.neutral_system.photon_rate(
                selected,
                additional_cuts=self._source_rates.additional_cuts(selected),
            )
        return _result(result)

    def _rate(self, final_state: str, cme: RealOrRealArray) -> RealOrRealArray:
        if final_state not in self.list_annihilation_final_states():
            raise ValueError(f"Unknown source channel {final_state!r}.")
        if final_state == "a a":
            return self._source_pair_rate(cme)
        if final_state == "g g" and self._source_rates.is_coherent:
            return self._source_photon_rate(cme)
        energy = self._energy(cme)
        result = np.zeros_like(energy)
        active = (energy >= 2 * self.mx) & bool(self.source.g_s or self.source.g_p)
        active &= energy > self._source_thresholds(include_pair=False)[final_state]
        if final_state in ("e e", "mu mu", "tau tau"):
            flavor = final_state.partition(" ")[0]
            active &= effective_fermion_couplings(self.evaluation_source)[flavor] != 0
        if np.any(active):
            result[active] = self._source_rates.s_channel_rates(energy[active])[
                final_state
            ]
        return _result(result)

    def annihilation_sigma_v_funcs(self) -> dict[str, Callable]:
        """Return registered exclusive per-pair Møller functions in MeV^-2."""
        return {
            fs: partial(self._rate, fs) for fs in self.list_annihilation_final_states()
        }

    def annihilation_sigma_v(self, e_cm: RealOrRealArray) -> dict[str, RealOrRealArray]:
        """Return complete per-pair source rates and total, in MeV^-2."""
        return self._source_all_rates(e_cm, complete=True)

    def annihilation_cross_section_funcs(self) -> dict[str, Callable]:
        """Return exclusive source cross sections in MeV^-2 with stable threshold flux."""
        return {
            fs: partial(self._cross_section, fs)
            for fs in self.list_annihilation_final_states()
        }

    def annihilation_cross_sections(
        self, e_cm: RealOrRealArray
    ) -> dict[str, RealOrRealArray]:
        """Return complete source cross sections and total, in MeV^-2."""
        return {
            fs: _mixed_cp.cross_section_from_rate(e_cm, self.mx, value)
            for fs, value in self.annihilation_sigma_v(e_cm).items()
        }

    def _complete(
        self, cme: RealOrRealArray, *, product: str | None = None
    ) -> np.ndarray:
        energy = self._energy(cme)
        rates = self._source_all_rates(energy, complete=True)
        if product is not None:
            if np.any(np.asarray(rates["tau tau"]) != 0):
                raise NotImplementedError("Active tau decay spectra are unavailable.")
            if np.any(np.asarray(rates["a a"]) != 0):
                for q in energy[np.asarray(rates["a a"]) != 0]:
                    self._pair_decays(float(q))
        return energy

    @cached_property
    def _source_decay_mode(self) -> tuple[float, np.ndarray]:
        if not self._source_rates.is_coherent:
            return self.ma, np.array([1.0])
        index = self._source_mode_index()
        return (
            float(self._source_modes[0][index]),
            self._source_modes[1][:, index].copy(),
        )

    def _pair_decays(self, q: float) -> dict[str, float]:
        mass, _ = self._source_decay_mode
        widths = self.partial_widths()
        width = widths["total"]
        if width <= 0 or width / mass >= _MAX_WIDTH_RATIO:
            raise ValueError(
                "Pair cascades require positive narrow physical decay width."
            )
        if width <= _HBAR_C_MEV_MM:
            raise ValueError("Prompt pair cascades require c*tau < 1 mm.")
        if q - 2 * mass <= 10 * width:
            raise ValueError("On-shell pair cascades require q-2m_mode > 10Gamma_mode.")
        return {fs: value / width for fs, value in widths.items() if fs != "total"}

    def _source_hadronic_yield(
        self,
        energies: np.ndarray,
        q: float,
        fs: str,
        product: str,
        response: np.ndarray,
    ) -> np.ndarray:
        if fs in _HADRONIC:
            result = _generic_yields.three_pion_spectrum(
                energies,
                q,
                provider=self._source_rates.three_pion,
                response=response,
                channel=_HADRONIC[fs],
                product=product,
            )
        elif fs == "pi pi g":
            result = _generic_yields.pipi_gamma_spectrum(
                energies,
                q,
                form_factor=self._source_rates.pion_form_factor,
                response=response,
                product=product,
                pion_mass=self._source_rates.radiative_vertices.pion_mass,
            )
        else:
            channel = {"omega g": "omega gamma", "phi g": "phi gamma"}[fs]
            result = _generic_yields.vector_gamma_spectrum(
                energies,
                q,
                channel=channel,
                product=product,
            )
        return np.asarray(result)

    def _yield(
        self,
        energies: RealOrRealArray,
        cme: float,
        final_state: str,
        product: str,
    ) -> RealOrRealArray:
        if self._energy(cme).ndim:
            raise ValueError("Per-event source spectra require scalar cme in MeV.")
        values = _real(energies, "energies")
        if np.any(values < 0):
            raise ValueError("Product energies must be nonnegative, in MeV.")
        shape = (3, *values.shape) if product == "neutrino" else values.shape
        if self._rate(final_state, cme) == 0:
            return _result(np.zeros(shape))
        flat = values.ravel()
        if final_state in ("e e", "mu mu"):
            result = self._lepton_yield(flat, cme, final_state, product)
        elif final_state == "g g":
            result = np.zeros((3, *flat.shape) if product == "neutrino" else flat.shape)
        elif final_state == "tau tau":
            raise NotImplementedError("Active tau decay spectra are unavailable.")
        elif final_state == "a a":
            result = self._pair_yield(flat, cme, product)
        else:
            result = self._source_hadronic_yield(
                flat,
                cme,
                final_state,
                product,
                self._source_rates.unit_response(cme),
            )
        return _result(np.asarray(result).reshape(shape))

    def _weighted(
        self,
        energies: RealOrRealArray,
        cme: float,
        product: str,
    ) -> dict[str, RealOrRealArray]:
        self._complete(cme, product=product)
        if self._energy(cme).ndim:
            raise ValueError("Per-event source spectra require scalar cme in MeV.")
        values = _real(energies, "energies")
        if np.any(values < 0):
            raise ValueError("Product energies must be nonnegative, in MeV.")
        shape = (3, *values.shape) if product == "neutrino" else values.shape
        branches = self.annihilation_branching_fractions(cme)
        result = {
            fs: (
                branches[fs] * self._yield(values, cme, fs, product)
                if branches[fs]
                else _result(np.zeros(shape))
            )
            for fs in branches
        }
        result["total"] = sum(result.values())
        return result

    def _pair_box(self, q: float, product: str) -> tuple[float, float, float]:
        mass, _ = self._source_decay_mode
        branches = self._pair_decays(q)
        _, beta = _pair.pair_kinematics(q, mass)
        count = 4 * branches["g g"] if product == "photon" else 2 * branches["e e"]
        speed = (
            1.0
            if product == "photon"
            else (
                np.sqrt(1 - (2 * parameters.electron_mass / mass) ** 2)
                if count
                else 0.0
            )
        )
        half = q / 4 * beta * speed if count else 0.0
        return q / 4 - half, q / 4 + half, count

    def _pair_yield(self, energies: np.ndarray, q: float, product: str) -> np.ndarray:
        mass, _ = self._source_decay_mode
        branches = self._pair_decays(q)
        _, beta = _pair.pair_kinematics(q, mass)
        result = self._pair_lepton_yield(energies, q, product, branches)
        if product == "photon":
            result += _pair.photon_line_box(energies, q, mass, branches["g g"])
        elif product == "positron" and branches["e e"]:
            result += (
                2
                * branches["e e"]
                * boost_delta_function(
                    energies,
                    mass / 2,
                    parameters.electron_mass,
                    beta,
                )
            )
        return result

    def _pair_lepton_yield(
        self,
        energies: np.ndarray,
        q: float,
        product: str,
        branching: dict[str, float],
    ) -> np.ndarray:
        mass, _ = self._source_decay_mode
        if branching.get("tau tau", 0):
            raise NotImplementedError("Active tau decay spectra are unavailable.")
        result = super()._pair_lepton_yield(
            energies,
            q,
            product,
            branching,
            decay_mass=mass,
        )
        for fs, branch in branching.items():
            if branch and fs not in ("g g", "x x", "e e", "mu mu", "tau tau"):
                result += (
                    2
                    * branch
                    * self._source_boost_hadronic(
                        energies,
                        q,
                        fs,
                        product,
                    )
                )
        return result

    @staticmethod
    def _pion_decay_support(
        charge: int,
        gamma_minus_one: np.ndarray,
        product: str,
    ) -> tuple[list[float], list[float]]:
        endpoints, edges = [], []
        pion_mass = (
            parameters.charged_pion_mass if charge else parameters.neutral_pion_mass
        )
        energy = pion_mass * (1 + gamma_minus_one)
        momentum = pion_mass * np.sqrt(
            np.maximum(gamma_minus_one * (2 + gamma_minus_one), 0)
        )
        if product == "photon":
            endpoints.extend(((energy + momentum) / 2).tolist())
            if charge == 0:
                edges.extend(((energy - momentum) / 2).tolist())
                edges.extend(((energy + momentum) / 2).tolist())
        elif product == "positron":
            if charge < 0:
                return endpoints, edges
            if charge:
                ratio = (parameters.electron_mass / pion_mass) ** 2
                center = energy * (1 + ratio) / 2
                span = momentum * (1 - ratio) / 2
                edges.extend((center - span).tolist())
                edges.extend((center + span).tolist())
                endpoints.extend((center + span).tolist())
            else:
                endpoints.extend(
                    (
                        (
                            energy
                            + momentum
                            * np.sqrt(
                                1 - (2 * parameters.electron_mass / pion_mass) ** 2
                            )
                        )
                        / 2
                    ).tolist()
                )
        elif charge:
            center = (pion_mass**2 - parameters.muon_mass**2) / (2 * pion_mass)
            lo, hi = (
                center * (energy - momentum) / pion_mass,
                center * (energy + momentum) / pion_mass,
            )
            edges.extend(lo.tolist())
            edges.extend(hi.tolist())
            endpoints.extend(((energy + momentum) / 2).tolist())
        return endpoints, edges

    def _source_pair_pions(
        self, fs: str, order: int
    ) -> tuple[float, tuple[PionMarginal, ...]]:
        mass, response = self._source_decay_mode
        if fs in _HADRONIC:
            provider = self._source_rates.three_pion
            return provider.pion_mass, provider.marginal_nodes(
                mass, channel=_HADRONIC[fs], response=response
            )
        if fs != "pi pi g":
            raise NotImplementedError(
                "Vector-open pair decays require complete high-energy widths."
            )
        return self._source_radiative_pions(128 if order <= _SOURCE_REST_ORDER else 256)

    def _source_radiative_pions(
        self, order: int
    ) -> tuple[float, tuple[PionMarginal, ...]]:
        """Marginalize the actual radiative Gram density before nested pion decays.

        At pion kinetic energy T, y=m²+M(M-2Epi). The allowed photon energy
        span is M(M-2Epi)(M-Epi +/- ppi)/(2y). Changing (t,z) to (Egamma,Epi)
        gives the stable phase factor M² Egamma² (t-4m²)(1-z²)/(256pi³).
        This is the same amputated kernel, not an independent production model.
        """
        mass, response = self._source_decay_mode
        return self._source_radiative_marginals(mass, response, order)

    def _source_radiative_marginals(
        self,
        mass: float,
        response: np.ndarray,
        order: int,
    ) -> tuple[float, tuple[PionMarginal, ...]]:
        pion = self._source_rates.radiative_vertices.pion_mass
        excess = mass - 2 * pion
        if excess <= 0:
            raise ValueError("Conditional radiative pions require an open channel.")
        nodes, weights = np.polynomial.legendre.leggauss(order)
        angle = np.pi * (nodes + 1) / 2
        kinetic = excess / 4 * (1 - np.cos(angle))
        outer = excess * np.pi / 8 * np.sin(angle) * weights
        energy = pion + kinetic
        momentum = np.sqrt(kinetic * (kinetic + 2 * pion))
        gap = excess - 2 * kinetic
        invariant = pion * pion + mass * gap
        center = mass * gap / (2 * invariant) * (mass - energy)
        half = mass * gap / (2 * invariant) * momentum
        photon = center[:, None] + half[:, None] * nodes
        dipion_excess = excess * (mass + 2 * pion) - 2 * mass * photon
        pair = 4 * pion * pion + dipion_excess
        beta = np.sqrt(np.maximum(dipion_excess / pair, 0))
        z = np.clip((gap[:, None] - photon) / (photon * beta), -1, 1)
        phase = (
            mass
            * mass
            * photon
            * photon
            * dipion_excess
            * (1 - z * z)
            / (256 * np.pi**3)
        )
        norm = float(
            np.real(
                np.vdot(
                    response,
                    self._source_rates.additional_cuts(mass)["pi pi gamma"] @ response,
                )
            )
        )
        marginals = []
        for label, charge, cosine in (("pi+", 1, z), ("pi-", -1, -z)):
            h = self._source_rates.pion_form_factor(mass, pair, cosine)
            amplitude = np.sum(h.conj() * response, axis=-1)
            raw = outer * half * np.sum(phase * abs(amplitude) ** 2 * weights, axis=-1)
            total = float(np.sum(raw))
            if total <= 0 or abs(total / norm - 1) > _SOURCE_MARGINAL_TOL:
                raise ValueError(
                    "Conditional radiative pion marginal quadrature did not converge."
                )
            marginals.append(
                PionMarginal(label, charge, energy, raw / total, kinetic=kinetic)
            )
        return pion, tuple(marginals)

    @staticmethod
    def _source_double_line(
        energies: np.ndarray,
        e0: float,
        daughter_mass: float,
        sinh_a: float,
        sinh_b: float,
    ) -> np.ndarray:
        """Two isotropic boosts of one line, normalized per particle in MeV^-1.

        The density is an allowed rapidity length divided by 4 sinh(a)
        sinh(b) p0. This preserves massive-particle normalization, polarization
        already included in a pion-rest response, and compressed line support.
        """
        if sinh_a == 0 or sinh_b == 0:
            if e0 == daughter_mass:
                raise ValueError("An atomic daughter at rest requires a line/bin API.")
            moving = max(sinh_a, sinh_b)
            if moving == 0:
                raise ValueError("An unboosted atomic line requires a line/bin API.")
            return _generic_yields._line_box(energies, e0, daughter_mass, moving)
        values = np.asarray(energies, dtype=np.longdouble)
        result = np.zeros_like(values)
        a, b = np.arcsinh(np.longdouble(sinh_a)), np.arcsinh(np.longdouble(sinh_b))
        momentum = np.sqrt(
            np.longdouble(e0 - daughter_mass) * np.longdouble(e0 + daughter_mass)
        )
        if momentum == 0:
            center = (
                np.longdouble(daughter_mass)
                * np.hypot(1, np.longdouble(sinh_a))
                * np.hypot(1, np.longdouble(sinh_b))
            )
            half = (
                np.longdouble(daughter_mass)
                * np.longdouble(sinh_a)
                * np.longdouble(sinh_b)
            )
            return np.asarray(
                np.where(abs(values - center) < half, 1 / (2 * half), 0.0), dtype=float
            )
        active = values > daughter_mass
        if daughter_mass == 0:
            ratio_log = np.log1p((values[active] - e0) / e0)
            length = np.maximum(0, np.minimum(2 * min(a, b), a + b - abs(ratio_log)))
        else:
            t = np.arcsinh(
                np.sqrt(
                    (values[active] - daughter_mass) * (values[active] + daughter_mass)
                )
                / daughter_mass
            )
            r = np.arcsinh(momentum / daughter_mass)
            length = np.maximum(
                0, np.minimum(a + b, t + r) - np.maximum(abs(a - b), abs(t - r))
            )
        result[active] = length / (
            4 * np.longdouble(sinh_a) * np.longdouble(sinh_b) * momentum
        )
        return np.asarray(result, dtype=float)

    def _source_rest_table(
        self,
        charge: int,
        product: str,
        lower: float,
        order: int,
    ) -> tuple[np.ndarray, np.ndarray, tuple[tuple[int | None, float, float], ...]]:
        physical = (
            parameters.charged_pion_mass if charge else parameters.neutral_pion_mass
        )
        daughter = parameters.electron_mass if product == "positron" else 0.0
        maximum = (
            physical / 2
            if charge == 0
            else (
                physical * physical
                + (
                    daughter * daughter
                    if product == "positron"
                    else -parameters.electron_mass**2
                )
            )
            / (2 * physical)
        )
        minimum = max(daughter, min(lower, maximum / 2))
        features = []
        if charge == 0 and product == "photon":
            rho = (2 * parameters.electron_mass / physical) ** 2
            x = rho * np.exp(np.linspace(0, np.sqrt(np.log(1 / rho)), order) ** 2)
            features.extend(physical / 2 * (1 - x))
        elif daughter:
            features.extend(
                maximum
                - np.geomspace(np.spacing(maximum), maximum - daughter, order // 4)
            )
        grid = np.unique(
            np.concatenate(
                (
                    np.geomspace(max(minimum, np.finfo(float).tiny), maximum, order),
                    np.linspace(daughter, maximum, order),
                    features,
                )
            )
        )
        grid = grid[(grid > daughter) & (grid >= minimum) & (grid <= maximum)]
        if daughter:
            grid = np.unique(np.concatenate(([np.nextafter(daughter, np.inf)], grid)))
        density = _generic_yields._pion_decay(grid, 0.0, charge=charge, product=product)
        return grid, density, _generic_yields._pion_rest_lines(charge, product)

    @staticmethod
    def _source_boost_table(
        density: np.ndarray,
        energies: np.ndarray,
        beta: float,
        rest_energies: np.ndarray,
        *,
        mass: float = 0.0,
    ) -> np.ndarray:
        """Vectorized primitive of the maintained piecewise-linear boost rule.

        Near-coincident primitive values fall back to the spline's direct
        interval integral, retaining tiny endpoint overlaps and small boosts.
        """
        if beta < np.finfo(float).eps:
            return np.interp(energies, rest_energies, density, left=0.0, right=0.0)
        result = np.zeros_like(energies)
        active = energies > mass
        gamma = 1 / np.sqrt(1 - beta * beta)
        momentum = np.sqrt((energies[active] - mass) * (energies[active] + mass))
        lo = np.maximum(gamma * (energies[active] - beta * momentum), rest_energies[0])
        hi = np.minimum(gamma * (energies[active] + beta * momentum), rest_energies[-1])
        allowed = hi > lo
        spline = InterpolatedUnivariateSpline(
            rest_energies,
            density / np.sqrt((rest_energies - mass) * (rest_energies + mass)),
            k=1,
        )
        primitive = spline.antiderivative()
        low, high = primitive(lo[allowed]), primitive(hi[allowed])
        values = high - low
        narrow = abs(values) < 1e-6 * np.maximum(abs(low), abs(high))
        values[narrow] = [
            spline.integral(a, b)
            for a, b in zip(lo[allowed][narrow], hi[allowed][narrow], strict=True)
        ]
        selected = np.zeros_like(lo)
        selected[allowed] = values / (2 * beta * gamma)
        result[active] = selected
        return result

    def _source_pair_continuum(
        self,
        grid: np.ndarray,
        marginals: tuple[PionMarginal, ...],
        production_mass: float,
        product: str,
        order: int,
    ) -> tuple[np.ndarray, list[tuple[int | None, float, float, float]]]:
        daughter = parameters.electron_mass if product == "positron" else 0.0
        rest_data = {}
        atoms = []
        continuum = np.zeros((3, grid.size) if product == "neutrino" else grid.size)
        for pion in marginals:
            charge = pion.charge
            if (product == "positron" and charge < 0) or (
                product == "neutrino" and charge == 0
            ):
                continue
            excess = pion.gamma_minus_one(production_mass).ravel()
            boosts = np.sqrt(np.maximum(excess * (2 + excess), 0))
            if bool(charge) not in rest_data:
                max_excess = max(
                    float(np.max(p.gamma_minus_one(production_mass)))
                    for p in marginals
                    if bool(p.charge) == bool(charge)
                )
                max_doppler = (
                    1 + max_excess + np.sqrt(max(max_excess * (2 + max_excess), 0))
                )
                rest_data[bool(charge)] = self._source_rest_table(
                    charge,
                    product,
                    float(grid[0]) / max_doppler,
                    order,
                )
            rest_grid, rest_density, lines = rest_data[bool(charge)]
            for boost, weight in zip(boosts, pion.weights.ravel(), strict=True):
                beta_p = float(boost / np.hypot(1, boost))
                if product == "neutrino":
                    for flavor, row in enumerate(rest_density):
                        if np.any(row):
                            continuum[flavor] += weight * self._source_boost_table(
                                row, grid, beta_p, rest_energies=rest_grid
                            )
                else:
                    continuum += weight * self._source_boost_table(
                        rest_density,
                        grid,
                        beta_p,
                        mass=daughter,
                        rest_energies=rest_grid,
                    )
                for flavor, e0, count in lines:
                    atoms.append((flavor, e0, weight * count, float(boost)))
        return continuum, atoms

    def _source_pair_grid(
        self,
        marginals: tuple[PionMarginal, ...],
        production_mass: float,
        product: str,
        lower: float,
        order: int,
    ) -> np.ndarray | None:
        daughter = parameters.electron_mass if product == "positron" else 0.0
        upper, features = [], []
        for pion in marginals:
            if (product == "positron" and pion.charge < 0) or (
                product == "neutrino" and pion.charge == 0
            ):
                continue
            excess = pion.gamma_minus_one(production_mass).ravel()
            ends, edges = self._pion_decay_support(pion.charge, excess, product)
            upper.extend(ends)
            features.extend(edges)
            if pion.charge == 0 and product == "photon":
                physical = parameters.neutral_pion_mass
                rho = (2 * parameters.electron_mass / physical) ** 2
                x = rho * np.exp(np.linspace(0, np.sqrt(np.log(1 / rho)), 32) ** 2)
                critical = physical / 2 * (1 - x)
                gamma = 1 + excess
                sinh = np.sqrt(np.maximum(excess * (2 + excess), 0))
                features.extend((critical[:, None] * (gamma + sinh)).ravel())
                features.extend((critical[:, None] / (gamma + sinh)).ravel())
        maximum = max(upper, default=0.0)
        if maximum <= daughter:
            return None
        # Smooth continuum preparation is independent of the narrow primary
        # boxes. Their actual endpoints are evaluated analytically below.
        minimum = max(daughter, min(lower, maximum / 2))
        grid = np.unique(
            np.concatenate(
                (
                    np.geomspace(max(minimum, np.finfo(float).tiny), maximum, order),
                    np.linspace(daughter, maximum, order),
                    np.asarray(features),
                )
            )
        )
        grid = grid[(grid > daughter) & (grid >= minimum) & (grid <= maximum)]
        if daughter:
            grid = np.unique(np.concatenate(([np.nextafter(daughter, np.inf)], grid)))
        return grid

    def _source_boost_hadronic(
        self,
        energies: np.ndarray,
        q: float,
        fs: str,
        product: str,
        *,
        order: int = _SOURCE_REST_ORDER,
    ) -> np.ndarray:
        """Fold the actual conditional pions through two isotropic boosts.

        Pion-rest polarized continua are prepared once per observation, then
        boosted numerically. Prompt pion lines use exact rapidity support.
        The decay-mode eigenvector, never the scattering response, fixes the
        normalized production marginals. No energy table persists on the model.
        """
        mass, response = self._source_decay_mode
        production_mass, marginals = self._source_pair_pions(fs, order)
        _, beta_a = _pair.pair_kinematics(q, mass)
        gamma_a = q / (2 * mass)
        sinh_b = gamma_a * beta_a
        daughter = parameters.electron_mass if product == "positron" else 0.0
        shape = (3, *energies.shape) if product == "neutrino" else energies.shape
        result = np.zeros(shape)
        active = energies > daughter
        if not np.any(active):
            return result
        momentum = np.sqrt(
            (energies[active] - daughter) * (energies[active] + daughter)
        )
        lower = max(
            daughter, float(np.min(gamma_a * (energies[active] - beta_a * momentum)))
        )
        grid = self._source_pair_grid(marginals, production_mass, product, lower, order)
        if grid is None:
            return result
        continuum, atoms = self._source_pair_continuum(
            grid, marginals, production_mass, product, order
        )
        for flavor, e0, count, sinh_p in atoms:
            line = count * self._source_double_line(
                energies, e0, daughter, sinh_p, sinh_b
            )
            if flavor is None:
                result += line
            else:
                result[flavor] += line
        if fs == "pi pi g" and product == "photon":
            pion = production_mass
            endpoint = (mass - 2 * pion) * (mass + 2 * pion) / (2 * mass)
            prompt_grid = np.unique(
                np.concatenate(
                    (
                        np.linspace(0, endpoint, order),
                        np.geomspace(
                            max(min(lower, endpoint / 2), np.finfo(float).tiny),
                            endpoint,
                            order,
                        ),
                    )
                )
            )
            prompt_grid = prompt_grid[prompt_grid > 0]
            prompt = _generic_yields.pipi_gamma_prompt(
                prompt_grid,
                mass,
                form_factor=self._source_rates.pion_form_factor,
                response=response,
                pion_mass=pion,
                order=64 if order <= _SOURCE_REST_ORDER else 96,
            )
            result += self._source_boost_table(
                prompt, energies, beta_a, rest_energies=prompt_grid
            )
        if product == "neutrino":
            result += np.array(
                [
                    (
                        self._source_boost_table(
                            row, energies, beta_a, rest_energies=grid
                        )
                        if np.any(row)
                        else np.zeros_like(energies)
                    )
                    for row in continuum
                ]
            )
        else:
            result += self._source_boost_table(
                continuum, energies, beta_a, mass=daughter, rest_energies=grid
            )
        return result

    def _source_observation_component(
        self,
        energies: np.ndarray,
        q: float,
        fs: str,
        product: str,
        *,
        order: int = 128,
    ) -> np.ndarray:
        """Prepare nested pion folds once, retaining their actual coherent marginal."""
        response = self._source_rates.unit_response(q)
        if fs == "pi pi g":
            pion, marginals = self._source_radiative_marginals(q, response, order)
        elif fs in _HADRONIC:
            provider = self._source_rates.three_pion
            pion = provider.pion_mass
            marginals = provider.marginal_nodes(
                q, channel=_HADRONIC[fs], response=response
            )
        else:
            return np.asarray(self._yield(energies, q, fs, product))
        continuum, atoms = self._source_pair_continuum(
            energies, marginals, pion, product, _SOURCE_REST_ORDER
        )
        daughter = parameters.electron_mass if product == "positron" else 0.0
        for flavor, e0, count, sinh_p in atoms:
            if sinh_p == 0:
                raise ValueError(
                    "An exactly resting secondary pion line requires a bin response."
                )
            line = count * _generic_yields._line_box(energies, e0, daughter, sinh_p)
            if flavor is None:
                continuum += line
            else:
                continuum[flavor] += line
        if fs == "pi pi g" and product == "photon":
            continuum += _generic_yields.pipi_gamma_prompt(
                energies,
                q,
                form_factor=self._source_rates.pion_form_factor,
                response=response,
                pion_mass=pion,
                order=96,
            )
        return continuum

    def total_conv_spectrum_fn(
        self,
        e_gam_min: float,
        e_gam_max: float,
        e_cm: float,
        energy_res: Callable,
        n_pts: int = 1000,
    ) -> InterpolatedUnivariateSpline:
        branches = self.annihilation_branching_fractions(e_cm)
        hadronic = any(branches.get(fs, 0) for fs in (*_HADRONIC, "pi pi g"))
        if not hadronic:
            return super().total_conv_spectrum_fn(
                e_gam_min, e_gam_max, e_cm, energy_res, n_pts
            )
        if branches["a a"]:
            result = self._pair_aware_convolution(
                e_gam_min,
                e_gam_max,
                e_cm,
                energy_res,
                n_pts,
                "photon",
                channel_yield=self._source_observation_component,
            )
            if result is not None:
                return result
        self._complete(e_cm, product="photon")

        def continuum(energies: np.ndarray) -> np.ndarray:
            return sum(
                branch
                * self._source_observation_component(energies, e_cm, fs, "photon")
                for fs, branch in branches.items()
                if branch
            )

        return parameters.convolved_spectrum_fn(
            e_gam_min,
            e_gam_max,
            energy_res,
            continuum,
            self.gamma_ray_lines(e_cm),
            n_pts,
        )

    def _f_eff_helper(self, fs: str, x_kd: float = 1e-4, mode: str = "quad") -> float:
        q = 2 * self.mx * (1 + 0.5 * vx_cmb(self.mx, x_kd) ** 2)
        branches = self.annihilation_branching_fractions(q)
        hadronic_channels = (*_HADRONIC, "pi pi g", "omega g", "phi g")
        hadronic = any(branches.get(channel, 0) for channel in hadronic_channels)
        has_box = False
        if branches["a a"]:
            decay = self._pair_decays(q)
            hadronic |= any(decay.get(channel, 0) for channel in hadronic_channels)
            has_box = bool(decay.get(fs, 0) and q / 2 > _deposition_floor(fs))
        if hadronic or has_box:
            return self._source_prepared_deposition(fs, q)
        return super()._f_eff_helper(fs, x_kd, mode)

    def _source_prepared_deposition(
        self, fs: str, q: float, *, order: int = _SOURCE_DEPOSITION_ORDER
    ) -> float:
        """Prepare the source continuum in MeV for the shared CMB fold."""
        photon = fs == "g g"
        lower = _deposition_floor(fs)
        product = "photon" if photon else "positron"
        branches = self.annihilation_branching_fractions(q)
        pair_fraction = branches["a a"]
        breaks = []
        if branches.get("pi pi g", 0):
            pion = self._source_rates.radiative_vertices.pion_mass
            breaks.append((q - 2 * pion) * (q + 2 * pion) / (2 * q))
        grid = np.geomspace(lower, q / 2, order)
        edges = np.asarray([x for x in breaks if lower < x < q / 2])
        grid = np.unique(
            np.concatenate(
                (grid, edges, np.nextafter(edges, 0.0), np.nextafter(edges, np.inf))
            )
        )
        grid = grid[(grid >= lower) & (grid <= q / 2)]
        density = np.zeros_like(grid)
        for channel, branch in branches.items():
            if branch and channel != "a a":
                density += branch * self._source_observation_component(
                    grid,
                    q,
                    channel,
                    product,
                    order=128 if order <= _SOURCE_DEPOSITION_ORDER else 256,
                )
        if pair_fraction:
            density += pair_fraction * self._pair_lepton_yield(
                grid, q, product, self._pair_decays(q)
            )
        spline = InterpolatedUnivariateSpline(grid, density, k=1, ext=1)

        return self._fold_deposition(
            fs, q, pair_fraction, spline, continuum_breaks=edges
        )

    def gamma_ray_lines(
        self,
        e_cm: float,
        *,
        final_state: str | None = None,
    ) -> dict[str, dict[str, float]]:
        """Return weighted primary lines, or one exclusive event's line dictionary.

        e_cm is in MeV. The default requires complete annihilation rates.
        An explicit final_state selects an exclusive supported event, with
        bf=1; the standard g-g label carries two photons and V-g one. Primary
        photons are excluded from dnde_photon continua in both conventions.
        """
        if final_state is None:
            return super().gamma_ray_lines(e_cm)
        if self._rate(final_state, e_cm) == 0:
            return {}
        if final_state == "g g":
            energy = e_cm / 2
        elif final_state in ("omega g", "phi g"):
            channel = {"omega g": "omega gamma", "phi g": "phi gamma"}[final_state]
            energy = _generic_yields.vector_gamma_line(e_cm, channel=channel)
        else:
            return {}
        return {final_state: {"energy": energy, "bf": 1.0}}

    def positron_lines(
        self,
        e_cm: float,
        *,
        final_state: str | None = None,
    ) -> dict[str, dict[str, float]]:
        """Return primary e+ lines in MeV, with one positron per e-e event.

        The default gives complete branching weights; an explicit exclusive
        final_state uses bf=1. No charge-summed factor belongs in this API.
        """
        if final_state is None:
            return super().positron_lines(e_cm)
        if self._rate(final_state, e_cm) == 0 or final_state != "e e":
            return {}
        return {final_state: {"energy": e_cm / 2, "bf": 1.0}}

    def _gamma_ray_line_energies(self, e_cm: RealOrRealArray) -> dict[str, float]:
        self._complete(e_cm, product="photon")
        lines = {"g g": e_cm / 2}
        for fs, channel in (("omega g", "omega gamma"), ("phi g", "phi gamma")):
            if fs in self.list_annihilation_final_states() and self._rate(fs, e_cm) > 0:
                lines[fs] = _generic_yields.vector_gamma_line(e_cm, channel=channel)
        return lines

    def _spectrum_funcs(self) -> dict[str, Callable]:
        return {
            fs: partial(self.dnde_photon, final_state=fs)
            for fs in self.list_annihilation_final_states()
        }

    def _positron_spectrum_funcs(self) -> dict[str, Callable]:
        return {
            fs: partial(self.dnde_positron, final_state=fs)
            for fs in self.list_annihilation_final_states()
        }

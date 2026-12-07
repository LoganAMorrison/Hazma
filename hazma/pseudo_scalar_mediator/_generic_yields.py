"""Conditional per-event stable yields, separate from source rates and dispatch.

Production weights retain the caller's coherent bare-field response. Three-
pion production uses its provider's common mass, while decays use physical
pion masses at the same Lorentz factor. This is an isospin-limit production
approximation, not a physical-mass three-body phase-space calculation.

Charged-pion lepton/neutrino kernels retain the fully polarized daughter muon.
Photon kernels retain their existing unpolarized radiative-decay approximations.
Vector decays use inclusive unpolarized tables: V-gamma production is transverse,
so their boosted angular distributions are an explicitly unpolarized-decay
approximation. No transverse spin-density accuracy is claimed here.
"""

from collections.abc import Callable
from functools import cache
from typing import Protocol

import numpy as np

from hazma import parameters, spectra
from hazma._core import axial_vector_mediator as _decays
from hazma.spectra import (
    dnde_photon_neutral_pion_dalitz,
    dnde_positron_neutral_pion,
)
from hazma.utils import RealOrRealArray

from . import _radiative
from ._three_pion import PionMarginal

_PRODUCTS = ("photon", "positron", "neutrino")
_VECTOR_MASSES = {
    "omega gamma": parameters.omega_mass,
    "phi gamma": parameters.phi_mass,
}
_ORDER = 96
_MIN_ORDER = 8


class ThreePionProvider(Protocol):
    """Common-mass coherent production marginals, one probability per label."""

    @property
    def pion_mass(self) -> float: ...

    def marginal_nodes(
        self, q: float, *, channel: str, response: np.ndarray
    ) -> tuple[PionMarginal, ...]: ...


def _energies(energies: RealOrRealArray, product: str) -> np.ndarray:
    if product not in _PRODUCTS:
        raise ValueError(f"product must be one of {_PRODUCTS}.")
    values = np.asarray(energies)
    if values.dtype.kind not in "iuf" or not np.all(np.isfinite(values)):
        raise ValueError("Product energies must be real and finite, in MeV.")
    if np.any(values < 0):
        raise ValueError("Product energies must be nonnegative, in MeV.")
    return np.asarray(values, dtype=float)


def _shape(values: np.ndarray, product: str) -> tuple[int, ...]:
    return (3, *values.shape) if product == "neutrino" else values.shape


def _result(values: np.ndarray, shape: tuple[int, ...]) -> RealOrRealArray:
    result = values.reshape(shape)
    return result.item() if result.ndim == 0 else result


def _response(response: np.ndarray) -> np.ndarray:
    vector = np.asarray(response, dtype=complex)
    if vector.ndim != 1 or not vector.size or not np.all(np.isfinite(vector)):
        raise ValueError("response must be a finite nonempty complex vector.")
    scale = max(np.max(np.abs(vector.real)), np.max(np.abs(vector.imag)))
    if scale == 0:
        raise ValueError("A zero response has no conditional distribution.")
    # Complex magnitudes can overflow although both components are finite;
    # complex division can form an overflowing reciprocal for subnormal scales.
    return vector.real / scale + 1j * (vector.imag / scale)


def _photon_decay(
    decay: Callable[[RealOrRealArray, float], RealOrRealArray],
    energies: np.ndarray,
    parent_energy: float,
) -> np.ndarray:
    # The radiative kernels' dN/dE is undefined exactly at the soft endpoint.
    # Excluding zero matches the production-photon support convention.
    result = np.zeros_like(energies)
    positive = energies > 0
    result[positive] = decay(energies[positive], parent_energy)
    return result


@cache
def _pion_rest_lines(
    charge: int, product: str
) -> tuple[tuple[int | None, float, float], ...]:
    """Return (flavor, rest energy in MeV, multiplicity) for each prompt line."""
    if charge == 0:
        # PDG branching used by the maintained neutral-pion photon kernel.
        return (
            ((None, parameters.neutral_pion_mass / 2, 2 * 0.98823),)
            if product == "photon"
            else ()
        )
    if product == "photon" or (charge < 0 and product == "positron"):
        return ()
    pion = parameters.charged_pion_mass
    lines = []
    for flavor, mass in (
        ((0, parameters.electron_mass), (1, parameters.muon_mass))
        if product == "neutrino"
        else ((None, parameters.electron_mass),)
    ):
        e0 = (
            pion * pion + (mass * mass if product == "positron" else -mass * mass)
        ) / (2 * pion)
        # Rest bin counts retain the maintained branching fraction. Eight ulps
        # cover rounding of the line energy with negligible continuum area.
        delta = 4 * np.spacing(e0)
        counts = _decays.charged_pion_yields(
            product, np.array([e0 - delta, e0 + delta]), True, pion
        )
        lines.append(
            (flavor, e0, float(counts[flavor if flavor is not None else 0, 0]))
        )
    return tuple(lines)


def _line_box(
    energies: np.ndarray, e0: float, daughter_mass: float, sinh: float
) -> np.ndarray:
    """Isotropic unit line density in MeV^-1, omitting a true rest atom."""
    if sinh == 0:
        return np.zeros_like(energies, dtype=float)
    half = sinh * np.sqrt((e0 - daughter_mass) * (e0 + daughter_mass))
    center = e0 * np.hypot(1.0, sinh)
    return (np.abs(energies - center) < half) / (2 * half)


def _pion_decay(
    energies: np.ndarray,
    gamma_minus_one: float,
    *,
    charge: int,
    product: str,
) -> np.ndarray:
    """Return maintained moving densities or the continuum alone at rest."""
    mass = parameters.charged_pion_mass if charge else parameters.neutral_pion_mass
    physical_energy = mass + mass * gamma_minus_one
    if charge == 0:
        if product == "photon":
            density = np.asarray(
                dnde_photon_neutral_pion_dalitz(energies, physical_energy)
            )
            sinh = np.sqrt(gamma_minus_one * (2 + gamma_minus_one))
            for _, e0, count in _pion_rest_lines(charge, product):
                density = density + count * _line_box(energies, e0, 0.0, sinh)
            return density
        if product == "positron":
            return np.asarray(dnde_positron_neutral_pion(energies, physical_energy))
        return np.zeros((3, *energies.shape))
    if product == "photon":
        return _photon_decay(
            spectra.dnde_photon_charged_pion, energies, physical_energy
        )
    if product == "positron" and charge < 0:
        return np.zeros_like(energies)
    density = np.asarray(
        _decays.charged_pion_yields(
            product, energies, False, mass * gamma_minus_one, kinetic=True
        )
    )
    return density[0] if product == "positron" else density


def _fold_pions(
    energies: np.ndarray,
    marginals: tuple[PionMarginal, ...],
    production_mass: float,
    product: str,
) -> np.ndarray:
    if not np.isfinite(production_mass) or production_mass <= 0:
        raise ValueError("Physical pion decays require positive production_mass.")
    result = np.zeros(_shape(energies, product))
    for pion in marginals:
        excess = pion.gamma_minus_one(production_mass).ravel()
        weights = pion.weights.ravel()
        for boost, weight in zip(excess, weights, strict=True):
            result += weight * _pion_decay(
                energies, float(boost), charge=pion.charge, product=product
            )
    return result


def three_pion_spectrum(  # noqa: PLR0913 - independent production and decay inputs.
    energies: RealOrRealArray,
    q: float,
    *,
    provider: ThreePionProvider,
    response: np.ndarray,
    channel: str,
    product: str,
) -> RealOrRealArray:
    """Fold all three labeled coherent pion marginals into dN/dE (MeV^-1).

    Parameters
    ----------
    energies : float or numpy.ndarray
        Nonnegative stable-particle total energies in MeV.
    q : float
        Center-of-mass energy in MeV, above the provider's channel threshold.
    provider : ThreePionProvider
        Common-mass production provider. Each labeled marginal integrates to one.
    response : numpy.ndarray
        Complex bare-field response, in the provider's basis and convention.
        Its overall scale cancels in this conditional spectrum.
    channel : str
        ``pi+ pi- pi0`` or ``pi0 pi0 pi0``.
    product : str
        ``photon``, ``positron`` (e+ only), or ``neutrino`` (nu+antinu).

    Returns
    -------
    float or numpy.ndarray
        Per-event spectrum in MeV^-1. Neutrinos have leading flavor axis
        (e, mu, tau), including for scalar input; other products preserve shape.

    Notes
    -----
    Physical pion decay masses are inserted at fixed gamma. Thus the sum of
    rescaled pion energies need not equal q. Dalitz radiation is included once
    per neutral pion. Only pi+ contributes charged-pion positrons; both charged
    pions contribute neutrinos. No production rate, Bose factor or CMB charge
    doubling belongs in this per-event fold. Closed/zero-rate conditions raise
    through the provider. The inherited decay approximations are stated in
    this module's docstring; delta distributions at exactly resting parents
    are not represented by a continuous dN/dE.
    """
    values = _energies(energies, product)
    marginals = provider.marginal_nodes(
        q, channel=channel, response=_response(response)
    )
    result = _fold_pions(values.ravel(), marginals, provider.pion_mass, product)
    return _result(result, _shape(values, product))


def _radiative_normalization(
    q: float,
    form_factor: _radiative.FormFactor,
    response: np.ndarray,
    pion_mass: float,
    order: int,
) -> float:
    cut = _radiative.pipi_gamma_cut(q, form_factor, pion_mass=pion_mass, order=order)
    norm = float(np.vdot(response, cut @ response).real)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("The projected channel has no finite nonzero probability.")
    return norm


def pipi_gamma_prompt(  # noqa: PLR0913 - independent production and decay inputs.
    energies: RealOrRealArray,
    q: float,
    *,
    form_factor: _radiative.FormFactor,
    response: np.ndarray,
    pion_mass: float = parameters.charged_pion_mass,
    order: int = _ORDER,
) -> RealOrRealArray:
    """Return the single production photon density in MeV^-1 per pi+pi-gamma event.

    All energies and pion_mass use MeV. The optical form-factor column and
    complex response use ``_radiative``'s h-dagger-y convention. Integrate
    the projected dB/(dt dz) over -1<z<1 at t=q²-2qE and multiply by |dt/dE|=2q.
    The full physical Dalitz cut normalizes the spectrum to one photon.
    Closed and zero-rate conditional distributions raise. Scalar/array shape
    is preserved. This is the production continuum; no AP/FSR or rho-gamma
    contribution is added to it separately.
    """
    values = _energies(energies, "photon")
    vector = _response(response)
    if not isinstance(order, int) or order < _MIN_ORDER:
        raise ValueError("order must be an integer of at least 8.")
    if not np.isfinite(q) or q <= 2 * pion_mass:
        raise ValueError("A conditional distribution requires q > 2 pion_mass.")
    norm = _radiative_normalization(q, form_factor, vector, pion_mass, order)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    endpoint = (q - 2 * pion_mass) * (q + 2 * pion_mass) / (2 * q)
    flat = values.ravel()
    result = np.zeros_like(flat)
    active = (flat > 0) & (flat < endpoint)
    gap = 2 * q * flat[active, None]
    excess = 2 * q * (endpoint - flat[active, None])
    pair = 4 * pion_mass**2 + excess
    z = nodes[None, :]
    column = np.asarray(form_factor(q, pair, z), dtype=complex)
    if (
        column.ndim == 0
        or column.shape[-1] != vector.size
        or not np.all(np.isfinite(column))
    ):
        raise ValueError("form_factor must have finite columns matching response.")
    amplitude = np.sum(column.conj() * vector, axis=-1)
    # t*beta_pi**3 = excess*sqrt(excess/t). Recovering either positive gap
    # from rounded t loses most of the phase space at the nearest open q.
    measure = gap**3 * excess * np.sqrt(excess / pair) / (8192 * np.pi**3 * q**2)
    projected = measure * (1 - z**2) * abs(amplitude) ** 2
    result[active] = 2 * q / norm * (projected @ weights)
    return _result(result, values.shape)


def pipi_gamma_spectrum(  # noqa: PLR0913 - independent production and decay inputs.
    energies: RealOrRealArray,
    q: float,
    *,
    form_factor: _radiative.FormFactor,
    response: np.ndarray,
    product: str,
    pion_mass: float = parameters.charged_pion_mass,
    order: int = _ORDER,
) -> RealOrRealArray:
    """Return conditional stable pi+pi-gamma yields in MeV^-1 per event.

    Inputs use the conventions of :func:`pipi_gamma_prompt`; product is photon,
    positron or neutrino. Labeled pion quadratures include coherent interference
    and each pion decay exactly once. Photons include the analytic production
    continuum once. Positrons count pi+ only; neutrinos are nu+antinu with
    leading (e,mu,tau) axis. Other outputs preserve scalar/array shape.
    Production and decay masses use the fixed-gamma prescription documented
    for :func:`three_pion_spectrum`. Lepton/neutrino decays retain the polarized
    muon; photon decay kernels retain their radiative approximations. No rate
    or CMB factor is applied.
    """
    values = _energies(energies, product)
    vector = _response(response)
    kinetic, weights = _radiative.pipi_gamma_kinetics(
        q, form_factor, vector, pion_mass=pion_mass, order=order
    )
    marginals = tuple(
        PionMarginal(
            label, charge, pion_mass + kinetic[label], weights, kinetic=kinetic[label]
        )
        for label, charge in (("pi+", 1), ("pi-", -1))
    )
    result = _fold_pions(values.ravel(), marginals, pion_mass, product)
    if product == "photon":
        result += np.asarray(
            pipi_gamma_prompt(
                values.ravel(),
                q,
                form_factor=form_factor,
                response=vector,
                pion_mass=pion_mass,
                order=order,
            )
        )
    return _result(result, _shape(values, product))


def vector_gamma_line(q: float, *, channel: str) -> float:
    """Return the separate primary photon line energy in MeV, one per event.

    q is the scalar CM energy in MeV; channel is omega gamma or phi gamma.
    Closed conditional queries raise. A continuum caller must add this line
    using its channel branching fraction once, outside the decay spectrum.
    """
    if channel not in _VECTOR_MASSES:
        raise ValueError("channel must be omega gamma or phi gamma.")
    return float(_radiative.vector_gamma_energies(q, _VECTOR_MASSES[channel])[0])


def vector_gamma_spectrum(
    energies: RealOrRealArray, q: float, *, channel: str, product: str
) -> RealOrRealArray:
    """Return the vector's secondary continuum in MeV^-1 per V-gamma event.

    energies and scalar q use MeV; channel is omega gamma or phi gamma.
    product is photon, positron (e+ only) or neutrino (nu+antinu, leading
    e/mu/tau axis). Other output shapes match energies. Existing vector decay
    wrappers include their physical decay branching fractions. The separate
    production photon line is excluded; :func:`vector_gamma_line` supplies it.
    This uses the unpolarized-vector decay approximation, despite the
    transverse production spin density. Closed conditional channels raise.
    """
    values = _energies(energies, product)
    if channel not in _VECTOR_MASSES:
        raise ValueError("channel must be omega gamma or phi gamma.")
    parent = _radiative.vector_gamma_energies(q, _VECTOR_MASSES[channel])[1]
    vector = channel.split(maxsplit=1)[0]
    decay = getattr(spectra, f"dnde_{product}_{vector}")
    result = (
        _photon_decay(decay, values.ravel(), float(parent))
        if product == "photon"
        else np.asarray(decay(values.ravel(), float(parent)))
    )
    return _result(result, _shape(values, product))

r"""Elementary ALP matching and light-quark spurions in the source-card convention.

No running, meson amplitudes, physical-mass substitutions or propagator is
implied. Heavy-quark matching retains the finite one-loop form below every
active heavy-pair threshold; light-quark photon triangles are replaced by
chiral sources, never added as free-quark loops. See the project reference
``elementary-matching.md`` for signs, invariants and approximation limits.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import numpy as np

from hazma.parameters import alpha_em, standard_model_masses
from hazma.pseudo_scalar_mediator._rates import ArrayLike, _nonnegative, _real
from hazma.pseudo_scalar_mediator._source import FLAVORS, PseudoScalarSource

_LIGHT = ("u", "d", "s")
_HEAVY = ("c", "b", "t")
_PERTURBATIVE = _HEAVY + ("e", "mu", "tau")
_MASS = np.array([standard_model_masses[q] for q in _LIGHT])
_CHARGE_SQUARED = np.array([4 / 9, 1 / 9, 1 / 9])
_WEIGHT = (1 / _MASS) / np.sum(1 / _MASS)
_COLOR_CHARGE = {"c": 4 / 3, "b": 1 / 3, "t": 4 / 3, "e": 1, "mu": 1, "tau": 1}


def fermion_loop(
    cme: ArrayLike,
    mass: ArrayLike,
    *,
    basis: Literal["mass", "derivative"] = "mass",
) -> complex | np.ndarray:
    r"""Return B1-1 (mass basis) or B1 (derivative basis), dimensionless.

    Finite real ``cme >= 0`` and ``mass > 0`` use MeV and broadcast. With
    tau=4m^2/q^2, B1=1-tau*f(tau)^2 (Bauer 1708.00443, Eq. 14). The
    q^2+i0 continuation has negative imaginary part above q=2m. The
    mass-basis values at q=0 and q=2m are -1 and -pi^2/4 respectively.
    A series preserves derivative decoupling when q/m is very small.
    """
    if basis not in ("mass", "derivative"):
        raise ValueError("basis must be 'mass' or 'derivative'.")
    energy, mass = np.broadcast_arrays(
        _nonnegative(cme, "cme"), _real(mass, "mass", positive=True)
    )
    result = np.empty(energy.shape, dtype=complex)
    below = energy * 0.5 <= mass
    x = 0.5 * (energy[below] / mass[below])
    ratio = np.ones_like(x)
    np.divide(np.arcsin(x), x, out=ratio, where=x != 0)
    result[below] = -(ratio**2)
    inverse = 2 * (mass[~below] / energy[~below])
    rapidity = np.empty_like(inverse)
    near = inverse >= 0.5  # noqa: PLR2004 - use threshold excess near the cut.
    open_energy, open_mass = energy[~below], mass[~below]
    beta = np.sqrt(
        ((open_energy[near] - 2 * open_mass[near]) / open_energy[near])
        * (1 + inverse[near])
    )
    rapidity[near] = np.arctanh(beta)
    rapidity[~near] = (
        np.log(open_energy[~near])
        - np.log(open_mass[~near])
        + np.log((1 + np.sqrt((1 - inverse[~near]) * (1 + inverse[~near]))) / 2)
    )
    result[~below] = -((inverse * (np.pi / 2 + 1j * rapidity)) ** 2)
    if basis == "derivative":
        result += 1
        # arcsin(x)^2/x^2 through x^12. The coefficient of x^(2n-2)
        # is 4^n/[2 n^2 binomial(2n,n)]; at x<=0.05 the omitted tail
        # is below 4e-17 relative to the leading derivative term.
        small = below & (energy * 0.5 <= 0.05 * mass)
        z = (0.5 * (energy[small] / mass[small])) ** 2
        result[small] = -z * (
            1 / 3
            + z
            * (
                8 / 45
                + z * (4 / 35 + z * (128 / 1575 + z * (128 / 2079 + z * 1024 / 21021)))
            )
        )
    return complex(result) if result.ndim == 0 else result


def effective_fermion_couplings(source: PseudoScalarSource) -> Mapping[str, float]:
    """Return dimensionless g_f + m_f c_f/Lambda for all charged flavors.

    Masses are the shared Hazma MeV constants, as in the source-card Yukawa
    constructor. This on-shell identity does not include radiative running.
    """
    return MappingProxyType(
        {
            flavor: source.g_f[flavor]
            + standard_model_masses[flavor] * source.c_f[flavor] / source.scale_mev
            for flavor in FLAVORS
        }
    )


def _triangle(
    source: PseudoScalarSource, energy: np.ndarray, flavor: str
) -> np.ndarray:
    """Return the dimensionless loop combination including its axial anomaly."""
    mass = standard_model_masses[flavor]
    return np.asarray(
        source.c_f[flavor] * fermion_loop(energy, mass, basis="derivative")
        + (source.g_f[flavor] * source.scale_mev / mass) * fermion_loop(energy, mass)
    )


def heavy_gluon_coefficient(
    source: PseudoScalarSource, cme: ArrayLike
) -> float | np.ndarray:
    r"""Return dimensionless c_G(q) after integrating out c,b,t at one loop.

    ``cme`` is a nonnegative energy in MeV. For each active heavy flavor,
    q must be strictly below 2m_Q. The result retains the finite triangle
    form factor; it is not a local Wilson coefficient valid at every q.
    At q=0 it is c_G-sum_Q Lambda*g_Q/m_Q: derivative sources decouple.
    No energy ceiling is applied when every heavy source vanishes.
    QCD running, bound states and higher-loop corrections are absent.
    """
    energy = _nonnegative(cme, "cme")
    result = np.full(energy.shape, source.c_g, dtype=float)
    for flavor in _HEAVY:
        if source.g_f[flavor] == 0 and source.c_f[flavor] == 0:
            continue
        if np.any(energy >= 2 * standard_model_masses[flavor]):
            raise ValueError(f"Heavy {flavor} matching requires cme < 2*m_{flavor}.")
        result += _triangle(source, energy, flavor).real
    return float(result) if result.ndim == 0 else result


@dataclass(frozen=True, slots=True)
class ChiralSource:
    """Light (u,d,s) coefficients after removal of the gluon operator.

    ``density`` multiplies -i*a*qbar*gamma5*q and is dimensionless;
    ``axial`` multiplies da*qbar*gamma*gamma5*q and has units MeV^-1.
    ``photon_contact`` is K in +alpha*K*a*F*Ftilde/(8*pi), in MeV^-1,
    excluding the finite heavy-quark/lepton photon triangles. The supplied
    q-dependent ``gluon_coefficient`` is dimensionless. Tuples are immutable.
    These source data supply neither a meson mixing matrix nor a width.
    """

    axial: tuple[float, float, float]
    density: tuple[float, float, float]
    photon_contact: float
    gluon_coefficient: float
    qa: tuple[float, float, float]

    @property
    def density_invariant(self) -> tuple[float, float, float]:
        """Return I=P+2mA, dimensionless and invariant under light rotations."""
        return tuple(np.asarray(self.density) + 2 * _MASS * self.axial)

    @property
    def axial_singlet(self) -> float:
        """Return S=Tr A in MeV^-1; Tr(A T0)=S/sqrt(6) for T0=1/sqrt(6)."""
        return float(sum(self.axial))

    @property
    def anomaly_invariant(self) -> float:
        """Return signed J=K+12 Tr(A Q^2) in MeV^-1, without finite triangles."""
        return float(self.photon_contact + 12 * np.dot(self.axial, _CHARGE_SQUARED))

    @property
    def density_singlet(self) -> float:
        """Return Tr P, dimensionless; unlike Tr I, this depends on representation."""
        return float(sum(self.density))


def _chiral_coefficients(
    source: PseudoScalarSource, gluon: np.ndarray, canonical: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    scale = source.scale_mev
    density = np.array([source.g_f[q] for q in _LIGHT])
    derivative = np.array([source.c_f[q] for q in _LIGHT])
    qa = _WEIGHT if source.qa == "minv" else np.asarray(source.qa)
    invariant = density + _MASS * derivative / scale
    singlet = (derivative.sum() + gluon) / (2 * scale)
    anomaly = (source.c_gamma + 6 * np.dot(derivative, _CHARGE_SQUARED)) / scale
    if not canonical:
        axial = (derivative + gluon[..., None] * qa) / (2 * scale)
        pseudoscalar = density - gluon[..., None] * _MASS * qa / scale
        contact = (source.c_gamma - 6 * gluon * np.dot(qa, _CHARGE_SQUARED)) / scale
    elif source.representative == "no-mass-mixing":
        # Cancel the derivative terms analytically so a pure derivative
        # source has exactly zero density and no spurious photon contact.
        universal = (np.sum(density / _MASS) - gluon / scale) / np.sum(1 / _MASS)
        pseudoscalar = np.broadcast_to(universal[..., None], gluon.shape + (3,))
        shift = (density - pseudoscalar) / (2 * _MASS)
        axial = derivative / (2 * scale) + shift
        contact = source.c_gamma / scale - 12 * np.sum(shift * _CHARGE_SQUARED, axis=-1)
    else:
        axial = singlet[..., None] * _WEIGHT
        pseudoscalar = invariant - 2 * _MASS * axial
        contact = anomaly - 12 * np.sum(axial * _CHARGE_SQUARED, axis=-1)
    return axial, pseudoscalar, contact, qa


def match_chiral_source(
    source: PseudoScalarSource, cme: float, *, canonical: bool = True
) -> ChiralSource:
    """Match one nonnegative scalar virtual mass in MeV to light spurions.

    Uses the finite below-threshold heavy matching domain. ``canonical=False``
    retains the requested trace-one Q_a rotation; otherwise the requested
    representative fixes the traceless freedom. Both preserve I, S and J.
    No theory-specific meson or HLS provider is selected by this operation.
    """
    energy = _nonnegative(cme, "cme")
    if energy.ndim != 0:
        raise ValueError("match_chiral_source requires one scalar cme.")
    gluon = np.asarray(heavy_gluon_coefficient(source, energy))
    axial, density, contact, qa = _chiral_coefficients(source, gluon, canonical)
    return ChiralSource(
        tuple(axial), tuple(density), float(contact), float(gluon), tuple(qa)
    )


def regular_photon_amplitude(
    source: PseudoScalarSource, cme: ArrayLike, *, canonical: bool = True
) -> complex | np.ndarray:
    r"""Return regular h(q) in +h*a*F*Ftilde/4, in MeV^-1.

    Nonnegative MeV energies vectorize. This is alpha/(2*pi) times the
    selected chiral contact K plus exact heavy-quark and lepton triangles,
    with their positive derivative anomaly shifts included once. It shares
    the heavy-gluon matching domain. There are no light-quark free triangles
    or meson poles. For hadronic sources this is a basis-dependent regular
    term, not a complete observable; the meson amplitude must use the same
    representative. For purely leptonic sources it is the full one-loop h.
    """
    energy = _nonnegative(cme, "cme")
    gluon = np.asarray(heavy_gluon_coefficient(source, energy))
    _, _, contact, _ = _chiral_coefficients(source, gluon, canonical)
    coefficient = np.asarray(contact, dtype=complex)
    for flavor in _PERTURBATIVE:
        if source.g_f[flavor] != 0 or source.c_f[flavor] != 0:
            coefficient = coefficient + (
                2
                * _COLOR_CHARGE[flavor]
                * _triangle(source, energy, flavor)
                / source.scale_mev
            )
    result = alpha_em / (2 * np.pi) * coefficient
    return complex(result) if result.ndim == 0 else result

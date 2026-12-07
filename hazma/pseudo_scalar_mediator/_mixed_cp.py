r"""Dirac primitives for ``L_int = -a chibar (g_s + i g_p gamma5) chi``.

Real couplings are dimensionless; energies, masses and widths use MeV.
Rates are per distinguishable incoming pair, without a population factor.
The exclusive identical-aa rate includes coherent t/u exchange and 1/2!,
with no cubic mediator interaction. No public model or source matching is
implied by these private primitives.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad

from ._rates import ArrayLike, _beta, _nonnegative, _real, _result

_QUAD_RTOL = 2e-11
_COLLINEAR_TRANSFORM_BOUNDARY = 0.5


def dark_width(
    cme: ArrayLike, dm_mass: ArrayLike, g_s: ArrayLike, g_p: ArrayLike
) -> float | np.ndarray:
    """Return the off-shell Dirac partial width in MeV at invariant mass cme.

    Nonnegative invariant and fermion masses in MeV and finite real
    dimensionless couplings broadcast. The spin-summed decay density is
    ``2 cme^2 (g_p^2 + g_s^2 beta_chi^2)``. The width is consequently
    ``cme (g_p^2 beta_chi + g_s^2 beta_chi^3)/(8 pi)`` and vanishes at
    and below threshold, including zero invariant mass.
    """
    energy, mass, scalar, pseudo = np.broadcast_arrays(
        _nonnegative(cme, "cme"),
        _nonnegative(dm_mass, "dm_mass"),
        _real(g_s, "g_s"),
        _real(g_p, "g_p"),
    )
    width = np.zeros_like(energy)
    active = energy > 2 * mass
    beta = _beta(energy[active], mass[active])
    width[active] = (
        energy[active]
        * beta
        * (pseudo[active] ** 2 + (scalar[active] * beta) ** 2)
        / (8 * np.pi)
    )
    return _result(width)


def incoming_density(
    cme: ArrayLike, dm_mass: ArrayLike, g_s: ArrayLike, g_p: ArrayLike
) -> float | np.ndarray:
    """Return the initial spin average in MeV^2 for a spin-zero source.

    Arguments broadcast and have the domain of :func:`dark_width`.
    The density is ``cme^2 (g_p^2 + g_s^2 beta_chi^2)/2``, with zero
    below threshold and the pseudoscalar s wave retained at threshold.
    Multiplying by an outgoing squared amplitude and propagator does not
    include phase space or the incoming flux.
    """
    energy, mass, scalar, pseudo = np.broadcast_arrays(
        _nonnegative(cme, "cme"),
        _nonnegative(dm_mass, "dm_mass"),
        _real(g_s, "g_s"),
        _real(g_p, "g_p"),
    )
    density = np.zeros_like(energy)
    active = energy >= 2 * mass
    beta = _beta(energy[active], mass[active])
    density[active] = (
        (energy[active] * pseudo[active]) ** 2
        + (energy[active] * scalar[active] * beta) ** 2
    ) / 2
    return _result(density)


def cross_section_from_rate(
    cme: ArrayLike, dm_mass: ArrayLike, rate: ArrayLike
) -> float | np.ndarray:
    """Convert a nonnegative per-pair Møller rate to a cross section in MeV^-2.

    Finite nonnegative energies and masses use MeV; rates use MeV^-2 and
    may be positive infinity at a zero-width pole. Inputs broadcast.
    Below the incoming threshold the result is zero. At threshold a
    positive rate gives infinity and a zero rate gives zero. The flux is
    ``v_Moller = 2 beta_chi``; no population factor is applied.
    """
    values = np.asarray(rate)
    if values.dtype.kind not in "iuf":
        raise ValueError("rate must be real and numeric.")
    values = np.asarray(values, dtype=float)
    if np.any(np.isnan(values)) or np.any(values < 0):
        raise ValueError("rate must be nonnegative and not NaN.")
    energy, mass, values = np.broadcast_arrays(
        _nonnegative(cme, "cme"), _nonnegative(dm_mass, "dm_mass"), values
    )
    sigma = np.zeros_like(energy)
    active = (energy >= 2 * mass) & (values != 0)
    with np.errstate(divide="ignore"):
        sigma[active] = values[active] / (2 * _beta(energy[active], mass[active]))
    return _result(sigma)


def _pair_integral(  # noqa: PLR0913, PLR0917 - dimensionless physical point
    initial: float,
    final: float,
    mass_ratio: float,
    mediator_ratio: float,
    scalar: float,
    pseudo: float,
) -> float:
    """Integrate the spin average over cos(theta) in [-1,1]."""
    d = 1 + final
    x = 4 * initial * final / d**2
    # Subtracting x from one loses the small fermion mass at high energy.
    gap = (mediator_ratio**4 + 4 * final * mass_ratio**2) / d**2
    root = math.sqrt(x if x < _COLLINEAR_TRANSFORM_BOUNDARY else 1 - gap)
    if root >= 1:
        raise ValueError(
            "Collinear pair kinematics are unresolved at float64 precision."
        )
    length = (
        math.atanh(root)
        if x < _COLLINEAR_TRANSFORM_BOUNDARY
        else math.log1p(root) - math.log(gap) / 2
    )
    total = scalar**2 + pseudo**2

    def integrand(u: float) -> float:
        # z=tanh(L*u)/sqrt(x) resolves the collinear region. D=1-x*z^2
        # is sech(L*u)^2, evaluated without subtracting nearly equal numbers.
        if root:
            z = math.tanh(length * u) / root
            inverse_d = math.cosh(length * u) ** 2
            weight = length / root * inverse_d
            one_minus_z2 = (
                (1 / inverse_d - gap) / root**2
                if x >= _COLLINEAR_TRANSFORM_BOUNDARY
                else 1 - z**2
            )
        else:
            z, weight, one_minus_z2 = u, 1.0, 1 - u**2
        longitudinal = (
            mass_ratio**2 * initial * (-(scalar**2) * d + total * final * z**2) ** 2
        )
        transverse = total**2 * initial * final**2 * z**2 * one_minus_z2
        pseudoscalar = (mass_ratio * scalar * pseudo * d) ** 2
        return (longitudinal + transverse + pseudoscalar) * weight

    integral, error = quad(integrand, 0, 1, epsabs=0, epsrel=_QUAD_RTOL)
    if not math.isfinite(integral) or error > _QUAD_RTOL * integral:
        raise ArithmeticError("Mixed-CP pair angular integration did not converge.")
    # Evenness doubles [0,1]; the positive spin squares supply 32/d^4.
    return 64 * integral / d**4


def pair_annihilation_rate(
    cme: ArrayLike,
    dm_mass: ArrayLike,
    mediator_mass: ArrayLike,
    g_s: ArrayLike,
    g_p: ArrayLike,
) -> float | np.ndarray:
    r"""Return the exclusive identical-aa per-pair Møller rate in MeV^-2.

    Nonnegative CM energy, positive masses (MeV), and finite real
    dimensionless couplings broadcast. The coherent fermion t/u amplitude
    is integrated over cos(theta) in [-1,1], with initial spin average
    1/4 and identical-final-state factor 1/2!. Thus the rate is
    ``beta_a/(32 pi cme^2) integral <|M|^2> dz``. Integration uses positive
    spin squares and relative tolerance 2e-11; failure raises ArithmeticError.

    Below incoming threshold and at/below outgoing threshold the rate is
    zero. Exactly at incoming threshold it retains the mixed s wave,
    ``g_s^2 g_p^2 sqrt(1-r)/(2 pi dm_mass^2 (2-r)^2)``, where
    ``r=mediator_mass^2/dm_mass^2 < 1``. Pure scalar and pure pseudoscalar
    incoming limits are p waves. Zero masses and unresolved float64
    collinear kinematics are rejected. This exclusive tree-level kernel
    includes no cubic vertex, higher multiplicity, or finite-width smearing.
    """
    energy, mass, mediator, scalar, pseudo = np.broadcast_arrays(
        _nonnegative(cme, "cme"),
        _real(dm_mass, "dm_mass", positive=True),
        _real(mediator_mass, "mediator_mass", positive=True),
        _real(g_s, "g_s"),
        _real(g_p, "g_p"),
    )
    rate = np.zeros_like(energy)
    active = (
        (energy >= 2 * mass) & (energy > 2 * mediator) & ((scalar != 0) | (pseudo != 0))
    )
    rest = active & (energy == 2 * mass) & (scalar != 0) & (pseudo != 0)
    beta = _beta(energy[rest], mediator[rest])
    scalar_mantissa, scalar_exponent = np.frexp(scalar[rest])
    pseudo_mantissa, pseudo_exponent = np.frexp(pseudo[rest])
    mass_mantissa, mass_exponent = np.frexp(mass[rest])
    # Evaluate the exact s wave before any coupling square can underflow.
    # Combining exponents also avoids overflow in gs*gp and in mass^2.
    mantissa = (scalar_mantissa * pseudo_mantissa / mass_mantissa) ** 2
    mantissa *= beta / (2 * np.pi * (1 + beta**2) ** 2)
    exponent = 2 * (scalar_exponent + pseudo_exponent - mass_exponent)
    with np.errstate(over="ignore", under="ignore"):
        rate[rest] = np.ldexp(mantissa, exponent)
    # Both pure-coupling s waves vanish exactly, without angular quadrature.
    active &= energy > 2 * mass
    e, m, a = energy[active], mass[active], mediator[active]
    coupling_scale = np.maximum(np.abs(scalar[active]), np.abs(pseudo[active]))
    initial = _beta(e, m) ** 2
    final_beta = _beta(e, a)
    integrals = np.array(
        [
            _pair_integral(r, b**2, 2 * mx / q, 2 * ma / q, gs, gp)
            for q, mx, ma, r, b, gs, gp in zip(
                e,
                m,
                a,
                initial,
                final_beta,
                scalar[active] / coupling_scale,
                pseudo[active] / coupling_scale,
                strict=True,
            )
        ]
    )
    scale_mantissa, scale_exponent = np.frexp(coupling_scale)
    energy_mantissa, energy_exponent = np.frexp(e)
    # Homogeneity supplies scale^4/q^2 outside the normalized quadrature.
    # Recombine binary exponents only after the bounded mantissa products.
    mantissa = final_beta * integrals / (32 * np.pi)
    mantissa *= (scale_mantissa**2 / energy_mantissa) ** 2
    with np.errstate(over="ignore", under="ignore"):
        rate[active] = np.ldexp(mantissa, 4 * scale_exponent - 2 * energy_exponent)
    return _result(rate)


def pair_cross_section(
    cme: ArrayLike,
    dm_mass: ArrayLike,
    mediator_mass: ArrayLike,
    g_s: ArrayLike,
    g_p: ArrayLike,
) -> float | np.ndarray:
    """Return the identical-aa cross section in MeV^-2, with Møller flux.

    Arguments and broadcasting match :func:`pair_annihilation_rate`.
    A nonzero mixed rate at incoming threshold gives infinity; a zero
    rate gives zero, including simultaneous incoming/outgoing thresholds.
    """
    return cross_section_from_rate(
        cme, dm_mass, pair_annihilation_rate(cme, dm_mass, mediator_mass, g_s, g_p)
    )

r"""On-shell ``chi chibar -> a a`` for ``L = -i g a chibar gamma5 chi``.

Only coherent fermion t/u exchange is included. The final identical-particle
factor is included; a Dirac population factor is not. Masses and energies use
MeV and rates use MeV^-2. The decay treatment assumes narrow, independent,
on-shell spin-zero mediators. Cubic vertices and higher multiplicities are
outside this kernel.
"""

from __future__ import annotations

import numpy as np

from hazma.utils import RealOrRealArray

ArrayLike = RealOrRealArray | list[float] | tuple[float, ...]
_SERIES_BOUNDARY = 0.5


def _real(value: ArrayLike, name: str, *, positive: bool = False) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be real and numeric.")
    result = np.asarray(array, dtype=float)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite.")
    if positive and np.any(result <= 0):
        raise ValueError(f"{name} must be positive.")
    return result


def _result(value: np.ndarray) -> float | np.ndarray:
    return float(value) if value.ndim == 0 else value


def _beta(energy: np.ndarray, mass: np.ndarray) -> np.ndarray:
    # Subtract before division to retain the first representable energy excess.
    excess = (energy - mass - mass) / energy
    # Away from threshold, the mass complement avoids rounding the speed low.
    squared = np.where(
        excess <= 1 - excess,
        excess * (2 - excess),
        1 - (2 * (mass / energy)) ** 2,
    )
    return np.sqrt(np.maximum(squared, 0.0))


def _angular_integral(
    x: np.ndarray, r: np.ndarray, initial_complement: np.ndarray, complement: np.ndarray
) -> np.ndarray:
    """Integrate z^2 (1-r z^2)/(1-x z^2)^2 over [-1,1]."""
    result = np.empty_like(x)
    small = x < _SERIES_BOUNDARY
    # The convergent positive series avoids subtraction of the threshold zeros.
    terms = np.zeros_like(x[small])
    power = np.ones_like(terms)
    for n in range(64):
        terms += 2 * (n + 1) * power * (1 / (2 * n + 3) - r[small] / (2 * n + 5))
        power *= x[small]
    result[small] = terms
    y, b = x[~small], r[~small]
    gap, eta = complement[~small], initial_complement[~small]
    root = np.sqrt(y)
    log_term = (np.log1p(root) - 0.5 * np.log(gap)) / root
    # Splitting 1-r z^2 = (1-r) + r(1-z^2) keeps both contributions positive.
    # The mass ratios retain both small complements even when y or b round to 1.
    result[~small] = (eta / gap - eta * log_term) / y + b * (
        (3 - y) * log_term - 3
    ) / y**2
    return result


def annihilation_rate(
    cme: ArrayLike, dm_mass: ArrayLike, mediator_mass: ArrayLike, coupling: ArrayLike
) -> float | np.ndarray:
    r"""Return the per-pair Møller rate in MeV^-2, including ``1/2!``.

    All arguments broadcast. ``cme`` is a nonnegative CM energy in MeV;
    both masses must be positive in MeV and ``coupling`` real dimensionless.
    Closed channels and both exact thresholds give zero. Zero-mass singular
    limits and kinematics with an unresolved collinear denominator are rejected.

    With incoming/outgoing momenta p,k, A=s/2-ma^2 and z=cos(theta), the
    spin average of the coherent amplitude is
    ``8 g^4 s p^2 k^4 z^2 (1-beta_chi^2 z^2)/(A^2-4p^2k^2z^2)^2``.
    Integrating over z in [-1,1] gives ``beta_a/(32 pi s)`` times this
    average. This is full two-body phase space with the identical-aa factor.
    Its incoming s-wave coefficient vanishes; the leading rate is p-wave.
    """
    energy, mx, ma, g = np.broadcast_arrays(
        _real(cme, "cme"),
        _real(dm_mass, "dm_mass", positive=True),
        _real(mediator_mass, "mediator_mass", positive=True),
        _real(coupling, "coupling"),
    )
    if np.any(energy < 0):
        raise ValueError("cme must be nonnegative.")
    result = np.zeros_like(energy)
    active = (energy / 2 > mx) & (energy / 2 > ma) & (g != 0)
    e, m, a = energy[active], mx[active], ma[active]
    initial = _beta(e, m) ** 2
    final_beta = _beta(e, a)
    final = final_beta**2
    initial_complement = (2 * (m / e)) ** 2
    final_complement = (2 * (a / e)) ** 2
    # A/s = (1+beta_a^2)/4; dimensionless ratios avoid large squared masses.
    x = np.minimum(4 * initial * final / (1 + final) ** 2, 1.0)
    complement = (final_complement**2 + 4 * final * initial_complement) / (
        1 + final
    ) ** 2
    if np.any(complement == 0):
        raise ValueError(
            "Collinear pair kinematics are unresolved at float64 precision."
        )
    result[active] = (
        (g[active] ** 2 / e) ** 2
        * final_beta
        * final
        * x
        / (4 * np.pi * (1 + final) ** 2)
        * _angular_integral(x, initial, initial_complement, complement)
    )
    return _result(result)


def cross_section(
    cme: ArrayLike, dm_mass: ArrayLike, mediator_mass: ArrayLike, coupling: ArrayLike
) -> float | np.ndarray:
    """Return the pair cross section in MeV^-2, zero at both thresholds.

    Arguments broadcast and have the units and domain of :func:`annihilation_rate`.
    The rate is divided by the incoming Møller velocity ``2 beta_chi``.
    """
    rate = np.asarray(annihilation_rate(cme, dm_mass, mediator_mass, coupling))
    energy, mass, rate = np.broadcast_arrays(
        np.asarray(cme, dtype=float), np.asarray(dm_mass, dtype=float), rate
    )
    sigma = np.zeros_like(rate)
    active = rate != 0
    sigma[active] = rate[active] / (2 * _beta(energy[active], mass[active]))
    return _result(sigma)


def pair_kinematics(
    cme: ArrayLike, mediator_mass: ArrayLike
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Return each on-shell mediator's CM energy (MeV) and speed (dimensionless).

    Positive masses and energies broadcast; energies below ``2 mediator_mass``
    are rejected. Each mediator has energy ``cme/2`` and an isotropic decay in
    its rest frame, independent of its production direction. The speed is zero
    at threshold; boosts indistinguishable from unity are rejected.
    """
    energy, mass = np.broadcast_arrays(
        _real(cme, "cme", positive=True),
        _real(mediator_mass, "mediator_mass", positive=True),
    )
    if np.any(energy / 2 < mass):
        raise ValueError("On-shell pair production requires cme >= 2 mediator_mass.")
    beta = _beta(energy, mass)
    if np.any(beta >= 1):
        raise ValueError("Pair boost is unresolved at float64 precision.")
    return _result(energy / 2), _result(beta)


def photon_line_box(
    energies: ArrayLike,
    cme: float,
    mediator_mass: float,
    branching_fraction: float = 1.0,
) -> float | np.ndarray:
    """Return the two-decay ``a a -> 4 gamma`` box yield in MeV^-1.

    ``energies`` are CM photon energies in MeV. Scalar ``cme`` and
    ``mediator_mass`` use MeV; the dimensionless branching fraction lies in
    [0,1]. The box integrates to ``4 branching_fraction`` photons per pair,
    since inclusive multiplicities weight each independent decay by its own
    branching fraction. Its open endpoints are ``cme/4 * (1 +/- beta_a)``.
    Exact pair threshold is a delta line and raises ValueError: it has no
    finite pointwise density. Endpoints are excluded and have zero measure.
    The lower endpoint is rationalized using the known mass and CM energy;
    the boost's Lorentz factor is never reconstructed from its rounded speed.
    """
    energy = _real(energies, "energies")
    fraction = _real(branching_fraction, "branching_fraction")
    if fraction.ndim or not 0 <= fraction <= 1:
        raise ValueError("branching_fraction must be a scalar in [0,1].")
    if np.ndim(cme) or np.ndim(mediator_mass):
        raise ValueError("cme and mediator_mass must be scalars for a photon box.")
    mediator_energy, beta = pair_kinematics(cme, mediator_mass)
    if beta == 0:
        raise ValueError("At pair threshold the photon yield is a delta line.")
    mass = float(mediator_mass)
    lower = (mass / mediator_energy) * mass / (2 * (1 + beta))
    upper = mediator_energy / 2 * (1 + beta)
    # E_+-E_- = E_a beta is stable even when the threshold box is very narrow.
    result = np.where(
        (energy > lower) & (energy < upper),
        4 * fraction / (mediator_energy * beta),
        0.0,
    )
    return _result(result)

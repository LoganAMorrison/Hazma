r"""Photon amplitudes for an exactly unmixed pseudoscalar lepton portal.

The conventions are ``L_int = -i a sum_l g_l lbar gamma5 l`` and
``L_gamma = +(h/4) a F_mu_nu Ftilde^mu_nu``, with epsilon^0123 = +1.
Thus ``h = alpha c_gamma/(2 pi scale) + alpha/pi sum_l (g_l/m_l)(B1-1)``.
The local coefficient is in the nonderivative mass basis: it carries no
extra anomaly shift. See Bauer et al., arXiv:1708.00443, Eqs. (13)-(15),
and arXiv:2012.12272, Sec. 2.3. Energies use MeV and h uses MeV^-1.

Only electron and muon loops are included. These complex amplitudes do not
define real neutral-channel cut vectors or a mixed neutral propagator.
"""

from __future__ import annotations

import numpy as np

from hazma.parameters import alpha_em, electron_mass, muon_mass
from hazma.utils import RealOrRealArray

ArrayLike = RealOrRealArray | list[float] | tuple[float, ...]


def _real(value: ArrayLike, name: str, *, positive: bool = False) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be real and numeric.")
    array = np.asarray(array, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite.")
    if positive and np.any(array <= 0.0):
        raise ValueError(f"{name} must be positive.")
    return array


def _nonnegative(value: ArrayLike, name: str) -> np.ndarray:
    array = _real(value, name)
    if np.any(array < 0.0):
        raise ValueError(f"{name} must be nonnegative.")
    return array


def lepton_loop(cme: ArrayLike, lepton_mass: ArrayLike) -> complex | np.ndarray:
    r"""Return the dimensionless mass-basis loop ``B1(4m^2/q^2)-1``.

    ``cme = q`` is nonnegative and ``lepton_mass = m`` positive, in MeV.
    Both are finite, real and broadcastable. The q=0 value is -1; at
    q=2m it is -pi^2/4. The physical q^2+i0 continuation has a negative
    imaginary part above threshold. Scalar inputs return a complex scalar.
    """
    energy, mass = np.broadcast_arrays(
        _nonnegative(cme, "cme"), _real(lepton_mass, "lepton_mass", positive=True)
    )
    loop = np.empty(energy.shape, dtype=complex)
    below = energy * 0.5 <= mass
    ratio = (energy[below] / mass[below]) * 0.5
    normalized = np.ones_like(ratio)
    # This ratio avoids infinity times zero in the heavy-mass limit.
    np.divide(np.arcsin(ratio), ratio, out=normalized, where=ratio != 0.0)
    loop[below] = -(normalized**2)
    inverse = 2.0 * (mass[~below] / energy[~below])
    rapidity = np.empty_like(inverse)
    near = inverse >= 0.5  # noqa: PLR2004 - acosh is stable near threshold.
    rapidity[near] = np.arccosh(1.0 / inverse[near])
    # acosh(q/2m) in log form stays finite when q/m overflows.
    rapidity[~near] = (
        np.log(energy[~below][~near])
        - np.log(mass[~below][~near])
        - np.log(2.0)
        + np.log1p(np.sqrt((1.0 - inverse[~near]) * (1.0 + inverse[~near])))
    )
    loop[~below] = -((inverse * (np.pi / 2.0 + 1j * rapidity)) ** 2)
    return complex(loop) if loop.ndim == 0 else loop


def photon_amplitude(
    cme: ArrayLike,
    g_e: ArrayLike,
    g_mu: ArrayLike,
    c_gamma: ArrayLike = 0.0,
    scale: ArrayLike = 1000.0,
) -> complex | np.ndarray:
    r"""Return the signed photon coefficient h(q) in MeV^-1.

    ``cme`` is nonnegative and ``scale`` positive, in MeV. The real,
    dimensionless ``g_e``, ``g_mu`` and mass-basis ``c_gamma`` retain their
    signs in the coherent amplitude. All inputs are finite and broadcast.
    The local term is ``alpha c_gamma/(2 pi scale)``; no derivative-basis
    anomaly term is added. Scalar inputs return a complex scalar.
    """
    energy, g_e, g_mu, c_gamma, scale = np.broadcast_arrays(
        _nonnegative(cme, "cme"),
        _real(g_e, "g_e"),
        _real(g_mu, "g_mu"),
        _real(c_gamma, "c_gamma"),
        _real(scale, "scale", positive=True),
    )
    amplitude = (
        alpha_em
        / np.pi
        * (
            c_gamma / (2.0 * scale)
            + g_e / electron_mass * lepton_loop(energy, electron_mass)
            + g_mu / muon_mass * lepton_loop(energy, muon_mass)
        )
    )
    return complex(amplitude) if amplitude.ndim == 0 else amplitude


def photon_width(
    cme: ArrayLike,
    g_e: ArrayLike,
    g_mu: ArrayLike,
    c_gamma: ArrayLike = 0.0,
    scale: ArrayLike = 1000.0,
) -> float | np.ndarray:
    r"""Return the off-shell two-photon partial width in MeV.

    Arguments match :func:`photon_amplitude`. The photon polarization sum
    is ``|h|^2 q^4/2``. Massless two-body phase space, including the 1/2!
    for identical photons, gives ``Gamma = q^3 |h|^2/(64 pi)``.
    """
    amplitude = photon_amplitude(cme, g_e, g_mu, c_gamma, scale)
    width = np.asarray(cme, dtype=float) ** 3 * np.abs(amplitude) ** 2 / (64 * np.pi)
    return float(width) if width.ndim == 0 else width


def annihilation_rate(  # noqa: PLR0913, PLR0917 - one physical parameter point
    cme: ArrayLike,
    dm_mass: ArrayLike,
    mediator_mass: ArrayLike,
    g_chi: ArrayLike,
    mediator_width: ArrayLike,
    g_e: ArrayLike,
    g_mu: ArrayLike,
    c_gamma: ArrayLike = 0.0,
    scale: ArrayLike = 1000.0,
) -> float | np.ndarray:
    r"""Return per-pair ``sigma v_Moller(chi chibar -> gamma gamma)`` in MeV^-2.

    Energies, masses, the positive ``scale`` and the fixed on-shell
    ``mediator_width`` use MeV; couplings are real and dimensionless.
    The mediator mass is positive; the other energies, masses and width
    are nonnegative. All inputs are finite and broadcastable.

    Initial spin averaging gives ``g_chi^2 s/2``. The photon sum and 1/2!
    give ``g_chi^2 |h(q)|^2 s^2/(64 pi |D|^2)``, with
    ``D = s - mediator_mass^2 + i mediator_mass mediator_width``.
    No Dirac population factor is included. Below the incoming threshold
    or for a zero amplitude/coupling the rate is zero; the nonzero s-wave
    threshold value is retained. An open zero-width pole gives infinity.
    """
    energy, dm_mass, mediator_mass, g_chi, width, amplitude = np.broadcast_arrays(
        _nonnegative(cme, "cme"),
        _nonnegative(dm_mass, "dm_mass"),
        _real(mediator_mass, "mediator_mass", positive=True),
        _real(g_chi, "g_chi"),
        _nonnegative(mediator_width, "mediator_width"),
        photon_amplitude(cme, g_e, g_mu, c_gamma, scale),
    )
    rate = np.zeros_like(energy)
    active = (
        (energy * 0.5 >= dm_mass) & (energy > 0.0) & (g_chi != 0.0) & (amplitude != 0.0)
    )
    q = energy[active]
    numerator = (
        g_chi[active] ** 2 * np.abs(amplitude[active]) ** 2 * q**4 / (64 * np.pi)
    )
    denominator = ((q - mediator_mass[active]) * (q + mediator_mass[active])) ** 2 + (
        mediator_mass[active] * width[active]
    ) ** 2
    with np.errstate(divide="ignore"):
        rate[active] = np.divide(
            numerator,
            denominator,
            out=np.full_like(numerator, np.inf),
            where=denominator != 0.0,
        )
    return float(rate) if rate.ndim == 0 else rate

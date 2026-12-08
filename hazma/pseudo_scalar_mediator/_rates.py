r"""Tree-level Dirac-pair rates for ``L_int = -i a sum_f g_f fbar gamma5 f``.

Masses and widths use MeV; cross sections and per-pair Møller rates use
MeV^-2 (natural units). All arguments broadcast, and scalar inputs return
floats. Couplings are real and dimensionless; their signs do not affect
these isolated-channel rates. No Dirac population factor is included.
"""

from __future__ import annotations

import numpy as np

from hazma.parameters import electron_mass, muon_mass
from hazma.utils import RealOrRealArray

ArrayLike = RealOrRealArray | list[float] | tuple[float, ...]


def _real(value: ArrayLike, name: str, *, positive: bool = False) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be real and numeric.")
    result = np.asarray(array, dtype=float)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite.")
    if positive and np.any(result <= 0.0):
        raise ValueError(f"{name} must be positive.")
    return result


def _nonnegative(value: ArrayLike, name: str) -> np.ndarray:
    result = _real(value, name)
    if np.any(result < 0.0):
        raise ValueError(f"{name} must be nonnegative.")
    return result


def _result(value: np.ndarray) -> float | np.ndarray:
    return float(value) if value.ndim == 0 else value


def _beta(energy: np.ndarray, mass: np.ndarray) -> np.ndarray:
    excess = np.zeros_like(energy, dtype=float)
    np.divide(energy - 2.0 * mass, energy, out=excess, where=energy > 0.0)
    # Subtract the masses before dividing: 1 - 2m/E loses the last ulps
    # of kinetic energy when E lies immediately above threshold.
    return np.sqrt(np.maximum(excess * (2.0 - excess), 0.0))


def partial_width(
    mass: ArrayLike, coupling: ArrayLike, fermion_mass: ArrayLike
) -> float | np.ndarray:
    """Return the pseudoscalar width to a distinguishable Dirac pair in MeV.

    ``mass`` and ``fermion_mass`` are nonnegative masses in MeV and
    ``coupling`` is real and dimensionless. The spin-summed matrix element
    is ``2 g^2 mass^2`` and two-body phase space gives
    ``g^2 mass beta / (8 pi)``. Closed channels, including their threshold,
    have zero width. Inputs must be finite and broadcastable.
    """
    mass, coupling, fermion_mass = np.broadcast_arrays(
        _nonnegative(mass, "mass"),
        _real(coupling, "coupling"),
        _nonnegative(fermion_mass, "fermion_mass"),
    )
    width = np.zeros_like(mass)
    active = (mass > 2.0 * fermion_mass) & (coupling != 0.0)
    width[active] = (
        coupling[active] ** 2
        * mass[active]
        * _beta(mass[active], fermion_mass[active])
        / (8.0 * np.pi)
    )
    return _result(width)


def leptonic_widths(
    mediator_mass: ArrayLike,
    dm_mass: ArrayLike,
    g_chi: ArrayLike,
    g_e: ArrayLike,
    g_mu: ArrayLike,
) -> dict[str, float | np.ndarray]:
    """Return on-shell electron, muon, invisible and total widths in MeV.

    ``mediator_mass`` is positive and ``dm_mass`` nonnegative, in MeV.
    Real dimensionless couplings and masses broadcast across all entries.
    The keys are ``e e``, ``mu mu``, ``chi chi`` and ``total``. The total
    contains exactly these three channels; it is the fixed on-shell width
    for the isolated leptonic benchmark, with no hadronic contributions.
    """
    mediator_mass, dm_mass, g_chi, g_e, g_mu = np.broadcast_arrays(
        _real(mediator_mass, "mediator_mass", positive=True),
        _nonnegative(dm_mass, "dm_mass"),
        _real(g_chi, "g_chi"),
        _real(g_e, "g_e"),
        _real(g_mu, "g_mu"),
    )
    widths = {
        "e e": partial_width(mediator_mass, g_e, electron_mass),
        "mu mu": partial_width(mediator_mass, g_mu, muon_mass),
        "chi chi": partial_width(mediator_mass, g_chi, dm_mass),
    }
    widths["total"] = widths["e e"] + widths["mu mu"] + widths["chi chi"]
    return widths


def annihilation_rate(  # noqa: PLR0913, PLR0917 - one physical parameter point
    cme: ArrayLike,
    dm_mass: ArrayLike,
    mediator_mass: ArrayLike,
    g_chi: ArrayLike,
    g_lepton: ArrayLike,
    lepton_mass: ArrayLike,
    mediator_width: ArrayLike,
) -> float | np.ndarray:
    """Return the per-pair ``sigma v_Moller`` in MeV^-2.

    ``cme``, masses and the fixed on-shell ``mediator_width`` use MeV.
    The mediator mass must be positive; other energies and masses are
    nonnegative. Couplings are finite, real and dimensionless. All inputs
    must be finite and broadcastable. The initial spin average is ``s/2``
    and final spin sum ``2s``, yielding
    ``g_chi^2 g_lepton^2 s beta_lepton / (8 pi |D|^2)`` with
    ``D = s - mediator_mass^2 + i mediator_mass mediator_width``.

    Below the incoming threshold the result is zero; exactly at it the
    s-wave rate is retained. Closed outgoing channels and zero couplings
    give zero even at a zero-width pole. A coupled open zero-width pole
    gives infinity. No symmetry or Dirac population factor is applied.
    """
    cme, dm_mass, mediator_mass, g_chi, g_lepton, lepton_mass, width = (
        np.broadcast_arrays(
            _nonnegative(cme, "cme"),
            _nonnegative(dm_mass, "dm_mass"),
            _real(mediator_mass, "mediator_mass", positive=True),
            _real(g_chi, "g_chi"),
            _real(g_lepton, "g_lepton"),
            _nonnegative(lepton_mass, "lepton_mass"),
            _nonnegative(mediator_width, "mediator_width"),
        )
    )
    rate = np.zeros_like(cme)
    active = (
        (cme >= 2.0 * dm_mass)
        & (cme > 2.0 * lepton_mass)
        & (g_chi != 0.0)
        & (g_lepton != 0.0)
    )
    energy = cme[active]
    numerator = (
        (g_chi[active] * g_lepton[active] * energy) ** 2
        * _beta(energy, lepton_mass[active])
        / (8.0 * np.pi)
    )
    denominator = (
        (energy - mediator_mass[active]) * (energy + mediator_mass[active])
    ) ** 2 + (mediator_mass[active] * width[active]) ** 2
    with np.errstate(divide="ignore"):
        rate[active] = np.divide(
            numerator,
            denominator,
            out=np.full_like(numerator, np.inf),
            where=denominator != 0.0,
        )
    return _result(rate)


def cross_section(  # noqa: PLR0913, PLR0917 - one physical parameter point
    cme: ArrayLike,
    dm_mass: ArrayLike,
    mediator_mass: ArrayLike,
    g_chi: ArrayLike,
    g_lepton: ArrayLike,
    lepton_mass: ArrayLike,
    mediator_width: ArrayLike,
) -> float | np.ndarray:
    """Return ``sigma = (sigma v_Moller) / (2 beta_chi)`` in MeV^-2.

    Arguments and validation match :func:`annihilation_rate`. A nonzero
    open rate at the incoming threshold gives infinity; a zero rate gives
    zero, including simultaneous incoming and outgoing thresholds.
    """
    rate = np.asarray(
        annihilation_rate(
            cme, dm_mass, mediator_mass, g_chi, g_lepton, lepton_mass, mediator_width
        )
    )
    energy, mass, rate = np.broadcast_arrays(
        np.asarray(cme, dtype=float), np.asarray(dm_mass, dtype=float), rate
    )
    beta = _beta(energy, mass)
    sigma = np.zeros_like(rate)
    with np.errstate(divide="ignore"):
        np.divide(rate, 2.0 * beta, out=sigma, where=rate != 0.0)
    return _result(sigma)

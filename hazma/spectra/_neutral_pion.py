"""Inclusive finite-mass neutral-pion Dalitz spectra.

The joint Kroll--Wada density and its single-particle marginals are derived in
``docs/source/neutral_pion_dalitz.rst``. No existing pion decay table uses these
additive providers implicitly.
"""

from functools import lru_cache

import numpy as np

from hazma.parameters import electron_mass as _ME
from hazma.parameters import neutral_pion_mass as _MPI
from hazma.utils import RealArray, RealOrRealArray

_BR = 0.01174
_SLOPE = 0.0315
_RHO = (2.0 * _ME / _MPI) ** 2
_PHOTON_MAX = _MPI * (1.0 - _RHO) / 2.0
_NARROW_BOOST = 1e-4
_BOOST_CHUNK = 128
_REST_NODES, _REST_WEIGHTS = np.polynomial.legendre.leggauss(24)
_BOOST_NODES, _BOOST_WEIGHTS = np.polynomial.legendre.leggauss(256)


def _pair_integral(lower: RealArray, upper: RealArray, power: int) -> RealArray:
    """Integrate the pair density divided by (1-x)**power over x.

    The map x=rho*exp(u**2) resolves both the pair threshold and the logarithmic
    invariant-mass range; the integration variable and integral are dimensionless.
    """
    lo = np.sqrt(np.maximum(np.log(lower / _RHO), 0.0))
    hi = np.sqrt(np.maximum(np.log(upper / _RHO), 0.0))
    half = (hi - lo) / 2.0
    u = lo[..., None] + half[..., None] * (_BOOST_NODES + 1.0)
    x = _RHO * np.exp(u * u)
    beta = np.sqrt(-np.expm1(-u * u))
    values = (
        2.0
        * u
        * (1.0 - x) ** (3 - power)
        * beta
        * (1.0 + _RHO / (2.0 * x))
        * (1.0 + _SLOPE * x) ** 2
    )
    return half * np.sum(values * _BOOST_WEIGHTS, axis=-1)


@lru_cache(maxsize=1)
def _normalization() -> float:
    return float(_pair_integral(np.asarray(_RHO), np.asarray(1.0), 0))


def _positron_rest(energies: RealArray, momenta: RealArray | None = None) -> RealArray:
    result = np.zeros_like(energies)
    if momenta is None:
        momenta = np.sqrt(np.maximum((energies - _ME) * (energies + _ME), 0.0))
    mask = (energies >= _ME) & (energies < _MPI / 2.0) & (momenta > 0.0)
    e = energies[mask]
    t = 4.0 * e / _MPI
    h = 4.0 * (_MPI / 2.0 - e) / _MPI
    momentum = 4.0 * momenta[mask] / _MPI
    # The allowed x interval solves |cos(theta)| <= 1. Its discriminant is
    # (2-t)**2 * (t**2-4*rho); the product of the two roots avoids cancellation.
    q = _RHO + 0.5 * h * (t + momentum)
    lower = _RHO / q
    width = h * momentum / (2.0 * h + _RHO)
    log_width = np.log1p(width / lower)
    log_x = 0.5 * log_width[:, None] * (_REST_NODES + 1.0)
    x = lower[:, None] * np.exp(log_x)
    # dc/dE cancels beta_e. Keeping the resulting sum of squares avoids a
    # polynomial antiderivative's cancellation at the soft-photon endpoint.
    density = (1.0 + _SLOPE * x) ** 2 * (
        (1.0 - x) ** 2 * (1.0 + _RHO / x) + (t[:, None] - 1.0 - x) ** 2
    )
    integral = 0.5 * log_width * np.sum(density * _REST_WEIGHTS, axis=-1)
    result[mask] = 1.5 * _BR / (_MPI * _normalization()) * integral
    return result


def _photon_rest(energies: RealArray) -> RealArray:
    result = np.zeros_like(energies)
    mask = (energies > 0.0) & (energies < _PHOTON_MAX)
    one_minus_x = 2.0 * energies[mask] / _MPI
    x = 1.0 - one_minus_x
    result[mask] = (
        2.0
        * _BR
        / (_MPI * _normalization())
        * one_minus_x**3
        / x
        * np.sqrt(np.maximum((x - _RHO) / x, 0.0))
        * (1.0 + _RHO / (2.0 * x))
        * (1.0 + _SLOPE * x) ** 2
    )
    return result


def _positron_boost(energies: RealArray, gamma_beta: float) -> RealArray:
    result = np.zeros_like(energies)
    mask = energies > _ME
    e = energies[mask]
    p = np.sqrt((e - _ME) * (e + _ME))
    # E*=m cosh(y) removes dE*/p*. Collinear rapidities add, so the inverse
    # boost bounds are |y_lab-y_boost| and y_lab+y_boost, clipped to support.
    lab_y = np.arcsinh(p / _ME)
    boost_y = np.arcsinh(gamma_beta)
    lower = np.abs(lab_y - boost_y)
    upper_raw = lab_y + boost_y
    upper = np.minimum(upper_raw, np.arccosh(_MPI / (2.0 * _ME)))
    allowed = upper > lower
    dy = upper[allowed] - lower[allowed]
    unclipped = upper[allowed] == upper_raw[allowed]
    dy[unclipped] = 2.0 * np.minimum(lab_y[allowed][unclipped], boost_y)
    y = lower[allowed, None] + 0.5 * dy[:, None] * (_BOOST_NODES + 1.0)
    # Retain p* independently: computing it from cosh(y)-1 loses precision
    # when both the positron and parent are nextafter their rest thresholds.
    values = _positron_rest(
        (_ME * np.cosh(y)).ravel(), (_ME * np.sinh(y)).ravel()
    ).reshape(y.shape)
    selected = np.zeros_like(e)
    selected[allowed] = dy / (4.0 * gamma_beta) * (values @ _BOOST_WEIGHTS)
    result[mask] = selected
    return result


def _photon_boost(energies: RealArray, gamma: float, gamma_beta: float) -> RealArray:
    result = np.zeros_like(energies)
    mask = energies > 0.0
    e = energies[mask]
    doppler = gamma + gamma_beta
    lower = e / doppler
    upper = np.minimum(e * doppler, _PHOTON_MAX)
    allowed = upper > lower
    lo, hi = lower[allowed], upper[allowed]
    if gamma_beta < _NARROW_BOOST:
        # The pair-mass map loses relative precision when its bounds coincide.
        # Integrate the narrow rest-energy interval directly in that limit.
        width = hi - lo
        unclipped = e[allowed] * doppler <= _PHOTON_MAX
        width[unclipped] = 2.0 * gamma_beta * e[allowed][unclipped]
        rest_e = lo[:, None] + 0.5 * width[:, None] * (_BOOST_NODES + 1.0)
        values = _photon_rest(rest_e.ravel()).reshape(rest_e.shape) / rest_e
        integral = width / (4.0 * gamma_beta) * (values @ _BOOST_WEIGHTS)
    else:
        xlo = np.maximum(1.0 - 2.0 * hi / _MPI, _RHO)
        xhi = 1.0 - 2.0 * lo / _MPI
        integral = (
            _BR / (_MPI * _normalization() * gamma_beta) * _pair_integral(xlo, xhi, 1)
        )
    selected = np.zeros_like(e)
    selected[allowed] = integral
    result[mask] = selected
    return result


def _spectrum(
    energies: RealOrRealArray, pion_energy: float, *, photon: bool
) -> RealOrRealArray:
    es = np.asarray(energies, dtype=float)
    if not np.isfinite(pion_energy) or not np.all(np.isfinite(es)):
        raise ValueError("Daughter and pion energies must be finite.")
    flat = es.ravel()
    if pion_energy < _MPI:
        values = np.zeros_like(flat)
    elif pion_energy == _MPI:
        values = _photon_rest(flat) if photon else _positron_rest(flat)
    else:
        gamma = pion_energy / _MPI
        gamma_beta = np.sqrt((pion_energy - _MPI) / _MPI) * np.sqrt(
            (pion_energy + _MPI) / _MPI
        )
        values = np.empty_like(flat)
        # Bound the temporary pair-mass/boost tensor for large energy arrays.
        for start in range(0, flat.size, _BOOST_CHUNK):
            chunk = slice(start, start + _BOOST_CHUNK)
            values[chunk] = (
                _photon_boost(flat[chunk], gamma, gamma_beta)
                if photon
                else _positron_boost(flat[chunk], gamma_beta)
            )
    return float(values[0]) if es.ndim == 0 else values.reshape(es.shape)


def dnde_positron_neutral_pion(
    positron_energies: RealOrRealArray, pion_energy: float
) -> RealOrRealArray:
    r"""Compute the positron spectrum from :math:`\pi^0\to\gamma e^+e^-`.

    Parameters
    ----------
    positron_energies : float or numpy.ndarray
        Positron total energies in the laboratory frame, in MeV.
    pion_energy : float
        Neutral-pion total energy in the laboratory frame, in MeV.
        Energies below the pion mass return zero.

    Returns
    -------
    float or numpy.ndarray
        Branch-weighted dN/dE in MeV^-1 per input pion, with the input shape.
        Its integral is 0.01174 positrons per pion, at rest and after boosting.

    Raises
    ------
    ValueError
        If a daughter or parent energy is nonfinite.

    Notes
    -----
    Uses leading-order finite-electron-mass Kroll--Wada kinematics, the PDG
    2025 Dalitz branching fraction and the MAMI 2026 linear transition-form-
    factor slope 0.0315. Radiative corrections and the double-Dalitz decay
    are omitted. See :doc:`/neutral_pion_dalitz` for equations and sources.
    The electron spectrum is identical. A charge-summed e+- spectrum is twice
    this result; callers whose CMB convention already doubles a positron
    spectrum must not apply that multiplicity again.
    """
    return _spectrum(positron_energies, pion_energy, photon=False)


def dnde_photon_neutral_pion_dalitz(
    photon_energies: RealOrRealArray, pion_energy: float
) -> RealOrRealArray:
    r"""Compute the photon component from :math:`\pi^0\to\gamma e^+e^-`.

    Parameters
    ----------
    photon_energies : float or numpy.ndarray
        Photon energies in the laboratory frame, in MeV.
    pion_energy : float
        Neutral-pion total energy in the laboratory frame, in MeV.
        Energies below the pion mass return zero.

    Returns
    -------
    float or numpy.ndarray
        Branch-weighted dN/dE in MeV^-1 per input pion, with the input shape.
        Its integral is 0.01174 photons per pion, at rest and after boosting.

    Raises
    ------
    ValueError
        If a daughter or parent energy is nonfinite.

    Notes
    -----
    Uses the same leading-order finite-mass distribution and measured inputs
    as :func:`dnde_positron_neutral_pion`. This is an additive Dalitz component;
    :func:`dnde_photon_neutral_pion` retains its gamma-gamma-only convention.
    See :doc:`/neutral_pion_dalitz` for the approximation and public sources.
    """
    return _spectrum(photon_energies, pion_energy, photon=True)

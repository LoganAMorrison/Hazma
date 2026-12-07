"""Independent mass-basis photon-loop and normalization checks."""

# ruff: noqa: PLR2004 - numerical reference values are explicit test data.

import math

import numpy as np
import pytest
from scipy.integrate import quad

from hazma.parameters import alpha_em, electron_mass, muon_mass
from hazma.pseudo_scalar_mediator._lepton_photons import (
    annihilation_rate,
    lepton_loop,
    photon_amplitude,
    photon_width,
)


def _parameter_integral(energy: float, mass: float) -> complex:
    r"""Integrate the independent Feynman-parameter logarithm in float64.

    Integrating y in -2m² int dx dy/(m²-q²xy-i0) leaves
    (2m²/q²) int dx log(1-q²x(1-x)/m²-i0)/x. Splitting at the
    on-shell roots fixes the cut and log1p preserves the heavy-mass limit.
    This reference uses no analytic arcsin/acosh loop or optional dependency.
    """
    if energy == 0:
        return -1.0 + 0j
    z = (energy / mass) ** 2
    if z == 4:
        # u=abs(1-2x), then u=exp(-v), turns the threshold logarithm
        # into the smooth independent integral -int_0^infinity v/sinh(v) dv.
        def threshold(v: float) -> float:
            return -1.0 if v == 0 else -2 * v * math.exp(-v) / (-math.expm1(-2 * v))

        return complex(quad(threshold, 0.0, np.inf, epsabs=2e-13, epsrel=2e-13)[0], 0.0)
    roots = []
    imaginary = 0.0
    if energy >= 2 * mass:
        beta = math.sqrt(1 - 4 / z)
        low = 2 / (z * (1 + beta))
        high = 1 - low
        roots = sorted({low, high})
        imaginary = -2 * math.pi / z * math.log(high / low)

    def integrand(x: float) -> float:
        if x == 0:
            return -2.0
        product = z * x * (1 - x)
        logarithm = math.log1p(-product) if product < 1 else math.log(abs(1 - product))
        return 2 / z * logarithm / x

    real = quad(
        integrand, 0.0, 1.0, points=roots, epsabs=2e-13, epsrel=2e-13, limit=200
    )[0]
    return complex(real, imaginary)


@pytest.mark.parametrize("mass", [electron_mass, muon_mass, 3.7])
@pytest.mark.parametrize("ratio", [0.0, 0.03, 0.5, 1.8, 2.0, 2.1, 3.0, 20.0])
def test_complex_loop_against_feynman_parameter_integral(
    mass: float, ratio: float
) -> None:
    expected = _parameter_integral(ratio * mass, mass)
    # The split Feynman-parameter quadrature is independent of the analytic
    # loop; 3e-13 covers adaptive error and libm rounding, resolving phase.
    assert lepton_loop(ratio * mass, mass) == pytest.approx(
        expected, rel=3e-13, abs=3e-14
    )


def test_zero_threshold_and_heavy_limits() -> None:
    assert lepton_loop(0.0, electron_mass) == -1.0
    threshold = 2 * electron_mass
    assert lepton_loop(threshold, electron_mass) == pytest.approx(
        -(np.pi**2) / 4, rel=2e-15
    )
    below, above = np.nextafter(threshold, 0.0), np.nextafter(threshold, np.inf)
    assert lepton_loop(below, electron_mass).imag == 0.0
    assert lepton_loop(above, electron_mass).imag < 0.0
    # The square-root cusp permits O(sqrt(eps)) displacement next to 2m.
    assert lepton_loop(above, electron_mass).real == pytest.approx(
        lepton_loop(threshold, electron_mass).real, abs=2e-7
    )
    # Expansion: -1 - q^2/(12m^2) + O(q^4/m^4).
    assert lepton_loop(1e-3, 1.0) == pytest.approx(-1 - 1e-6 / 12, abs=2e-14)
    assert lepton_loop(1e-200, 1e200) == -1.0


def test_light_mass_endpoint_phase_and_scale_invariance() -> None:
    # At q/(2m)=cosh(1), f=pi/2+i exactly, pinning both phase components.
    q = 2 * electron_mass * np.cosh(1.0)
    expected = -(((np.pi / 2 + 1j) / np.cosh(1.0)) ** 2)
    assert lepton_loop(q, electron_mass) == pytest.approx(expected, rel=2e-15)
    assert lepton_loop(1e200, 1e-200) == 0j
    assert lepton_loop(1e8, 1.0).imag < 0.0
    energies = np.array([0.0, 0.2, 2.0, 7.0])
    np.testing.assert_allclose(
        lepton_loop(energies * 1e5, 1e5),
        lepton_loop(energies, 1.0),
        rtol=2e-15,
        atol=1e-15,
    )


@pytest.mark.parametrize("contact", [-5.0, 5.0])
def test_signed_contact_interference_and_anomaly_offset(contact: float) -> None:
    q, ge, gmu, scale = 1.7, 0.003, -0.07, 900.0
    loop = (
        alpha_em
        / np.pi
        * (
            ge / electron_mass * _parameter_integral(q, electron_mass)
            + gmu / muon_mass * _parameter_integral(q, muon_mass)
        )
    )
    local = alpha_em * contact / (2 * np.pi * scale)
    expected = local + loop
    actual = photon_amplitude(q, ge, gmu, contact, scale)
    assert actual == pytest.approx(expected, rel=3e-13)
    expected_width = q**3 * abs(expected) ** 2 / (64 * np.pi)
    assert photon_width(q, ge, gmu, contact, scale) == pytest.approx(
        expected_width, rel=3e-13
    )
    # Reversing the loop sign preserves its isolated width but changes
    # interference. Using derivative B1 instead adds a spurious anomaly.
    wrong_sign = q**3 * abs(local - loop) ** 2 / (64 * np.pi)
    wrong_basis = (
        local + loop + alpha_em / np.pi * (ge / electron_mass + gmu / muon_mass)
    )
    assert abs(wrong_sign / expected_width - 1) > 0.1
    assert abs(abs(wrong_basis) ** 2 / abs(expected) ** 2 - 1) > 0.1


def test_local_contact_width_and_broadcasting() -> None:
    q = np.array([[0.0], [3.0], [300.0]])
    contact = np.array([-2.0, 0.0, 2.0])
    scale = np.array([1000.0, 2000.0, 4000.0])
    expected_h = np.broadcast_to(alpha_em * contact / (2 * np.pi * scale), (3, 3))
    np.testing.assert_allclose(
        photon_amplitude(q, 0.0, 0.0, contact, scale), expected_h, rtol=2e-15
    )
    # Two physical photon polarizations yield |M|^2=h^2 q^4/2;
    # integrated dPhi_2=1/(8pi), flux=1/(2q), and identical-state 1/2!.
    expected_width = expected_h**2 * q**3 / (64 * np.pi)
    np.testing.assert_allclose(
        photon_width(q, 0.0, 0.0, contact, scale), expected_width, rtol=2e-15
    )
    assert isinstance(photon_amplitude(3.0, 0.0, 0.0), complex)
    assert isinstance(photon_width(3.0, 0.0, 0.0), float)
    energies = np.array([[0.0], [1.0], [2.0], [4.0]])
    masses = np.array([0.5, 1.0, 2.0])
    actual = lepton_loop(energies, masses)
    expected = [[lepton_loop(q, m) for m in masses] for q in energies[:, 0]]
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.0)


def test_photon_rate_from_spin_sum_and_phase_space() -> None:
    q, mass, mediator, gchi, width = 120.0, 60.0, 150.0, -0.3, 2.4
    ge, gmu, contact, scale = 0.002, -0.08, 3.0, 1000.0
    h = (
        alpha_em
        / np.pi
        * (
            contact / (2 * scale)
            + ge / electron_mass * _parameter_integral(q, electron_mass)
            + gmu / muon_mass * _parameter_integral(q, muon_mass)
        )
    )
    initial = gchi**2 * q**2 / 2
    final = abs(h) ** 2 * q**4 / 2
    # sigma*v has initial flux 1/q^2, dPhi_2=1/(8pi), and 1/2!.
    propagator = (q**2 - mediator**2) ** 2 + (mediator * width) ** 2
    expected = initial * final / (q**2 * 16 * np.pi * propagator)
    actual = annihilation_rate(q, mass, mediator, gchi, width, ge, gmu, contact, scale)
    assert actual == pytest.approx(expected, rel=3e-13)
    assert isinstance(actual, float)
    assert annihilation_rate(q - 1, mass, mediator, gchi, width, ge, gmu) == 0.0
    np.testing.assert_allclose(
        annihilation_rate([q, q], mass, mediator, gchi, width, ge, gmu, contact, scale),
        [expected, expected],
        rtol=3e-13,
    )


def test_photon_rate_pole_and_zero_channel_conventions() -> None:
    assert np.isinf(annihilation_rate(120.0, 60.0, 120.0, 1.0, 0.0, 1.0, 0.0))
    assert annihilation_rate(120.0, 60.0, 120.0, 0.0, 0.0, 1.0, 0.0) == 0.0
    assert annihilation_rate(120.0, 60.0, 120.0, 1.0, 0.0, 0.0, 0.0) == 0.0
    assert annihilation_rate(0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0) == 0.0


@pytest.mark.parametrize("bad", [np.nan, np.inf, 1j, "1", True])
def test_nonphysical_numeric_inputs_rejected(bad: float | complex | str | bool) -> None:
    with pytest.raises(ValueError):
        lepton_loop(bad, 1.0)
    with pytest.raises(ValueError):
        photon_amplitude(1.0, bad, 0.0)
    with pytest.raises(ValueError):
        annihilation_rate(3.0, 1.0, 4.0, 0.1, bad, 0.0, 0.0)


def test_nonphysical_domains_and_incompatible_shapes_rejected() -> None:
    with pytest.raises(ValueError):
        lepton_loop(-1.0, 1.0)
    with pytest.raises(ValueError):
        lepton_loop(1.0, 0.0)
    with pytest.raises(ValueError):
        photon_width(1.0, 0.0, 0.0, scale=0.0)
    with pytest.raises(ValueError):
        annihilation_rate(3.0, -1.0, 4.0, 0.1, 0.1, 0.0, 0.0)
    with pytest.raises(ValueError):
        annihilation_rate(3.0, 1.0, 0.0, 0.1, 0.1, 0.0, 0.0)
    with pytest.raises(ValueError):
        lepton_loop(np.ones(2), np.ones(3))

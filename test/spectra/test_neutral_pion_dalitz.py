"""Independent finite-mass Kroll--Wada checks (NA62, arXiv:1612.08162).

The reference integrates in the pair invariant mass, independently of the
production marginal's logarithmic x quadrature and boost rapidity quadrature.
"""

from collections.abc import Callable

import numpy as np
import pytest
from scipy.integrate import quad

from hazma import spectra
from hazma.cmb import f_eff_ep
from hazma.parameters import electron_mass as ME
from hazma.parameters import neutral_pion_mass as MPI
from hazma.spectra.boost import make_boost_function
from hazma.utils import RealOrRealArray

Spectrum = Callable[[RealOrRealArray, float], RealOrRealArray]

BR = 0.01174  # PDG 2025 pi-zero listing, p. 2.
SLOPE = 0.0315  # Prakhov et al., arXiv:2512.03431v2 (2026).
RHO = (2 * ME / MPI) ** 2
POSITRON = spectra.dnde_positron_neutral_pion
PHOTON = spectra.dnde_photon_neutral_pion_dalitz


def pair_density(q: float) -> float:
    """Unnormalized Kroll--Wada density in pair mass q (MeV^-1)."""
    x = (q / MPI) ** 2
    return (
        2
        / q
        * (1 - x) ** 3
        * np.sqrt(1 - (2 * ME / q) ** 2)
        * (1 + 2 * (ME / q) ** 2)
        * (1 + SLOPE * x) ** 2
    )


def pair_average(function: Callable[[float], float]) -> float:
    norm = quad(pair_density, 2 * ME, MPI, epsabs=1e-11, epsrel=1e-11)[0]
    return (
        BR
        / norm
        * quad(
            lambda q: pair_density(q) * function(q),
            2 * ME,
            MPI,
            epsabs=1e-10,
            epsrel=1e-10,
        )[0]
    )


def electron_second_moment(q: float) -> float:
    x = (q / MPI) ** 2
    mass_term = (2 * ME / q) ** 2
    mean_c2 = ((1 + mass_term) / 3 + (1 - mass_term) / 5) / (
        (1 + mass_term) + (1 - mass_term) / 3
    )
    return (MPI / 4) ** 2 * ((1 + x) ** 2 + (1 - x) ** 2 * (1 - mass_term) * mean_c2)


def measured_moment(
    function: Spectrum, pion_energy: float, mass: float, power: int
) -> float:
    # Integrating in log energy resolves the low-energy turnover at high boosts.
    # E<1e-10 MeV contributes less than 1e-16 photons for these parent energies.
    lower = max(mass, 1e-10)
    return quad(
        lambda z: np.exp((power + 1) * z) * function(np.exp(z), pion_energy),
        np.log(lower),
        np.log(pion_energy),
        epsabs=2e-10,
        epsrel=3e-8,
        limit=200,
    )[0]


@pytest.mark.parametrize("gamma", [1.0, 1.001, 2.0, 100.0, 1000.0])
@pytest.mark.parametrize(("function", "mass"), [(POSITRON, ME), (PHOTON, 0.0)])
def test_number_and_first_two_energy_moments(
    function: Spectrum, mass: float, gamma: float
) -> None:
    if mass:
        mean = pair_average(lambda q: MPI / 4 * (1 + (q / MPI) ** 2))
        second = pair_average(electron_second_moment)
    else:
        mean = pair_average(lambda q: MPI / 2 * (1 - (q / MPI) ** 2))
        second = pair_average(lambda q: (MPI / 2 * (1 - (q / MPI) ** 2)) ** 2)
    expected = [
        BR,
        gamma * mean,
        gamma**2 * second + (gamma**2 - 1) / 3 * (second - mass**2 * BR),
    ]
    actual = [measured_moment(function, gamma * MPI, mass, n) for n in range(3)]
    # 1 ppm includes the finite 256-node boost rule; physical input uncertainties
    # are percent-level. Rest moments are held more tightly to the q-integral.
    np.testing.assert_allclose(actual, expected, rtol=1e-8 if gamma == 1 else 1e-6)


def test_pinned_moments_and_charge_energy_closure() -> None:
    mean_e = pair_average(lambda q: MPI / 4 * (1 + (q / MPI) ** 2))
    mean_g = pair_average(lambda q: MPI / 2 * (1 - (q / MPI) ** 2))
    # Independent finite-mass q quadrature at the measured branching and slope.
    np.testing.assert_allclose([mean_e, mean_g], [0.409230203, 0.766167205], rtol=5e-8)
    assert 2 * mean_e + mean_g == pytest.approx(BR * MPI, rel=2e-12)


def deposited_pair_energy(gamma: float, order: int) -> float:
    """Integrate original pair mass/angle and an isotropic boost orientation."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    u = (nodes + 1) / 2
    q = 2 * ME + (MPI - 2 * ME) * u**2
    q_weights = weights * (MPI - 2 * ME) * u
    pair_weights = q_weights * np.array([pair_density(value) for value in q])
    pair_weights *= BR / pair_weights.sum()
    c = nodes[:, None]
    z = nodes[None, :]
    gamma_beta = np.sqrt(gamma**2 - 1)
    result = 0.0
    for mass, weight in zip(q, pair_weights, strict=True):
        x = (mass / MPI) ** 2
        finite_mass = (2 * ME / mass) ** 2
        angular = 1 + c**2 + finite_mass * (1 - c**2)
        angular /= 2 * (1 + finite_mass) + 2 / 3 * (1 - finite_mass)
        rest_e = MPI / 4 * ((1 + x) + (1 - x) * np.sqrt(1 - finite_mass) * c)
        rest_p = np.sqrt((rest_e - ME) * (rest_e + ME))
        lab_e = gamma * rest_e + gamma_beta * rest_p * z
        deposited = 2 * lab_e * f_eff_ep(np.maximum(lab_e - ME, f_eff_ep.x[0]))
        # One positron plus its equal electron contribution; the factor 2
        # occurs here once, following TheoryCMB's single-charge convention.
        result += weight * np.sum(
            angular * deposited * weights[:, None] * weights[None, :] / 2
        )
    return float(result)


@pytest.mark.parametrize("gamma", [1.0, 10.0])
def test_cmb_weighted_energy_from_joint_distribution(gamma: float) -> None:
    reference = deposited_pair_energy(gamma, 128)
    converged = deposited_pair_energy(gamma, 192)
    actual = quad(
        lambda z: 2
        * np.exp(2 * z)
        * POSITRON(np.exp(z), gamma * MPI)
        * f_eff_ep(max(np.exp(z) - ME, f_eff_ep.x[0])),
        np.log(ME),
        np.log(gamma * MPI),
        epsabs=1e-9,
        epsrel=2e-7,
        limit=200,
    )[0]
    # The independent tensor rule crosses piecewise-linear deposition knots;
    # its convergence sets 30 ppm, far below the measured input uncertainty.
    assert reference == pytest.approx(converged, rel=3e-5)
    assert actual == pytest.approx(converged, rel=3e-5)


@pytest.mark.parametrize("energy", [0.52, 1.0, 10.0, 30.0, 60.0, 67.4])
def test_rest_positron_shape_from_pair_angle(energy: float) -> None:
    # Recoil-system kinematics gives the invariant-pair bounds independently
    # of the production quadratic in x. Integrate the original joint density.
    recoil2 = MPI**2 + ME**2 - 2 * MPI * energy
    ep = (MPI * energy - ME**2) / np.sqrt(recoil2)
    pp = MPI * np.sqrt((energy - ME) * (energy + ME)) / np.sqrt(recoil2)
    em = (recoil2 + ME**2) / (2 * np.sqrt(recoil2))
    pm = (recoil2 - ME**2) / (2 * np.sqrt(recoil2))
    qlo = np.sqrt(2 * ME**2 + 2 * (ep * em - pp * pm))
    qhi = np.sqrt(2 * ME**2 + 2 * (ep * em + pp * pm))

    def integrand(q: float) -> float:
        x = (q / MPI) ** 2
        beta = np.sqrt(1 - (2 * ME / q) ** 2)
        center = MPI / 4 * (1 + x)
        half = MPI / 4 * (1 - x) * beta
        c = (energy - center) / half
        mass_term = (2 * ME / q) ** 2
        angular_norm = 2 * (1 + mass_term) + 2 / 3 * (1 - mass_term)
        angular = 1 + c**2 + mass_term * (1 - c**2)
        return pair_density(q) * angular / (angular_norm * half)

    norm = quad(pair_density, 2 * ME, MPI, epsabs=1e-11, epsrel=1e-11)[0]
    reference = BR / norm * quad(integrand, qlo, qhi, epsabs=1e-12)[0]
    # The smooth logarithmic rest marginal agrees with the independent q rule.
    assert POSITRON(energy, MPI) == pytest.approx(reference, rel=2e-9)


@pytest.mark.parametrize(("function", "mass"), [(POSITRON, ME), (PHOTON, 0.0)])
@pytest.mark.parametrize("gamma", [2.0, 100.0])
def test_boost_matches_existing_hazma_convention(
    function: Spectrum, mass: float, gamma: float
) -> None:
    boosted = make_boost_function(lambda e: function(e, MPI), mass)
    energies = np.array([0.6, 3.0, 25.0, 0.4 * gamma * MPI])
    beta = np.sqrt(1 - gamma**-2)
    rest_max = MPI / 2 if mass else MPI * (1 - RHO) / 2
    expected = boosted(
        energies,
        beta,
        epsabs=1e-11,
        epsrel=1e-9,
        points=[mass, rest_max],
    )
    # A separate adaptive integration checks the 256-node boost rule.
    np.testing.assert_allclose(function(energies, gamma * MPI), expected, rtol=2e-6)


@pytest.mark.parametrize(("function", "mass"), [(POSITRON, ME), (PHOTON, 0.0)])
def test_shapes_support_and_nextafter_rest(function: Spectrum, mass: float) -> None:
    energies = np.array([[mass, np.nextafter(mass, np.inf), 1.0], [20.0, 60.0, MPI]])
    rest = function(energies, MPI)
    assert rest.shape == energies.shape
    assert np.all(np.isfinite(rest))
    assert np.all(rest >= 0)
    assert isinstance(function(20.0, MPI), float)
    np.testing.assert_array_equal(
        rest, np.array([[function(float(e), MPI) for e in row] for row in energies])
    )
    # A one-ulp increase of parent energy must retain the smooth rest limit.
    np.testing.assert_allclose(
        function(energies, np.nextafter(MPI, np.inf)), rest, rtol=2e-7, atol=1e-16
    )
    np.testing.assert_array_equal(function(energies, np.nextafter(MPI, 0)), 0)
    endpoint = MPI / 2 if mass else MPI * (1 - RHO) / 2
    assert function(endpoint, MPI) == 0
    assert function(np.nextafter(endpoint, np.inf), MPI) == 0
    assert np.isfinite(function(np.nextafter(endpoint, 0), MPI))
    assert function(-1.0, MPI) == 0
    assert function(np.array([]), MPI).shape == (0,)


@pytest.mark.parametrize(("function", "mass"), [(POSITRON, ME), (PHOTON, 0.0)])
def test_high_boost_support_and_array_chunks(function: Spectrum, mass: float) -> None:
    energy = 1000 * MPI
    gamma = energy / MPI
    gamma_beta = np.sqrt((energy - MPI) / MPI) * np.sqrt((energy + MPI) / MPI)
    rest_max = MPI / 2 if mass else MPI * (1 - RHO) / 2
    endpoint = gamma * rest_max + gamma_beta * np.sqrt(rest_max**2 - mass**2)
    boundary = np.array(
        [
            mass,
            np.nextafter(mass, np.inf),
            np.nextafter(endpoint, 0),
            endpoint,
            np.nextafter(endpoint, np.inf),
        ]
    )
    values = function(boundary, energy)
    assert np.all(np.isfinite(values))
    assert np.all(values >= 0)
    # Outside the maximum daughter energy, inverse-boost support is empty.
    assert values[-1] == 0
    grid = np.geomspace(max(mass, 1e-3), endpoint * 1.01, 271)
    array_values = function(grid, energy)
    # Batched and scalar dot products can differ by a few rounding ulps.
    np.testing.assert_allclose(
        array_values, np.array([function(float(e), energy) for e in grid]), rtol=1e-14
    )


@pytest.mark.parametrize("function", [POSITRON, PHOTON])
def test_nonfinite_inputs(function: Spectrum) -> None:
    with pytest.raises(ValueError, match="finite"):
        function(np.nan, MPI)
    with pytest.raises(ValueError, match="finite"):
        function(10.0, np.inf)

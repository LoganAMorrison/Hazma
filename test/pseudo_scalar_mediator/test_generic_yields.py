"""Independent conditional hadronic-yield counts, Michel folds and Dalitz Jacobian."""

from dataclasses import dataclass

import numpy as np
import pytest
from scipy.integrate import quad

from hazma import parameters, pseudo_scalar_mediator, spectra
from hazma._core import axial_vector_mediator as core
from hazma.pseudo_scalar_mediator import _generic_yields as yields
from hazma.pseudo_scalar_mediator import _radiative
from hazma.pseudo_scalar_mediator._flavor_three_pion import FlavorThreePionCuts
from hazma.pseudo_scalar_mediator._three_pion import CHARGED, NEUTRAL, PionMarginal

ME = parameters.electron_mass
MMU = parameters.muon_mass
MPI = parameters.charged_pion_mass
M0 = parameters.neutral_pion_mass
BR_MU = 0.9998770
BR_E = 0.0001230
BR_DALITZ = 0.01174
BR_GG = 0.98823
RESPONSE = np.array([0.7 + 0.3j, -0.05 + 0.2j, 0.6 - 0.4j, -0.2 + 0.1j])
PRODUCTS = ("photon", "positron", "neutrino")


def muon_angular(e: float, cosine: float, product: str) -> float:
    """Finite-mass polarized V-A Michel density dN/(dE dcos(theta))."""
    r = (ME / MMU) ** 2
    f = 1 - 8 * r + 8 * r**3 - r**4 - 12 * r * r * np.log(r)
    x = 2 * e / MMU
    if product == "positron":
        if not 2 * ME / MMU < x < 1 + r:
            return 0.0
        a = np.sqrt(x * x - 4 * r) * (x * (3 - 2 * x) + r * (3 * x - 4)) / f
        b = (x * x - 4 * r) * (1 + 3 * r - 2 * x) / f
    else:
        if not 0 < x < 1 - r:
            return 0.0
        u = 1 - x
        if product == "e":
            a = b = 6 * x * x * (u - r) ** 2 / (u * f)
        else:
            aa = (u - r) * (u + 2 * r) / (6 * u * u)
            bb = (u - r) ** 2 / (12 * u)
            k = 12 * x * x * (1 - r / u) / f
            a = k * (aa * (1 - x / 2) + bb)
            b = k * (bb - aa * x / 2)
    return 2 / MMU * (a + b * cosine)


def pion_rest_continuum(e: float, product: str) -> float:
    """Independently integrate the polarized muon into the pion rest frame."""
    mass = ME if product == "positron" else 0.0
    if e <= mass:
        return 0.0
    emu = (MPI**2 + MMU**2) / (2 * MPI)
    gamma = emu / MMU
    gb = (MPI**2 - MMU**2) / (2 * MPI * MMU)
    p = np.sqrt((e - mass) * (e + mass))
    end = (MMU**2 + ME**2) / (2 * MMU) if mass else (MMU**2 - ME**2) / (2 * MMU)
    lo, hi = max(mass, gamma * e - gb * p), min(end, gamma * e + gb * p)
    if hi <= lo:
        return 0.0

    def integrand(rest: float) -> float:
        momentum = np.sqrt((rest - mass) * (rest + mass))
        cosine = (e - gamma * rest) / (gb * momentum)
        return muon_angular(rest, cosine, product) / (gb * momentum)

    return BR_MU * quad(integrand, lo, hi, epsabs=1e-12, epsrel=1e-9)[0]


def pion_reference(e: float, gamma: float, product: str) -> float:
    """Independent polarized pion-rest marginal and isotropic lab boost."""
    mass = ME if product == "positron" else 0.0
    if e <= mass:
        return 0.0
    gb = np.sqrt(gamma**2 - 1)
    mu_gamma = (MPI**2 + MMU**2) / (2 * MPI * MMU)
    mu_gb = (MPI**2 - MMU**2) / (2 * MPI * MMU)
    mu_end = (MMU**2 + ME**2) / (2 * MMU) if mass else (MMU**2 - ME**2) / (2 * MMU)
    mu_p = np.sqrt(mu_end**2 - mass**2)
    kink, end = mu_gamma * mu_end - mu_gb * mu_p, mu_gamma * mu_end + mu_gb * mu_p
    if gb == 0:
        return pion_rest_continuum(e, product)
    p = np.sqrt((e - mass) * (e + mass))
    lo, hi = max(mass, gamma * e - gb * p), min(end, gamma * e + gb * p)
    continuum = 0.0
    if hi > lo:
        continuum = quad(
            lambda rest: pion_rest_continuum(rest, product)
            / np.sqrt(rest**2 - mass**2),
            lo,
            hi,
            points=[kink] if lo < kink < hi else None,
            epsabs=1e-11,
            epsrel=1e-8,
        )[0] / (2 * gb)
    if product == "positron":
        line_e = (MPI**2 + ME**2) / (2 * MPI)
        line_p = (MPI**2 - ME**2) / (2 * MPI)
        branch = BR_E
    else:
        fermion_mass = ME if product == "e" else MMU
        line_e = line_p = (MPI**2 - fermion_mass**2) / (2 * MPI)
        branch = BR_E if product == "e" else BR_MU
    line = (
        branch / (2 * gb * line_p)
        if gamma * line_e - gb * line_p < e < gamma * line_e + gb * line_p
        else 0.0
    )
    return continuum + line


@dataclass
class FixedParents:
    """One allowed set of three labeled parents with a common fixed gamma."""

    gamma: float = 1.4
    pion_mass: float = M0

    def marginal_nodes(
        self, q: float, *, channel: str, response: np.ndarray
    ) -> tuple[PionMarginal, ...]:
        labels = (
            (("pi+", 1), ("pi-", -1), ("pi0", 0))
            if channel == CHARGED
            else (("pi0[0]", 0), ("pi0[1]", 0), ("pi0[2]", 0))
        )
        return tuple(
            PionMarginal(
                name, charge, np.array([self.gamma * self.pion_mass]), np.ones(1)
            )
            for name, charge in labels
        )


@pytest.fixture
def provider() -> FlavorThreePionCuts:
    return FlavorThreePionCuts(
        axial=(0.8e-3, -0.3e-3, 0.4e-3), pseudoscalar=(0.002, -0.001, 0.003)
    )


def test_independent_hadronic_michel_and_flavor_reference() -> None:
    provider = FixedParents()
    energies = np.array([1.0, 15.0, 45.0, 90.0])
    positrons = yields.three_pion_spectrum(
        energies,
        3 * M0 * provider.gamma,
        provider=provider,
        response=RESPONSE,
        channel=CHARGED,
        product="positron",
    )
    # Only pi+ supplies the charged positron; pi0 adds one Dalitz positron.
    expected_e = np.array(
        [pion_reference(e, provider.gamma, "positron") for e in energies]
    )
    expected_e += spectra.dnde_positron_neutral_pion(energies, provider.gamma * M0)
    # Independent adaptive two-step Michel integration; finite-mass polarized V-A
    # density agrees with the maintained nested quadrature to sub-ppm.
    np.testing.assert_allclose(positrons, expected_e, rtol=3e-7, atol=1e-12)
    neutrinos = yields.three_pion_spectrum(
        energies,
        3 * M0 * provider.gamma,
        provider=provider,
        response=RESPONSE,
        channel=CHARGED,
        product="neutrino",
    )
    reference = np.array(
        [
            [2 * pion_reference(e, provider.gamma, flavor) for e in energies]
            for flavor in ("e", "mu")
        ]
    )
    np.testing.assert_allclose(neutrinos[:2], reference, rtol=3e-7, atol=1e-12)
    np.testing.assert_array_equal(neutrinos[2], 0)


def test_polarized_single_pion_rest_and_nextafter_continuum() -> None:
    energies = np.array([1.0, 10.0, 30.0, 50.0, 80.0])
    actual = core.charged_pion_yields("positron", energies, False, MPI)[0]
    expected = [pion_rest_continuum(e, "positron") for e in energies]
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=1e-14)
    np.testing.assert_allclose(
        core.charged_pion_yields(
            "positron", energies, False, np.nextafter(MPI, np.inf)
        )[0],
        actual,
        rtol=2e-7,
        atol=1e-14,
    )
    parents = FixedParents(gamma=1.0)
    folded = yields.three_pion_spectrum(
        energies,
        3 * M0,
        provider=parents,
        response=RESPONSE,
        channel=CHARGED,
        product="positron",
    )
    np.testing.assert_allclose(
        folded, actual + spectra.dnde_positron_neutral_pion(energies, M0), rtol=1e-14
    )
    # The polarized rest mean differs from the unpolarized chain by ~4%.
    ee = (MPI**2 + ME**2) / (2 * MPI)
    muon_gamma = (MPI**2 + MMU**2) / (2 * MPI * MMU)
    muon_gb = (MPI**2 - MMU**2) / (2 * MPI * MMU)
    muon_end = (MMU**2 + ME**2) / (2 * MMU)
    kink = muon_gamma * muon_end - muon_gb * np.sqrt(muon_end**2 - ME**2)
    mean = (
        quad(
            lambda e: e
            * float(
                core.charged_pion_yields("positron", np.array([e]), False, MPI)[0, 0]
            ),
            ME,
            ee,
            points=[kink],
            epsabs=1e-9,
            epsrel=1e-10,
        )[0]
        + BR_E * ee
    )
    assert mean == pytest.approx(36.94069258356754, rel=2e-10)


def test_nearest_open_three_pion_conditional_keeps_rest_continuum(
    provider: FlavorThreePionCuts,
) -> None:
    energies = np.array([10.0, 30.0])
    q = np.nextafter(provider.threshold, np.inf)
    actual = yields.three_pion_spectrum(
        energies,
        q,
        provider=provider,
        response=RESPONSE,
        channel=CHARGED,
        product="positron",
    )
    reference = np.array([pion_rest_continuum(e, "positron") for e in energies])
    reference += spectra.dnde_positron_neutral_pion(energies, M0)
    # Common-mass marginal nodes can round exactly to rest here. The physical
    # continuum, including its muon spin, survives that rounding.
    np.testing.assert_allclose(actual, reference, rtol=2e-7)


@pytest.mark.parametrize("gamma", [1.0, 1.4, 10.0])
def test_single_pion_bin_counts_include_resting_prompt_lines(gamma: float) -> None:
    edges = np.array([0.0, 2 * gamma * MPI])
    charged = core.charged_pion_yields("positron", edges, True, gamma * MPI)
    neutrinos = core.charged_pion_yields("neutrino", edges, True, gamma * MPI)
    np.testing.assert_allclose(charged, [[1.0]], rtol=2e-10)
    np.testing.assert_allclose(neutrinos[:, 0], [1.0, 2 * BR_MU, 0.0], rtol=2e-10)
    assert core.charged_pion_yields("positron", np.array([]), False, MPI).shape == (
        1,
        0,
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        core.charged_pion_yields("positron", np.array([1.0, 0.0]), True, MPI)
    with pytest.raises(ValueError, match="at least"):
        core.charged_pion_yields("positron", edges, False, np.nextafter(MPI, 0))


def test_sub_ulp_positron_box_area_and_support() -> None:
    kinetic = np.spacing(MPI) / 4
    assert MPI + kinetic == MPI
    center = (MPI**2 + ME**2) / (2 * MPI)
    momentum = (MPI**2 - ME**2) / (2 * MPI)
    half = momentum * np.sqrt(kinetic * (2 * MPI + kinetic)) / MPI
    points = center + half * np.array([-1.01, -0.99, 0.0, 0.99, 1.01])
    density = core.charged_pion_yields(
        "positron", points, False, kinetic, kinetic=True
    )[0]
    # The polarized continuum vanishes at this endpoint to much better
    # than 1e-12/MeV. Each interior height times the width gives B(pi -> e).
    np.testing.assert_allclose(2 * half * density[1:-1], BR_E, rtol=2e-13)
    np.testing.assert_allclose(density[[0, -1]], 0.0, atol=1e-12)


def test_kinetic_density_matches_resolved_total_energy_and_rejects_bins() -> None:
    points = np.array([10.0, 30.0, 60.0])
    for product in ("neutrino", "positron"):
        expected = core.charged_pion_yields(product, points, False, 2 * MPI)
        actual = core.charged_pion_yields(product, points, False, MPI, kinetic=True)
        # Equivalent resolved boosts differ only in floating-point arithmetic.
        np.testing.assert_allclose(actual, expected, rtol=2e-13)
    with pytest.raises(ValueError, match="density mode"):
        core.charged_pion_yields("positron", points, True, MPI, kinetic=True)
    with pytest.raises(ValueError, match="at least zero"):
        core.charged_pion_yields("positron", points, False, -1.0, kinetic=True)


@pytest.mark.parametrize("points", [np.array([np.nan]), np.array([-1.0])])
def test_single_pion_binding_rejects_invalid_points(points: np.ndarray) -> None:
    with pytest.raises(ValueError, match="finite and nonnegative"):
        core.charged_pion_yields("positron", points, False, MPI)
    with pytest.raises(ValueError, match="product"):
        core.charged_pion_yields("invalid", np.array([1.0]), False, MPI)


@pytest.mark.parametrize("channel", [CHARGED, NEUTRAL])
def test_parent_normalization_fixed_gamma_and_energy(
    provider: FlavorThreePionCuts, channel: str
) -> None:
    q = 500.0
    parents = provider.marginal_nodes(q, channel=channel, response=RESPONSE)
    means = []
    physical_means = []
    for pion in parents:
        assert pion.weights.sum() == pytest.approx(1, rel=5e-14)
        mean = np.dot(pion.weights, pion.energies)
        means.append(mean)
        physical_mass = MPI if pion.charge else M0
        physical_means.append(mean * physical_mass / provider.pion_mass)
    assert sum(means) == pytest.approx(q, rel=5e-14)
    # Fixed-gamma decay mapping is explicit, including the physical-mass
    # energy shift when common-mass charged production pions are replaced.
    assert sum(physical_means) >= q
    values = yields.three_pion_spectrum(
        np.array([1.0, 30.0, 80.0]),
        q,
        provider=provider,
        response=RESPONSE,
        channel=channel,
        product="positron",
    )
    changed = yields.three_pion_spectrum(
        np.array([1.0, 30.0, 80.0]),
        q,
        provider=provider,
        response=RESPONSE * (2 - 3j),
        channel=channel,
        product="positron",
    )
    np.testing.assert_allclose(changed, values, rtol=3e-14)


def test_per_event_charge_counts() -> None:
    parents = FixedParents()
    q = 3 * M0 * parents.gamma

    def value(e: float, product: str) -> np.ndarray:
        return yields.three_pion_spectrum(
            e, q, provider=parents, response=RESPONSE, channel=CHARGED, product=product
        )

    def integrate(product: str, flavor: int | None = None) -> float:
        def f(e: float) -> float:
            result = value(e, product)
            return float(result if flavor is None else result[flavor])

        return quad(
            f,
            ME if product == "positron" else 0,
            q / 2,
            points=[
                (parents.gamma + sign * np.sqrt(parents.gamma**2 - 1))
                * (MPI**2 - mass**2)
                / (2 * MPI)
                for mass in (ME, MMU)
                for sign in (-1, 1)
            ],
            epsabs=1e-8,
            epsrel=1e-6,
            limit=200,
        )[0]

    # One charged positron, two charged-pion neutrino chains, one Dalitz e+.
    assert integrate("positron") == pytest.approx(1 + BR_DALITZ, rel=5e-6)
    assert integrate("neutrino", 0) == pytest.approx(2 * (BR_MU + BR_E), rel=5e-6)
    assert integrate("neutrino", 1) == pytest.approx(4 * BR_MU, rel=5e-6)


def test_three_neutral_counts_and_energy() -> None:
    provider = FixedParents(gamma=1.2)
    q = 3 * M0 * provider.gamma

    def spectrum(e: float, product: str) -> float:
        return yields.three_pion_spectrum(
            e, q, provider=provider, response=RESPONSE, channel=NEUTRAL, product=product
        )

    photon_n = quad(lambda e: spectrum(e, "photon"), 0, q / 2, epsabs=1e-8, limit=200)[
        0
    ]
    positron_n = quad(
        lambda e: spectrum(e, "positron"), ME, q / 2, epsabs=1e-9, limit=200
    )[0]
    assert photon_n == pytest.approx(3 * (2 * BR_GG + BR_DALITZ), rel=2e-6)
    assert positron_n == pytest.approx(3 * BR_DALITZ, rel=2e-6)
    photon_e = quad(
        lambda e: e * spectrum(e, "photon"), 0, q / 2, epsabs=1e-7, limit=200
    )[0]
    positron_e = quad(
        lambda e: e * spectrum(e, "positron"), ME, q / 2, epsabs=1e-8, limit=200
    )[0]
    # gamma gamma and Dalitz deposit all parent energy into photons/e+-.
    assert photon_e + 2 * positron_e == pytest.approx((BR_GG + BR_DALITZ) * q, rel=2e-6)


def form_factor(q: float, t: np.ndarray, z: np.ndarray) -> np.ndarray:
    first, second = np.broadcast_arrays(
        (1 + 0.2 * t / q**2) * (1 + 0.2 * z), (0.3 + 0.4j) * (1 - 0.1 * z)
    )
    return np.stack((first, second), axis=-1)


RADIATIVE_RESPONSE = np.array([0.6 + 0.1j, -0.4 + 0.3j])


def prompt_reference(e: float, q: float) -> float:
    """Analytically integrate (1-z²)|a+bz|² for the complex test amplitude."""
    t = q * q - 2 * q * e
    if t <= 4 * MPI**2 or e <= 0:
        return 0.0
    a = (1 + 0.2 * t / q**2) * RADIATIVE_RESPONSE[0] + (
        0.3 - 0.4j
    ) * RADIATIVE_RESPONSE[1]
    b = (
        0.2 * (1 + 0.2 * t / q**2) * RADIATIVE_RESPONSE[0]
        - 0.1 * (0.3 - 0.4j) * RADIATIVE_RESPONSE[1]
    )
    angular = 4 / 3 * abs(a) ** 2 + 4 / 15 * abs(b) ** 2
    return e**3 * t * (1 - 4 * MPI**2 / t) ** 1.5 * angular


def constant_form_factor(q: float, t: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.ones(np.broadcast_shapes(np.shape(t), np.shape(z)) + (1,))


@pytest.mark.parametrize(
    "q",
    [np.nextafter(2 * MPI, np.inf), 2 * MPI * (1 + 1e-12), 2 * MPI * (1 + 1e-8), 600.0],
)
def test_prompt_near_open_count_and_energy_moments(q: float) -> None:
    span = (q - 2 * MPI) * (q + 2 * MPI)
    endpoint = span / (2 * q)
    relative_span = span / (4 * MPI**2)

    def reference(u: float) -> float:
        # With constant h, angular integration is 4/3. Removing common powers
        # of the invariant span leaves this dimensionless density in u=E/Emax.
        return u**3 * (1 - u) ** 1.5 / np.sqrt(1 + relative_span * (1 - u))

    norm = quad(reference, 0, 1, epsabs=1e-13, epsrel=1e-12)[0]
    expected = [
        quad(lambda u, n=n: u**n * reference(u), 0, 1, epsabs=1e-13, epsrel=1e-12)[0]
        / norm
        for n in range(3)
    ]
    nodes, weights = np.polynomial.legendre.leggauss(96)
    u = (nodes + 1) / 2
    density = endpoint * np.asarray(
        yields.pipi_gamma_prompt(
            endpoint * u, q, form_factor=constant_form_factor, response=np.ones(1)
        )
    )
    assert np.all(np.isfinite(density))
    assert np.all(density > 0)
    actual = [np.dot(weights, density * u**n) / 2 for n in range(3)]
    # The independent 96-node energy rule resolves the (1-u)^(3/2) endpoint
    # to 2 ppb; dimensionless moments retain this precision at one-ulp q gaps.
    np.testing.assert_allclose(actual, expected, rtol=2e-9)
    boundary = np.array([0.0, endpoint, np.nextafter(endpoint, np.inf)])
    np.testing.assert_array_equal(
        yields.pipi_gamma_prompt(
            boundary, q, form_factor=constant_form_factor, response=np.ones(1)
        ),
        0,
    )


def test_prompt_jacobian_complex_projection_and_energy_closure() -> None:
    q = 600.0
    endpoint = (q * q - 4 * MPI**2) / (2 * q)
    norm = quad(
        lambda e: prompt_reference(e, q), 0, endpoint, epsabs=1e-3, epsrel=1e-11
    )[0]
    energies = np.array([1.0, 15.0, 100.0, 210.0])
    actual = yields.pipi_gamma_prompt(
        energies, q, form_factor=form_factor, response=RADIATIVE_RESPONSE
    )
    np.testing.assert_allclose(
        actual, [prompt_reference(e, q) / norm for e in energies], rtol=2e-11
    )
    count = quad(
        lambda e: yields.pipi_gamma_prompt(
            e, q, form_factor=form_factor, response=RADIATIVE_RESPONSE
        ),
        0,
        endpoint,
        epsabs=1e-10,
    )[0]
    assert count == pytest.approx(1, rel=2e-10)
    parents, weights = _radiative.pipi_gamma_events(
        q, form_factor, RADIATIVE_RESPONSE, order=32
    )
    assert weights.sum() == pytest.approx(1, rel=5e-15)
    np.testing.assert_allclose(
        parents["gamma"] + parents["pi+"] + parents["pi-"], q, rtol=5e-15
    )
    mean = quad(lambda e: e * prompt_reference(e, q) / norm, 0, endpoint, epsabs=1e-9)[
        0
    ]
    assert np.sum(weights * parents["gamma"]) == pytest.approx(mean, rel=2e-10)


@pytest.mark.parametrize("product", PRODUCTS)
def test_radiative_secondary_fold_and_no_prompt_double_count(product: str) -> None:
    q = 550.0
    energies = np.array([1.0, 15.0, 60.0])
    parents, weights = _radiative.pipi_gamma_events(
        q, form_factor, RADIATIVE_RESPONSE, order=8
    )
    expected = np.zeros((3, 3) if product == "neutrino" else (3,))
    for label in ("pi+", "pi-"):
        if product == "positron" and label == "pi-":
            continue
        for index in np.ndindex(weights.shape):
            parent = float(parents[label][index])
            if product == "photon":
                value = spectra.dnde_photon_charged_pion(energies, parent)
            else:
                value = core.charged_pion_yields(product, energies, False, parent)
                if product == "positron":
                    value = value[0]
            expected += weights[index] * value
    if product == "photon":
        expected += yields.pipi_gamma_prompt(
            energies, q, form_factor=form_factor, response=RADIATIVE_RESPONSE, order=8
        )
    actual = yields.pipi_gamma_spectrum(
        energies,
        q,
        form_factor=form_factor,
        response=RADIATIVE_RESPONSE,
        product=product,
        order=8,
    )
    np.testing.assert_allclose(actual, expected, rtol=5e-14)


@pytest.mark.parametrize("channel", ["omega gamma", "phi gamma"])
@pytest.mark.parametrize("product", PRODUCTS)
def test_vector_wrappers_and_separate_primary_line(channel: str, product: str) -> None:
    mass = parameters.omega_mass if channel == "omega gamma" else parameters.phi_mass
    q = 1.1 * mass
    line = yields.vector_gamma_line(q, channel=channel)
    assert line == pytest.approx((q * q - mass * mass) / (2 * q), rel=5e-15)
    parent = (q * q + mass * mass) / (2 * q)
    energies = np.array([[1.0, 20.0], [line, 500.0]])
    decay = getattr(spectra, f"dnde_{product}_{channel.split(maxsplit=1)[0]}")
    actual = yields.vector_gamma_spectrum(energies, q, channel=channel, product=product)
    expected = np.asarray(decay(energies.ravel(), parent)).reshape(actual.shape)
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=1e-16)
    scalar = yields.vector_gamma_spectrum(10.0, q, channel=channel, product=product)
    assert np.shape(scalar) == ((3,) if product == "neutrino" else ())


@pytest.mark.parametrize("product", PRODUCTS)
def test_shapes_and_conditioning_guards(
    provider: FlavorThreePionCuts, product: str
) -> None:
    values = np.array([[0.0, 1.0], [30.0, 300.0]])
    actual = yields.three_pion_spectrum(
        values,
        500.0,
        provider=provider,
        response=RESPONSE,
        channel=CHARGED,
        product=product,
    )
    assert np.shape(actual) == ((3, 2, 2) if product == "neutrino" else (2, 2))
    assert np.all(np.isfinite(actual))
    assert np.all(actual[..., -1, -1] == 0)
    with pytest.raises(ValueError, match="threshold"):
        yields.three_pion_spectrum(
            values,
            provider.threshold,
            provider=provider,
            response=RESPONSE,
            channel=CHARGED,
            product=product,
        )
    with pytest.raises(ValueError, match="zero response"):
        yields.three_pion_spectrum(
            values,
            500.0,
            provider=provider,
            response=np.zeros(4),
            channel=CHARGED,
            product=product,
        )
    with pytest.raises(ValueError, match="finite"):
        yields.three_pion_spectrum(
            np.nan,
            500.0,
            provider=provider,
            response=RESPONSE,
            channel=CHARGED,
            product=product,
        )


def test_radiative_and_vector_thresholds() -> None:
    with pytest.raises(ValueError, match="conditional"):
        yields.pipi_gamma_prompt(
            1.0, 2 * MPI, form_factor=form_factor, response=RADIATIVE_RESPONSE
        )
    endpoint = (600**2 - 4 * MPI**2) / 1200
    grid = np.array([0.0, endpoint, np.nextafter(endpoint, np.inf)])
    np.testing.assert_array_equal(
        yields.pipi_gamma_prompt(
            grid, 600.0, form_factor=form_factor, response=RADIATIVE_RESPONSE
        ),
        0,
    )
    with pytest.raises(ValueError, match="zero"):
        yields.pipi_gamma_prompt(
            1.0, 600.0, form_factor=form_factor, response=np.zeros(2)
        )
    with pytest.raises(ValueError, match="exceed"):
        yields.vector_gamma_line(parameters.omega_mass, channel="omega gamma")
    line = yields.vector_gamma_line(
        np.nextafter(parameters.omega_mass, np.inf), channel="omega gamma"
    )
    assert np.isfinite(line) and line > 0


@pytest.mark.parametrize(
    ("channel", "product", "center", "count"),
    [
        ("pi0 pi0 pi0", "photon", M0 / 2, 6 * BR_GG),
        *[
            (channel, product, center, count)
            for channel in ("pi pi pi0", "pi pi g")
            for product, center, count in (
                ("mu", (MPI**2 - MMU**2) / (2 * MPI), 2 * BR_MU),
                ("e", (MPI**2 - ME**2) / (2 * MPI), 2 * BR_E),
            )
        ],
    ],
)
def test_first_open_prompt_boxes(
    channel: str, product: str, center: float, count: float
) -> None:
    model = pseudo_scalar_mediator.PseudoScalarMediator.from_source(
        pseudo_scalar_mediator.PseudoScalarSource.gluonic(
            1.0,
            dm_mass_mev=40,
            mediator_mass_mev=320,
            scale_mev=1e6,
            g_p=0.07,
            theory="hls",
        ),
        anomaly_mass=850.0,
        allow_lo_extrapolation=True,
    )
    threshold = model.annihilation_thresholds()[channel]
    q = np.nextafter(threshold, np.inf)
    # Even assigning all excess to one pion bounds every Doppler shift.
    excess = (q - threshold) / min(MPI, M0)
    span = center * (excess + np.sqrt(excess * (2 + excess)))
    grid = center + np.linspace(-span, span, 161)
    if product == "photon":
        density = model.dnde_photon(grid, q, channel)
    else:
        density = model.dnde_neutrino(grid, q, channel)[int(product == "mu")]
    assert np.all(np.isfinite(density))
    assert density[grid.size // 2] > count / (2 * span)
    # Only smooth continuum (<1/MeV) can reach the edges. The tolerance
    # covers sampling the discontinuous boxes and this tiny continuum area.
    assert np.max(density[[0, -1]]) < 1
    assert np.trapezoid(density, grid) == pytest.approx(count, rel=4e-3)
    if product == "e":
        # The two-body e+ and electron neutrino have identical rest momenta
        # and hence identical box widths at every boost. Only one charge
        # contributes e+, so its central height must carry half the weight
        # of the normalized neutrino profile. The continuum here is negligible.
        positron = (MPI**2 + ME**2) / (2 * MPI)
        heights = model.dnde_positron(
            np.array([positron, positron + 2 * span]), q, channel
        )
        assert heights[0] == pytest.approx(density[grid.size // 2] / 2, rel=1e-6)
        assert heights[1] == 0

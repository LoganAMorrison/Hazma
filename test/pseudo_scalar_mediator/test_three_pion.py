"""Independent Dalitz integrals, field-coordinate identities and decay folds.

All energies use MeV. The stored values integrate the SU(2) O(p²) sigma
vertices over both Dalitz invariants using adaptive quadrature, independently
of the production kinetic-energy quadrature. They include the neutral 1/3!.
"""

from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad

from hazma.parameters import charged_pion_mass
from hazma.phase_space import ThreeBody
from hazma.pseudo_scalar_mediator._three_pion import CHARGED, NEUTRAL, ThreePionCuts
from hazma.spectra import dnde_photon_charged_pion

MASS = 134.9768
F = 92.2
EPSILON = 0.01
CHANNELS = (CHARGED, NEUTRAL)

# Q, I_charged, I_neutral, <E0>, <E+>, <E0²>, <E+²>, <E0²>_neutral.
PINS = [
    (
        3 * MASS + 0.01,
        1.259595999783321e-6,
        1.889393998522762e-6,
        134.9801332510175,
        134.98013337449112,
        18219.63637524023,
        18219.636408573173,
        18219.636397462185,
    ),
    (
        420.0,
        3.2547978198310727,
        4.876031561002499,
        139.8231530927528,
        140.0884234536228,
        19556.69413127891,
        19630.95005972905,
        19606.19547401769,
    ),
    (
        450.0,
        37.39488105744086,
        55.56253802117233,
        148.57972205919128,
        150.71013897040436,
        22128.59092791253,
        22766.4099213596,
        22553.633845018525,
    ),
    (
        500.0,
        246.7029664035544,
        358.30327087036943,
        161.32640628516162,
        169.33679685742044,
        26240.703087048398,
        28891.635997664805,
        28005.53290734569,
    ),
    (
        600.0,
        2090.3608447669694,
        2878.773154432731,
        183.19274225768274,
        208.40362887115805,
        34330.22014803869,
        44211.5920806523,
        40891.93590096651,
    ),
]


@pytest.fixture
def card() -> ThreePionCuts:
    return ThreePionCuts(scale=F / EPSILON, pion_mass=MASS, decay_constant=F)


@pytest.mark.parametrize("pin", PINS)
def test_pinned_cuts_and_moments(card: ThreePionCuts, pin: tuple[float, ...]) -> None:
    q, charged, neutral, mean0, meanp, square0, squarep, square_n = pin
    integrals = card.integrated_vertices(q)
    # Adaptive Dalitz and kinetic quadratures differ by <2e-11 at the
    # closest threshold pin; 2e-10 admits platform rounding without a zero floor.
    np.testing.assert_allclose(
        [integrals[c] for c in CHANNELS], [charged, neutral], rtol=2e-10, atol=0
    )
    for channel in CHANNELS:
        nodes = card.marginal_nodes(q, channel=channel)
        assert [node.charge for node in nodes] == (
            [1, -1, 0] if channel == CHARGED else [0, 0, 0]
        )
        means = [np.dot(node.weights, node.energies) for node in nodes]
        squares = [np.dot(node.weights, node.energies**2) for node in nodes]
        for node in nodes:
            assert np.all(node.weights > 0)
            np.testing.assert_allclose(node.weights.sum(), 1, rtol=2e-13)
        # These low-order moments are integrated spectrally to roundoff;
        # the looser independent pins include the adaptive endpoint error.
        np.testing.assert_allclose(sum(means), q, rtol=2e-13)
        np.testing.assert_allclose(
            means,
            [meanp, meanp, mean0] if channel == CHARGED else [q / 3] * 3,
            rtol=2e-11,
        )
        np.testing.assert_allclose(
            squares,
            [squarep, squarep, square0] if channel == CHARGED else [square_n] * 3,
            rtol=2e-11,
        )


@pytest.mark.parametrize("q", [3 * MASS + 0.01, 450.0, 600.0])
@pytest.mark.parametrize("channel", CHANNELS)
def test_independent_two_dimensional_quadrature(
    card: ThreePionCuts, q: float, channel: str
) -> None:
    # ThreeBody integrates two scaled energies adaptively rather than
    # smoothing a single kinetic-energy interval. Its first particle is pi0.
    def matrix_element(x: float, _y: float) -> float:
        return ((x - MASS**2) / F**2) ** 2 if channel == CHARGED else (q / F) ** 4 / 6

    phase_space = ThreeBody(q, (MASS,) * 3, msqrd=matrix_element, msqrd_signature="st")
    independent = phase_space.integrate(method="quad", epsabs=1e-15, epsrel=2e-10)[0]
    # Near-threshold scaled bounds amplify cancellation in the independent
    # general-purpose integrator; 3e-8 remains sensitive to symmetry errors.
    np.testing.assert_allclose(
        card.integrated_vertices(q)[channel], independent, rtol=3e-8, atol=0
    )


@pytest.mark.parametrize("channel", CHANNELS)
def test_gram_optical_identity_and_basis_covariance(
    card: ThreePionCuts, channel: str
) -> None:
    q = np.array([[450.0, 500.0], [550.0, 600.0]])
    cut = card.cut_matrices(q)[channel]
    assert cut.shape == (2, 2, 2, 2)
    assert np.all(cut[..., 0, 1] < 0)
    psd_roundoff = 1e-14
    assert np.all(np.linalg.eigvalsh(cut) >= -psd_roundoff)
    np.testing.assert_allclose(
        cut[..., 0, 0] * cut[..., 1, 1], cut[..., 0, 1] ** 2, rtol=5e-15
    )
    eps = card.epsilon
    z = np.array([[1 + eps**2, -eps], [-eps, 1]])
    source = np.array([0.07, 0.0])
    kernel = q[..., None, None] ** 2 * z - np.diag([350.0**2, MASS**2]) + 1j * cut
    response = np.linalg.solve(
        kernel, np.broadcast_to(source, q.shape + (2,))[..., None]
    )[..., 0]
    absorptive = np.einsum("...i,...ij,...j->...", response.conj(), cut, response).real
    # Complex linear algebra roundoff only; both sides use the entire cut.
    np.testing.assert_allclose(-(response @ source).imag, absorptive, rtol=5e-13)
    shear = np.array([[1.0, 0.0], [eps, 1.0]])
    transformed = shear.T @ kernel @ shear
    new_response = np.linalg.solve(
        transformed, np.broadcast_to(shear.T @ source, q.shape + (2,))[..., None]
    )[..., 0]
    np.testing.assert_allclose(
        np.einsum("ij,...j->...i", shear, new_response),
        response,
        rtol=5e-13,
        atol=1e-20,
    )
    np.testing.assert_allclose(
        shear.T @ cut @ shear,
        np.asarray(card.integrated_vertices(q)[channel])[..., None, None]
        * np.diag([0, 0.5]),
        rtol=5e-13,
        atol=2e-15,
    )


@pytest.mark.parametrize("channel", CHANNELS)
@pytest.mark.parametrize("mass", [0.0, MASS])
def test_bare_vertices_ward_and_field_coordinates(
    card: ThreePionCuts, channel: str, mass: float
) -> None:
    model = replace(card, pion_mass=mass)
    q = 500.0
    s, m2, eps = q**2, mass**2, model.epsilon
    x = 4 * m2 + np.array([0.1, 0.4, 0.9]) * ((q - mass) ** 2 - 4 * m2)
    vertex = (x - m2) / F**2 if channel == CHARGED else np.full_like(x, s / F**2)
    bare = model.bare_amplitude(q, x, channel=channel)
    np.testing.assert_allclose(bare, vertex[:, None] * [-eps, 1.0], rtol=2e-15)
    kernel = s * np.array([[1 + eps**2, -eps], [-eps, 1.0]]) - np.diag([350.0**2, m2])
    production = np.linalg.solve(kernel, bare.T)[0]
    ward = eps * m2 * vertex / np.linalg.det(kernel)
    # The derivative Ward identity cancels the direct and pion-exchange
    # terms. The absolute tolerance only covers zero chiral-limit values.
    np.testing.assert_allclose(production, ward, rtol=2e-12, atol=1e-20)
    if channel == CHARGED:
        exponential = np.column_stack(
            (eps * (s + 3 * m2 - 3 * x) / (3 * F**2), (3 * x - s - 2 * m2) / (3 * F**2))
        )
    else:
        exponential = np.column_stack((np.zeros_like(x), np.full_like(x, m2 / F**2)))
    np.testing.assert_allclose(
        np.linalg.solve(kernel, exponential.T)[0], production, rtol=2e-12, atol=1e-20
    )


def test_massless_bare_integral_and_signed_source(card: ThreePionCuts) -> None:
    q = np.array([420.0, 500.0, 600.0])
    zero_mass = replace(card, pion_mass=0)
    # The analytic massless Dalitz triangle gives equal bare integrals;
    # equality requires the neutral factor 1/6. The physical source vanishes.
    expected = q**6 / (1536 * np.pi**3 * F**4)
    for channel in CHANNELS:
        np.testing.assert_allclose(
            zero_mass.integrated_vertices(q)[channel], expected, rtol=3e-14
        )
        reversed_cut = replace(card, isovector=-1).cut_matrices(q)[channel]
        zero_cut = replace(card, isovector=0).cut_matrices(q)[channel]
        original = card.cut_matrices(q)[channel]
        np.testing.assert_array_equal(reversed_cut[..., 0, 1], -original[..., 0, 1])
        np.testing.assert_array_equal(zero_cut[..., 0, :], 0)
        np.testing.assert_array_equal(zero_cut[..., 1, 1], original[..., 1, 1])


@pytest.mark.parametrize("channel", CHANNELS)
def test_marginal_normalization_endpoints_and_scalar_shape(
    card: ThreePionCuts, channel: str
) -> None:
    q = 600.0
    high = (q**2 - 3 * MASS**2) / (2 * q)
    for node in card.marginal_nodes(q, channel=channel):

        def density(energy: float, label: str = node.label) -> float:
            return card.marginal(q, energy, channel=channel, label=label)

        # Independent adaptive integral of the pointwise marginal; no
        # normalization of a quadrature's weights can make this pass by fiat.
        np.testing.assert_allclose(
            quad(density, MASS, high, epsabs=1e-11, epsrel=1e-11)[0], 1, rtol=1e-11
        )
        points = np.array([[MASS - 1, MASS], [high, high + 1]])
        result = card.marginal(q, points, channel=channel, label=node.label)
        assert result.shape == points.shape
        np.testing.assert_allclose(result, 0, atol=2e-10)
        assert isinstance(density((MASS + high) / 2), float)
        assert (
            density((MASS + high) / 2)
            == card.marginal(q, [(MASS + high) / 2], channel=channel, label=node.label)[
                0
            ]
        )


def test_threshold_and_adjacent_open_energy(card: ThreePionCuts) -> None:
    energies = [0.0, card.threshold - 1, card.threshold]
    for channel in CHANNELS:
        np.testing.assert_array_equal(card.cut_matrices(energies)[channel], 0)
        np.testing.assert_array_equal(
            card.bare_amplitude(energies, 0, channel=channel), 0
        )
        with pytest.raises(ValueError, match="above threshold"):
            card.marginal_nodes(card.threshold, channel=channel)
        with pytest.raises(ValueError, match="above threshold"):
            card.marginal(
                card.threshold,
                MASS,
                channel=channel,
                label="pi0" if channel == CHARGED else "pi0[0]",
            )
        adjacent = np.nextafter(card.threshold, np.inf)
        assert card.integrated_vertices(adjacent)[channel] > 0
        for node in card.marginal_nodes(adjacent, channel=channel):
            assert np.all(np.isfinite(node.weights))
            np.testing.assert_allclose(node.weights.sum(), 1, rtol=5e-14)


@pytest.mark.parametrize("channel", CHANNELS)
def test_scalar_array_parity_and_stable_shapes(
    card: ThreePionCuts, channel: str
) -> None:
    energy = np.array([[450.0, 500.0], [550.0, 600.0]])
    vectorized = card.cut_matrices(energy)[channel]
    for index in np.ndindex(energy.shape):
        np.testing.assert_array_equal(
            vectorized[index], card.cut_matrices(float(energy[index]))[channel]
        )
    points = np.array([[10.0, 30.0], [60.0, 120.0]])
    for product in ("photon", "positron", "electron_positron", "neutrino"):
        values = card.stable_yield(450.0, points, channel=channel, product=product)
        assert values.shape == (
            (3, *points.shape) if product == "neutrino" else points.shape
        )
        assert np.all(np.isfinite(values)) and np.all(values >= 0)
        scalar = card.stable_yield(450.0, 30.0, channel=channel, product=product)
        np.testing.assert_array_equal(
            scalar, values[:, 0, 1] if product == "neutrino" else values[0, 1]
        )
        np.testing.assert_array_equal(
            card.stable_yield(card.threshold, points, channel=channel, product=product),
            0,
        )
    positron = card.stable_yield(450.0, points, channel=channel, product="positron")
    total = card.stable_yield(
        450.0, points, channel=channel, product="electron_positron"
    )
    np.testing.assert_array_equal(total, 2 * positron)
    if channel == NEUTRAL:
        # Dalitz is excluded; neutral pions have photons only in this fold.
        np.testing.assert_array_equal(total, 0)
        np.testing.assert_array_equal(
            card.stable_yield(450.0, points, channel=channel, product="neutrino"), 0
        )


@pytest.mark.parametrize("q", [3 * MASS + 0.01, 450.0, 600.0])
def test_neutral_photon_fold_against_independent_marginal(
    card: ThreePionCuts, q: float
) -> None:
    # Fold isotropic pi0->gamma gamma analytically over its parent angle
    # and adaptively over its parent energy, with three labeled pions.
    max_parent = (q**2 - 3 * MASS**2) / (2 * q)
    for daughter in [MASS / 2, 50.0, 70.0, 100.0]:
        # A boosted two-body photon can reach E iff E_pi >= E + m²/(4E).
        parent_min = max(MASS, daughter + MASS**2 / (4 * daughter))

        def integrand(parent: float) -> float:
            density = card.marginal(q, parent, channel=NEUTRAL, label="pi0[0]")
            return density * 2 * 0.98823 / np.sqrt((parent - MASS) * (parent + MASS))

        expected = (
            3 * quad(integrand, parent_min, max_parent, epsabs=1e-11, epsrel=1e-10)[0]
            if parent_min < max_parent
            else 0.0
        )
        # The reused fold is adaptive at 1e-8, with independent endpoint splits.
        np.testing.assert_allclose(
            card.stable_yield(q, daughter, channel=NEUTRAL, product="photon"),
            expected,
            rtol=3e-7,
            atol=1e-12,
        )


def test_charged_photons_have_the_rest_limit_at_adjacent_threshold(
    card: ThreePionCuts,
) -> None:
    q = np.nextafter(card.threshold, np.inf)
    photon = 10.0
    expected = 2 * dnde_photon_charged_pion(photon, charged_pion_mass)
    # At this opening all production Lorentz factors tend to one. The
    # neutral pion's photons are near m_pi0/2, so only the two charged
    # pions contribute at 10 MeV. The adaptive decay fold requests 1e-8;
    # 3e-7 allows its numerical rest limit without accepting lost pions.
    np.testing.assert_allclose(
        card.stable_yield(q, photon, channel=CHARGED, product="photon"),
        expected,
        rtol=3e-7,
        atol=0,
    )


def test_charged_photon_fold_against_labeled_marginals(card: ThreePionCuts) -> None:
    q, photon = 450.0, 10.0
    max_parent = (q**2 - 3 * card.pion_mass**2) / (2 * q)
    neutral_min = (max_parent - np.sqrt(max_parent**2 - card.pion_mass**2)) / 2
    assert photon < neutral_min
    expected = 0.0
    for node in card.marginal_nodes(q, channel=CHARGED):
        if node.charge != 0:
            decay = [
                dnde_photon_charged_pion(
                    photon, energy * charged_pion_mass / card.pion_mass
                )
                for energy in node.energies
            ]
            expected += np.dot(node.weights, decay)
    # A direct quadrature of each labeled charged marginal is independent
    # of the adaptive parent fold and its analytic marginal primitives.
    np.testing.assert_allclose(
        card.stable_yield(q, photon, channel=CHARGED, product="photon"),
        expected,
        rtol=3e-7,
        atol=0,
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"scale": 0},
        {"scale": -1},
        {"pion_mass": -1},
        {"decay_constant": 0},
        {"isovector": np.nan},
        {"scale": [100.0]},
    ],
)
def test_invalid_parameters(overrides: dict[str, object]) -> None:
    arguments = {"scale": 1000.0, **overrides}
    with pytest.raises(ValueError):
        ThreePionCuts(**arguments)


@pytest.mark.parametrize("q", [-1.0, 600.01, np.inf, np.nan, 450 + 1j])
def test_energy_support(card: ThreePionCuts, q: float) -> None:
    with pytest.raises(ValueError):
        card.cut_matrices(q)


def test_invalid_conditional_and_fold_inputs(card: ThreePionCuts) -> None:
    with pytest.raises(ValueError, match="channel"):
        card.marginal_nodes(450.0, channel="eta pi pi")
    with pytest.raises(ValueError, match="label"):
        card.marginal(450.0, 150.0, channel=CHARGED, label="pi0[0]")
    with pytest.raises(ValueError, match="scalar"):
        card.marginal_nodes([450.0], channel=CHARGED)
    with pytest.raises(ValueError, match="physical"):
        card.bare_amplitude(450.0, 0.0, channel=CHARGED)
    with pytest.raises(ValueError, match="real"):
        card.bare_amplitude(450.0, np.nan, channel=CHARGED)
    for product, energy in [
        ("electron", 20.0),
        ("photon", 0.0),
        ("positron", 0.1),
        ("neutrino", -1.0),
        ("photon", np.inf),
    ]:
        with pytest.raises(ValueError):
            card.stable_yield(450.0, energy, channel=CHARGED, product=product)
    with pytest.raises(ValueError, match="positive pion_mass"):
        replace(card, pion_mass=0).stable_yield(
            450.0, 20.0, channel=NEUTRAL, product="photon"
        )

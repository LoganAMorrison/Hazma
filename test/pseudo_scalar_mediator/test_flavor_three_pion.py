"""Independent action expansion, invariant integration and coherent marginals."""

import json
from collections.abc import Sequence
from dataclasses import replace
from itertools import permutations
from math import factorial
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad

from hazma.phase_space import ThreeBody
from hazma.pseudo_scalar_mediator._flavor_three_pion import FlavorThreePionCuts
from hazma.pseudo_scalar_mediator._three_pion import CHARGED, NEUTRAL, ThreePionCuts

MASS = 134.9768
F = 92.2
B0 = MASS**2 / 6
MASSES = (2.0, 4.0, 90.0)
AXIAL = (0.8e-3, -0.3e-3, 0.4e-3)
DENSITY = (0.002, -0.001, 0.003)
RESPONSE = np.array([0.7 + 0.3j, -0.05 + 0.2j, 0.6 - 0.4j, -0.2 + 0.1j])
CHANNELS = (CHARGED, NEUTRAL)
DEFAULT_MAX_ENERGY = 600.0
EXTRAPOLATED_MAX_ENERGY = 1100.0
# Independent 60-digit invariant integration with decimal input parameters.
# q, I_charged, E0, Echarged, E0², Echarged², I_neutral, Eneutral².
PINS = [
    (
        404.9404,
        1.1768402733952655e-9,
        134.980132802494,
        134.980133598753,
        18219.63625415666,
        18219.63646911495,
        1.7652603600924911e-9,
        18219.63639746219,
    ),
    (
        450.0,
        0.03801957420894018,
        143.04992328072183,
        153.47503835963908,
        20492.84459168661,
        23594.89603640812,
        0.03403946204543927,
        22553.63384501852,
    ),
    (
        500.0,
        0.4359737626700031,
        153.6594450805662,
        173.1702774597169,
        23866.94105674109,
        30165.3947380617,
        0.14401954116555416,
        28005.53290734567,
    ),
    (
        600.0,
        7.800298786651608,
        182.96184231442603,
        208.519078842787,
        35015.71620409193,
        44281.23770016707,
        0.5580242983873876,
        40891.93590096651,
    ),
]
T3 = np.diag([0.5, -0.5, 0])
T8 = np.diag([1, 1, -2]) / np.sqrt(12)
T0 = np.eye(3) / np.sqrt(6)
TP = np.array([[0, 1, 0], [0, 0, 0], [0, 0, 0]]) / np.sqrt(2)
TM = TP.T


@pytest.fixture
def card() -> FlavorThreePionCuts:
    return FlavorThreePionCuts(
        axial=AXIAL,
        pseudoscalar=DENSITY,
        condensate=B0,
        decay_constant=F,
        pion_mass=MASS,
        light_masses=MASSES,
    )


def _product(matrices: Sequence[np.ndarray]) -> np.ndarray:
    result = np.eye(3, dtype=complex)
    for matrix in matrices:
        result = result @ matrix
    return result


def _action_vertex(
    q: float, x: float, y: float, channel: str, model: FlavorThreePionCuts
) -> np.ndarray:
    """Differentiate the matrix action by all field orderings, no reduced vertices."""
    s, m2 = q**2, model.pion_mass**2
    f, b0 = model.decay_constant, model.condensate
    z = s + 3 * m2 - x - y
    dots = np.array(
        [
            [s, -(s + m2 - x) / 2, -(s + m2 - y) / 2, -(s + m2 - z) / 2],
            [-(s + m2 - x) / 2, m2, (z - 2 * m2) / 2, (y - 2 * m2) / 2],
            [-(s + m2 - y) / 2, (z - 2 * m2) / 2, m2, (x - 2 * m2) / 2],
            [-(s + m2 - z) / 2, (y - 2 * m2) / 2, (x - 2 * m2) / 2, m2],
        ]
    )
    neutral = sum(
        v * t for v, t in zip(model.neutral_pion_vector, (T3, T8, T0), strict=True)
    )
    final = (neutral, TP, TM) if channel == CHARGED else (neutral,) * 3
    a, p, mass = (
        np.diag(model.axial),
        np.diag(model.pseudoscalar),
        np.diag(model.light_masses),
    )
    source = 0j
    # L_A is the term linear in da in f² Tr(DU DUdagger)/4.
    # Expand both exponentials to cubic order before assigning momenta.
    for indices in permutations(range(3)):
        fields = [final[index] for index in indices]
        source += 4 * b0 / (3 * f) * np.trace(p @ _product(fields))
        for n in range(3):
            k = 3 - n
            left, right = _product(fields[:n]), _product(fields[n:])
            c1 = (-2j / f) ** n * (2j / f) ** k / (factorial(n) * factorial(k))
            c2 = (-2j / f) ** k * (2j / f) ** n / (factorial(n) * factorial(k))
            for j in range(n, 3):
                source += (
                    1j
                    * f**2
                    / 4
                    * (-dots[0, 1 + indices[j]])
                    * (
                        c1 * np.trace((a @ left + left @ a) @ right)
                        - c2 * np.trace(right @ (a @ left + left @ a))
                    )
                )
    result = [source]
    for initial in (T3, T8, T0):
        fields = (initial, *final)
        vertex = 0j
        for i, j, k, ell in permutations(range(4)):
            vertex += (
                2
                * b0
                / (3 * f**2)
                * np.trace(mass @ fields[i] @ fields[j] @ fields[k] @ fields[ell])
            )
            first = fields[i] @ fields[j] - fields[j] @ fields[i]
            second = fields[k] @ fields[ell] - fields[ell] @ fields[k]
            vertex -= dots[j, ell] * np.trace(first @ second) / (3 * f**2)
        result.append(vertex)
    return np.real_if_close(result)


@pytest.mark.parametrize("channel", CHANNELS)
def test_independent_matrix_action_expansion(
    card: FlavorThreePionCuts, channel: str
) -> None:
    q = 500.0
    for x in (4.2 * MASS**2, 90000.0, (q - MASS) ** 2 * 0.99):
        y = (q**2 + 3 * MASS**2 - x) / 2
        independent = _action_vertex(q, x, y, channel, card)
        # Matrix polynomial differentiation has only floating-point trace error.
        np.testing.assert_allclose(
            card.bare_amplitude(q, x, channel=channel),
            independent,
            rtol=3e-14,
            atol=2e-15,
        )


@pytest.mark.parametrize("channel", CHANNELS)
def test_isospin_g_parity_and_generic_signs(
    card: FlavorThreePionCuts, channel: str
) -> None:
    iso = replace(card, light_masses=None)
    bare = iso.bare_amplitude(500.0, 90000.0, channel=channel)
    assert np.all(bare[2:] == 0)
    singlet = replace(iso, axial=(1e-3,) * 3, pseudoscalar=(2e-3,) * 3)
    assert singlet.bare_amplitude(500.0, 90000.0, channel=channel)[0] == 0
    octet = replace(iso, axial=(1e-3, 1e-3, -2e-3), pseudoscalar=(2e-3, 2e-3, -4e-3))
    assert octet.bare_amplitude(500.0, 90000.0, channel=channel)[0] == 0
    swapped = replace(
        card,
        light_masses=(4, 2, 90),
        axial=tuple(-x for x in AXIAL),
        pseudoscalar=tuple(-x for x in DENSITY),
    )
    np.testing.assert_allclose(
        swapped.bare_amplitude(500, 90000, channel=channel),
        card.bare_amplitude(500, 90000, channel=channel) * [-1, 1, -1, -1],
        rtol=1e-15,
        atol=0,
    )


@pytest.mark.parametrize("channel", CHANNELS)
def test_representative_shear_covariance(
    card: FlavorThreePionCuts, channel: str
) -> None:
    rotation = np.array([0.0003, -0.0007, 0.0009])
    transformed = replace(
        card,
        axial=tuple(np.array(AXIAL) + rotation),
        pseudoscalar=tuple(np.array(DENSITY) - 2 * np.array(MASSES) * rotation),
    )
    shear = np.eye(4)
    shear[1:, 0] = (
        -2 * F * np.array([np.trace(t @ np.diag(rotation)) for t in (T3, T8, T0)])
    )
    q, x = 500.0, 90000.0
    np.testing.assert_allclose(
        transformed.bare_amplitude(q, x, channel=channel),
        shear.T @ card.bare_amplitude(q, x, channel=channel),
        rtol=2e-14,
        atol=1e-16,
    )
    np.testing.assert_allclose(
        transformed.cut_matrices(q)[channel],
        shear.T @ card.cut_matrices(q)[channel] @ shear,
        rtol=3e-13,
        atol=2e-15,
    )
    before = card.marginal_nodes(q, channel=channel, response=RESPONSE)
    after = transformed.marginal_nodes(
        q, channel=channel, response=np.linalg.solve(shear, RESPONSE)
    )
    for original, changed in zip(before, after, strict=True):
        np.testing.assert_allclose(
            original.weights, changed.weights, rtol=2e-13, atol=1e-16
        )


@pytest.mark.parametrize("channel", CHANNELS)
@pytest.mark.parametrize("mass", [0.0, MASS])
@pytest.mark.parametrize("density", [0.0, 0.001])
def test_tree_ward_and_sigma_overlap(
    card: FlavorThreePionCuts, channel: str, mass: float, density: float
) -> None:
    model = replace(
        card, pion_mass=mass, light_masses=None, pseudoscalar=(density, 0, 0)
    )
    q = 500.0
    x = 4 * mass**2 + np.array([0.1, 0.5, 0.9]) * ((q - mass) ** 2 - 4 * mass**2)
    epsilon = F * (AXIAL[0] - AXIAL[1])
    mixing = F * B0 * density
    kernel = q**2 * np.array([[1 + epsilon**2, -epsilon], [-epsilon, 1]])
    kernel -= [[350**2, mixing], [mixing, mass**2]]
    exponential = model.bare_amplitude(q, x, channel=channel)[..., :2]
    v = (x - mass**2) / F**2 if channel == CHARGED else np.full_like(x, q**2 / F**2)
    sigma = v[:, None] * [-epsilon, 1]
    expected = (epsilon * mass**2 + mixing) * v / np.linalg.det(kernel)
    # The absolute tolerance covers cancellation at the exact Ward zero only.
    np.testing.assert_allclose(
        np.linalg.solve(kernel, exponential.T)[0], expected, rtol=3e-13, atol=1e-20
    )
    np.testing.assert_allclose(
        np.linalg.solve(kernel, sigma.T)[0], expected, rtol=3e-13, atol=1e-20
    )
    if mass == MASS and density == 0:
        old = ThreePionCuts(scale=F / epsilon, pion_mass=mass, decay_constant=F)
        assert not np.allclose(
            model.cut_matrices(q)[channel][:2, :2], old.cut_matrices(q)[channel]
        )


def _invariant_vertex(q: float, x: float, channel: str) -> np.ndarray:
    """Separate analytic formula used by the independent phase-space integrator."""
    da, dp, dm = AXIAL[0] - AXIAL[1], DENSITY[0] - DENSITY[1], MASSES[0] - MASSES[1]
    if channel == CHARGED:
        return np.array(
            [
                (da * (q**2 + 3 * MASS**2 - 3 * x) + B0 * dp) / (3 * F),
                (3 * x - q**2 - 2 * MASS**2) / (3 * F**2),
                B0 * dm / (3 * np.sqrt(3) * F**2),
                np.sqrt(2 / 3) * B0 * dm / (3 * F**2),
            ]
        )
    return np.array(
        [
            B0 * dp / F,
            MASS**2 / F**2,
            B0 * dm / (np.sqrt(3) * F**2),
            np.sqrt(2 / 3) * B0 * dm / F**2,
        ]
    )


@pytest.mark.parametrize("q", [420.0, 500.0, 600.0, 900.0, 1050.0, 1100.0])
@pytest.mark.parametrize("channel", CHANNELS)
def test_independent_invariant_gram(
    card: FlavorThreePionCuts, q: float, channel: str
) -> None:
    card = replace(card, allow_lo_extrapolation=q > card.max_energy)
    independent = np.zeros((4, 4))
    for i in range(4):
        for j in range(i, 4):

            def element(x: float, _y: float, row: int = i, column: int = j) -> float:
                vertex = _invariant_vertex(q, x, channel)
                return vertex[row] * vertex[column] / (12 if channel == NEUTRAL else 2)

            ps = ThreeBody(q, (MASS,) * 3, msqrd=element, msqrd_signature="st")
            independent[i, j] = independent[j, i] = ps.integrate(
                method="quad", epsabs=1e-12, epsrel=2e-9
            )[0]
    result = card.cut_matrices(q)[channel]
    # Independent adaptive endpoint integration is less accurate than the
    # cosine-mapped fixed rule; this tolerance also resolves signed entries.
    np.testing.assert_allclose(result, independent, rtol=2e-8, atol=1e-12)
    eigenvalues = np.linalg.eigvalsh(result)
    assert eigenvalues.min() >= -1e-13 * eigenvalues.max()
    assert np.any(result < 0)


@pytest.mark.parametrize("channel", CHANNELS)
@pytest.mark.parametrize("q", [500.0, 900.0, 1050.0, 1100.0])
def test_coherent_labeled_moments(
    card: FlavorThreePionCuts, channel: str, q: float
) -> None:
    card = replace(card, allow_lo_extrapolation=q > card.max_energy)
    symmetry = 6 if channel == NEUTRAL else 1

    def integrate(moment: int, charged: bool) -> float:
        def element(x: float, y: float) -> float:
            energy = (q**2 + MASS**2 - (y if charged else x)) / (2 * q)
            return (
                abs(_invariant_vertex(q, x, channel) @ RESPONSE) ** 2
                * energy**moment
                / symmetry
            )

        return ThreeBody(q, (MASS,) * 3, msqrd=element, msqrd_signature="st").integrate(
            method="quad", epsabs=1e-10, epsrel=2e-9
        )[0]

    norm = integrate(0, False)
    cut = card.cut_matrices(q)[channel]
    np.testing.assert_allclose(
        2 * (RESPONSE.conj() @ cut @ RESPONSE).real, norm, rtol=2e-9
    )
    marginals = card.marginal_nodes(q, channel=channel, response=RESPONSE)
    assert [m.charge for m in marginals] == (
        [1, -1, 0] if channel == CHARGED else [0, 0, 0]
    )
    means = []
    for marginal in marginals:
        np.testing.assert_allclose(marginal.weights.sum(), 1, rtol=3e-14)
        assert np.all(marginal.weights >= 0)
        means.append(np.dot(marginal.weights, marginal.energies))
        charged = marginal.charge != 0
        for moment in (1, 2):
            np.testing.assert_allclose(
                np.dot(marginal.weights, marginal.energies**moment),
                integrate(moment, charged) / norm,
                rtol=2e-9,
            )
        extent = (q - 3 * MASS) * (q + MASS) / (2 * q)
        normalization = quad(
            lambda e, label=marginal.label: card.marginal(
                q, e, channel=channel, label=label, response=RESPONSE
            ),
            MASS,
            MASS + extent,
            epsabs=1e-10,
        )[0]
        np.testing.assert_allclose(normalization, 1, rtol=2e-9)
    np.testing.assert_allclose(sum(means), q, rtol=3e-14)


@pytest.mark.parametrize("channel", CHANNELS)
def test_threshold_broadcast_and_zero_conditionals(
    card: FlavorThreePionCuts, channel: str
) -> None:
    q = np.array([[0, card.threshold], [np.nextafter(card.threshold, np.inf), 500]])
    cuts = card.cut_matrices(q)[channel]
    assert cuts.shape == (2, 2, 4, 4)
    assert np.all(cuts[0] == 0)
    assert np.all(np.isfinite(cuts))
    assert np.trace(cuts[1, 0]) > 0
    nodes = card.marginal_nodes(q[1, 0], channel=channel, response=RESPONSE)
    for node in nodes:
        assert np.all(node.energies >= MASS)
        np.testing.assert_allclose(node.weights.sum(), 1, rtol=5e-14)
    with pytest.raises(ValueError):
        card.marginal_nodes(card.threshold, channel=channel, response=RESPONSE)
    for response in (
        np.zeros(4),
        np.array([0, 0, -np.sqrt(2), 1]),
        np.ones(3),
        np.full(4, np.nan),
    ):
        # The eta null direction is exact in the isospin control provider.
        with pytest.raises(ValueError):
            replace(card, light_masses=None).marginal_nodes(
                500, channel=channel, response=response
            )
    assert card.bare_amplitude([400, 500], [0, 90000], channel=channel).shape == (2, 4)


@pytest.mark.parametrize("channel", CHANNELS)
@pytest.mark.parametrize("value", [complex(1.7e308, 1.7e308), complex(1e-320, 1e-320)])
def test_conditional_marginals_preserve_extreme_finite_complex_scale(
    card: FlavorThreePionCuts, channel: str, value: complex
) -> None:
    expected = card.marginal_nodes(
        500, channel=channel, response=np.array([0, 1 + 1j, 0, 0])
    )
    with np.errstate(all="raise"):
        actual = card.marginal_nodes(
            500, channel=channel, response=np.array([0, value, 0, 0])
        )
    for result, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(result.energies, reference.energies)
        np.testing.assert_array_equal(result.weights, reference.weights)
        assert np.all(np.isfinite(result.weights))
        np.testing.assert_allclose(result.weights.sum(), 1, rtol=5e-14)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"axial": (0, 1)},
        {"pseudoscalar": (0, 0, 1j)},
        {"pion_mass": -1},
        {"condensate": 0},
        {"light_masses": (2, 5, 90)},
        {"light_masses": (-1, 7, 90)},
    ],
)
def test_invalid_action_inputs(
    card: FlavorThreePionCuts, kwargs: dict[str, object]
) -> None:
    with pytest.raises(ValueError):
        replace(card, **kwargs)


@pytest.mark.parametrize("pin", PINS)
def test_high_precision_coherent_pins(
    card: FlavorThreePionCuts, pin: tuple[float, ...]
) -> None:
    q, ic, e0, ec, e02, ec2, inn, en2 = pin
    cuts = card.cut_matrices(q)
    # The near-threshold decimal q differs from its binary64 value; 3e-10
    # admits that relative opening error without an absolute zero floor.
    np.testing.assert_allclose(
        [2 * (RESPONSE.conj() @ cuts[c] @ RESPONSE).real for c in CHANNELS],
        [ic, inn],
        rtol=3e-10,
        atol=0,
    )
    for channel in CHANNELS:
        nodes = card.marginal_nodes(q, channel=channel, response=RESPONSE)
        np.testing.assert_allclose(
            [np.dot(n.weights, n.energies) for n in nodes],
            [ec, ec, e0] if channel == CHARGED else [q / 3] * 3,
            rtol=2e-13,
        )
        np.testing.assert_allclose(
            [np.dot(n.weights, n.energies**2) for n in nodes],
            [ec2, ec2, e02] if channel == CHARGED else [en2] * 3,
            rtol=2e-13,
        )


def test_massless_analytic_gram(card: FlavorThreePionCuts) -> None:
    massless = replace(card, pion_mass=0, light_masses=None, pseudoscalar=(0, 0, 0))
    q = np.array([100.0, 500.0, 600.0])
    direction = np.array([-F * (AXIAL[0] - AXIAL[1]), 1, 0, 0])
    # Integrating (x-s/3)² over the massless Dalitz triangle gives s⁴/36.
    expected = (
        q[:, None, None] ** 6
        * np.outer(direction, direction)
        / (9216 * np.pi**3 * F**4)
    )
    np.testing.assert_allclose(
        massless.cut_matrices(q)[CHARGED], expected, rtol=3e-14, atol=0
    )
    np.testing.assert_array_equal(massless.cut_matrices(q)[NEUTRAL], 0)


def test_optical_sum_and_conditioning_depend_on_coherent_response(
    card: FlavorThreePionCuts,
) -> None:
    q = 500.0
    cuts = card.cut_matrices(q)
    total = sum(cuts.values())
    real = np.diag([q**2 - 350**2, q**2 - MASS**2, q**2 - 550**2, q**2 - 950**2])
    real[0, 1] = real[1, 0] = -1000.0
    source = np.array([0.07, 0, 0, 0])
    response = np.linalg.solve(real + 1j * total, source)
    rate = sum((response.conj() @ cut @ response).real for cut in cuts.values())
    np.testing.assert_allclose(-(source @ response).imag, rate, rtol=2e-13)
    first = card.marginal_nodes(q, channel=CHARGED, response=RESPONSE)[-1]
    second = card.marginal_nodes(q, channel=CHARGED, response=np.array([0, 1, 0, 0]))[
        -1
    ]
    assert not np.allclose(first.weights, second.weights, rtol=0.01, atol=0)
    scalar = card.marginal(q, 150, channel=CHARGED, label="pi0", response=RESPONSE)
    array = card.marginal(
        q, [[130, 150, 300]], channel=CHARGED, label="pi0", response=RESPONSE
    )
    assert isinstance(scalar, float)
    np.testing.assert_array_equal(array, [[0, scalar, 0]])


def test_invalid_evaluation_inputs(card: FlavorThreePionCuts) -> None:
    for q in (-1, 601, np.inf, 2j):
        with pytest.raises(ValueError):
            card.cut_matrices(q)
    with pytest.raises(ValueError):
        card.bare_amplitude(500, 0, channel=CHARGED)
    with pytest.raises(ValueError):
        card.bare_amplitude(500, 90000, channel="unknown")
    with pytest.raises(ValueError):
        card.marginal(500, 150, channel=CHARGED, label="pi0[0]", response=RESPONSE)


def test_extrapolation_requires_explicit_boolean_opt_in(
    card: FlavorThreePionCuts,
) -> None:
    extrapolated = replace(card, allow_lo_extrapolation=True)
    assert card.max_energy == DEFAULT_MAX_ENERGY
    assert extrapolated.max_energy == EXTRAPOLATED_MAX_ENERGY
    for channel in CHANNELS:
        np.testing.assert_array_equal(
            card.cut_matrices(600)[channel], extrapolated.cut_matrices(600)[channel]
        )
        assert np.trace(extrapolated.cut_matrices(1100)[channel]) > 0
    with pytest.raises(ValueError):
        extrapolated.cut_matrices(np.nextafter(1100, np.inf))
    with pytest.raises(ValueError):
        replace(card, allow_lo_extrapolation=1)


@pytest.mark.parametrize("q", [900.0, 1050.0, 1100.0])
@pytest.mark.parametrize("channel", CHANNELS)
def test_high_energy_high_precision_gram_and_moments(
    card: FlavorThreePionCuts, q: float, channel: str
) -> None:
    card = replace(card, allow_lo_extrapolation=True)
    pins = json.loads(
        Path(__file__).with_name("flavor_three_pion_pins.json").read_text()
    )
    pin = pins[str(q)]["charged" if channel == CHARGED else "neutral"]
    cut = card.cut_matrices(q)[channel]
    # The independent 60-digit invariant integration controls arithmetic,
    # not the uncertainty of extrapolating this LO action above 600 MeV.
    np.testing.assert_allclose(
        cut, np.array(pin["gram"], dtype=float), rtol=2e-12, atol=0
    )
    np.testing.assert_allclose(
        2 * (RESPONSE.conj() @ cut @ RESPONSE).real,
        float(pin["coherent_integral"]),
        rtol=2e-12,
        atol=0,
    )
    e0, ec, e02, ec2 = map(float, pin["E0_Echarged_E0sq_Echargedsq"])
    nodes = card.marginal_nodes(q, channel=channel, response=RESPONSE)
    np.testing.assert_allclose(
        [np.dot(n.weights, n.energies) for n in nodes],
        [ec, ec, e0] if channel == CHARGED else [e0] * 3,
        rtol=2e-12,
    )
    np.testing.assert_allclose(
        [np.dot(n.weights, n.energies**2) for n in nodes],
        [ec2, ec2, e02] if channel == CHARGED else [e02] * 3,
        rtol=2e-12,
    )


@pytest.mark.parametrize("channel", CHANNELS)
@pytest.mark.parametrize("vector", [(1.0, 0.0, 0.0), (0.9, 0.3, -0.1), (0.0, 0.0, 1.0)])
def test_projected_external_pion_action(
    card: FlavorThreePionCuts, channel: str, vector: tuple[float, ...]
) -> None:
    unit = np.asarray(vector) / np.linalg.norm(vector)
    model = replace(card, neutral_pion_vector=tuple(unit))
    q = 550.0
    for x in (4.1 * MASS**2, 120000.0):
        y = (q**2 + 3 * MASS**2 - x) / 2
        np.testing.assert_allclose(
            model.bare_amplitude(q, x, channel=channel),
            _action_vertex(q, x, y, channel, model),
            rtol=5e-14,
            atol=2e-15,
        )


@pytest.mark.parametrize("channel", CHANNELS)
def test_small_isospin_breaking_qcd_pion_projection(
    card: FlavorThreePionCuts, channel: str
) -> None:
    masses = np.array([2.97, 3.03, 90.0])
    generators = (T3, T8, T0)
    hessian = np.array(
        [
            [4 * B0 * np.trace(np.diag(masses) @ left @ right) for right in generators]
            for left in generators
        ]
    )
    hessian[-1, -1] += 800.0**2
    eigenvalues, eigenvectors = np.linalg.eigh(hessian)
    pion = eigenvectors[:, 0] * np.sign(eigenvectors[0, 0])
    model = replace(card, light_masses=tuple(masses), neutral_pion_vector=tuple(pion))
    # Independent 60-digit diagonalization of the flavor-trace Hessian.
    np.testing.assert_allclose(
        pion,
        [0.9999997906243045, 0.0005451585882593155, 0.00034864517889756415],
        rtol=5e-12,
    )
    np.testing.assert_allclose(np.sqrt(eigenvalues[0]), 134.97639546367964, rtol=2e-14)
    assert np.all(abs(pion[1:]) > 0)
    assert eigenvalues[0] < MASS**2
    # Common production mass deliberately remains B0*(mu+md), while the
    # QCD eigenvector includes both external octet and singlet admixtures.
    q = 550.0
    pinned = (
        [
            0.26025540154256427,
            -1.526812806333217,
            -0.003382838027059975,
            -0.00478405541717966,
        ]
        if channel == CHARGED
        else [
            0.09885935636324859,
            2.143131398190638,
            -0.010148521380394174,
            -0.014352179802891226,
        ]
    )
    np.testing.assert_allclose(
        model.bare_amplitude(q, 100000, channel=channel), pinned, rtol=2e-12
    )
    low, high = 4 * MASS**2, (q - MASS) ** 2
    left = _action_vertex(q, low, (q**2 + 3 * MASS**2 - low) / 2, channel, model)
    right = _action_vertex(q, high, (q**2 + 3 * MASS**2 - high) / 2, channel, model)

    def independent_vertex(x: float) -> np.ndarray:
        return left + (right - left) * (x - low) / (high - low)

    symmetry = 6 if channel == NEUTRAL else 1
    gram = np.zeros((4, 4))
    for i in range(4):
        for j in range(i, 4):

            def element(x: float, _y: float, row: int = i, column: int = j) -> float:
                vertex = independent_vertex(x)
                return vertex[row] * vertex[column] / (2 * symmetry)

            gram[i, j] = gram[j, i] = ThreeBody(
                q, (MASS,) * 3, msqrd=element, msqrd_signature="st"
            ).integrate(method="quad", epsabs=1e-13, epsrel=2e-9)[0]
    np.testing.assert_allclose(
        model.cut_matrices(q)[channel], gram, rtol=2e-8, atol=1e-13
    )
    bare = replace(model, neutral_pion_vector=(1, 0, 0))
    assert not np.allclose(
        model.bare_amplitude(q, 100000, channel=channel)[2:],
        bare.bare_amplitude(q, 100000, channel=channel)[2:],
        rtol=0.01,
        atol=0,
    )
    norm = 2 * (RESPONSE.conj() @ gram @ RESPONSE).real
    for marginal in model.marginal_nodes(q, channel=channel, response=RESPONSE):
        charged = marginal.charge != 0
        for power in (1, 2):

            def moment(
                x: float, y: float, use_charged: bool = charged, exponent: int = power
            ) -> float:
                energy = (q**2 + MASS**2 - (y if use_charged else x)) / (2 * q)
                return (
                    abs(independent_vertex(x) @ RESPONSE) ** 2
                    * energy**exponent
                    / symmetry
                )

            independent = (
                ThreeBody(q, (MASS,) * 3, msqrd=moment, msqrd_signature="st").integrate(
                    method="quad", epsabs=1e-10, epsrel=2e-9
                )[0]
                / norm
            )
            np.testing.assert_allclose(
                np.dot(marginal.weights, marginal.energies**power),
                independent,
                rtol=2e-9,
            )


@pytest.mark.parametrize("vector", [(1, 1, 0), (0, 0, 0), (1, 0), (1j, 0, 0)])
def test_invalid_neutral_pion_vector(
    card: FlavorThreePionCuts, vector: tuple[complex, ...]
) -> None:
    with pytest.raises(ValueError):
        replace(card, neutral_pion_vector=vector)


def test_pion_projection_requires_action_masses(card: FlavorThreePionCuts) -> None:
    with pytest.raises(ValueError):
        replace(card, light_masses=None, neutral_pion_vector=(0, 1, 0))


@pytest.mark.parametrize("channel", CHANNELS)
def test_projected_common_mass_representative_residual(
    card: FlavorThreePionCuts, channel: str
) -> None:
    vector = np.array([0.9, 0.3, -0.1])
    vector /= np.linalg.norm(vector)
    model = replace(card, neutral_pion_vector=tuple(vector))
    rotation = np.array([0.0003, -0.0007, 0.0009])
    transformed = replace(
        model,
        axial=tuple(np.array(model.axial) + rotation),
        pseudoscalar=tuple(
            np.array(model.pseudoscalar) - 2 * np.array(MASSES) * rotation
        ),
    )
    shear = np.eye(4)
    shear[1:, 0] = (
        -2 * F * np.array([np.trace(t @ np.diag(rotation)) for t in (T3, T8, T0)])
    )
    residual = transformed.bare_amplitude(
        550, 100000, channel=channel
    ) - shear.T @ model.bare_amplitude(550, 100000, channel=channel)
    neutral = sum(v * t for v, t in zip(vector, (T3, T8, T0), strict=True))
    expected = np.zeros(4)
    if channel == CHARGED:
        # Common-mass external kinematics retain this known EOM term;
        # for a physical small-isospin pion, Nu+Nd is first order in mu-md.
        expected[0] = (
            -2
            * B0
            * (MASSES[0] - MASSES[1])
            * (rotation[0] - rotation[1])
            * (neutral[0, 0] + neutral[1, 1])
            / (3 * F)
        )
    np.testing.assert_allclose(residual, expected, rtol=2e-12, atol=2e-15)

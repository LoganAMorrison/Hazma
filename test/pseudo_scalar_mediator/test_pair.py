"""Independent external-spinor checks of coherent pseudoscalar pair production."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad

from hazma.pseudo_scalar_mediator import _pair

CARD = (147.0, 112.0, 0.31)  # Original pair-open card; 2 mx < 3 ma.
IDENTITY = np.eye(4, dtype=complex)
ZERO = np.zeros((2, 2), dtype=complex)
PAULI = (
    np.array([[0, 1], [1, 0]], dtype=complex),
    np.array([[0, -1j], [1j, 0]], dtype=complex),
    np.diag([1.0, -1.0]),
)
GAMMA = [np.diag([1.0, 1.0, -1.0, -1.0])]
GAMMA.extend(np.block([[ZERO, p], [-p, ZERO]]) for p in PAULI)
GAMMA5 = 1j * GAMMA[0] @ GAMMA[1] @ GAMMA[2] @ GAMMA[3]


def _slash(momentum: np.ndarray) -> np.ndarray:
    return momentum[0] * GAMMA[0] - sum(momentum[i] * GAMMA[i] for i in range(1, 4))


def _external_spin_sum(cme: float, mx: float, ma: float, cosine: float) -> float:
    """Sum four explicit vbar gamma5 propagator gamma5 u amplitudes / 4."""
    energy = cme / 2
    p = np.sqrt((energy - mx) * (energy + mx))
    k = np.sqrt((energy - ma) * (energy + ma))
    incoming = np.array([energy, 0, 0, p])
    first = np.array([energy, k * np.sqrt(1 - cosine**2), 0, k * cosine])
    second = np.r_[energy, -first[1:]]
    operator = np.zeros((4, 4), dtype=complex)
    for outgoing in (first, second):
        momentum = incoming - outgoing
        denominator = momentum[0] ** 2 - momentum[1:] @ momentum[1:] - mx**2
        operator += GAMMA5 @ (_slash(momentum) + mx * IDENTITY) @ GAMMA5 / denominator
    total = 0.0
    for xi in np.eye(2):
        u = np.sqrt(energy + mx) * np.r_[xi, p * PAULI[2] @ xi / (energy + mx)]
        for eta in np.eye(2):
            v = np.sqrt(energy + mx) * np.r_[-p * PAULI[2] @ eta / (energy + mx), eta]
            total += abs(v.conj() @ GAMMA[0] @ operator @ u) ** 2 / 4
    return total


def _oracle_rate(cme: float, mx: float, ma: float, g: float) -> float:
    integral = quad(
        lambda z: _external_spin_sum(cme, mx, ma, z),
        -1,
        1,
        epsabs=0,
        epsrel=1e-11,
    )[0]
    # Two-body phase space, incoming Moller flux and identical-aa division by 2.
    return g**4 * np.sqrt(1 - (2 * ma / cme) ** 2) * integral / (32 * np.pi * cme**2)


@pytest.mark.parametrize(
    ("cme", "mx", "ma"),
    [(310, 147, 112), (320, 147, 112), (500, 147, 112), (350, 80, 170), (300, 80, 80)],
)
def test_coherent_external_spinors(cme: float, mx: float, ma: float) -> None:
    # 2e-12 covers external spinors and independent adaptive angular integration.
    assert_allclose(
        _pair.annihilation_rate(cme, mx, ma, CARD[2]),
        _oracle_rate(cme, mx, ma, CARD[2]),
        rtol=2e-12,
        atol=0,
    )


@pytest.mark.parametrize(
    ("cme", "mx", "ma", "expected"),
    [
        (310, 147, 112, 7.1109148634465840022e-11),
        (320, 147, 112, 1.1522175195282673131e-10),
        (294.000000000294, 147, 112, 1.2729818962802070758e-21),
        (340.00000000034, 80, 170, 3.9780298945026026442e-38),
        (200.0000000002, 100, 100, 5.5434197369614222313e-49),
        (500, 147, 112, 4.8758395993779035042e-10),
    ],
)
def test_high_precision_external_spinor_pins(
    cme: float, mx: float, ma: float, expected: float
) -> None:
    # Independent 60-digit explicit spin sums with angular quadrature, evaluated
    # at the exact binary64 inputs. A 4e-14 budget covers the angular-form switch.
    assert_allclose(
        _pair.annihilation_rate(cme, mx, ma, 0.31), expected, rtol=4e-14, atol=0
    )


@pytest.mark.parametrize(
    ("mx", "ma", "expected"),
    [
        (1e-5, 1e-5, 6.4013568416293539724e-9),
        (1e-6, 1e-6, 7.2474586131452639782e-9),
        (1e-4, 1e-5, 5.5552550701135576940e-9),
        (1e-5, 481.71652200114255, 1.0428770580355578181e-12),
        (1e-5, 481.7165220011426, 1.0428770580355499718e-12),
        (1e-5, 481.71652200114266, 1.0428770580355421254e-12),
        (1e-5, 455.0898605622273, 8.8375412133314702218e-12),
        (1e-5, 455.08986056222733, 8.8375412133314442047e-12),
        (1e-5, 455.0898605622274, 8.8375412133314181875e-12),
    ],
)
def test_relativistic_and_form_switch_spinor_pins(
    mx: float, ma: float, expected: float
) -> None:
    # Independent 60-digit external-spinor quadrature at exact binary64 inputs.
    # 4e-14 covers the closed angular expression immediately beside x=1/2.
    assert_allclose(
        _pair.annihilation_rate(1000, mx, ma, 0.31), expected, rtol=4e-14, atol=0
    )


def test_incoming_p_wave() -> None:
    mx, ma, g = CARD
    ratio = ma / mx
    coefficient = (
        g**4 * (1 - ratio**2) ** 2.5 / (24 * np.pi * mx**2 * (2 - ratio**2) ** 4)
    )
    beta = np.array([1e-3, 1e-4, 1e-5])
    energies = 2 * mx / np.sqrt(1 - beta**2)
    measured_beta_squared = (energies - 2 * mx) * (energies + 2 * mx) / energies**2
    # The omitted terms are O(beta^2), dominated by the largest test velocity.
    assert_allclose(
        _pair.annihilation_rate(energies, mx, ma, g) / (4 * measured_beta_squared),
        coefficient,
        rtol=4e-6,
        atol=0,
    )


def test_final_threshold_fifth_power() -> None:
    mx, ma, g = 80.0, 170.0, 0.31
    r = 1 - (mx / ma) ** 2
    coefficient = g**4 * r / (2 * np.pi * ma**2) * (1 / 3 - r / 5)
    beta = np.array([1e-3, 1e-4, 1e-5])
    energies = 2 * ma / np.sqrt(1 - beta**2)
    measured_beta = np.sqrt((energies - 2 * ma) * (energies + 2 * ma)) / energies
    # Analytic leading beta_a^5 coefficient; corrections are O(beta_a^2).
    assert_allclose(
        _pair.annihilation_rate(energies, mx, ma, g) / measured_beta**5,
        coefficient,
        rtol=4e-6,
        atol=0,
    )


def test_equal_mass_seventh_power() -> None:
    mass, g = 100.0, 0.31
    energy = np.array([200.0001, 200.000001, np.nextafter(200.0, np.inf)])
    beta = np.sqrt((energy - 2 * mass) * (energy + 2 * mass)) / energy
    # The leading simultaneous-threshold coefficient has O(beta^2) corrections.
    assert_allclose(
        _pair.annihilation_rate(energy, mass, mass, g) / beta**7,
        g**4 / (6 * np.pi * mass**2),
        rtol=6e-6,
        atol=0,
    )


@pytest.mark.parametrize(("mx", "ma"), [(147, 112), (80, 170), (100, 100)])
def test_exact_and_neighbor_thresholds(mx: float, ma: float) -> None:
    threshold = 2.0 * max(mx, ma)
    energy = np.array([0, np.nextafter(threshold, 0), threshold])
    assert np.array_equal(_pair.annihilation_rate(energy, mx, ma, 0.31), np.zeros(3))
    assert np.array_equal(_pair.cross_section(energy, mx, ma, 0.31), np.zeros(3))
    assert _pair.annihilation_rate(np.nextafter(threshold, np.inf), mx, ma, 0.31) > 0


def test_broadcast_and_cross_section() -> None:
    energy = np.array([[310.0], [320.0]])
    couplings = np.array([0, -0.31, 0.31])
    rates = _pair.annihilation_rate(energy, CARD[0], CARD[1], couplings)
    expected = np.array(
        [
            [_pair.annihilation_rate(e, CARD[0], CARD[1], g) for g in couplings]
            for e in energy[:, 0]
        ]
    )
    assert np.array_equal(rates, expected)
    assert isinstance(_pair.annihilation_rate(310, *CARD), float)
    velocity = 2 * np.sqrt(1 - (2 * CARD[0] / energy) ** 2)
    # Cross section differs only by the dimensionless incoming Moller velocity.
    assert_allclose(
        _pair.cross_section(energy, CARD[0], CARD[1], couplings) * velocity,
        rates,
        rtol=2e-15,
        atol=0,
    )


@pytest.mark.parametrize("bad", [np.nan, np.inf, 1j, "bad", True])
@pytest.mark.parametrize("index", range(4))
def test_invalid_inputs(bad: object, index: int) -> None:
    arguments = [310, *CARD]
    arguments[index] = bad
    with pytest.raises(ValueError):
        _pair.annihilation_rate(*arguments)


@pytest.mark.parametrize(
    "arguments", [(-1, 147, 112, 0.3), (310, 0, 112, 0.3), (310, 147, 0, 0.3)]
)
def test_invalid_mass_energy(arguments: tuple[float, float, float, float]) -> None:
    with pytest.raises(ValueError):
        _pair.annihilation_rate(*arguments)


def test_unresolved_collinear_limit() -> None:
    with pytest.raises(ValueError, match="Collinear"):
        _pair.annihilation_rate(1e200, 1, 1, 0.3)


def test_cross_section_float32_inputs_use_float64_kinematics() -> None:
    energies = np.array([[310], [320]], dtype=np.float32)
    masses = np.array([147, 140], dtype=np.float32)
    coupling = np.float32(0.31)
    actual = _pair.cross_section(energies, masses, np.float32(112), coupling)
    expected = _pair.cross_section(
        energies.astype(float), masses.astype(float), 112.0, float(coupling)
    )
    # Validated float32 values undergo the same float64 arithmetic in both paths.
    assert np.array_equal(actual, expected)


def test_kinematics() -> None:
    energy, beta = _pair.pair_kinematics(np.array([[224], [310]]), [112, 100])
    # Two equal on-shell energies and E_a^2 (1-beta_a^2) = m_a^2.
    assert np.array_equal(energy, [[112, 112], [155, 155]])
    assert_allclose(energy**2 * (1 - beta**2), [[112**2, 100**2]] * 2, rtol=2e-15)
    assert _pair.pair_kinematics(224, 112) == (112.0, 0.0)
    with pytest.raises(ValueError, match="On-shell"):
        _pair.pair_kinematics(223, 112)
    with pytest.raises(ValueError, match="unresolved"):
        _pair.pair_kinematics(1e12, 1)


def test_two_decay_photon_box() -> None:
    cme, ma, fraction = 310.0, CARD[1], 0.37
    _, beta = _pair.pair_kinematics(cme, ma)
    lower, upper = cme / 4 * np.array([1 - beta, 1 + beta])
    midpoint = (lower + upper) / 2
    height = 4 * fraction / (upper - lower)
    energies = np.array([-1, 0, lower / 2, midpoint, 2 * upper])
    # The inclusive branching weight is linear and there are four photons/pair.
    assert_allclose(
        _pair.photon_line_box(energies, cme, ma, fraction),
        [0, 0, 0, height, 0],
        rtol=2e-15,
        atol=0,
    )
    assert_allclose(
        quad(lambda e: _pair.photon_line_box(e, cme, ma, fraction), lower, upper)[0],
        4 * fraction,
        rtol=2e-14,
    )
    assert_allclose(
        quad(lambda e: e * _pair.photon_line_box(e, cme, ma, fraction), lower, upper)[
            0
        ],
        cme * fraction,
        rtol=2e-14,
    )
    assert isinstance(_pair.photon_line_box(midpoint, cme, ma), float)
    assert _pair.photon_line_box(np.array([[midpoint]]), cme, ma).shape == (1, 1)


def test_relativistic_photon_box_support_and_moments() -> None:
    cme, mass = 1000.0, 1e-5
    # Independent 60-digit on-shell endpoints at the exact binary64 masses.
    lower = 5.0000000000000013180e-14
    upper = 499.99999999999995
    energies = np.array(
        [
            np.nextafter(lower, 0),
            lower,
            np.nextafter(lower, np.inf),
            250.0,
            450.0,
            np.nextafter(upper, 0),
            upper,
            np.nextafter(upper, np.inf),
        ]
    )
    height = 0.008000000000000002
    expected = np.array([0, 0, height, height, height, height, 0, 0])
    # The finite-height box excludes its endpoints; a 2e-15 budget is roundoff.
    assert_allclose(
        _pair.photon_line_box(energies, cme, mass), expected, rtol=2e-15, atol=0
    )
    # These physical endpoints are independent of reconstructing gamma(beta).
    assert_allclose(
        quad(lambda e: _pair.photon_line_box(e, cme, mass), lower, upper)[0],
        4.0,
        rtol=2e-14,
        atol=0,
    )
    assert_allclose(
        quad(lambda e: e * _pair.photon_line_box(e, cme, mass), lower, upper)[0],
        cme,
        rtol=2e-14,
        atol=0,
    )


@pytest.mark.parametrize("fraction", [-1, 1.1, np.inf, [0.3]])
def test_box_invalid_branching(fraction: object) -> None:
    with pytest.raises(ValueError):
        _pair.photon_line_box([10, 100], 310, 112, fraction)


def test_box_zero_boost_is_a_line() -> None:
    with pytest.raises(ValueError, match="delta line"):
        _pair.photon_line_box(56, 224, 112)

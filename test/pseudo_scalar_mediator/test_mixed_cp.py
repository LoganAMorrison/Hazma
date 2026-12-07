"""Mixed-CP spin normalization, coherent exchange and threshold limits."""

from collections.abc import Callable
from decimal import Decimal, localcontext

import numpy as np
import pytest
from mixed_cp_spinor_oracle import decay_spin_sum, pair_rate

from hazma.pseudo_scalar_mediator import _mixed_cp as mixed
from hazma.pseudo_scalar_mediator import _pair
from hazma.pseudo_scalar_mediator._rates import partial_width


@pytest.mark.parametrize(("gs", "gp"), [(0.3, 0), (0, 0.4), (0.3, -0.4)])
@pytest.mark.parametrize("energy", [110.0, 110.001, 250.0, 700.0])
def test_elementary_spin_trace(energy: float, gs: float, gp: float) -> None:
    trace = decay_spin_sum(energy, 55, gs, gp)
    beta = np.sqrt((energy - 110) * (energy + 110)) / energy
    # Independent gamma traces have cancellation proportional to kinetic energy
    # in the scalar channel; this budget covers the nearest nonzero test point.
    assert mixed.dark_width(energy, 55, gs, gp) == pytest.approx(
        trace * beta / (16 * np.pi * energy), rel=3e-11, abs=0
    )
    assert mixed.incoming_density(energy, 55, gs, gp) == pytest.approx(
        trace / 4, rel=3e-11, abs=0
    )


def test_pure_p_width_compatibility_and_massless_limit() -> None:
    energies = [0, 110, np.nextafter(110, np.inf), 250, 1000]
    np.testing.assert_allclose(
        mixed.dark_width(energies, 55, 0, 0.3),
        partial_width(energies, 0.3, 55),
        rtol=3e-16,
        atol=0,
    )
    assert mixed.dark_width(250, 0, 0.3, 0.4) == pytest.approx(250 * 0.25 / (8 * np.pi))
    assert mixed.incoming_density(0, 0, 1, 1) == 0


@pytest.mark.parametrize(("gs", "gp"), [(0.3, 0), (0, 0.4), (0.3, -0.4)])
@pytest.mark.parametrize(
    ("energy", "mx", "ma"),
    [(310, 147, 112), (500, 147, 112), (1000, 80, 170), (200.001, 100, 100)],
)
def test_pair_rate_against_explicit_external_spinors(
    energy: float, mx: float, ma: float, gs: float, gp: float
) -> None:
    # Independent direct-angle quadrature of uncontracted 4x4 exchange matrices.
    assert mixed.pair_annihilation_rate(energy, mx, ma, gs, gp) == pytest.approx(
        pair_rate(energy, mx, ma, gs, gp), rel=3e-11, abs=0
    )


def test_mixed_s_wave_at_rest_and_signed_couplings() -> None:
    mx, ma, gs, gp = 147.0, 112.0, 0.3, 0.4
    ratio = (ma / mx) ** 2
    expected = (
        gs**2 * gp**2 * np.sqrt(1 - ratio) / (2 * np.pi * mx**2 * (2 - ratio) ** 2)
    )
    for scalar, pseudo in [(gs, gp), (-gs, gp), (gs, -gp), (-gs, -gp)]:
        assert mixed.pair_annihilation_rate(
            294, mx, ma, scalar, pseudo
        ) == pytest.approx(expected, rel=5e-15)
    assert expected == pytest.approx(pair_rate(294, mx, ma, gs, gp), rel=5e-15)
    assert mixed.pair_annihilation_rate(294, mx, ma, gs, 0) == 0
    assert mixed.pair_annihilation_rate(294, mx, ma, 0, gp) == 0
    assert np.isposinf(mixed.pair_cross_section(294, mx, ma, gs, gp))


def _rest_reference(mx: float, ma: float, gs: float, gp: float) -> float:
    """Evaluate the exact-rest analytic rate with stdlib 100-digit decimals."""
    with localcontext() as context:
        context.prec = 100
        m, a, scalar, pseudo = map(Decimal, (mx, ma, gs, gp))
        pi = Decimal(
            "3.141592653589793238462643383279502884197169399375105820974944592307816406286"
        )
        ratio = a**2 / m**2
        return float(
            scalar**2
            * pseudo**2
            * (1 - ratio).sqrt()
            / (2 * pi * m**2 * (2 - ratio) ** 2)
        )


@pytest.mark.parametrize(
    ("mx", "gs", "gp"),
    [
        (1e-20, 1e-162, 0.4),
        (1e-20, 1e-160, 0.4),
        (1e-170, 1e-162, 1e-162),
        (1e300, 1e162, 0.4),
        (1e300, 1e162, 1e162),
    ],
)
def test_exact_rest_mixed_rate_avoids_intermediate_underflow_and_overflow(
    mx: float, gs: float, gp: float
) -> None:
    ma = 0.7 * mx
    expected = _rest_reference(mx, ma, gs, gp)
    actual = mixed.pair_annihilation_rate(2 * mx, mx, ma, gs, gp)
    # Decimal reference uses exact binary inputs and no intermediate binary
    # products. The absolute budget is two subnormal ulps at the smallest
    # result; normal results are controlled by 2e-15 relative roundoff.
    np.testing.assert_allclose(
        actual, expected, rtol=2e-15, atol=2 * np.nextafter(0.0, 1.0)
    )
    assert actual > 0
    assert np.isposinf(mixed.pair_cross_section(2 * mx, mx, ma, gs, gp))


def test_exact_rest_broadcasting_zero_couplings_and_open_neighbors() -> None:
    mx, ma = 1e-20, 0.7e-20
    scalar = np.array([0, 1e-162, -1e-160])
    actual = mixed.pair_annihilation_rate(2 * mx, mx, ma, scalar, 0.4)
    expected = [_rest_reference(mx, ma, gs, 0.4) for gs in scalar]
    np.testing.assert_allclose(actual, expected, rtol=2e-15, atol=0)
    for gs, rate in zip(scalar, actual, strict=True):
        assert rate == mixed.pair_annihilation_rate(2 * mx, mx, ma, gs, 0.4)
    assert mixed.pair_annihilation_rate(2 * mx, mx, ma, 1e300, 0) == 0
    energy = np.array([np.nextafter(294.0, 0), 294.0, np.nextafter(294.0, np.inf)])
    neighbor = mixed.pair_annihilation_rate(energy, 147, 112, 0.3, 0.4)
    assert neighbor[0] == 0
    # The first open increment differs from the analytic s wave by O(ulp).
    np.testing.assert_allclose(
        neighbor[1:], _rest_reference(147, 112, 0.3, 0.4), rtol=5e-15, atol=0
    )


@pytest.mark.parametrize(
    ("mass_scale", "coupling_scale"),
    [(1e-100, 1e-120), (1e-200, 1e-160), (1e300, 1e150)],
)
def test_open_pair_dimensional_scaling_from_independent_spinors(
    mass_scale: float, coupling_scale: float
) -> None:
    reference = pair_rate(3, 1, 0.7, 1, 1)
    assert reference == pytest.approx(0.02090501006803716, rel=5e-15, abs=0)
    with localcontext() as context:
        context.prec = 100
        expected = float(
            Decimal(float(reference))
            * Decimal(coupling_scale) ** 4
            / Decimal(mass_scale) ** 2
        )
    actual = mixed.pair_annihilation_rate(
        3 * mass_scale, mass_scale, 0.7 * mass_scale, coupling_scale, coupling_scale
    )
    # Independent external-spinor rate at ordinary kinematics, scaled by
    # the exact g^4/m^2 dimensional law. Decimal products avoid repeating
    # binary underflow/overflow; 3e-14 covers scaled-input rounding.
    assert actual == pytest.approx(expected, rel=3e-14, abs=0)


@pytest.mark.parametrize(
    ("mass_scale", "coupling_scale"),
    [(1e-100, 1e-120), (1e-200, 1e-160), (1e300, 1e150)],
)
def test_scaled_rest_and_first_open_continuity(
    mass_scale: float, coupling_scale: float
) -> None:
    mx, ma = mass_scale, 0.7 * mass_scale
    gs, gp = 0.3 * coupling_scale, 0.4 * coupling_scale
    energy = np.array([2 * mx, np.nextafter(2 * mx, np.inf)])
    expected = _rest_reference(mx, ma, gs, gp)
    # The distinct exact-rest and open quadrature paths agree at the
    # nearest opening, up to roundoff and O(ulp) velocity corrections.
    np.testing.assert_allclose(
        mixed.pair_annihilation_rate(energy, mx, ma, gs, gp),
        expected,
        rtol=3e-14,
        atol=0,
    )


@pytest.mark.parametrize(("mx", "ma"), [(147.0, 112.0), (80.0, 170.0), (100.0, 100.0)])
def test_pure_p_overlap_with_independent_closed_form(mx: float, ma: float) -> None:
    edge = 2 * max(mx, ma)
    energies = np.array(
        [np.nextafter(edge, 0), edge, np.nextafter(edge, np.inf), edge * 1.01, edge * 3]
    )
    # Separate positive-series closed form: all three threshold orderings
    # and both flux conventions. The budget covers independent quadrature.
    for evaluated, closed in [
        (mixed.pair_annihilation_rate, _pair.annihilation_rate),
        (mixed.pair_cross_section, _pair.cross_section),
    ]:
        np.testing.assert_allclose(
            evaluated(energies, mx, ma, 0, 0.31),
            closed(energies, mx, ma, 0.31),
            rtol=3e-11,
            atol=0,
        )


@pytest.mark.parametrize("kind", ["scalar", "pseudo"])
def test_p_wave_coefficient_at_first_open_incoming_energy(kind: str) -> None:
    mx, ma, g = 147.0, 112.0, 0.31
    energy = np.nextafter(2 * mx, np.inf)
    f = 1 - (ma / mx) ** 2
    d = 1 + f
    if kind == "scalar":
        gs, gp = g, 0
        coefficient = g**4 * np.sqrt(f) * (d**2 - 2 * d * f / 3 + f**2 / 3)
        coefficient /= 8 * np.pi * mx**2 * d**4
    else:
        gs, gp = 0, g
        coefficient = g**4 * f**2.5 / (24 * np.pi * mx**2 * d**4)
    velocity_squared = 4 * (energy - 2 * mx) * (energy + 2 * mx) / energy**2
    # Higher-order velocity corrections are O(ulp); no fitted coefficient.
    assert mixed.pair_annihilation_rate(energy, mx, ma, gs, gp) == pytest.approx(
        coefficient * velocity_squared, rel=5e-15
    )


@pytest.mark.parametrize(("gs", "gp"), [(0.3, 0), (0, 0.4), (0.3, 0.4)])
@pytest.mark.parametrize(("mx", "ma"), [(147, 112), (80, 170), (100, 100)])
def test_threshold_neighbors_and_moller_conversion(
    gs: float, gp: float, mx: float, ma: float
) -> None:
    edge = float(2 * max(mx, ma))
    energies = np.array([np.nextafter(edge, 0), edge, np.nextafter(edge, np.inf)])
    rates = mixed.pair_annihilation_rate(energies, mx, ma, gs, gp)
    sigma = mixed.pair_cross_section(energies, mx, ma, gs, gp)
    assert rates[0] == sigma[0] == 0
    if ma >= mx:
        assert rates[1] == sigma[1] == 0
    assert rates[2] > 0 and np.isfinite(rates[2])
    velocity = (
        2 * np.sqrt((energies[2] - 2 * mx) * (energies[2] + 2 * mx)) / energies[2]
    )
    assert sigma[2] * velocity == pytest.approx(rates[2], rel=5e-16)


def test_broadcasting_and_float32_conversion() -> None:
    energy = np.array([[294], [310], [500]], dtype=np.float32)
    gs = np.array([0, 0.3], dtype=np.float32)
    actual = mixed.pair_cross_section(energy, np.float32(147), 112, gs, 0.4)
    expected = mixed.pair_cross_section(
        energy.astype(float), 147, 112, gs.astype(float), 0.4
    )
    np.testing.assert_array_equal(actual, expected)
    assert actual.shape == (3, 2)
    for i, q in enumerate(energy[:, 0]):
        for j, scalar in enumerate(gs):
            assert actual[i, j] == mixed.pair_cross_section(q, 147, 112, scalar, 0.4)
    assert isinstance(mixed.dark_width(250, 55, 0.3, 0.4), float)
    assert isinstance(mixed.incoming_density(250, 55, 0.3, 0.4), float)


def test_zero_couplings_and_unresolved_collinear_region() -> None:
    assert mixed.pair_annihilation_rate(1e30, 1, 1, 0, 0) == 0
    with pytest.raises(ValueError, match="Collinear"):
        mixed.pair_annihilation_rate(1e30, 1, 1, 0.3, 0.4)
    assert mixed.cross_section_from_rate(110, 55, 0) == 0
    assert mixed.cross_section_from_rate(109, 55, 1) == 0
    assert np.isposinf(mixed.cross_section_from_rate(110, 55, 1))
    assert np.isposinf(mixed.cross_section_from_rate(120, 55, np.inf))


@pytest.mark.parametrize("bad", [True, "1", 1j, np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("index", range(5))
def test_invalid_pair_inputs(bad: object, index: int) -> None:
    args = [310, 147, 112, 0.3, 0.4]
    args[index] = bad
    with pytest.raises(ValueError):
        mixed.pair_annihilation_rate(*args)


@pytest.mark.parametrize("args", [(-1, 1, 1, 1, 1), (4, 0, 1, 1, 1), (4, 1, 0, 1, 1)])
def test_negative_energy_and_zero_pair_masses(args: tuple[float, ...]) -> None:
    with pytest.raises(ValueError):
        mixed.pair_annihilation_rate(*args)


@pytest.mark.parametrize("rate", [-1, -np.inf, np.nan, True, "1", 1j])
def test_invalid_flux_inputs(rate: object) -> None:
    with pytest.raises(ValueError):
        mixed.cross_section_from_rate(250, 55, rate)


@pytest.mark.parametrize(
    ("point", "expected"),
    [
        (
            (294.0, 147.0, 112.0, 0.3, 0.4),
            0.00000003409125869213137170927140028836146405996739999511934826,
        ),
        (
            (310.0, 147.0, 112.0, 0.3, 0.0),
            0.000000001326678528683240113531439348850135384657534640536243807,
        ),
        (
            (310.0, 147.0, 112.0, 0.3, 0.4),
            0.00000002997574797306366382772949702305870834334526112762625882,
        ),
        (
            (294.00000000000006, 147.0, 112.0, 0.3, 0.0),
            6.170222246443973974030884395342135007323843362041367268e-24,
        ),
        (
            (294.00000000000006, 147.0, 112.0, 0.0, 0.4),
            6.822709830364406955076575906317620115988300672795051956e-25,
        ),
        (
            (294.00000000000006, 147.0, 112.0, 0.3, 0.4),
            0.00000003409125869213135602430740876014317640639478190754232026,
        ),
        (
            (340.00000000000006, 80.0, 170.0, 0.3, 0.0),
            0.0000000000000001406338120658114635923121402370085784161573078659824216,
        ),
        (
            (340.00000000000006, 80.0, 170.0, 0.0, 0.4),
            3.985903007564054933590965630418723424056573653722995625e-47,
        ),
        (
            (340.00000000000006, 80.0, 170.0, 0.3, 0.4),
            0.0000000000000004617650451484348207434828274508779222960267281817975182,
        ),
        (
            (200.00000000000003, 100.0, 100.0, 0.3, 0.0),
            6.177040420159061827436544371312641999082853692936528686e-31,
        ),
        (
            (200.00000000000003, 100.0, 100.0, 0.0, 0.4),
            5.256716130156360656474957499643143050568041142065348477e-62,
        ),
        (
            (200.00000000000003, 100.0, 100.0, 0.3, 0.4),
            0.000000000000003863738463122342179202290634695167790546981678406452776,
        ),
        (
            (1000000.0, 1.0, 0.7, 0.3, 0.4),
            0.00000000000003186956021189377921516160593626997643986015890523822792,
        ),
    ],
)
def test_high_precision_external_spinor_pins(
    point: tuple[float, ...], expected: float
) -> None:
    # Sixty-digit explicit spinors with coherent t/u matrices, integrated in
    # direct cosine intervals that resolve the forward peak. Exact binary64
    # inputs distinguish threshold cancellation from decimal-card rounding.
    # The budget covers transformed quadrature and float64 arithmetic.
    assert mixed.pair_annihilation_rate(*point) == pytest.approx(
        expected, rel=5e-13, abs=0
    )


@pytest.mark.parametrize("function", [mixed.dark_width, mixed.incoming_density])
@pytest.mark.parametrize("bad", [True, "1", 1j, np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("index", range(4))
def test_invalid_elementary_inputs(function: Callable, bad: object, index: int) -> None:
    args = [250, 55, 0.3, 0.4]
    args[index] = bad
    with pytest.raises(ValueError):
        function(*args)

"""Leptonic pseudoscalar widths, spin normalization, and threshold contracts."""

import numpy as np
import pytest
from leptonic_spinor_oracle import (
    oracle_rate,
    oracle_width,
    pair_trace,
)

from hazma.parameters import electron_mass, muon_mass
from hazma.pseudo_scalar_mediator._rates import (
    annihilation_rate,
    cross_section,
    leptonic_widths,
    partial_width,
)

CARD = dict(mediator_mass=250.0, dm_mass=55.0, g_chi=0.2, g_e=0.008, g_mu=-0.025)


def test_widths_match_independent_decay_spin_sum_and_conserve_total() -> None:
    widths = leptonic_widths(**CARD)
    for key, coupling, mass in (
        ("e e", CARD["g_e"], electron_mass),
        ("mu mu", CARD["g_mu"], muon_mass),
        ("chi chi", CARD["g_chi"], CARD["dm_mass"]),
    ):
        # Four-by-four complex traces and elementary phase space agree to roundoff.
        assert widths[key] == pytest.approx(
            oracle_width(250, coupling, mass), rel=3e-15
        )
    assert widths["total"] == sum(widths[k] for k in ("e e", "mu mu", "chi chi"))
    assert sum(
        widths[k] / widths["total"] for k in ("e e", "mu mu", "chi chi")
    ) == pytest.approx(1)


@pytest.mark.parametrize("mass", [0.0, electron_mass, 55.0, muon_mass])
def test_explicit_dirac_trace_normalization(mass: float) -> None:
    # Traces include all final spins; initial-state averaging divides by four.
    assert pair_trace(250, mass) == pytest.approx(2 * 250**2, rel=2e-15)


@pytest.mark.parametrize(
    ("lepton_mass", "coupling"), [(electron_mass, 0.008), (muon_mass, -0.025)]
)
def test_rate_against_independent_spin_sum_off_pole_and_on_pole(
    lepton_mass: float, coupling: float
) -> None:
    width = sum(
        oracle_width(250, g, m)
        for g, m in [(0.2, 55), (0.008, electron_mass), (-0.025, muon_mass)]
    )
    energies = np.array([110.0, 120.0, 211.316749, 220.0, 249.99, 250.0, 250.01, 300.0])
    actual = annihilation_rate(energies, 55, 250, 0.2, coupling, lepton_mass, width)
    expected = [
        oracle_rate(e, 55, 250, 0.2, coupling, lepton_mass, width) for e in energies
    ]
    # The matrix oracle forms s-M^2 directly; pole-neighbor cancellation sets this budget.
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=0)
    assert (
        annihilation_rate(250, 55, 250, -0.2, -coupling, lepton_mass, width)
        == actual[5]
    )


def test_incoming_threshold_and_cross_section_flux() -> None:
    width = leptonic_widths(**CARD)["total"]
    energies = np.array(
        [np.nextafter(110.0, 0), 110.0, np.nextafter(110.0, np.inf), 120.0]
    )
    rate = annihilation_rate(energies, 55, 250, 0.2, 0.008, electron_mass, width)
    sigma = cross_section(energies, 55, 250, 0.2, 0.008, electron_mass, width)
    assert rate[0] == sigma[0] == 0
    assert rate[1] > 0 and np.isfinite(rate[1]) and np.isinf(sigma[1])
    # Same factorized beta avoids cancellation one ulp above the incoming edge.
    excess = (energies[2:] - 110) / energies[2:]
    beta = np.sqrt(excess * (2 - excess))
    np.testing.assert_allclose(sigma[2:] * 2 * beta, rate[2:], rtol=3e-16)


def test_outgoing_threshold_and_equal_mass_zero() -> None:
    threshold = 2 * muon_mass
    energies = [np.nextafter(threshold, 0), threshold, np.nextafter(threshold, np.inf)]
    result = annihilation_rate(energies, 55, 250, 0.2, -0.025, muon_mass, 0.36)
    assert result[0] == result[1] == 0 and result[2] > 0
    assert partial_width(threshold, 0.2, muon_mass) == 0
    # Exact binary64 energies are also used by the momentum-space oracle.
    # This checks relative accuracy at the first representable open energy.
    assert result[2] == pytest.approx(
        oracle_rate(energies[2], 55, 250, 0.2, -0.025, muon_mass, 0.36),
        rel=3e-15,
    )
    assert partial_width(energies[2], 0.2, muon_mass) == pytest.approx(
        oracle_width(energies[2], 0.2, muon_mass), rel=3e-15
    )
    assert cross_section(threshold, muon_mass, 250, 0.2, 0.2, muon_mass, 0.36) == 0


def test_massless_limit_and_closed_widths() -> None:
    assert partial_width(250, -0.2, 0) == pytest.approx(
        0.04 * 250 / (8 * np.pi), rel=2e-15
    )
    np.testing.assert_array_equal(partial_width([0, 1, 2], 1, 1), 0)
    assert annihilation_rate(0, 0, 250, 1, 1, 0, 0) == 0


def test_zero_couplings_and_closed_channels_mask_singular_pole() -> None:
    with np.errstate(all="raise"):
        assert annihilation_rate(250, 55, 250, 0, 1, 0, 0) == 0
        assert cross_section(250, 125, 250, 1, 0, 0, 0) == 0
        assert annihilation_rate(250, 55, 250, 1, 1, 125, 0) == 0
        assert cross_section(250, 126, 250, 1, 1, 0, 0) == 0
    assert np.isinf(annihilation_rate(250, 55, 250, 1, 1, 0, 0))


def test_broadcasting_scalar_parity_and_integer_arrays() -> None:
    widths = leptonic_widths(250, np.array([[55], [130]]), 0.2, [0.008, 0], -0.025)
    assert all(np.shape(w) == (2, 2) for w in widths.values())
    assert widths["chi chi"][1, 0] == 0
    energy = np.array([[110], [250]])
    result = annihilation_rate(energy, 55, 250, 0.2, [0.008, 0], electron_mass, 0.36)
    assert result.shape == (2, 2) and result.dtype == float
    for i in range(2):
        for j, g in enumerate([0.008, 0]):
            assert result[i, j] == annihilation_rate(
                int(energy[i, 0]), 55, 250, 0.2, g, electron_mass, 0.36
            )
    assert isinstance(partial_width(250, 0.2, 55), float)
    assert isinstance(
        cross_section(120, 55, 250, 0.2, 0.008, electron_mass, 0.36), float
    )


@pytest.mark.parametrize(
    "bad", [np.nan, np.inf, -np.inf, 1j, [0.0, np.nan], "250", True]
)
@pytest.mark.parametrize("index", range(7))
def test_invalid_rate_inputs(bad: object, index: int) -> None:
    args = [250, 55, 250, 0.2, 0.008, electron_mass, 0.36]
    args[index] = bad
    with pytest.raises(ValueError):
        annihilation_rate(*args)
    with pytest.raises(ValueError):
        cross_section(*args)


@pytest.mark.parametrize("index", [0, 1, 2, 5, 6])
def test_negative_energies_masses_and_width(index: int) -> None:
    args = [250, 55, 250, 0.2, 0.008, electron_mass, 0.36]
    args[index] = -1
    with pytest.raises(ValueError):
        annihilation_rate(*args)


@pytest.mark.parametrize("args", [(-1, 1, 1), (1, np.nan, 1), (1, 1, -1), (1, 1j, 1)])
def test_invalid_width_inputs(args: tuple[object, ...]) -> None:
    with pytest.raises(ValueError):
        partial_width(*args)
    with pytest.raises(ValueError):
        leptonic_widths(0, 55, 0.2, 0.008, -0.025)


def test_pinned_card_values() -> None:
    # Independent 60-digit mpmath evaluation, using decimal card masses and
    # the trace-derived two-body expressions. The 3e-15 budget covers float64
    # arithmetic and decimal-to-binary conversion, without threshold cancellation.
    widths = leptonic_widths(**CARD)
    np.testing.assert_allclose(
        [widths[k] for k in ("e e", "mu mu", "chi chi", "total")],
        [
            0.000636614452853968370933931871053,
            0.00332201242079668472851021363106,
            0.357301961076825874198582846146,
            0.361260587950476527298026991648,
        ],
        rtol=3e-15,
        atol=0,
    )
    energies = [110, 220, 250, 300]
    np.testing.assert_allclose(
        annihilation_rate(
            energies, 55, 250, 0.2, 0.008, electron_mass, widths["total"]
        ),
        [
            4.8518153411616046874708e-13,
            2.4796177576144509540269e-11,
            7.8046837137835082121463e-7,
            1.2121881191341491127227e-11,
        ],
        rtol=3e-15,
        atol=0,
    )
    np.testing.assert_allclose(
        annihilation_rate(energies, 55, 250, 0.2, -0.025, muon_mass, widths["total"]),
        [
            0,
            6.7360627715476344267558e-11,
            4.0726779169630020489498e-6,
            8.4026668317242915539239e-11,
        ],
        rtol=3e-15,
        atol=0,
    )


def test_underflowing_couplings_at_zero_width_pole_remain_defined() -> None:
    # The numerator can underflow even though both physical couplings are nonzero.
    with np.errstate(invalid="raise"):
        assert np.isinf(annihilation_rate(250, 55, 250, 1e-200, 1e-200, 0, 0))
        assert cross_section(250, 125, 250, 1e-200, 0, 0, 0) == 0


@pytest.mark.parametrize(
    ("coupling", "mass", "pinned_width"),
    [
        (0.008, electron_mass, 0.000636614452853968370933931871053),
        (-0.025, muon_mass, 0.00332201242079668472851021363106),
    ],
)
def test_on_pole_cross_section_from_independent_width_branching_relation(
    coupling: float,
    mass: float,
    pinned_width: float,
) -> None:
    # A spin-zero resonance has (2J+1)/[(2s_chi+1)^2] = 1/4.
    # The Breit-Wigner flux relation on shell is pi/k_chi^2 B_chi B_l,
    # or 4 pi B_chi B_l / (s beta_chi^2), independently of sigma*v.
    # Widths are independent 60-digit pins, not production width evaluations.
    invisible = 0.357301961076825874198582846146
    total = 0.361260587950476527298026991648
    momentum_squared = 250.0**2 / 4 - 55.0**2
    expected = np.pi / momentum_squared * invisible * pinned_width / total**2
    actual = cross_section(250, 55, 250, 0.2, coupling, mass, total)
    # Decimal-to-float conversion and the independent phase-space algebra
    # contribute only float64 roundoff at this point away from thresholds.
    assert actual == pytest.approx(expected, rel=3e-15)


@pytest.mark.parametrize("dm_mass", [55.0, 125.0])
def test_open_cross_section_at_zero_width_pole(dm_mass: float) -> None:
    # Includes coincidence of incoming threshold and mediator pole.
    with np.errstate(invalid="raise"):
        assert np.isposinf(
            cross_section(250, dm_mass, 250, 0.2, 0.008, electron_mass, 0)
        )


@pytest.mark.parametrize("scalar", [False, True])
def test_float32_cross_section_matches_validated_float64_inputs(scalar: bool) -> None:
    energies = np.array([110.001, 120.3, 250.1], dtype=np.float32)
    cme = energies[0] if scalar else energies
    mass = np.float32(55.0001)
    actual = cross_section(cme, mass, 250, 0.2, 0.008, electron_mass, 0.36)
    expected = cross_section(
        np.asarray(cme, dtype=float), float(mass), 250, 0.2, 0.008, electron_mass, 0.36
    )
    # Validation promises the same float64 arithmetic for identical input
    # values; retaining float32 in the flux beta violates that contract.
    np.testing.assert_array_equal(actual, expected)

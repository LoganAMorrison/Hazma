"""UV charge anomalies, neutral matching and the named mediator cards."""

import math
from dataclasses import FrozenInstanceError
from fractions import Fraction

import numpy as np
import pytest
from scipy.integrate import quad

from hazma import parameters
from hazma._core import axial_vector_mediator as _uv
from hazma.axial_vector_mediator import (
    AnomalyReport,
    GenerationCharges,
    UVModelCard,
    minimal_h1h2s_bounds,
)

_SECLUDED_COUPLING = 2.9713515625e-5
_METADATA = {"qcd_scheme": "tree", "scale_mev": 1000.0}
_ZERO = GenerationCharges(0.0, 0.0, 0.0, 0.0, 0.0)


def test_vector_axial_charge_conversion_checks_left_doublets() -> None:
    charges = GenerationCharges.from_vector_axial(
        (0.5, 0.375, 0.75, 0.5), (0.25, 0.125, 0.125, -0.125)
    )
    assert charges == GenerationCharges(0.25, 0.75, 0.5, 0.625, 0.875, 0.375)
    with pytest.raises(ValueError, match="same left charge"):
        GenerationCharges.from_vector_axial((1.0, 0.0, 0.0, 0.0), (0.0,) * 4)


def test_generic_anomaly_report_counts_right_handed_and_dark_fermions() -> None:
    kwargs = {
        **_METADATA,
        "provenance": "anomaly normalization test",
        "generations": (GenerationCharges(0.0, 1.0, 0.0, 0.0, 0.0), _ZERO, _ZERO),
        "gauge_coupling": 0.1,
        "mediator_mass": 75.0,
        "dark_charges": (1.0, -1.0),
    }
    with pytest.warns(UserWarning, match="Anomalous U"):
        card = UVModelCard.from_charges(**kwargs)
    # One right-handed color triplet with Y=2/3, and a chiral dark singlet.
    expected = (-0.5, 0.0, -4.0 / 3.0, -2.0, -1.0, -1.0)
    report = card.anomaly_report
    observed = (
        report.su3_su3_x,
        report.su2_su2_x,
        report.y_y_x,
        report.y_x_x,
        report.x_x_x,
        report.gravity_x,
    )
    assert observed == pytest.approx(expected, rel=1e-14, abs=0.0)
    assert not report.is_anomaly_free
    with pytest.raises(ValueError, match="Anomalous U"):
        UVModelCard.from_charges(**kwargs, strict=True)


def test_dark_spectator_cancels_cubic_and_gravitational_anomalies() -> None:
    kwargs = {
        **_METADATA,
        "provenance": "charge reversal",
        "generations": (_ZERO,) * 3,
        "gauge_coupling": 0.2,
        "mediator_mass": 100.0,
        "dark_charges": (0.3, -0.7),
    }
    with pytest.raises(ValueError, match="Anomalous U"):
        UVModelCard.from_charges(**kwargs, strict=True)
    card = UVModelCard.from_charges(**kwargs, spectators=((-0.7, 0.3),), strict=True)
    assert card.anomaly_report == AnomalyReport(*(0.0,) * 6)


@pytest.mark.parametrize(
    ("scale", "cubic"), [(1.0, -6.0), (1e-150, None), (1e150, None)]
)
def test_anomaly_status_survives_gauge_charge_rescaling(
    scale: float, cubic: float | None
) -> None:
    kwargs = {
        **_METADATA,
        "provenance": "charge rescaling",
        "generations": (_ZERO,) * 3,
        "gauge_coupling": 0.1 / scale,
        "mediator_mass": 75.0,
        "dark_charges": (scale, 0.0),
        "spectators": ((scale, 2.0 * scale),),
    }
    message = (
        "Anomalous U" if cubic is not None else "cancellation could not be verified"
    )
    with pytest.raises(ValueError, match=message):
        UVModelCard.from_charges(**kwargs, strict=True)
    with pytest.warns(UserWarning, match=message) as caught:
        card = UVModelCard.from_charges(**kwargs)
    assert card.dark_vector == pytest.approx(0.05, rel=1e-15)
    assert card.dark_axial == pytest.approx(-0.05, rel=1e-15)
    assert card.anomaly_report == AnomalyReport(0.0, 0.0, 0.0, 0.0, cubic, 0.0)
    assert not card.anomaly_report.is_anomaly_free
    if cubic is None:
        assert "Exact nonzero coefficients outside the float range" in str(
            caught[0].message
        )

    kwargs["spectators"] = ((0.0, scale),)
    canceled = UVModelCard.from_charges(**kwargs, strict=True)
    assert canceled.anomaly_report == AnomalyReport(*(0.0,) * 6)
    assert canceled.anomaly_report.is_anomaly_free


def test_dark_anomaly_survives_neutral_spectator_and_spectator_order() -> None:
    kwargs = {
        **_METADATA,
        "provenance": "neutral spectator hierarchy",
        "generations": (_ZERO,) * 3,
        "gauge_coupling": 1e-7,
        "mediator_mass": 75.0,
        "dark_charges": (1.0, 0.0),
    }
    neutral = (1e6, 1e6)
    anomalous = (1.0, 2.0)
    for spectators in ((anomalous,), (neutral, anomalous), (anomalous, neutral)):
        with pytest.raises(ValueError, match="Anomalous U"):
            UVModelCard.from_charges(**kwargs, spectators=spectators, strict=True)
        with pytest.warns(UserWarning, match="Anomalous U"):
            card = UVModelCard.from_charges(**kwargs, spectators=spectators)
        assert card.anomaly_report == AnomalyReport(0.0, 0.0, 0.0, 0.0, -6.0, 0.0)


def test_visible_cubic_anomaly_survives_reversed_dark_pair() -> None:
    # All-left-handed gravity sum cancels. For the cubic anomaly the
    # visible residual is -3 - [(-2)^3 + (-2)^3 + 1^3] = +12.
    generations = tuple(
        GenerationCharges(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, -1.0, -1.0, z)
        for z in (-2.0, -2.0, 1.0)
    )
    kwargs = {
        **_METADATA,
        "provenance": "reversed dark pair hierarchy",
        "generations": generations,
        "gauge_coupling": 1e-6,
        "mediator_mass": 75.0,
    }
    dark = 1e6
    for options in (
        {},
        {"dark_charges": (dark, -dark), "spectators": ((-dark, dark),)},
    ):
        with pytest.raises(ValueError, match="Anomalous U"):
            UVModelCard.from_charges(**kwargs, **options, strict=True)
        with pytest.warns(UserWarning, match="Anomalous U"):
            card = UVModelCard.from_charges(**kwargs, **options)
        expected_cubic = 12.0
        assert card.anomaly_report.x_x_x == expected_cubic
        assert card.anomaly_report.gravity_x == 0.0
        # Binary 1/3 is slightly below exact 1/3. The supplied values have
        # tiny SU(2) and Y²X residuals as well as the pinned cubic +12.
        expected = _exact_anomalies(tuple(gen._row() for gen in generations), ())
        assert card.anomaly_report == AnomalyReport(*expected)


def test_distinct_generations_build_with_width_override_and_keep_rcht_guard() -> None:
    # Binary-fraction charges and zero mixing make the matched vector and
    # axial quark coefficients independently exact.
    with pytest.warns(UserWarning, match="Anomalous U"):
        card = UVModelCard.from_charges(
            **_METADATA,
            provenance="distinct flavor mapping",
            generations=(
                GenerationCharges(0.5, 1.25, -0.25, 0.125, -0.375),
                GenerationCharges(-0.25, 0.75, 0.125, -0.375, 0.125),
                GenerationCharges(0.75, -0.5, 0.25, 0.625, -0.125),
            ),
            gauge_coupling=0.25,
            mediator_mass=500.0,
            dark_charges=(1.0, -1.0),
        )
    with pytest.raises(ValueError, match=r"unmodeled hadronic.*pi pi pi0"):
        card.build_model(100.0, theory="rcht")

    override = 0.125
    model = card.build_model(100.0, theory="rcht", width=override)
    assert model.width_v == override
    assert (model.gvuu, model.gvdd, model.gvss) == (0.21875, 0.03125, -0.015625)
    assert (model.quarks.gau, model.quarks.gad, model.quarks.gas) == (
        0.09375,
        -0.09375,
        0.046875,
    )
    charm_axial = 0.125
    assert model.gacc == charm_axial
    assert (model.leptons.gnue, model.leptons.gnumu, model.leptons.gnutau) == (
        0.03125,
        -0.09375,
        0.15625,
    )
    with pytest.raises(ValueError, match=r"unmodeled hadronic.*pi pi pi0"):
        model.partial_widths()
    with pytest.raises(ValueError, match="pi pi pi0"):
        model.annihilation_sigma_v(500.0)


def test_neutral_mapping_matches_direct_kinetic_eigensystem() -> None:
    # Work in the (B, W3, X) gauge basis and diagonalize the full
    # generalized mass problem independently of the rotated Rust formula.
    gnew, epsilon, zh, mass = 0.2, 0.08, 0.14, 0.91 * parameters.zboson_mass
    sw2 = parameters.sin_theta_weak_sqrd
    electric = math.sqrt(4.0 * math.pi * parameters.alpha_em)
    gw = electric / math.sqrt(sw2)
    gy = electric / math.sqrt(1.0 - sw2)
    gz = math.hypot(gw, gy)
    z_mass = parameters.zboson_mass
    vev = 2.0 * z_mass / gz
    canonical_x = math.sqrt(1.0 - epsilon**2)
    # Tune the singlet mass so the lower massive eigenvalue equals mass².
    effective_x = (2.0 * gnew * zh + epsilon * gy) / canonical_x
    mixing = vev**2 * gz * effective_x / 4.0
    singlet_squared = canonical_x**2 * (
        mass**2 + mixing**2 / (z_mass**2 - mass**2) - vev**2 * effective_x**2 / 4.0
    )
    kinetic = np.array([[1.0, 0.0, epsilon], [0.0, 1.0, 0.0], [epsilon, 0.0, 1.0]])
    transform = np.linalg.inv(np.linalg.cholesky(kinetic))
    h = np.array([-gy, gw, 2.0 * gnew * zh])
    mass_squared = vev**2 / 4.0 * np.outer(h, h) + np.diag([0.0, 0.0, singlet_squared])
    eigenvalues, eigenvectors = np.linalg.eigh(transform @ mass_squared @ transform.T)
    assert eigenvalues[1] == pytest.approx(mass**2, rel=5e-15)
    light = transform.T @ eigenvectors[:, 1]
    if light[2] < 0.0:
        light = -light

    with pytest.warns(UserWarning, match="Anomalous U"):
        card = UVModelCard.from_charges(
            **_METADATA,
            provenance="independent neutral mixing oracle",
            generations=(GenerationCharges(0.3, 0.1, 0.2, -0.5, -0.4),) * 3,
            gauge_coupling=gnew,
            mediator_mass=mass,
            kinetic_mixing=epsilon,
            doublet_average=zh,
            dark_charges=(0.3, 0.1),
        )
    up_left = np.dot([-gy / 6.0, -gw / 2.0, gnew * 0.3], light)
    up_right = np.dot([-2.0 * gy / 3.0, 0.0, gnew * 0.1], light)
    neutrino_left = np.dot([gy / 2.0, -gw / 2.0, -gnew * 0.5], light)
    assert card.quark_vector[0] == pytest.approx((up_left + up_right) / 2.0, rel=2e-13)
    assert card.quarks.gau == pytest.approx((up_right - up_left) / 2.0, rel=2e-13)
    assert card.leptons.gnue == pytest.approx(neutrino_left, rel=2e-13)
    assert card.dark_axial == pytest.approx(-0.1 * gnew * light[2], rel=2e-13)


def test_near_degenerate_mixing_approaches_the_z_limit() -> None:
    mass = math.nextafter(parameters.zboson_mass, 0.0)
    card = UVModelCard.from_charges(
        **_METADATA,
        provenance="near-degenerate limit",
        generations=(_ZERO,) * 3,
        gauge_coupling=0.2,
        mediator_mass=mass,
        doublet_average=1.0,
        strict=True,
    )
    sw2 = parameters.sin_theta_weak_sqrd
    gz = math.sqrt(4.0 * math.pi * parameters.alpha_em / (sw2 * (1.0 - sw2)))
    # A fixed nonzero off-diagonal term and vanishing Z-row gap select -Z.
    assert card.quarks.gau == pytest.approx(-gz / 4.0, rel=3e-15)


def test_single_doublet_suppresses_axial_couplings_at_small_mass() -> None:
    kwargs = {
        **_METADATA,
        "quark_doublet_charge": 0.25,
        "lepton_doublet_charge": -0.75,
        "higgs_charge": 1.0,
        "gauge_coupling": 0.001,
        "kinetic_mixing": 1e-4,
        "strict": True,
    }
    with pytest.warns(UserWarning, match="single Higgs doublet"):
        low = UVModelCard.single_doublet(**kwargs, mediator_mass=250.0)
    with pytest.warns(UserWarning, match="single Higgs doublet"):
        high = UVModelCard.single_doublet(**kwargs, mediator_mass=500.0)
    with pytest.warns(UserWarning, match="single Higgs doublet"):
        tiny = UVModelCard.single_doublet(**kwargs, mediator_mass=1e-9)
    assert low.anomaly_report.is_anomaly_free
    # The first neglected term in the ratio is O(M²/M_Z²).
    assert high.quarks.gau / low.quarks.gau == pytest.approx(4.0, rel=3e-5)
    assert tiny.quarks.gau / low.quarks.gau == pytest.approx(
        (1e-9 / 250.0) ** 2, rel=1e-5
    )
    assert low.quarks.gau == -low.quarks.gad


def test_type_i_alignment_and_phase_locking_are_separate() -> None:
    card = UVModelCard.hypercharge_aligned(
        **_METADATA, gauge_coupling=0.002, mediator_mass=2500.0, dark_axial=-1.0
    )
    assert card.anomaly_report.is_anomaly_free
    assert card.quark_vector == pytest.approx(
        (1.0 / 600.0, -1.0 / 3000.0, -1.0 / 3000.0)
    )
    assert (card.quarks.gau, card.quarks.gad, card.quarks.gas) == pytest.approx(
        (0.001, -0.001, -0.001)
    )
    assert card.leptons.gaee == pytest.approx(-0.001)
    assert card.leptons.gnue == pytest.approx(-0.002)
    bounds = minimal_h1h2s_bounds(card.mediator_mass, card.quarks.gau, card.dark_axial)
    assert not bounds.within_mass_relation
    # Eq. uv-massrel evaluated independently, with tolerance for the
    # order of floating-point arithmetic in the analytic expression.
    assert bounds.minimum_mediator_mass == pytest.approx(15565.034552848421, rel=2e-14)
    assert bounds.maximum_dark_axial == pytest.approx(0.026771834119694245, rel=2e-14)
    reference = minimal_h1h2s_bounds(
        card.mediator_mass, card.quarks.gau, card.dark_axial, electroweak_vev=246e3
    )
    assert reference.minimum_mediator_mass == pytest.approx(
        15550.624939210644, rel=2e-14
    )
    assert reference.maximum_dark_axial == pytest.approx(
        0.026819617952277084, rel=2e-14
    )
    assert minimal_h1h2s_bounds(2500.0, 0.001, 0.01).within_mass_relation
    assert not minimal_h1h2s_bounds(2500.0, 0.001, 0.001).within_mass_relation


def _secluded_card() -> UVModelCard:
    return UVModelCard.secluded_lmu_ltau(
        **_METADATA,
        mediator_mass=75.0,
        visible_coupling=_SECLUDED_COUPLING,
        dark_axial=0.00760666,
    )


def test_secluded_loop_matches_reference_and_active_neutrino_charges() -> None:
    card = _secluded_card()
    assert card.anomaly_report.is_anomaly_free
    assert card.leptons.gnumu == _SECLUDED_COUPLING
    assert card.leptons.gnutau == -_SECLUDED_COUPLING
    assert card.leptons.gnue == 0.0
    # Card constants differ slightly from the reference alpha and muon mass.
    assert card.leptons.gvee == pytest.approx(1.323116473027685e-7, rel=3e-5)
    epsilon, generations = _uv.uv_secluded_mixing(
        75.0, _SECLUDED_COUPLING, (105.6583755, 1776.86, 1.0 / 137.035999)
    )
    # The reference number from version6/axial_secluded/cmb_results.json
    # uses scipy adaptive quadrature on the original Feynman parameter.
    assert epsilon == pytest.approx(4.3692860640868245e-7, rel=2e-12)
    assert generations[0][4] == pytest.approx(1.323116473027685e-7, rel=2e-12)
    assert card.quark_vector[0] == pytest.approx(-2.0 * card.leptons.gvee / 3.0)
    assert card.quark_vector[1] == pytest.approx(card.leptons.gvee / 3.0)
    assert card.leptons.gvmumu == _SECLUDED_COUPLING + card.leptons.gvee
    assert card.leptons.gvtautau == -_SECLUDED_COUPLING + card.leptons.gvee
    # Match the leading electromagnetic coefficient in the pinned
    # hypercharge convention. The generic result also has a neutral
    # current term of relative order M_Z'^2 / M_Z^2.
    epsilon_gamma = card.photon_kinetic_mixing
    assert epsilon_gamma is not None
    converted = UVModelCard.from_charges(
        **_METADATA,
        provenance="light electromagnetic mixing conversion",
        generations=(_ZERO,) * 3,
        gauge_coupling=_SECLUDED_COUPLING,
        mediator_mass=card.mediator_mass,
        kinetic_mixing=-epsilon_gamma / parameters.cos_theta_weak,
        strict=True,
    )
    assert converted.leptons.gvee == pytest.approx(card.leptons.gvee, rel=2e-6)
    assert converted.quark_vector == pytest.approx(card.quark_vector, rel=2e-6)


def test_secluded_threshold_limit_and_card_validation() -> None:
    threshold = 2.0 * parameters.muon_mass
    kwargs = {**_METADATA, "visible_coupling": 0.01, "dark_axial": 0.2}
    with pytest.raises(ValueError, match="twice the muon mass"):
        UVModelCard.secluded_lmu_ltau(**kwargs, mediator_mass=threshold)
    card = UVModelCard.secluded_lmu_ltau(
        **kwargs, mediator_mass=math.nextafter(threshold, 0.0)
    )
    # At threshold the Feynman-parameter logarithm remains integrable.
    # This independent scipy integral uses the t=(2x-1) symmetry exactly.
    mu, tau = parameters.muon_mass, parameters.tau_mass
    loop = quad(
        lambda t: (1.0 - t**2)
        * (math.log((tau / mu) ** 2 - 1.0 + t**2) - 2.0 * math.log(t))
        / 4.0,
        0.0,
        1.0,
        epsabs=1e-12,
        epsrel=1e-12,
    )[0]
    expected = 2.0 * parameters.alpha_em * kwargs["visible_coupling"] * loop / math.pi
    assert card.leptons.gvee == pytest.approx(expected, rel=5e-8)
    with pytest.raises(FrozenInstanceError):
        card.dark_axial = 0.0
    with pytest.raises(ValueError, match="quark_axial"):
        minimal_h1h2s_bounds(2500.0, 0.0, 0.1)
    with pytest.raises(ValueError, match="below the unmixed Z"):
        UVModelCard.hypercharge_aligned(
            **_METADATA,
            gauge_coupling=0.002,
            mediator_mass=parameters.zboson_mass,
            dark_axial=0.001,
        )


def test_secluded_card_builds_model_with_reference_branching_fraction() -> None:
    card = _secluded_card()
    model = card.build_model(100.0, theory="chpt")
    assert model.quarks == card.quarks
    assert (model.gvuu, model.gvdd, model.gvss) == card.quark_vector
    assert model.gaxx == card.dark_axial
    widths = model.partial_widths()
    # The same small change in the loop inputs affects the squared width.
    assert widths["e e"] / widths["total"] == pytest.approx(
        1.9828024975557247e-5, rel=7e-5
    )


def _exact_anomalies(
    rows: tuple[tuple[float, ...], ...], singlets: tuple[tuple[float, float], ...]
) -> tuple[float | None, ...]:
    """Independent all-left-handed Weyl sum, including SM multiplicities."""
    # (multiplicity, hypercharge, SU3 index, SU2 index, chirality).
    fields = (
        (6, Fraction(1, 6), 1, Fraction(3, 2), 1),
        (3, Fraction(2, 3), Fraction(1, 2), 0, -1),
        (3, Fraction(-1, 3), Fraction(1, 2), 0, -1),
        (2, Fraction(-1, 2), 0, Fraction(1, 2), 1),
        (1, -1, 0, 0, -1),
        (1, 0, 0, 0, -1),
    )
    sums = [Fraction(0) for _ in range(6)]
    for row in rows:
        for value, (count, y, su3, su2, sign) in zip(row, fields, strict=True):
            x = Fraction(value)
            terms = (
                su3 * x,
                su2 * x,
                count * y**2 * x,
                count * y * x**2,
                count * x**3,
                count * x,
            )
            for column, term in enumerate(terms):
                sums[column] += sign * term
    for left, right in singlets:
        sums[4] += Fraction(left) ** 3 - Fraction(right) ** 3
        sums[5] += Fraction(left) - Fraction(right)
    converted = []
    for value in sums:
        try:
            result = float(value)
        except OverflowError:
            result = math.inf
        converted.append(
            result if math.isfinite(result) and (result != 0.0 or value == 0) else None
        )
    return tuple(converted)


def test_anomalies_match_exact_weyl_sum_on_heterogeneous_inputs() -> None:
    rng = np.random.default_rng(1212)
    for index in range(256):
        # Include non-dyadic decimal inputs, subnormal charges and cubes
        # beyond f64 range. Fraction(float) preserves each supplied bit.
        scales = np.array([1.0, 0.1, 1e-150, 1e150, 1e-310, 1e6])
        rows = rng.integers(-8, 9, size=(3, 6)) * rng.choice(scales, size=(3, 6))
        singlets = [(float(index % 5), 0.3), (1e150, -1e150), (-1e150, 1e150)]
        rng.shuffle(singlets)
        observed = _uv.uv_anomalies(rows.tolist(), singlets)
        expected = _exact_anomalies(tuple(map(tuple, rows)), tuple(singlets))
        # Both paths round an exact rational once to nearest binary64.
        assert tuple(observed) == expected


@pytest.mark.parametrize("scale", [1e-150, 1.0, 1e150])
def test_small_intrageneration_cubic_residual_is_never_certified_zero(
    scale: float,
) -> None:
    rows = tuple(
        GenerationCharges(1e6, 4e6, -2e6, -3e6, -6e6, nu * scale)
        for nu in (1.0, 1.0, -2.0)
    )
    kwargs = {
        **_METADATA,
        "provenance": "intrageneration hierarchy",
        "generations": rows,
        "gauge_coupling": 1e-155,
        "mediator_mass": 75.0,
    }
    expected = _exact_anomalies(tuple(row._row() for row in rows), ())
    message = "Anomalous U" if scale == 1.0 else "cancellation could not be verified"
    with pytest.raises(ValueError, match=message):
        UVModelCard.from_charges(**kwargs, strict=True)
    with pytest.warns(UserWarning, match=message):
        card = UVModelCard.from_charges(**kwargs)
    assert card.anomaly_report == AnomalyReport(*expected)
    assert card.anomaly_report.x_x_x == (6.0 if scale == 1.0 else None)
    assert not card.anomaly_report.is_anomaly_free


@pytest.mark.parametrize("singlet_case", [False, True])
def test_rounded_decimal_identity_reports_the_supplied_binary_residual(
    singlet_case: bool,
) -> None:
    rows = tuple(GenerationCharges(0.0, 0.0, 0.0, z, z, z) for z in (0.1, 0.2, -0.3))
    singlets = ((0.3, 0.0), (0.0, 0.2), (0.0, 0.1)) if singlet_case else ()
    if singlet_case:
        rows = (_ZERO,) * 3
    kwargs = {
        **_METADATA,
        "provenance": "rounded decimal identity",
        "generations": rows,
        "gauge_coupling": 0.1,
        "mediator_mass": 75.0,
        "spectators": singlets,
    }
    expected = _exact_anomalies(tuple(row._row() for row in rows), singlets)
    with pytest.raises(ValueError, match="supplied binary"):
        UVModelCard.from_charges(**kwargs, strict=True)
    with pytest.warns(UserWarning, match="supplied binary"):
        card = UVModelCard.from_charges(**kwargs)
    assert card.anomaly_report == AnomalyReport(*expected)
    assert not card.anomaly_report.is_anomaly_free
    if singlet_case:
        assert card.anomaly_report.gravity_x == -(2.0**-55)
    else:
        assert card.anomaly_report.su2_su2_x == 2.0**-56


@pytest.mark.parametrize(
    ("h", "bl"), [(0.1, 0.3), (0.7, -0.2), (1e6, 0.1), (1e-150, 0.3), (0.1, 1e150)]
)
def test_named_hypercharge_basis_cancels_before_rounding(h: float, bl: float) -> None:
    card = UVModelCard.hypercharge_aligned(
        **_METADATA,
        gauge_coupling=1e-155,
        mediator_mass=75.0,
        dark_axial=0.1,
        dark_vector=0.3,
        higgs_charge=h,
        b_minus_l_charge=bl,
    )
    assert card.anomaly_report == AnomalyReport(*(0.0,) * 6)
    # The analytic visible basis does not exempt an unmatched dark sector.
    result = _uv.uv_anomalies([[0.0] * 6] * 3, [(1.0, 0.0)], hypercharge_basis=(h, bl))
    assert tuple(result) == (0.0, 0.0, 0.0, 0.0, 1.0, 1.0)


def test_single_doublet_basis_checks_arbitrary_and_spectator_charges() -> None:
    kwargs = {
        **_METADATA,
        "quark_doublet_charge": 0.25,
        "lepton_doublet_charge": -0.75,
        "higgs_charge": 0.1,
        "gauge_coupling": 0.1,
        "mediator_mass": 75.0,
        "strict": True,
    }
    with pytest.warns(UserWarning, match="single Higgs doublet"):
        card = UVModelCard.single_doublet(**kwargs)
    assert card.anomaly_report.is_anomaly_free
    with pytest.raises(ValueError, match="Anomalous U"):
        UVModelCard.single_doublet(**kwargs, dark_charges=(1.0, 0.0))
    kwargs["lepton_doublet_charge"] = 0.0
    with pytest.raises(ValueError, match="Anomalous U"):
        UVModelCard.single_doublet(**kwargs)

"""Invisible-meson branching fractions in the simplified axial-vector model."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest
from scipy.optimize import brentq

from hazma.axial_vector_mediator import (
    AxialVectorMediator,
    InvisibleMesonDecays,
    LeptonCouplings,
)
from hazma.form_factors.axial import (
    MIXING_GUARD,
    AxialCurrent,
    AxialMesonPoles,
    InvisibleCut,
)


def _current(gau: float, gad: float, gas: float) -> AxialCurrent:
    return AxialCurrent(
        gau, gad, gas, qcd_scheme="MSbar", scale_mev=2000.0, provenance="test"
    )


POLES = AxialMesonPoles()
HYPERCHARGE = _current(1e-3, -1e-3, -1e-3)
MASSES = (134.9768, 547.862, 957.78)
VISIBLE = np.array([7.8e-6, 1.31e-3, 0.188])
# Research note sec:ax-inv, eq:ax-inv (commit 3d9c6c7). These are independent
# 50-digit mpmath evaluations with explicit diagonal generators and no Hazma
# imports. Pinned values avoid using the implementation as its own oracle.
WIDTHS_60 = np.array(
    [3.0820826412290501351e-11, 5.3559768379936509987e-11, 1.4175713853723306474e-10]
)
BRANCHING_60 = np.array(
    [3.9513723881702609279e-6, 4.0885317702388063899e-8, 7.5402733207629950938e-10]
)


def _decays(mx: float = 60.0, gaxx: float = 1.0) -> InvisibleMesonDecays:
    return InvisibleMesonDecays(
        couplings=HYPERCHARGE,
        invisible=InvisibleCut(dm_mass=mx, dm_axial=gaxx, mediator_mass=2500.0),
    )


def test_all_three_widths_and_branching_fractions_match_independent_reference() -> None:
    decays = _decays()
    assert decays.mesons == ("pi0", "eta", "eta'")
    np.testing.assert_array_equal(decays.visible_widths, VISIBLE)
    # Roundoff in the three source traces, beta and width, measured below 1e-15.
    np.testing.assert_allclose(decays.invisible_widths(), WIDTHS_60, rtol=2e-14)
    np.testing.assert_allclose(decays.branching_fractions(), BRANCHING_60, rtol=2e-14)


def test_branching_fraction_adds_the_invisible_width_to_the_total() -> None:
    decays = _decays()
    # Set each visible width to its independently calculated invisible width.
    poles = replace(
        POLES,
        pion_width=WIDTHS_60[0],
        eta_width=WIDTHS_60[1],
        eta_prime_width=WIDTHS_60[2],
    )
    large_branching = replace(decays, poles=poles)
    np.testing.assert_allclose(large_branching.branching_fractions(), 0.5, rtol=2e-14)
    np.testing.assert_allclose(
        replace(
            large_branching, invisible=replace(decays.invisible, dm_axial=2.0)
        ).branching_fractions(),
        0.8,
        rtol=2e-14,
    )


def test_branching_ratio_remains_finite_when_the_sum_of_widths_overflows() -> None:
    # Artificial light poles keep the kernel's intermediate width products
    # finite while Gamma_visible + Gamma_inv overflows for the pion.
    poles = replace(
        POLES,
        pion_mass=0.1,
        eta_mass=0.1,
        eta_prime_mass=0.1,
        pion_width=1e308,
        eta_width=1e308,
        eta_prime_width=1e308,
    )
    decays = replace(_decays(mx=0.01, gaxx=3e164), poles=poles)
    widths = decays.invisible_widths()
    assert widths[0] > np.finfo(float).max - 1e308
    fractions = decays.branching_fractions()
    residues = np.array([0.1844, 0.08264953863587061, -0.10085005584171846])
    # Divide the analytic width by 1e308 before evaluating, by scaling g_A
    # by sqrt(1e308). The remaining operations have ordinary magnitudes.
    ratios = (
        0.1 * np.sqrt(0.96) * (2 * 0.01 * 3e10 * residues / 2500**2) ** 2 / (8 * np.pi)
    )
    np.testing.assert_allclose(fractions, ratios / (1.0 + ratios), rtol=2e-14)
    assert np.all(np.isfinite(fractions))


@pytest.mark.parametrize("index", range(3))
def test_each_meson_closes_at_and_above_threshold(index: int) -> None:
    mass = MASSES[index]
    for mx in (mass / 2, np.nextafter(mass / 2, np.inf), mass):
        decays = _decays(mx)
        assert decays.invisible_widths()[index] == 0.0
        assert decays.branching_fractions()[index] == 0.0
    assert _decays(np.nextafter(mass / 2, 0.0)).invisible_widths()[index] > 0.0


@pytest.mark.parametrize(("mx", "gaxx"), [(0.0, 1.0), (60.0, 0.0), (1000.0, 1.0)])
def test_helicity_suppression_and_closed_channels(mx: float, gaxx: float) -> None:
    np.testing.assert_array_equal(_decays(mx, gaxx).invisible_widths(), 0.0)
    np.testing.assert_array_equal(_decays(mx, gaxx).branching_fractions(), 0.0)


def test_zero_source_and_coupling_signs() -> None:
    decays = _decays()
    np.testing.assert_array_equal(
        replace(decays, couplings=_current(0.0, 0.0, 0.0)).branching_fractions(), 0.0
    )
    np.testing.assert_array_equal(
        _decays(gaxx=-1.0).branching_fractions(), decays.branching_fractions()
    )
    np.testing.assert_allclose(
        replace(decays, couplings=_current(-1e-3, 1e-3, 1e-3)).branching_fractions(),
        BRANCHING_60,
        rtol=2e-14,
    )


def test_width_has_beta_rather_than_beta_cubed_near_threshold() -> None:
    mass = MASSES[0]
    mx = mass / 2 - 5.5e-6  # 5.5 eV below the pi0 threshold, in MeV.
    ratio = _decays(mx).invisible_widths()[0] / WIDTHS_60[0]
    expected = (mx / 60.0) ** 2 * np.sqrt(
        ((mass - 2 * mx) * (mass + 2 * mx)) / ((mass - 120) * (mass + 120))
    )
    # Cancellation in the kernel's beta within a few eV costs about 1e-10.
    assert ratio == pytest.approx(expected, rel=2e-9)


def test_the_contact_has_no_mediator_pole() -> None:
    decays = _decays()
    for mediator in MASSES:
        at_pole = replace(
            decays, invisible=replace(decays.invisible, mediator_mass=mediator)
        )
        np.testing.assert_allclose(
            at_pole.invisible_widths(), WIDTHS_60 * (2500.0 / mediator) ** 4, rtol=2e-14
        )


def test_na62_aligned_current_bound_at_60_mev() -> None:
    # NA62's quoted BR bound is an input, not a runtime experimental table.
    limit = [4.4e-9, 1.0, 1.0]
    aligned = _current(1e-3, -1e-3, 0.0)

    def ratio(kappa_gev_minus2: float) -> float:
        # kappa[MeV^-2] = 1e-6 kappa[GeV^-2], with g_q=1e-3 and g_A=1.
        mediator = np.sqrt(1e-3 / (1e-6 * kappa_gev_minus2))
        decays = InvisibleMesonDecays(
            couplings=aligned, invisible=InvisibleCut(60.0, 1.0, mediator)
        )
        return decays.limit_ratios(limit)[0] - 1.0

    bound = brentq(ratio, 1e-6, 1e-5, xtol=1e-18)
    # The 50-digit independent inversion uses Gamma_inv=Gamma_visible L/(1-L).
    assert bound == pytest.approx(5.3391421468426066e-6, rel=1e-12)
    # The note quotes only three significant figures (sec:ax-inv).
    assert bound == pytest.approx(5.34e-6, abs=5e-9)


def test_hypercharge_exclusion_window_including_the_ev_endpoint() -> None:
    limit = [4.4e-9, 1.0, 1.0]

    def ratio(mx: float) -> float:
        return _decays(mx).limit_ratios(limit)[0] - 1.0

    low = brentq(ratio, 1.0, 2.0, xtol=1e-14)
    high = brentq(ratio, MASSES[0] / 2 - 1e-4, MASSES[0] / 2, xtol=1e-14)
    gap_ev = (MASSES[0] / 2 - high) * 1e6
    # Independent 50-digit roots; the upper root is limited by f64 mass spacing.
    assert low == pytest.approx(1.354867666272983, abs=2e-13)
    assert gap_ev == pytest.approx(5.478923196388618, abs=2e-7)
    # Half a unit in the note's last displayed digit at each endpoint.
    assert low == pytest.approx(1.355, abs=0.0005)
    assert gap_ev == pytest.approx(5.5, abs=0.05)
    assert not _decays(1.354).excluded(limit)[0]
    assert _decays(1.356).excluded(limit)[0]
    assert _decays(MASSES[0] / 2 - 5.6e-6).excluded(limit)[0]
    assert not _decays(MASSES[0] / 2 - 5.4e-6).excluded(limit)[0]
    # The central benchmark exceeds NA62 by about 898, independently of the roots.
    assert _decays().limit_ratios(limit)[0] == pytest.approx(898.0, abs=0.5)


def test_caller_limits_scalar_array_shape_and_exact_equality() -> None:
    decays = _decays()
    branching = decays.branching_fractions()
    for limits in (0.1, np.array(0.1), [0.1, 0.2, 0.3], (0.1, 0.2, 0.3)):
        ratios = decays.limit_ratios(limits)
        excluded = decays.excluded(limits)
        assert ratios.shape == excluded.shape == (3,)
        assert excluded.dtype == np.dtype(bool)
        np.testing.assert_array_equal(ratios, branching / limits)
    np.testing.assert_array_equal(decays.limit_ratios(branching), 1.0)
    np.testing.assert_array_equal(decays.excluded(branching), False)
    np.testing.assert_array_equal(
        decays.excluded(branching * [0.5, 1.0, 2.0]), [True, False, False]
    )


@pytest.mark.parametrize(
    "limits",
    [
        0.0,
        -1.0,
        1.01,
        np.nan,
        np.inf,
        1j,
        [0.1, 0.2],
        [[0.1, 0.2, 0.3]],
        [0.1, 0.0, 0.3],
        [0.1, np.nan, 0.3],
    ],
)
@pytest.mark.parametrize("method", ["limit_ratios", "excluded"])
def test_invalid_limits_are_rejected(limits: object, method: str) -> None:
    with pytest.raises(ValueError, match="upper_limits"):
        getattr(_decays(), method)(limits)


@pytest.mark.parametrize("name", ["couplings", "invisible", "poles"])
def test_wrong_card_types_are_rejected(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        replace(_decays(), **{name: object()})


@pytest.mark.parametrize("name", ["pion_width", "eta_width", "eta_prime_width"])
def test_zero_visible_width_is_rejected(name: str) -> None:
    with pytest.raises(ValueError, match="visible widths must be positive"):
        replace(_decays(), poles=replace(POLES, **{name: 0.0}))


@pytest.mark.parametrize("mass", [-1.0, np.nan, np.inf, 1j, [60.0]])
def test_invalid_dark_matter_mass_is_rejected(mass: object) -> None:
    with pytest.raises(ValueError, match="dm_mass"):
        _decays(mass)


def test_nonfinite_computed_width_is_rejected() -> None:
    with pytest.raises(ValueError, match="invisible widths must be finite"):
        _decays(gaxx=1e308).branching_fractions()


def test_card_is_immutable_and_returned_arrays_do_not_modify_inputs() -> None:
    decays = _decays()
    with pytest.raises(FrozenInstanceError):
        decays.couplings = _current(0.0, 0.0, 0.0)
    decays.visible_widths[:] = 0.0
    np.testing.assert_array_equal(decays.visible_widths, VISIBLE)


def test_timelike_mixing_guard_is_not_an_external_meson_width_cut() -> None:
    decays = replace(_decays(), invisible=InvisibleCut(60.0, 1.0, POLES.pion_mass))
    broad = replace(decays, poles=replace(POLES, pion_width=1e6 * POLES.pion_width))
    narrow_epsilon = decays.poles.mixing_expansion(
        POLES.pion_mass, decays.couplings, mediator_mass=POLES.pion_mass
    )
    broad_epsilon = broad.poles.mixing_expansion(
        POLES.pion_mass, broad.couplings, mediator_mass=POLES.pion_mass
    )
    assert max(narrow_epsilon) > MIXING_GUARD
    assert max(broad_epsilon) < MIXING_GUARD
    # At q=m_pi the propagator expansion scales as 1/Gamma_visible. The
    # external-meson contact has no such denominator, even at M=m_pi.
    assert narrow_epsilon[0] / broad_epsilon[0] == pytest.approx(1e6, rel=2e-15)
    np.testing.assert_array_equal(decays.invisible_widths(), broad.invisible_widths())
    np.testing.assert_allclose(
        decays.invisible_widths(),
        WIDTHS_60 * (2500.0 / POLES.pion_mass) ** 4,
        rtol=2e-14,
    )


def test_single_pi0_limit_does_not_exclude_unconstrained_mesons() -> None:
    decays = _decays()
    limits = [4.4e-9, 1.0, 1.0]
    np.testing.assert_array_equal(decays.excluded(limits), [True, False, False])
    np.testing.assert_array_equal(
        decays.limit_ratios(limits)[1:], decays.branching_fractions()[1:]
    )
    # A scalar intentionally declares this same bound for all three species.
    np.testing.assert_array_equal(decays.excluded(4.4e-9), [True, True, False])


def test_model_factory_reuses_actual_poles_current_and_dark_parameters() -> None:
    model = AxialVectorMediator(
        mx=47.0,
        mv=2200.0,
        gvxx=0.17,
        gaxx=0.73,
        quarks=HYPERCHARGE,
        leptons=LeptonCouplings(
            gvee=0.0,
            gaee=0.0,
            gvmumu=0.0,
            gamumu=0.0,
            gvtautau=0.0,
            gatautau=0.0,
            gnue=0.0,
            gnumu=0.0,
            gnutau=0.0,
        ),
        gacc=0.0,
        theory="chpt",
        width=0.0,
    )
    poles = replace(POLES, decay_constant=99.0, mixing_angle_deg=-23.0, eta_width=0.002)
    model._gamma_gamma = replace(model._gamma_gamma, poles=poles)
    decays = model.invisible_meson_decays()
    assert decays.couplings is model.quarks
    assert decays.poles is model._gamma_gamma.poles is poles
    assert (
        decays.invisible == model._invisible_cut() == InvisibleCut(47.0, 0.73, 2200.0)
    )
    np.testing.assert_array_equal(
        decays.invisible_widths(),
        poles.invisible_widths(model.quarks, decays.invisible),
    )
    model.mx = 51.0
    model.gaxx = -0.4
    model.mv = 1800.0
    model.quarks = _current(2e-3, -1e-3, 0.0)
    updated = model.invisible_meson_decays()
    assert updated.couplings is model.quarks
    assert updated.poles is poles
    assert updated.invisible == InvisibleCut(51.0, -0.4, 1800.0)
    assert decays.couplings is HYPERCHARGE
    assert decays.invisible == InvisibleCut(47.0, 0.73, 2200.0)

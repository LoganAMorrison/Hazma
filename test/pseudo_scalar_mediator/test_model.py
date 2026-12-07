"""Independent public-model normalization and support cards (MeV units)."""

# ruff: noqa: PLR2004 - literal independent benchmark values

from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from hazma import parameters, spectra
from hazma.cmb import f_eff_ep, f_eff_g, vx_cmb
from hazma.flux_measurement import FluxMeasurement
from hazma.pseudo_scalar_mediator._model import PseudoScalarMediator
from hazma.spectra.altarelli_parisi import dnde_photon_ap_fermion
from hazma.target_params import TargetParams

# The independently calculated cards use alpha=1/137.035999; Hazma uses 1/137.04.
_ALPHA_RATIO = parameters.alpha_em * 137.035999


def isolated() -> PseudoScalarMediator:
    return PseudoScalarMediator(55, 250, 0.2, g_e=0.008, g_mu=-0.025)


def pair_model() -> PseudoScalarMediator:
    return PseudoScalarMediator(
        147, 112, 0.31, g_e=0.001, photon_contact=30, scale=1000
    )


def test_card_l_widths_and_rates() -> None:
    model = isolated()
    widths = model.partial_widths()
    expected = {
        "e e": 0.0006366144528539684,
        "mu mu": 0.0033220124207966857,
        "x x": 0.357301961076826,
        "g g": 9.699501721930562e-8 * _ALPHA_RATIO**2,
    }
    # Algebraic two-body widths and complex triangle card: float64 roundoff only.
    for channel, value in expected.items():
        assert widths[channel] == pytest.approx(value, rel=2e-13)
    assert widths["total"] == pytest.approx(sum(expected.values()), rel=2e-15)
    rates = model.annihilation_sigma_v(np.array([109.0, 110.0, 111.0]))
    assert rates["total"][0] == 0
    assert rates["e e"][1] == pytest.approx(4.851815341153241e-13, rel=1e-10)
    assert rates["g g"][1] == pytest.approx(
        5.504352666776521e-18 * _ALPHA_RATIO**2, rel=1e-10
    )
    assert np.isinf(model.annihilation_cross_sections(110.0)["e e"])
    branching = model.annihilation_branching_fractions(110.0)
    assert sum(branching.values()) == pytest.approx(1, abs=2e-16)
    assert model.gamma_ray_lines(110.0)["g g"] == {
        "energy": 55.0,
        "bf": branching["g g"],
    }
    assert model.positron_lines(110.0)["e e"]["bf"] == branching["e e"]
    assert model.dnde_positron(10.0, 110.0, "e e") == 0
    assert model.dnde_photon(10.0, 110.0, "g g") == 0


def test_card_l_independent_deposition_fold() -> None:
    model = isolated()
    q = 2 * model.mx * (1 + 0.5 * vx_cmb(model.mx, 1e-4) ** 2)
    branching = model.annihilation_branching_fractions(q)
    # Direct table and AP fold, separate from TheoryCMB's continuum/line adapters.
    lower = f_eff_g.x[0]
    photon_continuum = (
        quad(
            lambda e: e
            * f_eff_g(e)
            * 2
            * dnde_photon_ap_fermion(np.array([e]), q * q, parameters.electron_mass)[0],
            lower,
            q / 2,
            epsabs=0,
            epsrel=1e-7,
            points=f_eff_g.x[(f_eff_g.x > lower) & (f_eff_g.x < q / 2)],
            limit=500,
        )[0]
        * branching["e e"]
        / (2 * model.mx)
    )
    lines = (
        (
            branching["e e"] * f_eff_ep(q / 2 - parameters.electron_mass)
            + branching["g g"] * f_eff_g(q / 2)
        )
        * q
        / (2 * model.mx)
    )
    expected = float(lines + photon_continuum)
    # The built-in adaptive integration promises 1e-3 relative accuracy.
    assert model.f_eff() == pytest.approx(expected, rel=2e-4)
    assert model.cmb_limit(p_ann=3.5e-31) == pytest.approx(
        2 * 3.5e-31 * model.mx / expected, rel=2e-4
    )
    assert 0.96 < expected < 1.02


def test_muon_event_charge_and_flavor_counts() -> None:
    model = PseudoScalarMediator(120, 300, 0.1, g_mu=0.01)
    energies = np.array([1.0, 10.0, 30.0, 80.0])
    # One mu+ gives one e+; each of two muons gives e/mu neutrinos.
    assert np.array_equal(
        model.dnde_positron(energies, 250.0, "mu mu"),
        spectra.dnde_positron_muon(energies, 125.0),
    )
    assert np.array_equal(
        model.dnde_neutrino(energies, 250.0, "mu mu"),
        2 * spectra.dnde_neutrino_muon(energies, 125.0),
    )
    assert model.dnde_neutrino(10.0, 250.0, "mu mu").shape == (3,)
    assert model.dnde_photon(10.0, 250.0, "mu mu") == pytest.approx(
        model.dnde_photon(np.array([10.0]), 250.0, "mu mu")[0]
    )


def test_card_p_physical_two_decay_counts() -> None:
    model = pair_model()
    widths = model.partial_widths()
    we = 4.45615287357484e-6
    wg = 8.487669487557992e-6 * _ALPHA_RATIO**2
    assert widths["e e"] == pytest.approx(we, rel=2e-13)
    assert widths["g g"] == pytest.approx(wg, rel=2e-13)
    assert widths["total"] == pytest.approx(we + wg, rel=2e-13)
    # Independent t/u spin-summed production pin includes the identical-aa half.
    assert model.annihilation_sigma_v_funcs()["a a"](310.0) == pytest.approx(
        7.1109148634465840022e-11, rel=2e-13
    )
    beta = np.sqrt(1 - (224 / 310) ** 2)
    lo, hi = 310 / 4 * (1 - beta), 310 / 4 * (1 + beta)
    # The primary gamma box is flat; subtract the independently available FSR
    # continuum by taking the contact-only decay card for an exact count check.
    photons = PseudoScalarMediator(147, 112, 0.31, photon_contact=30, scale=1000)
    assert photons.dnde_photon((lo + hi) / 2, 310.0, "a a") * (
        hi - lo
    ) == pytest.approx(4.0)
    count = quad(
        lambda e: model.dnde_positron(e, 310.0, "a a"),
        parameters.electron_mass,
        155.0,
        points=[
            310
            / 4
            * (1 - beta * np.sqrt(1 - (2 * parameters.electron_mass / 112) ** 2)),
            310
            / 4
            * (1 + beta * np.sqrt(1 - (2 * parameters.electron_mass / 112) ** 2)),
        ],
        epsabs=1e-10,
    )[0]
    assert count == pytest.approx(2 * we / (we + wg), rel=2e-12)
    assert model.dnde_photon(
        np.array([lo / 2, (hi + 155) / 2]), 310.0, "a a"
    ).shape == (2,)


def test_card_c_exclusive_and_physical_mode_guard() -> None:
    model = PseudoScalarMediator(40, 320, 0.07, isovector=1, photon_contact=-3)
    zero = np.sqrt(3) * parameters.neutral_pion_mass
    # Analytic cancellation is exact up to squaring a float64 subtraction.
    assert model.annihilation_sigma_v_funcs()["g g"](zero) < 1e-50
    assert model.annihilation_sigma_v(180.0)["total"] > 0
    modes = model.annihilation_resonances()
    assert modes[0][0] < 135 and modes[1][0] > 320
    assert modes[1][0] != model.ma
    threshold = model.annihilation_thresholds()["a a"]
    assert threshold == 2 * modes[0][0]
    pair = model.annihilation_sigma_v_funcs()["a a"]
    assert pair(threshold) == 0
    with pytest.raises(ValueError, match="physical-mode pair"):
        pair(np.nextafter(threshold, np.inf))
    assert model.partial_widths()["total"] == modes[1][1]
    for query in (
        lambda: model.annihilation_sigma_v(320.0),
        lambda: model.annihilation_branching_fractions(np.array([180.0, 320.0])),
        lambda: model.gamma_ray_lines(320.0),
        lambda: model.total_spectrum(np.array([1.0, 10.0]), 320.0),
        lambda: model.positron_lines(320.0),
    ):
        with pytest.raises(ValueError, match="mixed physical-mode pairs"):
            query()
    assert model.annihilation_sigma_v_funcs()["g g"](320.0) > 0


def test_card_h_exclusive_hadronic_and_dalitz_guard() -> None:
    model = PseudoScalarMediator(40, 320, 0.07, isovector=1, photon_contact=-3)
    for q in (450.0, 600.0):
        rates = model.annihilation_sigma_v_funcs()
        assert rates["pi pi pi0"](q) > 0
        assert rates["pi0 pi0 pi0"](q) > 0
        photons = model.dnde_photon(np.array([10.0, 60.0]), q, "pi0 pi0 pi0")
        assert np.all(photons >= 0)
        assert photons[1] > 0
        with pytest.raises(ValueError, match="Dalitz"):
            model.dnde_positron(1.0, q, "pi0 pi0 pi0")


def test_validation_closed_channels_and_immutability() -> None:
    with pytest.raises(ValueError, match="g_e = g_mu"):
        PseudoScalarMediator(40, 320, 0.07, isovector=1, g_e=0.001)
    with pytest.raises(ValueError, match="finite and real"):
        PseudoScalarMediator(40, 320, np.nan)
    with pytest.raises(FrozenInstanceError):
        isolated().ma = 100
    zero = PseudoScalarMediator(40, 320, 0.0, isovector=1)
    assert zero.annihilation_sigma_v(900.0)["total"] == 0
    assert all(v == 0 for v in zero.annihilation_branching_fractions(900.0).values())
    assert isolated().dnde_photon(1.0, 109.0, "e e") == 0
    with pytest.raises(ValueError, match="600"):
        isolated().annihilation_sigma_v(np.array([110.0, 601.0]))
    with pytest.raises(ValueError, match="three-mediator"):
        pair_model().annihilation_sigma_v(337.0)
    with pytest.raises(ValueError, match="positive narrow"):
        PseudoScalarMediator(147, 112, 0.31).dnde_photon(10.0, 310.0, "a a")
    with pytest.raises(ValueError, match="Prompt"):
        PseudoScalarMediator(147, 112, 0.31, g_e=1e-10).dnde_photon(10.0, 310.0, "a a")
    with pytest.raises(ValueError, match="q-2ma"):
        pair_model()._pair_decays(224.00001)


def test_isolated_photon_observation_fold() -> None:
    model = isolated()
    target = TargetParams(J=2e25, dOmega=0.1, vx=0.0)
    lower = np.array([5.0, 20.0, 45.0])
    upper = np.array([20.0, 45.0, 65.0])
    measurement = FluxMeasurement(
        lower,
        upper,
        np.ones(3),
        2 * np.ones(3),
        0.5 * np.ones(3),
        lambda _: 0.1,
        target,
        power=0,
    )
    bf = model.annihilation_branching_fractions(110.0)
    expected = []
    for lo, hi in zip(lower, upper, strict=True):

        def probability(e: float, hi: float = hi, lo: float = lo) -> float:
            return ndtr((hi - e) / (0.1 * e)) - ndtr((lo - e) / (0.1 * e))

        continuum = quad(
            lambda e: probability(e)
            * 2
            * dnde_photon_ap_fermion(
                np.array([e]), 110.0**2, parameters.electron_mass
            )[0],
            0.5,
            55.0,
            epsabs=1e-10,
        )[0]
        count = bf["e e"] * continuum + 2 * bf["g g"] * probability(55.0)
        expected.append(target.J * target.dOmega / (16 * np.pi * model.mx**2) * count)
    # The inherited 1000-point true-energy grid samples the AP endpoint step.
    # Its last-bin error is 0.52%; 0.6% bounds that discretization and excludes
    # an incorrect Dirac population or primary-photon multiplicity factor.
    assert model._compute_fluxes(measurement) == pytest.approx(expected, rel=6e-3)
    assert np.isfinite(model.binned_limit(measurement))


def test_hadronic_shared_inverse_independent_contraction() -> None:
    model = PseudoScalarMediator(40, 320, 0.07, isovector=1, photon_contact=-3)
    m, f, alpha = parameters.neutral_pion_mass, parameters.fpi, parameters.alpha_em
    eps = f / 1e6
    direction = np.array([-eps, 1.0])
    for q in (450.0, 600.0):
        s = q * q
        integrals = {}
        for fs in ("pi pi pi0", "pi0 pi0 pi0"):

            def integrand(x: float, s: float = s, fs: str = fs) -> float:
                lam = (s - x - m * m) ** 2 - 4 * x * m * m
                phase = (
                    np.sqrt(max(0.0, lam))
                    * np.sqrt(max(0.0, 1 - 4 * m * m / x))
                    / (128 * np.pi**3 * s)
                )
                vertex = (x - m * m) / f**2 if fs == "pi pi pi0" else s / f**2
                return phase * vertex**2 / (6 if fs == "pi0 pi0 pi0" else 1)

            integrals[fs] = quad(
                integrand, 4 * m * m, (q - m) ** 2, epsabs=1e-10, epsrel=1e-10
            )[0]
        if q == 450.0:
            # Independent three-body phase-space pins at f=92.2 MeV.
            assert integrals["pi pi pi0"] == pytest.approx(
                37.39488105744086 * (92.2 / f) ** 4, rel=2e-12
            )
            assert integrals["pi0 pi0 pi0"] == pytest.approx(
                55.56253802117233 * (92.2 / f) ** 4, rel=2e-12
            )
        h = np.array([alpha * -3 / (2 * np.pi * 1e6), alpha / (np.pi * f)])
        gamma = s * s * np.outer(h, h) / (64 * np.pi)
        dark = np.diag([s * 0.07**2 * np.sqrt(1 - (80 / q) ** 2) / (8 * np.pi), 0.0])
        cuts = {
            fs: value * np.outer(direction, direction) / 2
            for fs, value in integrals.items()
        }
        kinetic = np.array([[1 + eps**2, -eps], [-eps, 1.0]])
        inverse = (
            s * kinetic
            - np.diag([320.0**2, m * m])
            + 1j * (gamma + dark + sum(cuts.values()))
        )
        response = np.linalg.solve(inverse, np.array([0.07, 0.0]))
        for fs, cut in cuts.items():
            expected = float(np.real(response.conj() @ cut @ response))
            # Smooth 64-node production quadrature compared with adaptive dx.
            assert model.annihilation_sigma_v_funcs()[fs](q) == pytest.approx(
                expected, rel=2e-10
            )


def test_pair_invisible_denominator_and_line_support() -> None:
    model = PseudoScalarMediator(
        30, 112, 0.01, g_e=0.001, photon_contact=30, scale=1000
    )
    widths = model.partial_widths()
    bf = model._pair_decays(250.0)
    assert widths["x x"] > 0
    assert bf["e e"] + bf["g g"] < 1
    assert bf["e e"] == pytest.approx(widths["e e"] / widths["total"], rel=2e-15)
    stable = PseudoScalarMediator(147, 112, 0.31)
    with pytest.raises(ValueError, match="positive narrow"):
        stable.gamma_ray_lines(310.0)
    assert (
        PseudoScalarMediator(55, 250, 0.2, g_e=0.008).annihilation_sigma_v_funcs()[
            "mu mu"
        ](900.0)
        == 0
    )


def test_nextafter_incoming_velocity_conversion() -> None:
    model = isolated()
    q = np.array([110.0, np.nextafter(110.0, np.inf), 111.0], dtype=np.float64)
    beta = np.sqrt(((q - 110.0) / q) * (2 - (q - 110.0) / q))
    rates = model.annihilation_sigma_v_funcs()["e e"](q)
    cross = model.annihilation_cross_section_funcs()["e e"](q)
    assert np.isinf(cross[0])
    # Subtraction before division retains the first representable kinetic energy.
    assert cross[1:] * 2 * beta[1:] == pytest.approx(rates[1:], rel=2e-15)
    q32 = np.array([110.0, 111.0], dtype=np.float32)
    assert np.array_equal(
        model.annihilation_cross_section_funcs()["e e"](q32),
        model.annihilation_cross_section_funcs()["e e"](q32.astype(np.float64)),
    )


def test_pair_mixed_photon_box_with_independent_fsr_fold() -> None:
    model = pair_model()
    widths = model.partial_widths()
    bg = widths["g g"] / widths["total"]
    be = widths["e e"] / widths["total"]
    beta = np.sqrt(1 - (224 / 310) ** 2)
    gamma = 310 / 224
    for energy in (30.0, 70.0, 120.0):
        a, b = gamma * energy * (1 - beta), gamma * energy * (1 + beta)
        upper = min(b, 112 / 2 * (1 - (2 * parameters.electron_mass / 112) ** 2))
        radiative = (
            quad(
                lambda rest: 2
                * dnde_photon_ap_fermion(
                    np.array([rest]), 112.0**2, parameters.electron_mass
                )[0]
                / rest,
                a,
                upper,
                epsabs=1e-12,
            )[0]
            / (2 * beta * gamma)
            if upper > a
            else 0.0
        )
        expected = 4 * bg / (310 / 2 * beta) + 2 * be * radiative
        # Two decays carry B once each; the direct rest-frame integral also
        # fixes the isotropic boost Jacobian independently of the boost helper.
        # The component boost uses 1e-7 relative quadrature tolerance.
        assert model.dnde_photon(energy, 310.0, "a a") == pytest.approx(
            expected, rel=1e-7
        )


def test_hadronic_deposition_is_guarded() -> None:
    model = PseudoScalarMediator(225, 320, 0.07, isovector=1, photon_contact=-3)
    with pytest.raises(ValueError, match="mixed physical-mode pairs"):
        model.cmb_limit()


@pytest.mark.parametrize("q", [110.01, 110.001, 110.1])
def test_narrow_pair_box_convolution_resolves_true_support(q: float) -> None:
    model = PseudoScalarMediator(
        40,
        55,
        1,
        photon_contact=0.5184522156033251,
        scale=1000,
    )
    bfs = model.annihilation_branching_fractions(q)
    beta = np.sqrt(((q - 110) / q) * (2 - (q - 110) / q))
    center, half = q / 4, q / 4 * beta

    def probability(energy: float) -> float:
        return ndtr((35 - energy) / (0.1 * energy)) - ndtr(
            (20 - energy) / (0.1 * energy)
        )

    expected = (
        4
        * bfs["a a"]
        * quad(lambda t: probability(center + half * t), -1, 1, epsabs=1e-12)[0]
        / 2
    )
    expected += 2 * bfs["g g"] * probability(q / 2)
    if q == 110.01:
        # Independent support-resolved uniform-box Gaussian fold from review.
        assert expected == pytest.approx(1.7948188376, rel=5e-10)
    convolved = model.total_conv_spectrum_fn(20, 35, q, lambda _: 0.1)
    # The remaining interpolation error is the returned 1000-point linear
    # reconstructed-energy spline, rather than a missed source box.
    assert convolved.integral(20, 35) == pytest.approx(expected, rel=2e-6)
    assert convolved(np.array([20.0, 27.5, 35.0])).shape == (3,)
    with pytest.raises(ValueError):
        convolved(19.0)


def test_pair_photon_endpoint_sliver() -> None:
    model = PseudoScalarMediator(147, 112, 0.31, g_e=0.001)
    energy = 130.93273641176694
    # Independent AP boost clipped to the electron-pair physical endpoint;
    # the triangle-induced primary box is included once with physical B_gamma.
    expected = 1.02336076596e-7
    assert model.dnde_photon(energy, 310.0, "a a") == pytest.approx(expected, rel=5e-9)
    values = model.dnde_photon(np.array([energy, 132.0]), 310.0, "a a")
    assert values[0] == pytest.approx(expected, rel=5e-9)
    assert values[1] == 0


def test_narrow_positron_box_convolution() -> None:
    model = PseudoScalarMediator(40, 55, 1, g_e=1.2e-5)
    q = 110.001
    bfs = model.annihilation_branching_fractions(q)
    widths = model.partial_widths()
    count = 2 * widths["e e"] / widths["total"]
    beta = np.sqrt(((q - 110) / q) * (2 - (q - 110) / q))
    half = q / 4 * beta * np.sqrt(1 - (2 * parameters.electron_mass / 55) ** 2)

    def probability(energy: float) -> float:
        return ndtr((35 - energy) / (0.1 * energy)) - ndtr(
            (20 - energy) / (0.1 * energy)
        )

    expected = (
        bfs["a a"]
        * count
        * quad(lambda t: probability(q / 4 + half * t), -1, 1, epsabs=1e-12)[0]
        / 2
    )
    expected += bfs["e e"] * probability(q / 2)
    convolved = model.total_conv_positron_spectrum_fn(20, 35, q, lambda _: 0.1)
    assert convolved.integral(20, 35) == pytest.approx(expected, rel=2e-6)


def test_pair_muon_boost_components_close_at_physical_endpoints() -> None:
    model = PseudoScalarMediator(147, 250, 0.31, g_mu=0.001)
    q = 550.0
    neutrinos = model.dnde_neutrino(np.array([1.0, 100.0, q / 2]), q, "a a")
    assert np.all(neutrinos[:2, :2] > 0)
    assert np.all(neutrinos[2] == 0)
    assert np.all(neutrinos[:, -1] == 0)
    assert model.dnde_positron(q / 2, q, "a a") == 0

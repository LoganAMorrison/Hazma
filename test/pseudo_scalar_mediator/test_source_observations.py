"""Actual public generic yields, physical decay weights and observation folds."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from hazma import parameters
from hazma.cmb import f_eff_ep, f_eff_ep_data, f_eff_g, f_eff_g_data, vx_cmb
from hazma.pseudo_scalar_mediator import (
    PseudoScalarMediator,
    PseudoScalarSource,
    _generic_yields,
)
from hazma.spectra.boost import dnde_boost_array


def lepton_model() -> PseudoScalarMediator:
    return PseudoScalarMediator.from_source(
        PseudoScalarSource(
            dm_mass_mev=55,
            mediator_mass_mev=250,
            scale_mev=1e6,
            g_p=0.2,
            g_f={"e": 0.008, "mu": -0.025},
        )
    )


def hadron_model() -> PseudoScalarMediator:
    return PseudoScalarMediator.from_source(
        PseudoScalarSource.gluonic(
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


def test_complete_lepton_card_continua_lines_deposition_and_detector() -> None:
    model = lepton_model()
    reference = PseudoScalarMediator(55, 250, 0.2, g_e=0.008, g_mu=-0.025)
    energies = np.array([0.6, 1.0, 10.0, 40.0])
    assert model.total_spectrum(energies, 110.0) == pytest.approx(
        reference.total_spectrum(energies, 110.0), rel=2e-14
    )
    assert model.total_positron_spectrum(energies, 110.0) == pytest.approx(np.zeros(4))
    for name in ("gamma_ray_lines", "positron_lines"):
        actual = getattr(model, name)(110.0)
        expected = getattr(reference, name)(110.0)
        for fs in expected:
            assert actual[fs]["energy"] == expected[fs]["energy"]
            assert actual[fs]["bf"] == pytest.approx(expected[fs]["bf"], rel=2e-14)
    # Independently checked reference card includes the direct table+AP fold.
    assert model.f_eff() == pytest.approx(0.9768747411948195, rel=2e-12)
    assert model.cmb_limit(p_ann=3.5e-31) == pytest.approx(
        3.94113987970561e-29, rel=2e-12
    )
    conv = model.total_conv_spectrum_fn(5.0, 65.0, 110.0, lambda _: 0.1)
    original = reference.total_conv_spectrum_fn(5.0, 65.0, 110.0, lambda _: 0.1)
    assert conv.integral(5.0, 65.0) == pytest.approx(
        original.integral(5.0, 65.0), rel=2e-14
    )


@pytest.mark.parametrize(
    "fs", ["pi pi pi0", "pi0 pi0 pi0", "pi pi g", "omega g", "phi g"]
)
@pytest.mark.parametrize("product", ["photon", "positron", "neutrino"])
def test_hadronic_exclusive_dispatch_uses_same_coherent_response(
    fs: str, product: str
) -> None:
    model = hadron_model()
    q = 1050.0 if fs in ("omega g", "phi g") else 450.0
    energies = np.array([1.0, 10.0, 50.0])
    engine = model._source_rates
    response = engine.unit_response(q)
    if fs in ("pi pi pi0", "pi0 pi0 pi0"):
        channel = "pi+ pi- pi0" if fs == "pi pi pi0" else fs
        expected = _generic_yields.three_pion_spectrum(
            energies,
            q,
            provider=engine.three_pion,
            response=response,
            channel=channel,
            product=product,
        )
    elif fs == "pi pi g":
        expected = _generic_yields.pipi_gamma_spectrum(
            energies,
            q,
            form_factor=engine.pion_form_factor,
            response=response,
            product=product,
            pion_mass=engine.radiative_vertices.pion_mass,
        )
    else:
        expected = _generic_yields.vector_gamma_spectrum(
            energies,
            q,
            channel="omega gamma" if fs == "omega g" else "phi gamma",
            product=product,
        )
    actual = getattr(model, f"dnde_{product}")(energies, q, fs)
    assert actual == pytest.approx(expected, rel=2e-13, abs=1e-30)
    if product == "neutrino":
        assert actual.shape == (3, 3)
        assert np.all(actual[2] == 0)
    if fs == "pi0 pi0 pi0" and product == "positron":
        assert np.all(actual > 0)  # the physical Dalitz positrons are included.
    with pytest.raises(ValueError, match=r"higher-multiplicity|other mixed"):
        model.total_spectrum(energies, q)


@pytest.mark.parametrize("scalar", [0.0, 0.13])
def test_source_pair_uses_physical_branching_and_exact_primary_boxes(
    scalar: float,
) -> None:
    source = PseudoScalarSource(
        dm_mass_mev=147,
        mediator_mass_mev=112,
        scale_mev=1000,
        g_p=0.31,
        g_s=scalar,
        g_f={"e": 0.001},
        c_gamma=30.0,
    )
    model = PseudoScalarMediator.from_source(source)
    reference = PseudoScalarMediator(
        147, 112, 0.31, g_e=0.001, photon_contact=30, scale=1000
    )
    energies = np.array([1.0, 30.0, 70.0, 120.0, 132.0])
    # The incoming spin mixture changes production, not the spin-zero decay.
    assert model.dnde_photon(energies, 310.0, "a a") == pytest.approx(
        reference.dnde_photon(energies, 310.0, "a a"), rel=2e-13
    )
    assert model.dnde_positron(energies, 310.0, "a a") == pytest.approx(
        reference.dnde_positron(energies, 310.0, "a a"), rel=2e-13
    )
    assert model.dnde_neutrino(energies, 310.0, "a a") == pytest.approx(
        np.zeros((3, 5))
    )
    assert (
        model.total_conv_spectrum_fn(10.0, 150.0, 310.0, lambda _: 0.1).integral(
            10.0, 150.0
        )
        > 0
    )


@pytest.mark.parametrize("q", [110.001, 110.01])
def test_generic_narrow_primary_box_detector_keeps_exact_support(q: float) -> None:
    model = PseudoScalarMediator.from_source(
        PseudoScalarSource(
            dm_mass_mev=40,
            mediator_mass_mev=55,
            scale_mev=1000,
            g_p=1.0,
            c_gamma=0.5184522156033251,
        )
    )
    bf = model.annihilation_branching_fractions(q)
    beta = np.sqrt(((q - 110) / q) * (2 - (q - 110) / q))
    center = q / 4
    half = center * beta

    def probability(e: float) -> float:
        return ndtr((35 - e) / (0.1 * e)) - ndtr((20 - e) / (0.1 * e))

    expected = 4 * bf["a a"] * quad(
        lambda t: probability(center + half * t), -1, 1, epsabs=1e-12
    )[0] / 2 + 2 * bf["g g"] * probability(q / 2)
    assert model.total_conv_spectrum_fn(20.0, 35.0, q, lambda _: 0.1).integral(
        20.0, 35.0
    ) == pytest.approx(expected, rel=2e-6)


@pytest.mark.parametrize("channel", ["g g", "e e"])
@pytest.mark.parametrize("x_kd", [np.inf, 1e-8])
def test_source_narrow_pair_cmb_matches_exact_box_fold(
    channel: str, x_kd: float
) -> None:
    photon = channel == "g g"
    mx, ma = 55.00001, 55.0
    source = PseudoScalarSource(
        dm_mass_mev=mx,
        mediator_mass_mev=ma,
        scale_mev=1000,
        g_p=1.0,
        g_s=0.5,
    )
    source = (
        replace(source, c_gamma=0.5184522156033251)
        if photon
        else replace(source, g_f={"e": 1.2e-5})
    )
    model = PseudoScalarMediator.from_source(source)
    incoming_energy = mx * (1 + vx_cmb(mx, x_kd) ** 2 / 2)
    expected = _narrow_pair_cmb_reference(model, incoming_energy, channel)
    actual = model.f_eff_g(x_kd=x_kd) if photon else model.f_eff_ep(x_kd=x_kd)
    # The narrow support is entirely inside one linear table interval.
    assert actual == pytest.approx(expected, rel=2e-10)


@pytest.mark.parametrize("channel", ["g g", "e e"])
def test_restricted_narrow_pair_cmb_matches_exact_box_fold(channel: str) -> None:
    photon = channel == "g g"
    if photon:
        # The muon loop cancels the production photon amplitude while the
        # on-shell mediator retains a prompt two-photon width.
        model = PseudoScalarMediator(
            100.0000001,
            100.0,
            1.0,
            g_mu=0.02,
            scale=1.0,
            photon_contact=0.0006519873813766962,
        )
    else:
        # The small rest-frame speed keeps the electron box narrow even
        # when the mediators are produced well above their threshold.
        model = PseudoScalarMediator(
            1.3, 2 * parameters.electron_mass + 1e-8, 1.0, g_e=0.01
        )
    incoming_energy = model.mx * (1 + vx_cmb(model.mx, 1e-4) ** 2 / 2)
    expected = _narrow_pair_cmb_reference(model, incoming_energy, channel)
    actual = model.f_eff_g() if photon else model.f_eff_ep()
    # Each contributing response is a line or an exact table fold of a
    # uniform box, so quadrature error is at the level of rounding.
    assert actual == pytest.approx(expected, rel=2e-10)


def _narrow_pair_cmb_reference(
    model: PseudoScalarMediator, incoming_energy: float, channel: str
) -> float:
    photon = channel == "g g"
    ma = model.ma
    branches = model.annihilation_branching_fractions(2 * incoming_energy)
    widths = model.partial_widths()
    energy_ev, table = f_eff_g_data if photon else f_eff_ep_data
    daughter_mass = 0.0 if photon else parameters.electron_mass

    def energy_weight(energy: float) -> float:
        return energy * np.interp((energy - daughter_mass) * 1e6, energy_ev, table)

    # The box density is constant in the decay angle. The two mediators
    # inject four photons or four charge-summed leptons in this channel.
    center = incoming_energy / 2
    beta = np.sqrt((incoming_energy - ma) * (incoming_energy + ma)) / incoming_energy
    speed = np.sqrt((ma - 2 * daughter_mass) * (ma + 2 * daughter_mass)) / ma
    half = center * beta * speed
    knots = (energy_ev / 1e6 + daughter_mass - center) / half
    box = (
        2
        * widths[channel]
        / widths["total"]
        * branches["a a"]
        * quad(
            lambda angle: energy_weight(center + half * angle),
            -1,
            1,
            points=knots[(-1 < knots) & (knots < 1)],
            epsabs=1e-11,
        )[0]
    )
    primary = 2 * branches[channel] * energy_weight(incoming_energy)
    return (box + primary) / (2 * model.mx)


@pytest.mark.parametrize(
    ("mx", "ma"), [(0.004, 0.003), (f_eff_g.x[0], 0.004), (0.006, 0.0042)]
)
def test_source_pair_cmb_respects_photon_table_floor(mx: float, ma: float) -> None:
    model = PseudoScalarMediator.from_source(
        PseudoScalarSource(
            dm_mass_mev=mx,
            mediator_mass_mev=ma,
            scale_mev=1.0,
            g_p=1.0,
            g_s=0.5,
            c_gamma=3000.0,
        )
    )
    branches = model.annihilation_branching_fractions(2 * mx)
    assert branches["a a"] > 0
    # Include the line at the floor itself. In the last card, only the
    # upper tail of the uniform box overlaps the first table segment.
    energy_ev, table = f_eff_g_data
    floor = energy_ev[0] / 1e6

    def energy_weight(energy: float) -> float:
        return energy * np.interp(energy * 1e6, energy_ev, table)

    expected = branches["g g"] * energy_weight(mx) / mx if mx >= floor else 0
    center = mx / 2
    half = np.sqrt((mx - ma) * (mx + ma)) / 2
    start = (floor - center) / half
    if start < 1:
        folded = quad(lambda t: energy_weight(center + half * t), start, 1)[0]
        expected += branches["a a"] * folded / mx
    assert model.f_eff_g(x_kd=np.inf) == pytest.approx(expected, rel=2e-13)
    assert model.f_eff_ep(x_kd=np.inf) == 0


def test_tau_missing_yield_is_not_a_zero() -> None:
    model = PseudoScalarMediator.from_source(
        PseudoScalarSource(
            dm_mass_mev=1800,
            mediator_mass_mev=4000,
            scale_mev=1e6,
            g_p=0.07,
            g_f={"tau": 0.01},
        )
    )
    assert model.annihilation_sigma_v(3600.0)["tau tau"] > 0
    with pytest.raises(NotImplementedError, match="tau"):
        model.total_spectrum(np.array([1.0]), 3600.0)


def test_exclusive_primary_vector_line_is_separate_from_continuum() -> None:
    model = hadron_model()
    q = 1050.0
    for fs, mass in (
        ("omega g", parameters.omega_mass),
        ("phi g", parameters.phi_mass),
    ):
        line = model.gamma_ray_lines(q, final_state=fs)[fs]
        assert line == {
            "energy": pytest.approx((q * q - mass * mass) / (2 * q), rel=2e-15),
            "bf": 1.0,
        }
        assert np.isfinite(model.dnde_photon(line["energy"], q, fs))
    leptons = lepton_model()
    assert leptons.positron_lines(110.0, final_state="e e") == {
        "e e": {"energy": 55.0, "bf": 1.0}
    }
    assert leptons.gamma_ray_lines(110.0, final_state="e e") == {}


def rest_hadron_model() -> PseudoScalarMediator:
    # Offset from the photon interference zero keeps both channels well
    # resolved; x_kd=infinity selects the explicit v=0 recombination limit.
    return PseudoScalarMediator.from_source(
        PseudoScalarSource(
            dm_mass_mev=150,
            mediator_mass_mev=320,
            scale_mev=1e6,
            g_p=0.07,
            c_f={"u": 1, "d": -1},
            c_gamma=-2.6273735588386168,
            theory="hls",
        ),
        anomaly_mass=850.0,
    )


def test_complete_hadronic_exact_rest_detector_against_direct_bin_fold() -> None:
    model = rest_hadron_model()
    lower, upper = 8.0, 125.0
    convolved = model.total_conv_spectrum_fn(lower, upper, 2 * model.mx, lambda _: 0.1)
    # Independent segmented 768-point Gauss-Legendre fold of the exclusive
    # continuum with the Gaussian bin probability, plus the primary line.
    # The 2e-5 tolerance covers the detector grid and linear spline.
    assert convolved.integral(lower, upper) == pytest.approx(
        0.759516803712641, rel=2e-5
    )


def test_complete_hadronic_exact_rest_deposition_against_direct_table_fold() -> None:
    model = rest_hadron_model()
    q = 300.0
    bfs = model.annihilation_branching_fractions(q)
    assert bfs["pi pi g"] > 0.1  # noqa: PLR2004 - substantial hadronic acceptance card
    assert model.annihilation_sigma_v_funcs()["a a"](q) == 0
    with pytest.raises(ValueError, match="other mixed"):
        model.f_eff()  # finite recombination velocity opens missing mode pairs.
    mixed = PseudoScalarMediator.from_source(
        replace(model.source, g_s=0.01), anomaly_mass=850.0
    )
    with pytest.raises(ValueError, match="other mixed"):
        mixed.annihilation_sigma_v(q)
    # Independent Gauss-Legendre energy fold of the actual conditional
    # production/decay kernel and deposition tables; no model interpolation.
    nodes, weights = np.polynomial.legendre.leggauss(512)
    expected = 0.0
    for product, lower in (
        ("photon", f_eff_g.x[0]),
        ("positron", parameters.electron_mass),
    ):
        energies = lower + (q / 2 - lower) * (nodes + 1) / 2
        density = _generic_yields.pipi_gamma_spectrum(
            energies,
            q,
            form_factor=model._source_rates.pion_form_factor,
            response=model._source_rates.unit_response(q),
            product=product,
            pion_mass=model._source_rates.radiative_vertices.pion_mass,
            order=24,
        )
        efficiencies = (
            f_eff_g(energies)
            if product == "photon"
            else f_eff_ep(
                np.maximum(energies - parameters.electron_mass, f_eff_ep.x[0])
            )
        )
        expected += (
            bfs["pi pi g"]
            * (q / 2 - lower)
            / 2
            * np.dot(weights, energies * density * efficiencies)
            * (1 if product == "photon" else 2)
            / (2 * model.mx)
        )
    expected += bfs["g g"] * f_eff_g(q / 2)
    # 5e-4 covers the independent energy rule and local 2048-point linear
    # preparation. A population or positron charge error is far larger.
    assert model.f_eff(x_kd=np.inf) == pytest.approx(expected, rel=5e-4)


def test_pair_invisible_decay_remains_in_the_physical_denominator() -> None:
    model = PseudoScalarMediator.from_source(
        PseudoScalarSource(
            dm_mass_mev=30,
            mediator_mass_mev=112,
            scale_mev=1000,
            g_p=0.01,
            g_f={"e": 0.001},
            c_gamma=30.0,
        )
    )
    widths = model.partial_widths()
    branch = widths["e e"] / widths["total"]
    assert widths["x x"] > 0
    q = 250.0
    beta = np.sqrt(1 - (224 / q) ** 2)
    speed = np.sqrt(1 - (2 * parameters.electron_mass / 112) ** 2)
    lo, hi = q / 4 * (1 - beta * speed), q / 4 * (1 + beta * speed)
    value = model.dnde_positron((lo + hi) / 2, q, "a a")
    assert value * (hi - lo) == pytest.approx(2 * branch, rel=3e-14)


@pytest.mark.parametrize(
    ("daughter", "e0"), [(0.0, 30.0), (0.511, 0.511), (0.511, 0.525), (0.511, 0.65)]
)
def test_double_boost_green_function_area_and_first_moment(
    daughter: float, e0: float
) -> None:
    model = lepton_model()
    a, b = np.arccosh(1.1), np.arccosh(1.25)
    sa, sb = np.sinh(a), np.sinh(b)
    if daughter:
        r = np.arccosh(e0 / daughter)
        distance = max(abs(a - b) - r, r - a - b, 0.0)
        lower = daughter * np.cosh(distance)
        upper = daughter * np.cosh(r + a + b)
        corners = [
            daughter * np.cosh(abs(x))
            for x in (abs(a - b) - r, abs(a - b) + r, a + b - r, a + b + r)
        ]
    else:
        lower = e0 * np.exp(-a - b)
        upper = e0 * np.exp(a + b)
        corners = [e0 * np.exp(-abs(a - b)), e0 * np.exp(abs(a - b))]
    points = sorted(set(x for x in corners if lower < x < upper))

    def density(e: float) -> float:
        return model._source_double_line(np.array([e]), e0, daughter, sa, sb)[0]

    area = quad(density, lower, upper, points=points, epsabs=1e-11, epsrel=1e-11)[0]
    moment = quad(
        lambda e: e * density(e),
        lower,
        upper,
        points=points,
        epsabs=1e-11,
        epsrel=1e-11,
    )[0]
    # Independent rapidity-length oracle: each line retains one particle and
    # its first moment gains exactly cosh(a)cosh(b), including massive daughters.
    assert area == pytest.approx(1.0, abs=2e-10)
    assert moment == pytest.approx(e0 * 1.1 * 1.25, rel=2e-10)
    outside = np.array([lower, upper])
    for _ in range(8):
        outside = np.array(
            [np.nextafter(outside[0], 0.0), np.nextafter(outside[1], np.inf)]
        )
    assert np.all(model._source_double_line(outside, e0, daughter, sa, sb) == 0)


def test_double_boost_equal_small_and_zero_boost_limits() -> None:
    model = lepton_model()
    x = 30.0
    a = 1e-5

    def scaled(u: float) -> float:
        energy = x * (1 + np.expm1(2 * a * u))
        return (
            model._source_double_line(
                np.array([energy]), x, 0.0, np.sinh(a), np.sinh(a)
            )[0]
            * energy
            * 2
            * a
        )

    assert quad(scaled, -1, 1, points=[0.0], epsabs=1e-9)[0] == pytest.approx(
        1.0, abs=2e-8
    )
    # One zero boost is the ordinary normalized box, not a discarded atom.
    moving = 0.3
    beta = np.tanh(moving)
    gamma = np.cosh(moving)
    center = gamma * x
    actual = model._source_double_line(
        np.array([center]), x, 0.0, 0.0, np.sinh(moving)
    )[0]
    assert actual == pytest.approx(1 / (2 * x * np.sinh(moving)), rel=2e-14)
    assert center - x * gamma * beta > 0
    with pytest.raises(ValueError, match="line/bin"):
        model._source_double_line(np.array([x]), x, 0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    ("daughter", "beta"), [(0.0, 0.4), (0.511, 0.4), (0.511, 1e-8)]
)
def test_vectorized_boost_primitive_matches_existing_interval_rule(
    daughter: float, beta: float
) -> None:
    model = lepton_model()
    start = max(0.01, np.nextafter(daughter, np.inf))
    grid = np.geomspace(start, 100.0, 2048)
    density = np.sqrt((grid - daughter) * (grid + daughter)) * np.exp(-grid / 5)
    energies = np.array(
        [max(daughter, 0.02), max(daughter, 0.6), 1.0, 10.0, 49.0, 150.0]
    )
    expected = dnde_boost_array(
        density, energies, beta, mass=daughter, rest_energies=grid
    )
    actual = model._source_boost_table(density, energies, beta, grid, mass=daughter)
    assert actual == pytest.approx(expected, rel=2e-11, abs=1e-14)


def pair_hadron_model() -> PseudoScalarMediator:
    return PseudoScalarMediator.from_source(
        PseudoScalarSource.gluonic(
            10.0,
            dm_mass_mev=490,
            mediator_mass_mev=450,
            scale_mev=1e6,
            g_p=0.31,
            theory="hls",
        ),
        anomaly_mass=850.0,
        allow_lo_extrapolation=True,
    )


def test_radiative_pair_pion_marginals_match_full_dalitz_weights() -> None:
    model = pair_hadron_model()
    mass, response = model._source_decay_mode
    pion, marginals = model._source_radiative_pions(128)
    parents, weights = _generic_yields._radiative.pipi_gamma_events(
        mass, model._source_rates.pion_form_factor, response, pion_mass=pion, order=96
    )
    for marginal in marginals:
        for power in (1, 2):
            expected = np.sum(weights * parents[marginal.label] ** power)
            actual = np.sum(marginal.weights * marginal.energies**power)
            # Independent coordinates and quadrature: fixed-Epi marginal
            # versus the maintained two-dimensional t,z event measure.
            assert actual == pytest.approx(expected, rel=2e-8)


def test_hadronic_pair_counts_energy_and_polarized_neutrino_moments() -> None:
    model = pair_hadron_model()
    q = 1000.0
    mass, response = model._source_decay_mode
    pion = model._source_rates.three_pion.pion_mass
    x = np.unique(
        np.concatenate(
            (
                np.geomspace(parameters.electron_mass, q / 2, 8192),
                np.linspace(parameters.electron_mass, q / 2, 8192),
            )
        )
    )
    neutral = model._source_boost_hadronic(x, q, "pi0 pi0 pi0", "positron")
    assert np.trapezoid(neutral, x) == pytest.approx(3 * 0.01174, rel=2e-5)
    photon_x = np.unique(
        np.concatenate(
            (np.geomspace(1e-6, q / 2, 8192), np.linspace(1e-6, q / 2, 8192))
        )
    )
    photons = model._source_boost_hadronic(photon_x, q, "pi0 pi0 pi0", "photon")
    assert np.trapezoid(photons, photon_x) == pytest.approx(
        3 * (2 * 0.98823 + 0.01174), rel=2e-5
    )
    energy = np.trapezoid(photon_x * photons, photon_x) + 2 * np.trapezoid(
        x * neutral, x
    )
    expected = q / 2 * parameters.neutral_pion_mass / pion * (0.98823 + 0.01174)
    assert energy == pytest.approx(expected, rel=3e-5)
    branches = model._pair_decays(q)
    positrons = model.dnde_positron(x, q, "a a")
    count = 2 * (
        branches["pi pi pi0"] * (1 + 0.01174)
        + branches["pi0 pi0 pi0"] * 3 * 0.01174
        + branches["pi pi g"]
    )
    assert np.trapezoid(positrons, x) == pytest.approx(count, rel=3e-4)
    nu_x = np.unique(
        np.concatenate(
            (np.geomspace(1e-6, q / 2, 8192), np.linspace(1e-6, q / 2, 8192))
        )
    )
    neutrinos = model.dnde_neutrino(nu_x, q, "a a")
    expected_counts = (
        2
        * (branches["pi pi pi0"] + branches["pi pi g"])
        * np.array([2.0, 4 * 0.999877, 0.0])
    )
    assert np.trapezoid(neutrinos, nu_x, axis=-1) == pytest.approx(
        expected_counts, rel=3e-4, abs=1e-12
    )
    # Independent massless-electron polarized Michel first moments in the
    # pion frame; 3e-4 includes finite-me corrections and table quadrature.
    mp, mm = parameters.charged_pion_mass, parameters.muon_mass
    gamma_mu = (mp * mp + mm * mm) / (2 * mp * mm)
    beta_mu = (mp * mp - mm * mm) / (mp * mp + mm * mm)
    rest = np.array(
        [
            0.999877 * gamma_mu * mm * (0.3 + 0.1 * beta_mu)
            + 0.000123 * (mp * mp - parameters.electron_mass**2) / (2 * mp),
            0.999877
            * (
                gamma_mu * mm * (0.35 - 0.05 * beta_mu) + (mp * mp - mm * mm) / (2 * mp)
            ),
            0.0,
        ]
    )
    gamma_sum = 0.0
    for fs in ("pi pi pi0", "pi pi g"):
        if fs == "pi pi pi0":
            marg = model._source_rates.three_pion.marginal_nodes(
                mass, channel="pi+ pi- pi0", response=response
            )
            boost = sum(np.sum(m.weights * m.energies) / pion for m in marg if m.charge)
        else:
            pm = model._source_rates.radiative_vertices.pion_mass
            parents, weights = _generic_yields._radiative.pipi_gamma_events(
                mass, model._source_rates.pion_form_factor, response, pion_mass=pm
            )
            boost = np.sum(weights * (parents["pi+"] + parents["pi-"])) / pm
        gamma_sum += branches[fs] * boost
    moments = np.trapezoid(neutrinos * nu_x, nu_x, axis=-1)
    assert moments == pytest.approx(
        2 * q / (2 * mass) * gamma_sum * rest, rel=3e-4, abs=1e-10
    )
    # Only the mediator's primary GG box reaches this energy; this pins the
    # physical B_gamma weight once per decay, outside all secondary continua.
    beta = np.sqrt(1 - (2 * mass / q) ** 2)
    assert model.dnde_photon(340.0, q, "a a") == pytest.approx(
        4 * branches["g g"] / (q / 2 * beta), rel=2e-13
    )


@pytest.mark.parametrize("product", ["photon", "positron", "neutrino"])
def test_pair_hadronic_preparation_converges(product: str) -> None:
    model = pair_hadron_model()
    energies = np.array([1.0, 10.0, 40.0, 80.0])
    actual = model._source_boost_hadronic(energies, 1000.0, "pi pi g", product)
    tighter = model._source_boost_hadronic(
        energies, 1000.0, "pi pi g", product, order=2048
    )
    assert actual == pytest.approx(tighter, rel=1e-4, abs=1e-11)

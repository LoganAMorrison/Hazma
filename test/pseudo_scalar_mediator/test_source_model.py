"""Actual TheoryAnn API checks for the generic source entry point."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.linalg import eigh

from hazma import parameters
from hazma.pseudo_scalar_mediator._generic_rates import GenericSourceRates
from hazma.pseudo_scalar_mediator._model import PseudoScalarMediator
from hazma.pseudo_scalar_mediator._source import PseudoScalarSource
from hazma.theory import TheoryAnn


def sources() -> list[PseudoScalarSource]:
    common = dict(dm_mass_mev=40, mediator_mass_mev=320, scale_mev=1e6, g_p=0.07)
    return [
        PseudoScalarSource.yukawa(0.1, **common),
        PseudoScalarSource.gluonic(1, **common),
        PseudoScalarSource.isovector(1e-5, **common),
        PseudoScalarSource.electron_only(0.008, **common),
        PseudoScalarSource.mixed_cp(
            g_s=0.04,
            g_p=0.07,
            g_e=0.008,
            dm_mass_mev=40,
            mediator_mass_mev=320,
            scale_mev=1e6,
        ),
    ]


@pytest.mark.parametrize(
    "source", sources(), ids=["yukawa", "gluonic", "isovector", "electron", "mixedCP"]
)
def test_public_from_source_rates_widths_and_provenance(
    source: PseudoScalarSource,
) -> None:
    raw = replace(source, representative="inverse-mass-singlet", qa=(1.0, 0.0, 0.0))
    model = PseudoScalarMediator.from_source(raw, anomaly_mass=850.0)
    assert isinstance(model, PseudoScalarMediator) and isinstance(model, TheoryAnn)
    assert model.source is raw
    assert model.source.fingerprint == raw.fingerprint
    assert model.evaluation_source.representative == "no-mass-mixing"
    assert model.mx == raw.dm_mass_mev and model.ma == raw.mediator_mass_mev
    with pytest.raises(FrozenInstanceError):
        model._source_card = source
    expected = GenericSourceRates(
        source=replace(raw, representative="no-mass-mixing"),
        anomaly_mass=850.0,
        project_qcd_pion=True,
    )
    q = np.array([79.0, 80.0, 180.0])
    rates = model.annihilation_sigma_v(q)
    reference = expected.annihilation_rates(q)
    for fs, value in reference.items():
        assert rates[fs] == pytest.approx(value, rel=2e-14, abs=1e-40)
    assert set(model.annihilation_sigma_v_funcs()) == set(
        model.list_annihilation_final_states()
    )
    assert set(model.annihilation_cross_section_funcs()) == set(
        model.list_annihilation_final_states()
    )
    branches = model.annihilation_branching_fractions(q)
    assert sum(branches.values()) == pytest.approx([0.0, 1.0, 1.0], abs=3e-15)
    assert np.isinf(model.annihilation_cross_sections(80.0)["g g"])
    assert model.partial_widths() == expected.physical_widths()
    assert sum(model.decay_branching_fractions().values()) == pytest.approx(
        1.0, abs=2e-15
    )
    assert model.annihilation_resonances()
    thresholds = model.annihilation_thresholds()
    assert thresholds["e e"] == 2 * parameters.electron_mass
    assert thresholds["a a"] > 0


def test_public_source_override_and_resonance_metadata() -> None:
    source = PseudoScalarSource.electron_only(
        0.008, dm_mass_mev=55, mediator_mass_mev=250, scale_mev=1e6, g_p=0.2
    )
    natural = PseudoScalarMediator.from_source(source)
    overridden = PseudoScalarMediator.from_source(
        replace(source, width_override_mev=1.0)
    )
    assert natural.partial_widths() == overridden.partial_widths()
    assert natural.decay_branching_fractions() == overridden.decay_branching_fractions()
    assert overridden.annihilation_resonances() == [(250.0, 1.0)]
    ratio = natural.annihilation_resonances()[0][1] ** 2
    assert overridden.annihilation_sigma_v(250.0)["e e"] == pytest.approx(
        natural.annihilation_sigma_v(250.0)["e e"] * ratio, rel=3e-15
    )
    with pytest.raises(ValueError, match="physical positive common-basis cut"):
        PseudoScalarMediator.from_source(
            replace(sources()[1], width_override_mev=0.01), anomaly_mass=850.0
        )
    with pytest.raises(ValueError, match="explicit anomaly_mass"):
        PseudoScalarMediator.from_source(sources()[1])


def test_source_rates_preserve_exclusive_hadrons_and_complete_guards() -> None:
    source = replace(sources()[1], theory="hls")
    model = PseudoScalarMediator.from_source(source, anomaly_mass=850.0)
    assert model.annihilation_sigma_v_funcs()["g g"](450.0) > 0
    assert model.annihilation_sigma_v_funcs()["pi pi pi0"](450.0) > 0
    with pytest.raises(ValueError, match="other mixed physical-mode pairs"):
        model.annihilation_sigma_v(450.0)
    with pytest.raises(ValueError, match="missing absorption"):
        model.annihilation_sigma_v_funcs()["phi g"](1050.0)
    extrapolated = PseudoScalarMediator.from_source(
        source, anomaly_mass=850.0, allow_lo_extrapolation=True
    )
    assert extrapolated.annihilation_sigma_v_funcs()["phi g"](1050.0) > 0
    modes = model.neutral_mode_metadata()
    assert np.any(~modes.in_domain)
    assert all(np.isfinite(m + w) for m, w in model.annihilation_resonances())


def test_generic_active_spectra_remain_explicitly_guarded() -> None:
    model = PseudoScalarMediator.from_source(sources()[3])
    queries = [
        lambda: model.dnde_photon(10.0, 180.0, "e e"),
        lambda: model.dnde_positron(10.0, 180.0, "e e"),
        lambda: model.dnde_neutrino(10.0, 180.0, "e e"),
        lambda: model.total_spectrum(np.array([10.0]), 180.0),
        lambda: model.gamma_ray_lines(180.0),
        lambda: model.positron_lines(180.0),
        lambda: model.total_conv_spectrum_fn(1.0, 100.0, 180.0, lambda _: 0.1),
        model.cmb_limit,
    ]
    for query in queries:
        with pytest.raises(NotImplementedError, match="source-yield adapter"):
            query()
    assert model.dnde_photon(10.0, 79.0, "e e") == 0
    assert model.total_spectrum(np.array([10.0]), 79.0) == pytest.approx([0.0])
    assert model.annihilation_sigma_v_funcs()["mu mu"](1e4) == 0


def low_pair_source(g_s: float = 0.0) -> PseudoScalarSource:
    return PseudoScalarSource(
        dm_mass_mev=65,
        mediator_mass_mev=55,
        scale_mev=1e6,
        g_s=g_s,
        g_p=0.31,
        c_f={"u": 1.0, "d": -1.0},
        g_f={"e": 0.001},
        theory="hls",
    )


def test_narrow_coherent_mediator_pair_against_independent_spin_integral() -> None:
    source = low_pair_source()
    model = PseudoScalarMediator.from_source(source, anomaly_mass=850.0)
    f, b0 = parameters.fpi, parameters.b0
    generators = np.array([[0.5, -0.5, 0], [1, 1, -2], [1, 1, 1]], dtype=float)
    generators[1] /= np.sqrt(12)
    generators[2] /= np.sqrt(6)
    masses = np.array(
        [
            parameters.up_quark_mass,
            parameters.down_quark_mass,
            parameters.strange_quark_mass,
        ]
    )
    epsilon = 2 * f * generators @ np.array([1.0, -1.0, 0.0]) / (2e6)
    kinetic = np.eye(4)
    kinetic[0, 0] += epsilon @ epsilon
    kinetic[0, 1:] = -epsilon
    kinetic[1:, 0] = -epsilon
    action = np.zeros((4, 4))
    action[0, 0] = 55.0**2
    action[1:, 1:] = 4 * b0 * (generators * masses) @ generators.T
    action[-1, -1] += 850.0**2
    squares, vectors = eigh(action, kinetic)
    index = int(np.argmax(abs(vectors[0])))
    mass = np.sqrt(squares[index])
    coupling = 0.31 * vectors[0, index]
    assert model.annihilation_thresholds()["a a"] == pytest.approx(2 * mass, rel=2e-15)
    q = 140.0
    s = q * q
    p2 = s / 4 - 65.0**2
    k2 = s / 4 - mass * mass
    a = s / 2 - mass * mass

    def spin(z: float) -> float:
        return (
            8
            * coupling**4
            * s
            * p2
            * k2
            * k2
            * z
            * z
            * (1 - 4 * p2 / s * z * z)
            / (a * a - 4 * p2 * k2 * z * z) ** 2
        )

    expected = (
        np.sqrt(1 - 4 * mass * mass / s)
        / (32 * np.pi * s)
        * quad(spin, -1, 1, epsabs=1e-12)[0]
    )
    rates = model.annihilation_sigma_v(q)
    assert rates["a a"] == pytest.approx(expected, rel=3e-13)
    assert rates["total"] == pytest.approx(
        sum(v for k, v in rates.items() if k != "total"), rel=2e-15
    )
    assert model.annihilation_sigma_v_funcs()["a a"](q) == pytest.approx(
        expected, rel=3e-13
    )
    assert model.annihilation_branching_fractions(q)["a a"] > 0
    # aa is implemented; a-light-other and higher multiplicities remain guarded.
    with pytest.raises(ValueError, match="three-neutral-mode"):
        model.annihilation_sigma_v(170.0)
    with pytest.raises(ValueError, match="other mixed physical-mode pairs"):
        model.annihilation_sigma_v(np.array([140.0, 200.0]))


def test_coherent_mixed_cp_pair_initial_s_wave() -> None:
    model = PseudoScalarMediator.from_source(low_pair_source(0.13), anomaly_mass=850.0)
    system = model._source_rates.neutral_system
    squares, vectors = eigh(system.mass_matrix, system.kinetic_matrix)
    index = int(np.argmax(abs(vectors[0])))
    mass = np.sqrt(squares[index])
    residue = vectors[0, index]
    r = (mass / 65) ** 2
    expected = (
        (0.13 * residue) ** 2
        * (0.31 * residue) ** 2
        * np.sqrt(1 - r)
        / (2 * np.pi * 65**2 * (2 - r) ** 2)
    )
    assert model.annihilation_sigma_v(130.0)["a a"] == pytest.approx(
        expected, rel=2e-13
    )
    assert np.isinf(model.annihilation_cross_sections(130.0)["a a"])


def test_explicit_zero_override_off_pole_and_coupled_singularity() -> None:
    source = PseudoScalarSource.electron_only(
        0.008, dm_mass_mev=55, mediator_mass_mev=250, scale_mev=1e6, g_p=0.2
    )
    natural = PseudoScalarMediator.from_source(source)
    zero = PseudoScalarMediator.from_source(replace(source, width_override_mev=0.0))
    assert zero.source.width_override_mev == 0.0
    assert source.width_override_mev is None
    assert zero.partial_widths() == natural.partial_widths()
    assert zero.annihilation_resonances() == [(250.0, 0.0)]
    expected = (
        0.2**2
        * 0.008**2
        * 110.0**2
        * np.sqrt(1 - (2 * parameters.electron_mass / 110) ** 2)
        / (8 * np.pi * (110.0**2 - 250.0**2) ** 2)
    )
    assert zero.annihilation_sigma_v(110.0)["e e"] == pytest.approx(expected, rel=3e-15)
    with pytest.raises(ValueError, match="undamped singular pole"):
        zero.annihilation_sigma_v(250.0)
    with pytest.raises(ValueError, match="undamped singular pole"):
        zero.annihilation_sigma_v_funcs()["e e"](250.0)

    # At one ulp the factored pole distance retains float64 relative precision.
    q = np.nextafter(250.0, [-np.inf, np.inf])
    expected_neighbors = (
        0.2**2
        * 0.008**2
        * q**2
        * np.sqrt(1 - (2 * parameters.electron_mass / q) ** 2)
        / (8 * np.pi * (q - 250) ** 2 * (q + 250) ** 2)
    )
    np.testing.assert_allclose(
        zero.annihilation_sigma_v(q)["e e"], expected_neighbors, rtol=3e-15, atol=0
    )

    pair = zero.annihilation_sigma_v_funcs()["a a"]
    assert pair(250.0) == 0
    assert pair(510.0) > 0
    np.testing.assert_array_equal(pair(np.array([250.0, 510.0])), [0, pair(510.0)])


def test_exact_rest_missing_pair_guard_tracks_nonzero_incoming_spin() -> None:
    source = PseudoScalarSource(
        dm_mass_mev=150,
        mediator_mass_mev=320,
        scale_mev=1e6,
        g_p=0.07,
        c_f={"u": 1.0, "d": -1.0},
        theory="hls",
    )
    pure = PseudoScalarMediator.from_source(source, anomaly_mass=850.0)
    assert pure.annihilation_sigma_v(300.0)["total"] > 0
    assert pure.annihilation_sigma_v_funcs()["a a"](300.0) == 0
    with pytest.raises(ValueError, match="other mixed physical-mode pairs"):
        pure.annihilation_sigma_v(np.nextafter(300.0, np.inf))
    mixed = PseudoScalarMediator.from_source(
        replace(source, g_s=0.01), anomaly_mass=850.0
    )
    with pytest.raises(ValueError, match="other mixed physical-mode pairs"):
        mixed.annihilation_sigma_v(300.0)


def test_public_coherent_photon_uses_stable_common_cut_numerator() -> None:
    source = PseudoScalarSource(
        dm_mass_mev=150,
        mediator_mass_mev=320,
        scale_mev=1e6,
        g_p=0.07,
        c_f={"u": 1.0, "d": -1.0},
        c_gamma=-2.6271108477538414 * (1 + 1e-8),
        theory="hls",
    )
    model = PseudoScalarMediator.from_source(source, anomaly_mass=850.0)
    system = model._source_rates.neutral_system
    expected = system.photon_rate(
        300.0, additional_cuts=model._source_rates.additional_cuts(300.0)
    )
    assert expected > 0
    assert model.annihilation_sigma_v(300.0)["g g"] == pytest.approx(
        expected, rel=2e-14, abs=0
    )
    assert model.annihilation_sigma_v_funcs()["g g"](300.0) == pytest.approx(
        expected, rel=2e-14, abs=0
    )


def test_mixed_rest_presence_survives_an_underflowing_coupling_product() -> None:
    source = PseudoScalarSource(
        dm_mass_mev=150,
        mediator_mass_mev=320,
        scale_mev=1e6,
        g_s=1e-200,
        g_p=1e-124,
        c_f={"u": 1.0, "d": -1.0},
        theory="hls",
    )
    assert source.g_s * source.g_p == 0
    model = PseudoScalarMediator.from_source(source, anomaly_mass=850.0)
    with pytest.raises(ValueError, match="other mixed physical-mode pairs"):
        model.annihilation_sigma_v(300.0)


def test_exclusive_isolated_s_channels_ignore_unresolved_pair_kinematics() -> None:
    source = PseudoScalarSource(
        dm_mass_mev=1e-6,
        mediator_mass_mev=1e-3,
        scale_mev=1e6,
        g_s=0.1,
        g_p=0.2,
        g_f={"e": 0.008},
    )
    model = PseudoScalarMediator.from_source(source)
    rates = model.annihilation_sigma_v_funcs()
    with pytest.raises(ValueError, match="Collinear"):
        rates["a a"](500.0)
    for name in ("e e", "g g"):
        value = rates[name](500.0)
        assert 0 < value < np.inf
        np.testing.assert_array_equal(rates[name](np.array([0.0, 500.0])), [0, value])


def test_suppressed_photon_only_mode_keeps_physical_branch() -> None:
    source = PseudoScalarSource(
        dm_mass_mev=65,
        mediator_mass_mev=55,
        scale_mev=1e6,
        g_p=0.31,
        c_f={"u": 1.0, "d": -1.0},
        c_gamma=0.3971063516332237,
    )
    model = PseudoScalarMediator.from_source(source, anomaly_mass=850.0)
    # Cancellation amplifies eigensolver roundoff. Project the amplitude in
    # the same generalized basis so this pin is portable across LAPACK builds.
    neutral = model._source_rates.neutral_system
    squares, vectors = eigh(neutral.mass_matrix, neutral.kinetic_matrix)
    mass = np.sqrt(squares[0])
    vertex = neutral.photon_couplings(mass) @ vectors[:, 0]
    expected = mass**3 * abs(vertex) ** 2 / (64 * np.pi)
    suppressed_width_ceiling_mev = 1e-29
    assert 0 < expected < suppressed_width_ceiling_mev
    assert model.partial_widths()["g g"] == pytest.approx(expected, rel=2e-14, abs=0)
    assert model.decay_branching_fractions()["g g"] == 1


def test_coherent_mixed_photon_rate_above_rest_against_dense_inverse() -> None:
    source = PseudoScalarSource(
        dm_mass_mev=40,
        mediator_mass_mev=320,
        scale_mev=1e6,
        g_p=0.07,
        g_s=0.19,
        c_f={"u": 1.0, "d": -1.0},
    )
    model = PseudoScalarMediator.from_source(source, anomaly_mass=850.0)
    engine = model._source_rates
    neutral = engine.neutral_system
    q = 180.0
    kernel = (
        q**2 * neutral.kinetic_matrix
        - neutral.mass_matrix
        + 1j * sum(engine.cut_matrices(q).values())
    )
    response = np.linalg.solve(kernel, [1.0, 0.0, 0.0, 0.0])
    amplitude = neutral.photon_couplings(q) @ response
    spin = source.g_p**2 + source.g_s**2 * (1 - (2 * model.mx / q) ** 2)
    expected = q**4 * spin * abs(amplitude) ** 2 / (64 * np.pi)
    # Allow roundoff between the selected-basis solve and canonical determinants.
    assert model.annihilation_sigma_v(q)["g g"] == pytest.approx(
        expected, rel=2e-13, abs=0
    )

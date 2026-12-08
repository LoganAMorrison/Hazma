"""Generic assembly pins independent of its observation adapter."""

import cmath
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad

from hazma import parameters
from hazma.pseudo_scalar_mediator._generic_rates import GenericSourceRates
from hazma.pseudo_scalar_mediator._radiative import ChiralRadiativeVertices
from hazma.pseudo_scalar_mediator._source import PseudoScalarSource


def family_sources() -> list[PseudoScalarSource]:
    common = dict(dm_mass_mev=40, mediator_mass_mev=320, scale_mev=1e6, g_p=0.07)
    return [
        PseudoScalarSource.yukawa(0.1, **common),
        PseudoScalarSource.gluonic(1.0, **common),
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
    "source",
    family_sources(),
    ids=["yukawa", "gluonic", "isovector", "electron", "mixedCP"],
)
def test_five_actual_source_families(source: PseudoScalarSource) -> None:
    assembly = GenericSourceRates(source=source, anomaly_mass=850.0)
    energy = np.array([79.0, 80.0, 180.0])
    rates = assembly.annihilation_rates(energy)
    assert rates["total"][0] == 0
    assert np.all(rates["total"][1:] > 0)
    assert rates["total"][2] == pytest.approx(
        assembly.annihilation_rates(180.0)["total"], rel=2e-14
    )
    branches = assembly.annihilation_branching_fractions(energy)
    assert sum(branches.values()) == pytest.approx([0.0, 1.0, 1.0], abs=4e-15)
    assert np.isinf(assembly.cross_sections(80.0)["g g"])
    widths = assembly.physical_widths()
    assert widths["x x"] > 0
    assert widths["total"] == pytest.approx(
        sum(v for k, v in widths.items() if k != "total"), rel=2e-15
    )
    assert sum(assembly.decay_branching_fractions().values()) == pytest.approx(
        1.0, abs=2e-15
    )


def test_independent_mixed_cp_lepton_and_width_normalization() -> None:
    source = PseudoScalarSource.mixed_cp(
        g_s=0.13,
        g_p=-0.2,
        g_e=0.008,
        dm_mass_mev=55,
        mediator_mass_mev=250,
        scale_mev=1e6,
        width_override_mev=0.4,
    )
    assembly = GenericSourceRates(source=source)
    q = np.array([110.0, np.nextafter(110.0, np.inf), 120.0, 250.0])
    beta = np.sqrt(((q - 110) / q) * (2 - (q - 110) / q))
    outgoing = np.sqrt(1 - (2 * parameters.electron_mass / q) ** 2)
    denominator = (q * q - 250**2) ** 2 + (250 * 0.4) ** 2
    expected = (
        (0.2**2 + 0.13**2 * beta**2)
        * 0.008**2
        * q
        * q
        * outgoing
        / (8 * np.pi * denominator)
    )
    # Independent spin averages and two-body phase space, roundoff tolerance.
    assert assembly.annihilation_rates(q)["e e"] == pytest.approx(expected, rel=3e-14)
    dark_beta = np.sqrt(1 - (110 / 250) ** 2)
    expected_dark = 250 * (0.2**2 * dark_beta + 0.13**2 * dark_beta**3) / (8 * np.pi)
    assert assembly.physical_widths()["x x"] == pytest.approx(expected_dark, rel=2e-15)
    cs = assembly.cross_sections(q)["e e"]
    assert np.isinf(cs[0])
    assert cs[1:] * 2 * beta[1:] == pytest.approx(expected[1:], rel=3e-14)


def test_override_is_propagator_only_and_coherent_requires_positive_cut() -> None:
    source = PseudoScalarSource.electron_only(
        0.008, dm_mass_mev=55, mediator_mass_mev=250, scale_mev=1e6, g_p=0.2
    )
    natural = GenericSourceRates(source=source)
    overridden = GenericSourceRates(source=replace(source, width_override_mev=1.0))
    assert natural.physical_widths() == overridden.physical_widths()
    assert natural.decay_branching_fractions() == overridden.decay_branching_fractions()
    assert overridden.propagator_width() == 1.0
    ratio = (natural.propagator_width() / overridden.propagator_width()) ** 2
    assert overridden.annihilation_rates(250.0)["e e"] == pytest.approx(
        natural.annihilation_rates(250.0)["e e"] * ratio, rel=3e-15
    )
    hadronic = replace(family_sources()[1], width_override_mev=0.01)
    with pytest.raises(ValueError, match="physical positive common-basis cut"):
        GenericSourceRates(source=hadronic, anomaly_mass=850.0)


def test_same_inverse_optical_identity_and_exclusive_rates() -> None:
    source = replace(family_sources()[0], theory="hls", g_s=0.025)
    assembly = GenericSourceRates(source=source, anomaly_mass=850.0)
    q = 450.0
    cuts = assembly.cut_matrices(q)
    response = assembly.unit_response(q)
    system = assembly.neutral_system
    kernel = (
        q * q * system.kinetic_matrix - system.mass_matrix + 1j * sum(cuts.values())
    )
    independent = np.linalg.solve(kernel, np.array([1.0, 0.0, 0.0, 0.0]))
    assert response == pytest.approx(independent, rel=2e-11, abs=1e-22)
    contractions = {
        name: float(np.real(response.conj() @ cut @ response))
        for name, cut in cuts.items()
    }
    # Hermitian Gram ownership yields the optical identity with every cut once.
    assert -response[0].imag == pytest.approx(sum(contractions.values()), rel=2e-12)
    factor = source.g_p**2 + source.g_s**2 * (1 - (80 / q) ** 2)
    rates = assembly.annihilation_rates(q, require_complete=False)
    for name, value in contractions.items():
        eigenvalues = np.linalg.eigvalsh(cuts[name])
        scale = max(np.max(abs(cuts[name])), np.finfo(float).tiny)
        assert eigenvalues[0] >= -1e-13 * scale
        if name != "x x":
            assert rates[name] == pytest.approx(factor * value, rel=2e-12, abs=1e-40)
    assert "x x" not in rates and "total" not in rates
    with pytest.raises(ValueError, match="mixed physical-mode pairs"):
        assembly.annihilation_rates(q)


def test_rotation_invariant_full_gram_rates() -> None:
    source = replace(family_sources()[1], theory="hls")
    first = GenericSourceRates(
        source=replace(source, qa=(1.0, 0.0, 0.0)),
        anomaly_mass=850.0,
        canonical_representation=False,
    )
    second = GenericSourceRates(
        source=replace(source, qa=(0.0, 0.0, 1.0)),
        anomaly_mass=850.0,
        canonical_representation=False,
    )
    a = first.annihilation_rates(450.0, require_complete=False)
    b = second.annihilation_rates(450.0, require_complete=False)
    for channel in a:
        # The action and all bare cuts transform by the same real congruence.
        assert a[channel] == pytest.approx(b[channel], rel=5e-9, abs=1e-38)


def test_matched_chpt_wzw_limit_and_independent_cut() -> None:
    assembly = GenericSourceRates(source=family_sources()[2], anomaly_mass=850.0)
    system = assembly.neutral_system
    rho = 1e8
    hls = ChiralRadiativeVertices(
        flavor_columns=tuple(map(tuple, system.hls_flavor_columns)),
        decay_constant=system.decay_constant,
        rho_mass=rho,
        rho_width=0.0,
        g=rho / (np.sqrt(2) * system.decay_constant),
        pion_mass=0.01,
    )
    constant = assembly.pion_form_factor(450.0, np.asarray(1e5), np.asarray(0.1))
    # Low-momentum HLS+KSRF gives outgoing -e*d_u/(2pi²f²), including signs.
    assert constant == pytest.approx(
        hls.pion_form_factor(450.0, np.asarray(1e5), np.asarray(0.1)),
        rel=1e-10,
        abs=1e-25,
    )
    q = 450.0
    mass = assembly.radiative_vertices.pion_mass
    phase = quad(
        lambda t: (q * q - t) ** 3
        * t
        * (1 - 4 * mass * mass / t) ** 1.5
        / (6144 * np.pi**3 * q * q),
        4 * mass * mass,
        q * q,
        epsabs=1e-9,
        epsrel=1e-11,
    )[0]
    expected = phase * np.outer(constant, constant.conj())
    assert assembly.cut_matrices(q)["pi pi g"] == pytest.approx(
        expected, rel=2e-11, abs=1e-30
    )
    assert "omega g" not in assembly.cut_matrices(q)


def test_hls_phi_requires_explicit_common_lo_extrapolation() -> None:
    source = replace(family_sources()[1], theory="hls")
    bounded = GenericSourceRates(source=source, anomaly_mass=850.0)
    with pytest.raises(ValueError, match="missing absorption"):
        bounded.annihilation_rates(1050.0, require_complete=False)
    extended = GenericSourceRates(
        source=source, anomaly_mass=850.0, allow_lo_extrapolation=True
    )
    rates = extended.annihilation_rates(
        np.array([1000.0, 1050.0, 1100.0]), require_complete=False
    )
    assert rates["phi g"][0] == 0 and np.all(rates["phi g"][1:] > 0)
    assert np.all(rates["omega g"] > 0) and np.all(rates["pi pi pi0"] > 0)
    with pytest.raises(ValueError, match="mixed physical-mode pairs"):
        extended.annihilation_rates(1050.0)
    with pytest.raises(ValueError, match="1100"):
        extended.annihilation_rates(1100.1, require_complete=False)


def test_mode_cuts_and_pure_pair_are_not_replaced_by_override() -> None:
    assembly = GenericSourceRates(source=family_sources()[1], anomaly_mass=850.0)
    modes = assembly.narrow_modes()
    assert np.any(~modes.in_domain)
    assert np.all(np.isnan(modes.pole_estimates[~modes.in_domain]))
    assert (
        modes.vectors.T @ assembly.neutral_system.kinetic_matrix @ modes.vectors
        == pytest.approx(np.eye(4), abs=2e-15)
    )
    for index in np.flatnonzero(modes.in_domain):
        mass = modes.masses[index]
        for name, cut in assembly.cut_matrices(mass).items():
            expected = (
                np.real(modes.vectors[:, index].conj() @ cut @ modes.vectors[:, index])
                / mass
            )
            assert modes.partial_widths[name][index] == pytest.approx(
                expected, rel=1e-10, abs=1e-30
            )
    pair_source = PseudoScalarSource.electron_only(
        0.001,
        dm_mass_mev=147,
        mediator_mass_mev=112,
        scale_mev=1000,
        g_p=0.31,
        c_gamma=30.0,
    )
    pair = GenericSourceRates(source=pair_source)
    assert pair.annihilation_rates(310.0)["a a"] == pytest.approx(
        7.1109148634465840022e-11, rel=2e-13
    )
    with pytest.raises(ValueError, match="three-mediator"):
        pair.annihilation_rates(337.0)


def _independent_loop(q: float, mass: float) -> complex:
    tau = (2 * mass / q) ** 2
    if tau >= 1:
        f = cmath.asin(1 / np.sqrt(tau))
    else:
        beta = np.sqrt(1 - tau)
        f = np.pi / 2 + 0.5j * np.log((1 + beta) / (1 - beta))
    return -tau * f * f


def _independent_card_rates(source: PseudoScalarSource, q: float) -> dict[str, float]:
    """Use the original unrotated action, not production matching or cut helpers."""
    assert not any(source.c_f.values())
    alpha = parameters.alpha_em
    quarks = ("u", "d", "s")
    masses = np.array([parameters.standard_model_masses[q] for q in quarks])
    density = np.array([source.g_f[q] for q in quarks])
    h = alpha * source.c_gamma / (2 * np.pi * source.scale_mev)
    for flavor, weight in (
        ("c", 4 / 3),
        ("b", 1 / 3),
        ("t", 4 / 3),
        ("e", 1),
        ("mu", 1),
        ("tau", 1),
    ):
        mass = parameters.standard_model_masses[flavor]
        h += (
            alpha
            / np.pi
            * weight
            * source.g_f[flavor]
            / mass
            * _independent_loop(q, mass)
        )

    def width(energy: float, flavor: str) -> float:
        mass = parameters.standard_model_masses[flavor]
        beta = np.sqrt(max(0.0, 1 - (2 * mass / energy) ** 2))
        return energy * beta * source.g_f[flavor] ** 2 / (8 * np.pi)

    beta = np.sqrt(1 - (2 * source.dm_mass_mev / q) ** 2)
    incoming = source.g_p**2 + source.g_s**2 * beta**2
    hadronic = bool(
        source.c_g or any(source.g_f[q] for q in ("u", "d", "s", "c", "b", "t"))
    )
    if not hadronic:
        ma = source.mediator_mass_mev
        hm = alpha * source.c_gamma / (2 * np.pi * source.scale_mev)
        for flavor in ("e", "mu", "tau"):
            mass = parameters.standard_model_masses[flavor]
            hm += (
                alpha / np.pi * source.g_f[flavor] / mass * _independent_loop(ma, mass)
            )
        dark_beta = np.sqrt(max(0.0, 1 - (2 * source.dm_mass_mev / ma) ** 2))
        total = sum(width(ma, flavor) for flavor in ("e", "mu", "tau"))
        total += (
            ma
            * dark_beta
            * (source.g_p**2 + source.g_s**2 * dark_beta**2)
            / (8 * np.pi)
        )
        total += ma**3 * abs(hm) ** 2 / (64 * np.pi)
        response = 1 / (q * q - ma * ma + 1j * ma * total)
        return {
            "g g": incoming * abs(response) ** 2 * q**4 * abs(h) ** 2 / (64 * np.pi),
            "e e": incoming * abs(response) ** 2 * q * width(q, "e"),
        }
    f, b0 = parameters.fpi, parameters.b0
    generators = np.array([[0.5, -0.5, 0], [1, 1, -2], [1, 1, 1]], dtype=float)
    generators[1] /= np.sqrt(12)
    generators[2] /= np.sqrt(6)
    gluon = source.c_g / source.scale_mev - sum(
        source.g_f[q] / parameters.standard_model_masses[q] for q in ("c", "b", "t")
    )
    mass = np.zeros((4, 4))
    mass[1:, 1:] = 4 * b0 * (generators * masses) @ generators.T
    mass[-1, -1] += 850.0**2
    mass[0, 1:] = 2 * f * b0 * (generators @ density)
    shift = f * gluon / np.sqrt(6)
    mass[0, -1] += 850.0**2 * shift
    mass[1:, 0] = mass[0, 1:]
    mass[0, 0] = source.mediator_mass_mev**2 + 850.0**2 * shift**2
    photon = np.array(
        [
            h,
            alpha / (np.pi * f),
            alpha / (np.sqrt(3) * np.pi * f),
            alpha * np.sqrt(8 / 3) / (np.pi * f),
        ],
        dtype=complex,
    )
    cuts = {"g g": q**4 * np.outer(photon.conj(), photon) / (64 * np.pi)}
    for flavor in ("e", "mu", "tau"):
        cut = np.zeros((4, 4))
        cut[0, 0] = q * width(q, flavor)
        cuts[f"{flavor} {flavor}"] = cut
    dark = np.zeros((4, 4))
    dark[0, 0] = q * q * beta * (source.g_p**2 + source.g_s**2 * beta**2) / (8 * np.pi)
    kernel = q * q * np.eye(4) - mass + 1j * (dark + sum(cuts.values()))
    response = np.linalg.solve(kernel, np.array([1.0, 0.0, 0.0, 0.0]))
    return {
        name: incoming * float(np.real(response.conj() @ cut @ response))
        for name, cut in cuts.items()
    }


@pytest.mark.parametrize(
    "source",
    family_sources(),
    ids=["yukawa", "gluonic", "isovector", "electron", "mixedCP"],
)
def test_five_cards_against_unrotated_independent_action(
    source: PseudoScalarSource,
) -> None:
    expected = _independent_card_rates(source, 180.0)
    actual = GenericSourceRates(source=source, anomaly_mass=850.0).annihilation_rates(
        180.0
    )
    for name in ("g g", "e e"):
        # Independent original QCD/gluon anchor and explicit complex triangles;
        # transformed neutral solves can incur a few ulps of cancellation.
        assert actual[name] == pytest.approx(expected[name], rel=2e-10, abs=1e-40)


def test_derivative_card_and_anomaly_shift_at_zero_effective_electron_coupling() -> (
    None
):
    scale = 1e6
    source = PseudoScalarSource(
        dm_mass_mev=40,
        mediator_mass_mev=250,
        scale_mev=scale,
        g_p=0.07,
        c_f={"e": 1},
        g_f={"e": -parameters.electron_mass / scale},
    )
    assembly = GenericSourceRates(source=source)
    assert assembly.physical_widths()["e e"] == 0
    assert assembly.annihilation_rates(180.0)["e e"] == 0
    # B1-(B1-1)=1: the derivative anomaly survives an exact on-shell
    # fermion-coupling cancellation and fixes the regular photon amplitude.
    expected = 250**3 * (parameters.alpha_em / (np.pi * scale)) ** 2 / (64 * np.pi)
    assert assembly.physical_widths()["g g"] == pytest.approx(expected, rel=2e-14)
    derivative = PseudoScalarSource(
        dm_mass_mev=40,
        mediator_mass_mev=320,
        scale_mev=scale,
        g_p=0.07,
        c_f={"u": 1, "d": -1},
        c_gamma=-3,
        theory="hls",
    )
    first = GenericSourceRates(source=derivative, anomaly_mass=850.0)
    second = GenericSourceRates(
        source=replace(derivative, representative="inverse-mass-singlet"),
        anomaly_mass=850.0,
    )
    a = first.annihilation_rates(450.0, require_complete=False)
    b = second.annihilation_rates(450.0, require_complete=False)
    for channel in a:
        assert a[channel] == pytest.approx(b[channel], rel=5e-9, abs=1e-38)


def test_zero_source_and_out_of_domain_are_distinct() -> None:
    source = family_sources()[1]
    zero = GenericSourceRates(source=replace(source, g_s=0, g_p=0), anomaly_mass=850.0)
    assert zero.annihilation_rates(np.array([50.0, 5000.0]))["total"].tolist() == [
        0.0,
        0.0,
    ]
    assert all(v == 0 for v in zero.annihilation_branching_fractions(5000.0).values())
    active = GenericSourceRates(source=source, anomaly_mass=850.0)
    with pytest.raises(ValueError, match="missing absorption"):
        active.annihilation_rates(np.array([180.0, 601.0]), require_complete=False)
    with pytest.raises(ValueError, match="explicit anomaly_mass"):
        GenericSourceRates(source=source)


def test_projected_common_mass_widths_and_conditional_inputs() -> None:
    source = replace(family_sources()[1], mediator_mass_mev=450.0, theory="hls")
    bare = GenericSourceRates(source=source, anomaly_mass=850.0)
    with pytest.raises(ValueError, match="external-pion LSZ projection"):
        bare.physical_widths()
    projected = GenericSourceRates(
        source=source, anomaly_mass=850.0, project_qcd_pion=True
    )
    assert projected.three_pion.neutral_pion_vector == pytest.approx(
        projected.qcd_pion_vector, abs=1e-16
    )
    widths = projected.physical_widths()
    assert widths["pi pi pi0"] > 0 and widths["pi0 pi0 pi0"] > 0
    assert sum(projected.decay_branching_fractions().values()) == pytest.approx(
        1.0, abs=2e-15
    )
    # The same generator, cut owner and unit response are available for the
    # yield adapter; no separate production mixing angle belongs in a fold.
    response = projected.unit_response(450.0)
    marginals = projected.three_pion.marginal_nodes(
        450.0, channel="pi+ pi- pi0", response=response
    )
    assert len(marginals) == 3  # noqa: PLR2004 - three labeled pions per event
    assert [np.sum(m.weights) for m in marginals] == pytest.approx(
        [1.0, 1.0, 1.0], rel=2e-12
    )
    larger = GenericSourceRates(
        source=replace(source, mediator_mass_mev=560.0),
        anomaly_mass=850.0,
        project_qcd_pion=True,
    )
    with pytest.raises(ValueError, match="higher-multiplicity hadronic widths"):
        larger.physical_widths()


def test_projected_representative_residual_and_isospin_suppression() -> None:
    source = replace(family_sources()[1], mediator_mass_mev=450.0, theory="hls")
    first = GenericSourceRates(
        source=replace(source, qa=(1.0, 0.0, 0.0)),
        anomaly_mass=850.0,
        canonical_representation=False,
        project_qcd_pion=True,
    )
    second = GenericSourceRates(
        source=replace(source, qa=(0.0, 0.0, 1.0)),
        anomaly_mass=850.0,
        canonical_representation=False,
        project_qcd_pion=True,
    )
    a = first.annihilation_rates(450.0, require_complete=False)["pi pi pi0"]
    b = second.annihilation_rates(450.0, require_complete=False)["pi pi pi0"]
    # This integration regression records a limitation, not physical precision:
    # an O(isospin²) vertex residual is enhanced in a suppressed gluonic channel.
    assert b / a - 1 == pytest.approx(-0.029581283815819592, abs=2e-10)
    generators = np.array([[0.5, -0.5, 0], [1, 1, -2], [1, 1, 1]], dtype=float)
    generators[1] /= np.sqrt(12)
    generators[2] /= np.sqrt(6)
    f, b0 = parameters.fpi, parameters.b0
    original = np.array(first.neutral_system.light_quark_masses)
    mean = (original[0] + original[1]) / 2
    qa1 = np.array([1.0, 0.0, 0.0])
    qa2 = np.array([0.0, 0.0, 1.0])
    r = (qa2 - qa1) / (2 * source.scale_mev)
    delta = 2 * f * (generators @ r)
    residuals = []
    for factor in (1.0, 0.5, 0.25):
        masses = original.copy()
        masses[0] = mean + factor * (original[0] - mean)
        masses[1] = mean + factor * (original[1] - mean)
        h = 4 * b0 * (generators * masses) @ generators.T
        h[-1, -1] += 850.0**2
        _, vectors = np.linalg.eigh(h)
        vector = vectors[:, 0]
        if vector[0] < 0:
            vector = -vector
        proto = first.three_pion
        one = replace(
            proto,
            axial=tuple(qa1 / (2 * source.scale_mev)),
            pseudoscalar=tuple(-masses * qa1 / source.scale_mev),
            light_masses=tuple(masses),
            neutral_pion_vector=tuple(vector),
        )
        two = replace(
            one,
            axial=tuple(qa2 / (2 * source.scale_mev)),
            pseudoscalar=tuple(-masses * qa2 / source.scale_mev),
        )
        q = 450.0
        x = (4 * proto.pion_mass**2 + (q - proto.pion_mass) ** 2) / 2
        b1 = one.bare_amplitude(q, x, channel="pi+ pi- pi0")
        b2 = two.bare_amplitude(q, x, channel="pi+ pi- pi0")
        residual = b2[0] - (b1[0] - delta @ b1[1:])
        diagonal = vector @ generators
        expected = (
            -2
            * b0
            * (masses[0] - masses[1])
            * (r[0] - r[1])
            * (diagonal[0] + diagonal[1])
            / (3 * f)
        )
        assert residual == pytest.approx(expected, rel=2e-10, abs=1e-20)
        residuals.append(residual)
    # The full trace projection independently fixes both powers of mu-md.
    assert residuals[1] / residuals[0] == pytest.approx(0.25, rel=2e-3)
    assert residuals[2] / residuals[1] == pytest.approx(0.25, rel=2e-3)


def test_mixed_cp_pair_dispatch_retains_threshold_s_wave() -> None:
    source = PseudoScalarSource.mixed_cp(
        g_s=0.13,
        g_p=0.2,
        g_e=0.001,
        dm_mass_mev=147,
        mediator_mass_mev=112,
        scale_mev=1e6,
    )
    assembly = GenericSourceRates(source=source)
    r = (112 / 147) ** 2
    expected = 0.13**2 * 0.2**2 * np.sqrt(1 - r) / (2 * np.pi * 147**2 * (2 - r) ** 2)
    assert assembly.annihilation_rates(294.0)["a a"] == pytest.approx(
        expected, rel=2e-13
    )
    assert np.isinf(assembly.cross_sections(294.0)["a a"])


def test_fixed_canonical_physical_chart_removes_raw_qa_dependence() -> None:
    source = replace(family_sources()[2], mediator_mass_mev=450.0, theory="hls")
    for representative in ("no-mass-mixing", "inverse-mass-singlet"):
        a = GenericSourceRates(
            source=replace(source, qa=(1.0, 0.0, 0.0), representative=representative),
            anomaly_mass=850.0,
            project_qcd_pion=True,
        )
        b = GenericSourceRates(
            source=replace(source, qa=(0.0, 0.0, 1.0), representative=representative),
            anomaly_mass=850.0,
            project_qcd_pion=True,
        )
        assert a.annihilation_rates(
            450.0, require_complete=False
        ) == b.annihilation_rates(450.0, require_complete=False)
        if representative == "no-mass-mixing":
            assert a.physical_widths() == b.physical_widths()
        else:
            with pytest.raises(
                ValueError, match="fixed canonical no-mass-mixing chart"
            ):
                a.physical_widths()
    raw = GenericSourceRates(
        source=source,
        anomaly_mass=850.0,
        project_qcd_pion=True,
        canonical_representation=False,
    )
    with pytest.raises(ValueError, match="truncation diagnostics only"):
        raw.physical_widths()


@pytest.mark.parametrize(
    ("index", "expected"), [(0, -0.006315753995891349), (2, -0.027662094529925074)]
)
def test_projected_canonical_representative_truncation_diagnostic(
    index: int, expected: float
) -> None:
    source = replace(family_sources()[index], mediator_mass_mev=450.0, theory="hls")
    a = GenericSourceRates(source=source, anomaly_mass=850.0, project_qcd_pion=True)
    b = GenericSourceRates(
        source=replace(source, representative="inverse-mass-singlet"),
        anomaly_mass=850.0,
        project_qcd_pion=True,
    )
    charged_a = a.annihilation_rates(450.0, require_complete=False)["pi pi pi0"]
    charged_b = b.annihilation_rates(450.0, require_complete=False)["pi pi pi0"]
    # Explicitly bounded diagnostic of the leading-isospin truncation. The
    # physical decay path refuses the alternate chart instead of using its BF.
    assert charged_b / charged_a - 1 == pytest.approx(expected, abs=2e-10)

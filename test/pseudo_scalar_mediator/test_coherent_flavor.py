"""Independent signed U(3) pins, common cuts and quadratic covariance."""

from dataclasses import replace

import numpy as np
import pytest

from hazma import parameters
from hazma.pseudo_scalar_mediator._coherent_flavor import (
    CoherentFlavorSystem,
    projected_isovector_system,
)
from hazma.pseudo_scalar_mediator._matching import (
    heavy_gluon_coefficient,
    match_chiral_source,
    regular_photon_amplitude,
)
from hazma.pseudo_scalar_mediator._source import PseudoScalarSource


@pytest.fixture
def source() -> PseudoScalarSource:
    return PseudoScalarSource(
        dm_mass_mev=40,
        mediator_mass_mev=700,
        scale_mev=1e6,
        c_f={"u": 0.7, "d": -0.2, "s": 0.4},
        g_f={"u": 2e-6, "d": -1e-6, "s": 3e-6},
        c_g=0.6,
        c_gamma=-1.3,
        g_p=0.07,
    )


@pytest.fixture
def system(source: PseudoScalarSource) -> CoherentFlavorSystem:
    return CoherentFlavorSystem(
        source=source,
        anomaly_mass=800,
        decay_constant=92.2,
        condensate=134.9768**2 / 6,
        alpha=1 / 137.035999,
    )


def test_independent_70_digit_pins(system: CoherentFlavorSystem) -> None:
    q = np.array([100, 180, 300, 500, 700, 900])
    expected = np.array(
        [
            9.119068469871750509e-16 + 2.253653996342603926e-21j,
            -3.888948103089408571e-16 - 4.701864494625937091e-21j,
            2.314395300279679204e-16 + 9.748872327688752617e-21j,
            3.119144727069978188e-15 + 6.624625678367323286e-19j,
            -1.331431690125060086e-17 + 8.873331221068769133e-13j,
            -1.790761201124184794e-15 + 8.581461453673035320e-19j,
        ]
    )
    rates = np.array(
        [
            4.135910255568133355e-25,
            7.896315076429282723e-25,
            2.157894710449196816e-24,
            3.024274745691347232e-21,
            9.402334539945200491e-16,
            1.046443159692956341e-20,
        ]
    )
    # Independent mpmath flavor-potential Hessian and canonical rank-one
    # inverse. Both amplitudes and rates use the 2e-10 binary64 budget;
    # the separate narrow-pole-window tests allow a wider subtraction bound.
    np.testing.assert_allclose(
        system.source.g_p * system.photon_vertex(q), expected, rtol=2e-10, atol=0
    )
    np.testing.assert_allclose(system.photon_rate(q), rates, rtol=2e-10, atol=0)


@pytest.mark.parametrize("canonical", [False, True])
@pytest.mark.parametrize("representative", ["no-mass-mixing", "inverse-mass-singlet"])
@pytest.mark.parametrize("qa", ["minv", (1, 0, 0), (1 / 3, 1 / 3, 1 / 3), (-1, 1, 1)])
def test_representative_covariance(
    system: CoherentFlavorSystem,
    canonical: bool,
    representative: str,
    qa: str | tuple[float, float, float],
) -> None:
    other = replace(
        system,
        source=replace(system.source, qa=qa, representative=representative),
        canonical_representation=canonical,
    )
    q = np.array([100, 180, 500, 700, 900])
    old = match_chiral_source(
        system.source, 0, canonical=system.canonical_representation
    )
    new = match_chiral_source(other.source, 0, canonical=canonical)
    generators = np.array(
        [
            [0.5, -0.5, 0],
            [1 / np.sqrt(12), 1 / np.sqrt(12), -2 / np.sqrt(12)],
            [1 / np.sqrt(6)] * 3,
        ]
    )
    delta = 2 * system.decay_constant * generators @ (np.array(new.axial) - old.axial)
    shear = np.eye(4)
    shear[1:, 0] = -delta
    # Congruence and the response transform retain noncanonical kinetics;
    # absolute tolerances below are only for exact zero matrix entries.
    np.testing.assert_allclose(
        other.kinetic_matrix,
        shear.T @ system.kinetic_matrix @ shear,
        rtol=2e-14,
        atol=1e-20,
    )
    np.testing.assert_allclose(
        other.mass_matrix, shear.T @ system.mass_matrix @ shear, rtol=2e-13, atol=3e-10
    )
    np.testing.assert_allclose(
        other.photon_couplings(q),
        system.photon_couplings(q) @ shear,
        rtol=3e-14,
        atol=1e-23,
    )
    np.testing.assert_allclose(
        other.hls_flavor_columns,
        shear.T @ system.hls_flavor_columns,
        rtol=3e-14,
        atol=1e-22,
    )
    np.testing.assert_allclose(
        other.photon_rate(q), system.photon_rate(q), rtol=2e-12, atol=0
    )
    np.testing.assert_allclose(
        other.source_response(q) @ shear.T,
        system.source_response(q),
        rtol=3e-12,
        atol=1e-20,
    )


def test_transported_scalar_spurion(system: CoherentFlavorSystem) -> None:
    source = system.source
    m = np.array([parameters.standard_model_masses[q] for q in ("u", "d", "s")])
    original_a = np.array([source.c_f[q] for q in ("u", "d", "s")]) / (
        2 * source.scale_mev
    )
    original_p = np.array([source.g_f[q] for q in ("u", "d", "s")])
    matched = match_chiral_source(source, 0)
    delta = np.array(matched.axial) - original_a
    expected = 2 * original_p * delta - 2 * m * delta**2
    np.testing.assert_allclose(system.scalar_spurion, expected, rtol=1e-15, atol=0)
    # The induced term is necessary even when all linear invariants agree.
    assert np.any(expected != 0)
    b0, f = system.condensate, system.decay_constant
    residual_gluon = heavy_gluon_coefficient(source, 0) / source.scale_mev - 2 * sum(
        delta
    )
    expected_aa = (
        source.mediator_mass_mev**2
        - 2 * f * f * b0 * sum(expected)
        + system.anomaly_mass**2 * (f * residual_gluon / np.sqrt(6)) ** 2
    )
    assert system.mass_matrix[0, 0] == pytest.approx(expected_aa, rel=3e-15)
    copied = system.mass_matrix
    copied[0, 0] = 0
    assert system.mass_matrix[0, 0] > 0


@pytest.mark.parametrize("q", [0, 80, 100, 300, 500, 700, 900])
def test_dense_inverse_optical_identity(system: CoherentFlavorSystem, q: float) -> None:
    kernel = system.inverse_propagator(q)
    g = np.array([system.source.g_p, 0, 0, 0])
    independent = np.linalg.solve(kernel, g)
    actual = system.source_response(q)
    np.testing.assert_allclose(actual, independent, rtol=2e-11, atol=1e-24)
    cuts = system.cut_matrices(q)
    for matrix in cuts.values():
        np.testing.assert_allclose(matrix, matrix.conj().T, rtol=1e-14, atol=1e-24)
        assert np.linalg.eigvalsh(matrix)[0] >= -1e-13 * np.linalg.norm(matrix)
    optical = sum(
        float(np.real(actual.conj() @ matrix @ actual)) for matrix in cuts.values()
    )
    # At zero/closed-dark threshold the imaginary forward response is tiny.
    assert -np.imag(g @ actual) == pytest.approx(optical, rel=2e-10, abs=1e-40)
    amplitude = system.photon_couplings(q) @ actual
    assert system.source.g_p * system.photon_vertex(q) == pytest.approx(
        amplitude, rel=3e-11, abs=1e-35
    )


def test_complex_regular_vertex_and_lepton_cut(system: CoherentFlavorSystem) -> None:
    source = replace(system.source, c_f={**system.source.c_f, "mu": 0.9})
    mixed = replace(system, source=source)
    q = 500.0
    h = mixed.photon_couplings(q)
    assert h[0].imag < 0
    # No active heavy sources: the elementary regular coefficient has exactly
    # the same fixed local contact, including the muon threshold phase.
    reference = regular_photon_amplitude(source, q) * mixed.alpha / parameters.alpha_em
    assert h[0] == pytest.approx(reference, rel=3e-14)
    gamma = q**4 / (64 * np.pi) * np.outer(h.conj(), h)
    np.testing.assert_allclose(
        mixed.cut_matrices(q)["gamma gamma"], gamma, rtol=1e-15, atol=0
    )
    mass = parameters.muon_mass
    beta = np.sqrt((q - 2 * mass) / q * (1 + 2 * mass / q))
    expected = q * q * beta * (0.9 * mass / source.scale_mev) ** 2 / (8 * np.pi)
    assert mixed.cut_matrices(q)["mu mu"][0, 0] == pytest.approx(expected, rel=2e-15)
    y = mixed.source_response(q)
    wrong = q**4 / (64 * np.pi) * np.real(y.conj() @ np.outer(h, h.conj()) @ y)
    orientation_error_floor = 1e-7
    assert abs(wrong / mixed.photon_rate(q) - 1) > orientation_error_floor
    total = sum(mixed.cut_matrices(q).values())
    assert -np.imag(source.g_p * y[0]) == pytest.approx(
        np.real(y.conj() @ total @ y), rel=3e-12
    )


def test_local_heavy_anchor_with_finite_photons(system: CoherentFlavorSystem) -> None:
    source = replace(
        system.source,
        c_f={**system.source.c_f, "c": 0.8},
        g_f={**system.source.g_f, "c": 1e-5},
    )
    heavy = replace(system, source=source)
    matrix = heavy.mass_matrix
    local = match_chiral_source(source, 0)
    q = 900.0
    finite = match_chiral_source(source, q)
    assert local.gluon_coefficient != finite.gluon_coefficient
    reference = (
        (
            regular_photon_amplitude(source, q)
            - parameters.alpha_em / (2 * np.pi) * finite.photon_contact
            + parameters.alpha_em / (2 * np.pi) * local.photon_contact
        )
        * heavy.alpha
        / parameters.alpha_em
    )
    assert heavy.photon_couplings(q)[0] == pytest.approx(reference, rel=3e-14)
    np.testing.assert_array_equal(heavy.mass_matrix, matrix)


@pytest.mark.parametrize(("g_s", "g_p"), [(0, 0.07), (0.2, 0), (0.2, 0.07)])
def test_mixed_dark_cut_and_rate(
    system: CoherentFlavorSystem, g_s: float, g_p: float
) -> None:
    mixed = replace(system, source=replace(system.source, g_s=g_s, g_p=g_p))
    q = np.array([80, 80.0001, 200, 500])
    beta = np.sqrt((q - 80) / q * (1 + 80 / q))
    expected = q * q * (g_p * g_p * beta + g_s * g_s * beta**3) / (8 * np.pi)
    np.testing.assert_allclose(
        mixed.cut_matrices(q)["chi chi"][..., 0, 0], expected, rtol=3e-15, atol=0
    )
    unit = mixed.unit_response(q)
    amplitude = np.sum(mixed.photon_couplings(q) * unit, axis=-1)
    rates = (
        (g_p * g_p + g_s * g_s * beta**2) * q**4 / (64 * np.pi) * abs(amplitude) ** 2
    )
    np.testing.assert_allclose(mixed.photon_rate(q), rates, rtol=3e-12, atol=0)
    np.testing.assert_allclose(mixed.source_response(q), g_p * unit, rtol=1e-15, atol=0)


def test_additional_coherent_cut_and_covariance(system: CoherentFlavorSystem) -> None:
    q = np.array([50, 300, 500])
    b = np.array([2e-6, -1e-5, 3e-5 * (1 + 1j), 1e-5])
    weight = np.maximum(q * q - 200**2, 0) ** 3 / (32 * np.pi * q * q)
    cut = weight[:, None, None] * np.outer(b.conj(), b)
    cuts = {"test vector gamma": cut}
    y = system.source_response(q, additional_cuts=cuts)
    kernel = system.inverse_propagator(q, additional_cuts=cuts)
    expected = np.linalg.solve(
        kernel, np.broadcast_to([0.07, 0, 0, 0], q.shape + (4,))[..., None]
    )[..., 0]
    np.testing.assert_allclose(y, expected, rtol=3e-12, atol=1e-24)
    total = sum(system.cut_matrices(q, additional_cuts=cuts).values())
    optical = np.einsum("...i,...ij,...j->...", y.conj(), total, y).real
    np.testing.assert_allclose(-np.imag(0.07 * y[..., 0]), optical, rtol=3e-12, atol=0)
    rates = system.photon_rate(q, additional_cuts=cuts)
    assert rates[0] == 0
    np.testing.assert_allclose(
        rates[1:],
        q[1:] ** 4
        / (64 * np.pi)
        * abs(np.sum(system.photon_couplings(q[1:]) * y[1:], axis=-1)) ** 2,
        rtol=3e-12,
        atol=0,
    )


@pytest.mark.parametrize(
    "cut",
    [
        np.ones((3, 3)),
        np.eye(4) * -1,
        np.eye(4) * np.nan,
        np.eye(4) * 1j,
        np.array([[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]),
    ],
)
def test_invalid_bare_cut(system: CoherentFlavorSystem, cut: np.ndarray) -> None:
    with pytest.raises(ValueError):
        system.cut_matrices(500, additional_cuts={"new": cut})


def test_duplicate_cut_rejected(system: CoherentFlavorSystem) -> None:
    with pytest.raises(ValueError, match="distinct"):
        system.cut_matrices(500, additional_cuts={"gamma gamma": np.eye(4)})


def test_narrow_modes_metric_widths_and_domain(system: CoherentFlavorSystem) -> None:
    modes = system.narrow_modes()
    # Independent 70-digit canonical eigenproblem and signed WZW projections.
    np.testing.assert_allclose(
        modes.masses,
        [143.35538445325924, 521.5407862423128, 699.999998705479, 982.7762175008303],
        rtol=3e-14,
        atol=0,
    )
    np.testing.assert_allclose(
        modes.partial_widths["gamma gamma"],
        [
            9.986121442241081e-6,
            6.199501364498924e-4,
            2.4690868743982453e-12,
            4.620027941380670e-3,
        ],
        rtol=3e-10,
        atol=0,
    )
    np.testing.assert_allclose(
        modes.vectors.T @ system.kinetic_matrix @ modes.vectors,
        np.eye(4),
        rtol=2e-14,
        atol=2e-14,
    )
    np.testing.assert_allclose(
        system.mass_matrix @ modes.vectors,
        system.kinetic_matrix @ modes.vectors * modes.masses**2,
        rtol=2e-11,
        atol=1e-8,
    )
    assert np.all(modes.in_domain)
    assert np.all(modes.partial_widths["gamma gamma"] > 0)
    np.testing.assert_allclose(
        modes.pole_estimates.imag,
        -0.5 * sum(modes.partial_widths.values()),
        rtol=2e-15,
        atol=0,
    )
    outside = replace(system, anomaly_mass=1500).narrow_modes()
    assert not outside.in_domain[-1]
    assert np.isnan(outside.pole_estimates[-1])
    with pytest.raises(ValueError):
        modes.masses[0] = 0


def test_independent_complex_pole_windows(system: CoherentFlavorSystem) -> None:
    q = np.array(
        [
            143.35537946019777,
            143.35538445325868,
            143.35538944631959,
            521.5404762663971,
            521.5407862415197,
            521.5410962166424,
            699.9321981901432,
            699.9999887709613,
            700.0677793517795,
            982.7739074456202,
            982.7762174605263,
            982.7785274754323,
        ]
    )
    rates = np.array(
        [
            2.8166195852615847e-11,
            5.6332392770375951e-11,
            2.816619691775977e-11,
            8.207843012678125e-12,
            1.6415708404948655e-11,
            8.207865392200545e-12,
            4.6914909812072933e-16,
            9.402331590770711e-16,
            4.7108528104591144e-16,
            5.2904292815963744e-12,
            1.0580807659072593e-11,
            5.2903783780270385e-12,
        ]
    )
    # Locations come from independent 70-digit complex det(K)=0 roots and
    # Re(qpole)+(-1,0,1)*Gamma/2. Binary64 mass subtraction limits the pion
    # window; this arithmetic budget is not a hadronic-uncertainty claim.
    np.testing.assert_allclose(system.photon_rate(q), rates, rtol=5e-8, atol=0)


def test_additive_cut_transforms_with_selected_fields(
    system: CoherentFlavorSystem,
) -> None:
    other = replace(
        system,
        source=replace(system.source, qa=(1, 0, 0)),
        canonical_representation=False,
    )
    old = match_chiral_source(system.source, 0)
    new = match_chiral_source(other.source, 0, canonical=False)
    generators = np.array(
        [
            [0.5, -0.5, 0],
            [1 / np.sqrt(12), 1 / np.sqrt(12), -2 / np.sqrt(12)],
            [1 / np.sqrt(6)] * 3,
        ]
    )
    shear = np.eye(4)
    shear[1:, 0] = (
        -2 * system.decay_constant * generators @ (np.array(new.axial) - old.axial)
    )
    b = np.array([2e-6, -1e-5, 3e-5 * (1 + 1j), 1e-5])
    cut = 1e6 * np.outer(b.conj(), b)
    expected = system.photon_rate([100, 300, 500], additional_cuts={"extra": cut})
    actual = other.photon_rate(
        [100, 300, 500], additional_cuts={"extra": shear.T @ cut @ shear}
    )
    np.testing.assert_allclose(actual, expected, rtol=3e-12, atol=0)


def test_projected_two_state_limit(source: PseudoScalarSource) -> None:
    card = replace(
        source, mediator_mass_mev=320, c_f={"u": 1, "d": -1}, g_f={}, c_g=0, c_gamma=-3
    )
    projected = projected_isovector_system(
        card, pion_mass=134.9768, decay_constant=92.2, alpha=1 / 137.035999
    )
    q = np.array([100, 134.9768, 180, 270, 320])
    # Independent complex-inverse ADR pins; no U(3) spectator cut is present.
    np.testing.assert_allclose(
        projected.photon_rate(q),
        [
            1.1367024952034032e-23,
            1.8601273238952722e-9,
            1.7346171839056372e-23,
            2.2346069685046462e-23,
            2.9672651042225e-16,
        ],
        rtol=2e-11,
        atol=0,
    )
    interference_floor = 1e-48
    assert projected.photon_rate(np.sqrt(3) * 134.9768) < interference_floor
    with pytest.raises(ValueError, match="isovector"):
        projected_isovector_system(source)


@pytest.mark.parametrize("q", [-1, np.nan, np.inf, 1000.01, True, 1 + 2j])
def test_invalid_energy(system: CoherentFlavorSystem, q: float) -> None:
    with pytest.raises(ValueError):
        system.photon_rate(q)


def test_threshold_array_parity_and_singular_conventions(
    system: CoherentFlavorSystem,
) -> None:
    q = np.array([[0, 79.9], [80, np.nextafter(80, np.inf)]])
    rates = system.photon_rate(q)
    assert rates.shape == q.shape
    assert np.all(rates[0] == 0)
    assert rates[1, 0] > 0
    for energy, rate in zip(q.flat, rates.flat, strict=True):
        assert system.photon_rate(energy) == pytest.approx(rate, rel=3e-14, abs=0)
    closed = system.cut_matrices(q)["chi chi"][..., 0, 0]
    assert np.all(closed.flat[:3] == 0)
    assert closed[-1, -1] > 0
    blank = PseudoScalarSource(
        dm_mass_mev=150, mediator_mass_mev=200, scale_mev=1e6, g_p=0.1
    )
    isolated = replace(system, source=blank)
    assert isolated.photon_rate(200) == 0
    assert isolated.photon_vertex(200) == 0
    with pytest.raises(ValueError, match="singular"):
        isolated.unit_response(200)
    zero = replace(isolated, source=replace(blank, g_p=0))
    np.testing.assert_array_equal(zero.source_response(200), np.zeros(4))


@pytest.fixture
def invisible_source() -> CoherentFlavorSystem:
    return CoherentFlavorSystem(
        source=PseudoScalarSource(
            dm_mass_mev=100, mediator_mass_mev=200, g_p=0.1, scale_mev=1e6
        ),
        anomaly_mass=800,
    )


@pytest.mark.parametrize(
    "cut", [np.zeros((4, 4)), np.diag([0, 1, 0, 0])], ids=("zero", "meson-only")
)
def test_scalar_decoupled_photon_observable_with_additional_cut(
    invisible_source: CoherentFlavorSystem, cut: np.ndarray
) -> None:
    extra = {"test spectator": cut}
    for q in (200.0, 210.0):
        vertex = invisible_source.photon_vertex(q, additional_cuts=extra)
        rate = invisible_source.photon_rate(q, additional_cuts=extra)
        assert isinstance(vertex, complex)
        assert isinstance(rate, float)
        assert vertex == rate == 0
    # Observable decoupling does not regularize the raw nonzero unit source.
    with pytest.raises(ValueError, match="singular"):
        invisible_source.unit_response(200, additional_cuts=extra)


@pytest.mark.parametrize(
    "cut", [np.zeros((4, 4)), np.diag([0, 1, 0, 0])], ids=("zero", "meson-only")
)
def test_batched_decoupled_photon_observables_with_additional_cut(
    invisible_source: CoherentFlavorSystem, cut: np.ndarray
) -> None:
    q = np.array([[199.0, 200.0], [210.0, 220.0]])
    extra = {"test spectator": cut}
    for observable in (invisible_source.photon_vertex, invisible_source.photon_rate):
        values = observable(q, additional_cuts=extra)
        assert values.shape == q.shape
        np.testing.assert_array_equal(values, np.zeros(q.shape))
        np.testing.assert_array_equal(values, observable(q))
        for energy, value in zip(q.flat, values.flat, strict=True):
            assert value == observable(energy, additional_cuts=extra)


def test_opening_sourced_cut_preserves_per_point_photon_decoupling(
    invisible_source: CoherentFlavorSystem,
) -> None:
    q = np.array([[199.0, 200.0], [205.0, 210.0]])
    outgoing = np.array([2e-4, -3e-3 * (1 + 0.4j), 1e-3, 0])
    weight = np.maximum((q - 205) * (q + 205), 0)
    cut = weight[..., None, None] * np.outer(outgoing.conj(), outgoing)
    extra = {"test opening source": cut}
    vertex = invisible_source.photon_vertex(q, additional_cuts=extra)
    rate = invisible_source.photon_rate(q, additional_cuts=extra)
    assert vertex.shape == rate.shape == q.shape
    np.testing.assert_array_equal(vertex.flat[:3], np.zeros(3))
    np.testing.assert_array_equal(rate.flat[:3], np.zeros(3))
    assert rate[-1, -1] > 0
    assert cut[-1, -1, 1, 0] != 0
    for index in np.ndindex(q.shape):
        energy, matrix = float(q[index]), cut[index]
        scalar_extra = {"test opening source": matrix}
        assert vertex[index] == invisible_source.photon_vertex(
            energy, additional_cuts=scalar_extra
        )
        assert rate[index] == invisible_source.photon_rate(
            energy, additional_cuts=scalar_extra
        )
        if weight[index] == 0:
            continue
        # Independent selected-basis dense inverse, retaining the complex
        # sourced cut and the actual photon vertex. No neutral inverse is
        # included in the supplied positive Gram matrix itself.
        kernel = invisible_source.inverse_propagator(
            energy, additional_cuts=scalar_extra
        )
        unit = np.linalg.solve(kernel, [1, 0, 0, 0])
        expected = invisible_source.photon_couplings(energy) @ unit
        np.testing.assert_allclose(vertex[index], expected, rtol=3e-12, atol=0)
        expected_rate = (
            invisible_source.source.g_p**2
            * energy**4
            * abs(expected) ** 2
            / (64 * np.pi)
        )
        assert rate[index] == pytest.approx(expected_rate, rel=3e-12, abs=0)


@pytest.mark.parametrize(
    "extra",
    [
        {"invalid spectator": np.diag([0, -1, 0, 0])},
        {"gamma gamma": np.zeros((4, 4))},
    ],
)
def test_decoupled_photon_observable_still_validates_additional_cut(
    invisible_source: CoherentFlavorSystem, extra: dict[str, np.ndarray]
) -> None:
    for observable in (invisible_source.photon_vertex, invisible_source.photon_rate):
        with pytest.raises(ValueError):
            observable(200, additional_cuts=extra)


def test_null_cut_preserves_coupled_signed_photon_cancellation(
    system: CoherentFlavorSystem,
) -> None:
    source = replace(system.source, c_f={"u": 1, "d": -1}, g_f={}, c_g=0, c_gamma=0)
    coupled = replace(system, source=source)
    energy = 250.0
    real_kernel = energy**2 * coupled.kinetic_matrix - coupled.mass_matrix
    real_unit = np.linalg.solve(real_kernel, [1, 0, 0, 0])
    # Cancel the signed tree numerator by a real contact. The common
    # photon cut cancels from that numerator, and the dark diagonal is
    # removed by its sourced-row replacement as well.
    slope = coupled.alpha / (2 * np.pi * source.scale_mev) * real_unit[0]
    contact = -(coupled.photon_couplings(energy) @ real_unit).real / slope
    coupled = replace(coupled, source=replace(source, c_gamma=contact))
    q = energy * np.array([1 - 1e-4, 1, 1 + 1e-4])
    extra = {"test null cut": np.zeros((4, 4))}
    np.testing.assert_array_equal(
        coupled.photon_vertex(q, additional_cuts=extra), coupled.photon_vertex(q)
    )
    np.testing.assert_array_equal(
        coupled.photon_rate(q, additional_cuts=extra), coupled.photon_rate(q)
    )
    unit = coupled.unit_response(energy)
    incoherent = np.sum(abs(coupled.photon_couplings(energy) * unit))
    assert abs(coupled.photon_vertex(energy)) < 1e-12 * incoherent
    assert np.all(coupled.photon_rate(q[[0, 2]]) > 0)


def test_action_input_guards(system: CoherentFlavorSystem) -> None:
    with pytest.raises(ValueError, match="override"):
        replace(system, source=replace(system.source, width_override_mev=1))
    with pytest.raises(ValueError, match="positive"):
        replace(system, anomaly_mass=0)
    with pytest.raises(ValueError, match="positive mode"):
        replace(system, source=replace(system.source, g_f={"u": 1000}))


def test_hls_engine_extension_with_real_vertices(system: CoherentFlavorSystem) -> None:
    hls = replace(system, source=replace(system.source, theory="hls"))
    q = np.array([600.0, 1000.0, 1050.0, 1100.0])
    # Independent 70-digit local action: real bare photon vertices, zero
    # arbitrary/residual width, and only the owned photon/dark cuts active.
    expected = np.array(
        [
            1.66346610107059124e-22,
            1.84013045305824011e-19,
            1.11841417426036552e-20,
            3.48788040943156729e-21,
        ]
    )
    np.testing.assert_allclose(hls.photon_rate(q), expected, rtol=2e-11, atol=0)
    np.testing.assert_array_equal(hls.photon_rate(q[:2]), system.photon_rate(q[:2]))
    np.testing.assert_array_equal(hls.photon_couplings(q).imag, np.zeros((4, 4)))
    assert hls.source.width_override_mev is None
    assert hls.photon_rate(1050.0) > 0
    with pytest.raises(ValueError, match="1000"):
        system.photon_rate(1050.0)
    with pytest.raises(ValueError, match="1100"):
        hls.photon_rate(np.nextafter(hls.maximum_energy, np.inf))
    # An explicit synthetic bare channel verifies that the extended engine
    # accepts a positive phi-gamma cut, without claiming an HLS vertex fit.
    energy = 1050.0
    bare = np.array([1e-6, -1e-5, 2e-5, 3e-5])
    weight = (energy**2 - parameters.phi_mass**2) ** 3 / (32 * np.pi * energy**2)
    cut = weight * np.outer(bare, bare)
    y = hls.unit_response(energy, additional_cuts={"test phi gamma": cut})
    assert np.real(y.conj() @ cut @ y) > 0
    total = sum(
        hls.cut_matrices(energy, additional_cuts={"test phi gamma": cut}).values()
    )
    assert -y[0].imag == pytest.approx(np.real(y.conj() @ total @ y), rel=3e-12)


def test_hls_mode_engine_coverage(system: CoherentFlavorSystem) -> None:
    chpt = replace(system, anomaly_mass=900)
    hls = replace(chpt, source=replace(chpt.source, theory="hls"))
    assert chpt.maximum_energy < hls.narrow_modes().masses[-1] < hls.maximum_energy
    assert not chpt.narrow_modes().in_domain[-1]
    assert hls.narrow_modes().in_domain[-1]
    assert np.isfinite(hls.narrow_modes().pole_estimates[-1])


def test_ready_bare_spurions_and_hls_sign_factor(system: CoherentFlavorSystem) -> None:
    matched = system.local_chiral_source
    assert matched == match_chiral_source(
        system.source, 0, canonical=system.canonical_representation
    )
    np.testing.assert_array_equal(system.light_quark_masses, [2.16, 4.67, 95.0])
    copied = system.light_quark_masses
    copied[0] = 0
    assert system.light_quark_masses[0] > 0
    columns = system.hls_flavor_columns
    np.testing.assert_array_equal(columns[0], matched.axial)
    charge_squared = np.array([4, 1, 1]) / 9
    # The paper's tilde-P insertion and invariant anomalous local term
    # reproduce both the positive pion residue and the selected contact.
    meson_photons = -6 * system.alpha / np.pi * (columns[1:] @ charge_squared)
    np.testing.assert_allclose(
        meson_photons, system.photon_couplings(0)[1:], rtol=2e-15, atol=0
    )
    contact = system.alpha / (
        2 * np.pi
    ) * matched.anomaly_invariant - 6 * system.alpha / np.pi * (
        columns[0] @ charge_squared
    )
    assert contact == pytest.approx(system.photon_couplings(0)[0], rel=3e-15)
    iso = replace(
        system,
        source=replace(system.source, c_f={"u": 1, "d": -1}, g_f={}, c_g=0),
        canonical_representation=False,
    )
    d = iso.hls_flavor_columns
    epsilon = iso.decay_constant / iso.source.scale_mev
    # In the massless isovector limit the direct insertion cancels the
    # negative-kinetic-mixing pole term. Using 2A would leave a false term.
    np.testing.assert_allclose(d[0] + epsilon * d[1], np.zeros(3), rtol=0, atol=1e-22)
    assert np.linalg.norm(2 * d[0] + epsilon * d[1]) > 0

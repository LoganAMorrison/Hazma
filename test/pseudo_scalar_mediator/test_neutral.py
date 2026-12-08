"""Independent inversion, polarization normalization and coherent limits.

The reference card and independently evaluated numbers are documented in
ADR-0001. All test inputs use MeV; rates are MeV^-2 and amplitudes MeV^-3.
"""

from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import eigh

from hazma.pseudo_scalar_mediator._neutral import NeutralPionSystem


@pytest.fixture
def card() -> NeutralPionSystem:
    return NeutralPionSystem(
        mediator_mass=320.0,
        dm_mass=40.0,
        g_chi=0.07,
        scale=1e6,
        photon_contact=-3.0,
        decay_constant=92.2,
        alpha=1 / 137.035999,
    )


def independent_response(card: NeutralPionSystem, q: float) -> tuple[np.ndarray, float]:
    """Solve the field equations directly, without the production adjugate."""
    s = q**2
    h = np.array(
        [
            card.alpha * card.photon_contact / (2 * np.pi * card.scale),
            card.alpha / (np.pi * card.decay_constant),
        ]
    )
    g = np.array([card.g_chi, 0])
    eps = card.isovector * card.decay_constant / card.scale
    z = np.array([[1 + eps**2, -eps], [-eps, 1]])
    beta = np.sqrt(max(0, (q - 2 * card.dm_mass) * (q + 2 * card.dm_mass))) / q
    bg = np.outer(h, h) * s**2 / (64 * np.pi)
    bd = np.outer(g, g) * s * beta / (8 * np.pi)
    matrix = s * z - np.diag([card.mediator_mass**2, card.pion_mass**2])
    y = np.linalg.solve(matrix + 1j * (bg + bd), g)
    return y, s**2 * abs(h @ y) ** 2 / (64 * np.pi)


def test_pinned_amplitudes_and_rates(card: NeutralPionSystem) -> None:
    q = np.array([100, card.pion_mass, 180, 270, 320])
    amplitudes = np.array(
        [
            4.7806651973447285e-15 + 6.070709257329078e-20j,
            -1.0743944283967632e-9 + 3.355022469059703e-8j,
            -1.8227274495067488e-15 - 1.4692032339382654e-19j,
            9.194707613616504e-16 + 4.2282149734093616e-19j,
            2.418486999279226e-17 + 2.385300731032901e-12j,
        ]
    )
    rates = np.array(
        [
            1.1367024952034032e-23,
            1.8601273238952722e-9,
            1.7346171839056372e-23,
            2.2346069685046462e-23,
            2.9672651042225e-16,
        ]
    )
    # Independent stdlib complex inversion in GeV, converted to MeV. The
    # 2e-11 tolerance covers real-axis pole cancellation across unit systems.
    np.testing.assert_allclose(card.photon_amplitude(q), amplitudes, rtol=2e-11)
    np.testing.assert_allclose(card.photon_rate(q), rates, rtol=2e-11)


def test_interference_zero_and_adjacent_ratios(card: NeutralPionSystem) -> None:
    zero = np.sqrt(3) * card.pion_mass
    q = zero * np.array([1 - 1e-4, 1, 1 + 1e-4])
    actual = card.photon_rate(q)
    expected = np.array([3.8758725076044785e-30, 0, 3.878647947924286e-30])
    # Relative errors are meaningful only away from the zero; its absolute
    # tolerance uses the separately summed direct and meson intensities.
    np.testing.assert_allclose(actual[[0, 2]], expected[[0, 2]], rtol=2e-10)
    y = card.source_response(zero)
    incoherent = zero**4 * np.sum(abs(card.photon_couplings * y) ** 2) / (64 * np.pi)
    assert actual[1] < 1e-25 * incoherent
    assert actual[0] / actual[2] == pytest.approx(expected[0] / expected[2], rel=2e-10)
    # Reversing just the kinetic mixing is a changed source, not a field phase.
    wrong_sign_floor = 1e-22
    assert replace(card, isovector=-1).photon_rate(zero) > wrong_sign_floor


def test_photon_polarizations_and_anomaly_width(card: NeutralPionSystem) -> None:
    # With back-to-back massless momenta the xy and yx epsilon contractions
    # are +/-q^2/2; xx and yy vanish. Integrated dPhi2=1/(8pi), identity=1/2.
    q = card.pion_mass
    polarizations = np.eye(2)
    contractions = np.array(
        [
            [np.linalg.det(np.stack((a, b))) * q**2 / 2 for b in polarizations]
            for a in polarizations
        ]
    )
    width = np.sum(contractions**2) * card.photon_couplings[1] ** 2 / (32 * np.pi * q)
    # LO anomaly prediction, not a fit to the measured total pion width.
    assert width == pytest.approx(7.76276803333443e-6, rel=2e-14)
    assert card.cut_matrices(q)["gamma gamma"][1, 1] == pytest.approx(
        q * width, rel=2e-14
    )


def test_independent_solve_across_poles_and_zero(card: NeutralPionSystem) -> None:
    zero = np.sqrt(3) * card.pion_mass
    points = np.concatenate(
        [
            np.linspace(80, 400, 101),
            card.pion_mass + np.linspace(-3e-5, 3e-5, 41),
            card.mediator_mass + np.linspace(-0.1, 0.1, 41),
            zero * np.array([1 - 1e-4, 1 + 1e-4]),
        ]
    )
    # The independent solver uses LAPACK inversion rather than the production
    # analytic numerator. Away from its exact zero, roundoff is below 2e-10.
    reference = np.array([independent_response(card, q)[1] for q in points])
    np.testing.assert_allclose(card.photon_rate(points), reference, rtol=2e-10)


def test_optical_identity_and_resolved_cut_sum(card: NeutralPionSystem) -> None:
    q = np.array([80, 100, card.pion_mass, 180, np.sqrt(3) * card.pion_mass, 320, 400])
    y = card.source_response(q)
    cuts = card.cut_matrices(q)
    gamma = card.photon_rate(q)
    elastic = np.einsum("...i,...ij,...j->...", y.conj(), cuts["chi chi"], y).real
    optical = -card.g_chi * y[..., 0].imag
    # This identity fails if a shared cut is counted twice. At the zero the
    # elastic term dominates, so separately pin the exclusive photon response.
    np.testing.assert_allclose((gamma + elastic)[1:], optical[1:], rtol=3e-13)
    # At the exact dark threshold the forward imaginary part is ~1e-16
    # of its real part. Complex division loses ~8 relative decimal digits
    # in that absorptive component; the exclusive rate uses a stable numerator.
    # A conservative margin allows platform-dependent rounding of that
    # cancellation; the separately pinned exclusive threshold rate stays tight.
    np.testing.assert_allclose(gamma[0], optical[0], rtol=2e-7)
    for cut in cuts.values():
        eigenvalues = np.linalg.eigvalsh(cut)
        assert np.all(eigenvalues >= -1e-14 * np.max(abs(cut)))
    assert cuts["chi chi"][0, 0, 0] == 0
    assert cuts["gamma gamma"][1, 0, 1] < 0


def test_small_mixing_limit(card: NeutralPionSystem) -> None:
    weak = replace(card, scale=1e11)
    q = np.array([100, 180, 270, 350])
    s = q**2
    # One insertion: h_eff=alpha/(2pi Lambda)[c_gamma+2s/(s-mpi^2)].
    effective = (
        weak.alpha
        / (2 * np.pi * weak.scale)
        * (weak.photon_contact + 2 * s / (s - weak.pion_mass**2))
    )
    beta = np.sqrt(1 - 4 * weak.dm_mass**2 / s)
    denominator = (
        s - weak.mediator_mass**2 + 1j * s * beta * weak.g_chi**2 / (8 * np.pi)
    )
    # At first order in 1/Lambda the pion photon cut remains order one.
    # Retain it so the limit tests the complex amplitude, including its phase.
    pion_inverse = s - weak.pion_mass**2
    pion_cut = s**2 * weak.photon_couplings[1] ** 2 / (64 * np.pi)
    expected = (
        weak.g_chi
        * effective
        / denominator
        * pion_inverse
        / (pion_inverse + 1j * pion_cut)
    )
    # O(1/Lambda^2) effects are negligible at this scale; 3e-14 is roundoff.
    np.testing.assert_allclose(weak.photon_amplitude(q), expected, rtol=3e-14)


def test_two_generalized_modes_and_near_pole_responses(card: NeutralPionSystem) -> None:
    eps = card.epsilon
    z = np.array([[1 + eps**2, -eps], [-eps, 1]])
    masses_sq, vectors = eigh(np.diag([card.mediator_mass**2, card.pion_mass**2]), z)
    masses = np.sqrt(masses_sq)
    # Independent quadratic roots of det(sZ-M^2), not the nominal bare masses.
    coefficient = card.mediator_mass**2 + (1 + eps**2) * card.pion_mass**2
    roots = np.roots([1, -coefficient, (card.mediator_mass * card.pion_mass) ** 2])
    np.testing.assert_allclose(masses_sq, np.sort(roots), rtol=3e-15)
    assert masses[0] < card.pion_mass
    assert masses[1] > card.mediator_mass
    np.testing.assert_allclose(vectors.T @ z @ vectors, np.eye(2), atol=5e-16)
    # The normalized mode widths are v^T B_F v/m, with each cut once.
    cuts = card.cut_matrices(masses)
    widths = np.array(
        [
            vectors[:, i]
            @ (cuts["gamma gamma"][i] + cuts["chi chi"][i])
            @ vectors[:, i]
            / masses[i]
            for i in range(2)
        ]
    )
    assert np.all(widths > 0)
    for mass, width in zip(masses, widths, strict=True):
        q = mass + width * np.array([-0.5, 0, 0.5])
        expected = np.array([independent_response(card, v)[1] for v in q])
        np.testing.assert_allclose(card.photon_rate(q), expected, rtol=3e-12)


def test_zero_kinetic_mixing_retains_shared_photon_cut(card: NeutralPionSystem) -> None:
    separate = replace(card, isovector=0)
    q = np.array([80, card.pion_mass, 180, 320])
    s = q**2
    h = separate.photon_couplings[0]
    dark = separate.cut_matrices(q)["chi chi"][..., 0, 0]
    # Even without kinetic mixing, common photons dress both fields.
    # Eliminating the pion equation retains that off-diagonal photon cut.
    matrix = separate.inverse_propagator(q)
    effective = matrix[..., 0, 0] - matrix[..., 0, 1] ** 2 / matrix[..., 1, 1]
    expected = (
        s**2
        * abs(
            separate.g_chi
            * h
            * (s - separate.pion_mass**2)
            / (matrix[..., 1, 1] * effective)
        )
        ** 2
        / (64 * np.pi)
    )
    np.testing.assert_allclose(
        separate.photon_rate(q), expected, atol=1e-35, rtol=3e-12
    )
    assert np.all(dark >= 0)
    assert separate.photon_rate(separate.pion_mass) == 0


def test_threshold_scalar_array_and_zero_sources(card: NeutralPionSystem) -> None:
    q = np.array([[79, 80, 100], [180, 270, 320]])
    actual = card.photon_rate(q)
    assert actual.shape == q.shape
    assert actual[0, 0] == 0
    assert actual[0, 1] > 0
    assert isinstance(card.photon_rate(100), float)
    assert isinstance(card.photon_amplitude(100), complex)
    for index in np.ndindex(q.shape):
        assert actual[index] == card.photon_rate(q[index])
    assert card.source_response(q).shape == q.shape + (2,)
    assert card.inverse_propagator(q).shape == q.shape + (2, 2)
    np.testing.assert_array_equal(replace(card, g_chi=0).photon_rate(q), 0)
    np.testing.assert_array_equal(replace(card, g_chi=0).source_response(q), 0)
    # All outgoing photons decouple even at the bare dark threshold pole.
    decoupled = replace(card, isovector=0, photon_contact=0, mediator_mass=80)
    assert decoupled.photon_rate(80) == 0
    with pytest.raises(ValueError, match="singular"):
        decoupled.source_response(80)
    np.testing.assert_array_equal(replace(decoupled, g_chi=0).source_response(80), 0)
    assert replace(card, dm_mass=0).photon_rate(100) > 0
    assert replace(card, dm_mass=0).photon_rate(0) == 0


@pytest.mark.parametrize("q", [-1, 600.1, np.nan, np.inf, 100 + 1j])
def test_invalid_energies(card: NeutralPionSystem, q: float | complex) -> None:
    with pytest.raises(ValueError):
        card.photon_rate(q)


def test_common_mass_threshold_limit(card: NeutralPionSystem) -> None:
    lighter = replace(card, pion_mass=100)
    assert lighter.photon_rate(300) > 0
    np.testing.assert_array_equal(list(lighter.three_pion_rates(300).values()), 0)
    assert all(rate > 0 for rate in lighter.three_pion_rates(300.01).values())


@pytest.mark.parametrize(
    "change",
    [
        {"scale": 0},
        {"scale": -1},
        {"mediator_mass": 0},
        {"dm_mass": -1},
        {"pion_mass": 0},
        {"decay_constant": 0},
        {"alpha": 0},
        {"g_chi": np.nan},
        {"photon_contact": 1j},
        {"isovector": [1, 2]},
        {"scale": True},
        {"g_chi": "0.07"},
        {"dm_mass": np.array(40, dtype=object)},
    ],
)
def test_invalid_parameters(card: NeutralPionSystem, change: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        replace(card, **change)


@pytest.mark.parametrize(
    ("q", "expected"),
    [
        (
            [134.9767959944479, 134.97679987583615, 134.9768037572244],
            [9.310153723559147e-10, 1.8620308466996617e-9, 9.310154743437448e-10],
        ),
        (
            [319.9697920109897, 319.99999582803923, 320.03019964508877],
            [1.4826924654726431e-16, 2.9672649011234664e-16, 1.4845727042364407e-16],
        ),
    ],
)
def test_complex_pole_window_pins(
    card: NeutralPionSystem, q: list[float], expected: list[float]
) -> None:
    # Independent 70-digit complex roots and evaluations of det K(s), with
    # analytic beta continuation on the outgoing sheet. The q grid is
    # Re(qpole)+(-1,0,1)*Gamma/2. At the narrow pion pole, converting these
    # energies and masses to binary64 costs several 1e-9 in relative rate
    # accuracy. A fewfold margin covers differing platform rounding.
    np.testing.assert_allclose(card.photon_rate(q), expected, rtol=3e-8)


def test_zero_local_contact_keeps_meson_amplitude(card: NeutralPionSystem) -> None:
    meson = replace(card, photon_contact=0)
    q = np.array([100, card.pion_mass, 180, 320])
    expected_amplitude = meson.photon_couplings[1] * meson.source_response(q)[..., 1]
    # With no direct vertex there is no subtraction in the photon projection;
    # this checks that zero contact does not disable mixing-mediated photons.
    np.testing.assert_allclose(
        meson.photon_amplitude(q), expected_amplitude, rtol=3e-14
    )
    expected_rate = np.array([independent_response(meson, v)[1] for v in q])
    np.testing.assert_allclose(meson.photon_rate(q), expected_rate, rtol=3e-14)


def test_dark_cut_and_photon_rate_one_ulp_above_threshold(
    card: NeutralPionSystem,
) -> None:
    threshold = replace(card, mediator_mass=80, isovector=0)
    q = np.nextafter(80.0, np.inf)
    # Independent factorized momentum sqrt((q-2m)(q+2m))/q preserves the
    # representable kinetic energy. Forming 1-2m/q first loses one of its
    # near-threshold bits and distorts the cut that regulates this resonance.
    beta = np.sqrt((q - 80) * (q + 80)) / q
    cut = q**2 * beta * threshold.g_chi**2 / (8 * np.pi)
    _, rate = independent_response(threshold, q)
    # Factorized phase space and a direct linear solve give these pins.
    # The 3e-14 tolerance allows binary64 arithmetic, without threshold loss.
    assert cut == pytest.approx(2.3518861705015812e-8, rel=3e-14, abs=0)
    assert rate == pytest.approx(21.90360908421972, rel=3e-14, abs=0)
    assert threshold.cut_matrices(q)["chi chi"][0, 0] == pytest.approx(
        cut, rel=3e-14, abs=0
    )
    assert threshold.photon_rate(q) == pytest.approx(rate, rel=3e-14, abs=0)
    energies = np.array([np.nextafter(80.0, 0), 80.0, q])
    np.testing.assert_allclose(
        threshold.cut_matrices(energies)["chi chi"][..., 0, 0],
        [0, 0, cut],
        rtol=3e-14,
        atol=0,
    )
    assert threshold.photon_rate(energies)[-1] == pytest.approx(rate, rel=3e-14, abs=0)


@pytest.mark.parametrize("q", [True, "100", [100, "200"], np.array([80], dtype=object)])
def test_non_numeric_energies_match_elementary_validation(
    card: NeutralPionSystem,
    q: object,
) -> None:
    with pytest.raises(ValueError, match="real and numeric"):
        card.photon_rate(q)

"""Matched four-cut neutral inverse and spin-zero three-pion production.

Independent adaptive Dalitz integration and dense/canonical inversion check
the production projections, including their phases. All inputs use MeV.
"""

from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad

from hazma.phase_space import ThreeBody
from hazma.pseudo_scalar_mediator._neutral import NeutralPionSystem
from hazma.pseudo_scalar_mediator._three_pion import CHARGED, NEUTRAL

CHANNELS = (CHARGED, NEUTRAL)


@pytest.fixture
def card() -> NeutralPionSystem:
    return NeutralPionSystem(
        mediator_mass=480.0,
        dm_mass=100.0,
        g_chi=0.2,
        scale=9220.0,
        photon_contact=-3.0,
        pion_mass=134.9768,
        decay_constant=92.2,
        alpha=1 / 137.035999,
    )


def independent_system(
    model: NeutralPionSystem, q: float
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, float]]:
    """Assemble K from adaptive two-invariant integrals, without provider cuts."""
    m, decay_constant = model.pion_mass, model.decay_constant
    s, eps = q**2, model.isovector * decay_constant / model.scale
    direction = np.array([-eps, 1.0])
    h = (
        model.alpha
        / np.pi
        * np.array([model.photon_contact / (2 * model.scale), 1 / decay_constant])
    )
    cuts = {
        "gamma gamma": s**2 * np.outer(h, h) / (64 * np.pi),
        "chi chi": np.diag(
            [
                s
                * model.g_chi**2
                * np.sqrt(max(1 - 4 * model.dm_mass**2 / s, 0))
                / (8 * np.pi),
                0,
            ]
        ),
    }
    integrals = {}
    for channel in CHANNELS:

        def msqrd(x: float, _y: float, state: str = channel) -> float:
            return (
                ((x - m**2) / decay_constant**2) ** 2
                if state == CHARGED
                else (q / decay_constant) ** 4 / 6
            )

        value = 0.0
        if q > 3 * m:
            value = ThreeBody(q, (m,) * 3, msqrd=msqrd, msqrd_signature="st").integrate(
                method="quad", epsabs=1e-14, epsrel=2e-11
            )[0]
        integrals[channel] = value
        cuts[channel] = value * np.outer(direction, direction) / 2
    kinetic = s * np.array([[1 + eps**2, -eps], [-eps, 1.0]]) - np.diag(
        [model.mediator_mass**2, m**2]
    )
    return kinetic + 1j * sum(cuts.values()), cuts, integrals


@pytest.mark.parametrize(
    "q", [300.0, 3 * 134.9768, 3 * 134.9768 + 0.01, 450.0, 480.0, 600.0]
)
def test_independent_full_inverse_and_exclusive_rates(
    card: NeutralPionSystem, q: float
) -> None:
    matrix, cuts, integrals = independent_system(card, q)
    expected = np.linalg.solve(matrix, [card.g_chi, 0.0])
    h = card.photon_couplings
    projected = expected @ [-card.epsilon, 1.0]
    # The independent phase-space integrator loses scaled-bound digits
    # nearest threshold; the propagated effect is far smaller than 3e-9.
    np.testing.assert_allclose(
        card.inverse_propagator(q), matrix, rtol=3e-10, atol=1e-12
    )
    np.testing.assert_allclose(
        card.source_response(q), expected, rtol=3e-10, atol=1e-21
    )
    np.testing.assert_allclose(
        card.photon_amplitude(q), h @ expected, rtol=3e-10, atol=1e-26
    )
    np.testing.assert_allclose(
        card.three_pion_amplitude(q), projected, rtol=3e-10, atol=1e-22
    )
    rates = card.three_pion_rates(q)
    for channel in CHANNELS:
        reference = integrals[channel] * abs(projected) ** 2 / 2
        np.testing.assert_allclose(rates[channel], reference, rtol=3e-9, atol=0)
        np.testing.assert_allclose(
            card.cut_matrices(q)[channel], cuts[channel], rtol=3e-9, atol=0
        )


def test_complete_optical_identity_and_cut_ownership(card: NeutralPionSystem) -> None:
    q = np.array([[250.0, 400.0, 420.0], [450.0, 480.0, 600.0]])
    response = card.source_response(q)
    cuts = card.cut_matrices(q)
    assert set(cuts) == {"gamma gamma", "chi chi", *CHANNELS}
    exclusive = card.photon_rate(q) + sum(card.three_pion_rates(q).values())
    elastic = np.einsum(
        "...i,...ij,...j->...", response.conj(), cuts["chi chi"], response
    ).real
    # The same four full cuts must occur once in the inverse and once in
    # the resolved sum. Pure complex linear-algebra error is below 2e-12.
    np.testing.assert_allclose(
        exclusive + elastic, -card.g_chi * response[..., 0].imag, rtol=2e-12
    )
    for channel in CHANNELS:
        direct = np.einsum(
            "...i,...ij,...j->...", response.conj(), cuts[channel], response
        ).real
        np.testing.assert_allclose(
            card.three_pion_rates(q)[channel], direct, rtol=3e-12, atol=1e-30
        )


def test_threshold_opening_continuity_and_domain(card: NeutralPionSystem) -> None:
    threshold = 3 * card.pion_mass
    for channel in CHANNELS:
        np.testing.assert_array_equal(
            card.three_pion_rates([0.0, 199.0, threshold - 1, threshold])[channel], 0
        )
        excess = np.array([1e-2, 1e-3, 1e-4])
        rates = card.three_pion_rates(threshold + excess)[channel]
        assert np.all(rates > 0)
        # Massive three-body phase volume scales as excess² and the
        # smooth amplitude approaches a constant at the opening.
        np.testing.assert_allclose(rates[:-1] / rates[1:], np.full(2, 100.0), rtol=5e-4)
        incoming = replace(card, dm_mass=250.0)
        assert incoming.three_pion_rates(499.0)[channel] == 0
        assert incoming.three_pion_rates(500.0)[channel] > 0
    left, right = card.photon_amplitude(threshold + np.array([-1e-5, 1e-5]))
    np.testing.assert_allclose(right, left, rtol=1e-6)
    assert card.photon_rate(400.1) > 0
    assert card.photon_rate(600.0) > 0
    with pytest.raises(ValueError, match="600"):
        card.three_pion_rates(600.01)
    lighter = replace(card, pion_mass=100.0)
    assert lighter.photon_rate(300.0) > 0
    np.testing.assert_array_equal(list(lighter.three_pion_rates(300.0).values()), 0)


def test_open_cuts_dress_photons_and_lift_a_tree_zero(card: NeutralPionSystem) -> None:
    q = 450.0
    tuned = replace(
        card, photon_contact=-2 * card.isovector * q**2 / (q**2 - card.pion_mass**2)
    )
    matrix, cuts, _integrals = independent_system(tuned, q)
    source = np.array([tuned.g_chi, 0.0])
    expected = tuned.photon_couplings @ np.linalg.solve(matrix, source)
    undressed = matrix - 1j * (cuts[CHARGED] + cuts[NEUTRAL])
    old = tuned.photon_couplings @ np.linalg.solve(undressed, source)
    # At the old real interference zero the hadronic cut supplies a
    # nonzero imaginary numerator. Compare amplitudes, not only intensities.
    np.testing.assert_allclose(
        tuned.photon_amplitude(q), expected, rtol=2e-9, atol=1e-26
    )
    assert abs(old) < 1e-8 * abs(expected)
    assert tuned.photon_rate(q) > 0


def test_hadronic_projection_avoids_chiral_cancellation(
    card: NeutralPionSystem,
) -> None:
    tiny_mass = replace(card, pion_mass=1e-4, photon_contact=-2 * card.isovector)
    q = 500.0
    eps, m = tiny_mass.epsilon, tiny_mass.pion_mass
    # In canonical fields h_a+eps*h_pi=0 exactly. Both photons and the
    # hadronic cuts are purely pion diagonal; the mixing is -eps*m².
    cuts = tiny_mass.three_pion.integrated_vertices(q)
    photon = q**4 * tiny_mass.photon_couplings[1] ** 2 / (64 * np.pi)
    dark = (
        q**2
        * tiny_mass.g_chi**2
        * np.sqrt(1 - 4 * tiny_mass.dm_mass**2 / q**2)
        / (8 * np.pi)
    )
    canonical = np.array(
        [
            [
                q**2 - tiny_mass.mediator_mass**2 - eps**2 * m**2 + 1j * dark,
                -eps * m**2,
            ],
            [-eps * m**2, q**2 - m**2 + 1j * (photon + sum(cuts.values()) / 2)],
        ]
    )
    expected = np.linalg.solve(canonical, [tiny_mass.g_chi, 0.0])[1]
    # A direct sigma projection subtracts terms O(eps*s) to obtain O(eps*m²).
    # The explicit numerator retains this limit with ordinary roundoff.
    np.testing.assert_allclose(
        tiny_mass.three_pion_amplitude(q), expected, rtol=2e-13, atol=0
    )


@pytest.mark.parametrize("strength", [-1.0, 0.0, 1.0])
def test_signs_zero_sources_and_shape(card: NeutralPionSystem, strength: float) -> None:
    model = replace(card, isovector=strength)
    q = np.array([[420.0, 450.0], [500.0, 600.0]])
    amplitude = model.three_pion_amplitude(q)
    expected = model.source_response(q) @ [-model.epsilon, 1.0]
    np.testing.assert_allclose(amplitude, expected, rtol=3e-12, atol=1e-23)
    for channel in CHANNELS:
        values = model.three_pion_rates(q)[channel]
        assert values.shape == q.shape
        assert np.all(values > 0)
        for index in np.ndindex(q.shape):
            assert values[index] == model.three_pion_rates(q[index])[channel]
        np.testing.assert_array_equal(
            replace(model, g_chi=0).three_pion_rates(q)[channel], 0
        )
    decoupled = replace(
        card, g_chi=0.0, isovector=0.0, photon_contact=0.0, mediator_mass=200.0
    )
    assert decoupled.three_pion_amplitude(200.0) == 0
    decoupled = replace(decoupled, g_chi=0.2)
    assert decoupled.three_pion_amplitude(200.0) == 0


def test_direct_production_conditioning_and_decay_fold(card: NeutralPionSystem) -> None:
    q, daughter = 450.0, 70.0
    model = replace(card, photon_contact=0.8)
    matrix, _cuts, integrals = independent_system(model, q)
    response = np.linalg.solve(matrix, [model.g_chi, 0.0])
    scalar = response @ [-model.epsilon, 1.0]
    m = model.pion_mass
    pair_low, pair_high = 4 * m**2, (q - m) ** 2

    def integrand(pair: float) -> float:
        width = np.sqrt(
            max(((q - m) ** 2 - pair) * ((q + m) ** 2 - pair), 0)
        ) * np.sqrt(max(1 - 4 * m**2 / pair, 0))
        parent = (q**2 + m**2 - pair) / (2 * q)
        momentum = np.sqrt(max(parent**2 - m**2, 0))
        if momentum == 0 or not (abs(2 * daughter - parent) < momentum):
            return 0.0
        # Direct production weight includes decay flux convention 1/2,
        # neutral Bose 1/6 and all three decaying neutral pion labels.
        production = (
            width
            * (q / model.decay_constant) ** 4
            / (128 * np.pi**3 * q**2 * 6)
            * abs(scalar) ** 2
            / 2
        )
        return production * 3 * 2 * 0.98823 / momentum

    parent_min = daughter + m**2 / (4 * daughter)
    pair_end = min(pair_high, q**2 + m**2 - 2 * q * parent_min)
    direct = quad(integrand, pair_low, pair_end, epsabs=0, epsrel=2e-9)[0]
    expected_rate = integrals[NEUTRAL] * abs(scalar) ** 2 / 2
    folded = model.three_pion.stable_yield(
        q, daughter, channel=NEUTRAL, product="photon"
    )
    # Independent invariant integration versus the reused adaptive energy
    # fold, whose requested relative accuracy is 1e-8.
    np.testing.assert_allclose(
        model.three_pion_rates(q)[NEUTRAL] * folded, direct, rtol=3e-7, atol=0
    )
    np.testing.assert_allclose(direct / expected_rate, folded, rtol=3e-7, atol=0)
    other = replace(model, g_chi=-0.03, photon_contact=-7.0, mediator_mass=550.0)
    assert (
        other.three_pion.stable_yield(q, daughter, channel=NEUTRAL, product="photon")
        == folded
    )

"""Polarization sums, independent flavor traces, Gram cuts and event weights."""

# ruff: noqa: PLR2004 - numerical comparisons specify physical test cards.

from dataclasses import replace

import numpy as np
import pytest
from radiative_oracle import outgoing_amplitude

from hazma import parameters
from hazma.pseudo_scalar_mediator._radiative import (
    ChiralRadiativeVertices,
    pipi_gamma_cut,
    pipi_gamma_density,
    pipi_gamma_events,
    vector_gamma_cut,
    vector_gamma_energies,
)


@pytest.fixture
def vertices() -> ChiralRadiativeVertices:
    f = 92.2
    return ChiralRadiativeVertices(
        flavor_columns=(
            (1 / (2 * f), -1 / (2 * f), 0),
            (1 / (2 * np.sqrt(3) * f),) * 2 + (-1 / (np.sqrt(3) * f),),
        ),
        decay_constant=f,
        alpha=1 / 137.035999,
        pion_mass=139.57039,
    )


def test_vector_polarizations_width_and_published_normalization() -> None:
    q, mass = 1100.0, parameters.omega_mass
    k = (q - mass) * (q + mass) / (2 * q)
    vector = np.array([q - k, 0, 0, -k])
    photon = np.array([k, 0, 0, k])
    transverse = np.eye(4)[1:3]
    longitudinal = np.array([k / mass, 0, 0, -(q - k) / mass])
    spin_sum = sum(
        np.linalg.det(np.stack((ev, eg, vector, photon))) ** 2
        for ev in [*transverse, longitudinal]
        for eg in transverse
    )
    phase_space = k / (4 * np.pi * q)
    coupling = 1.2e-5
    cut = vector_gamma_cut(q, mass, np.array([coupling]))[0, 0].real
    # Direct physical polarizations and integrated dPhi2 independently fix
    # the absence of a 1/2 identity factor. Roundoff is below 2e-14.
    assert cut == pytest.approx(coupling**2 * spin_sum * phase_space / 2, rel=2e-14)
    nc, alpha, alpha_g, scale, flavor_trace = 3, 1 / 137.035999, 3, 1e6, -0.37
    h = nc * np.sqrt(alpha * alpha_g) * flavor_trace / (np.pi * scale)
    published = (
        nc**2
        * alpha
        * alpha_g
        * q**3
        * flavor_trace**2
        * (1 - mass**2 / q**2) ** 3
        / (32 * np.pi**3 * scale**2)
    )
    # Balkin et al. v1 Eq. (56), journal Eq. (5.2), independently fixes h.
    assert vector_gamma_cut(q, mass, np.array([h]))[0, 0].real / q == pytest.approx(
        published, rel=2e-14
    )


@pytest.mark.parametrize("mass", [parameters.omega_mass, parameters.phi_mass])
def test_vector_thresholds_lines_and_broadcast(mass: float) -> None:
    q = np.array([0, np.nextafter(mass, 0), mass, np.nextafter(mass, np.inf), 1200])
    h = np.array([1e-5, -2e-5])
    cut = vector_gamma_cut(q, mass, h)
    assert cut.shape == (5, 2, 2)
    assert np.all(cut[:3] == 0)
    assert cut[3, 0, 0].real > 0
    # The threshold cut has a cubic excess and a finite prefactor.
    open_q = mass + np.array([1e-3, 2e-3])
    measured = vector_gamma_cut(open_q, mass, h)[:, 0, 0].real
    assert measured[1] / measured[0] == pytest.approx(8, rel=2e-6)
    lines = vector_gamma_energies(open_q, mass)
    np.testing.assert_allclose(np.sum(lines, axis=-1), open_q, rtol=2e-16)
    assert np.all(lines[:, 0] > 0)
    assert np.all(lines[:, 1] >= mass)
    with pytest.raises(ValueError):
        vector_gamma_energies(mass, mass)
    np.testing.assert_allclose(
        vector_gamma_cut(100, 0, h), 100**4 * np.outer(h, h) / (32 * np.pi), rtol=2e-15
    )


def test_pion_tensor_dalitz_measure_and_photon_ward_identity() -> None:
    q, mass, t, z = 900.0, 139.57039, 500.0**2, 0.37
    root = np.sqrt(t)
    p = np.sqrt(t / 4 - mass**2)
    k = (q**2 - t) / (2 * root)
    photon = np.array([k, 0, 0, k])
    plus = np.array([root / 2, p * np.sqrt(1 - z**2), 0, p * z])
    minus = np.array([root / 2, -plus[1], 0, -plus[3]])
    tensors = [
        np.linalg.det(np.stack((eg, photon, plus, minus))) for eg in np.eye(4)[1:3]
    ]
    assert np.linalg.det(np.stack((photon, photon, plus, minus))) == 0
    swapped = [
        np.linalg.det(np.stack((eg, photon, minus, plus))) for eg in np.eye(4)[1:3]
    ]
    np.testing.assert_allclose(swapped, -np.array(tensors), rtol=2e-15, atol=0)
    beta = 2 * p / root
    phase_density = (q**2 - t) * beta / (256 * np.pi**3 * q**2)
    h = np.array([1e-9 * (1 + 2j), -3e-10j])
    expected = (
        phase_density * sum(abs(x) ** 2 for x in tensors) / 2 * np.outer(h, h.conj())
    )
    # Determinants use explicit four-vectors, rather than the production
    # polynomial. The tolerance covers their cancellation and powers.
    np.testing.assert_allclose(
        pipi_gamma_density(q, t, z, h, pion_mass=mass), expected, rtol=2e-14, atol=0
    )


def test_constant_massless_cut_and_all_labeled_moments() -> None:
    q = 600.0
    h = np.array([1e-9, -2e-9j])

    def form_factor(q: float, t: np.ndarray, z: np.ndarray) -> np.ndarray:
        return h

    expected = q**8 * np.outer(h, h.conj()) / (122880 * np.pi**3)
    # Integrating t(q²-t)³ and 1-z² analytically fixes absolute normalization.
    np.testing.assert_allclose(
        pipi_gamma_cut(q, form_factor, pion_mass=0), expected, rtol=3e-14, atol=0
    )
    energies, probabilities = pipi_gamma_events(
        q, form_factor, np.array([1, 0]), pion_mass=0
    )
    assert np.sum(probabilities) == pytest.approx(1, rel=2e-15)
    for label in ("gamma", "pi+", "pi-"):
        assert np.sum(probabilities * energies[label]) == pytest.approx(
            q / 3, rel=3e-14
        )
        assert np.sum(probabilities * energies[label] ** 2) == pytest.approx(
            5 * q**2 / 42, rel=3e-14
        )
    np.testing.assert_allclose(sum(energies.values()), q, rtol=3e-16)


@pytest.mark.parametrize(
    ("q", "t", "z"), [(500, 350**2, -0.4), (900, 780**2, 0.7), (1100, 600**2, 0.2)]
)
def test_all_flavor_traces_and_relative_exchange_phases(
    vertices: ChiralRadiativeVertices, q: float, t: float, z: float
) -> None:
    actual = vertices.pion_amplitude(q, t, z)
    expected = outgoing_amplitude(q, t, z, np.asarray(vertices.flavor_columns))
    # The oracle evaluates alternating U(3) matrix products and all rho
    # generators; 2e-14 allows different operation order in the traces.
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=0)
    np.testing.assert_allclose(
        vertices.pion_amplitude(q, t, -z), actual, rtol=2e-15, atol=0
    )
    assert actual[0].imag != 0
    np.testing.assert_array_equal(vertices.pion_form_factor(q, t, z), actual.conj())


def test_soft_anomaly_requires_contact_and_crossed_rhos(
    vertices: ChiralRadiativeVertices,
) -> None:
    f, e = vertices.decay_constant, np.sqrt(4 * np.pi * vertices.alpha)
    soft = replace(
        vertices, rho_mass=np.sqrt(2) * vertices.g * f, rho_width=0, pion_mass=1e-6
    )
    expected = -e / (4 * np.pi**2 * f**3) * np.array([1, 1 / np.sqrt(3)])
    # The universal HLS mass and soft momenta recover the independent WZW
    # pi0 and eta8 anomaly; 1e-12 bounds the finite soft-energy correction.
    np.testing.assert_allclose(
        soft.pion_amplitude(1e-4, 1e-10, 0.4), expected, rtol=1e-12, atol=0
    )


@pytest.mark.parametrize(
    ("q", "pion", "cross", "octet"),
    [
        (
            500.0,
            0.01877849318770116,
            0.012228840607161841 + 0.0002175781127917901j,
            0.0080184901628077,
        ),
        (
            900.0,
            43.95737526869905,
            31.818777487221276 + 3.2128836563450545j,
            30.386490516844884,
        ),
        (
            1100.0,
            460.4101125200024,
            281.7968516423788 + 18.082556768495913j,
            304.5314848508253,
        ),
    ],
)
def test_independent_adaptive_gram_pins(
    vertices: ChiralRadiativeVertices,
    q: float,
    pion: float,
    cross: complex,
    octet: float,
) -> None:
    expected = np.array([[pion, cross], [cross.conjugate(), octet]])
    # Independent nested adaptive integrals in Egamma/z use explicit
    # four-vector determinants and unsimplified flavor traces. Their
    # relative error estimates are below 5e-9; 3e-8 also covers the
    # deterministic grid's resolution of crossed-rho threshold cusps.
    np.testing.assert_allclose(
        pipi_gamma_cut(q, vertices.pion_form_factor, pion_mass=vertices.pion_mass),
        expected,
        rtol=3e-8,
        atol=0,
    )


def test_massive_soft_opening_power() -> None:
    mass = 139.57039

    def constant(q: float, t: np.ndarray, z: np.ndarray) -> np.ndarray:
        return np.array([1e-9])

    cuts = [
        pipi_gamma_cut(2 * mass + excess, constant, pion_mass=mass)[0, 0].real
        for excess in (1e-3, 2e-3)
    ]
    # Egamma³ times (excess-Egamma)^(3/2), integrated dEgamma,
    # gives the 11/2 power. Finite excess/m corrections are below 2e-5.
    assert cuts[1] / cuts[0] == pytest.approx(2**5.5, rel=2e-5)


def test_complex_projection_basis_covariance_and_hermiticity(
    vertices: ChiralRadiativeVertices,
) -> None:
    q = 1100.0
    y = np.array([1 + 0.2j, -0.4 + 0.9j])
    cut = pipi_gamma_cut(q, vertices.pion_form_factor, pion_mass=vertices.pion_mass)
    np.testing.assert_allclose(cut, cut.conj().T, rtol=1e-14, atol=1e-15)
    assert np.linalg.eigvalsh(cut).min() > 0
    assert abs(cut[0, 1].imag) > 0.01

    def projected(q: float, t: np.ndarray, z: np.ndarray) -> np.ndarray:
        # Physical outgoing A has +i rho widths, then A^T y is projected
        # before conjugating to an optical column. This tests strong phases
        # with complex y rather than silently relying on real vertices.
        return np.sum(vertices.pion_amplitude(q, t, z) * y, axis=-1)[..., None].conj()

    physical = pipi_gamma_cut(q, projected, pion_mass=vertices.pion_mass)[0, 0].real
    assert np.vdot(y, cut @ y).real == pytest.approx(physical, rel=3e-14)
    wrong = np.vdot(y, cut.conj() @ y).real
    assert abs(wrong / physical - 1) > 0.01
    transform = np.array([[1.3, 0.2], [-0.4, 0.9]])
    # phi_old=R phi_new: h_new=R^T h_old and y_new=R^-1 y_old.
    transformed = replace(
        vertices,
        flavor_columns=tuple(map(tuple, transform.T @ vertices.flavor_columns)),
    )
    new_cut = pipi_gamma_cut(
        q, transformed.pion_form_factor, pion_mass=vertices.pion_mass
    )
    np.testing.assert_allclose(
        new_cut, transform.T @ cut @ transform, rtol=3e-14, atol=1e-14
    )
    new_y = np.linalg.solve(transform, y)
    assert np.vdot(new_y, new_cut @ new_y).real == pytest.approx(physical, rel=4e-14)


def test_declared_derivative_source_sign_and_optical_identity(
    vertices: ChiralRadiativeVertices,
) -> None:
    q, epsilon, mediator_mass, neutral_mass = 500.0, 0.003, 320.0, 135.0
    pion_column = np.array(vertices.flavor_columns[0])
    source_vertices = replace(
        vertices, flavor_columns=tuple(map(tuple, [epsilon * pion_column, pion_column]))
    )
    cut = pipi_gamma_cut(
        q, source_vertices.pion_form_factor, pion_mass=vertices.pion_mass
    )
    source = np.array([0.1, 0])
    # Balkin's Ptilde=P+(f/fa)c_q*a and K_ai=+<T_i c_q> use the
    # same positive source sign. This isolated two-field identity fixes
    # the convention without importing the benchmark's opposite sign.
    kinetic = np.array([[1 + epsilon**2, epsilon], [epsilon, 1]])
    matrix = q**2 * kinetic - np.diag([mediator_mass**2, neutral_mass**2]) + 1j * cut
    y = np.linalg.solve(matrix, source)
    amplitude = source_vertices.pion_amplitude(q, 350**2, 0.3)
    expected = (
        -source[0] * epsilon * neutral_mass**2 * amplitude[1] / np.linalg.det(matrix)
    )
    assert amplitude @ y == pytest.approx(expected, rel=2e-13, abs=0)
    assert np.vdot(y, cut @ y).real == pytest.approx(
        -np.vdot(source, y).imag, rel=2e-13
    )
    # At zero neutral mass the derivative contact and mixing cancel,
    # including the common resummed radiative cut.
    matrix[1, 1] += neutral_mass**2
    y = np.linalg.solve(matrix, source)
    incoherent = np.sum(abs(amplitude * y))
    assert abs(amplitude @ y) < 2e-14 * incoherent


def test_event_support_conditioning_and_quadrature_convergence(
    vertices: ChiralRadiativeVertices,
) -> None:
    q, y = 1100.0, np.array([1 + 0.3j, 0.2 - 0.5j])
    cuts = [
        pipi_gamma_cut(
            q, vertices.pion_form_factor, pion_mass=vertices.pion_mass, order=n
        )
        for n in (96, 192)
    ]
    # The full physical-width rho Dalitz grid resolves contact/exchange
    # interference to 3e-8 at the upper validation point.
    np.testing.assert_allclose(cuts[0], cuts[1], rtol=3e-8, atol=0)
    energies, weights = pipi_gamma_events(
        q, vertices.pion_form_factor, y, pion_mass=vertices.pion_mass
    )
    np.testing.assert_allclose(sum(energies.values()), q, rtol=3e-16)
    assert weights.sum() == pytest.approx(1, rel=2e-15)
    assert np.all(energies["pi+"] >= vertices.pion_mass)
    assert np.all(energies["pi-"] >= vertices.pion_mass)
    assert np.all(energies["gamma"] > 0)
    assert np.sum(weights * energies["pi+"]) == pytest.approx(
        np.sum(weights * energies["pi-"]), rel=2e-15
    )
    # The source changes the distribution through coherent Dalitz weights.
    energies2, weights2 = pipi_gamma_events(
        q, vertices.pion_form_factor, np.array([0, 1]), pion_mass=vertices.pion_mass
    )
    assert (
        abs(np.sum(weights * energies["gamma"]) - np.sum(weights2 * energies2["gamma"]))
        > 1
    )


def test_pion_thresholds_and_closed_conditionals(
    vertices: ChiralRadiativeVertices,
) -> None:
    mass = vertices.pion_mass
    for q in [0, np.nextafter(2 * mass, 0), 2 * mass]:
        assert np.all(pipi_gamma_cut(q, vertices.pion_form_factor, pion_mass=mass) == 0)
        with pytest.raises(ValueError):
            pipi_gamma_events(q, vertices.pion_form_factor, np.ones(2), pion_mass=mass)
    q = np.nextafter(2 * mass, np.inf)
    cut = pipi_gamma_cut(q, vertices.pion_form_factor, pion_mass=mass)
    assert np.all(np.isfinite(cut))
    assert cut[0, 0].real > 0
    energies, weights = pipi_gamma_events(
        q, vertices.pion_form_factor, np.ones(2), pion_mass=mass
    )
    assert np.all(energies["pi+"] >= mass)
    assert np.all(energies["pi-"] >= mass)
    assert weights.sum() == pytest.approx(1, rel=2e-15)
    for t, z in [(4 * mass**2, 0), (800**2, 0), (mass**2, 0), (400**2, 2)]:
        assert np.all(pipi_gamma_density(800, t, z, np.ones(2), pion_mass=mass) == 0)


def test_nearest_open_internal_invariant_rounding() -> None:
    mass = float.fromhex("0x1.400956c6f5c72p+0")
    q = np.nextafter(2 * mass, np.inf)

    def constant(q: float, t: np.ndarray, z: np.ndarray) -> np.ndarray:
        return np.ones(1)

    # 100-digit analytic opening measure: Delta^5.5*Beta(5/2,4)
    # /(6144*pi^3*q²*2m). Corrections O(Delta/m²) are below roundoff;
    # the 3e-14 budget covers binary arithmetic and endpoint quadrature.
    expected = 2.36805699660551141208872977382257449e-89
    assert pipi_gamma_cut(q, constant, pion_mass=mass)[0, 0].real == pytest.approx(
        expected, rel=3e-14, abs=0
    )
    vertices = ChiralRadiativeVertices(
        flavor_columns=((0.001, 0.001, 0),), pion_mass=mass
    )
    assert pipi_gamma_cut(q, vertices.pion_form_factor, pion_mass=mass)[0, 0].real > 0
    energies, probabilities = pipi_gamma_events(
        q, vertices.pion_form_factor, np.ones(1), pion_mass=mass
    )
    assert np.all(np.isfinite(probabilities))
    assert probabilities.sum() == pytest.approx(1, rel=2e-15)
    np.testing.assert_allclose(sum(energies.values()), q, rtol=3e-16)
    for label in ("pi+", "pi-"):
        assert np.all(energies[label] >= mass)


def test_zero_width_rho_requires_pion_channel_below_pole(
    vertices: ChiralRadiativeVertices,
) -> None:
    zero = replace(vertices, rho_width=0)
    for q in (zero.rho_mass, np.nextafter(zero.rho_mass, np.inf), 1050.0):
        with pytest.raises(ValueError, match="positive rho_width"):
            zero.pion_amplitude(q, q**2, 0)
        for order in (96, 192):
            with pytest.raises(ValueError, match="positive rho_width"):
                pipi_gamma_cut(q, zero.pion_form_factor, order=order)
    below = np.nextafter(zero.rho_mass, 0)
    assert np.all(np.isfinite(zero.pion_amplitude(below, below**2, 0)))
    for channel, cut in zero.vector_cuts(1100).items():
        np.testing.assert_array_equal(cut, vertices.vector_cuts(1100)[channel])


@pytest.mark.parametrize(
    "response", [1e200, 1e-180, complex(1.7e308, 1.7e308), complex(1e-320, 1e-320)]
)
def test_conditional_events_ignore_extreme_finite_response_scale(
    response: complex,
) -> None:
    vertices = ChiralRadiativeVertices(flavor_columns=((0.001, 0.001, 0),))
    expected_energies, expected = pipi_gamma_events(
        850, vertices.pion_form_factor, np.ones(1)
    )
    with np.errstate(all="raise"):
        energies, actual = pipi_gamma_events(
            850, vertices.pion_form_factor, np.array([response])
        )
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=0)
    assert np.all(np.isfinite(actual))
    assert actual.sum() == pytest.approx(1, rel=2e-15)
    for label in energies:
        np.testing.assert_array_equal(energies[label], expected_energies[label])


def test_conditional_projection_requires_finite_nonzero_probability() -> None:
    for column in (np.array([1e300, 0]), np.array([0, 1])):

        def constant(
            q: float, t: np.ndarray, z: np.ndarray, h: np.ndarray = column
        ) -> np.ndarray:
            return h

        with (
            np.errstate(all="raise"),
            pytest.raises(ValueError, match="finite nonzero"),
        ):
            pipi_gamma_events(850, constant, np.array([1, 0]))


def test_vector_flavor_normalization_and_declared_domain(
    vertices: ChiralRadiativeVertices,
) -> None:
    prefactor = 3 * np.sqrt(4 * np.pi * vertices.alpha) * vertices.g / (4 * np.pi**2)
    for channel, generator in [
        ("omega gamma", np.diag([0.5, 0.5, 0])),
        ("phi gamma", np.diag([0, 0, 1 / np.sqrt(2)])),
    ]:
        expected = [
            prefactor
            * 2
            * np.trace(np.diag(d) @ generator @ np.diag([2 / 3, -1 / 3, -1 / 3]))
            for d in vertices.flavor_columns
        ]
        np.testing.assert_allclose(
            vertices.vector_couplings(channel), expected, rtol=3e-15, atol=0
        )
    assert set(vertices.vector_cuts(1100)) == {"omega gamma", "phi gamma"}
    with pytest.raises(ValueError):
        vertices.vector_couplings("rho gamma")
    with pytest.raises(ValueError):
        vertices.vector_cuts(1200.1)
    with pytest.raises(ValueError):
        vertices.pion_amplitude(1200.1, 300**2, 0)


@pytest.mark.parametrize("value", [-1, np.nan, np.inf, 1j])
def test_invalid_energies(
    value: float | complex, vertices: ChiralRadiativeVertices
) -> None:
    with pytest.raises(ValueError):
        vector_gamma_cut(value, 800, np.ones(2))
    with pytest.raises(ValueError):
        pipi_gamma_cut(value, vertices.pion_form_factor)


def test_invalid_columns_and_zero_projection(vertices: ChiralRadiativeVertices) -> None:
    for column in [1, [], [np.nan], [np.inf]]:
        with pytest.raises(ValueError):
            vector_gamma_cut(900, 800, column)
    with pytest.raises(ValueError):
        pipi_gamma_events(800, vertices.pion_form_factor, np.zeros(2))
    with pytest.raises(ValueError):
        pipi_gamma_events(800, vertices.pion_form_factor, np.ones(3))
    with pytest.raises(ValueError):
        pipi_gamma_cut(800, vertices.pion_form_factor, order=2)
    for t, z in [(vertices.pion_mass**2, 0), (900**2, 0), (400**2, 2)]:
        with pytest.raises(ValueError):
            vertices.pion_amplitude(800, t, z)
    assert np.all(vertices.pion_amplitude(0, 4 * vertices.pion_mass**2, 0) == 0)

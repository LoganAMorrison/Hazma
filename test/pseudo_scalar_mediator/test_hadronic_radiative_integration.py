"""Bounded common-cut assembly for the declared LO U(3) source conventions.

These checks establish exclusive bookkeeping and normalization, rather than
precision HLS hadronic predictions or inclusive totals above 600 MeV.
"""

# ruff: noqa: PLR2004 - numerical comparisons specify physical test cards.

from dataclasses import replace
from itertools import permutations

import numpy as np
import pytest

from hazma import parameters
from hazma.phase_space import ThreeBody
from hazma.pseudo_scalar_mediator._coherent_flavor import CoherentFlavorSystem
from hazma.pseudo_scalar_mediator._flavor_three_pion import FlavorThreePionCuts
from hazma.pseudo_scalar_mediator._mixed_cp import incoming_density
from hazma.pseudo_scalar_mediator._radiative import (
    ChiralRadiativeVertices,
    pipi_gamma_cut,
    pipi_gamma_events,
)
from hazma.pseudo_scalar_mediator._source import PseudoScalarSource

_T = np.array(
    [
        [0.5, -0.5, 0],
        [1 / np.sqrt(12), 1 / np.sqrt(12), -2 / np.sqrt(12)],
        [1 / np.sqrt(6)] * 3,
    ]
)
Providers = tuple[CoherentFlavorSystem, FlavorThreePionCuts, ChiralRadiativeVertices]


@pytest.fixture
def providers() -> Providers:
    source = PseudoScalarSource(
        dm_mass_mev=40,
        mediator_mass_mev=700,
        scale_mev=1e6,
        c_f={"u": 0.7, "d": -0.2, "s": 0.4, "mu": 0.15},
        g_f={"u": 2e-6, "d": -1e-6, "s": 3e-6, "e": 2e-5, "mu": -3e-5},
        c_g=0.6,
        c_gamma=-1.3,
        g_p=0.07,
        g_s=0.04,
        theory="hls",
    )
    system = CoherentFlavorSystem(
        source=source,
        anomaly_mass=800,
        decay_constant=92.2,
        condensate=parameters.neutral_pion_mass**2 / (2.16 + 4.67),
        alpha=1 / 137.035999,
    )
    # Diagonalize the QCD-only meson Hessian, before adding a mediator or
    # kinetic shear. The external state contains no mediator admixture.
    qcd_mass = 4 * system.condensate * (_T * system.light_quark_masses) @ _T.T
    qcd_mass[-1, -1] += system.anomaly_mass**2
    _, vectors = np.linalg.eigh(qcd_mass)
    pion = vectors[:, 0] * np.sign(vectors[0, 0])
    common_mass = np.sqrt(system.condensate * sum(system.light_quark_masses[:2]))
    matched = system.local_chiral_source
    three_pion = FlavorThreePionCuts(
        axial=matched.axial,
        pseudoscalar=matched.density,
        decay_constant=system.decay_constant,
        condensate=system.condensate,
        light_masses=tuple(system.light_quark_masses),
        pion_mass=common_mass,
        neutral_pion_vector=tuple(pion),
        allow_lo_extrapolation=True,
    )
    radiative = ChiralRadiativeVertices(
        flavor_columns=tuple(map(tuple, system.hls_flavor_columns)),
        decay_constant=system.decay_constant,
        alpha=system.alpha,
    )
    return system, three_pion, radiative


def _additional_cuts(q: float, providers: Providers) -> dict[str, np.ndarray]:
    _, three_pion, radiative = providers
    return {
        **three_pion.cut_matrices(q),
        "pi+ pi- gamma": pipi_gamma_cut(
            q, radiative.pion_form_factor, pion_mass=radiative.pion_mass
        ),
        **radiative.vector_cuts(q),
    }


def test_exact_bare_binding_and_qcd_pion_projection(providers: Providers) -> None:
    system, three_pion, radiative = providers
    columns = np.array(radiative.flavor_columns)
    np.testing.assert_array_equal(columns[0], system.local_chiral_source.axial)
    np.testing.assert_array_equal(columns[1:], -_T / system.decay_constant)
    assert three_pion.axial == system.local_chiral_source.axial
    assert three_pion.pseudoscalar == system.local_chiral_source.density
    qcd_mass = 4 * system.condensate * (_T * system.light_quark_masses) @ _T.T
    qcd_mass[-1, -1] += system.anomaly_mass**2
    # The QCD block agrees with the selected U(3) action; no four-state
    # eigenvector or mediator component enters the external projection.
    np.testing.assert_allclose(qcd_mass, system.mass_matrix[1:, 1:], rtol=2e-15, atol=0)
    pion = np.array(three_pion.neutral_pion_vector)
    eigenvalues = np.linalg.eigvalsh(qcd_mass)
    np.testing.assert_allclose(
        qcd_mass @ pion, eigenvalues[0] * pion, rtol=3e-14, atol=0
    )
    assert pion[0] > 0
    assert np.all(abs(pion[1:]) > 1e-4)
    assert np.sqrt(eigenvalues[0]) < three_pion.pion_mass
    assert three_pion.pion_mass**2 == pytest.approx(
        system.condensate * sum(system.light_quark_masses[:2]), rel=2e-15
    )
    bare_pi3 = replace(three_pion, neutral_pion_vector=(1, 0, 0))
    assert not np.allclose(
        three_pion.cut_matrices(450)["pi0 pi0 pi0"],
        bare_pi3.cut_matrices(450)["pi0 pi0 pi0"],
        rtol=0.01,
        atol=0,
    )


@pytest.mark.parametrize("q", [450.0, 850.0, 1050.0])
def test_common_exclusive_grams_unit_response_and_optical_identity(
    q: float, providers: Providers
) -> None:
    system, _, _ = providers
    additional = _additional_cuts(q, providers)
    assert set(additional) == {
        "pi+ pi- pi0",
        "pi0 pi0 pi0",
        "pi+ pi- gamma",
        "omega gamma",
        "phi gamma",
    }
    assert "rho gamma" not in additional
    resolved = system.cut_matrices(q, additional_cuts=additional)
    for name, supplied in additional.items():
        # Hermitian validation may remove rounding residue, but must not
        # conjugate or discard the supplied physical strong phase.
        bound = 64 * np.finfo(float).eps * np.max(abs(supplied))
        np.testing.assert_allclose(resolved[name], supplied, rtol=0, atol=bound)
    pion_cut = additional["pi+ pi- gamma"]
    assert pion_cut[1, 2].imag != 0
    assert resolved["pi+ pi- gamma"][1, 2].imag == pytest.approx(
        pion_cut[1, 2].imag, rel=3e-14, abs=0
    )
    # Build the independent dense kernel directly from supplied matrices,
    # rather than from the engine's returned additional-cut matrices.
    owned = system.cut_matrices(q)
    total = sum(owned.values()) + sum(additional.values())
    kernel = q**2 * system.kinetic_matrix - system.mass_matrix + 1j * total
    unit_source = np.array([1, 0, 0, 0])
    independent = np.linalg.solve(kernel, unit_source)
    unit = system.unit_response(q, additional_cuts=additional)
    # Dense selected-basis inversion is independent of the production
    # canonical-metric solve. These points avoid narrow poles and zeros.
    np.testing.assert_allclose(unit, independent, rtol=3e-12, atol=0)
    wrong = dict(additional)
    wrong["pi+ pi- gamma"] = pion_cut.conj()
    wrong_kernel = (
        q**2 * system.kinetic_matrix
        - system.mass_matrix
        + 1j * (sum(owned.values()) + sum(wrong.values()))
    )
    wrong_unit = np.linalg.solve(wrong_kernel, unit_source)
    physical_projection = np.vdot(independent, pion_cut @ independent).real
    wrong_projection = np.vdot(wrong_unit, pion_cut.conj() @ wrong_unit).real
    # Flipping the strong phase changes a resolved production rate by
    # 7e-8 to 4e-5 on these cards, well above the 3e-12 numerical budget.
    assert abs(wrong_projection / physical_projection - 1) > 1e-9
    np.testing.assert_allclose(
        system.inverse_propagator(q, additional_cuts=additional),
        kernel,
        rtol=2e-15,
        atol=0,
    )
    response = system.source_response(q, additional_cuts=additional)
    np.testing.assert_allclose(response, system.source.g_p * unit, rtol=2e-15, atol=0)
    projections = {}
    for name, cut in resolved.items():
        # Positive Gram matrices retain signed interference entries; tiny
        # negative null eigenvalues are limited by binary64 summation.
        scale = np.max(abs(cut))
        assert np.linalg.eigvalsh(cut).min() >= -1e-13 * scale
        projections[name] = np.vdot(unit, cut @ unit).real
        assert projections[name] >= 0
    assert -unit[0].imag == pytest.approx(sum(projections.values()), rel=3e-12)
    # Initial spin average rho and invariant Moller flux 1/q² give
    # 2*rho/q² times the unit Gram projection, with no population factor.
    density = incoming_density(
        q, system.source.dm_mass_mev, system.source.g_s, system.source.g_p
    )
    incoming = 2 * density / q**2
    beta2 = (
        (q - 2 * system.source.dm_mass_mev) * (q + 2 * system.source.dm_mass_mev) / q**2
    )
    assert incoming == pytest.approx(
        system.source.g_p**2 + system.source.g_s**2 * beta2, rel=2e-15
    )
    assert system.photon_rate(q, additional_cuts=additional) == pytest.approx(
        incoming * projections["gamma gamma"], rel=3e-12
    )
    pseudoscalar = replace(system, source=replace(system.source, g_s=0))
    pseudo_unit = pseudoscalar.unit_response(q, additional_cuts=additional)
    pseudo_response = pseudoscalar.source_response(q, additional_cuts=additional)
    np.testing.assert_array_equal(pseudo_response, system.source.g_p * pseudo_unit)
    for cut in additional.values():
        # A coherently suppressed projection loses several digits in its
        # quadratic matrix contraction; 2e-12 covers scaling roundoff there.
        assert np.vdot(pseudo_response, cut @ pseudo_response).real == pytest.approx(
            system.source.g_p**2 * np.vdot(pseudo_unit, cut @ pseudo_unit).real,
            rel=2e-12,
            abs=0,
        )
    assert (projections["omega gamma"] > 0) == (q > parameters.omega_mass)
    assert (projections["phi gamma"] > 0) == (q > parameters.phi_mass)
    with pytest.raises(ValueError, match="distinct"):
        system.cut_matrices(
            q, additional_cuts={"gamma gamma": additional["pi+ pi- gamma"]}
        )


@pytest.mark.parametrize("q", [450.0, 850.0, 1050.0])
def test_production_weights_and_three_body_flux(q: float, providers: Providers) -> None:
    system, three_pion, radiative = providers
    additional = _additional_cuts(q, providers)
    unit = system.unit_response(q, additional_cuts=additional)
    for channel in ("pi+ pi- pi0", "pi0 pi0 pi0"):
        symmetry = 6 if channel == "pi0 pi0 pi0" else 1

        def msqrd(
            x: float, _y: float, selected: str = channel, identity: int = symmetry
        ) -> float:
            return (
                abs(three_pion.bare_amplitude(q, x, channel=selected) @ unit) ** 2
                / identity
            )

        # Particle 1 is the neutral spectator, so ThreeBody's first
        # invariant is the charged pair (or any identical neutral pair).
        integral = ThreeBody(
            q, (three_pion.pion_mass,) * 3, msqrd=msqrd, msqrd_signature="st"
        ).integrate(method="quad", epsabs=1e-28, epsrel=2e-9)[0]
        projection = np.vdot(unit, additional[channel] @ unit).real
        assert integral == pytest.approx(2 * projection, rel=2e-8, abs=0)
        nodes = three_pion.marginal_nodes(q, channel=channel, response=unit)
        assert len(nodes) == 3
        for marginal in nodes:
            assert marginal.weights.sum() == pytest.approx(1, rel=3e-14)
        assert sum(
            np.dot(item.weights, item.energies) for item in nodes
        ) == pytest.approx(q, rel=3e-14)
    energies, probabilities = pipi_gamma_events(
        q, radiative.pion_form_factor, unit, pion_mass=radiative.pion_mass
    )
    assert probabilities.sum() == pytest.approx(1, rel=2e-15)
    np.testing.assert_allclose(sum(energies.values()), q, rtol=3e-16)
    assert np.all(energies["pi+"] >= radiative.pion_mass)
    assert np.all(energies["pi-"] >= radiative.pion_mass)


def test_radiative_outgoing_phase_space_and_flux(providers: Providers) -> None:
    system, _, radiative = providers
    q, mass = 450.0, radiative.pion_mass
    additional = _additional_cuts(q, providers)
    unit = system.unit_response(q, additional_cuts=additional)

    def msqrd(pair: float, crossed: float) -> float:
        gap = q**2 - pair
        beta = np.sqrt(1 - 4 * mass**2 / pair)
        # ThreeBody orders (gamma,pi+,pi-), making its invariants pair
        # and (gamma+pi-)². Clamp only endpoint roundoff from that map.
        z = np.clip((2 * (crossed - mass**2) / gap - 1) / beta, -1, 1)
        coefficient = radiative.pion_amplitude(q, pair, z) @ unit
        tensor = gap**2 * pair * beta**2 * (1 - z**2) / 16
        return abs(coefficient) ** 2 * tensor

    integral = ThreeBody(
        q, (0, mass, mass), msqrd=msqrd, msqrd_signature="st"
    ).integrate(method="quad", epsabs=1e-28, epsrel=2e-8)[0]
    projection = np.vdot(unit, additional["pi+ pi- gamma"] @ unit).real
    assert integral == pytest.approx(2 * projection, rel=5e-8, abs=0)
    density = incoming_density(
        q, system.source.dm_mass_mev, system.source.g_s, system.source.g_p
    )
    assert density * integral / q**2 == pytest.approx(
        2 * density * projection / q**2, rel=5e-8, abs=0
    )


@pytest.mark.parametrize(
    ("channel", "mass"),
    [("omega gamma", parameters.omega_mass), ("phi gamma", parameters.phi_mass)],
)
def test_common_vector_threshold_ownership(
    channel: str, mass: float, providers: Providers
) -> None:
    system, _, radiative = providers
    q = np.array([np.nextafter(mass, 0), mass, np.nextafter(mass, np.inf)])
    cuts = np.stack([radiative.vector_cuts(float(energy))[channel] for energy in q])
    assert np.all(cuts[:2] == 0)
    assert np.trace(cuts[2]).real > 0
    # The engine admits the physical threshold as an exclusive additional
    # channel without inventing a separate rho gamma mode or total width.
    selected = system.cut_matrices(q, additional_cuts={channel: cuts})
    np.testing.assert_allclose(selected[channel], cuts, rtol=2e-15, atol=0)


def test_three_pion_extrapolation_and_common_domain(providers: Providers) -> None:
    system, three_pion, _ = providers
    default = replace(three_pion, allow_lo_extrapolation=False)
    assert default.max_energy == 600
    assert three_pion.max_energy == system.maximum_energy == 1100
    for channel, cut in default.cut_matrices(450).items():
        np.testing.assert_array_equal(cut, three_pion.cut_matrices(450)[channel])
    with pytest.raises(ValueError, match="600"):
        default.cut_matrices(850)
    with pytest.raises(ValueError, match="1100"):
        three_pion.cut_matrices(np.nextafter(1100, np.inf))
    with pytest.raises(ValueError, match="1100"):
        system.unit_response(np.nextafter(1100, np.inf))


def test_pointlike_wzw_against_full_hls_soft_limit(providers: Providers) -> None:
    _, _, radiative = providers
    e, f = np.sqrt(4 * np.pi * radiative.alpha), radiative.decay_constant
    plus = np.zeros((3, 3))
    plus[0, 1] = 1 / np.sqrt(2)
    charge = np.diag([2 / 3, -1 / 3, -1 / 3])
    pointlike = []
    for flavor in radiative.flavor_columns:
        matrices = (np.diag(flavor), plus, plus.T)
        antisymmetric = np.zeros((3, 3))
        for order in permutations(range(3)):
            inversions = sum(
                order[i] > order[j] for i in range(3) for j in range(i + 1, 3)
            )
            antisymmetric += (
                (-1) ** inversions
                * matrices[order[0]]
                @ matrices[order[1]]
                @ matrices[order[2]]
            )
        # Differentiate the nonhomogeneous WZW photon/three-P term,
        # whose coefficient is -Nc e/(6pi² f²) after one bare insertion.
        pointlike.append(
            -3 * e / (6 * np.pi**2 * f**2) * 2 * np.trace(charge @ antisymmetric)
        )
    expected = -e * np.array(radiative.flavor_columns)[:, 0] / (2 * np.pi**2 * f**2)
    np.testing.assert_allclose(pointlike, expected, rtol=3e-15, atol=0)
    soft = replace(
        radiative, rho_mass=np.sqrt(2) * radiative.g * f, rho_width=0, pion_mass=1e-6
    )
    # Finite soft momenta are below 1e-6 of the rho mass; the 1e-12
    # tolerance bounds the residual momentum correction, not HLS precision.
    np.testing.assert_allclose(
        soft.pion_amplitude(1e-4, 1e-10, 0.2), expected, rtol=1e-12, atol=0
    )

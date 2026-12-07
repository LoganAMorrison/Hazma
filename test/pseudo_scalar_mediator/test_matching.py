"""Anomalous-current identities, finite triangles and chiral invariants."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hazma.parameters import alpha_em, standard_model_masses, vh
from hazma.pseudo_scalar_mediator._matching import (
    effective_fermion_couplings,
    fermion_loop,
    heavy_gluon_coefficient,
    match_chiral_source,
    regular_photon_amplitude,
)
from hazma.pseudo_scalar_mediator._source import FLAVORS, PseudoScalarSource

_LOOP_PINS = json.loads(Path(__file__).with_name("matching_loop_pins.json").read_text())


@pytest.fixture
def source() -> PseudoScalarSource:
    return PseudoScalarSource(
        dm_mass_mev=55,
        mediator_mass_mev=250,
        scale_mev=1e5,
        c_g=0.7,
        c_gamma=-0.4,
        g_f={q: 1e-4 * (i - 3) for i, q in enumerate(FLAVORS)},
        c_f={q: 0.03 * (i - 4) for i, q in enumerate(FLAVORS)},
    )


def _complex_pin(value: list[str]) -> complex:
    """Round the independent offline high-precision reference to binary64."""
    return complex(float(value[0]), float(value[1]))


@pytest.mark.parametrize("ratio", [0, 1e-10, 0.02, 0.7, 1, 1.000001, 2, 1e8])
def test_finite_complex_loop(ratio: float) -> None:
    mass = 7.3
    q = 2 * mass * ratio
    expected = _LOOP_PINS["finite"][str(ratio)]
    # Offline 100-digit analytic continuation, rounded only when read.
    # Float arithmetic in the continuation allows 3e-13 near the cut;
    # derivative subtraction outside the series allows 3e-12.
    np.testing.assert_allclose(
        fermion_loop(q, mass), _complex_pin(expected["mass"]), rtol=3e-13
    )
    np.testing.assert_allclose(
        fermion_loop(q, mass, basis="derivative"),
        _complex_pin(expected["derivative"]),
        rtol=3e-12,
        atol=1e-30,
    )


def test_derivative_decoupling_series_and_scalar_array_parity() -> None:
    pins = _LOOP_PINS["derivative_series"]
    x = np.array([float(value) for value in pins])
    expected = np.array([_complex_pin(value) for value in pins.values()])
    actual = fermion_loop(2 * x, 1, basis="derivative")
    # Horner roundoff plus the first omitted analytic coefficient is
    # below 1e-15 relative throughout the supported series interval.
    np.testing.assert_allclose(actual, expected, rtol=1e-15, atol=0)
    for ratio, value in zip(x, actual, strict=True):
        assert value == fermion_loop(2 * ratio, 1, basis="derivative")
    assert actual[0] == 0


def test_derivative_series_boundary_continuity() -> None:
    pins = _LOOP_PINS["series_boundary"]
    x = np.array([float(value) for value in pins])
    expected = np.array([_complex_pin(value) for value in pins.values()])
    # The first float outside the series uses a difference of unit-sized
    # terms. A 3e-12 budget bounds cancellation and the branch transition.
    np.testing.assert_allclose(
        fermion_loop(2 * x, 1, basis="derivative"), expected, rtol=3e-12, atol=0
    )


def test_loop_threshold_and_broadcast() -> None:
    m = np.array([1.0, 20.0])
    q = np.array([0.0, 2.0, 4.0])[:, None] * m
    result = fermion_loop(q, m)
    np.testing.assert_allclose(result[0], -1, rtol=0, atol=0)
    np.testing.assert_allclose(result[1], -np.pi**2 / 4, rtol=2e-16)
    assert np.all(result[2].imag < 0)
    assert isinstance(fermion_loop(0, 1), complex)
    for i in range(3):
        for j in range(2):
            assert result[i, j] == fermion_loop(q[i, j], m[j])


def test_nearest_open_threshold_and_extreme_mass_ratio() -> None:
    mass = 105.6583755
    energy = np.nextafter(2 * mass, np.inf)
    expected = _complex_pin(_LOOP_PINS["nearest_open"]["mass"])
    # Check the tiny absorptive component separately: a total complex
    # relative error would hide complete loss of this newly opened cut.
    np.testing.assert_allclose(
        fermion_loop(energy, mass).imag, expected.imag, rtol=4e-16
    )
    assert fermion_loop(1e308, 1e-308) == 0
    assert fermion_loop(1e308, 1e-308, basis="derivative") == 1
    assert fermion_loop(0, 1e308, basis="derivative") == 0


def test_yukawa_effective_couplings_and_raw_identity(
    source: PseudoScalarSource,
) -> None:
    card = PseudoScalarSource.yukawa(
        0.4,
        dm_mass_mev=55,
        mediator_mass_mev=250,
        scale_mev=1e5,
        c_f=dict(source.c_f),
    )
    raw = card.to_json()
    fingerprint = card.fingerprint
    effective = effective_fermion_couplings(card)
    for flavor in FLAVORS:
        mass = standard_model_masses[flavor]
        assert effective[flavor] == 0.4 * (mass / vh) + mass * card.c_f[flavor] / 1e5
    with pytest.raises(TypeError):
        effective["e"] = 1
    match_chiral_source(card, 250)
    regular_photon_amplitude(card, 250)
    assert card.to_json() == raw
    assert card.fingerprint == fingerprint


def test_mass_derivative_basis_identity(source: PseudoScalarSource) -> None:
    # Integrating each axial current by parts adds +c_q to c_G and
    # +2*Nc*Q^2*c_f to c_gamma (Bauer 1708.00443 Eq. 15).
    colors = dict(
        u=4 / 3, d=1 / 3, s=1 / 3, c=4 / 3, b=1 / 3, t=4 / 3, e=1, mu=1, tau=1
    )
    mass_basis = replace(
        source,
        g_f=effective_fermion_couplings(source),
        c_f={},
        c_g=source.c_g + sum(source.c_f[q] for q in ("u", "d", "s", "c", "b", "t")),
        c_gamma=source.c_gamma + 2 * sum(colors[q] * source.c_f[q] for q in FLAVORS),
    )
    q = np.array([0, 0.2, 10, 300, 1000])
    # Algebraically identical representations; double-rounding only.
    np.testing.assert_allclose(
        regular_photon_amplitude(source, q),
        regular_photon_amplitude(mass_basis, q),
        rtol=4e-14,
        atol=1e-20,
    )
    for energy in q:
        original = match_chiral_source(source, energy)
        converted = match_chiral_source(mass_basis, energy)
        np.testing.assert_allclose(
            original.axial, converted.axial, rtol=2e-14, atol=1e-20
        )
        np.testing.assert_allclose(original.density, converted.density, rtol=2e-14)


def test_signed_electron_contact_and_decoupling(source: PseudoScalarSource) -> None:
    mass = standard_model_masses["e"]
    derivative = replace(source, g_f={}, c_f={"e": 0.8}, c_g=0, c_gamma=0)
    mass_basis = replace(
        derivative, c_f={}, g_f={"e": 0.8 * mass / source.scale_mev}, c_gamma=1.6
    )
    assert regular_photon_amplitude(derivative, 0) == 0
    np.testing.assert_allclose(regular_photon_amplitude(mass_basis, 0), 0, atol=1e-23)
    q = mass * 1e-8
    expected = -alpha_em / np.pi * 0.8 / source.scale_mev * (q / mass) ** 2 / 12
    np.testing.assert_allclose(
        regular_photon_amplitude(derivative, q), expected, rtol=3e-16
    )
    isolated_mass = replace(
        derivative, c_f={}, g_f={"e": 0.8 * mass / source.scale_mev}
    )
    np.testing.assert_allclose(
        regular_photon_amplitude(isolated_mass, 0),
        -alpha_em / np.pi * 0.8 / source.scale_mev,
        rtol=2e-16,
    )
    opposite_contact = replace(mass_basis, c_gamma=-1.6)
    assert regular_photon_amplitude(opposite_contact, 0).real < 0


def test_complex_photon_amplitude_pins(source: PseudoScalarSource) -> None:
    card = replace(
        source,
        g_f={"e": 0.008, "mu": -0.025},
        c_f={"e": 0.2, "mu": -0.3},
        c_g=0,
        c_gamma=0.37,
    )
    q = np.array([[0, 30, 250]])
    # 80-digit evaluation of Bauer's analytic triangles with the shared
    # Hazma masses and alpha. 2e-14 covers double-precision evaluation.
    expected = np.array(
        [
            [
                -3.581020586996505e-5,
                1.1581159403098548e-6 - 5.399764487987054e-7j,
                8.635919844540437e-7 + 7.329837126818451e-7j,
            ]
        ]
    )
    result = regular_photon_amplitude(card, q)
    np.testing.assert_allclose(result, expected, rtol=2e-14)
    for i, energy in enumerate(q[0]):
        assert result[0, i] == regular_photon_amplitude(card, energy)


def test_heavy_exact_form_factor_and_local_limit(source: PseudoScalarSource) -> None:
    card = replace(source, c_f={"c": 0.7}, g_f={"c": 0.003})
    mass = standard_model_masses["c"]
    assert mass == _LOOP_PINS["charm_mass_mev"]
    for q in (0, 500, 1000, 2 * mass * (1 - 1e-8)):
        expected = float(_LOOP_PINS["charm_coefficient"][str(q)])
        np.testing.assert_allclose(
            heavy_gluon_coefficient(card, q), expected, rtol=2e-12
        )
    assert (
        heavy_gluon_coefficient(card, 0) == source.c_g - 0.003 * source.scale_mev / mass
    )
    derivative = replace(card, g_f={})
    assert heavy_gluon_coefficient(derivative, 0) == source.c_g
    assert heavy_gluon_coefficient(derivative, 1000) < source.c_g
    assert isinstance(heavy_gluon_coefficient(card, 100), float)


def test_active_heavy_threshold_guard(source: PseudoScalarSource) -> None:
    card = replace(source, g_f={}, c_f={"b": 1})
    threshold = 2 * standard_model_masses["b"]
    # Charm does not constrain a bottom-only source.
    assert np.isfinite(heavy_gluon_coefficient(card, threshold - 1))
    for fn in (heavy_gluon_coefficient, match_chiral_source, regular_photon_amplitude):
        with pytest.raises(ValueError, match="Heavy b"):
            fn(card, threshold)
    raw_gluon = replace(card, c_f={})
    assert heavy_gluon_coefficient(raw_gluon, 1e9) == raw_gluon.c_g


def test_qa_redefinition_and_invariants(source: PseudoScalarSource) -> None:
    first = replace(source, qa=(0.8, 0.3, -0.1))
    second = replace(source, qa=(-0.2, 0.4, 0.8))
    a = match_chiral_source(first, 400, canonical=False)
    b = match_chiral_source(second, 400, canonical=False)
    masses = np.array([standard_model_masses[q] for q in ("u", "d", "s")])
    delta = (
        a.gluon_coefficient * (np.array(second.qa) - first.qa) / (2 * source.scale_mev)
    )
    np.testing.assert_allclose(np.array(b.axial) - a.axial, delta, rtol=2e-14)
    np.testing.assert_allclose(
        np.array(b.density) - a.density, -2 * masses * delta, rtol=2e-14
    )
    np.testing.assert_allclose(
        b.photon_contact - a.photon_contact,
        -12 * delta @ np.array([4, 1, 1]) / 9,
        rtol=2e-14,
    )
    for attr in ("density_invariant", "axial_singlet", "anomaly_invariant"):
        np.testing.assert_allclose(
            getattr(a, attr), getattr(b, attr), rtol=3e-14, atol=1e-20
        )
    assert (
        match_chiral_source(first, 400).axial == match_chiral_source(second, 400).axial
    )
    assert first.fingerprint != second.fingerprint


def test_representatives_preserve_signed_singlet_invariants(
    source: PseudoScalarSource,
) -> None:
    mass = np.array([standard_model_masses[q] for q in ("u", "d", "s")])
    first = match_chiral_source(source, 1000)
    second = match_chiral_source(
        replace(source, representative="inverse-mass-singlet"), 1000
    )
    assert first.density[0] == first.density[1] == first.density[2]
    np.testing.assert_allclose(
        mass * second.axial, np.full(3, mass[0] * second.axial[0]), rtol=2e-16
    )
    for attr in ("density_invariant", "axial_singlet", "anomaly_invariant"):
        np.testing.assert_allclose(
            getattr(first, attr), getattr(second, attr), rtol=5e-14, atol=1e-20
        )
    expected = (
        source.c_gamma
        + (8 * source.c_f["u"] + 2 * source.c_f["d"] + 2 * source.c_f["s"]) / 3
    ) / source.scale_mev
    np.testing.assert_allclose(first.anomaly_invariant, expected, rtol=3e-14)
    assert first.photon_contact != second.photon_contact
    assert first.density_singlet != second.density_singlet


def test_pure_light_derivative_regular_contact(source: PseudoScalarSource) -> None:
    card = replace(
        source, g_f={}, c_f={"u": 0.6, "d": -0.1, "s": 0.2}, c_g=0, c_gamma=0
    )
    matched = match_chiral_source(card, 300)
    assert matched.density == (0, 0, 0)
    assert matched.photon_contact == 0
    assert regular_photon_amplitude(card, 300) == 0
    # The invariant carries the signed contact even though the derivative
    # representative assigns it to the light-current sector.
    np.testing.assert_allclose(
        matched.anomaly_invariant, 5 / (3 * source.scale_mev), rtol=3e-16
    )
    alternate = replace(card, representative="inverse-mass-singlet")
    assert regular_photon_amplitude(alternate, 300) != regular_photon_amplitude(
        card, 300
    )


@pytest.mark.parametrize("bad", [-1, np.nan, np.inf, True, 1j])
def test_invalid_energy(source: PseudoScalarSource, bad: float | complex) -> None:
    for fn in (heavy_gluon_coefficient, match_chiral_source, regular_photon_amplitude):
        with pytest.raises(ValueError):
            fn(source, bad)
    with pytest.raises(ValueError):
        fermion_loop(bad, 1)


@pytest.mark.parametrize("bad", [0, -1, np.nan, np.inf, True, 1j])
def test_invalid_loop_mass(bad: float | complex) -> None:
    with pytest.raises(ValueError):
        fermion_loop(1, bad)


def test_shape_and_basis_errors(source: PseudoScalarSource) -> None:
    with pytest.raises(ValueError, match="scalar"):
        match_chiral_source(source, [1, 2])
    with pytest.raises(ValueError, match="basis"):
        fermion_loop(1, 2, basis="other")

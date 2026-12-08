"""Model-produced pairs, guarded cascades, and their deposition benchmark."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from hazma import parameters
from hazma.axial_vector_mediator import (
    AxialVectorMediator,
    LeptonCouplings,
    UVModelCard,
)
from hazma.cmb import p_ann_planck_temp_pol_lensing_bao, vx_cmb
from hazma.form_factors.axial import AxialCurrent
from hazma.hazma_errors import UnsupportedDomainError
from hazma.relic_density._thermal_functions import thermal_cross_section

TRANSVERSE = np.diag([0.5, 0.0, 0.5])


def model(**kwargs: float) -> AxialVectorMediator:
    inputs = dict(mx=100.0, mv=75.0, gvxx=0.0, gaxx=0.00760666)
    inputs.update(kwargs)
    return AxialVectorMediator(
        **inputs,
        quarks=AxialCurrent(
            0.0, 0.0, 0.0, qcd_scheme="MSbar", scale_mev=2000.0, provenance="test"
        ),
        leptons=LeptonCouplings(
            gvee=1e-4,
            gaee=0.0,
            gvmumu=0.0,
            gamumu=0.0,
            gvtautau=0.0,
            gatautau=0.0,
            gnue=0.0,
            gnumu=0.0,
            gnutau=0.0,
        ),
        gacc=0.0,
        theory="chpt",
    )


def secluded() -> AxialVectorMediator:
    # Companion 3d9c6c7 version6/axial_secluded/cmb_results.json inputs.
    return UVModelCard.secluded_lmu_ltau(
        mediator_mass=75.0,
        visible_coupling=0.00760666 / 256,
        dark_axial=0.00760666,
        qcd_scheme="MSbar",
        scale_mev=2000.0,
    ).build_model(100.0, theory="chpt")


def test_exact_rates_shapes_thresholds_and_width_independence() -> None:
    m = model(gvxx=0.3, gaxx=-0.7)
    q = np.array([[0.0, 199.0], [200.0, 280.0]])
    # Pinned independent Dirac traces, with 2e-9 quadrature tolerance.
    expected = np.array([[0.0, 0.0], [6.806761655392896e-7, 5.489108130049317e-6]])
    assert_allclose(
        m.annihilation_sigma_v_funcs()["v v"](q), expected, rtol=2e-9, atol=0.0
    )
    assert m.annihilation_sigma_v(200.0)["v v"] == pytest.approx(
        expected[1, 0], rel=2e-9
    )
    assert np.isinf(m.annihilation_cross_sections(200.0)["v v"])
    assert m.annihilation_thresholds()["v v"] == 2.0 * m.mv
    assert "v v" not in m.partial_widths()
    m = model(gvxx=0.3, gaxx=-0.7, width=12.0)
    assert_allclose(
        m.annihilation_sigma_v_funcs()["v v"](q), expected, rtol=2e-9, atol=0.0
    )
    assert np.all(m.domain_flags(q)["v v"][0].supported)


@pytest.mark.parametrize("mass", [100.0, 110.0])
def test_no_density_for_closed_threshold_but_exact_rate_opens(mass: float) -> None:
    m = model(mv=mass)
    assert m.annihilation_sigma_v(200.0)["v v"] == 0.0
    with pytest.raises(UnsupportedDomainError, match="undefined"):
        m.mediator_pair_density()
    assert m.annihilation_sigma_v(2.0 * mass + 1e-6)["v v"] > 0.0
    with pytest.raises(UnsupportedDomainError, match="undefined"):
        m.mediator_pair_yields(30.0, mass + 1.0, product="photon")


def test_density_guard_does_not_zero_finite_energy_rates() -> None:
    m = model()
    assert np.array_equal(m.mediator_pair_density(), TRANSVERSE)
    for q in [200.1, 280.0]:
        assert m.annihilation_sigma_v(q)["v v"] > 0.0
        with pytest.raises(UnsupportedDomainError, match="approximation"):
            m.mediator_pair_density(q)
        with pytest.raises(UnsupportedDomainError, match="approximation"):
            m.total_positron_spectrum(30.0, q)
        # Explicit conditional densities retain their wider kinematic use.
        assert (
            m.mediator_pair_yields(
                30.0, q / 2.0, product="positron", density=TRANSVERSE
            )
            > 0.0
        )
    tiny = model(mv=1e-4)
    assert np.array_equal(tiny.mediator_pair_density(), TRANSVERSE)
    assert np.isfinite(tiny.annihilation_sigma_v(200.0)["v v"])
    with pytest.raises(UnsupportedDomainError, match="approximation"):
        tiny.mediator_pair_density(np.nextafter(200.0, np.inf))
    zero = model(gaxx=0.0)
    with pytest.raises(UnsupportedDomainError, match="undefined"):
        zero.mediator_pair_density()
    assert zero.annihilation_sigma_v(280.0)["v v"] == 0.0


@pytest.mark.parametrize(
    "product", ["photon", "positron", "electron_positron", "neutrino"]
)
def test_production_cascades_preserve_conditional_yields_and_counts(
    product: str,
) -> None:
    m = model(gvxx=0.003, gaxx=-0.007)
    energies = np.array([[20.0, 40.0], [60.0, 80.0]])
    density = m.mediator_pair_density()
    default = m.mediator_pair_yields(energies, 100.0, product=product)
    explicit = m.mediator_pair_yields(energies, 100.0, product=product, density=density)
    assert np.array_equal(default, explicit)
    assert np.array_equal(
        m.rest_frame_yields(energies, 200.0, product=product)["v v"], default
    )
    edges = np.array([1.0, 30.0, 60.0, 100.0])
    counts = m.mediator_pair_counts(edges, 100.0, product=product)
    assert np.array_equal(
        counts, m.rest_frame_counts(edges, 200.0, product=product)["v v"]
    )
    assert "v v" not in m.rest_frame_lines(200.0, product=product)
    if product == "positron":
        # One e+ from each mediator; no squared decay branching fraction.
        assert counts.sum() == pytest.approx(2.0, rel=1e-12)
        weight = m.annihilation_branching_fractions(200.0)["v v"]
        assert_allclose(
            m.positron_spectra(energies, 200.0)["v v"], weight * default, rtol=1e-14
        )


def test_pair_continuum_and_resolved_radiation_are_separate() -> None:
    m = model()
    assert m.mediator_pair_yields(30.0, 100.0, product="photon") == 0.0
    assert m.total_spectrum(30.0, 200.0) > 0.0
    assert m.rest_frame_resolved_photons(30.0, 200.0, cut=1.0)["v v"] > 0.0


def test_secluded_public_cmb_benchmark() -> None:
    m = secluded()
    rate = m.annihilation_sigma_v(200.0)["v v"]
    # Source hbar*c convention, retaining the source's full benchmark digits.
    conversion = (0.1973269804e-10) ** 2 * 2.99792458e10
    physical_rate = rate * conversion
    assert physical_rate == pytest.approx(4.355230826002354e-26, rel=2e-13)
    widths = m.partial_widths()
    pair_efficiency = m.mediator_pair_f_eff()
    conditional = pair_efficiency / (widths["e e"] / widths["total"])
    # Task 9's linear-in-energy tables, not source log-energy interpolation.
    assert conditional == pytest.approx(0.9544662, abs=5e-8)
    p_ann = pair_efficiency * physical_rate / (2.0 * m.mx)
    ratio = p_ann / p_ann_planck_temp_pol_lensing_bao
    # On-shell contribution only. The research total additionally includes
    # a conservative bound on off-shell VVee, absent from this prediction.
    assert ratio == pytest.approx(0.012877923620442, rel=2e-8)
    # The dedicated budget is deliberately no-prompt. The normal adapter
    # additionally includes boosted real radiation (independently tested).
    assert m.f_eff() > pair_efficiency
    q = 2.0 * m.mx * (1.0 + 0.5 * vx_cmb(m.mx, 1e-4) ** 2)
    assert m.annihilation_sigma_v(q)["pi0 g"] > 0.0


def test_pair_thermal_average_reaches_the_cold_rate() -> None:
    m = model()
    cold = m.annihilation_sigma_v(200.0)["total"]
    # Leading velocity correction is O(1/x); 2e-3 covers x=1e5.
    assert thermal_cross_section(1e5, m) == pytest.approx(cold, rel=2e-3)


def test_direct_pi0_gamma_continuum_lines_and_declared_omissions() -> None:
    m = model(mv=150.0, gvxx=0.3, gaxx=0.0, gvuu=1e-3)
    q, mass = 200.0, parameters.neutral_pion_mass
    low, high = mass**2 / (2.0 * q), q / 2.0
    photons = 2.0 * 0.98823  # Same pinned pi0 -> gamma gamma branching as 3pi0.
    midpoint = (low + high) / 2.0
    # A spin-zero pion gives a uniform box. Roundoff-only tolerances.
    actual = m.rest_frame_yields(
        [low / 2.0, midpoint, high * 2.0], q, product="photon"
    )["pi0 g"]
    assert_allclose(actual, [0.0, photons / (high - low), 0.0], rtol=2e-14, atol=0.0)
    line = m.rest_frame_lines(q, product="photon")["pi0 g"]
    assert line["multiplicity"] == 1.0
    assert line["energy"] == pytest.approx((q * q - mass * mass) / (2 * q), rel=2e-15)
    count = m.rest_frame_counts(np.array([1e-4, q]), q, product="photon")["pi0 g"]
    assert count[0] == pytest.approx(1.0 + photons, rel=2e-14)
    for product in ("positron", "electron_positron", "neutrino"):
        assert not np.any(m.rest_frame_yields([midpoint], q, product=product)["pi0 g"])
    assert not np.any(m.rest_frame_resolved_photons([midpoint], q, cut=1.0)["pi0 g"])
    assert "pi0 g" not in m.rest_frame_yields([midpoint], mass, product="photon")
    # A boosted pi0 gamma mediator decay needs a separate polarized analyzer.
    m.mv = 150.0
    with pytest.raises(UnsupportedDomainError, match="pi0 g"):
        m.mediator_decay_yields([midpoint], 200.0, product="photon", density=TRANSVERSE)


@pytest.mark.parametrize(
    ("mass", "boundary"), [(75.0, 200.00079102031782), (99.0, 200.00004975001855)]
)
def test_density_guard_last_accepted_energy_and_next_float(
    mass: float, boundary: float
) -> None:
    # Independent Dirac-trace pins at these guard-edge energies are in
    # axial_pairs.csv: errors 1.82928e-4 and 5.30981e-5 for the r and
    # sqrt(1-r) branches respectively. These are the last accepted floats.
    m = model(mv=mass)
    assert np.array_equal(m.mediator_pair_density(boundary), TRANSVERSE)
    rejected = np.nextafter(boundary, np.inf)
    with pytest.raises(UnsupportedDomainError, match="approximation"):
        m.mediator_pair_density(rejected)
    assert m.annihilation_sigma_v_funcs()["v v"](rejected) > 0.0


def test_pure_vector_rate_continuity_at_tiny_mediator_mass() -> None:
    m = model(mv=1e-4, gvxx=0.007, gaxx=0.0)
    q = np.array([200.0, np.nextafter(200.0, np.inf), 200.00000001])
    rates = m.annihilation_sigma_v_funcs()["v v"](q)
    # The first nonzero beta^2 is machine scale; the third is 1e-10.
    assert_allclose(rates, rates[0], rtol=2e-10, atol=0.0)

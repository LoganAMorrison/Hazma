"""Independent angular folds for prompt photons from mediator pairs."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad
from test_mediator_pairs import model, secluded

from hazma import parameters
from hazma.cmb import f_eff_g
from hazma.gamma_ray_parameters import comptel_diffuse
from hazma.hazma_errors import UnsupportedDomainError
from hazma.spectra.altarelli_parisi import dnde_photon_ap_fermion

if TYPE_CHECKING:
    from hazma.axial_vector_mediator import AxialVectorMediator


def angular_oracle(
    energy: float, m: AxialVectorMediator, mass: float, cut: float
) -> float:
    """One mediator's AP photon density, folded over its emission angle."""
    gamma = m.mx / m.mv
    beta = np.sqrt(1.0 - 1.0 / gamma**2)
    endpoint = (m.mv**2 - 4 * mass**2) / (2 * m.mv)
    low = max(-1.0, (energy / (gamma * endpoint) - 1) / beta)
    high = min(1.0, (energy / (gamma * cut) - 1) / beta)
    if low >= high:
        return 0.0
    r = 4 * mass**2 / m.mv**2

    def integrand(cosine: float) -> float:
        doppler = gamma * (1 + beta * cosine)
        pdf = 3 * ((1 + r) + (1 - r) * cosine**2) / (4 * (2 + r))
        # The independent Python AP function is per radiating lepton.
        rest = 2 * dnde_photon_ap_fermion(energy / doppler, m.mv**2, mass)
        return pdf * rest / doppler

    return quad(integrand, low, high, epsabs=0.0, epsrel=1e-10)[0]


@pytest.mark.parametrize("muons", [False, True])
def test_pair_prompt_photons_match_independent_angle_integral(muons: bool) -> None:
    m = model(mx=400.0, mv=300.0) if muons else model()
    state, mass = (
        ("mu mu", parameters.muon_mass) if muons else ("e e", parameters.electron_mass)
    )
    if muons:
        m.leptons = replace(m.leptons, gvee=0.0, gvmumu=1e-4)
    energies = np.array([0.05, 1.0, 10.0, 30.0])
    expected = np.array([2 * angular_oracle(e, m, mass, 1e-4) for e in energies])
    continuum = m.rest_frame_yields(energies, 2 * m.mx, product="photon")["v v"]
    actual = m.spectrum_funcs()["v v"](e_gams=energies, e_cm=2 * m.mx)
    # Cosine quadrature versus the Rust log-rest-energy integration.
    assert_allclose(actual - continuum, expected, rtol=3e-8, atol=0.0)
    assert m.partial_widths()[state] > 0.0
    # A scalar request must not use the lab photon energy as the rest cut.
    assert_allclose(m.spectrum_funcs()["v v"](30.0, 2 * m.mx), actual[-1], rtol=1e-12)


def test_pair_radiation_uses_two_linear_decay_branching_factors() -> None:
    m = model()
    only_electrons = m.spectrum_funcs()["v v"](30.0, 200.0)
    m.leptons = replace(m.leptons, gnumu=2e-4)
    widths = m.partial_widths()
    branching = widths["e e"] / widths["total"]
    actual = m.spectrum_funcs()["v v"](30.0, 200.0)
    assert_allclose(actual, branching * only_electrons, rtol=1e-13)
    assert_allclose(
        actual,
        2 * branching * angular_oracle(30.0, m, parameters.electron_mass, 1.0),
        rtol=3e-8,
    )
    # Positrons retain their Born cascade normalization, with no radiation
    # recoil or virtual correction silently applied to their spectrum.
    positrons = m.mediator_pair_counts(
        np.array([parameters.electron_mass, 100.0]), 100.0, product="positron"
    )
    assert positrons.sum() == pytest.approx(2 * branching, rel=1e-12)


def test_explicit_cut_is_in_mediator_rest_frame_and_counts_preserve_number() -> None:
    m = model()
    energy, cut = 15.0, 20.0
    actual = m.rest_frame_resolved_photons(energy, 200.0, cut=cut)["v v"]
    assert actual > 0.0  # A backward boost permits lab energy below rest cut.
    assert actual == pytest.approx(
        2 * angular_oracle(energy, m, parameters.electron_mass, cut), rel=3e-8
    )
    cut = 1.0
    endpoint = (m.mv**2 - 4 * parameters.electron_mass**2) / (2 * m.mv)
    expected = (
        4
        * quad(
            lambda w: dnde_photon_ap_fermion(w, m.mv**2, parameters.electron_mass),
            cut,
            endpoint,
            epsabs=0,
            epsrel=1e-10,
        )[0]
    )
    counts = m.rest_frame_resolved_photon_counts(
        np.array([0.1, 200.0]), 200.0, cut=cut
    )["v v"]
    assert counts[0] == pytest.approx(expected, rel=3e-8)


def test_public_limit_sees_pair_radiation_and_nonradiating_decays_stay_zero() -> None:
    m = model()
    assert np.all(m.total_spectrum(np.array([1.0, 10.0, 30.0]), 200.0) > 0.0)
    assert 0.0 < m.binned_limit(comptel_diffuse) < np.inf
    m.leptons = replace(m.leptons, gvee=0.0, gnumu=1e-4)
    assert np.all(m.total_spectrum(np.array([1.0, 10.0, 30.0]), 200.0) == 0.0)
    assert m.rest_frame_resolved_photons(10.0, 200.0, cut=1.0)["v v"] == 0.0
    unknown = model(mx=400.0, mv=300.0, gvuu=1e-3)
    with pytest.raises(UnsupportedDomainError, match="pi pi"):
        unknown.total_spectrum(10.0, 800.0)


def photon_deposition_oracle(m: AxialVectorMediator) -> float:
    """Tensor-product angular/log-energy fold independent of the Rust boost."""
    c, wc = np.polynomial.legendre.leggauss(128)
    nodes, weights = np.polynomial.legendre.leggauss(1024)
    gamma = m.mx / m.mv
    beta = np.sqrt(1 - 1 / gamma**2)
    mass = parameters.electron_mass
    endpoint = (m.mv**2 - 4 * mass**2) / (2 * m.mv)
    log_low = np.log(f_eff_g.x[0] / (gamma * (1 + beta)))
    log_high = np.log(endpoint)
    omega = np.exp(log_low + (nodes + 1) * (log_high - log_low) / 2)
    lab = omega[:, None] * gamma * (1 + beta * c)
    efficiency = np.where(
        lab >= f_eff_g.x[0], np.interp(lab, f_eff_g.x, f_eff_g.y), 0.0
    )
    r = 4 * mass**2 / m.mv**2
    pdf = 3 * ((1 + r) + (1 - r) * c * c) / (4 * (2 + r))
    deposited = (lab * efficiency) @ (wc * pdf)
    rest = 2 * dnde_photon_ap_fermion(omega, m.mv**2, mass)
    one_decay = np.dot(weights, omega * rest * deposited) * (log_high - log_low) / 2
    widths = m.partial_widths()
    return 2 * (widths["e e"] / widths["total"]) * one_decay / (2 * m.mx)


def test_generic_cmb_includes_prompt_photons_but_dedicated_budget_does_not() -> None:
    m = secluded()
    expected = photon_deposition_oracle(m)
    # The generic adapter uses epsrel=1e-3; tensor quadrature is independent
    # of its adaptive lab-energy integral and the production log-energy fold.
    assert m.f_eff_g() == pytest.approx(expected, rel=2e-3)
    assert expected > 0.0
    assert m.f_eff() == pytest.approx(m.mediator_pair_f_eff() + expected, rel=2e-3)
    assert m.f_eff_ep() == pytest.approx(1.892351589220954e-5, rel=1e-12)
    assert m.mediator_pair_f_eff() == pytest.approx(1.89240741681838e-5, rel=1e-12)

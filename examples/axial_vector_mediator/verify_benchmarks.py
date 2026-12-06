"""Verify packaged benchmarks without importing a companion research repository.

Run from the repository root with ``python
examples/axial_vector_mediator/verify_benchmarks.py``. All calculated widths
below are in GeV; the public model returns MeV. Corrections describe this
comparison only and never change the model's parameters or decay physics.
"""

from __future__ import annotations

import json
from importlib.resources import files
from math import exp, log, pi, sqrt

from scipy.integrate import quad

from hazma import parameters
from hazma.axial_vector_mediator import (
    AxialVectorMediator,
    LeptonCouplings,
    UVModelCard,
)
from hazma.cmb import p_ann_planck_temp_pol_lensing_bao
from hazma.form_factors.axial import AxialCurrent


def load_card(name: str) -> dict:
    """Read a packaged JSON benchmark by its filename stem."""
    return json.loads(
        files("hazma.axial_vector_mediator")
        .joinpath("benchmarks", name + ".json")
        .read_text(encoding="utf-8")
    )


def make_model(card: dict) -> AxialVectorMediator:
    """Construct the explicit current card, without a total-width override."""
    arguments = card["model"].copy()
    arguments["quarks"] = AxialCurrent(**arguments["quarks"])
    arguments["leptons"] = LeptonCouplings(**arguments["leptons"])
    return AxialVectorMediator(**arguments)


def resonance_budget(card: dict) -> dict:
    r"""Calculate raw widths and the separately labeled corrected comparison.

    Only the packaged hypercharge-resonance currents and positive pion/electron
    phase space are supported.

    With h²=64π Γ(π⁰→gammagamma)/mπ³ and e²=4πalpha, the hypercharge anomaly
    coupling is (3 gau/e)h. Two-body phase space gives
    Γπgamma=h²(3 gau)² M³(1-mπ²/M²)³ |F_Y(M²)|²/(96π e²).
    The combined PrimEx normalization and dispersive polynomial are cited in the
    card; its rho/omega flavor separation is an explicit model assumption.

    The pointlike conversion adapts the omega Dalitz kinematics in NA60,
    arXiv:0902.2547,
    Eq. (3). Its virtual-photon mass squared runs from 4me² to (M-mπ)²
    in GeV²; the dimensionless integral multiplies Γπgamma alpha/(3π), with no
    pseudoscalar-Dalitz factor of two. A logarithmic variable removes 1/t.
    """
    if card.get("id") != "hypercharge-resonance":
        raise ValueError(
            "The correction recipe requires the hypercharge-resonance card."
        )
    c = card["corrections"]
    if card["model"]["mv"] / 1000.0 <= c["pion_mass_GeV"] + 2 * c["electron_mass_GeV"]:
        raise ValueError(
            "The correction recipe requires positive pion/electron phase space."
        )
    expected = load_card("hypercharge-resonance")["model"]
    if any(
        card["model"][key] != value for key, value in expected.items() if key != "mv"
    ):
        raise ValueError(
            "The correction recipe requires the benchmark hypercharge currents."
        )
    model = make_model(card)
    raw = {name: width / 1000.0 for name, width in model.partial_widths().items()}
    c = card["corrections"]
    alpha, mp, me = c["alpha"], c["pion_mass_GeV"], c["electron_mass_GeV"]
    mass = model.mv / 1000.0
    s = mass**2
    if s > c["domain_s_GeV2_max"] * (1.0 + 1e-14):
        raise ValueError("Matched transition form factor requires s <= 0.04 GeV²")
    form = (
        1.0
        + c["tff_slope"] * s / mp**2
        + c["tff_curvature"] * (s / mp**2) ** 2
        + (
            1 / (1 - s / c["omega_mass_GeV"] ** 2)
            - 1 / (1 - s / c["rho_mass_GeV"] ** 2)
        )
        / 6
    )
    h2 = 64 * pi * c["pion_gamma_gamma_eV"] * 1e-9 / mp**3
    matched = (
        h2
        * (3 * card["model"]["quarks"]["gau"]) ** 2
        / (4 * pi * alpha)
        * mass**3
        / (96 * pi)
        * (1 - mp**2 / s) ** 3
        * form**2
    )

    # t=4me² exp(u) avoids the nearly singular low-t endpoint.
    def integrand(u: float) -> float:
        t = 4 * me**2 * exp(u)
        lam = (s - mp**2 - t) ** 2 - 4 * mp**2 * t
        return (
            sqrt(max(0.0, 1 - 4 * me**2 / t))
            * (1 + 2 * me**2 / t)
            * (max(0.0, lam) / (s - mp**2) ** 2) ** 1.5
        )

    integral = quad(
        integrand,
        0.0,
        log((mass - mp) ** 2 / (4 * me**2)),
        epsabs=1e-11,
        epsrel=1e-12,
    )[0]
    corrected = {key: value for key, value in raw.items() if key != "total"}
    corrected["e e"] *= 1 + 3 * alpha / (4 * pi)
    corrected["pi0 g"] = matched
    corrected["pi0 e e"] = matched * alpha / (3 * pi) * integral
    total = sum(corrected.values())
    invisible = sum(raw[key] for key in ("x x", "ve ve", "vm vm", "vt vt"))
    return dict(
        raw_model_GeV=raw,
        raw_model_BR_inv=invisible / raw["total"],
        corrected_components_GeV=corrected,
        corrected_total_GeV=total,
        corrected_BR_inv=invisible / total,
        dalitz_integral=integral,
        model_constants=dict(
            alpha=parameters.alpha_em, electron_mass_MeV=parameters.electron_mass
        ),
    )


def secluded_report() -> dict:
    """Calculate the UV-matched on-shell pair benchmark with the public API.

    Returns
    -------
    dict
        Pair sigma v in cm³/s, dedicated no-prompt p_ann in cm³/s/GeV,
        its ratio to the stated
        Planck bound, loop mixing, electron branching and conditional f_eff.
        The symmetric-Dirac population factor is applied exactly once.
        The generic efficiency includes supported prompt decay photons; the
        dedicated pair efficiency excludes them. Off-shell VVee and
        scalar-completion exchange are not included.
    """
    card = load_card("secluded-lmu-ltau")
    inputs = card["model"]
    uv = UVModelCard.secluded_lmu_ltau(
        mediator_mass=inputs["mv"],
        visible_coupling=inputs["gaxx"]
        * card["uv_matching"]["visible_coupling_over_dark_axial"],
        dark_axial=inputs["gaxx"],
        qcd_scheme="MSbar",
        scale_mev=2000.0,
    )
    model = uv.build_model(inputs["mx"], theory=inputs["theory"])
    # hbar*c in MeV cm; the public rate is in MeV^-2.
    physical_rate = (
        model.annihilation_sigma_v(2 * model.mx)["v v"]
        * (0.1973269804e-10) ** 2
        * 2.99792458e10
    )
    widths = model.partial_widths()
    branching = widths["e e"] / widths["total"]
    efficiency = model.mediator_pair_f_eff()
    p_ann_mev = physical_rate * efficiency / (2 * model.mx)
    return dict(
        sigma_v_cm3_per_s=physical_rate,
        dedicated_no_prompt_p_ann_cm3_per_s_per_GeV=1000 * p_ann_mev,
        dedicated_no_prompt_planck_ratio=p_ann_mev / p_ann_planck_temp_pol_lensing_bao,
        conditional_f_eff=efficiency / branching,
        dedicated_pair_f_eff=efficiency,
        generic_f_eff=float(model.f_eff()),
        BR_ee=branching,
        epsilon=uv.photon_kinetic_mixing,
    )


if __name__ == "__main__":
    print(
        json.dumps(
            dict(
                resonance=resonance_budget(load_card("hypercharge-resonance")),
                secluded=secluded_report(),
            ),
            indent=2,
        )
    )

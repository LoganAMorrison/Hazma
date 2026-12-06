"""Scientific checks of the packaged cards and standalone correction recipe."""

from __future__ import annotations

import doctest
import runpy
from pathlib import Path

import numpy as np
import pytest

from hazma import parameters
from hazma.axial_vector_mediator import UVModelCard

VERIFIER = runpy.run_path(
    str(
        Path(__file__).resolve().parents[2]
        / "examples/axial_vector_mediator/verify_benchmarks.py"
    )
)
load_card = VERIFIER["load_card"]
make_model = VERIFIER["make_model"]


def test_resonance_tree_widths_and_independent_correction_pins() -> None:
    card = load_card("hypercharge-resonance")
    model = make_model(card)
    budget = VERIFIER["resonance_budget"](card)
    raw = budget["raw_model_GeV"]
    mass, mx, me = model.mv / 1000, model.mx / 1000, parameters.electron_mass / 1000
    ga = card["model"]["quarks"]["gau"]
    # Analytic spin-one two-fermion phase space, independently of the core.
    chi = model.gaxx**2 * mass * (1 - 4 * mx**2 / mass**2) ** 1.5 / (12 * np.pi)
    r = me**2 / mass**2
    ee = (
        mass * np.sqrt(1 - 4 * r) * ga**2 * (9 * (1 + 2 * r) + 1 - 4 * r) / (12 * np.pi)
    )
    nu = 3 * (2 * ga) ** 2 * mass / (24 * np.pi)
    # Threshold subtraction in the dark width limits the relative precision.
    assert raw["x x"] == pytest.approx(chi, rel=2e-11)
    assert raw["e e"] == pytest.approx(ee, rel=1e-12)
    assert sum(raw[key] for key in ("ve ve", "vm vm", "vt vt")) == pytest.approx(
        nu, rel=1e-12
    )
    corrected = budget["corrected_components_GeV"]
    # Independently pinned empirical equation and two-quadrature Dalitz receipt.
    assert corrected["pi0 g"] == pytest.approx(2.77570894652541e-22, rel=1e-12)
    assert budget["dalitz_integral"] == pytest.approx(6.723254628555747, rel=1e-12)
    assert corrected["pi0 e e"] == pytest.approx(1.4449329237461258e-24, rel=1e-12)
    # Canonical card is rounded to seven significant figures.
    assert corrected["pi0 e e"] == pytest.approx(
        card["references"]["dalitz_GeV"], rel=1e-7
    )
    assert corrected["e e"] / raw["e e"] == pytest.approx(1.0017421145993288, rel=1e-14)
    # Canonical total is rounded; allow its last quoted digit plus threshold error.
    assert budget["corrected_total_GeV"] == pytest.approx(
        card["references"]["corrected_total_GeV"], rel=1e-10
    )
    assert budget["corrected_BR_inv"] == pytest.approx(
        card["references"]["corrected_BR_inv"], abs=5e-11
    )
    assert budget["raw_model_BR_inv"] > budget["corrected_BR_inv"]
    assert "pi0 e e" not in model.partial_widths()


@pytest.mark.parametrize(
    "name", ["three-pion-600-450", "three-pion-900-500", "secluded-lmu-ltau"]
)
def test_hazma_regression_conditional_pair_efficiencies(name: str) -> None:
    card = load_card(name)
    model = make_model(card)
    result = model.mediator_pair_f_eff(density=np.diag(card["density_diagonal"]))
    if name == "secluded-lmu-ltau":
        widths = model.partial_widths()
        branching = widths["e e"] / widths["total"]
        assert branching == pytest.approx(
            card["archived_loop_inputs"]["BR_ee"], rel=1e-7
        )
        result /= branching
    # References are rounded to seven decimal places; quadrature is finer.
    assert result == pytest.approx(
        card["hazma_regressions"]["conditional_f_eff"], abs=5e-8
    )


@pytest.mark.parametrize("name", ["pi0-line", "eta-line"])
def test_hazma_regression_line_efficiencies(name: str) -> None:
    card = load_card(name)
    model = make_model(card)
    # Seven-decimal references use Hazma's linear-energy efficiency tables.
    assert model.f_eff() == pytest.approx(card["hazma_regressions"]["f_eff"], abs=5e-8)


def test_matched_width_rejects_a_form_factor_extrapolation() -> None:
    card = load_card("hypercharge-resonance")
    card["model"]["mv"] = 201.0
    with pytest.raises(ValueError, match=r"s <= 0\.04"):
        VERIFIER["resonance_budget"](card)


def test_runtime_support_matrix_is_reproducible() -> None:
    generator = runpy.run_path(
        str(
            Path(__file__).resolve().parents[2]
            / "projects/visible-axial-spectra/references/generate_support_matrix.py"
        )
    )
    assert generator["OUTPUT"].read_text(encoding="utf-8") == generator["render"]()


def test_uv_matched_secluded_references_and_hazma_regressions() -> None:
    result = VERIFIER["secluded_report"]()
    card = load_card("secluded-lmu-ltau")
    reference = card["hazma_regressions"]
    archived = card["archived_loop_inputs"]
    # Rounded canonical reference is independent of the implementation pins.
    assert result["sigma_v_cm3_per_s"] == pytest.approx(
        card["references"]["sigma_v_cm3_per_s"], rel=2e-6
    )
    # Exact t/u rate, independently checked by the spinor tests, roundoff only.
    assert result["sigma_v_cm3_per_s"] == pytest.approx(
        reference["sigma_v_cm3_per_s"], rel=2e-13
    )
    # Public-card constants differ from archived alpha and lepton masses.
    assert result["epsilon"] == pytest.approx(archived["epsilon"], rel=3e-5)
    assert result["BR_ee"] == pytest.approx(archived["BR_ee"], rel=7e-5)
    assert result["conditional_f_eff"] == pytest.approx(
        reference["conditional_f_eff"], abs=5e-8
    )
    assert result["dedicated_no_prompt_p_ann_cm3_per_s_per_GeV"] == pytest.approx(
        reference["dedicated_no_prompt_p_ann_cm3_per_s_per_GeV"], rel=2e-8
    )
    assert result["dedicated_no_prompt_planck_ratio"] == pytest.approx(
        reference["dedicated_no_prompt_planck_ratio"], rel=2e-8
    )
    # Generic CMB quadrature targets 1e-3 and includes prompt pair photons.
    assert result["generic_f_eff"] == pytest.approx(
        reference["generic_f_eff"], rel=2e-3
    )
    assert result["generic_f_eff"] > result["dedicated_pair_f_eff"]


def test_tutorial_doctests() -> None:
    tutorial = Path(__file__).resolve().parents[2] / "docs/source/axial_benchmarks.rst"
    result = doctest.testfile(str(tutorial), module_relative=False, encoding="utf-8")
    assert result.failed == 0
    assert result.attempted > 0


def test_hypercharge_card_matches_the_uv_constructor() -> None:
    card = load_card("hypercharge-resonance")
    uv = UVModelCard.hypercharge_aligned(
        gauge_coupling=6e-8,
        mediator_mass=200.0,
        dark_axial=3e-4,
        qcd_scheme="MSbar",
        scale_mev=2000.0,
    )
    explicit = make_model(card)
    matched = uv.build_model(explicit.mx, theory="chpt")
    assert uv.leptons == explicit.leptons
    assert uv.quarks.gau == explicit.quarks.gau
    assert uv.quarks.gad == explicit.quarks.gad
    assert uv.quarks.gas == explicit.quarks.gas
    assert uv.charm_axial == explicit.gacc
    assert uv.dark_axial == explicit.gaxx
    assert uv.dark_vector == explicit.gvxx
    np.testing.assert_allclose(
        uv.quark_vector,
        [explicit.gvuu, explicit.gvdd, explicit.gvss],
        rtol=1e-15,
        atol=0.0,
    )
    # Matching is algebraic; widths agree to floating-point roundoff.
    for channel, width in explicit.partial_widths().items():
        assert matched.partial_widths()[channel] == pytest.approx(
            width, rel=1e-13, abs=0.0
        )


@pytest.mark.parametrize("kind", ["wrong_id", "below_threshold", "wrong_current"])
def test_resonance_recipe_rejects_unsupported_cards(kind: str) -> None:
    card = load_card("hypercharge-resonance")
    if kind == "wrong_id":
        card["id"] = "other"
    elif kind == "below_threshold":
        card["model"]["mv"] = 100.0
    else:
        card["model"]["gvss"] = 0.0
    with pytest.raises(ValueError, match="recipe requires"):
        VERIFIER["resonance_budget"](card)

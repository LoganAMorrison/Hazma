"""Public domain declarations, source gates and their real computation paths."""

from __future__ import annotations

import warnings
from dataclasses import FrozenInstanceError, fields, replace

import numpy as np
import pytest

from hazma.axial_vector_mediator import (
    AxialVectorMediator,
    DomainDeclaration,
    LeptonCouplings,
    PerturbativityWarning,
    UnsupportedDomainError,
    domain_declarations,
)
from hazma.form_factors.axial import MIXING_GUARD, AxialCurrent


def current(u: float = 0.0, d: float = 0.0, s: float = 0.0) -> AxialCurrent:
    return AxialCurrent(
        u, d, s, qcd_scheme="MSbar", scale_mev=2000.0, provenance="domain test"
    )


ZERO_LEPTONS = LeptonCouplings(**{f.name: 0.0 for f in fields(LeptonCouplings)})


def model(**kwargs: object) -> AxialVectorMediator:
    arguments = dict(
        mx=0.1,
        mv=2000.0,
        gvxx=0.3,
        gaxx=0.2,
        quarks=current(),
        leptons=ZERO_LEPTONS,
        gacc=0.0,
        theory="chpt",
        width=1.0,
    )
    arguments.update(kwargs)
    return AxialVectorMediator(**arguments)


def source_model(d: DomainDeclaration) -> AxialVectorMediator:
    arguments = dict(theory=d.theory)
    if d.source == "vector_strange":
        arguments["gvss"] = 0.01
    elif d.source == "vector":
        arguments.update(gvuu=0.01, gvdd=-0.003, gvss=0.007)
    elif d.source in ("axial", "axial_transverse"):
        arguments["quarks"] = (
            current(1e-8, -1e-8)
            if "eta" not in d.channel
            else current(1e-8, 1e-8, -1e-8)
        )
    elif d.source == "triangle":
        arguments["gacc"] = 0.01
    elif d.source == "fermion":
        arguments["leptons"] = LeptonCouplings(
            **{f.name: 0.01 for f in fields(LeptonCouplings)}
        )
    return model(**arguments)


DECLARATIONS = [
    (theory, d) for theory in ("chpt", "rcht") for d in domain_declarations(theory)
]


@pytest.mark.parametrize("theory", ["chpt", "rcht"])
def test_declarations_are_complete_immutable_and_distinguish_yield_stages(
    theory: str,
) -> None:
    declarations = domain_declarations(theory)
    assert {d.channel for d in declarations} == set(
        model().list_annihilation_final_states()
    )
    assert len({(d.channel, d.source) for d in declarations}) == len(declarations)
    assert all(d.theory == theory for d in declarations)
    with pytest.raises(FrozenInstanceError):
        declarations[0].rate = False
    rows = {(d.channel, d.source): d for d in declarations}
    assert rows["k k", "vector"].indicative
    assert rows["k0 k0", "vector"].indicative
    assert rows["etap g", "vector"].qualitative
    assert rows["etap g", "vector"].quality == "order_of_magnitude"
    assert rows["eta pi pi", "vector"].qualitative
    assert rows["eta pi pi", "axial"].qualitative
    assert rows["eta pi0 pi0", "axial"].qualitative
    assert rows["pi0 g", "vector"].primary_lines
    assert rows["pi0 g", "vector"].continuum
    assert rows["pi0 g", "vector"].resolved_photons
    assert not rows["pi0 g", "vector"].cascade
    assert rows["g g", "triangle"].continuum
    assert rows["g g", "triangle"].primary_lines
    assert not rows["g g", "triangle"].transverse
    assert not rows["tau tau", "fermion"].continuum
    assert rows["v v", "dark"].rate
    assert rows["v v", "dark"].continuum
    assert not rows["v v", "dark"].transverse
    assert not rows["v v", "dark"].resolved_photons
    assert rows["pi0 pi0 pi0", "axial"].continuum
    assert not rows["pi0 pi0 pi0", "axial"].cascade
    assert rows["pi pi pi0", "axial"].continuum == (theory == "chpt")
    assert rows["pi pi pi0", "axial"].resolved_photons == (theory == "chpt")
    assert rows["pi pi pi0", "axial"].cascade == (theory == "chpt")


@pytest.mark.parametrize(
    ("theory", "d"),
    DECLARATIONS,
    ids=[f"{t}:{d.channel}:{d.source}" for t, d in DECLARATIONS],
)
def test_every_declaration_matches_threshold_and_cap_guards(
    theory: str, d: DomainDeclaration
) -> None:
    m = source_model(d)
    threshold = 2.0 * m.mv if d.source == "dark" else d.threshold_mev
    energies = np.array(
        [
            [max(0.0, np.nextafter(threshold, -np.inf)), threshold],
            [np.nextafter(threshold, np.inf), threshold + 0.01],
        ]
    )
    flag = next(
        f
        for f in m.domain_flags(energies)[d.channel]
        if f.declaration.source == d.source
    )
    assert flag.active
    expected_open = (energies > threshold) & (energies >= 2 * m.mx)
    np.testing.assert_array_equal(flag.open, expected_open)
    assert flag.supported.shape == energies.shape
    if d.rate:
        rate = m.annihilation_sigma_v_funcs()[d.channel]
        np.testing.assert_array_equal(rate(energies)[0], [0.0, 0.0])
        assert np.all(np.isfinite(rate(energies)))
    else:
        with pytest.raises(UnsupportedDomainError, match=d.channel):
            m.annihilation_sigma_v(threshold + 1.0)
    if d.ceiling_mev is None:
        assert np.all(flag.within_range)
        return
    cap = d.ceiling_mev
    q = np.array(
        [[np.nextafter(cap, -np.inf), cap], [np.nextafter(cap, np.inf), cap + 1]]
    )
    flag = next(
        f for f in m.domain_flags(q)[d.channel] if f.declaration.source == d.source
    )
    np.testing.assert_array_equal(flag.within_range, [[True, True], [False, False]])
    np.testing.assert_array_equal(flag.supported, [[True, True], [False, False]])
    assert np.all(np.isfinite(rate(q[0])))
    with pytest.raises(UnsupportedDomainError, match="declared only up to"):
        rate(q)


@pytest.mark.parametrize("theory", ["chpt", "rcht"])
def test_inactive_sources_are_exact_zeros_above_all_caps(theory: str) -> None:
    m = model(gvxx=0.0, gaxx=0.0, theory=theory)
    q = np.array([[0.0, 600.0], [1601.0, 10000.0]])
    for channel, flags in m.domain_flags(q).items():
        assert all(not f.active for f in flags)
        assert all(np.all(f.supported) for f in flags)
        if channel != "v v":
            np.testing.assert_array_equal(
                m.annihilation_sigma_v_funcs()[channel](q), np.zeros_like(q)
            )
    assert m.annihilation_thresholds() == {}


def test_mixing_guard_boundary_and_vector_dark_matter_bypass() -> None:
    m = model(
        mv=500.0, quarks=current(1e-3, -1e-3), leptons=replace(ZERO_LEPTONS, gvee=0.1)
    )
    q = 450.0
    epsilon = np.max(
        m._gamma_gamma.poles.mixing_expansion(q, m.quarks, mediator_mass=m.mv)
    )
    # Epsilon is quadratic in the source. Tune the largest eigenvalue to
    # the guard, then use a relative displacement large compared with ulp.
    coupling = 1e-3 * np.sqrt(MIXING_GUARD / epsilon)
    for factor, supported in [(1 - 1e-10, True), (1 + 1e-10, False)]:
        m.quarks = current(coupling * factor, -coupling * factor)
        flag = m.domain_flags(q)["e e"][0]
        assert flag.mixing_supported == supported
        if supported:
            assert m.annihilation_sigma_v_funcs()["e e"](q) > 0
        else:
            with pytest.raises(UnsupportedDomainError, match="MIXING_GUARD"):
                m.annihilation_sigma_v_funcs()["e e"](q)
    m.leptons = replace(m.leptons, gvtautau=0.1)
    assert not m.domain_flags(q)["tau tau"][0].mixing_supported
    assert m.domain_flags(q)["tau tau"][0].supported
    assert m.annihilation_sigma_v_funcs()["tau tau"](q) == 0.0
    m.gaxx = 0.0
    assert m.domain_flags(q)["e e"][0].mixing_supported
    assert m.annihilation_sigma_v_funcs()["e e"](q) > 0
    # Closed channels cannot be invalidated by mixing of an absent rate.
    assert m.annihilation_sigma_v_funcs()["tau tau"](q) == 0.0


def test_decay_invariant_and_width_override_do_not_waive_missing_kernels() -> None:
    m = model(mv=450.0, quarks=current(1e-8, -1e-8))
    flags = m.domain_flags(stage="decay")
    assert flags["pi pi pi0"][1].supported
    assert not flags["pi0 pi0 pi0"][0].active
    assert m.partial_widths()["pi pi pi0"] > 0
    # The lab energy lies beyond every hadronic cap; q remains mv=450 MeV.
    assert "pi pi pi0" in m.mediator_decay_yields(
        [50.0], 2000.0, product="positron", density=np.eye(3) / 3
    )
    m.mv = 700.0
    assert m.width_v == 1.0
    assert not m.domain_flags(stage="decay")["pi pi pi0"][1].supported
    with pytest.raises(UnsupportedDomainError, match="600"):
        m.partial_widths()
    with pytest.raises(UnsupportedDomainError, match="600"):
        m.mediator_pair_yields(
            [50.0], 2000.0, product="positron", density=np.eye(3) / 3
        )
    with pytest.raises(ValueError, match="e_cm must be omitted"):
        m.domain_flags(450.0, stage="decay")
    m = model(mv=300.0, gvuu=0.01, gaxx=0.0)
    assert m.domain_flags(stage="decay")["pi pi"][0].supported
    assert not m.domain_flags(stage="decay")["pi pi"][0].declaration.cascade
    with pytest.raises(UnsupportedDomainError, match="yields are undefined"):
        m.mediator_decay_yields([50.0], 500.0, product="photon", density=np.eye(3) / 3)


def test_rest_yield_stages_and_inactive_spectrum_adapter() -> None:
    m = model(gvuu=0.01, gaxx=0.0)
    assert "pi0 g" in m.rest_frame_lines(200.0, product="photon")
    assert m.rest_frame_yields([60.0], 200.0, product="photon")["pi0 g"][0] > 0.0
    assert m.rest_frame_counts([1.0, 200.0], 200.0, product="photon")["pi0 g"][0] > 1.0
    assert m.rest_frame_resolved_photons([10.0], 200.0, cut=1.0)["pi0 g"][0] == 0.0
    zero = model(gvxx=0.0, gaxx=0.0)
    assert zero._spectrum_funcs()["pi pi"](10.0, 2000.0) == 0.0


@pytest.mark.parametrize(
    "name",
    [
        "gvxx",
        "gaxx",
        "gacc",
        "gvuu",
        "gvdd",
        "gvss",
        "gau",
        "gad",
        "gas",
        *[f.name for f in fields(LeptonCouplings)],
    ],
)
def test_each_user_coupling_warns_above_perturbative_bound(name: str) -> None:
    bound = np.sqrt(4 * np.pi)
    for value in [
        -np.nextafter(bound, np.inf),
        -bound,
        bound,
        np.nextafter(bound, np.inf),
    ]:
        kwargs = {}
        if name in ("gau", "gad", "gas"):
            kwargs["quarks"] = current(**{dict(gau="u", gad="d", gas="s")[name]: value})
        elif name in {f.name for f in fields(LeptonCouplings)}:
            kwargs["leptons"] = replace(ZERO_LEPTONS, **{name: value})
        else:
            kwargs[name] = value
        if abs(value) > bound:
            with pytest.warns(PerturbativityWarning, match=name):
                model(**kwargs)
        else:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model(**kwargs)
            assert not caught
    m = model(gvxx=bound)
    with pytest.warns(PerturbativityWarning, match="gvxx"):
        m.gvxx = np.nextafter(bound, np.inf)


@pytest.mark.parametrize("bad", [-1.0, np.nan, np.inf, 1j])
def test_flags_validate_energies(bad: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        model().domain_flags(bad)


def test_flags_validate_stage_and_theory_and_chpt_quality_boundary() -> None:
    with pytest.raises(ValueError, match="require e_cm"):
        model().domain_flags()
    with pytest.raises(ValueError, match="stage"):
        model().domain_flags(450.0, stage="boost")
    with pytest.raises(ValueError, match="theory"):
        domain_declarations("other")
    q = np.array([np.nextafter(600.0, -np.inf), 600.0, np.nextafter(600.0, np.inf)])
    chpt = model(gvuu=0.01).domain_flags(q)["pi pi"][0]
    rcht = model(gvuu=0.01, theory="rcht").domain_flags(q)["pi pi"][0]
    assert chpt.declaration.warning_above_mev == q[1]
    np.testing.assert_array_equal(chpt.extrapolated, [False, False, True])
    np.testing.assert_array_equal(chpt.qualitative, [False, False, True])
    assert not np.any(chpt.indicative)
    assert rcht.declaration.warning_above_mev is None
    assert not np.any(rcht.extrapolated)


@pytest.mark.parametrize(
    ("channel", "source", "indicative", "qualitative"),
    [
        ("k k", "vector", True, False),
        ("k0 k0", "vector", True, False),
        ("etap g", "vector", False, True),
        ("eta pi pi", "vector", False, True),
        ("eta pi pi", "axial", False, True),
        ("eta pi0 pi0", "axial", False, True),
    ],
)
def test_model_quality_flags_follow_activity_and_opening(
    channel: str, source: str, indicative: bool, qualitative: bool
) -> None:
    declaration = next(
        d
        for d in domain_declarations("rcht")
        if (d.channel, d.source) == (channel, source)
    )
    m = source_model(declaration)
    q = np.array([declaration.threshold_mev, declaration.threshold_mev + 1.0])
    flag = next(f for f in m.domain_flags(q)[channel] if f.declaration.source == source)
    np.testing.assert_array_equal(flag.indicative, [False, indicative])
    np.testing.assert_array_equal(flag.qualitative, [False, qualitative])
    inactive = next(
        f
        for f in model(theory="rcht").domain_flags(q)[channel]
        if f.declaration.source == source
    )
    assert not np.any(inactive.indicative)
    assert not np.any(inactive.qualitative)


def test_mixing_guard_allows_equality(monkeypatch: pytest.MonkeyPatch) -> None:
    m = model(leptons=replace(ZERO_LEPTONS, gvee=0.1))
    monkeypatch.setattr(
        type(m._gamma_gamma.poles),
        "mixing_expansion",
        lambda self, q, source, *, mediator_mass: np.full(
            (3, np.size(q)), MIXING_GUARD
        ),
    )
    assert m.domain_flags(450.0)["e e"][0].mixing_supported
    assert m.annihilation_sigma_v_funcs()["e e"](450.0) > 0


def test_chpt_three_pion_sources_share_the_common_mass_threshold() -> None:
    m = model(mv=450.0, quarks=current(1e-8, -1e-8), gvuu=0.01)
    # Both ChPT sources use a common neutral-pion mass. The vector source
    # is open at 410 MeV and has no normalized continuum yield kernel.
    flags = m.domain_flags(410.0)["pi pi pi0"]
    assert flags[0].open and flags[1].open
    assert flags[0].declaration.threshold_mev == flags[1].declaration.threshold_mev
    assert m.annihilation_sigma_v_funcs()["pi pi pi0"](410.0) > 0.0
    with pytest.raises(UnsupportedDomainError, match="yields are undefined"):
        m._positron_spectrum_funcs()["pi pi pi0"](20.0, 410.0)
    m.gvuu = 0.0
    assert m._positron_spectrum_funcs()["pi pi pi0"](20.0, 410.0) > 0.0


def test_dark_threshold_and_inactive_total() -> None:
    m = model(mx=400.0, quarks=current(1e-8, -1e-8))
    # All requests below 2 mx are exact zeros even above the active LO cap.
    q = np.array([0.0, 600.0, np.nextafter(800.0, -np.inf)])
    np.testing.assert_array_equal(
        m.annihilation_sigma_v_funcs()["pi pi pi0"](q), np.zeros(3)
    )
    assert np.all(m.domain_flags(q)["pi pi pi0"][1].supported)
    with pytest.raises(UnsupportedDomainError, match="600"):
        m.annihilation_sigma_v_funcs()["pi pi pi0"](800.0)
    zero = model(gvxx=0.0, gaxx=0.0)
    assert zero.annihilation_sigma_v(10000.0)["total"] == 0.0


@pytest.mark.parametrize("theory", ["chpt", "rcht"])
def test_unavailable_isoscalar_axial_transverse_guards_match_flags(theory: str) -> None:
    # Isoscalar axial directions have pole contributions but no transverse
    # eta-pion-pair provider, even with vector-only dark matter.
    m = model(theory=theory, gaxx=0.0, quarks=current(1e-8, 1e-8, -1e-8))
    missing = [d for d in domain_declarations(theory) if d.source == "axial_transverse"]
    assert {d.channel for d in missing} == {"eta pi pi", "eta pi0 pi0"}
    opening = min(d.threshold_mev for d in missing)
    assert m.annihilation_sigma_v(opening)["total"] == 0.0
    with pytest.raises(UnsupportedDomainError, match=r"unmodeled.*eta"):
        m.annihilation_sigma_v(np.nextafter(opening, np.inf))
    # The explicit width does not permit incomplete visible-width sums,
    # including with no dark-matter coupling at all.
    m.gvxx = 0.0
    m.mv = opening
    assert m.partial_widths()["total"] >= 0.0
    m.mv = np.nextafter(opening, np.inf)
    assert not m.domain_flags(stage="decay")["eta pi0 pi0"][-1].supported
    with pytest.raises(UnsupportedDomainError, match=r"unmodeled.*eta"):
        m.partial_widths()


def test_chpt_point_current_warning_boundary_is_distinct_from_cap() -> None:
    m = model(gvuu=0.01)
    rate = m.annihilation_sigma_v_funcs()["pi pi"]
    assert rate(600.0) > 0.0
    with pytest.warns(UserWarning, match="qualitative extrapolation"):
        assert rate(np.nextafter(600.0, np.inf)) > 0.0
    with pytest.warns(UserWarning, match="qualitative extrapolation"):
        assert rate(1000.0) > 0.0
    with pytest.raises(UnsupportedDomainError, match="1000"):
        rate(np.nextafter(1000.0, np.inf))
    m.mv = 700.0
    with pytest.warns(UserWarning, match="qualitative extrapolation"):
        assert m.partial_widths()["pi pi"] > 0.0


def test_rcht_strange_three_pion_provider_is_unavailable_without_changing_chpt() -> (
    None
):
    m = model(theory="rcht", gvss=0.01, gaxx=0.0)
    declaration = next(
        d for d in domain_declarations("rcht") if d.source == "vector_strange"
    )
    opening = declaration.threshold_mev
    assert not declaration.rate
    assert not any(d.source == "vector_strange" for d in domain_declarations("chpt"))
    assert m.annihilation_sigma_v(opening)["total"] >= 0.0
    with pytest.raises(UnsupportedDomainError, match=r"unmodeled.*pi pi pi0"):
        m.annihilation_sigma_v(np.nextafter(opening, np.inf))
    assert m.annihilation_sigma_v_funcs()["pi pi pi0"](500.0) == 0.0
    m.gvuu = 0.01
    assert m.annihilation_sigma_v_funcs()["pi pi pi0"](500.0) > 0.0
    m.gvxx = 0.0
    m.mv = opening
    assert m.domain_flags(stage="decay")["pi pi pi0"][-1].supported
    m.mv = np.nextafter(opening, np.inf)
    assert not m.domain_flags(stage="decay")["pi pi pi0"][-1].supported
    with pytest.raises(UnsupportedDomainError, match=r"unmodeled.*pi pi pi0"):
        m.partial_widths()
    with pytest.raises(UnsupportedDomainError, match=r"unmodeled.*pi pi pi0"):
        m.mediator_decay_yields([20.0], 1000.0, product="photon", density=np.eye(3) / 3)
    chpt = model(gvss=0.01, gaxx=0.0, mv=450.0)
    assert chpt.annihilation_sigma_v_funcs()["pi pi pi0"](500.0) == 0.0
    assert chpt.annihilation_sigma_v(500.0)["total"] >= 0.0


_UNMODELED_YIELD_ROWS = [
    d
    for theory in ("chpt", "rcht")
    for d in domain_declarations(theory)
    if d.source in ("vector_strange", "axial_transverse")
]
_YIELD_PATHS = (
    "continuum",
    "continuum_counts",
    "photon",
    "positron",
    "resolved",
    "resolved_counts",
)


def _channel_yield(
    m: AxialVectorMediator, channel: str, path: str, e_cm: float
) -> np.ndarray:
    points = np.array([10.0, 20.0])
    edges = np.array([1.0, 10.0, 20.0])
    if path == "continuum":
        return m._continuum(channel, "photon", points, e_cm, binned=False)
    if path == "continuum_counts":
        return m._continuum(channel, "photon", edges, e_cm, binned=True)
    if path == "photon":
        return np.asarray(m._spectrum_funcs()[channel](points, e_cm))
    if path == "positron":
        return np.asarray(m._positron_spectrum_funcs()[channel](points, e_cm))
    if path == "resolved":
        return m._radiation(channel, points, e_cm, 1.0, binned=False)
    return m._radiation(channel, edges, e_cm, 1.0, binned=True)


@pytest.mark.parametrize("d", _UNMODELED_YIELD_ROWS)
@pytest.mark.parametrize("path", _YIELD_PATHS)
def test_unmodeled_open_sources_refuse_per_channel_yields(
    d: DomainDeclaration, path: str
) -> None:
    m = source_model(d)
    m.gaxx = 0.0
    q = d.threshold_mev + 50.0
    flag = next(
        f for f in m.domain_flags(q)[d.channel] if f.declaration.source == d.source
    )
    assert flag.active and flag.open and not flag.supported
    # The modeled pieces stay available and vanish for these source choices.
    assert m.annihilation_sigma_v_funcs()[d.channel](q) == 0.0
    with pytest.raises(UnsupportedDomainError, match="yields are undefined"):
        _channel_yield(m, d.channel, path, q)


@pytest.mark.parametrize("d", _UNMODELED_YIELD_ROWS)
@pytest.mark.parametrize("path", _YIELD_PATHS)
def test_unmodeled_yield_zero_requires_closed_or_inactive_source(
    d: DomainDeclaration, path: str
) -> None:
    m = source_model(d)
    m.gaxx = 0.0
    for q in (np.nextafter(d.threshold_mev, -np.inf), d.threshold_mev):
        values = _channel_yield(m, d.channel, path, q)
        expected_shape = (1, 2) if path.startswith("continuum") else (2,)
        assert values.shape == expected_shape
        np.testing.assert_array_equal(values, np.zeros(expected_shape))
    q = d.threshold_mev + 50.0
    m.mx = q / 2.0
    values = _channel_yield(m, d.channel, path, np.nextafter(q, -np.inf))
    np.testing.assert_array_equal(values, np.zeros_like(values))
    # Equality at the DM threshold is physical and cannot fill a missing rate.
    with pytest.raises(UnsupportedDomainError, match="yields are undefined"):
        _channel_yield(m, d.channel, path, q)
    m.gvxx = 0.0
    values = _channel_yield(m, d.channel, path, q)
    np.testing.assert_array_equal(values, np.zeros_like(values))
    m.gvxx = 0.3
    if d.source == "vector_strange":
        m.gvss = 0.0
    else:
        m.quarks = current()
    values = _channel_yield(m, d.channel, path, q)
    np.testing.assert_array_equal(values, np.zeros_like(values))


@pytest.mark.parametrize("path", _YIELD_PATHS)
def test_modeled_p_wave_zero_still_short_circuits_missing_kernel(path: str) -> None:
    m = model(mx=200.0, gvxx=0.0, gvuu=0.01)
    q = 2.0 * m.mx
    assert m.annihilation_sigma_v_funcs()["pi pi"](q) == 0.0
    values = _channel_yield(m, "pi pi", path, q)
    np.testing.assert_array_equal(values, np.zeros_like(values))
    with pytest.raises(UnsupportedDomainError, match="yields are undefined"):
        _channel_yield(m, "pi pi", path, q + 1.0)


@pytest.mark.parametrize("q", [-1.0, np.nan, np.inf])
@pytest.mark.parametrize("path", ["continuum", "resolved"])
def test_unmodeled_source_does_not_hide_invalid_invariant_energy(
    q: float, path: str
) -> None:
    m = model(theory="rcht", gvss=0.01, gaxx=0.0)
    with pytest.raises(ValueError) as error:
        _channel_yield(m, "pi pi pi0", path, q)
    assert not isinstance(error.value, UnsupportedDomainError)


def test_gamma_gamma_decay_flags_match_actual_visible_width_path() -> None:
    m = model(mv=1700.0, gacc=0.01, width=None)
    flag = m.domain_flags(stage="decay")["g g"][0]
    assert not flag.active and flag.supported and not flag.within_range
    assert "g g" not in m.partial_widths()
    assert all(width == 0.0 for width in m._visible_widths().values())


def test_neutral_pion_decay_flags_do_not_waive_charged_pion_width_domain() -> None:
    m = model(mv=700.0, quarks=current(1e-8, -1e-8))
    flags = m.domain_flags(stage="decay")
    neutral = flags["pi0 pi0 pi0"][0]
    assert not neutral.active and neutral.supported
    transverse, longitudinal = m._densities("pi0 pi0 pi0", np.array([m.mv]), decay=True)
    np.testing.assert_array_equal(transverse, [0.0])
    np.testing.assert_array_equal(longitudinal, [0.0])
    assert not all(f.supported for f in flags["pi pi pi0"])
    with pytest.raises(UnsupportedDomainError, match="600"):
        m._visible_widths()


_PUBLIC_YIELD_PATHS = (
    "yields",
    "counts",
    "lines",
    "resolved",
    "resolved_counts",
    "photon",
    "positron",
)


def _public_yield(  # noqa: PLR0911 - distinct public entry points
    m: AxialVectorMediator, channel: str, path: str, q: float
) -> object:
    points = np.array([10.0, 20.0])
    edges = np.array([1.0, 10.0, 20.0])
    if path == "yields":
        return m.rest_frame_yields(points, q, product="photon")
    if path == "counts":
        return m.rest_frame_counts(edges, q, product="photon")
    if path == "lines":
        return m.rest_frame_lines(q, product="photon")
    if path == "resolved":
        return m.rest_frame_resolved_photons(points, q, cut=1.0)
    if path == "resolved_counts":
        return m.rest_frame_resolved_photon_counts(edges, q, cut=1.0)
    if path == "photon":
        return m.spectrum_funcs()[channel](points, q)
    return m.positron_spectrum_funcs()[channel](points, q)


@pytest.mark.parametrize("d", _UNMODELED_YIELD_ROWS)
@pytest.mark.parametrize("path", _PUBLIC_YIELD_PATHS)
def test_real_public_yields_refuse_active_open_missing_contributions(
    d: DomainDeclaration, path: str
) -> None:
    m = source_model(d)
    m.gaxx = 0.0
    # An unrelated modeled electron channel must not produce a partial
    # dictionary that silently omits the missing hadronic contribution.
    m.leptons = replace(ZERO_LEPTONS, gvee=0.01)
    q = d.threshold_mev + 50.0
    assert m.annihilation_sigma_v_funcs()[d.channel](q) == 0.0
    assert m.annihilation_sigma_v_funcs()["e e"](q) > 0.0
    with pytest.raises(UnsupportedDomainError, match="yields are undefined"):
        _public_yield(m, d.channel, path, q)


@pytest.mark.parametrize("d", _UNMODELED_YIELD_ROWS)
@pytest.mark.parametrize("path", _PUBLIC_YIELD_PATHS)
def test_real_public_yields_preserve_closed_and_inactive_zeros(
    d: DomainDeclaration, path: str
) -> None:
    m = source_model(d)
    m.gaxx = 0.0
    # Dictionary APIs must be below every missing opening; per-channel
    # functions may be queried even if a different channel is incomplete.
    public_states = set(m.list_annihilation_final_states())
    opening = min(
        q for fs, q in m._unmodeled_thresholds().items() if fs in public_states
    )
    for q in (np.nextafter(opening, -np.inf), opening):
        value = _public_yield(m, d.channel, path, q)
        if isinstance(value, dict):
            assert value == {}
        else:
            np.testing.assert_array_equal(value, np.zeros(2))
    q = d.threshold_mev + 50.0
    m.mx = q / 2.0
    value = _public_yield(m, d.channel, path, np.nextafter(q, -np.inf))
    if isinstance(value, dict):
        assert value == {}
    else:
        np.testing.assert_array_equal(value, np.zeros(2))
    m.gvxx = 0.0
    value = _public_yield(m, d.channel, path, q)
    if isinstance(value, dict):
        assert value == {}
    else:
        np.testing.assert_array_equal(value, np.zeros(2))


@pytest.mark.parametrize("path", _PUBLIC_YIELD_PATHS)
def test_public_yields_refuse_nonzero_modeled_plus_missing_source(path: str) -> None:
    m = model(theory="rcht", gvss=0.01, gvuu=0.01, gaxx=0.0)
    q = 500.0
    assert m.annihilation_sigma_v_funcs()["pi pi pi0"](q) > 0.0
    with pytest.raises(UnsupportedDomainError, match="yields are undefined"):
        _public_yield(m, "pi pi pi0", path, q)


@pytest.mark.parametrize("path", _PUBLIC_YIELD_PATHS)
def test_public_yields_do_not_add_unmodeled_pair_condition(path: str) -> None:
    m = model(gaxx=0.0)
    q = 5000.0
    # Pair production is modeled, independently of the threshold-density
    # approximation and the missing pair prompt-radiation calculation.
    assert "v v" in m.list_annihilation_final_states()
    assert m._unmodeled_thresholds() == {}
    assert m.annihilation_sigma_v(q)["v v"] > 0.0
    if path in ("yields", "counts"):
        with pytest.raises(UnsupportedDomainError, match="threshold density"):
            _public_yield(m, "e e", path, q)
    elif path in ("resolved", "resolved_counts"):
        with pytest.raises(UnsupportedDomainError, match="pair prompt-radiation"):
            _public_yield(m, "e e", path, q)
    else:
        # A different channel's callable and the primary-line dictionary
        # do not require a conditional pair continuum.
        value = _public_yield(m, "e e", path, q)
        if isinstance(value, dict):
            assert value == {}
        else:
            np.testing.assert_array_equal(value, np.zeros(2))


@pytest.mark.parametrize("factory", ["spectrum_funcs", "positron_spectrum_funcs"])
@pytest.mark.parametrize("energies", [10.0, np.array([[10.0, 20.0], [30.0, 40.0]])])
def test_public_wrappers_preserve_zero_energy_shapes(
    factory: str, energies: float | np.ndarray
) -> None:
    m = model(gvxx=0.0, gaxx=0.0)
    function = getattr(m, factory)()["e e"]
    value = function(e_gams=energies, e_cm=500.0)
    np.testing.assert_array_equal(value, np.zeros_like(energies))
    assert np.shape(value) == np.shape(energies)

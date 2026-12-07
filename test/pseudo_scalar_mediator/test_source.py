"""Input-card invariants and synthetic construction examples, without matching."""

import hashlib
import json
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import numpy as np
import pytest

from hazma.parameters import standard_model_masses, vh
from hazma.pseudo_scalar_mediator._source import FLAVORS, PseudoScalarSource

INPUTS = {"dm_mass_mev": 50.0, "mediator_mass_mev": 200.0, "scale_mev": 1.0e6}


def test_copied_deeply_immutable_flavors_and_qa() -> None:
    original = 0.25
    coefficients = {"u": original}
    qa = [1.0, 0.0, 0.0]
    source = PseudoScalarSource(**INPUTS, g_f=coefficients, qa=qa)
    fingerprint = source.fingerprint
    coefficients["u"] = 7
    qa[0] = 4
    assert source.g_f["u"] == original
    assert tuple(source.g_f) == FLAVORS
    assert source.g_f["tau"] == 0.0
    assert source.qa == (1.0, 0.0, 0.0)
    assert source.fingerprint == fingerprint
    with pytest.raises(TypeError):
        source.g_f["u"] = 7
    with pytest.raises(FrozenInstanceError):
        source.g_s = 7


@pytest.mark.parametrize(
    "bad",
    [
        True,
        np.bool_(True),
        "1",
        1j,
        [],
        np.array(1),
        float("nan"),
        float("inf"),
        10**400,
    ],
)
@pytest.mark.parametrize(
    "name",
    [
        "dm_mass_mev",
        "mediator_mass_mev",
        "scale_mev",
        "g_s",
        "g_p",
        "c_g",
        "c_gamma",
        "width_override_mev",
    ],
)
def test_reject_nonfinite_or_nonreal_scalars(name: str, bad: object) -> None:
    with pytest.raises(ValueError):
        PseudoScalarSource(**(INPUTS | {name: bad}))


@pytest.mark.parametrize("name", ["dm_mass_mev", "mediator_mass_mev", "scale_mev"])
@pytest.mark.parametrize("bad", [0, -1])
def test_positive_dimensions(name: str, bad: float) -> None:
    with pytest.raises(ValueError):
        PseudoScalarSource(**(INPUTS | {name: bad}))


@pytest.mark.parametrize("bad", [-1.0, -1e-300])
def test_negative_width_override(bad: float) -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        PseudoScalarSource(**INPUTS, width_override_mev=bad)


def test_zero_width_diagnostic_is_distinct_from_computed_width() -> None:
    computed = PseudoScalarSource(**INPUTS)
    diagnostic = replace(computed, width_override_mev=0.0)
    assert computed.width_override_mev is None
    assert json.loads(computed.to_json())["parameters"]["width_override_mev"] is None
    assert diagnostic.width_override_mev == 0.0
    assert json.loads(diagnostic.to_json())["parameters"]["width_override_mev"] == 0.0
    assert diagnostic.fingerprint != computed.fingerprint
    assert PseudoScalarSource.from_json(diagnostic.to_json()) == diagnostic
    assert (
        replace(diagnostic, width_override_mev=-0.0).to_json() == diagnostic.to_json()
    )


@pytest.mark.parametrize("name", ["g_f", "c_f"])
@pytest.mark.parametrize(
    "bad", [{"x": 0}, {"e": True}, {"s": float("nan")}, {"mu": 1j}, [], None]
)
def test_invalid_flavor_maps(name: str, bad: object) -> None:
    with pytest.raises(ValueError):
        PseudoScalarSource(**INPUTS, **{name: bad})


@pytest.mark.parametrize(
    "bad",
    [
        "inverse",
        None,
        (1, 0),
        (1, 0, 0, 0),
        (1, 1, 0),
        (True, 0, 0),
        (float("nan"), 0, 1),
        (1e308, 1e308, -1e308),
    ],
)
def test_invalid_qa(bad: object) -> None:
    with pytest.raises(ValueError):
        PseudoScalarSource(**INPUTS, qa=bad)


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        ("representative", "other"),
        ("theory", "other"),
        ("representative", np.array("no-mass-mixing")),
        ("theory", np.array("chpt")),
    ],
)
def test_unknown_prescription(name: str, bad: object) -> None:
    with pytest.raises(ValueError):
        PseudoScalarSource(**INPUTS, **{name: bad})


def test_canonical_json_and_fingerprint_pin() -> None:
    source = PseudoScalarSource(**INPUTS)
    raw = source.to_json()
    assert source == PseudoScalarSource.from_json(raw)
    assert PseudoScalarSource.from_json(raw).to_json() == raw
    assert source.fingerprint == hashlib.sha256(raw.encode("utf-8")).hexdigest()
    # Schema-v1 pin detects any accidental structural or normalization change.
    assert (
        source.fingerprint
        == "913adc7da7263dd91428474942bf2a15f64d02745c3e4363dc15b3979573a367"
    )
    payload = json.loads(raw)
    assert payload["units"] == {
        "masses": "MeV",
        "scale": "MeV",
        "width_override": "MeV",
        "couplings": "1",
    }
    assert payload["schema_version"] == 1


def test_representation_and_order_canonicalization() -> None:
    a = PseudoScalarSource(**INPUTS, g_f={"u": 1, "d": -0.0})
    b = PseudoScalarSource(**INPUTS, g_f={"d": 0, "u": np.float64(1)})
    assert a.to_json() == b.to_json()
    assert a.fingerprint == b.fingerprint
    assert PseudoScalarSource(**INPUTS, qa=(0, 0, 1)).qa == (0.0, 0.0, 1.0)
    assert PseudoScalarSource(**INPUTS, qa=(-1, 1, 1)).qa == (-1.0, 1.0, 1.0)


@pytest.mark.parametrize(
    "change",
    [
        {"dm_mass_mev": 51},
        {"mediator_mass_mev": 201},
        {"scale_mev": 2e6},
        {"g_f": {"tau": 0.1}},
        {"c_f": {"s": -0.1}},
        {"c_g": 0.1},
        {"c_gamma": 0.1},
        {"g_s": 0.1},
        {"g_p": 0.1},
        {"qa": (1, 0, 0)},
        {"representative": "inverse-mass-singlet"},
        {"theory": "hls"},
        {"width_override_mev": 0.1},
    ],
)
def test_each_parameter_changes_request_fingerprint(change: dict[str, object]) -> None:
    source = PseudoScalarSource(**INPUTS)
    changed = replace(source, **change)
    assert changed.fingerprint != source.fingerprint
    assert PseudoScalarSource.from_json(changed.to_json()) == changed


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema", "other"),
        ("schema_version", 2),
        ("schema_version", True),
        ("normalization", "other"),
        ("units", {"masses": "GeV"}),
        ("parameters", {}),
    ],
)
def test_reject_incompatible_schema(field: str, value: object) -> None:
    payload = json.loads(PseudoScalarSource(**INPUTS).to_json())
    payload[field] = value
    with pytest.raises(ValueError):
        PseudoScalarSource.from_json(json.dumps(payload))


@pytest.mark.parametrize(
    "raw", ["[]", "{}", '{"schema":1,"schema":2}', "NaN", "invalid"]
)
def test_reject_malformed_json(raw: str) -> None:
    with pytest.raises(ValueError):
        PseudoScalarSource.from_json(raw)


def test_reject_unknown_parameter_and_nonfinite_json() -> None:
    payload = json.loads(PseudoScalarSource(**INPUTS).to_json())
    payload["parameters"]["extra"] = 0
    with pytest.raises(ValueError):
        PseudoScalarSource.from_json(json.dumps(payload))
    del payload["parameters"]["extra"]
    payload["parameters"]["g_p"] = float("nan")
    with pytest.raises(ValueError):
        PseudoScalarSource.from_json(json.dumps(payload))


def test_named_constructors_and_shipped_examples() -> None:
    strength, g_s, g_p = 0.01, 0.1, 0.2
    common = dict(INPUTS, g_p=g_p)
    sources = {
        "yukawa": PseudoScalarSource.yukawa(strength, **common),
        "gluonic": PseudoScalarSource.gluonic(strength, **common),
        "isovector": PseudoScalarSource.isovector(strength, **common),
        "electron-only": PseudoScalarSource.electron_only(strength, **common),
        "mixed-cp": PseudoScalarSource.mixed_cp(
            g_s=g_s, g_p=g_p, g_e=strength, **INPUTS
        ),
    }
    assert dict(sources["yukawa"].g_f) == {
        flavor: strength * (standard_model_masses[flavor] / vh) for flavor in FLAVORS
    }
    assert sources["gluonic"].c_g == strength
    assert sources["isovector"].g_f["d"] == -strength
    assert sources["isovector"].g_f["u"] == strength
    assert sources["electron-only"].g_f["e"] == strength
    assert sum(value != 0 for value in sources["electron-only"].g_f.values()) == 1
    assert sources["mixed-cp"].g_s == g_s
    assert sources["mixed-cp"].g_p == g_p
    directory = (
        Path(__file__).resolve().parents[2] / "hazma/pseudo_scalar_mediator/benchmarks"
    )
    for name, source in sources.items():
        assert (
            directory / f"source-{name}.json"
        ).read_text() == source.to_json() + "\n"

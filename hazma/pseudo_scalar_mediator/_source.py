r"""Immutable input cards; no running, chiral rotation or hadronic matching.

The convention is
``L_int = -a chibar (g_s + i g_p gamma5) chi
          - i a sum_f g_f[f] fbar gamma5 f
          + (partial_mu a)/(2 Lambda) sum_f c_f[f] fbar gamma^mu gamma5 f
          + alpha_s c_g a G Gtilde/(8 pi Lambda)
          + alpha c_gamma a F Ftilde/(8 pi Lambda)``.
Here ``Xtilde^{mu nu} = epsilon^{mu nu rho sigma} X_{rho sigma}/2``,
``epsilon^{0123}=+1`` and the metric is ``(+---)``. All couplings are
dimensionless; ``scale_mev`` is Lambda, not a renormalization scale.
In particular, no fermion mass is implicit in ``g_f``. This agrees with
the non-derivative convention in :mod:`hazma.pseudo_scalar_mediator._rates`.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from numbers import Real
from types import MappingProxyType
from typing import Literal

from hazma.parameters import standard_model_masses, vh

_LIGHT_FLAVORS = ("u", "d", "s")
FLAVORS = _LIGHT_FLAVORS + ("c", "b", "t", "e", "mu", "tau")
_QA_TRACE_ATOL = 1e-12
Representative = Literal["no-mass-mixing", "inverse-mass-singlet"]
Theory = Literal["chpt", "hls"]
_NORMALIZATION = (
    "dirac-alp-1:gf,cf/(2Lambda),alpha_s*cg/(8piLambda),alpha*cgamma/(8piLambda)"
)
_UNITS = {"masses": "MeV", "scale": "MeV", "width_override": "MeV", "couplings": "1"}


def _real(value: Real, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real scalar.")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real scalar.") from exc
    if not math.isfinite(result) or (positive and result <= 0):
        raise ValueError(f"{name} must be {'positive and ' if positive else ''}finite.")
    # The sign bit on zero carries no source information.
    return 0.0 if result == 0 else result


def _flavors(values: Mapping[str, float], name: str) -> Mapping[str, float]:
    if not isinstance(values, Mapping) or any(key not in FLAVORS for key in values):
        raise ValueError(f"{name} must map only the flavors {FLAVORS}.")
    return MappingProxyType(
        {
            flavor: _real(values.get(flavor, 0.0), f"{name}[{flavor}]")
            for flavor in FLAVORS
        }
    )


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}.")
        result[key] = value
    return result


@dataclass(frozen=True, slots=True, kw_only=True)
class PseudoScalarSource:
    """Store a source request independently of any numerical provider.

    Parameters
    ----------
    dm_mass_mev, mediator_mass_mev, scale_mev : float
        Positive finite Dirac mass, mediator mass and Lambda, in MeV.
    g_f, c_f : mapping of str to float, optional
        Finite real dimensionless non-derivative and derivative coefficients
        in the module's convention. Missing flavors are zero; unknown flavors
        are errors. Inputs are copied into immutable complete maps.
    c_g, c_gamma, g_s, g_p : float, optional
        Finite real dimensionless gauge and Dirac couplings. Defaults are zero.
    qa : {'minv'} or tuple of three floats, optional
        Requested light-flavor (u,d,s) chiral-rotation prescription. ``minv``
        requests inverse light-quark masses normalized to unit trace. Explicit
        entries may have either sign and must sum to one within 1e-12. They
        are stored without renormalization; no quark masses are selected here.
    representative : {'no-mass-mixing', 'inverse-mass-singlet'}, optional
        Requested matching convention: respectively flavor-universal
        non-derivative light-quark spurion or inverse-mass derivative singlet.
        This selector does not transform the input coefficients.
    theory : {'chpt', 'hls'}, optional
        Requested chiral perturbation theory or hidden local symmetry
        provider. Selection does not assert provider availability or validity.
    width_override_mev : float or None, optional
        Nonnegative finite requested propagator width in MeV; ``None``
        requests a computed width. Explicit zero is an isolated diagnostic
        requiring a downstream singular-response guard. It is not a physical
        total width or permission to override coherent cuts. Metadata only;
        this card computes no partial widths or branching fractions.

    Notes
    -----
    Fingerprints identify serialized requests, including prescriptions, rather
    than physical equivalence classes. No Q_a or representative invariance,
    anomaly matching, scale evolution or mixed-CP prediction is implied.
    """

    dm_mass_mev: float
    mediator_mass_mev: float
    scale_mev: float
    g_f: Mapping[str, float] = field(default_factory=dict)
    c_f: Mapping[str, float] = field(default_factory=dict)
    c_g: float = 0.0
    c_gamma: float = 0.0
    g_s: float = 0.0
    g_p: float = 0.0
    qa: Literal["minv"] | tuple[float, float, float] = "minv"
    representative: Representative = "no-mass-mixing"
    theory: Theory = "chpt"
    width_override_mev: float | None = None

    def __post_init__(self) -> None:  # noqa: PLR0912 - independent input-field checks
        for name in ("dm_mass_mev", "mediator_mass_mev", "scale_mev"):
            object.__setattr__(
                self, name, _real(getattr(self, name), name, positive=True)
            )
        for name in ("g_s", "g_p", "c_g", "c_gamma"):
            object.__setattr__(self, name, _real(getattr(self, name), name))
        for name in ("g_f", "c_f"):
            object.__setattr__(self, name, _flavors(getattr(self, name), name))
        if self.width_override_mev is not None:
            width = _real(self.width_override_mev, "width_override_mev")
            if width < 0.0:
                raise ValueError("width_override_mev must be nonnegative.")
            object.__setattr__(self, "width_override_mev", width)
        if isinstance(self.qa, str):
            if self.qa != "minv":
                raise ValueError("qa must be 'minv' or three trace-one real entries.")
        else:
            if not isinstance(self.qa, (tuple, list)) or len(self.qa) != len(
                _LIGHT_FLAVORS
            ):
                raise ValueError("qa must be 'minv' or three trace-one real entries.")
            qa = tuple(_real(value, "qa") for value in self.qa)
            try:
                trace = math.fsum(qa)
            except OverflowError as exc:
                raise ValueError("qa must have finite unit trace.") from exc
            if abs(trace - 1.0) > _QA_TRACE_ATOL:
                raise ValueError("qa must have unit trace within 1e-12.")
            object.__setattr__(self, "qa", qa)
        if not isinstance(self.representative, str) or self.representative not in (
            "no-mass-mixing",
            "inverse-mass-singlet",
        ):
            raise ValueError("Unknown chiral representative.")
        if not isinstance(self.theory, str) or self.theory not in ("chpt", "hls"):
            raise ValueError("theory must be 'chpt' or 'hls'.")

    def to_json(self) -> str:
        """Return canonical schema-v1 JSON with explicit units and convention."""
        parameters = {item.name: getattr(self, item.name) for item in fields(self)}
        parameters.update(g_f=dict(self.g_f), c_f=dict(self.c_f))
        payload = {
            "schema": "hazma.pseudoscalar-source",
            "schema_version": 1,
            "normalization": _NORMALIZATION,
            "units": _UNITS,
            "parameters": parameters,
        }
        return json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        )

    @classmethod
    def from_json(cls, source: str) -> PseudoScalarSource:
        """Validate schema-v1 JSON; reject unknown, missing and duplicate fields."""
        payload = json.loads(source, object_pairs_hook=_unique_object)
        names = {"schema", "schema_version", "normalization", "units", "parameters"}
        if not isinstance(payload, dict) or payload.keys() != names:
            raise ValueError("Invalid source-card structure.")
        if (
            payload["schema"] != "hazma.pseudoscalar-source"
            or type(payload["schema_version"]) is not int
            or payload["schema_version"] != 1
            or payload["normalization"] != _NORMALIZATION
            or payload["units"] != _UNITS
        ):
            raise ValueError("Unsupported source-card schema, normalization or units.")
        parameters = payload["parameters"]
        if not isinstance(parameters, dict) or parameters.keys() != {
            item.name for item in fields(cls)
        }:
            raise ValueError("Invalid source-card parameters.")
        return cls(**parameters)

    @property
    def fingerprint(self) -> str:
        """Return SHA-256 of canonical UTF-8 JSON, including prescription metadata."""
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()

    @classmethod
    def yukawa(cls, strength: float, **parameters: object) -> PseudoScalarSource:
        """Set g_f = strength * m_f/vh using Hazma's shared MeV mass inputs.

        These mass-proportional inputs do not specify a QCD running scheme.
        Remaining keywords are source-card parameters; ``g_f`` is supplied here.
        """
        strength = _real(strength, "strength")
        return cls(
            g_f={
                flavor: strength * (standard_model_masses[flavor] / vh)
                for flavor in FLAVORS
            },
            **parameters,
        )

    @classmethod
    def gluonic(cls, strength: float, **parameters: object) -> PseudoScalarSource:
        """Set dimensionless c_g; remaining keywords are source-card parameters."""
        return cls(c_g=strength, **parameters)

    @classmethod
    def isovector(cls, strength: float, **parameters: object) -> PseudoScalarSource:
        """Set dimensionless (g_u,g_d,g_s)=(strength,-strength,0)."""
        strength = _real(strength, "strength")
        return cls(g_f={"u": strength, "d": -strength}, **parameters)

    @classmethod
    def electron_only(cls, strength: float, **parameters: object) -> PseudoScalarSource:
        """Set dimensionless g_e; remaining keywords are source-card parameters."""
        return cls(g_f={"e": strength}, **parameters)

    @classmethod
    def mixed_cp(
        cls, *, g_s: float, g_p: float, g_e: float, **parameters: object
    ) -> PseudoScalarSource:
        """Set scalar and pseudoscalar Dirac couplings and an electron source.

        All three couplings are dimensionless. Zero couplings retain the pure
        limits; constructing a card does not establish mixed-CP rate support.
        """
        return cls(g_s=g_s, g_p=g_p, g_f={"e": g_e}, **parameters)

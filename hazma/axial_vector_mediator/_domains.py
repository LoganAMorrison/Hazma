"""Immutable, Rust-declared support of the axial mediator descriptions."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np  # noqa: TC002 - public annotations resolve at runtime

from hazma._core import axial as _axial


@dataclass(frozen=True)
class DomainDeclaration:
    """Support of one source in one channel and theory.

    ``threshold_mev`` has zero phase space; ``ceiling_mev`` is inclusive,
    or ``None`` for an uncapped description. ``warning_above_mev`` is a
    separate quality boundary for the ChPT vector point-current extension. Quality labels describe rates.
    Yield booleans describe implemented kernels (including known zeros),
    without implying that a given product has a nonzero yield. Cascades
    refer to moving on-shell mediator decays, and lines to primary rest
    frame particles. ``transverse`` marks a source that can enter a width.
    The mediator-pair threshold is model dependent; its declaration uses
    zero and `AxialVectorMediator.domain_flags` supplies twice the mass.
    """

    theory: str
    channel: str
    source: str
    threshold_mev: float
    ceiling_mev: float | None
    warning_above_mev: float | None
    quality: str
    rate: bool
    transverse: bool
    continuum: bool
    primary_lines: bool
    resolved_photons: bool
    cascade: bool
    cascade_resolved_photons: bool

    @property
    def indicative(self) -> bool:
        """Whether the rate has only indicative accuracy."""
        return self.quality == "indicative"

    @property
    def qualitative(self) -> bool:
        """Whether the rate is qualitative or order of magnitude only."""
        return self.quality in ("qualitative", "order_of_magnitude")


@dataclass(frozen=True)
class DomainFlags:
    """Model-specific support of a declared source at invariant energies.

    ``active`` is a coupling and source-symmetry test. Independently,
    ``open`` requires nonzero final-state phase space and, for annihilation,
    the dark-matter threshold. ``within_range`` and ``mixing_supported`` report
    the raw bounds independently. ``supported`` permits exact zeros from
    closed or inactive sources, and otherwise requires a declared rate,
    range and mixing support. Boolean arrays retain the input shape.
    ``extrapolated`` marks active open ChPT vector descriptions above their
    quality boundary, independently of the hard ceiling.
    This tests domain support, not accidental amplitude zeros or a singular
    zero-width pole. Each record describes one source. Channel support
    requires every active open source in its tuple to be supported; total
    support requires this across all channels. Kernel availability remains
    in ``declaration`` and must be checked separately for a yield stage.
    """

    declaration: DomainDeclaration
    active: bool
    open: bool | np.ndarray
    within_range: bool | np.ndarray
    mixing_supported: bool | np.ndarray
    supported: bool | np.ndarray
    extrapolated: bool | np.ndarray

    @property
    def indicative(self) -> bool | np.ndarray:
        """Whether an active open source has indicative rate quality."""
        return self.active & self.open & self.declaration.indicative

    @property
    def qualitative(self) -> bool | np.ndarray:
        """Whether an active open source is qualitative or extrapolated."""
        return (
            self.active & self.open & self.declaration.qualitative
        ) | self.extrapolated


@lru_cache(maxsize=2)
def domain_declarations(theory: str) -> tuple[DomainDeclaration, ...]:
    """Return the immutable source declarations for ``chpt`` or ``rcht``.

    Parameters
    ----------
    theory : {"chpt", "rcht"}
        The model's fixed hadronic description.

    Returns
    -------
    tuple of DomainDeclaration
        Source records with thresholds and inclusive ceilings in MeV.
        Missing rate providers and missing decay kernels are separate
        declarations. Mediator-pair yields additionally need the model's
        threshold-density guard and supported mediator decays.

    Raises
    ------
    ValueError
        If the theory is not one of the declared descriptions.
    """
    if theory not in ("chpt", "rcht"):
        raise ValueError("theory must be 'chpt' or 'rcht'.")
    return tuple(
        DomainDeclaration(
            theory, *row[:-1], *(bool(row[-1] & (1 << k)) for k in range(5))
        )
        for row in _axial.domain_declarations(theory)
    )

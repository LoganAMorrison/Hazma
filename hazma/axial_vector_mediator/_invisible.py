"""Invisible neutral-meson decays in the simplified axial-vector model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from hazma.form_factors.axial import AxialCurrent, AxialMesonPoles, InvisibleCut
from hazma.form_factors.axial._three_pi import ArrayLike, _real_array


@dataclass(frozen=True, kw_only=True)
class InvisibleMesonDecays:
    r"""Neutral-meson branching fractions to stable Dirac dark matter.

    Parameters
    ----------
    couplings : AxialCurrent
        Dimensionless light-quark axial current of the simplified mediator.
    invisible : InvisibleCut
        Dark-matter mass and mediator mass in MeV, and dimensionless axial
        coupling. The vector coupling and mediator width do not contribute.
    poles : AxialMesonPoles, optional
        Meson masses, common decay constant and mixing angle defining the
        longitudinal residues. Its widths are the positive **visible** widths
        in MeV, before adding the dark-matter channel.

    Notes
    -----
    All output arrays follow ``mesons = ("pi0", "eta", "eta'")``. The
    longitudinal contact gives ``y_P = 2 m_chi g_A^chi c_P / M**2`` and
    ``Gamma_inv = m_P beta_chi |y_P|**2 / (8 pi)``. There is no mediator
    Breit-Wigner enhancement, including when ``M = m_P``. This is the
    simplified model with stable, invisible dark matter. A UV completion
    with a physical pseudoscalar can interfere with this contact and needs
    its total residue; these branching fractions do not describe it.

    The widths are the leading on-shell contact prediction at the supplied
    physical meson masses, not a resummed mixed-system line shape. The
    ``mixing_expansion(q)`` guard measures the Schur correction dropped from
    the timelike source propagator. Its enhancement by a narrow visible
    width at ``q = m_P`` is not an eligibility test for this external-meson
    partial width, which contains no meson propagator. Higher-order mixing
    and external-state residue corrections are not included. This distinction
    follows the Proca contraction and width in the mediator note,
    ``sec:ax-inv``, ``eq:ax-inv`` (research commit ``3d9c6c7``), and the
    project's ADR-0003.
    """

    couplings: AxialCurrent
    invisible: InvisibleCut
    poles: AxialMesonPoles = field(default_factory=AxialMesonPoles)
    mesons: ClassVar[tuple[str, str, str]] = ("pi0", "eta", "eta'")

    def __post_init__(self) -> None:
        if not isinstance(self.couplings, AxialCurrent):
            raise TypeError("couplings must be an AxialCurrent with source metadata.")
        if not isinstance(self.invisible, InvisibleCut):
            raise TypeError("invisible must be an InvisibleCut.")
        if not isinstance(self.poles, AxialMesonPoles):
            raise TypeError("poles must be an AxialMesonPoles.")
        if np.any(self.visible_widths <= 0.0):
            raise ValueError("The meson visible widths must be positive.")

    @property
    def visible_widths(self) -> np.ndarray:
        """Visible meson widths in MeV, shape (3,), before the invisible cut."""
        return np.array(
            [self.poles.pion_width, self.poles.eta_width, self.poles.eta_prime_width]
        )

    def invisible_widths(self) -> np.ndarray:
        """Return the invisible widths in MeV, shape (3,).

        The widths vanish for ``2 m_chi >= m_P``, zero dark-matter mass or
        zero axial coupling. Nonfinite computed widths raise ``ValueError``.
        """
        widths = self.poles.invisible_widths(self.couplings, self.invisible)
        if not np.all(np.isfinite(widths)):
            raise ValueError("The invisible widths must be finite.")
        return widths

    def branching_fractions(self) -> np.ndarray:
        """Return ``Gamma_inv / (Gamma_visible + Gamma_inv)``, shape (3,).

        The fractions are dimensionless, between zero and one. The invisible
        width is added to the total, rather than treated as part of the
        supplied visible widths.
        """
        widths = self.invisible_widths()
        visible = self.visible_widths
        scale = np.maximum(visible, widths)
        # Rescaling keeps the ratio finite even if the width sum overflows.
        scaled_invisible = widths / scale
        return scaled_invisible / (visible / scale + scaled_invisible)

    @staticmethod
    def _limits(upper_limits: ArrayLike) -> np.ndarray:
        limits = _real_array(upper_limits, "upper_limits")
        if limits.shape not in ((), (3,)):
            raise ValueError("upper_limits must be a scalar or have shape (3,).")
        if np.any(limits <= 0.0) or np.any(limits > 1.0):
            raise ValueError("upper_limits must lie in (0, 1].")
        return limits

    def limit_ratios(self, upper_limits: ArrayLike) -> np.ndarray:
        """Return the dimensionless branching fractions divided by upper limits.

        Parameters
        ----------
        upper_limits : float or array-like, shape (3,)
            Caller-supplied dimensionless bounds in (0, 1], ordered as
            ``mesons``. A scalar applies the same bound to all three mesons.
            Use 1.0 for a meson with no supplied limit; for a pi0-only bound
            ``L``, pass ``[L, 1.0, 1.0]``. Scalar broadcasting deliberately
            asserts a common bound, not a pi0-only measurement.

        Returns
        -------
        ratios : ndarray, shape (3,)
            ``BR / upper_limits``; values above one are excluded. No
            experimental limits or detector acceptance are supplied here.
        """
        limits = self._limits(upper_limits)
        return self.branching_fractions() / limits

    def excluded(self, upper_limits: ArrayLike) -> np.ndarray:
        """Return booleans for ``BR > upper_limits``, shape (3,).

        ``upper_limits`` has the same contract as :meth:`limit_ratios`.
        Equality to a supplied upper limit is allowed.
        """
        limits = self._limits(upper_limits)
        return self.branching_fractions() > limits

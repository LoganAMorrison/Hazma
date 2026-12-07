r"""Restricted LO isovector spin-zero ``(a, pi0)`` response in MeV units.

The real field basis and relative photon sign are fixed in ADR-0001;
the reference ``three-pion-cuts.md`` extends single cut ownership to both
common-mass three-pion channels through 600 MeV. This restricted model
omits dispersive self-energies, Dalitz decays, charged-fermion triangles,
higher multiplicities and higher chiral/electromagnetic orders.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hazma import parameters
from hazma.utils import RealOrRealArray

from ._rates import _beta, _real
from ._three_pion import CHARGED, NEUTRAL, ThreePionCuts

ArrayLike = RealOrRealArray | list[float] | tuple[float, ...]
_MAX_ENERGY_MEV = 600.0


def _result(value: np.ndarray) -> complex | float | np.ndarray:
    return value.item() if value.ndim == 0 else value


@dataclass(frozen=True, kw_only=True)
class NeutralPionSystem:
    r"""LO derivative source ``C = isovector * (1, -1, 0)`` and local photons.

    Parameters
    ----------
    mediator_mass, dm_mass : float
        Positive bare mediator mass and nonnegative Dirac dark mass, in MeV.
        The bare mass need not equal either dressed mode mass.
    g_chi : float
        Real dimensionless coupling in ``-i a g_chi chibar gamma5 chi``.
    scale : float
        Positive derivative-source scale ``Lambda`` in MeV.
    photon_contact : float
        Real local coefficient ``c_gamma``, with photon amplitude coefficient
        ``h_a = alpha c_gamma / (2 pi Lambda)`` in MeV^-1.
    isovector : float, optional
        Real source strength; the kinetic mixing is ``-isovector f/Lambda``.
    pion_mass, decay_constant : float, optional
        Positive common pion mass and chiral decay constant ``f`` in MeV.
        Defaults use :mod:`hazma.parameters`; reference cards can override them.
    alpha : float, optional
        Positive fine-structure constant; defaults to ``parameters.alpha_em``.

    Notes
    -----
    The kinetic matrix is ``[[1+eps^2, -eps], [-eps, 1]]``,
    ``eps=isovector f/Lambda``. The pion photon coefficient is
    ``h_pi=alpha/(pi f)`` in the same real field convention. The entire
    photon, dark-pair and two three-pion Gram cuts enter the inverse once;
    no fixed total width or separate reverse-mixing width is added.
    """

    mediator_mass: float
    dm_mass: float
    g_chi: float
    scale: float
    photon_contact: float
    isovector: float = 1.0
    pion_mass: float = parameters.neutral_pion_mass
    decay_constant: float = parameters.fpi
    alpha: float = parameters.alpha_em

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = _real(getattr(self, name), name)
            if value.ndim != 0:
                raise ValueError(f"{name} must be a real scalar.")
            object.__setattr__(self, name, float(value))
        for name in ("mediator_mass", "scale", "pion_mass", "decay_constant", "alpha"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive.")
        if self.dm_mass < 0:
            raise ValueError("dm_mass must be nonnegative.")

    @property
    def epsilon(self) -> float:
        """Return signed ``eps=+isovector*f/Lambda``; ``Z_a,pi=-eps``."""
        return self.isovector * self.decay_constant / self.scale

    @property
    def photon_couplings(self) -> np.ndarray:
        """Return ``(h_a, h_pi)`` in MeV^-1 in the fixed real field basis."""
        return np.array(
            [
                self.alpha * self.photon_contact / (2 * np.pi * self.scale),
                self.alpha / (np.pi * self.decay_constant),
            ]
        )

    @property
    def three_pion(self) -> ThreePionCuts:
        """Return the matched bare three-pion cut and conditional-yield provider."""
        return ThreePionCuts(
            scale=self.scale,
            isovector=self.isovector,
            pion_mass=self.pion_mass,
            decay_constant=self.decay_constant,
        )

    @property
    def _canonical_photon_coupling(self) -> float:
        # h_a+eps*h_pi in the canonical basis. Combining the source
        # coefficients first retains its exact zero at c_gamma=-2*isovector.
        return (
            self.alpha
            * (self.photon_contact + 2 * self.isovector)
            / (2 * np.pi * self.scale)
        )

    def _energies(self, q: ArrayLike) -> np.ndarray:
        energy = _real(q, "q")
        if np.any(energy < 0) or np.any(energy > _MAX_ENERGY_MEV):
            raise ValueError("q must lie between 0 and 600 MeV.")
        return energy

    def cut_matrices(self, q: ArrayLike) -> dict[str, np.ndarray]:
        r"""Return the resolved absorptive matrices ``B_F`` in MeV^2.

        Parameters
        ----------
        q : array-like
            Invariant mass in MeV in the declared support.

        Returns
        -------
        cuts : dict of ndarray
            ``gamma gamma``, ``chi chi`` and both three-pion matrices, each of shape
            ``q.shape + (2, 2)``. The photon matrix is ``s^2 h h^T/(64 pi)``;
            the dark matrix is ``s beta_chi g g^T/(8 pi)``, ``g=(g_chi,0)``.
            The dark cut is zero at and below its threshold. These matrices
            already belong to :meth:`inverse_propagator`. The three-pion
            matrices are ``I_f outer((-eps,1),(-eps,1))/2`` from the matched
            provider, including the neutral 1/3! exactly once.
        """
        energy = self._energies(q)
        s = energy**2
        h = self.photon_couplings
        photon = s[..., None, None] ** 2 * np.outer(h, h) / (64 * np.pi)
        dark = np.zeros(energy.shape + (2, 2))
        beta = _beta(energy, np.asarray(self.dm_mass))
        dark[..., 0, 0] = s * beta * self.g_chi**2 / (8 * np.pi)
        return {
            "gamma gamma": photon,
            "chi chi": dark,
            **self.three_pion.cut_matrices(energy),
        }

    def inverse_propagator(self, q: ArrayLike) -> np.ndarray:
        r"""Return ``K=s Z-diag(m_a^2,m_pi^2)+i sum_F B_F`` in MeV^2.

        ``q`` is in MeV; the result has shape ``q.shape + (2, 2)``.
        The real inputs are bare action parameters, not fitted complex
        poles. A zero-width singular matrix is returned without a regulator.
        """
        energy = self._energies(q)
        s = energy**2
        cuts = self.cut_matrices(energy)
        matrix = 1j * sum(cuts.values())
        matrix[..., 0, 0] += s * (1 + self.epsilon**2) - self.mediator_mass**2
        matrix[..., 1, 1] += s - self.pion_mass**2
        matrix[..., 0, 1] -= s * self.epsilon
        matrix[..., 1, 0] -= s * self.epsilon
        return matrix

    def source_response(self, q: ArrayLike) -> np.ndarray:
        r"""Return ``y=K^-1 (g_chi,0)`` in MeV^-2, shape ``q.shape+(2,)``.

        This raw amplitude interface and :meth:`cut_matrices` keep channel
        dressing explicit. Zero source returns zero even at a singular
        decoupled pole; a nonzero source at a singular matrix raises
        ``ValueError`` rather than inserting an arbitrary width.
        """
        energy = self._energies(q)
        if self.g_chi == 0:
            return np.zeros(energy.shape + (2,), dtype=complex)
        matrix = self.inverse_propagator(energy)
        determinant = matrix[..., 0, 0] * matrix[..., 1, 1] - matrix[..., 0, 1] ** 2
        if np.any(determinant == 0):
            raise ValueError("The source response is singular at a zero-width pole.")
        return (
            self.g_chi
            * np.stack((matrix[..., 1, 1], -matrix[..., 0, 1]), axis=-1)
            / determinant[..., None]
        )

    def photon_amplitude(self, q: ArrayLike) -> complex | np.ndarray:
        r"""Return the coherent coefficient ``h^T K^-1 g`` in MeV^-3.

        ``q`` is in MeV. Scalar input returns complex; arrays preserve
        their shape. The common photon cut cancels from the numerator,
        ``g_chi [h_a (s-m_pi^2) + h_pi s eps + i beta (h_a+eps h_pi)]``,
        ``beta=(I_charged+I_neutral)/2``. Keeping these cancellations
        explicit avoids loss of precision at interference minima.
        A zero source or identically decoupled photon channel gives zero,
        including a singular pole of a mode that cannot feed the channel.
        """
        energy = self._energies(q)
        h = self.photon_couplings
        if self.g_chi == 0 or (h[0] == 0 and self.epsilon == 0):
            return _result(np.zeros_like(energy, dtype=complex))
        matrix = self.inverse_propagator(energy)
        determinant = matrix[..., 0, 0] * matrix[..., 1, 1] - matrix[..., 0, 1] ** 2
        if np.any(determinant == 0):
            raise ValueError("The photon amplitude is singular at a zero-width pole.")
        s = energy**2
        beta = sum(self.three_pion.integrated_vertices(energy).values()) / 2
        numerator = self.g_chi * (
            h[0] * (s - self.pion_mass**2)
            + h[1] * s * self.epsilon
            + 1j * beta * self._canonical_photon_coupling
        )
        return _result(numerator / determinant)

    def photon_rate(self, q: ArrayLike) -> float | np.ndarray:
        r"""Return per-pair ``sigma v_Moller`` for photons in MeV^-2.

        ``q`` is in MeV. The rate is ``s^2 |h^T y|^2/(64 pi)``; the
        two-photon identity factor is included. Below ``2 dm_mass`` the
        rate is zero and the finite s-wave threshold value is retained.
        There is no symmetric-Dirac population factor. This exclusive rate
        does not imply inclusive channel coverage.
        """
        energy = self._energies(q)
        rate = np.zeros_like(energy)
        active = energy >= 2 * self.dm_mass
        amplitude = self.photon_amplitude(energy[active])
        rate[active] = energy[active] ** 4 * np.abs(amplitude) ** 2 / (64 * np.pi)
        return _result(rate)

    def three_pion_amplitude(self, q: ArrayLike) -> complex | np.ndarray:
        r"""Return ``(-eps,1)^T K^-1 (g_chi,0)`` in MeV^-2.

        ``q`` is in MeV; arrays preserve shape and scalar input returns
        complex. Multiplying by the dimensionless bare ``V_f`` gives the
        channel amplitude. The projection is evaluated before squaring:
        its numerator is ``g_chi*[eps*m_pi^2-i*s^2*h_pi*(h_a+eps*h_pi)/(64*pi)]``.
        Both three-pion cuts cancel from this numerator and remain in the
        shared determinant. Zero incoming source or a decoupled source
        returns zero, including a pole that cannot feed the channel.
        """
        energy = self._energies(q)
        if self.g_chi == 0 or (self.epsilon == 0 and self.photon_contact == 0):
            return _result(np.zeros_like(energy, dtype=complex))
        matrix = self.inverse_propagator(energy)
        determinant = matrix[..., 0, 0] * matrix[..., 1, 1] - matrix[..., 0, 1] ** 2
        if np.any(determinant == 0):
            raise ValueError(
                "The three-pion amplitude is singular at a zero-width pole."
            )
        photon_term = (
            energy**4
            * self.photon_couplings[1]
            * self._canonical_photon_coupling
            / (64 * np.pi)
        )
        numerator = self.g_chi * (self.epsilon * self.pion_mass**2 - 1j * photon_term)
        return _result(numerator / determinant)

    def three_pion_rates(self, q: ArrayLike) -> dict[str, float | np.ndarray]:
        r"""Return exclusive per-pair three-pion ``sigma v_Moller`` in MeV^-2.

        ``q`` is in MeV; both channel values preserve its shape. Each is
        ``I_f*abs((-eps,1)^T y)^2/2``, using the same shared inverse as
        photons. The neutral 1/3! is already included in I_f. Rates are
        zero at or below the final-state threshold and below 2*dm_mass;
        a finite incoming s-wave threshold value is retained when open.
        No symmetric-Dirac population factor or branching fraction enters.
        These exclusive rates do not imply inclusive channel coverage.
        """
        energy = self._energies(q)
        active = (energy >= 2 * self.dm_mass) & (energy > self.three_pion.threshold)
        amplitude = self.three_pion_amplitude(energy[active])
        integrals = self.three_pion.integrated_vertices(energy[active])
        rates = {}
        for channel in (CHARGED, NEUTRAL):
            rate = np.zeros_like(energy)
            rate[active] = np.asarray(integrals[channel]) * np.abs(amplitude) ** 2 / 2
            rates[channel] = _result(rate)
        return rates

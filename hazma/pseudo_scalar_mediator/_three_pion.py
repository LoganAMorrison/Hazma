r"""Sigma-coordinate SU(2) LO isovector three-pion cuts and conditional yields.

In the real ``(a, pi0)`` basis with negative kinetic mixing, the bare
vertices are ``b_f = V_f (-epsilon, 1)``: ``V_+-0=(x-m²)/F²`` and
``V_000=q²/F²``, where ``x=(p+ + p-)²``. No pion propagator belongs in
these vertices. The absorptive matrix is ``B_f=I_f outer(v,v)/2``, with
``I_f=integral dPhi3 V_f²/S_f`` and ``S_000=6``, ``S_+-0=1``.
Each full matrix belongs in the dressed inverse exactly once.

The supported source is only ``C=isovector*(1,-1,0)``. External pions
have one common mass. The 600 MeV ceiling limits this tree-level model;
it supplies no precision bound, rescattering, isospin breaking, higher
multiplicities, dispersive self-energies or additional flavor sources.
Resumming these cuts does not supply mixed external-pion LSZ corrections.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from hazma import parameters
from hazma._core import axial_vector_mediator as _decays
from hazma.utils import RealOrRealArray

ArrayLike = RealOrRealArray | list[float] | tuple[float, ...]
CHARGED = "pi+ pi- pi0"
NEUTRAL = "pi0 pi0 pi0"
_LABELS = {CHARGED: ("pi+", "pi-", "pi0"), NEUTRAL: ("pi0[0]", "pi0[1]", "pi0[2]")}
_ORDER = 64
_MAX_ENERGY = 600.0


def _real(value: ArrayLike, name: str) -> np.ndarray:
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real and finite.")
    result = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be real and finite.")
    return result


def _result(value: np.ndarray) -> float | np.ndarray:
    return value.item() if value.ndim == 0 else value


def _channel(channel: str) -> None:
    if channel not in _LABELS:
        raise ValueError(f"channel must be {CHARGED!r} or {NEUTRAL!r}.")


@lru_cache(maxsize=1)
def _rule() -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(_ORDER)
    theta = np.pi * (nodes + 1) / 2
    return (1 - np.cos(theta)) / 2, weights * np.pi * np.sin(theta) / 4


@dataclass(frozen=True)
class PionMarginal:
    """One labeled pion's quadrature, not an event multiplicity or branching ratio.

    ``charge`` is in elementary-charge units; ``energies`` are in MeV and
    ``weights`` are dimensionless probabilities summing to one. All three
    labels are returned, including the three identical neutral pions.
    """

    label: str
    charge: int
    energies: np.ndarray
    weights: np.ndarray
    kinetic: np.ndarray | None = None

    def gamma_minus_one(self, production_mass: float) -> np.ndarray:
        """Use kinetic energies in MeV before adding the mass can erase them."""
        kinetic = self.kinetic
        if kinetic is None:
            kinetic = self.energies - production_mass
        return kinetic / production_mass


@dataclass(frozen=True, kw_only=True)
class ThreePionCuts:
    r"""Bare isovector vertices and cuts, independent of any dressed propagator.

    Parameters
    ----------
    scale : float
        Positive derivative-source scale Lambda in MeV.
    isovector : float, optional
        Real source strength; ``epsilon=isovector*decay_constant/scale``.
    pion_mass : float, optional
        Nonnegative common external pion mass in MeV. Zero permits chiral
        limit checks of bare cuts; physical decay folds require positive mass.
    decay_constant : float, optional
        Positive chiral decay constant F in MeV.
    """

    scale: float
    isovector: float = 1.0
    pion_mass: float = parameters.neutral_pion_mass
    decay_constant: float = parameters.fpi

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = _real(getattr(self, name), name)
            if value.ndim != 0:
                raise ValueError(f"{name} must be a real scalar.")
            object.__setattr__(self, name, float(value))
        if self.scale <= 0 or self.decay_constant <= 0 or self.pion_mass < 0:
            raise ValueError(
                "scale and decay_constant must be positive; pion_mass nonnegative."
            )

    @property
    def epsilon(self) -> float:
        """Dimensionless signed kinetic mixing in the real (a, pi0) basis."""
        return self.isovector * self.decay_constant / self.scale

    @property
    def threshold(self) -> float:
        """Common-mass three-pion threshold in MeV."""
        return 3 * self.pion_mass

    def _energies(self, q: ArrayLike) -> np.ndarray:
        energy = _real(q, "q")
        if np.any(energy < 0) or np.any(energy > _MAX_ENERGY):
            raise ValueError("q must lie between 0 and 600 MeV.")
        return energy

    def _scalar_energy(self, q: float) -> float:
        energy = self._energies(q)
        if energy.ndim != 0:
            raise ValueError("q must be a scalar for conditional distributions.")
        return float(energy)

    def bare_amplitude(self, q: ArrayLike, x: ArrayLike, *, channel: str) -> np.ndarray:
        r"""Return dimensionless bare ``V_f*(-epsilon,1)``, final axis (a, pi0).

        ``q`` is invariant energy in MeV, ``x`` the charged-pair invariant
        in MeV² (an arbitrary pair for 000). Inputs broadcast. Closed and
        exact-threshold channels return zero. Open-channel ``x`` must lie
        in the physical interval ``[4m²,(q-m)²]``. No propagator, identity
        factor or incoming coupling is included.
        """
        _channel(channel)
        energy, pair = np.broadcast_arrays(self._energies(q), _real(x, "x"))
        active = energy > self.threshold
        if np.any(
            active
            & ((pair < 4 * self.pion_mass**2) | (pair > (energy - self.pion_mass) ** 2))
        ):
            raise ValueError("x must lie in the physical pair-invariant interval.")
        vertex = (pair - self.pion_mass**2) if channel == CHARGED else energy**2
        vertex = np.where(active, vertex / self.decay_constant**2, 0)
        return vertex[..., None] * np.array([-self.epsilon, 1.0])

    def _max_kinetic(self, q: float) -> float:
        return (q - self.threshold) * (q + self.pion_mass) / (2 * q)

    def _density_weight(
        self, q: float, kinetic: np.ndarray, channel: str, charged: bool
    ) -> np.ndarray:
        """Unnormalized marginal dI/dE, in MeV, evaluated in kinetic energy."""
        mass = self.pion_mass
        remaining = np.maximum(self._max_kinetic(q) - kinetic, 0)
        pair = 4 * mass**2 + 2 * q * remaining
        beta2 = np.ones_like(pair)
        if mass != 0:
            beta2 = 2 * q * remaining / pair
        # This factorized Dalitz width avoids subtracting nearly equal
        # invariants when the available kinetic energy tends to zero.
        width2 = 4 * q**2 * kinetic * (2 * mass + kinetic) * beta2
        if channel == NEUTRAL:
            vertex2 = q**4 / (6 * self.decay_constant**4)
        elif charged:
            # At fixed charged energy, x is uniform about x-m²=qE.
            vertex2 = (
                (q * (mass + kinetic)) ** 2 + width2 / 12
            ) / self.decay_constant**4
        else:
            vertex2 = (3 * mass**2 + 2 * q * remaining) ** 2 / self.decay_constant**4
        return np.sqrt(np.maximum(width2, 0)) * vertex2 / (64 * np.pi**3 * q)

    def _integral(self, q: float, channel: str) -> float:
        if q <= self.threshold:
            return 0.0
        nodes, weights = _rule()
        extent = self._max_kinetic(q)
        return float(
            extent
            * np.dot(weights, self._density_weight(q, extent * nodes, channel, False))
        )

    def integrated_vertices(self, q: ArrayLike) -> dict[str, float | np.ndarray]:
        r"""Return ``I_f=integral dPhi3 V_f²/S_f`` in MeV², preserving q shape.

        ``q`` is in MeV. Integration covers the physical Dalitz plot,
        equivalently one pion's kinetic energy from zero to
        ``(q-3m)(q+m)/(2q)``. A cosine map smooths both massive endpoints.
        The neutral result includes 1/3! exactly once. Closed channels
        are zero; the nonzero massless bare limit is not a physical
        derivative-source rate.
        """
        energy = self._energies(q)
        return {
            channel: _result(
                np.array(
                    [self._integral(float(value), channel) for value in energy.flat]
                ).reshape(energy.shape)
            )
            for channel in _LABELS
        }

    def cut_matrices(self, q: ArrayLike) -> dict[str, np.ndarray]:
        r"""Return ``B_f=I_f outer((-eps,1),(-eps,1))/2`` in MeV².

        ``q`` is in MeV; each result has shape ``q.shape+(2,2)``. These
        full Gram matrices, including signed off-diagonal entries, enter
        the dressed inverse once. They are not separately added widths.
        """
        direction = np.array([-self.epsilon, 1.0])
        return {
            channel: np.asarray(integral)[..., None, None]
            * np.outer(direction, direction)
            / 2
            for channel, integral in self.integrated_vertices(q).items()
        }

    def marginal(
        self, q: float, energies: ArrayLike, *, channel: str, label: str
    ) -> float | np.ndarray:
        """Return one labeled pion's normalized energy density in MeV^-1.

        ``q`` and ``energies`` are in MeV. Labels are ``pi+``, ``pi-``,
        ``pi0`` for the charged channel and ``pi0[0]`` through ``pi0[2]``
        for the neutral channel. Each density integrates to one over its
        physical energy range; it is zero outside that range. A conditional
        distribution at or below threshold is undefined and raises ValueError.
        """
        _channel(channel)
        if label not in _LABELS[channel]:
            raise ValueError("label does not belong to channel.")
        energy = self._scalar_energy(q)
        if energy <= self.threshold:
            raise ValueError("Conditional marginals require q above threshold.")
        values = _real(energies, "energies")
        kinetic = values - self.pion_mass
        active = (kinetic >= 0) & (kinetic <= self._max_kinetic(energy))
        density = np.zeros_like(values)
        density[active] = self._density_weight(
            energy, kinetic[active], channel, label in ("pi+", "pi-")
        ) / self._integral(energy, channel)
        return _result(density)

    def marginal_nodes(self, q: float, *, channel: str) -> tuple[PionMarginal, ...]:
        """Return normalized quadratures for all three labels, with charge counts.

        ``q`` is in MeV; the nodes cover each pion's physical energy range.
        Weights include the conditional probability only. Sum all three
        labels when folding one-pion yields; the neutral cut's 1/3! never
        reduces its three-pion event multiplicity. Closed queries raise.
        """
        _channel(channel)
        energy = self._scalar_energy(q)
        if energy <= self.threshold:
            raise ValueError("Conditional marginals require q above threshold.")
        nodes, weights = _rule()
        extent = self._max_kinetic(energy)
        kinetic = extent * nodes
        norm = self._integral(energy, channel)
        return tuple(
            PionMarginal(
                label=label,
                charge={"pi+": 1, "pi-": -1}.get(label, 0),
                energies=self.pion_mass + kinetic,
                kinetic=kinetic,
                weights=extent
                * weights
                * self._density_weight(
                    energy, kinetic, channel, label in ("pi+", "pi-")
                )
                / norm,
            )
            for label in _LABELS[channel]
        )

    def stable_yield(
        self, q: float, energies: ArrayLike, *, channel: str, product: str
    ) -> float | np.ndarray:
        r"""Return per-event stable ``dN/dE`` in MeV^-1 with all three decays.

        ``q`` and ``energies`` are in MeV. Products are ``photon`` (positive
        energies), ``positron``, ``electron_positron`` (total energies at
        least m_e), and ``neutrino`` (nonnegative energies). Neutrinos are
        nu+antinu per flavor (e, mu, tau), with leading axis length three;
        the other products preserve the energy shape and scalar return.
        Closed channels give zero. No branching fraction or rate is applied.

        The maintained axial decay fold at zero transverse fraction has
        exactly these conditional pion densities, independent of the
        spin-zero production rate. It includes polarized Born V-A pion/muon
        leptonic cascades and unpolarized radiative pion/muon photons.
        Each pion decays at its production Lorentz factor using its physical
        mass, so the daughter energy budget shifts by gamma*(m_physical-m).
        This approximation follows the axial model. Neutral-pion Dalitz
        decays and prompt production radiation are excluded. Massless
        production cannot use this physical decay prescription.
        """
        _channel(channel)
        if product not in ("photon", "positron", "electron_positron", "neutrino"):
            raise ValueError("Unsupported stable product.")
        energy = self._scalar_energy(q)
        values = _real(energies, "energies")
        if (product == "photon" and np.any(values <= 0)) or np.any(values < 0):
            raise ValueError(
                "Photon energies must be positive; other energies nonnegative."
            )
        if product in ("positron", "electron_positron") and np.any(
            values < parameters.electron_mass
        ):
            raise ValueError(
                "Charged-lepton energies must be at least the electron mass."
            )
        if self.pion_mass == 0:
            raise ValueError("Physical decay folds require positive pion_mass.")
        shape = (3, *values.shape) if product == "neutrino" else values.shape
        if energy <= self.threshold:
            return _result(np.zeros(shape))
        kernel_product = (
            "charged_lepton"
            if product in ("positron", "electron_positron")
            else product
        )
        rows = _decays.three_pion_yields(
            kernel_product,
            np.ascontiguousarray(values.reshape(-1)),
            False,
            (channel == NEUTRAL, energy, self.pion_mass, 0.0),
        )
        if product == "electron_positron":
            result = rows.sum(axis=0)
        elif product == "neutrino":
            result = rows
        else:
            result = rows[0]
        return _result(result.reshape(shape))

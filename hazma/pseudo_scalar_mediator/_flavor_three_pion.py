r"""LO exponential-coordinate U(3) bare three-pion cuts and production marginals.

The field order is (a, pi3, eta8, eta0), with U=exp(-2i T.phi/f).
All vertices are amputated: contract them with one common neutral response.
The external pions have a common mass. The neutral external field defaults
to pi3; an explicit normalized QCD pion vector can project its meson admixture.
Mediator admixture, finite-mixing LSZ corrections and measured eta decays
are not supplied.
See ``projects/pseudo-scalar-mediator/references/flavor-three-pion.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hazma import parameters

from ._three_pion import (
    _LABELS,
    CHARGED,
    NEUTRAL,
    ArrayLike,
    PionMarginal,
    _channel,
    _real,
    _result,
    _rule,
)

_MAX_ENERGY = 600.0
_EXTRAPOLATED_MAX_ENERGY = 1100.0
_GENERATORS = np.array(
    [
        [0.5, -0.5, 0],
        [1 / np.sqrt(12), 1 / np.sqrt(12), -2 / np.sqrt(12)],
        [1 / np.sqrt(6), 1 / np.sqrt(6), 1 / np.sqrt(6)],
    ]
)


@dataclass(frozen=True, kw_only=True)
class FlavorThreePionCuts:
    r"""Bare local LO chiral vertices, defaulting to q <= 600 MeV.

    Parameters
    ----------
    axial, pseudoscalar : tuple of three floats
        Matched diagonal light spurions A (MeV^-1) and P (dimensionless),
        ordered u,d,s, for ``da A qbar gamma gamma5 q - ia P qbar gamma5 q``.
        They must use the same representative as the common neutral inverse.
    condensate, decay_constant : float, optional
        Positive B0 and f in MeV.
    pion_mass : float, optional
        Nonnegative common external pion mass in MeV.
    light_masses : tuple of three floats, optional
        Nonnegative u,d,s action masses in MeV. Require
        ``B0*(mu+md)=pion_mass**2``. When omitted, exact isospin is used.
        For an external pi3 only mu-md enters additional eta8/eta0 vertices;
        a projected QCD pion uses all three masses in the flavor traces.
    allow_lo_extrapolation : bool, optional
        Explicitly permit evaluation through 1100 MeV, retaining the same
        LO action. This indicative extrapolation has no matched even-parity
        resonance contributions or precision uncertainty estimate.
    neutral_pion_vector : tuple of three floats, optional
        Real unit QCD pion vector in the (pi3,eta8,eta0) meson basis.
        Defaults to (1,0,0). A nonzero eta component requires light_masses.
        This projects all external neutral-pion vertices; it must not
        contain mediator mixing. The common external mass remains pion_mass,
        rather than an independently substituted eigenmode mass.

    Notes
    -----
    These exclusive cuts contain no propagators, fitted widths, rescattering,
    vector exchange or dispersive corrections. The anomaly's local quadratic
    square supplies no three-pion contact. A nonlinear change from sigma
    coordinates does not preserve this bare-cut resummation.
    """

    axial: tuple[float, float, float] = (0.0, 0.0, 0.0)
    pseudoscalar: tuple[float, float, float] = (0.0, 0.0, 0.0)
    condensate: float = parameters.b0
    decay_constant: float = parameters.fpi
    pion_mass: float = parameters.neutral_pion_mass
    light_masses: tuple[float, float, float] | None = None
    allow_lo_extrapolation: bool = False
    neutral_pion_vector: tuple[float, float, float] = (1.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if not isinstance(self.allow_lo_extrapolation, bool):
            raise ValueError("allow_lo_extrapolation must be boolean.")
        for name in ("axial", "pseudoscalar", "light_masses", "neutral_pion_vector"):
            value = getattr(self, name)
            if value is None and name == "light_masses":
                continue
            array = _real(value, name)
            if array.shape != (3,):
                raise ValueError(f"{name} must contain three real finite values.")
            if name == "light_masses" and np.any(array < 0):
                raise ValueError("light_masses must be nonnegative.")
            object.__setattr__(self, name, tuple(float(x) for x in array))
        if not np.isclose(
            np.dot(self.neutral_pion_vector, self.neutral_pion_vector),
            1,
            rtol=1e-12,
            atol=0,
        ):
            raise ValueError("neutral_pion_vector must have unit Euclidean norm.")
        if self.light_masses is None and any(self.neutral_pion_vector[1:]):
            raise ValueError("A QCD pion admixture requires explicit light_masses.")
        for name in ("condensate", "decay_constant", "pion_mass"):
            value = _real(getattr(self, name), name)
            if value.ndim != 0:
                raise ValueError(f"{name} must be a scalar.")
            object.__setattr__(self, name, float(value))
        if self.condensate <= 0 or self.decay_constant <= 0 or self.pion_mass < 0:
            raise ValueError("B0 and f must be positive; pion_mass nonnegative.")
        if self.light_masses is not None and not np.isclose(
            self.condensate * sum(self.light_masses[:2]),
            self.pion_mass**2,
            rtol=1e-12,
            atol=0,
        ):
            raise ValueError("pion_mass squared must equal B0*(mu+md).")

    @property
    def threshold(self) -> float:
        """Return the common-mass three-pion threshold in MeV."""
        return 3 * self.pion_mass

    @property
    def max_energy(self) -> float:
        """Return the declared evaluation ceiling in MeV, including opt-in extrapolation."""
        return _EXTRAPOLATED_MAX_ENERGY if self.allow_lo_extrapolation else _MAX_ENERGY

    def _energies(self, q: ArrayLike) -> np.ndarray:
        energy = _real(q, "q")
        if np.any((energy < 0) | (energy > self.max_energy)):
            raise ValueError(f"q must lie between 0 and {self.max_energy:g} MeV.")
        return energy

    def _conditional_energy(self, q: float) -> float:
        energy = self._energies(q)
        if energy.ndim != 0 or energy <= self.threshold:
            raise ValueError("Conditional marginals require scalar q above threshold.")
        return float(energy)

    def _polynomial(self, q: np.ndarray, channel: str) -> tuple[np.ndarray, np.ndarray]:
        """Return b=c+d*(x-4m²), avoiding invariant subtraction at threshold."""
        f, b0, mass = self.decay_constant, self.condensate, self.pion_mass
        axial = self.axial[0] - self.axial[1]
        density = np.asarray(self.pseudoscalar)
        neutral = np.asarray(self.neutral_pion_vector) @ _GENERATORS
        nu, nd = neutral[:2]
        isovector = self.neutral_pion_vector[0]
        # Without an admixture the strange component drops out of every trace.
        masses = (
            np.array(self.light_masses)
            if self.light_masses is not None
            else np.array([mass**2 / (2 * b0)] * 2 + [0.0])
        )
        tu, td = _GENERATORS[:, 0], _GENERATORS[:, 1]
        base = np.zeros(q.shape + (4,))
        slope = np.zeros(4)
        if channel == CHARGED:
            excess = (q - self.threshold) * (q + self.threshold)
            base[..., 0] = axial * isovector * excess / (3 * f)
            base[..., 0] += (
                2
                * b0
                / (3 * f)
                * (density[0] * (2 * nu + nd) + density[1] * (nu + 2 * nd))
            )
            mass_vertex = masses[0] * (tu * (3 * nu + nd) + td * (nu + nd))
            mass_vertex += masses[1] * (tu * (nu + nd) + td * (nu + 3 * nd))
            base[..., 1:] = 2 * b0 * mass_vertex / (3 * f**2)
            base[..., 1] -= isovector * excess / (3 * f**2)
            slope[:2] = (-axial * isovector / f, isovector / f**2)
        else:
            cubed = neutral**3
            density_vertex = density[0] * cubed[0] + density[1] * cubed[1]
            density_vertex += density[2] * cubed[2]
            base[..., 0] = 8 * b0 / f * density_vertex
            weighted = masses * cubed
            nonstrange_sum = weighted[0] + weighted[1]
            # Pair flavors before generator weights to preserve structural
            # isospin zeros independently of BLAS fused-product rounding.
            mass_vertex = np.array(
                [
                    _GENERATORS[0, 0] * (weighted[0] - weighted[1]),
                    _GENERATORS[1, 0] * (nonstrange_sum - 2 * weighted[2]),
                    _GENERATORS[2, 0] * (nonstrange_sum + weighted[2]),
                ]
            )
            base[..., 1:] = 16 * b0 / f**2 * mass_vertex
        return base, slope

    def bare_amplitude(self, q: ArrayLike, x: ArrayLike, *, channel: str) -> np.ndarray:
        """Return dimensionless bare columns with final axis (a,pi3,eta8,eta0).

        q is in MeV and x=(p+ + p-)² in MeV² (any pair for 000).
        Inputs broadcast; open-channel x must be physical. Closed channels
        return zero, including exact threshold. No Bose or cut factor is
        included in an amplitude.
        """
        _channel(channel)
        energy, pair = np.broadcast_arrays(self._energies(q), _real(x, "x"))
        active = energy > self.threshold
        if np.any(
            active
            & ((pair < 4 * self.pion_mass**2) | (pair > (energy - self.pion_mass) ** 2))
        ):
            raise ValueError("x must lie in the physical pair-invariant interval.")
        base, slope = self._polynomial(energy, channel)
        amplitude = base + (pair - 4 * self.pion_mass**2)[..., None] * slope
        return np.where(active[..., None], amplitude, 0)

    def _kinematics(
        self, q: float, kinetic: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        mass = self.pion_mass
        extent = (q - self.threshold) * (q + mass) / (2 * q)
        remaining = np.maximum(extent - kinetic, 0)
        pair = 4 * mass**2 + 2 * q * remaining
        beta2 = np.ones_like(pair) if mass == 0 else 2 * q * remaining / pair
        width2 = 4 * q**2 * kinetic * (2 * mass + kinetic) * beta2
        return 2 * q * remaining, np.maximum(width2, 0)

    def cut_matrices(self, q: ArrayLike) -> dict[str, np.ndarray]:
        r"""Return B_ij=(1/2S) integral dPhi3 b_i* b_j in MeV².

        q is in MeV; results have shape q.shape+(4,4). S=1 for +-0 and
        S=3! for 000. Integrate the neutral spectator's kinetic energy
        from 0 to (q-3m)(q+m)/(2q), exactly the physical Dalitz interval.
        Each full positive Gram matrix enters the neutral inverse once.
        """
        energy = self._energies(q)
        nodes, weights = _rule()
        result = {channel: np.zeros(energy.shape + (4, 4)) for channel in _LABELS}
        for index in np.ndindex(energy.shape):
            value = float(energy[index])
            if value <= self.threshold:
                continue
            extent = (value - self.threshold) * (value + self.pion_mass) / (2 * value)
            offset, width2 = self._kinematics(value, extent * nodes)
            measure = extent * weights * np.sqrt(width2) / (128 * np.pi**3 * value)
            for channel in _LABELS:
                base, slope = self._polynomial(np.asarray(value), channel)
                bare = base + offset[:, None] * slope
                symmetry = 6 if channel == NEUTRAL else 1
                result[channel][index] = np.einsum(
                    "n,ni,nj->ij", measure / symmetry, bare, bare
                )
        return result

    @staticmethod
    def _response(response: np.ndarray) -> np.ndarray:
        vector = np.asarray(response, dtype=complex)
        if vector.shape != (4,) or not np.all(np.isfinite(vector)):
            raise ValueError("response must be a finite complex four-vector.")
        # Normalize real components separately: complex magnitudes can
        # overflow, and complex reciprocals can fail at subnormal scales.
        scale = max(np.max(np.abs(vector.real)), np.max(np.abs(vector.imag)))
        if scale == 0:
            raise ValueError("A zero response has no conditional distribution.")
        return vector.real / scale + 1j * (vector.imag / scale)

    def _density(
        self,
        q: float,
        kinetic: np.ndarray,
        channel: str,
        charged: bool,
        response: np.ndarray,
    ) -> np.ndarray:
        base, slope = self._polynomial(np.asarray(q), channel)
        constant, linear = base @ response, slope @ response
        offset, width2 = self._kinematics(q, kinetic)
        if charged:
            # At fixed charged energy the pair invariant is uniform, with
            # mean x=m²+qE and variance equal to the Dalitz width²/12.
            offset = (q - self.threshold) * self.pion_mass + q * kinetic
            squared = (
                abs(constant + linear * offset) ** 2 + abs(linear) ** 2 * width2 / 12
            )
        else:
            squared = abs(constant + linear * offset) ** 2
        symmetry = 6 if channel == NEUTRAL else 1
        return np.sqrt(width2) * squared / (64 * np.pi**3 * q * symmetry)

    def _normalization(self, q: float, channel: str, response: np.ndarray) -> float:
        nodes, weights = _rule()
        extent = (q - self.threshold) * (q + self.pion_mass) / (2 * q)
        norm = float(
            extent
            * np.dot(
                weights, self._density(q, extent * nodes, channel, False, response)
            )
        )
        if norm == 0 or not np.isfinite(norm):
            raise ValueError(
                "The selected channel has no finite nonzero conditional rate."
            )
        return norm

    def marginal(
        self,
        q: float,
        energies: ArrayLike,
        *,
        channel: str,
        label: str,
        response: np.ndarray,
    ) -> float | np.ndarray:
        """Return one labeled pion's coherent energy density in MeV^-1.

        q and energies are in MeV. response is the complex neutral vector
        in (a,pi3,eta8,eta0) order; its common normalization cancels.
        Each label integrates to one. Closed or zero-rate queries raise.
        """
        _channel(channel)
        if label not in _LABELS[channel]:
            raise ValueError("label does not belong to channel.")
        energy = self._conditional_energy(q)
        vector = self._response(response)
        norm = self._normalization(energy, channel, vector)
        values = _real(energies, "energies")
        kinetic = values - self.pion_mass
        extent = (energy - self.threshold) * (energy + self.pion_mass) / (2 * energy)
        active = (kinetic >= 0) & (kinetic <= extent)
        density = np.zeros_like(values)
        density[active] = (
            self._density(
                energy, kinetic[active], channel, label in ("pi+", "pi-"), vector
            )
            / norm
        )
        return _result(density)

    def marginal_nodes(
        self, q: float, *, channel: str, response: np.ndarray
    ) -> tuple[PionMarginal, ...]:
        """Return all three labeled pion quadratures, conditioned on b.T@response.

        q and returned energies are in MeV; weights are probabilities.
        Sum all three labeled decay folds per event. The neutral 1/3!
        changes the cut, never the number of decaying pions.
        """
        _channel(channel)
        energy = self._conditional_energy(q)
        vector = self._response(response)
        norm = self._normalization(energy, channel, vector)
        nodes, weights = _rule()
        extent = (energy - self.threshold) * (energy + self.pion_mass) / (2 * energy)
        kinetic = extent * nodes
        return tuple(
            PionMarginal(
                label=label,
                charge={"pi+": 1, "pi-": -1}.get(label, 0),
                energies=self.pion_mass + kinetic,
                kinetic=kinetic,
                weights=extent
                * weights
                * self._density(
                    energy, kinetic, channel, label in ("pi+", "pi-"), vector
                )
                / norm,
            )
            for label in _LABELS[channel]
        )

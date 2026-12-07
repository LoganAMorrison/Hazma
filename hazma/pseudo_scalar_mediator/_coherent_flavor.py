r"""Local LO U(3) neutral action and exclusive coherent cuts, in MeV units.

The fixed basis is (a, pi3, eta8, eta0), with U=exp(-2i T.phi/f).
The original linear-density action defines the quadratic anchor; chiral
rotations transport its induced scalar a-squared spurion. See the project
reference ``coherent-flavor.md`` for the signed action and cut conventions.
No fitted meson masses, inclusive hadronic widths or exact poles are supplied.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from hazma import parameters

from ._matching import (
    ChiralSource,
    effective_fermion_couplings,
    fermion_loop,
    heavy_gluon_coefficient,
    match_chiral_source,
)
from ._mixed_cp import dark_width, incoming_density
from ._neutral import NeutralPionSystem, _result
from ._rates import ArrayLike, _beta, _nonnegative, _real
from ._source import PseudoScalarSource

_LIGHT = ("u", "d", "s")
_LEPTONS = ("e", "mu", "tau")
_CHARGED_WEIGHTS = {"e": 1, "mu": 1, "tau": 1, "c": 4 / 3, "b": 1 / 3, "t": 4 / 3}
_T = np.array([[0.5, -0.5, 0], [1, 1, -2], [1, 1, 1]], dtype=float)
_T[1] /= np.sqrt(12)
_T[2] /= np.sqrt(6)
_Q2 = np.array([4, 1, 1]) / 9
_MASSES = np.array([parameters.standard_model_masses[q] for q in _LIGHT])
_MAX_ENERGY_MEV = 1000.0
_MAX_HLS_ENERGY_MEV = 1100.0
_N_FIELDS = 4


def _gram(vertex: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Return B_ij=weight*vertex_i.conjugate()*vertex_j for M=vertex.T*y."""
    return weight[..., None, None] * vertex.conj()[..., :, None] * vertex[..., None, :]


def _readonly(value: np.ndarray) -> np.ndarray:
    result = np.array(value, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class NarrowNeutralModes:
    """Real generalized modes and narrow-width estimates, not exact poles.

    Masses and partial widths use MeV. Columns of ``vectors`` are normalized
    with the system's kinetic metric. Unsupported mode widths and pole
    estimates are NaN, explicitly marked by ``in_domain``. Widths include
    only the named resolved cuts, with no empirical hadronic residual.
    """

    masses: np.ndarray
    vectors: np.ndarray
    partial_widths: Mapping[str, np.ndarray]
    pole_estimates: np.ndarray
    in_domain: np.ndarray


@dataclass(frozen=True, kw_only=True)
class CoherentFlavorSystem:
    """A local four-state neutral action with common exclusive final states.

    Parameters
    ----------
    source : PseudoScalarSource
        Immutable dimensionless couplings and MeV masses. Its mediator mass
        is the original bare action mass. A propagator-width override is
        rejected; no empirical width prescription is defined here.
    anomaly_mass : float
        Positive singlet anomaly mass m0 in MeV, explicitly supplied for
        this LO action. It is not the physical eta-prime mass.
    decay_constant, condensate : float, optional
        Positive f and B0 in MeV. The light-quark masses are fixed to the
        shared matter masses used by the elementary matcher; no physical
        meson-mass substitutions are made.
    alpha : float, optional
        Positive dimensionless electromagnetic fine-structure constant.
    canonical_representation : bool, optional
        Apply the card's representative when true; retain its requested Q_a
        rotation when false. This changes field coordinates, not the action.

    Notes
    -----
    Real-axis engine support is 0 <= q <= 1000 MeV for ChPT and <= 1100
    MeV for the HLS selection, below every active heavy pair threshold.
    The caller owns physical channel support and hadronic validity. This
    is an LO exclusive approximation, without an inclusive prediction.
    Exact charged triangles accompany the resolved charged-lepton cuts.
    The strong quadratic action uses the fixed local C_G(0) coefficient.
    """

    source: PseudoScalarSource
    anomaly_mass: float
    decay_constant: float = parameters.fpi
    condensate: float = parameters.b0
    alpha: float = parameters.alpha_em
    canonical_representation: bool = True
    _z: np.ndarray = field(init=False, repr=False, compare=False)
    _mass: np.ndarray = field(init=False, repr=False, compare=False)
    _canonical_mass: np.ndarray = field(init=False, repr=False, compare=False)
    _canonical_map: np.ndarray = field(init=False, repr=False, compare=False)
    _scalar: np.ndarray = field(init=False, repr=False, compare=False)
    _canonical_photon: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.source, PseudoScalarSource):
            raise ValueError("source must be a PseudoScalarSource.")
        if not isinstance(self.canonical_representation, bool):
            raise ValueError("canonical_representation must be boolean.")
        if self.source.width_override_mev is not None:
            raise ValueError(
                "This action has no propagator-width override prescription."
            )
        for name in ("anomaly_mass", "decay_constant", "condensate", "alpha"):
            value = _real(getattr(self, name), name, positive=True)
            if value.ndim != 0:
                raise ValueError(f"{name} must be scalar.")
            object.__setattr__(self, name, float(value))
        self._initialize_action()

    def _initialize_action(self) -> None:
        source, f, b0 = self.source, self.decay_constant, self.condensate
        axial = np.array([source.c_f[q] for q in _LIGHT]) / (2 * source.scale_mev)
        density = np.array([source.g_f[q] for q in _LIGHT])
        gluon = heavy_gluon_coefficient(source, 0.0) / source.scale_mev
        matched = match_chiral_source(
            source, 0.0, canonical=self.canonical_representation
        )
        rotation = np.asarray(matched.axial) - axial
        scalar = 2 * density * rotation - 2 * _MASSES * rotation**2
        epsilon = 2 * f * (_T @ axial)
        selected_epsilon = 2 * f * (_T @ np.asarray(matched.axial))
        anchor_map = np.eye(_N_FIELDS)
        anchor_map[1:, 0] = epsilon
        canonical_map = np.eye(_N_FIELDS)
        canonical_map[1:, 0] = selected_epsilon
        inverse_map = np.eye(_N_FIELDS)
        inverse_map[1:, 0] = -selected_epsilon

        mass = np.zeros((_N_FIELDS, _N_FIELDS))
        mass[1:, 1:] = 4 * b0 * (_T * _MASSES) @ _T.T
        mass[-1, -1] += self.anomaly_mass**2
        mass[0, 1:] = 2 * f * b0 * (_T @ density)
        shift = f * gluon / np.sqrt(6)
        mass[0, -1] += self.anomaly_mass**2 * shift
        mass[1:, 0] = mass[0, 1:]
        mass[0, 0] = source.mediator_mass_mev**2 + self.anomaly_mass**2 * shift**2
        canonical_mass = anchor_map.T @ mass @ anchor_map
        if not np.all(np.isfinite(canonical_mass)) or np.any(
            np.linalg.eigvalsh(canonical_mass) <= 0
        ):
            raise ValueError(
                "The quadratic action must have finite positive mode masses."
            )
        photon = np.empty(_N_FIELDS)
        photon[1:] = 6 * self.alpha / (np.pi * f) * (_T @ _Q2)
        photon[0] = (
            self.alpha * source.c_gamma / (2 * np.pi * source.scale_mev)
            + photon[1:] @ epsilon
        )
        for name, value in (
            ("_z", inverse_map.T @ inverse_map),
            ("_mass", inverse_map.T @ canonical_mass @ inverse_map),
            ("_canonical_mass", canonical_mass),
            ("_canonical_map", canonical_map),
            ("_scalar", scalar),
            ("_canonical_photon", photon),
        ):
            if not np.all(np.isfinite(value)):
                raise ValueError("The transformed action must be finite.")
            object.__setattr__(self, name, _readonly(value))

    @property
    def kinetic_matrix(self) -> np.ndarray:
        """Return the dimensionless positive kinetic metric in the selected basis."""
        return self._z.copy()

    @property
    def mass_matrix(self) -> np.ndarray:
        """Return the selected-basis bare mass-squared matrix in MeV^2."""
        return self._mass.copy()

    @property
    def scalar_spurion(self) -> np.ndarray:
        """Return the induced a-squared mass spurion R in MeV^-1, in u,d,s order."""
        return self._scalar.copy()

    @property
    def light_quark_masses(self) -> np.ndarray:
        """Return the fixed matter masses in MeV, in (u,d,s) order."""
        return _MASSES.copy()

    @property
    def local_chiral_source(self) -> ChiralSource:
        """Return immutable matched A, P and K at q=0 in the selected basis.

        A and K have units MeV^-1; P is dimensionless. Use these with
        ``light_quark_masses``, f, B0 and the transported ``scalar_spurion``
        when constructing compatible bare vertices. This is the selected
        exponential field basis, not the internal identity-metric basis.
        """
        return match_chiral_source(
            self.source, 0.0, canonical=self.canonical_representation
        )

    @property
    def hls_flavor_columns(self) -> np.ndarray:
        """Return real (4,3) columns d in P_tilde/f=sum_j diag(d_j) phi_j.

        Rows are (a,pi3,eta8,eta0), columns (u,d,s), in MeV^-1. For the
        paper-positive HLS convention they are (A,-T3/f,-T8/f,-T0/f);
        the a field is unflipped. The paper coefficient c_q/f_a equals
        the matched A, so the direct row is A, not 2A. No propagator belongs
        in these bare columns.
        """
        return np.vstack((self.local_chiral_source.axial, -_T / self.decay_constant))

    @property
    def maximum_energy(self) -> float:
        """Return the neutral engine ceiling in MeV, not a hadronic validity bound."""
        return _MAX_HLS_ENERGY_MEV if self.source.theory == "hls" else _MAX_ENERGY_MEV

    def _energies(self, q: ArrayLike) -> np.ndarray:
        energy = _nonnegative(q, "q")
        if np.any(energy > self.maximum_energy):
            raise ValueError(
                f"The {self.source.theory} neutral engine requires q <= {self.maximum_energy:g} MeV."
            )
        # The finite triangles have a separate, stricter active-heavy domain.
        heavy_gluon_coefficient(self.source, energy)
        return energy

    def _canonical_vertex(self, energy: np.ndarray) -> np.ndarray:
        vertex = (
            np.broadcast_to(self._canonical_photon, energy.shape + (_N_FIELDS,))
            .astype(complex)
            .copy()
        )
        for flavor, weight in _CHARGED_WEIGHTS.items():
            derivative, density = self.source.c_f[flavor], self.source.g_f[flavor]
            if derivative == 0 and density == 0:
                continue
            mass = parameters.standard_model_masses[flavor]
            triangle = derivative * fermion_loop(energy, mass, basis="derivative")
            triangle += (
                self.source.scale_mev * density / mass * fermion_loop(energy, mass)
            )
            vertex[..., 0] += (
                self.alpha / (np.pi * self.source.scale_mev) * weight * triangle
            )
        return vertex

    def photon_couplings(self, q: ArrayLike) -> np.ndarray:
        """Return complex bare (a,pi3,eta8,eta0) photon coefficients in MeV^-1.

        Input q uses MeV; output shape is q.shape+(4,). There is no neutral
        propagator in this vertex. The regular contact and WZW pieces use
        the same local representative; finite heavy/lepton triangles occur
        once and light-quark free triangles are absent.
        """
        vertex = self._canonical_vertex(self._energies(q))
        vertex[..., 0] -= vertex[..., 1:] @ self._canonical_map[1:, 0]
        return vertex

    def cut_matrices(
        self, q: ArrayLike, *, additional_cuts: Mapping[str, np.ndarray] | None = None
    ) -> dict[str, np.ndarray]:
        """Return named bare absorptive matrices in MeV^2, shape q.shape+(4,4).

        Photon, dark-pair and charged-lepton cuts are resolved. The dark
        diagonal includes g_s and g_p via the validated Dirac width.
        Additional cuts must be finite Hermitian positive semidefinite
        matrices in this basis, with normalization integral M_i* M_j dPhi/2.
        They must contain no neutral propagator and no already-owned channel.
        The caller owns their physical support and common coordinate scheme.
        """
        energy = self._energies(q)
        s = energy**2
        cuts = {
            "gamma gamma": _gram(self.photon_couplings(energy), s**2 / (64 * np.pi))
        }
        dark = np.zeros(energy.shape + (_N_FIELDS, _N_FIELDS), dtype=complex)
        dark[..., 0, 0] = energy * dark_width(
            energy, self.source.dm_mass_mev, self.source.g_s, self.source.g_p
        )
        cuts["chi chi"] = dark
        effective = effective_fermion_couplings(self.source)
        for flavor in _LEPTONS:
            lepton = np.zeros_like(dark)
            lepton[..., 0, 0] = (
                s
                * _beta(energy, np.asarray(parameters.standard_model_masses[flavor]))
                * effective[flavor] ** 2
                / (8 * np.pi)
            )
            cuts[f"{flavor} {flavor}"] = lepton
        for name, value in (additional_cuts or {}).items():
            if not isinstance(name, str) or not name or name in cuts:
                raise ValueError(
                    "Additional cuts require distinct nonempty channel names."
                )
            cuts[name] = self._validate_cut(value, dark.shape)
        return cuts

    @staticmethod
    def _validate_cut(value: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
        matrix = np.asarray(value)
        if matrix.dtype.kind not in "iufc" or matrix.shape[-2:] != (
            _N_FIELDS,
            _N_FIELDS,
        ):
            raise ValueError("A bare cut must be a numeric (...,4,4) matrix.")
        matrix = np.array(np.broadcast_to(matrix, shape), dtype=complex)
        if not np.all(np.isfinite(matrix)):
            raise ValueError("A bare cut must be finite.")
        adjoint = matrix.conj().swapaxes(-1, -2)
        scale = np.max(np.abs(matrix), axis=(-2, -1))
        tolerance = 64 * np.finfo(float).eps * scale
        if np.any(np.max(np.abs(matrix - adjoint), axis=(-2, -1)) > tolerance):
            raise ValueError("A bare cut must be Hermitian.")
        matrix = (matrix + adjoint) / 2
        if np.any(np.linalg.eigvalsh(matrix)[..., 0] < -tolerance):
            raise ValueError("A bare cut must be positive semidefinite.")
        return matrix

    def inverse_propagator(
        self, q: ArrayLike, *, additional_cuts: Mapping[str, np.ndarray] | None = None
    ) -> np.ndarray:
        """Return K=q^2 Z-M2+i sum B in MeV^2, shape q.shape+(4,4)."""
        energy = self._energies(q)
        cuts = self.cut_matrices(energy, additional_cuts=additional_cuts)
        return (
            energy[..., None, None] ** 2 * self._z
            - self._mass
            + 1j * sum(cuts.values())
        )

    def _canonical_kernel(
        self, energy: np.ndarray, additional_cuts: Mapping[str, np.ndarray] | None
    ) -> tuple[np.ndarray, np.ndarray]:
        cuts = self.cut_matrices(energy, additional_cuts=additional_cuts)
        photon = self._canonical_vertex(energy)
        canonical_cut = _gram(photon, energy**4 / (64 * np.pi))
        for name, matrix in cuts.items():
            if name != "gamma gamma":
                canonical_cut += self._canonical_map.T @ matrix @ self._canonical_map
        kernel = (
            energy[..., None, None] ** 2 * np.eye(_N_FIELDS)
            - self._canonical_mass
            + 1j * canonical_cut
        )
        return kernel, photon

    def unit_response(
        self, q: ArrayLike, *, additional_cuts: Mapping[str, np.ndarray] | None = None
    ) -> np.ndarray:
        """Return K^-1 e_a in MeV^-2, shape q.shape+(4,), without incoming spins.

        A nonzero unit source at an undamped singular pole raises ValueError.
        The canonical solve preserves representative covariance even for a
        noncanonical kinetic metric. No arbitrary regulator is inserted.
        """
        energy = self._energies(q)
        kernel, _ = self._canonical_kernel(energy, additional_cuts)
        source = np.zeros(energy.shape + (_N_FIELDS, 1))
        source[..., 0, 0] = 1
        try:
            response = np.linalg.solve(kernel, source)[..., 0]
        except np.linalg.LinAlgError as exc:
            raise ValueError(
                "The unit source has a singular zero-width response."
            ) from exc
        return response @ self._canonical_map.T

    def source_response(
        self, q: ArrayLike, *, additional_cuts: Mapping[str, np.ndarray] | None = None
    ) -> np.ndarray:
        """Return the pseudoscalar source g_p K^-1 e_a in MeV^-2.

        Scalar incoming spins are not represented by this vector. Use the
        unit response and the separate incoming density for mixed-CP rates.
        A zero pseudoscalar source returns zero even at a decoupled pole.
        """
        energy = self._energies(q)
        if self.source.g_p == 0:
            return np.zeros(energy.shape + (_N_FIELDS,), dtype=complex)
        return self.source.g_p * self.unit_response(
            energy, additional_cuts=additional_cuts
        )

    def photon_vertex(
        self, q: ArrayLike, *, additional_cuts: Mapping[str, np.ndarray] | None = None
    ) -> complex | np.ndarray:
        """Return h.T K^-1 e_a in MeV^-3, with scalar/array input parity.

        The determinant numerator excludes the rank-one photon cut because
        it cancels algebraically. No incoming spin or dark coupling is
        included. A completely decoupled photon source gives zero.
        """
        energy = self._energies(q)
        kernel, photon = self._canonical_kernel(energy, additional_cuts)
        decoupled = (photon[..., 0] == 0) & np.all(kernel[..., 1:, 0] == 0, axis=-1)
        result = np.zeros(energy.shape, dtype=complex)
        active = ~decoupled
        # K e_a=K_aa e_a and h_a=0 imply a zero observable, including
        # its decoupled zero-width pole. Raw unit_response stays singular.
        selected_kernel, selected_photon = kernel[active], photon[active]
        numerator = selected_kernel - 1j * _gram(
            selected_photon, energy[active] ** 4 / (64 * np.pi)
        )
        numerator[..., 0, :] = selected_photon
        denominator = np.linalg.det(selected_kernel)
        if np.any(denominator == 0):
            raise ValueError("The photon source has a singular zero-width response.")
        result[active] = np.linalg.det(numerator) / denominator
        return _result(result)

    def photon_rate(
        self, q: ArrayLike, *, additional_cuts: Mapping[str, np.ndarray] | None = None
    ) -> float | np.ndarray:
        """Return exclusive per-pair photon sigma*v_Moller in MeV^-2.

        The incoming factor is g_p^2+g_s^2 beta_chi^2. The identical-photon
        factor is included, with no dark population factor. The rate is zero
        below the incoming threshold; no hadronic total is implied.
        """
        energy = self._energies(q)
        if self.source.g_p == 0 and self.source.g_s == 0:
            return _result(np.zeros(energy.shape))
        active = energy >= 2 * self.source.dm_mass_mev
        selected_cuts = None
        if additional_cuts:
            validated = self.cut_matrices(energy, additional_cuts=additional_cuts)
            selected_cuts = {name: validated[name][active] for name in additional_cuts}
        vertex = np.asarray(
            self.photon_vertex(energy[active], additional_cuts=selected_cuts)
        )
        density = incoming_density(
            energy[active], self.source.dm_mass_mev, self.source.g_s, self.source.g_p
        )
        rate = np.zeros(energy.shape)
        rate[active] = (
            energy[active] ** 2
            * np.asarray(density)
            * np.abs(vertex) ** 2
            / (32 * np.pi)
        )
        return _result(rate)

    def narrow_modes(self) -> NarrowNeutralModes:
        """Return real modes and resolved narrow-width pole estimates.

        Eigenvectors obey v.T Z v=1; Gamma_F=v.dagger B_F(m^2) v/m.
        Estimates m-i*Gamma/2 omit dispersive shifts and solve no complex
        pole equation. Modes outside the real-axis provider domain have NaN
        widths and are marked unsupported; they are never extrapolated.
        """
        squares, canonical_vectors = np.linalg.eigh(self._canonical_mass)
        masses = np.sqrt(squares)
        vectors = self._canonical_map @ canonical_vectors
        in_domain = masses <= self.maximum_energy
        for flavor in ("c", "b", "t"):
            if self.source.c_f[flavor] or self.source.g_f[flavor]:
                in_domain &= masses < 2 * parameters.standard_model_masses[flavor]
        widths = {name: np.full(_N_FIELDS, np.nan) for name in self.cut_matrices(0.0)}
        for index in np.flatnonzero(in_domain):
            mode = vectors[:, index]
            for name, matrix in self.cut_matrices(masses[index]).items():
                if name == "gamma gamma":
                    vertex = self.photon_couplings(masses[index]) @ mode
                    widths[name][index] = (
                        masses[index] ** 3 * abs(vertex) ** 2 / (64 * np.pi)
                    )
                else:
                    widths[name][index] = (
                        abs(mode[0]) ** 2 * matrix[0, 0].real / masses[index]
                    )
        poles = masses.astype(complex) - 0.5j * sum(widths.values())
        return NarrowNeutralModes(
            _readonly(masses),
            _readonly(vectors),
            MappingProxyType(
                {name: _readonly(value) for name, value in widths.items()}
            ),
            _readonly(poles),
            _readonly(in_domain),
        )


def projected_isovector_system(
    source: PseudoScalarSource,
    *,
    pion_mass: float = parameters.neutral_pion_mass,
    decay_constant: float = parameters.fpi,
    alpha: float = parameters.alpha_em,
) -> NeutralPionSystem:
    """Select the accepted two-state isovector theory before dressing its cuts.

    Only a pure derivative (c_u,-c_u,0) light source, local photons and a
    pseudoscalar dark coupling are allowed. Masses/f use MeV. This delegates
    to the existing restricted provider, preserving its domain and exact
    interference numerator; full U(3) spectator photon cuts are not included.
    """
    if source.g_s or source.width_override_mev is not None:
        raise ValueError(
            "The projected benchmark requires a pure pseudoscalar dark source and no width override."
        )
    if (
        source.c_g
        or any(source.g_f.values())
        or any(source.c_f[q] for q in source.c_f if q not in ("u", "d"))
        or source.c_f["d"] != -source.c_f["u"]
    ):
        raise ValueError(
            "The projected benchmark requires a pure derivative isovector source."
        )
    return NeutralPionSystem(
        mediator_mass=source.mediator_mass_mev,
        dm_mass=source.dm_mass_mev,
        g_chi=source.g_p,
        scale=source.scale_mev,
        photon_contact=source.c_gamma,
        isovector=source.c_f["u"],
        pion_mass=pion_mass,
        decay_constant=decay_constant,
        alpha=alpha,
    )

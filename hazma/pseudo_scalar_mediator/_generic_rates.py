r"""Source-card rates assembled from one local neutral action and named cuts.

This private assembly supplies no observation adapters or fitted mass matching.
The coherent basis is (a,pi3,eta8,eta0), U=exp(-2i T.phi/f). It uses the
local C_G(0), Q_a and induced scalar spurion of CoherentFlavorSystem. Outgoing
vertices b define B_ij=int b_i* b_j dPhi/2; radiative optical columns are b*.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.linalg import eigh

from hazma import parameters

from . import _mixed_cp, _pair, _radiative
from ._coherent_flavor import CoherentFlavorSystem, NarrowNeutralModes
from ._flavor_three_pion import FlavorThreePionCuts
from ._matching import effective_fermion_couplings, regular_photon_amplitude
from ._rates import ArrayLike, _beta, _nonnegative, _real, _result
from ._source import PseudoScalarSource

_LABELS = {
    "gamma gamma": "g g",
    "chi chi": "x x",
    "e e": "e e",
    "mu mu": "mu mu",
    "tau tau": "tau tau",
    "pi+ pi- pi0": "pi pi pi0",
    "pi0 pi0 pi0": "pi0 pi0 pi0",
    "pi pi gamma": "pi pi g",
    "omega gamma": "omega g",
    "phi gamma": "phi g",
}
_LEPTONS = ("e", "mu", "tau")
_QUARKS = ("u", "d", "s", "c", "b", "t")
_NARROW_RATIO = 1e-3
_MIN_OVERLAP_DIFFERENCE = 0.1


def _contract(response: np.ndarray, cut: np.ndarray) -> np.ndarray:
    value = np.einsum("...i,...ij,...j->...", response.conj(), cut, response).real
    # A PSD Gram contraction can round just below zero at a cancellation.
    return np.maximum(value, 0.0)


@dataclass(frozen=True, kw_only=True)
class GenericSourceRates:
    """Assemble exclusive source rates and physically resolved decay widths.

    Parameters
    ----------
    source : PseudoScalarSource
        Immutable signed source card. Masses, scale and width override use MeV.
    anomaly_mass : float or None
        Required positive m0 (MeV) for hadronic cards; no fitted eta-prime mass
        is inferred. The source mediator mass remains a bare action parameter.
    allow_lo_extrapolation : bool, optional
        Explicitly request the indicative unaltered three-pion LO action above
        600 MeV, through 1100 MeV for HLS. This is not validated precision ChPT.
    canonical_representation : bool, optional
        Select the card's representative or its explicit Q_a rotation. Every
        extra cut uses the resulting local spurions and field coordinates.

    project_qcd_pion : bool, optional
        Project every external neutral pion onto the lightest QCD-only neutral
        mode. This is a narrow/common-mass/leading-isospin approximation;
        finite-isospin representative covariance has O((mu-md)^2) residuals.
        False retains the exactly covariant bare pi3 amplitudes and guards
        physical hadronic decay branching above its threshold.

    Notes
    -----
    Pure lepton/contact cards use an isolated fixed-width Breit-Wigner. Its
    optional override replaces only the propagator's width; physical decay
    partial widths and branching fractions remain independently calculated.
    Thus no unknown decay channel or optical identity is inferred from an
    override. Coherent overrides are rejected: a physical positive channel
    cut, including its energy dependence and common basis, is required there.

    Coherent photon, lepton, three-pion and radiative cuts enter one inverse.
    ChPT pi-pi-gamma uses the matched pointlike WZW limit; HLS uses contact plus
    coherent rho exchange and separate omega/phi gamma. The common three-pion
    external mass is sqrt(B0*(mu+md)), with bare pi3 as the neutral external
    field. HLS radiative cuts retain the provider's physical charged-pion and
    vector masses. Exact finite-isospin neutral-pion LSZ corrections remain unavailable.
    Inclusive requests stop at missing mixed-mode pairs or higher multiplicity;
    resolved exclusive rates are not evidence of complete hadronic coverage.
    """

    source: PseudoScalarSource
    anomaly_mass: float | None = None
    allow_lo_extrapolation: bool = False
    canonical_representation: bool = True
    project_qcd_pion: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.source, PseudoScalarSource):
            raise ValueError("source must be a PseudoScalarSource.")
        for name in (
            "allow_lo_extrapolation",
            "canonical_representation",
            "project_qcd_pion",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be boolean.")
        if self.is_coherent:
            if self.source.width_override_mev is not None:
                raise ValueError(
                    "Coherent width overrides need a physical positive common-basis cut; "
                    "an isolated fixed width is not such a prescription."
                )
            if self.anomaly_mass is None:
                raise ValueError(
                    "A coherent source requires an explicit anomaly_mass in MeV."
                )
            # Validate the local action before exposing any derived observable.
            _ = self.neutral_system

    @cached_property
    def is_coherent(self) -> bool:
        """Whether light/heavy quark or gluon matching requires the neutral action."""
        return bool(
            self.source.c_g
            or any(self.source.g_f[q] or self.source.c_f[q] for q in _QUARKS)
        )

    @cached_property
    def neutral_system(self) -> CoherentFlavorSystem | None:
        """Return the shared local neutral action, or None for the isolated sector."""
        if not self.is_coherent:
            return None
        return CoherentFlavorSystem(
            source=self.source,
            anomaly_mass=self.anomaly_mass,
            canonical_representation=self.canonical_representation,
        )

    @cached_property
    def three_pion(self) -> FlavorThreePionCuts | None:
        """Return the bare common-mass provider in exactly the neutral basis."""
        system = self.neutral_system
        if system is None:
            return None
        matched = system.local_chiral_source
        masses = system.light_quark_masses
        return FlavorThreePionCuts(
            axial=matched.axial,
            pseudoscalar=matched.density,
            condensate=system.condensate,
            decay_constant=system.decay_constant,
            pion_mass=float(np.sqrt(system.condensate * sum(masses[:2]))),
            light_masses=tuple(masses),
            allow_lo_extrapolation=self.allow_lo_extrapolation,
            neutral_pion_vector=tuple(self.qcd_pion_vector),
        )

    @cached_property
    def qcd_pion_vector(self) -> np.ndarray:
        """Return the chosen neutral final generator in (pi3,eta8,eta0) order."""
        if not self.project_qcd_pion:
            return np.array([1.0, 0.0, 0.0])
        if not self.is_coherent:
            raise ValueError("A QCD pion generator requires the coherent action.")
        _, vectors = np.linalg.eigh(self.neutral_system.mass_matrix[1:, 1:])
        pion = vectors[:, 0]
        return pion if pion[0] >= 0 else -pion

    @cached_property
    def radiative_vertices(self) -> _radiative.ChiralRadiativeVertices | None:
        """Return bare HLS columns [A,-T3/f,-T8/f,-T0/f], without a propagator."""
        system = self.neutral_system
        if system is None:
            return None
        return _radiative.ChiralRadiativeVertices(
            flavor_columns=tuple(map(tuple, system.hls_flavor_columns)),
            decay_constant=system.decay_constant,
            pion_mass=(
                parameters.charged_pion_mass
                if self.source.theory == "hls"
                else self.three_pion.pion_mass
            ),
        )

    def _energies(self, q: ArrayLike) -> np.ndarray:
        energy = _nonnegative(q, "q")
        if self.is_coherent:
            maximum = min(
                self.neutral_system.maximum_energy, self.three_pion.max_energy
            )
            if np.any(energy > maximum):
                raise ValueError(
                    f"The common neutral/three-pion inverse is available only through {maximum:g} MeV; "
                    "missing absorption cannot be replaced by zero."
                )
        return energy

    def pion_form_factor(self, q: float, t: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Return the outgoing-conjugate pi-pi-gamma optical column in MeV^-3.

        q uses MeV, t MeV^2 and z is an angle cosine. ChPT is the pointlike
        matched limit BW=-1/mrho^2, mrho^2=2g^2f^2 of the HLS amplitude:
        outgoing b=-e*d_u/(2pi^2f^2). No extra rho-gamma rate belongs in totals.
        """
        if not self.is_coherent:
            raise ValueError("An isolated source has no hadronic vertex provider.")
        energy = self._energies(q)
        if energy.ndim:
            raise ValueError("A radiative form factor requires scalar q in MeV.")
        t, z = np.broadcast_arrays(_nonnegative(t, "t"), _real(z, "z"))
        if np.any(abs(z) > 1):
            raise ValueError("z must lie between -1 and 1.")
        if q <= 2 * self.radiative_vertices.pion_mass:
            return np.zeros(t.shape + (4,), dtype=complex)
        if np.any((t < 4 * self.radiative_vertices.pion_mass**2) | (t > q * q)):
            raise ValueError("t must lie in the physical dipion interval.")
        if self.source.theory == "hls":
            return self.radiative_vertices.pion_form_factor(q, t, z)
        columns = self.neutral_system.hls_flavor_columns
        amplitude = (
            -np.sqrt(4 * np.pi * parameters.alpha_em)
            * columns[:, 0]
            / (2 * np.pi**2 * self.neutral_system.decay_constant**2)
        )
        return np.broadcast_to(
            amplitude, np.broadcast_shapes(t.shape, z.shape) + (4,)
        ).conj()

    def additional_cuts(self, q: ArrayLike) -> dict[str, np.ndarray]:
        """Return amputated hadronic cuts in MeV^2 in the selected four-field basis."""
        energy = self._energies(q)
        if not self.is_coherent:
            return {}
        cuts = self.three_pion.cut_matrices(energy)
        radiative = np.zeros(energy.shape + (4, 4), dtype=complex)
        vectors = {
            name: np.zeros_like(radiative) for name in ("omega gamma", "phi gamma")
        }
        for index in np.ndindex(energy.shape):
            value = float(energy[index])
            radiative[index] = _radiative.pipi_gamma_cut(
                value,
                self.pion_form_factor,
                pion_mass=self.radiative_vertices.pion_mass,
            )
            if self.source.theory == "hls":
                for name, cut in self.radiative_vertices.vector_cuts(value).items():
                    vectors[name][index] = cut
        cuts["pi pi gamma"] = radiative
        if self.source.theory == "hls":
            cuts.update(vectors)
        return cuts

    def cut_matrices(self, q: ArrayLike) -> dict[str, np.ndarray]:
        """Return named physical cuts B_F(q) in MeV^2, including invisible x x.

        Arrays preserve q.shape followed by (1,1) or (4,4). These are physical
        resolved absorptive cuts even when an isolated propagator override is
        present. They include no initial spin or Dirac population factor.
        """
        energy = self._energies(q)
        if self.is_coherent:
            cuts = self.neutral_system.cut_matrices(
                energy, additional_cuts=self.additional_cuts(energy)
            )
            return {_LABELS[name]: cut for name, cut in cuts.items()}
        h = regular_photon_amplitude(self.source, energy)
        cuts = {"g g": energy**4 * abs(h) ** 2 / (64 * np.pi)}
        effective = effective_fermion_couplings(self.source)
        for flavor in _LEPTONS:
            cuts[f"{flavor} {flavor}"] = (
                energy**2
                * _beta(energy, np.asarray(parameters.standard_model_masses[flavor]))
                * effective[flavor] ** 2
                / (8 * np.pi)
            )
        cuts["x x"] = energy * _mixed_cp.dark_width(
            energy,
            self.source.dm_mass_mev,
            self.source.g_s,
            self.source.g_p,
        )
        return {name: np.asarray(cut)[..., None, None] for name, cut in cuts.items()}

    def unit_response(self, q: ArrayLike) -> np.ndarray:
        """Return K^-1 e_a in MeV^-2, retaining its conditional complex phase.

        Shape is q.shape+(1,) for isolated cards or q.shape+(4,) for coherent
        cards. The same response and bare providers determine conditional
        three-pion marginals and radiative event weights in the yield adapter.
        """
        energy = self._energies(q)
        if self.is_coherent:
            return self.neutral_system.unit_response(
                energy, additional_cuts=self.additional_cuts(energy)
            )
        width = self.propagator_width()
        mass = self.source.mediator_mass_mev
        denominator = (energy - mass) * (energy + mass) + 1j * mass * width
        if np.any(denominator == 0):
            raise ValueError(
                "The isolated unit response has an undamped singular pole."
            )
        return (1 / denominator)[..., None]

    def physical_widths(self) -> dict[str, float]:
        """Return mediator-like physical resolved partial widths and total in MeV.

        Isolated widths use q=ma and exclude any propagator-only override.
        Coherent widths project the selected separated narrow real mode.
        Hadronic widths require the explicit common-mass/leading-isospin QCD
        pion option in the fixed canonical no-mass-mixing chart. Other charts
        remain diagnostics because their O(isospin^2) residual can be enhanced
        in suppressed channels. Exact complex poles, fitted widths and exact
        finite-isospin LSZ matching are not supplied.
        """
        if not self.is_coherent:
            mass = self.source.mediator_mass_mev
            widths = {
                name: float(cut[0, 0].real / mass)
                for name, cut in self.cut_matrices(mass).items()
            }
        else:
            modes = self.narrow_modes()
            overlap = abs(modes.vectors[0])
            index = int(np.argmax(overlap))
            if (
                np.partition(overlap, -2)[-1] - np.partition(overlap, -2)[-2]
                < _MIN_OVERLAP_DIFFERENCE
            ):
                raise ValueError("The mediator-like real mode is ambiguous.")
            if not modes.in_domain[index]:
                raise ValueError(
                    "The mediator-like mode width is outside the common provider domain."
                )
            mass = modes.masses[index]
            if mass > 4 * self.three_pion.pion_mass:
                raise ValueError(
                    "Physical decay branching omits higher-multiplicity hadronic widths."
                )
            if (
                mass > self.three_pion.threshold
                and self.project_qcd_pion
                and (
                    not self.canonical_representation
                    or self.source.representative != "no-mass-mixing"
                )
            ):
                raise ValueError(
                    "Physical projected widths use the fixed canonical no-mass-mixing chart; "
                    "other charts are truncation diagnostics only."
                )
            if mass > self.three_pion.threshold and not self.project_qcd_pion:
                raise ValueError(
                    "Physical hadronic mode widths require the external-pion LSZ projection; "
                    "narrow_modes exposes resolved bare-pion estimates only."
                )
            widths = {
                name: float(values[index])
                for name, values in modes.partial_widths.items()
            }
            total = sum(widths.values())
            distances = abs(modes.masses - mass)
            distances[index] = np.inf
            if total / mass >= _NARROW_RATIO or np.min(distances) <= 10 * total:
                raise ValueError(
                    "Physical decay branching requires separated narrow real modes."
                )
        widths["total"] = sum(widths.values())
        return widths

    def decay_branching_fractions(self) -> dict[str, float]:
        """Return physical decay probabilities, retaining x x in the denominator."""
        widths = self.physical_widths()
        total = widths.pop("total")
        return {name: width / total if total else 0.0 for name, width in widths.items()}

    def propagator_width(self) -> float:
        """Return the isolated fixed propagator width in MeV; overrides affect no decay BF."""
        if self.is_coherent:
            raise ValueError("A coherent matrix has no single fixed propagator width.")
        if self.source.width_override_mev is not None:
            return self.source.width_override_mev
        return self.physical_widths()["total"]

    def narrow_modes(self) -> NarrowNeutralModes:
        """Return generalized modes and resolved m-iGamma/2 estimates in MeV.

        Unsupported mode widths/poles are NaN and in_domain=False. Supported
        values are real-axis narrow-width projections, not exact complex poles.
        """
        if not self.is_coherent:
            raise ValueError(
                "Isolated resonance metadata uses its fixed propagator width."
            )
        squares, vectors = eigh(
            self.neutral_system.mass_matrix, self.neutral_system.kinetic_matrix
        )
        masses = np.sqrt(squares)
        names = self.cut_matrices(0.0)
        widths = {name: np.full(4, np.nan) for name in names}
        supported = np.zeros(4, dtype=bool)
        maximum = min(self.neutral_system.maximum_energy, self.three_pion.max_energy)
        domain = masses <= maximum
        for flavor in ("c", "b", "t"):
            if self.source.g_f[flavor] or self.source.c_f[flavor]:
                domain &= masses < 2 * parameters.standard_model_masses[flavor]
        for index in np.flatnonzero(domain):
            mass = masses[index]
            cuts = self.cut_matrices(float(mass))
            supported[index] = True
            mode = vectors[:, index]
            for name, cut in cuts.items():
                if name == "g g":
                    # Contract before squaring to preserve suppressed photon widths.
                    amplitude = self.neutral_system.photon_couplings(mass) @ mode
                    widths[name][index] = mass**3 * abs(amplitude) ** 2 / (64 * np.pi)
                else:
                    widths[name][index] = float(_contract(mode, cut) / mass)
        poles = masses.astype(complex) - 0.5j * sum(widths.values())
        return NarrowNeutralModes(masses, vectors, widths, poles, supported)

    def s_channel_rates(self, q: ArrayLike) -> dict[str, ArrayLike]:
        """Return resolved s-channel Møller rates in MeV^-2, without pair evaluation.

        q is a nonnegative CM energy in MeV and vectorizes. This exclusive
        sector includes its own physical cuts and propagator guards, with
        neither a completeness claim nor a t/u pair-kinematics dependency.
        """
        energy = _nonnegative(q, "q")
        channels = ["g g", "e e", "mu mu", "tau tau"]
        if self.is_coherent:
            channels += ["pi pi pi0", "pi0 pi0 pi0", "pi pi g"]
            if self.source.theory == "hls":
                channels += ["omega g", "phi g"]
        rates = {name: np.zeros_like(energy) for name in channels}
        active = (energy >= 2 * self.source.dm_mass_mev) & bool(
            self.source.g_s or self.source.g_p
        )
        if np.any(active):
            selected = self._energies(energy[active])
            if self.is_coherent:
                additional = self.additional_cuts(selected)
                cuts = {
                    _LABELS[name]: cut
                    for name, cut in self.neutral_system.cut_matrices(
                        selected, additional_cuts=additional
                    ).items()
                    if name != "gamma gamma"
                }
                response = self.neutral_system.unit_response(
                    selected, additional_cuts=additional
                )
                rates["g g"][active] = self.neutral_system.photon_rate(
                    selected, additional_cuts=additional
                )
            else:
                cuts = self.cut_matrices(selected)
                response = self.unit_response(selected)
            density = _mixed_cp.incoming_density(
                selected, self.source.dm_mass_mev, self.source.g_s, self.source.g_p
            )
            factor = 2 * np.asarray(density) / selected**2
            for name, cut in cuts.items():
                if name != "x x":
                    rates[name][active] = factor * _contract(response, cut)
        return {name: _result(value) for name, value in rates.items()}

    def isolated_pair_rate(self, q: ArrayLike) -> ArrayLike:
        """Return isolated identical-aa t/u Møller rates in MeV^-2.

        q is a nonnegative CM energy in MeV and vectorizes. No s-channel
        propagator or width is evaluated. Coherent physical-mode pairs
        require their separate projected-coupling prescription.
        """
        if self.is_coherent:
            raise ValueError("The isolated pair kernel cannot select coherent modes.")
        if self.source.g_s == 0:
            return _pair.annihilation_rate(
                q,
                self.source.dm_mass_mev,
                self.source.mediator_mass_mev,
                self.source.g_p,
            )
        return _mixed_cp.pair_annihilation_rate(
            q,
            self.source.dm_mass_mev,
            self.source.mediator_mass_mev,
            self.source.g_s,
            self.source.g_p,
        )

    def annihilation_rates(
        self,
        q: ArrayLike,
        *,
        require_complete: bool = True,
    ) -> dict[str, ArrayLike]:
        """Return per-pair resolved rates and optionally their total, in MeV^-2.

        q is a nonnegative CM energy in MeV and vectorizes. Complete requests
        reject missing active physical-mode pairs and higher multiplicities.
        Resolved-only requests still evaluate both available rate sectors.
        """
        energy = _nonnegative(q, "q")
        active = (energy >= 2 * self.source.dm_mass_mev) & bool(
            self.source.g_s or self.source.g_p
        )
        if require_complete and np.any(active):
            self._require_complete(self._energies(energy[active]))
        rates = self.s_channel_rates(energy)
        if not self.is_coherent:
            rates["a a"] = self.isolated_pair_rate(energy)
        if require_complete:
            rates["total"] = sum(rates.values())
        return rates

    def _require_complete(self, energy: np.ndarray) -> None:
        if self.is_coherent:
            masses, vectors = eigh(
                self.neutral_system.mass_matrix, self.neutral_system.kinetic_matrix
            )
            coupled = vectors[0] != 0
            threshold = 2 * np.sqrt(np.min(masses[coupled]))
            if np.any(energy > threshold):
                raise ValueError("Complete rates omit open mixed physical-mode pairs.")
            if np.any(energy > 4 * self.three_pion.pion_mass):
                raise ValueError(
                    "Complete rates omit open higher-multiplicity hadronic channels."
                )
        elif np.any(energy > 3 * self.source.mediator_mass_mev):
            raise ValueError("Complete rates omit open three-mediator production.")

    def annihilation_branching_fractions(self, q: ArrayLike) -> dict[str, ArrayLike]:
        """Return threshold-safe complete depletion fractions from Møller rates."""
        rates = self.annihilation_rates(q)
        total = np.asarray(rates.pop("total"))
        return {
            name: _result(
                np.divide(value, total, out=np.zeros_like(total), where=total != 0)
            )
            for name, value in rates.items()
        }

    def cross_sections(
        self, q: ArrayLike, *, require_complete: bool = True
    ) -> dict[str, ArrayLike]:
        """Return MeV^-2 cross sections with the stable exact-threshold Møller flux."""
        return {
            name: _mixed_cp.cross_section_from_rate(q, self.source.dm_mass_mev, value)
            for name, value in self.annihilation_rates(
                q, require_complete=require_complete
            ).items()
        }

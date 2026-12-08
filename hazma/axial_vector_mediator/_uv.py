"""Gauge-basis input cards and matched couplings for the axial mediator."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, fields

from hazma import parameters
from hazma._core import axial_vector_mediator as _uv
from hazma.form_factors.axial import AxialCurrent
from hazma.form_factors.axial._sources import _finite_real

from ._couplings import LeptonCouplings
from ._model import AxialVectorMediator

_Singlet = tuple[float, float]
_SM_GENERATIONS = 3
_Source = tuple[str, float, str]
_Matched = tuple[tuple[tuple[float, ...], ...], _Singlet]


def _reals(values: tuple[float, ...], length: int, name: str) -> tuple[float, ...]:
    try:
        values = tuple(values)
    except TypeError as exc:
        raise ValueError(f"{name} must contain {length} finite real entries.") from exc
    if len(values) != length:
        raise ValueError(f"{name} must contain {length} finite real entries.")
    return tuple(_finite_real(value, name) for value in values)


@dataclass(frozen=True, slots=True)
class GenerationCharges:
    """Dimensionless U(1)' charges of one electroweak generation.

    Parameters
    ----------
    quark_doublet, up, down : float
        Charges of Q_L, u_R and d_R.
    lepton_doublet, electron, neutrino : float
        Charges of L_L, e_R and the optional right-handed neutrino. Use zero
        when the latter is absent. The electron entry names the charged lepton
        in each generation.
    """

    quark_doublet: float
    up: float
    down: float
    lepton_doublet: float
    electron: float
    neutrino: float = 0.0

    def __post_init__(self) -> None:
        for field in fields(self):
            value = _finite_real(getattr(self, field.name), field.name)
            object.__setattr__(self, field.name, value)

    def _row(self) -> tuple[float, ...]:
        return tuple(getattr(self, field.name) for field in fields(self))

    @classmethod
    def from_vector_axial(
        cls, vector: tuple[float, ...], axial: tuple[float, ...]
    ) -> GenerationCharges:
        """Convert gauge-basis vector and axial charges to chiral charges.

        Parameters
        ----------
        vector, axial : tuple of float
            Four dimensionless charges in order (u, d, e, nu) with the
            gauge coupling factored out. The convention is
            z_L = z_V - z_A and z_R = z_V + z_A.

        Returns
        -------
        GenerationCharges
            A charge row suitable for anomaly reporting.

        Raises
        ------
        ValueError
            If the left charges disagree within an electroweak doublet.
        """
        return cls(
            *_uv.uv_from_vector_axial(
                _reals(vector, 4, "vector"), _reals(axial, 4, "axial")
            )
        )


@dataclass(frozen=True, slots=True)
class AnomalyReport:
    """Dimensionless U(1)' anomaly coefficients of the declared fermions.

    Parameters
    ----------
    su3_su3_x, su2_su2_x, y_y_x, y_x_x, x_x_x, gravity_x : float or None
        Anomalies in the all-left-handed convention, using fundamental
        Dynkin index 1/2 and Standard Model hypercharges. The anomaly
        calculation uses exact rational arithmetic on the supplied binary
        floats and exact Standard Model weights. Only an exactly zero sum
        certifies cancellation. Rounded decimal inputs can leave a tiny
        residual even when an intended analytic identity cancels. Named
        constructors evaluate their analytic charge basis before rounding
        derived charges, and still include all dark and spectator inputs.
        ``None`` marks an exact nonzero coefficient outside the nonzero
        finite floating-point range; it never certifies cancellation.
    """

    su3_su3_x: float | None
    su2_su2_x: float | None
    y_y_x: float | None
    y_x_x: float | None
    x_x_x: float | None
    gravity_x: float | None

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if value is not None:
                object.__setattr__(self, field.name, _finite_real(value, field.name))

    @property
    def is_anomaly_free(self) -> bool:
        """Whether all six dimensionless coefficients vanish."""
        return all(getattr(self, field.name) == 0.0 for field in fields(self))


@dataclass(frozen=True, slots=True)
class H1H2SBounds:
    """Tree-level bounds from the minimal phase-locking mass relation.

    Parameters
    ----------
    minimum_mediator_mass : float
        Lower mass bound in MeV. Zero if the phase-locking inequality fails.
    maximum_dark_axial : float
        Dimensionless upper bound on the magnitude of the dark axial coupling
        at the supplied mediator mass.
    within_mass_relation : bool
        Whether both inequalities hold. Saturation is the limit of zero
        singlet VEV. The report makes no statement about a scalar vacuum
        or masses and Yukawa couplings of additional particles.
    """

    minimum_mediator_mass: float
    maximum_dark_axial: float
    within_mass_relation: bool


def minimal_h1h2s_bounds(
    mediator_mass: float,
    quark_axial: float,
    dark_axial: float,
    *,
    electroweak_vev: float = parameters.vh,
) -> H1H2SBounds:
    r"""Evaluate the minimum phase-locking mass relation for a type-I card.

    Parameters
    ----------
    mediator_mass : float
        Physical mediator mass in MeV.
    quark_axial, dark_axial : float
        Dimensionless up-quark and dark axial couplings. The relation uses
        their magnitudes and requires a nonzero quark axial coupling.
    electroweak_vev : float
        Total electroweak doublet VEV in MeV.

    Returns
    -------
    H1H2SBounds
        The inequalities from :math:`\mu S H_1^\dagger H_2`, with
        :math:`|g_A^\chi|>|g_A^u|` for finite, nonzero doublet VEVs.
    """
    mass = _finite_real(mediator_mass, "mediator_mass", positive=True)
    quark = _finite_real(quark_axial, "quark_axial")
    dark = _finite_real(dark_axial, "dark_axial")
    vev = _finite_real(electroweak_vev, "electroweak_vev", positive=True)
    if quark == 0.0:
        raise ValueError("quark_axial must be nonzero for the minimal mass relation.")
    lower, upper, within = _uv.uv_h1h2s_bounds(mass, quark, dark, vev)
    return H1H2SBounds(
        _finite_real(lower, "minimum_mediator_mass"),
        _finite_real(upper, "maximum_dark_axial"),
        within,
    )


def _anomaly_report(  # noqa: PLR0913 - generic rows or a named analytic charge basis
    rows: tuple[tuple[float, ...], ...],
    dark: _Singlet,
    spectators: tuple[_Singlet, ...],
    strict: bool,
    *,
    hypercharge_basis: tuple[float, float] | None = None,
    single_doublet_basis: tuple[float, float, float] | None = None,
) -> AnomalyReport:
    if not isinstance(strict, bool):
        raise ValueError("strict must be a boolean.")
    report = AnomalyReport(
        *_uv.uv_anomalies(
            rows,
            (dark, *spectators),
            hypercharge_basis=hypercharge_basis,
            single_doublet_basis=single_doublet_basis,
        )
    )
    if report.is_anomaly_free:
        return report
    coefficients = tuple(getattr(report, field.name) for field in fields(report))
    issue = (
        "Anomalous U(1)' charge assignment for the supplied binary values"
        if any(value is not None and value != 0.0 for value in coefficients)
        else "U(1)' anomaly cancellation could not be verified"
    )
    message = f"{issue}: {report!r}."
    if None in coefficients:
        message += (
            " Exact nonzero coefficients outside the float range are shown as None."
        )
    if strict:
        raise ValueError(message)
    warnings.warn(message, UserWarning, stacklevel=4)
    return report


def _matched_card(  # noqa: PLR0913 - separate matching output and diagnostics
    mediator_mass: float,
    matched: _Matched,
    report: AnomalyReport,
    source: _Source,
    completion: str,
    *,
    photon_kinetic_mixing: float | None = None,
) -> UVModelCard:
    (first, second, third), (gvxx, gaxx) = matched
    qcd_scheme, scale_mev, provenance = source
    return UVModelCard(
        mediator_mass=mediator_mass,
        dark_vector=gvxx,
        dark_axial=gaxx,
        quark_vector=(first[0], first[2], second[2]),
        quarks=AxialCurrent(
            first[1],
            first[3],
            second[3],
            qcd_scheme=qcd_scheme,
            scale_mev=scale_mev,
            provenance=provenance,
        ),
        leptons=LeptonCouplings(
            gvee=first[4],
            gaee=first[5],
            gvmumu=second[4],
            gamumu=second[5],
            gvtautau=third[4],
            gatautau=third[5],
            gnue=first[6],
            gnumu=second[6],
            gnutau=third[6],
        ),
        charm_axial=second[1],
        anomaly_report=report,
        completion=completion,
        photon_kinetic_mixing=photon_kinetic_mixing,
    )


def _charge_card(  # noqa: PLR0913 - matching and anomaly inputs describe distinct systems
    generations: tuple[GenerationCharges, ...],
    dark_charges: _Singlet,
    spectators: tuple[_Singlet, ...],
    source: _Source,
    completion: str,
    *,
    gauge_coupling: float,
    kinetic_mixing: float,
    doublet_average: float,
    mediator_mass: float,
    strict: bool,
    single_doublet: bool = False,
    hypercharge_basis: tuple[float, float] | None = None,
    single_doublet_basis: tuple[float, float, float] | None = None,
) -> UVModelCard:
    if len(generations) != _SM_GENERATIONS or any(
        not isinstance(gen, GenerationCharges) for gen in generations
    ):
        raise ValueError("generations must contain three GenerationCharges rows.")
    rows = tuple(gen._row() for gen in generations)
    dark = _reals(dark_charges, 2, "dark_charges")
    spectators = tuple(_reals(row, 2, "spectator charges") for row in spectators)
    coupling = _finite_real(gauge_coupling, "gauge_coupling", positive=True)
    epsilon = _finite_real(kinetic_mixing, "kinetic_mixing")
    average = _finite_real(doublet_average, "doublet_average")
    mass = _finite_real(mediator_mass, "mediator_mass", positive=True)
    if abs(epsilon) >= 1.0:
        raise ValueError("kinetic_mixing must have magnitude below one.")
    if mass >= parameters.zboson_mass:
        raise ValueError("mediator_mass must be below the unmixed Z mass.")
    report = _anomaly_report(
        rows,
        dark,
        spectators,
        strict,
        hypercharge_basis=hypercharge_basis,
        single_doublet_basis=single_doublet_basis,
    )
    matched = _uv.uv_match_neutral(
        rows,
        dark,
        (coupling, epsilon, average, mass),
        (parameters.zboson_mass, parameters.alpha_em, parameters.sin_theta_weak_sqrd),
        single_doublet,
    )
    return _matched_card(mass, matched, report, source, completion)


@dataclass(frozen=True, slots=True, kw_only=True)
class UVModelCard:
    r"""Immutable matched couplings and UV diagnostics for the axial mediator.

    Parameters
    ----------
    mediator_mass : float
        Physical mediator mass in MeV.
    dark_vector, dark_axial : float
        Dimensionless physical couplings of the Dirac dark fermion.
    quark_vector : tuple of float
        Light vector couplings in order (u, d, s), dimensionless.
    quarks : AxialCurrent
        Light axial couplings with declared QCD metadata.
    leptons : LeptonCouplings
        Charged-lepton and active left-handed neutrino couplings.
    charm_axial : float
        Dimensionless charm axial coupling for the photon triangle.
    anomaly_report : AnomalyReport
        Gauge-basis charges enter through the report.
    completion : str
        Name of the charge assignment or matching prescription.
    photon_kinetic_mixing : float or None
        Dimensionless photon-loop parameter :math:`\epsilon_\gamma` at the
        mediator pole in the secluded card. The induced current has
        :math:`g_V^f=-e\epsilon_\gamma Q_f`. For the same light electromagnetic
        current, this corresponds to
        :math:`\epsilon_\gamma\simeq-\epsilon_B\cos\theta_W` in the
        hypercharge-mixing convention of :meth:`from_charges`.

    Notes
    -----
    The matching is tree level except for the declared secluded photon loop.
    Only active left-handed neutrinos enter the low-energy model. Its
    computed widths assume sterile fermions and spectators are too heavy
    to appear as mediator decay products. Anomaly cancellation alone
    supplies no spectator masses or scalar dynamics.
    """

    mediator_mass: float
    dark_vector: float
    dark_axial: float
    quark_vector: tuple[float, float, float]
    quarks: AxialCurrent
    leptons: LeptonCouplings
    charm_axial: float
    anomaly_report: AnomalyReport
    completion: str
    photon_kinetic_mixing: float | None = None

    def __post_init__(self) -> None:
        for name in ("mediator_mass", "dark_vector", "dark_axial", "charm_axial"):
            value = _finite_real(
                getattr(self, name), name, positive=name == "mediator_mass"
            )
            object.__setattr__(self, name, value)
        object.__setattr__(
            self, "quark_vector", _reals(self.quark_vector, 3, "quark_vector")
        )
        if self.photon_kinetic_mixing is not None:
            value = _finite_real(self.photon_kinetic_mixing, "photon_kinetic_mixing")
            object.__setattr__(self, "photon_kinetic_mixing", value)
        for name, expected in (
            ("quarks", AxialCurrent),
            ("leptons", LeptonCouplings),
            ("anomaly_report", AnomalyReport),
        ):
            if not isinstance(getattr(self, name), expected):
                raise ValueError(f"{name} must be a {expected.__name__}.")
        if not isinstance(self.completion, str) or not self.completion.strip():
            raise ValueError("completion must be a nonempty string.")

    @staticmethod
    def from_charges(  # noqa: PLR0913 - independent model card fields
        *,
        generations: tuple[GenerationCharges, GenerationCharges, GenerationCharges],
        gauge_coupling: float,
        mediator_mass: float,
        qcd_scheme: str,
        scale_mev: float,
        provenance: str,
        dark_charges: _Singlet = (0.0, 0.0),
        spectators: tuple[_Singlet, ...] = (),
        kinetic_mixing: float = 0.0,
        doublet_average: float = 0.0,
        strict: bool = False,
    ) -> UVModelCard:
        r"""Match generic chiral charges, with an explicit anomaly report.

        Parameters
        ----------
        generations : tuple of GenerationCharges
            Exactly three gauge-basis charge rows in generation order.
            Each supplied float is treated as an exact binary rational for
            the anomaly sum; rounded analytic identities may not cancel.
        gauge_coupling : float
            Positive dimensionless U(1)' coupling.
        mediator_mass : float
            Physical light-state mass in MeV, below the unmixed Z mass.
        qcd_scheme, provenance : str
            Declared scheme and provenance for the light axial current.
        scale_mev : float
            Declared QCD current scale in MeV. Matching does not run it.
        dark_charges, spectators : tuple
            Dimensionless (left, right) charges of the dark fermion and
            a sequence of such pairs for SM-neutral Dirac spectators.
        kinetic_mixing : float
            Dimensionless :math:`\epsilon_B` in
            :math:`-\epsilon_B B_{\mu\nu}X^{\mu\nu}/2`, with magnitude below
            one. The unmixed interactions are :math:`-g_Y Y B_\mu J^\mu`
            and :math:`+g'z X_\mu J^\mu`. The electromagnetic term for a
            light mediator is :math:`+e\epsilon_B\cos\theta_W Q_f`.
        doublet_average : float
            Dimensionless VEV-squared-weighted doublet gauge charge.
        strict : bool
            Raise for nonzero anomaly sums of the supplied binary inputs,
            including coefficients outside the float range. The default
            emits a warning; no tolerance certifies cancellation.

        Returns
        -------
        UVModelCard
            Couplings of the lighter neutral mass eigenstate.
        """
        return _charge_card(
            generations,
            dark_charges,
            spectators,
            (qcd_scheme, scale_mev, provenance),
            "generic U(1)'",
            gauge_coupling=gauge_coupling,
            kinetic_mixing=kinetic_mixing,
            doublet_average=doublet_average,
            mediator_mass=mediator_mass,
            strict=strict,
        )

    @staticmethod
    def single_doublet(  # noqa: PLR0913 - independent model card fields
        *,
        quark_doublet_charge: float,
        lepton_doublet_charge: float,
        higgs_charge: float,
        gauge_coupling: float,
        mediator_mass: float,
        qcd_scheme: str,
        scale_mev: float,
        dark_charges: _Singlet = (0.0, 0.0),
        spectators: tuple[_Singlet, ...] = (),
        kinetic_mixing: float = 0.0,
        strict: bool = False,
    ) -> UVModelCard:
        r"""Match universal Yukawa-invariant charges for a single Higgs doublet.

        Parameters
        ----------
        quark_doublet_charge, lepton_doublet_charge, higgs_charge : float
            Dimensionless gauge charges of Q_L, L_L, and the Higgs doublet.
            The Yukawa-invariant right-handed neutrino enters the anomaly
            report with charge equal to the sum of the lepton-doublet and
            Higgs charges.
        gauge_coupling, mediator_mass, qcd_scheme, scale_mev : float or str
            As in :meth:`from_charges`. Both mass and scale are in MeV.
        dark_charges, spectators, kinetic_mixing, strict
            As in :meth:`from_charges`.

        Returns
        -------
        UVModelCard
            The visible axial couplings include the surviving term scaling
            as :math:`M_{Z'}^2/M_Z^2` for a light mediator.
        """
        zq = _finite_real(quark_doublet_charge, "quark_doublet_charge")
        zl = _finite_real(lepton_doublet_charge, "lepton_doublet_charge")
        zh = _finite_real(higgs_charge, "higgs_charge")
        generation = GenerationCharges(*_uv.uv_single_doublet_charges(zq, zl, zh))
        card = _charge_card(
            (generation,) * 3,
            dark_charges,
            spectators,
            (qcd_scheme, scale_mev, "Yukawa-invariant single-doublet U(1)'"),
            "single-doublet U(1)'",
            gauge_coupling=gauge_coupling,
            kinetic_mixing=kinetic_mixing,
            doublet_average=zh,
            mediator_mass=mediator_mass,
            strict=strict,
            single_doublet=True,
            single_doublet_basis=(zq, zl, zh),
        )
        warnings.warn(
            "A single Higgs doublet suppresses the light mediator's visible axial "
            "couplings by (M_Z'/M_Z)^2.",
            UserWarning,
            stacklevel=2,
        )
        return card

    @staticmethod
    def hypercharge_aligned(  # noqa: PLR0913 - independent model card fields
        *,
        gauge_coupling: float,
        mediator_mass: float,
        dark_axial: float,
        qcd_scheme: str,
        scale_mev: float,
        dark_vector: float = 0.0,
        higgs_charge: float = 1.0,
        b_minus_l_charge: float = 0.0,
    ) -> UVModelCard:
        """Match the hypercharge-aligned type-I two-doublet charge assignment.

        Parameters
        ----------
        gauge_coupling, mediator_mass, qcd_scheme, scale_mev : float or str
            As in :meth:`from_charges`. Both mass and scale are in MeV.
        dark_axial, dark_vector : float
            Dimensionless couplings of the Dirac dark fermion.
        higgs_charge, b_minus_l_charge : float
            Dimensionless charge of the Yukawa doublet and coefficient of
            B-L in the generation charges.

        Returns
        -------
        UVModelCard
            Includes three right-handed neutrinos and a dark Dirac spectator
            whose left and right charges are reversed. The second doublet
            cancels the VEV-weighted charge. Tree kinetic mixing is zero.
        """
        g = _finite_real(gauge_coupling, "gauge_coupling", positive=True)
        z_h = _finite_real(higgs_charge, "higgs_charge")
        z_bl = _finite_real(b_minus_l_charge, "b_minus_l_charge")
        dark_v = _finite_real(dark_vector, "dark_vector")
        dark_a = _finite_real(dark_axial, "dark_axial")
        dark = _reals(_uv.uv_singlet_charges(dark_v, dark_a, g), 2, "dark charges")
        generation = GenerationCharges(*_uv.uv_hypercharge_charges(z_h, z_bl))
        name = "hypercharge-aligned type-I 2HDM"
        return _charge_card(
            (generation,) * 3,
            dark,
            (dark[::-1],),
            (qcd_scheme, scale_mev, name),
            name,
            gauge_coupling=g,
            kinetic_mixing=0.0,
            doublet_average=0.0,
            mediator_mass=mediator_mass,
            strict=True,
            hypercharge_basis=(z_h, z_bl),
        )

    @staticmethod
    def secluded_lmu_ltau(
        *,
        mediator_mass: float,
        visible_coupling: float,
        dark_axial: float,
        qcd_scheme: str,
        scale_mev: float,
    ) -> UVModelCard:
        """Match the secluded L-mu minus L-tau card at its mediator pole.

        Parameters
        ----------
        mediator_mass : float
            Mediator mass in MeV, below twice the muon mass.
        visible_coupling, dark_axial : float
            Dimensionless positive L-mu minus L-tau gauge coupling and signed
            axial dark coupling. The dark vector coupling is zero.
        qcd_scheme : str
            Scheme for the light axial current.
        scale_mev : float
            Declared QCD current scale in MeV.

        Returns
        -------
        UVModelCard
            Includes the real muon-minus-tau photon loop with zero independent
            UV contact, and charges of three right-handed neutrinos and a
            reversed-charge dark Dirac spectator in the anomaly report.
        """
        mass = _finite_real(mediator_mass, "mediator_mass", positive=True)
        g = _finite_real(visible_coupling, "visible_coupling", positive=True)
        axial = _finite_real(dark_axial, "dark_axial")
        if mass >= 2.0 * parameters.muon_mass:
            raise ValueError("mediator_mass must be below twice the muon mass.")
        epsilon, visible = _uv.uv_secluded_mixing(
            mass, g, (parameters.muon_mass, parameters.tau_mass, parameters.alpha_em)
        )
        zero = (0.0, 0.0, 0.0)
        rows = (zero * 2, (*zero, 1.0, 1.0, 1.0), (*zero, -1.0, -1.0, -1.0))
        dark = _reals(_uv.uv_singlet_charges(0.0, axial, g), 2, "dark charges")
        report = _anomaly_report(rows, dark, (dark[::-1],), True)
        name = "secluded L-mu minus L-tau"
        return _matched_card(
            mass,
            (visible, (0.0, axial)),
            report,
            (qcd_scheme, scale_mev, name),
            name,
            photon_kinetic_mixing=epsilon,
        )

    def build_model(
        self, mx: float, *, theory: str, width: float | None = None
    ) -> AxialVectorMediator:
        """Build a low-energy model with the card's fixed matched couplings.

        Parameters
        ----------
        mx : float
            Dark fermion mass in MeV.
        theory : {"chpt", "rcht"}
            Hadronic calculation used by :class:`AxialVectorMediator`.
        width : float or None
            Optional total-width override in MeV. Supply a width when the
            hadronic theory cannot compute a complete width at the mediator
            mass or the UV spectrum contains additional open decays. The
            override sets only the propagator width. Partial widths and
            annihilation totals retain their domain checks.

        Returns
        -------
        AxialVectorMediator
            Mutable model with a snapshot of the matched couplings.
        """
        gvuu, gvdd, gvss = self.quark_vector
        return AxialVectorMediator(
            mx=mx,
            mv=self.mediator_mass,
            gvxx=self.dark_vector,
            gaxx=self.dark_axial,
            gvuu=gvuu,
            gvdd=gvdd,
            gvss=gvss,
            quarks=self.quarks,
            leptons=self.leptons,
            gacc=self.charm_axial,
            theory=theory,
            width=width,
        )

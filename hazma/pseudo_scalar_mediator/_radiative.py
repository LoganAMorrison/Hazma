r"""Private radiative Gram cuts and a declared LO ChPT/HLS vertex binding.

All energies use MeV. An optical column ``h`` defines ``B=1/2 int h h†``
after polarization sums, and projects a source response as ``h† y``.
Thus the outgoing vertex coefficient is ``h.conj()``. This convention
matters for complex rho exchange. No pseudoscalar propagator, mixing angle,
initial coupling or fixed total width belongs in these columns.

See Balkin et al., arXiv:2506.15637, sections 3 and 5.1-5.2, and
``projects/pseudo-scalar-mediator/references/radiative-cuts.md``. These
exclusive providers do not establish inclusive hadronic coverage.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss

from hazma import parameters
from hazma.form_factors.vector._utils import gamma_p

from ._rates import ArrayLike, _nonnegative, _real

FormFactor = Callable[[float, np.ndarray, np.ndarray], np.ndarray]
_MIN_ORDER = 8


def _column(value: np.ndarray, name: str = "h") -> np.ndarray:
    result = np.asarray(value, dtype=complex)
    if result.ndim == 0 or result.shape[-1] == 0:
        raise ValueError(f"{name} must have a nonempty final component axis.")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite.")
    return result


def _outer(h: np.ndarray) -> np.ndarray:
    return h[..., :, None] * h[..., None, :].conj()


def vector_gamma_cut(q: ArrayLike, mass: float, h: np.ndarray) -> np.ndarray:
    r"""Return the distinguishable ``V gamma`` Gram cut in MeV².

    ``q`` and the nonnegative vector ``mass`` use MeV; the last axis of ``h``
    labels bare fields. Its entries have units MeV^-1 and multiply
    ``epsilon(e_V,e_gamma,p_V,k)`` in the optical column. The result has
    shape ``broadcast(q,h[...,0]).shape+(n,n)`` and is
    ``(q²-mass²)³ h h†/(32 pi q²)`` above threshold, zero otherwise.
    Hence a single bare field has ``Gamma=B/q``. There is no identical-
    photon factor. The longitudinal vector polarization contributes zero.
    """
    energy = _nonnegative(q, "q")
    vector_mass = _nonnegative(mass, "mass")
    if vector_mass.ndim:
        raise ValueError("mass must be a scalar.")
    column = _column(h)
    shape = np.broadcast_shapes(energy.shape, column.shape[:-1])
    energy = np.broadcast_to(energy, shape)
    column = np.broadcast_to(column, shape + (column.shape[-1],))
    factor = np.zeros(shape)
    active = energy > vector_mass
    gap = (energy[active] - vector_mass) * (energy[active] + vector_mass)
    factor[active] = gap**3 / (32 * np.pi * energy[active] ** 2)
    return factor[..., None, None] * _outer(column)


def vector_gamma_energies(q: ArrayLike, mass: float) -> np.ndarray:
    """Return per-event ``(E_gamma,E_V)`` in MeV, shape ``q.shape+(2,)``.

    This is a two-body line prescription; closed conditional queries raise.
    The vector is transversely polarized, so its eventual decay fold must
    retain that spin density rather than assume an unpolarized vector.
    """
    energy = _nonnegative(q, "q")
    vector_mass = _nonnegative(mass, "mass")
    if vector_mass.ndim or np.any(energy <= vector_mass):
        raise ValueError("mass must be scalar and q must exceed mass.")
    photon = (energy - vector_mass) * (energy + vector_mass) / (2 * energy)
    return np.stack((photon, energy - photon), axis=-1)


def pipi_gamma_density(
    q: float, t: ArrayLike, z: ArrayLike, h: np.ndarray, *, pion_mass: float
) -> np.ndarray:
    r"""Return ``dB/(dt dz)`` in MeV^0, with ``t=(p+ + p-)²`` in MeV².

    The photon is massless and both pions have ``pion_mass`` in MeV.
    ``z`` is the cosine of the pi+-photon angle in the dipion rest frame.
    The column ``h(q,t,z)`` in MeV^-3 multiplies
    ``epsilon(e_gamma,k,p+,p-)``; it includes all contact/exchange terms.
    The last axis labels bare fields. The differential Gram factor is
    ``(q²-t)³ t beta³ (1-z²)/(8192 pi³ q²)``. There is no Bose factor.
    Points outside the physical Dalitz region have zero density.
    """
    energy = _scalar(q, "q", positive=False)
    mass = _scalar(pion_mass, "pion_mass", positive=False)
    t, z = np.broadcast_arrays(_nonnegative(t, "t"), _real(z, "z"))
    h = _column(h)
    shape = np.broadcast_shapes(t.shape, h.shape[:-1])
    factor = np.zeros(shape)
    t, z = np.broadcast_to(t, shape), np.broadcast_to(z, shape)
    active = (t > 4 * mass**2) & (t < energy**2) & (abs(z) < 1)
    if energy > 2 * mass:
        beta = np.sqrt((t[active] - 4 * mass**2) / t[active])
        factor[active] = (
            (energy**2 - t[active]) ** 3
            * t[active]
            * beta**3
            * (1 - z[active] ** 2)
            / (8192 * np.pi**3 * energy**2)
        )
    return factor[..., None, None] * _outer(h)


def _scalar(value: float, name: str, *, positive: bool = True) -> float:
    result = _real(value, name, positive=positive)
    if result.ndim or (not positive and result < 0):
        raise ValueError(f"{name} must be a nonnegative scalar.")
    return float(result)


def _dalitz_nodes(q: float, mass: float, order: int) -> tuple[np.ndarray, ...]:
    if not isinstance(order, int) or order < _MIN_ORDER:
        raise ValueError("order must be an integer of at least 8.")
    nodes, weights = leggauss(order)
    # A cosine map smooths beta³ at the dipion threshold. Working in the
    # invariant span retains a nonzero cut at the nearest open q value.
    angle = np.pi * (nodes + 1) / 2
    x = ((1 - np.cos(angle)) / 2)[:, None]
    span = (q - 2 * mass) * (q + 2 * mass)
    # Internally generated t can round above q² at the nearest opening.
    # Bound that abscissa without replacing the factored soft-photon gap.
    t = np.minimum(4 * mass**2 + span * x, q**2)
    gap = span * (1 - x)
    beta = np.sqrt(span * x / t)
    z = nodes[None, :]
    measure = (
        gap**3
        * t
        * beta**3
        * (1 - z**2)
        / (8192 * np.pi**3 * q**2)
        * (span * np.pi * np.sin(angle) * weights / 4)[:, None]
        * weights[None, :]
    )
    return t, z, gap, beta, measure


def pipi_gamma_cut(
    q: float,
    form_factor: FormFactor,
    *,
    pion_mass: float = parameters.charged_pion_mass,
    order: int = 96,
) -> np.ndarray:
    """Integrate the exclusive pi+ pi- gamma cut B in MeV².

    ``form_factor(q,t,z)`` returns optical columns in MeV^-3 with final
    field axis; its leading axes must broadcast over the supplied Dalitz
    grid. Both q and pion_mass use MeV. Integration covers
    ``4m²<t<q², -1<z<1`` using deterministic Gauss-Legendre quadrature.
    No separate rho gamma cut may be added for rho exchange in this channel.
    Closed cuts return zero with the field dimension supplied by the callback.
    """
    energy = _scalar(q, "q", positive=False)
    mass = _scalar(pion_mass, "pion_mass", positive=False)
    if energy <= 2 * mass:
        h = _column(form_factor(energy, np.asarray(4 * mass**2), np.asarray(0.0)))
        return np.zeros((h.shape[-1], h.shape[-1]), dtype=complex)
    t, z, _, _, weights = _dalitz_nodes(energy, mass, order)
    h = _column(form_factor(energy, t, z))
    return np.sum(weights[..., None, None] * _outer(h), axis=(0, 1))


def pipi_gamma_events(
    q: float,
    form_factor: FormFactor,
    response: np.ndarray,
    *,
    pion_mass: float = parameters.charged_pion_mass,
    order: int = 96,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Return labeled energies in MeV and normalized per-event probabilities.

    ``response`` is a complex bare-field source response y, with exactly
    one component axis. Weights retain ``|h†y|²`` including interference;
    summing each labeled marginal gives one particle. The photon energies
    provide the prompt continuum, not an extra FSR prescription. Folding
    the two labeled pion energies gives production-weighted decay yields.
    Closed channels and identically zero projected amplitudes raise.
    """
    kinetic, probabilities = pipi_gamma_kinetics(
        q, form_factor, response, pion_mass=pion_mass, order=order
    )
    energies = {
        "gamma": kinetic["gamma"],
        "pi+": pion_mass + kinetic["pi+"],
        "pi-": pion_mass + kinetic["pi-"],
    }
    return energies, probabilities


def pipi_gamma_kinetics(
    q: float,
    form_factor: FormFactor,
    response: np.ndarray,
    *,
    pion_mass: float,
    order: int,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Return event kinetic energies (MeV) and probabilities before mass rounding."""
    energy = _scalar(q, "q")
    mass = _scalar(pion_mass, "pion_mass", positive=False)
    if energy <= 2 * mass:
        raise ValueError("A conditional distribution requires q > 2 pion_mass.")
    y = _column(response, "response")
    if y.ndim != 1:
        raise ValueError("response must have exactly one component axis.")
    # Finite complex components need not have a representable modulus.
    scale = max(np.max(np.abs(y.real)), np.max(np.abs(y.imag)))
    if scale == 0:
        raise ValueError("The projected channel has zero probability.")
    # Conditional weights are unchanged by a common response scale. Real
    # divisions avoid complex reciprocals at subnormal or extreme scales.
    y = y.real / scale + 1j * (y.imag / scale)
    t, z, gap, beta, measure = _dalitz_nodes(energy, mass, order)
    h = _column(form_factor(energy, t, z))
    if h.shape[-1] != y.shape[0]:
        raise ValueError("response and form_factor field dimensions must agree.")
    with np.errstate(over="ignore", invalid="ignore"):
        weights = measure * abs(np.sum(h.conj() * y, axis=-1)) ** 2
        norm = np.sum(weights)
    if norm <= 0 or not np.isfinite(norm):
        raise ValueError("The projected channel has no finite nonzero probability.")
    probabilities = weights / norm
    photon = gap / (2 * energy)
    kinetic_sum = (energy - 2 * mass) - photon
    plus = (kinetic_sum - photon * beta * z) / 2
    minus = (kinetic_sum + photon * beta * z) / 2
    energies = {
        "gamma": np.broadcast_to(photon, weights.shape),
        "pi+": plus,
        "pi-": minus,
    }
    return energies, probabilities


@dataclass(frozen=True, kw_only=True)
class ChiralRadiativeVertices:
    r"""Bare neutral diagonal vertices in one LO exponential-coordinate HLS action.

    ``flavor_columns`` has shape (n,3), in MeV^-1, and defines
    ``P_tilde/f = sum_j diag(flavor_columns[j]) phi_j``. For example a
    bare pi0 column is ``(1,-1,0)/(2f)``; a derivative a source contributes
    ``c_q/f_a``. These columns contain no physical mixing matrix T_a.
    Source matching, coordinate transformations and the coherent inverse
    are the caller's responsibility. A sigma-coordinate hadronic action
    cannot acquire these columns without a consistent transformation.

    The model uses unit low-energy vertex form factors, g=sqrt(12pi),
    physical vector masses, and the maintained P-wave rho running width.
    It omits photon-contact-induced V gamma vertices of relative e²/g²,
    higher resonances, dispersive rho corrections and higher chiral orders.
    The declared domain ends at 1200 MeV, with no precision claim near
    or above 1 GeV. Only omega/phi gamma are separate two-body channels.
    """

    flavor_columns: tuple[tuple[float, float, float], ...]
    decay_constant: float = parameters.fpi
    alpha: float = parameters.alpha_em
    g: float = np.sqrt(12 * np.pi)
    rho_mass: float = parameters.rho_mass
    rho_width: float = parameters.rho_width
    pion_mass: float = parameters.charged_pion_mass

    def __post_init__(self) -> None:
        flavor = _real(self.flavor_columns, "flavor_columns")
        if (
            flavor.ndim != 2  # noqa: PLR2004 - a matrix of bare flavor columns.
            or flavor.shape[0] == 0
            or flavor.shape[1] != 3  # noqa: PLR2004 - u,d,s flavor count.
        ):
            raise ValueError("flavor_columns must have shape (n,3).")
        object.__setattr__(self, "flavor_columns", tuple(map(tuple, flavor.tolist())))
        for name in ("decay_constant", "alpha", "g", "rho_mass", "pion_mass"):
            object.__setattr__(self, name, _scalar(getattr(self, name), name))
        object.__setattr__(
            self, "rho_width", _scalar(self.rho_width, "rho_width", positive=False)
        )
        if self.rho_mass <= 2 * self.pion_mass:
            raise ValueError("rho_mass must exceed 2 pion_mass.")

    def _energy(self, q: float) -> float:
        energy = _scalar(q, "q", positive=False)
        if energy > 1200:  # noqa: PLR2004 - declared phenomenological support in MeV.
            raise ValueError("The declared ChPT/HLS vertex domain ends at 1200 MeV.")
        return energy

    def vector_couplings(self, channel: str) -> np.ndarray:
        """Return signed omega/phi gamma optical columns h in MeV^-1.

        ``h=Nc e g/(4pi²) <d T_V Q>``, with ``<X>=2Tr(X)``,
        ``T_omega=diag(1,1,0)/2`` and ``T_phi=diag(0,0,1)/sqrt(2)``.
        """
        flavor = np.asarray(self.flavor_columns)
        if channel == "omega gamma":
            trace = (2 * flavor[:, 0] - flavor[:, 1]) / 3
        elif channel == "phi gamma":
            trace = -np.sqrt(2) * flavor[:, 2] / 3
        else:
            raise ValueError("Separate vector channels are omega gamma and phi gamma.")
        return 3 * np.sqrt(4 * np.pi * self.alpha) * self.g * trace / (4 * np.pi**2)

    def vector_cuts(self, q: float) -> dict[str, np.ndarray]:
        """Return exclusive omega/phi gamma cuts in MeV² for q in MeV."""
        energy = self._energy(q)
        return {
            name: vector_gamma_cut(energy, mass, self.vector_couplings(name))
            for name, mass in (
                ("omega gamma", parameters.omega_mass),
                ("phi gamma", parameters.phi_mass),
            )
        }

    def _rho(self, invariant: np.ndarray) -> np.ndarray:
        width = gamma_p(
            invariant, self.rho_mass, self.rho_width, self.pion_mass, self.pion_mass
        )
        return 1 / (invariant - self.rho_mass**2 + 1j * np.sqrt(invariant) * width)

    def pion_amplitude(self, q: float, t: ArrayLike, z: ArrayLike) -> np.ndarray:
        r"""Return the outgoing contact plus three-rho coefficient A in MeV^-3.

        With ``du,dd,ds`` the bare flavor coefficients, the column is
        ``Nc e/(4pi²) [du/(3f²)+g²((4du+2dd)BW(t)/3
        +(du-dd)(BW(u)+BW(v))/3)]``. Here u/v are the pi+/pi- gamma
        invariants in MeV². The crossed terms are required for isovectors.
        A missing strange term follows from flavor, not an omitted diagram.
        The common coefficient multiplies ``epsilon(e_gamma,k,p+,p-)``.
        Open-channel queries require physical t and z; closed channels
        return a zero column with the same component dimension.
        A zero rho width is permitted only for q < rho_mass: equality
        already exposes a bare coefficient pole at t=q².
        """
        energy = self._energy(q)
        if self.rho_width == 0 and energy >= self.rho_mass:
            raise ValueError(
                "Pion production at q >= rho_mass requires a positive rho_width."
            )
        t, z = np.broadcast_arrays(_nonnegative(t, "t"), _real(z, "z"))
        if np.any(abs(z) > 1):
            raise ValueError("z must lie between -1 and 1.")
        if energy <= 2 * self.pion_mass:
            return np.zeros(t.shape + (len(self.flavor_columns),), dtype=complex)
        if np.any(t < 4 * self.pion_mass**2) or np.any(t > energy**2):
            raise ValueError("t must lie between 4 pion_mass² and q².")
        beta = np.sqrt(np.maximum((t - 4 * self.pion_mass**2) / t, 0))
        gap = energy**2 - t
        u = self.pion_mass**2 + gap * (1 - beta * z) / 2
        v = self.pion_mass**2 + gap * (1 + beta * z) / 2
        flavor = np.asarray(self.flavor_columns)
        du, dd = flavor[:, 0], flavor[:, 1]
        exchange = (4 * du + 2 * dd) * self._rho(t)[..., None] / 3
        exchange = exchange + (du - dd) * (self._rho(u) + self._rho(v))[..., None] / 3
        return (
            3
            * np.sqrt(4 * np.pi * self.alpha)
            / (4 * np.pi**2)
            * (du / (3 * self.decay_constant**2) + self.g**2 * exchange)
        )

    def pion_form_factor(self, q: float, t: ArrayLike, z: ArrayLike) -> np.ndarray:
        """Return optical h=A.conjugate() in MeV^-3, with a final field axis.

        ``pion_amplitude`` uses the physical outgoing rho prescription +i
        times its running width. Conjugating the entire amplitude preserves
        its contact/exchange interference and gives ``h†y=A^T y``.
        """
        return self.pion_amplitude(q, t, z).conj()

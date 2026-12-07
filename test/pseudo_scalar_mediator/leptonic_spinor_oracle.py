"""Explicit Dirac traces and two-body phase space, independent of rate kernels."""

import numpy as np

IDENTITY = np.eye(4, dtype=complex)
ZERO = np.zeros((2, 2), dtype=complex)
PAULI = (
    np.array([[0, 1], [1, 0]], dtype=complex),
    np.array([[0, -1j], [1j, 0]], dtype=complex),
    np.diag([1.0, -1.0]),
)
GAMMA = [np.diag([1.0, 1.0, -1.0, -1.0])]
GAMMA.extend(np.block([[ZERO, p], [-p, ZERO]]) for p in PAULI)
GAMMA5 = 1j * GAMMA[0] @ GAMMA[1] @ GAMMA[2] @ GAMMA[3]
VERTEX = 1j * GAMMA5
BAR_VERTEX = GAMMA[0] @ VERTEX.conj().T @ GAMMA[0]


def slash(momentum: np.ndarray) -> np.ndarray:
    return momentum[0] * GAMMA[0] - sum(momentum[i] * GAMMA[i] for i in range(1, 4))


def pair_trace(cme: float, mass: float, cosine: float = 0.37) -> float:
    """Unaveraged pseudoscalar pair spin sum with metric (+---)."""
    energy = cme / 2
    momentum = np.sqrt((energy - mass) * (energy + mass))
    spatial = momentum * np.array([np.sqrt(1 - cosine**2), 0.0, cosine])
    p = np.r_[energy, spatial]
    q = np.r_[energy, -spatial]
    return float(
        np.trace(
            (slash(p) + mass * IDENTITY)
            @ VERTEX
            @ (slash(q) - mass * IDENTITY)
            @ BAR_VERTEX
        ).real
    )


def oracle_width(mass: float, coupling: float, fermion_mass: float) -> float:
    if mass <= 2 * fermion_mass or coupling == 0:
        return 0.0
    momentum = np.sqrt((mass / 2 - fermion_mass) * (mass / 2 + fermion_mass))
    return (
        coupling**2 * pair_trace(mass, fermion_mass) * momentum / (8 * np.pi * mass**2)
    )


def oracle_rate(  # noqa: PLR0913, PLR0917 - one physical parameter point
    cme: float,
    dm_mass: float,
    mediator_mass: float,
    g_chi: float,
    g_lepton: float,
    lepton_mass: float,
    width: float,
) -> float:
    if cme < 2 * dm_mass or cme <= 2 * lepton_mass or g_chi * g_lepton == 0:
        return 0.0
    amplitude_squared = (
        g_chi**2
        * g_lepton**2
        * pair_trace(cme, dm_mass)
        / 4
        * pair_trace(cme, lepton_mass, cosine=-0.81)
        / abs(complex(cme**2 - mediator_mass**2, mediator_mass * width)) ** 2
    )
    outgoing_momentum = np.sqrt((cme / 2 - lepton_mass) * (cme / 2 + lepton_mass))
    # Integrated two-body phase space / initial flux, multiplied by 2 beta_chi.
    return amplitude_squared * outgoing_momentum / (4 * np.pi * cme**3)

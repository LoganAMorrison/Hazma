"""Explicit external Dirac spinors and coherent exchange matrices."""

import numpy as np
from scipy.integrate import quad

IDENTITY = np.eye(4)
G0 = np.diag([1, 1, -1, -1])
G1 = np.array([[0, 0, 0, 1], [0, 0, 1, 0], [0, -1, 0, 0], [-1, 0, 0, 0]])
G3 = np.array([[0, 0, 1, 0], [0, 0, 0, -1], [-1, 0, 0, 0], [0, 1, 0, 0]])
G5 = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]])


def spin_sum(  # noqa: PLR0913, PLR0917 - one physical point and angle
    cme: float, mx: float, ma: float, gs: float, gp: float, cosine: float
) -> float:
    """Sum four coherent amplitudes before averaging the initial spins."""
    energy = cme / 2
    p = np.sqrt((energy - mx) * (energy + mx))
    k = np.sqrt((energy - ma) * (energy + ma))
    kx, kz = k * np.sqrt(1 - cosine**2), k * cosine
    vertex = gs * IDENTITY + 1j * gp * G5
    operator = np.zeros((4, 4), dtype=complex)
    for sign in [-1, 1]:
        qx, qz = -sign * kx, p - sign * kz
        operator += (
            vertex
            @ (-qx * G1 - qz * G3 + mx * IDENTITY)
            @ vertex
            / (-(qx**2) - qz**2 - mx**2)
        )
    norm = np.sqrt(energy + mx)
    result = 0.0
    for basis in np.eye(2):
        u = norm * np.concatenate((basis, p / (energy + mx) * basis * [1, -1]))
        for anti in np.eye(2):
            v = norm * np.concatenate((-p / (energy + mx) * anti * [1, -1], anti))
            result += abs(v.conj() @ G0 @ operator @ u) ** 2 / 4
    return result


def pair_rate(cme: float, mx: float, ma: float, gs: float, gp: float) -> float:
    """Integrate the explicit-spinor density with identical-boson phase space."""
    integral = quad(
        lambda z: spin_sum(cme, mx, ma, gs, gp, z),
        -1,
        1,
        epsabs=1e-30,
        epsrel=1e-11,
    )[0]
    k = np.sqrt((cme / 2 - ma) * (cme / 2 + ma))
    return (2 * k / cme) * integral / (32 * np.pi * cme**2)


def decay_spin_sum(cme: float, mass: float, gs: float, gp: float) -> float:
    """Trace the decay spin sum without an incoming 1/4 average."""
    momentum = np.sqrt((cme / 2 - mass) * (cme / 2 + mass))
    p1 = cme / 2 * G0 - momentum * G3
    p2 = cme / 2 * G0 + momentum * G3
    vertex = gs * IDENTITY + 1j * gp * G5
    conjugate = G0 @ vertex.conj().T @ G0
    return float(
        np.trace(
            (p1 + mass * IDENTITY) @ vertex @ (p2 - mass * IDENTITY) @ conjugate
        ).real
    )

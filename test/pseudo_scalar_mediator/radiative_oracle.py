"""Independent flavor traces and outgoing HLS amplitudes in MeV units.

This implements the unsimplified matrix sums in Balkin et al.,
arXiv:2506.15637v1, Eqs. (59)-(65), for the three rho generators.
It deliberately does not import the production radiative provider.
"""

from itertools import permutations

import numpy as np


def outgoing_amplitude(
    q: float, t: float, z: float, flavor: np.ndarray, *, f: float = 92.2
) -> np.ndarray:
    """Return outgoing coefficients in MeV^-3, with physical +i rho widths."""
    g = np.sqrt(12 * np.pi)
    e = np.sqrt(4 * np.pi / 137.035999)
    mass, width, pion = 775.26, 147.4, 139.57039
    charge = np.diag([2 / 3, -1 / 3, -1 / 3])
    plus = np.zeros((3, 3))
    plus[0, 1] = 1 / np.sqrt(2)
    minus = plus.T
    rho = [np.diag([0.5, -0.5, 0]), plus, minus]
    beta = np.sqrt(max(0, 1 - 4 * pion**2 / t))
    invariants = [
        t,
        pion**2 + (q**2 - t) * (1 - beta * z) / 2,
        pion**2 + (q**2 - t) * (1 + beta * z) / 2,
    ]

    def bw(x: float) -> complex:
        beta_x = np.sqrt(max(0, 1 - 4 * pion**2 / x))
        beta_res = np.sqrt(1 - 4 * pion**2 / mass**2)
        gamma = width * np.sqrt(x) / mass * (beta_x / beta_res) ** 3
        return 1 / (x - mass**2 + 1j * np.sqrt(x) * gamma)

    def tr(x: np.ndarray) -> complex:
        return 2 * np.trace(x)

    result = []
    for column in flavor:
        d = np.diag(column)
        # The alternating triple product is the anomalous photon contact.
        triple = np.zeros((3, 3))
        matrices = [d, plus, minus]
        for order in permutations(range(3)):
            inversions = sum(
                order[i] > order[j] for i in range(3) for j in range(i + 1, 3)
            )
            triple += (
                (-1) ** inversions
                * matrices[order[0]]
                @ matrices[order[1]]
                @ matrices[order[2]]
            )
        amplitude = tr(charge @ triple) / (3 * g**2 * f**2)
        for vector in rho:
            dagger = vector.T.conj()
            a = tr(vector @ (charge @ d + d @ charge)) * tr(
                dagger @ (plus @ minus - minus @ plus)
            )
            b = -tr(dagger @ (charge @ plus + plus @ charge)) * tr(
                vector @ (d @ minus - minus @ d)
            )
            c = tr(dagger @ (charge @ minus + minus @ charge)) * tr(
                vector @ (d @ plus - plus @ d)
            )
            amplitude += (
                a * bw(invariants[0]) + b * bw(invariants[1]) + c * bw(invariants[2])
            )
        result.append(3 * e * g**2 * amplitude / (4 * np.pi**2))
    return np.array(result)

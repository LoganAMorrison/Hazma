"""60-digit external-spinor angular quadrature, without production formulas.

Run from the Hazma repository root with its editable Python. The
spinors use ubar u=2m, vbar v=-2m and metric (+---). Each output line
records one numerical reference and its comparison with the private kernel.
"""

import json
import sys
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path.cwd()))
from hazma.pseudo_scalar_mediator import _mixed_cp as kernel

mp.mp.dps = 60
I4 = mp.eye(4)
G0 = mp.diag([1, 1, -1, -1])
G5 = mp.matrix([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]])
G1 = mp.matrix([[0, 0, 0, 1], [0, 0, 1, 0], [0, -1, 0, 0], [-1, 0, 0, 0]])
G3 = mp.matrix([[0, 0, 1, 0], [0, 0, 0, -1], [-1, 0, 0, 0], [0, 1, 0, 0]])


def _spin_sum(
    cme: mp.mpf, mx: mp.mpf, ma: mp.mpf, vertex: mp.matrix, cosine: mp.mpf
) -> mp.mpf:
    energy = cme / 2
    p, k = mp.sqrt(energy**2 - mx**2), mp.sqrt(energy**2 - ma**2)
    kx, kz = k * mp.sqrt(1 - cosine**2), k * cosine
    operator = mp.zeros(4)
    for sign in [-1, 1]:
        qx, qz = -sign * kx, p - sign * kz
        denominator = -(qx**2) - qz**2 - mx**2
        operator += vertex * (-qx * G1 - qz * G3 + mx * I4) * vertex / denominator
    norm = mp.sqrt(energy + mx)
    total = mp.mpf(0)
    for spin in [0, 1]:
        basis = [mp.mpf(int(spin == i)) for i in range(2)]
        lower = [p * basis[0] / (energy + mx), -p * basis[1] / (energy + mx)]
        u = norm * mp.matrix(basis + lower)
        for antispin in [0, 1]:
            anti = [mp.mpf(int(antispin == i)) for i in range(2)]
            upper = [-p * anti[0] / (energy + mx), p * anti[1] / (energy + mx)]
            v = norm * mp.matrix(upper + anti)
            amplitude = (v.transpose_conj() * G0 * operator * u)[0]
            total += abs(amplitude) ** 2 / 4
    return total


def _rate(cme: float, mx: float, ma: float, gs: float, gp: float) -> mp.mpf:
    cme, mx, ma, gs, gp = map(mp.mpf, [cme, mx, ma, gs, gp])
    breaks = [mp.mpf(0)] + [1 - mp.mpf(10) ** (-j) for j in range(1, 15)] + [mp.mpf(1)]
    vertex = gs * I4 + 1j * gp * G5
    integral = 2 * mp.quad(lambda z: _spin_sum(cme, mx, ma, vertex, z), breaks)
    return (
        mp.sqrt((cme - 2 * ma) * (cme + 2 * ma))
        / cme
        * integral
        / (32 * mp.pi * cme**2)
    )


if __name__ == "__main__":
    import numpy as np

    cards = [
        ("mixed-rest", 294.0, 147.0, 112.0, 0.3, 0.4),
        ("scalar-open", 310.0, 147.0, 112.0, 0.3, 0.0),
        ("mixed-open", 310.0, 147.0, 112.0, 0.3, 0.4),
        ("scalar-incoming", np.nextafter(294.0, np.inf), 147.0, 112.0, 0.3, 0.0),
        ("pseudo-incoming", np.nextafter(294.0, np.inf), 147.0, 112.0, 0.0, 0.4),
        ("mixed-incoming", np.nextafter(294.0, np.inf), 147.0, 112.0, 0.3, 0.4),
        ("scalar-outgoing", np.nextafter(340.0, np.inf), 80.0, 170.0, 0.3, 0.0),
        ("pseudo-outgoing", np.nextafter(340.0, np.inf), 80.0, 170.0, 0.0, 0.4),
        ("mixed-outgoing", np.nextafter(340.0, np.inf), 80.0, 170.0, 0.3, 0.4),
        ("scalar-coincident", np.nextafter(200.0, np.inf), 100.0, 100.0, 0.3, 0.0),
        ("pseudo-coincident", np.nextafter(200.0, np.inf), 100.0, 100.0, 0.0, 0.4),
        ("mixed-coincident", np.nextafter(200.0, np.inf), 100.0, 100.0, 0.3, 0.4),
        ("mixed-high-energy", 1e6, 1.0, 0.7, 0.3, 0.4),
    ]
    for label, *point in cards:
        reference = _rate(*point)
        actual = kernel.pair_annihilation_rate(*point)
        row = dict(
            label=label,
            point=list(map(float, point)),
            reference=mp.nstr(reference, 55),
            actual=actual,
            relative_error=float(mp.mpf(actual) / reference - 1),
        )
        print(json.dumps(row), flush=True)

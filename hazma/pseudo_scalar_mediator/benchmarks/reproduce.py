"""Reproduce benchmark reference values without importing the model.

Run ``python hazma/pseudo_scalar_mediator/benchmarks/reproduce.py`` to check
packaged cards. Uses explicit MeV constants, analytic two-body phase space,
complex lepton triangles, generalized eigenmodes and adaptive three-body
quadrature. NumPy and SciPy are the only dependencies.
"""

from __future__ import annotations

import cmath
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigh

CONSTANTS = {
    "alpha_em": 1 / 137.04,
    "electron_mass": 0.5109989461,
    "muon_mass": 105.6583745,
    "neutral_pion_mass": 134.9768,
    "fpi": 92.2138,
}


def references(card: dict) -> dict:
    """Calculate independent references using the card's explicit inputs."""
    p, c = card["model"], card["constants"]
    ma, mx, gc = p["ma"], p["mx"], p["g_chi"]
    q = card["e_cm_mev"]

    def width(mass: float, coupling: float) -> float:
        return (
            coupling**2 * ma * np.sqrt(max(0, 1 - (2 * mass / ma) ** 2)) / (8 * np.pi)
        )

    def photon(energy: float) -> complex:
        h = complex(p.get("photon_contact", 0) / (2 * p.get("scale", 1e6)))
        for key, mass in (("g_e", c["electron_mass"]), ("g_mu", c["muon_mass"])):
            tau = (2 * mass / energy) ** 2
            f = (
                cmath.asin(1 / np.sqrt(tau))
                if tau >= 1
                else np.pi / 2
                + 0.5j * np.log((1 + np.sqrt(1 - tau)) / (1 - np.sqrt(1 - tau)))
            )
            h += p.get(key, 0) / mass * (-tau * f * f)
        return c["alpha_em"] / np.pi * h

    if card["id"] in ("L", "P"):
        widths = {
            "e e": width(c["electron_mass"], p.get("g_e", 0)),
            "mu mu": width(c["muon_mass"], p.get("g_mu", 0)),
            "x x": width(mx, gc),
            "g g": ma**3 * abs(photon(ma)) ** 2 / (64 * np.pi),
        }
        total = sum(widths.values())
        widths["total"] = total
        result = {"widths_mev": widths}
        if card["id"] == "L":
            denominator = (q * q - ma * ma) ** 2 + (ma * total) ** 2
            result["rates_mev_minus2"] = {
                "e e": gc**2
                * p["g_e"] ** 2
                * q**2
                * np.sqrt(1 - (2 * c["electron_mass"] / q) ** 2)
                / (8 * np.pi * denominator),
                "g g": gc**2 * q**4 * abs(photon(q)) ** 2 / (64 * np.pi * denominator),
            }
        else:
            beta = np.sqrt(1 - (2 * ma / q) ** 2)
            result["photon_box_edges_mev"] = [q / 4 * (1 - beta), q / 4 * (1 + beta)]
            result["primary_photon_count"] = 4 * widths["g g"] / total
            result["positron_count"] = 2 * widths["e e"] / total
        return result
    mass, f = c["neutral_pion_mass"], c["fpi"]
    if card["id"] == "C":
        eps = p["isovector"] * f / p["scale"]
        z = np.array([[1 + eps**2, -eps], [-eps, 1]])
        return {
            "quadratic_mode_masses_mev": np.sqrt(
                eigh(np.diag([ma**2, mass**2]), z)[0]
            ).tolist(),
            "photon_zero_mev": np.sqrt(3) * mass,
        }
    integrals = {}
    for energy in card["exclusive_energies_mev"]:
        row = {}
        for channel in ("pi pi pi0", "pi0 pi0 pi0"):

            def integrand(
                x: float, energy: float = energy, channel: str = channel
            ) -> float:
                lam = (energy**2 - x - mass**2) ** 2 - 4 * x * mass**2
                phase = (
                    np.sqrt(max(0, lam))
                    * np.sqrt(max(0, 1 - 4 * mass**2 / x))
                    / (128 * np.pi**3 * energy**2)
                )
                vertex = (
                    (x - mass**2) / f**2 if channel == "pi pi pi0" else energy**2 / f**2
                )
                return phase * vertex**2 / (6 if channel == "pi0 pi0 pi0" else 1)

            row[channel] = quad(
                integrand, 4 * mass**2, (energy - mass) ** 2, epsabs=1e-10, epsrel=1e-10
            )[0]
        integrals[str(energy)] = row
    return {"phase_space_integrals_mev2": integrals}


def check(actual: object, expected: object) -> None:
    """Check roundoff and adaptive-quadrature agreement recursively."""
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            check(actual[key], expected[key])
    else:
        # Two-body algebra is float64; adaptive endpoint quadrature needs 2e-11.
        np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=0)


if __name__ == "__main__":
    for path in sorted(Path(__file__).parent.glob("card-*.json")):
        card = json.loads(path.read_text())
        check(references(card), card["independent_references"])
        print(f"{card['id']}: independent reference check passed")

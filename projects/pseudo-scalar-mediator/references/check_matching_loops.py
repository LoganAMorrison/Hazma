"""Regenerate frozen triangle pins with offline-only 100-digit arithmetic.

Run from the repository root and redirect stdout to
test/pseudo_scalar_mediator/matching_loop_pins.json. This script imports
mpmath from the development group; the pytest references do not require it.
Inputs are exact binary64 numbers and outputs retain 80 decimal digits.
No production loop implementation is imported.
"""

import json
import math

import mpmath as mp

from hazma.parameters import standard_model_masses


def _complex(value: mp.mpf | mp.mpc) -> list[str]:
    return [mp.nstr(mp.re(value), 80), mp.nstr(mp.im(value), 80)]


def _loop(energy: float, mass: float) -> dict[str, list[str]]:
    x = mp.mpf(energy) / (2 * mp.mpf(mass))
    if x == 0:
        mass_basis = mp.mpf(-1)
    else:
        analytic = mp.asin(x) if x <= 1 else mp.pi / 2 + 1j * mp.acosh(x)
        mass_basis = -((analytic / x) ** 2)
    return {"mass": _complex(mass_basis), "derivative": _complex(1 + mass_basis)}


def main() -> None:
    """Print independent finite-loop, decoupling and charm-matching pins."""
    with mp.workdps(100):
        mass = 7.3
        finite = {
            str(ratio): _loop(2 * mass * ratio, mass)
            for ratio in (0, 1e-10, 0.02, 0.7, 1, 1.000001, 2, 1e8)
        }
        stable = {
            str(ratio): _loop(2 * ratio, 1.0)["derivative"]
            for ratio in (0, 1e-10, 0.000999, 0.001, 0.001001, 0.01, 0.049, 0.05)
        }
        boundary = {
            str(ratio): _loop(2 * ratio, 1.0)["derivative"]
            for ratio in (math.nextafter(0.05, 0), 0.05, math.nextafter(0.05, math.inf))
        }
        cut_mass = 105.6583755
        cut = _loop(math.nextafter(2 * cut_mass, math.inf), cut_mass)
        charm_mass = standard_model_masses["c"]
        charm = {}
        for energy in (0, 500, 1000, 2 * charm_mass * (1 - 1e-8)):
            loop = _loop(energy, charm_mass)
            mass_basis = mp.mpf(loop["mass"][0])
            derivative = mp.mpf(loop["derivative"][0])
            coefficient = mp.mpf(0.7) + mp.mpf(0.7) * derivative
            coefficient += mp.mpf(0.003) * 100000 / charm_mass * mass_basis
            charm[str(energy)] = mp.nstr(coefficient, 80)
        print(
            json.dumps(
                {
                    "precision_digits": 100,
                    "input_convention": "exact binary64; energies and masses in MeV",
                    "finite": finite,
                    "derivative_series": stable,
                    "series_boundary": boundary,
                    "nearest_open": cut,
                    "charm_mass_mev": charm_mass,
                    "charm_coefficient": charm,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()

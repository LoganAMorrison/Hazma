"""Regenerate the decimal leptonic card pins without importing Hazma.

Run ``python test/pseudo_scalar_mediator/high_precision_pins.py``.
The formulas follow the explicit Dirac traces in leptonic_spinor_oracle.py:
Gamma = g^2 M beta/(8 pi), sigma*v = g_chi^2 g_l^2 s beta_l/(8 pi |D|^2).
"""

import json

import mpmath as mp


def main() -> None:
    """Print 30 significant digits from 60-digit decimal arithmetic."""
    mp.mp.dps = 60
    mediator, dm_mass = mp.mpf("250"), mp.mpf("55")
    g_chi = mp.mpf("0.2")
    # Explicit original benchmark inputs, independent of hazma.parameters.
    channels = {
        "e e": (mp.mpf("0.008"), mp.mpf("0.5109989461")),
        "mu mu": (mp.mpf("-0.025"), mp.mpf("105.6583745")),
        "chi chi": (g_chi, dm_mass),
    }
    widths = {
        key: coupling**2
        * mediator
        * mp.sqrt(1 - (2 * mass / mediator) ** 2)
        / (8 * mp.pi)
        for key, (coupling, mass) in channels.items()
    }
    total = sum(widths.values())
    widths["total"] = total
    rates = {}
    for key in ("e e", "mu mu"):
        coupling, mass = channels[key]
        rates[key] = []
        for energy in map(mp.mpf, ("110", "220", "250", "300")):
            s = energy**2
            rate = mp.mpf("0")
            if energy > 2 * mass:
                rate = (
                    g_chi**2
                    * coupling**2
                    * s
                    * mp.sqrt(1 - 4 * mass**2 / s)
                    / (8 * mp.pi * ((s - mediator**2) ** 2 + (mediator * total) ** 2))
                )
            rates[key].append(mp.nstr(rate, 30))
    print(
        json.dumps(
            {
                "precision_digits": mp.mp.dps,
                "energies_mev": [110, 220, 250, 300],
                "widths_mev": {
                    key: mp.nstr(value, 30) for key, value in widths.items()
                },
                "moller_rates_mev_minus2": rates,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compare public Hazma Dalitz spectra with independent finite-mass quadrature.

Run from a Hazma checkout with its scientific Python environment:
  .venv/bin/python dalitz_figure.py --repo . --output dalitz
Outputs PNG, PDF and JSON (revision, source digests, residuals and moments).

Reference: leading-order Kroll--Wada pair-mass/angle density, as given in
NA62, https://arxiv.org/abs/1612.08162 (y = beta_e cos(theta)).
Inputs: B_D = 0.01174, PDG 2025 neutral-pion listing, page 2,
https://pdg.lbl.gov/2025/listings/rpp2025-list-pi-zero.pdf ; a_pi = 0.0315,
Prakhov et al., https://arxiv.org/abs/2512.03431v2 . Radiative corrections
and double-Dalitz decays are omitted. Markers are calculated references,
not experimental spectrum data. No private modules or data are imported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.integrate import quad

sys.dont_write_bytecode = True
# Runtime imports below follow the requested checkout and output cache setup.
# ruff: noqa: PLC0415

BR = 0.01174
SLOPE = 0.0315
BLUE = "#0072B2"
ORANGE = "#D55E00"


def integrate(function: Callable[[float], float], lower: float, upper: float) -> float:
    return quad(function, lower, upper, epsabs=2e-12, epsrel=3e-9, limit=160)[0]


class Reference:
    """Adaptive pair-mass reference; all energies and masses are in MeV."""

    def __init__(self, pion_mass: float, electron_mass: float) -> None:
        self.m = pion_mass
        self.me = electron_mass
        self.rho = (2 * self.me / self.m) ** 2
        self.gmax = self.m * (1 - self.rho) / 2
        self.norm = integrate(self.pair, 2 * self.me, self.m)

    def pair(self, q: float) -> float:
        x = (q / self.m) ** 2
        r = (2 * self.me / q) ** 2
        return (
            2 / q * (1 - x) ** 3 * np.sqrt(1 - r) * (1 + r / 2) * (1 + SLOPE * x) ** 2
        )

    def rest(self, energy: float, charged: bool) -> float:
        if not charged:
            if not 0 < energy < self.gmax:
                return 0.0
            q = np.sqrt(self.m * (self.m - 2 * energy))
            return BR / self.norm * self.pair(q) * self.m / q
        if not self.me < energy < self.m / 2:
            return 0.0
        # Recoil-system kinematics gives pair bounds without the production
        # marginal's polynomial roots or logarithmic integration variable.
        recoil2 = self.m**2 + self.me**2 - 2 * self.m * energy
        recoil = np.sqrt(recoil2)
        ep = (self.m * energy - self.me**2) / recoil
        pp = self.m * np.sqrt((energy - self.me) * (energy + self.me)) / recoil
        em = (recoil2 + self.me**2) / (2 * recoil)
        pm = (recoil2 - self.me**2) / (2 * recoil)
        qlo = np.sqrt(2 * self.me**2 + 2 * (ep * em - pp * pm))
        qhi = np.sqrt(2 * self.me**2 + 2 * (ep * em + pp * pm))

        def joint_marginal(q: float) -> float:
            x = (q / self.m) ** 2
            r = (2 * self.me / q) ** 2
            half = self.m / 4 * (1 - x) * np.sqrt(1 - r)
            c = (energy - self.m / 4 * (1 + x)) / half
            angular = (1 + c * c + r * (1 - c * c)) / (2 * (1 + r) + 2 / 3 * (1 - r))
            return self.pair(q) * angular / half

        return BR / self.norm * integrate(joint_marginal, qlo, qhi)

    def spectrum(self, energy: float, gamma: float, charged: bool) -> float:
        if gamma == 1:
            return self.rest(energy, charged)
        mass = self.me if charged else 0.0
        if energy <= mass:
            return 0.0
        gb = np.sqrt(gamma * gamma - 1)
        p = np.sqrt((energy - mass) * (energy + mass))
        lower = max(mass, gamma * energy - gb * p)
        upper = min(self.m / 2 if charged else self.gmax, gamma * energy + gb * p)
        if lower >= upper:
            return 0.0
        # Independent adaptive convolution in E*, rather than the provider's
        # fixed-node rapidity / pair-mass boost quadratures.
        return integrate(
            lambda e: self.rest(e, charged) / np.sqrt((e - mass) * (e + mass)),
            lower,
            upper,
        ) / (2 * gb)

    def mean_energy(self, charged: bool) -> float:
        factor = (
            (lambda q: self.m / 4 * (1 + (q / self.m) ** 2))
            if charged
            else (lambda q: self.m / 2 * (1 - (q / self.m) ** 2))
        )
        return (
            BR
            / self.norm
            * integrate(lambda q: self.pair(q) * factor(q), 2 * self.me, self.m)
        )


def main() -> None:  # noqa: PLR0915 - sequential figure composition
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="Output basename, without suffix"
    )
    args = parser.parse_args()
    repo = args.repo.resolve()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(output.parent / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import LogLocator, NullFormatter

    sys.path.insert(0, str(repo))
    import hazma
    from hazma import spectra
    from hazma.parameters import electron_mass, neutral_pion_mass

    if Path(hazma.__file__).resolve().parent != repo / "hazma":
        raise RuntimeError("Hazma import does not belong to --repo")
    reference = Reference(neutral_pion_mass, electron_mass)
    providers = [
        spectra.dnde_positron_neutral_pion,
        spectra.dnde_photon_neutral_pion_dalitz,
    ]
    means = [reference.mean_energy(True), reference.mean_energy(False)]
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["cmr10"],
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
            "font.size": 12,
            "axes.titlesize": 14,
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "axes.linewidth": 0.9,
            "legend.frameon": False,
            "savefig.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(10, 9.3))
    fig.subplots_adjust(
        left=0.095, right=0.98, bottom=0.145, top=0.79, hspace=0.39, wspace=0.27
    )
    fig.suptitle(
        r"Neutral-pion Dalitz spectra: $\pi^0\to\gamma e^+e^-$", y=0.99, fontsize=18
    )
    fig.text(
        0.5,
        0.937,
        r"Per source pion; finite $m_e$; leading-order shape with measured form factor",
        ha="center",
        fontsize=13,
    )
    fig.text(
        0.5,
        0.90,
        r"$B_D=0.01174$ (PDG 2025), $a_\pi=0.0315$ (MAMI 2026); $M=134.9768$ MeV",
        ha="center",
        fontsize=12,
    )
    fig.legend(
        handles=[
            Line2D([], [], color="#333333", lw=2, label="Hazma public API"),
            Line2D(
                [],
                [],
                color="#333333",
                marker="o",
                mfc="white",
                ls="none",
                label="Independent Kroll--Wada integral",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.885),
        ncol=2,
        fontsize=12,
    )
    evidence = []
    for row, gamma in enumerate([1.0, 2.0]):
        gb = np.sqrt(gamma**2 - 1)
        for column, (provider, color, charged) in enumerate(
            zip(providers, [BLUE, ORANGE], [True, False], strict=True)
        ):
            ax = axes[row, column]
            lower = electron_mass if charged else 0.03
            rest_max = neutral_pion_mass / 2 if charged else reference.gmax
            end = gamma * rest_max + gb * np.sqrt(
                rest_max**2 - (electron_mass**2 if charged else 0)
            )
            # Endpoint clustering resolves the finite-mass photon rollover.
            energy = np.unique(
                np.r_[
                    np.geomspace(lower * 1.00001, end * 0.999, 360),
                    end - np.geomspace(1e-7, min(2.0, end - lower), 200),
                    end,
                ]
            )
            energy = energy[(energy >= lower) & (energy <= end)]
            values = provider(energy, gamma * neutral_pion_mass)
            ax.plot(energy, values, color=color, lw=2, ls="-" if charged else "--")
            points = (
                np.array([0.52, 0.7, 1, 3, 10, 25, 45, 60, 67, 67.45])
                if charged and row == 0
                else (
                    np.array([2, 10, 30, 50, 60, 65, 67, 67.4, 67.48])
                    if row == 0
                    else np.array([0.6, 1, 3, 10, 30, 60, 100, 150, 210, 240])
                )
            )
            expected = np.array([reference.spectrum(e, gamma, charged) for e in points])
            actual = provider(points, gamma * neutral_pion_mass)
            relative = actual / expected - 1
            # Log-energy integration resolves both low-energy support and the
            # narrow photon endpoint. The checks constrain per-pion normalization.
            moments = [
                integrate(
                    lambda z, power=power, provider=provider, gamma=gamma: float(
                        np.exp((power + 1) * z)
                        * provider(np.exp(z), gamma * neutral_pion_mass)
                    ),
                    float(np.log(electron_mass if charged else 1e-9)),
                    float(np.log(end)),
                )
                for power in (0, 1)
            ]
            np.testing.assert_allclose(moments, [BR, gamma * means[column]], rtol=2e-6)
            np.testing.assert_allclose(actual, expected, rtol=2e-6)
            assert np.all(np.isfinite(values)) and np.all(values >= 0)
            assert provider(end, gamma * neutral_pion_mass) == 0
            ax.plot(points, expected, "o", ms=5, mfc="white", mec=color, mew=1.1)
            ax.set_xlim(0, 70 if row == 0 else 260)
            ax.set_yscale("log")
            ax.set_ylim(
                (2e-6, 8e-4)
                if charged and row == 0
                else (1e-7, 0.8) if row == 0 else (2e-7, 7e-4)
            )
            ax.grid(True, which="major", alpha=0.17, lw=0.6)
            for spine in ax.spines.values():
                spine.set_visible(True)
            ax.set_title(
                (r"$e^+$ (one charge)" if charged else r"$\gamma$ (Dalitz only)")
                + (r", rest" if row == 0 else r", boosted ($\gamma_\pi=2$)"),
                pad=8,
            )
            ax.set_xlabel(r"Total daughter energy $E$ [MeV]")
            ax.set_ylabel(r"$dN/dE$ [MeV$^{-1}$ pion$^{-1}$]")
            ax.text(
                0.04,
                0.06,
                rf"$N={BR:.5f}$; $\int E\,dN={gamma*means[column]:.4f}$ MeV",
                transform=ax.transAxes,
                fontsize=11,
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.9,
                    "pad": 2,
                },
            )
            evidence.append(
                {
                    "gamma": gamma,
                    "particle": "positron" if charged else "photon",
                    "energy_MeV": points.tolist(),
                    "hazma": actual.tolist(),
                    "reference": expected.tolist(),
                    "relative_residual": relative.tolist(),
                    "max_abs_relative_residual": float(np.max(abs(relative))),
                    "expected_count_per_pion": BR,
                    "measured_count_per_pion": moments[0],
                    "measured_energy_per_pion_MeV": moments[1],
                    "reference_energy_per_pion_MeV": gamma * means[column],
                    "support_upper_MeV": end,
                }
            )
            if row == 0 and not charged:
                inset = ax.inset_axes([0.13, 0.48, 0.47, 0.42])
                delta = np.geomspace(1e-6, 1.0, 250)
                inset.loglog(
                    delta,
                    provider(reference.gmax - delta, neutral_pion_mass),
                    color=ORANGE,
                    ls="--",
                    lw=1.4,
                )
                ds = np.geomspace(2e-6, 0.8, 9)
                inset.loglog(
                    ds,
                    [reference.rest(reference.gmax - d, False) for d in ds],
                    "o",
                    ms=3,
                    mfc="white",
                    mec=ORANGE,
                )
                inset.set_xlabel(r"$E_{\max}-E$ [MeV]", fontsize=10, labelpad=1)
                inset.set_ylabel(r"$dN/dE$", fontsize=10, labelpad=1)
                inset.set_title(r"Endpoint: $E_{\max}=67.4845$ MeV", fontsize=10, pad=3)
                inset.tick_params(labelsize=9)
                inset.xaxis.set_major_locator(LogLocator(base=10, numticks=4))
                inset.xaxis.set_minor_formatter(NullFormatter())
                inset.grid(alpha=0.17)
    fig.text(
        0.5,
        0.073,
        r"Each integral is $B_D$; $e^-=e^+$; boosted row: $E_\pi=269.9536$ MeV.",
        ha="center",
        fontsize=12,
    )
    fig.text(
        0.5,
        0.044,
        r"Energy closure: $2\int E\,dN_{e^+}+\int E\,dN_\gamma=B_D E_\pi$. Markers are theory, not data.",
        ha="center",
        fontsize=12,
    )
    fig.text(
        0.5,
        0.017,
        "Leading-order shape only; no radiative corrections or double-Dalitz contribution.",
        ha="center",
        fontsize=11,
    )
    fig.savefig(output.with_suffix(".png"), dpi=200)
    fig.savefig(output.with_name(output.name + "-800px").with_suffix(".png"), dpi=80)
    fig.savefig(output.with_suffix(".pdf"))

    def git(*command: str) -> str:
        return subprocess.check_output(
            ["git", "-C", str(repo), *command], text=True
        ).strip()

    changed = git("status", "--porcelain")
    paths = [
        "hazma/spectra/_neutral_pion.py",
        "hazma/spectra/__init__.py",
        "hazma/spectra/_photon/__init__.py",
        "hazma/spectra/_positron/__init__.py",
        "hazma/parameters.py",
    ]
    metadata = {
        "head": git("rev-parse", "HEAD"),
        "branch": git("branch", "--show-current"),
        "dirty": bool(changed),
        "status_porcelain": changed.splitlines(),
        "sha256": {
            p: hashlib.sha256((repo / p).read_bytes()).hexdigest() for p in paths
        },
        "inputs": {
            "branching": BR,
            "slope": SLOPE,
            "pion_mass_MeV": neutral_pion_mass,
            "electron_mass_MeV": electron_mass,
        },
        "reference": "Independent adaptive pair-mass/angle marginal and E* boost convolution; no production helper imports",
        "panels": evidence,
        "energy_closure_relative_residual": (2 * means[0] + means[1])
        / (BR * neutral_pion_mass)
        - 1,
        "reproduce": ".venv/bin/python dalitz_figure.py --repo . --output dalitz",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        json.dumps(
            {
                "head": metadata["head"],
                "dirty": metadata["dirty"],
                "max_relative_residual": max(
                    p["max_abs_relative_residual"] for p in evidence
                ),
                "energy_closure_relative_residual": metadata[
                    "energy_closure_relative_residual"
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

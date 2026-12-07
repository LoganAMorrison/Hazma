"""Compare public pseudoscalar observables with independent integral references.

Run with a complete Hazma checkout: python observables_figure.py --repo REPO
--output OUTPUT_DIRECTORY. Writes an 800-pixel figure and a JSON receipt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo))
    from hazma import parameters
    from hazma.pseudo_scalar_mediator import PseudoScalarMediator

    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["cmr10"],
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
            "font.size": 11,
            "axes.titlesize": 12,
            "legend.fontsize": 10,
        }
    )
    model = PseudoScalarMediator(
        40, 55, 1, photon_contact=0.5184522156033251, scale=1000
    )
    q = 110.001
    bfs = model.annihilation_branching_fractions(q)
    beta = np.sqrt((q - 110) * (q + 110)) / q
    center, half = q / 4, q / 4 * beta
    energies = np.linspace(20, 35, 501)
    fold = model.total_conv_spectrum_fn(20, 35, q, lambda _: 0.1)

    def gaussian(measured, true):
        return np.exp(-0.5 * ((measured - true) / (0.1 * true)) ** 2) / (
            np.sqrt(2 * np.pi) * 0.1 * true
        )

    def reference_fold(measured):
        # Two mediators each yield two photons; production branching is applied.
        box = (
            2
            * bfs["a a"]
            * quad(
                lambda t: gaussian(measured, center + half * t),
                -1,
                1,
                epsabs=1e-14,
                epsrel=1e-11,
            )[0]
        )
        return box + 2 * bfs["g g"] * gaussian(measured, q / 2)

    reference = np.array([reference_fold(e) for e in energies])
    actual = fold(energies)
    probability = lambda e: ndtr((35 - e) / (0.1 * e)) - ndtr((20 - e) / (0.1 * e))
    expected_area = 2 * bfs["a a"] * quad(
        lambda t: probability(center + half * t), -1, 1, epsabs=1e-13
    )[0] + 2 * bfs["g g"] * probability(q / 2)
    area = float(fold.integral(20, 35))

    electron = PseudoScalarMediator(147, 112, 0.31, g_e=0.001)
    q2, ma = 310.0, 112.0
    gamma = q2 / (2 * ma)
    beta2 = np.sqrt(1 - 1 / gamma**2)
    mass, alpha = parameters.electron_mass, parameters.alpha_em
    rest_endpoint = ma / 2 * (1 - (2 * mass / ma) ** 2)
    endpoint = gamma * (1 + beta2) * rest_endpoint
    photon_edge = q2 / 4 * (1 + beta2)
    widths = electron.partial_widths()
    be, bg = widths["e e"] / widths["total"], widths["g g"] / widths["total"]

    def endpoint_reference(energy):
        lower = energy / (gamma * (1 + beta2))
        upper = min(rest_endpoint, energy / (gamma * (1 - beta2)))

        def integrand(rest):
            x = 2 * rest / ma
            # One electron's AP kernel, independently transcribed from its formula.
            ap = (
                alpha
                / (2 * np.pi)
                * (1 + (1 - x) ** 2)
                / x
                * (np.log(ma**2 * (1 - x) / mass**2) - 1)
                * 2
                / ma
            )
            return ap / rest

        radiation = (
            0
            if lower >= upper
            else 4
            * be
            * quad(integrand, lower, upper, epsabs=0, epsrel=1e-11)[0]
            / (2 * beta2 * gamma)
        )
        box_lo = q2 / 4 * (1 - beta2)
        box = 4 * bg / (photon_edge - box_lo) if box_lo <= energy <= photon_edge else 0
        return radiation + box

    # Resolve the tiny separation between the AP and triangle-box endpoints.
    x = np.unique(
        np.r_[
            np.linspace(129.5, endpoint, 220, endpoint=False),
            np.linspace(endpoint, photon_edge, 35, endpoint=False),
            photon_edge + 1e-7,
            132.0,
        ]
    )
    observed = electron.dnde_photon(x, q2, "a a")
    independent = np.array([endpoint_reference(e) for e in x])
    positive = independent > 0
    residual = np.full_like(x, np.nan)
    residual[positive] = observed[positive] / independent[positive] - 1
    band = (129.5, 132.0)
    area2 = quad(
        endpoint_reference,
        *band,
        points=[endpoint, photon_edge],
        epsabs=1e-14,
        epsrel=1e-8,
    )[0]
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(8, 6.4),
        dpi=100,
        sharex="col",
        gridspec_kw={"height_ratios": [3, 1]},
        layout="constrained",
    )
    blue, orange = "#1764ab", "#c45616"
    axes[0, 0].plot(energies, actual * 1e3, color=blue, label="Public model")
    axes[0, 0].plot(
        energies, reference * 1e3, "--", color=orange, label="Independent integral"
    )
    axes[0, 0].axvspan(center - half, center + half, color="0.7", alpha=0.35)
    axes[0, 0].annotate(
        "True box edges",
        xy=(center, 0),
        xytext=(22, 0.25),
        arrowprops={"arrowstyle": "->", "color": "0.35"},
    )
    axes[0, 0].set_title(r"Narrow photon box: $\sqrt{s}=110.001$ MeV")
    axes[0, 0].set_ylabel(r"$10^3\,dN_\gamma/dE$ [MeV$^{-1}$]")
    axes[0, 0].text(
        0.03,
        0.94,
        f"20–35 MeV count = {area:.8f}\nArea residual = {area / expected_area - 1:+.2e}",
        va="top",
        transform=axes[0, 0].transAxes,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )
    axes[0, 0].legend(frameon=False, loc="lower right", fontsize=8)
    axes[1, 0].plot(energies, (actual / reference - 1) * 1e6, color=blue)
    axes[1, 0].set_ylabel(r"Residual [$10^{-6}$]")
    axes[1, 0].set_xlabel("Reconstructed photon energy [MeV]")
    axes[0, 1].plot(x, observed * 1e7, color=blue)
    axes[0, 1].plot(x, independent * 1e7, "--", color=orange)
    axes[0, 1].axvline(endpoint, color="0.4", lw=0.8, ls=":")
    axes[0, 1].annotate(
        f"AP endpoint\n{endpoint:.4f} MeV",
        xy=(endpoint, 0),
        xytext=(130.45, 0.7),
        arrowprops={"arrowstyle": "->", "color": "0.35"},
    )
    axes[0, 1].set_title(r"Boosted electron radiation: $\sqrt{s}=310$ MeV")
    axes[0, 1].set_ylabel(r"$10^7\,dN_\gamma/dE$ [MeV$^{-1}$]")
    axes[0, 1].text(
        0.03,
        0.94,
        f"129.5–132 MeV reference area\n{area2:.4e} photons / pair event",
        va="top",
        transform=axes[0, 1].transAxes,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )
    axes[1, 1].plot(x, residual * 1e12, color=blue)
    axes[1, 1].set_ylabel(r"Residual [$10^{-12}$]")
    axes[1, 1].set_xlabel("True photon energy [MeV]")
    for ax in axes.flat:
        ax.grid(alpha=0.2, linewidth=0.6)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.8)
    for ax in axes[1]:
        ax.axhline(0, color="0.4", lw=0.7)
    fig.savefig(args.output / "observables.png")
    fig.savefig(args.output / "observables.pdf")
    plt.close(fig)
    modules = sorted(
        (name, module)
        for name, module in sys.modules.items()
        if name.startswith("hazma") and getattr(module, "__file__", None)
    )
    hashes = {
        name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        for name, module in modules
        if Path(module.__file__).is_file()
    }
    receipt = {
        "commit": git(repo, "rev-parse", "HEAD"),
        "working_tree_dirty": bool(git(repo, "status", "--porcelain")),
        "source_sha256": hashes,
        "cards": {
            "box": {
                "mx_MeV": 40,
                "ma_MeV": 55,
                "g_chi": 1,
                "photon_contact": 0.5184522156033251,
                "scale_MeV": 1000,
                "q_MeV": q,
                "box_edges_MeV": [center - half, center + half],
                "fractional_resolution": 0.1,
            },
            "electron": {
                "mx_MeV": 147,
                "ma_MeV": 112,
                "g_chi": 0.31,
                "g_e": 0.001,
                "q_MeV": q2,
                "AP_endpoint_MeV": endpoint,
                "photon_box_endpoint_MeV": photon_edge,
            },
        },
        "assumptions": [
            "Unlisted model couplings are zero; default scale applies to electron card.",
            "Gaussian width is 0.1 times true energy; photon fold includes production branching and primary gamma lines.",
            "Electron panel is per mediator-pair event; independent AP plus triangle photon box uses public physical partial widths.",
            "References independently implement integrals but share public physical constants, branching fractions and partial widths.",
            "Residual is model/reference minus one; zero-reference endpoint samples are omitted.",
            "Default detector spline uses 1000 knots; figure dimensions are 800 by 640 pixels.",
        ],
        "metrics": {
            "box_in_band_actual": area,
            "box_in_band_reference": expected_area,
            "box_area_relative_residual": area / expected_area - 1,
            "box_max_abs_point_relative_residual": float(
                np.max(np.abs(actual / reference - 1))
            ),
            "electron_reference_band_area": area2,
            "electron_max_abs_relative_residual": float(np.nanmax(np.abs(residual))),
            "endpoint_probe_actual": float(
                electron.dnde_photon(130.93273641176694, q2, "a a")
            ),
            "endpoint_probe_reference": endpoint_reference(130.93273641176694),
        },
    }
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    assert abs(area / expected_area - 1) < 2e-6
    assert np.nanmax(np.abs(residual)) < 1e-7
    print(json.dumps(receipt["metrics"], indent=2))


if __name__ == "__main__":
    main()

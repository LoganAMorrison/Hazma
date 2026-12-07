"""Standalone public-input pair-production and two-decay acceptance figure.

Run with the target repository's editable Python:
    python pair_figure.py --repo /path/to/Hazma --output /path/to/output

The external-spinor oracle is self-contained. It does not import test helpers,
private research inputs, saved references, or another checkout. A JSON receipt
records the exact source state and all public physical inputs.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np
from scipy.integrate import quad


def external_spin_sum(cme, mx, ma, cosine):
    """Coherent sum over explicit u/v spinors, averaged over four initial spins."""
    identity = mp.eye(4)
    gamma0 = mp.diag([1, 1, -1, -1])
    gamma5 = mp.matrix([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]])
    gamma1 = mp.matrix([[0, 0, 0, 1], [0, 0, 1, 0], [0, -1, 0, 0], [-1, 0, 0, 0]])
    gamma3 = mp.matrix([[0, 0, 1, 0], [0, 0, 0, -1], [-1, 0, 0, 0], [0, 1, 0, 0]])
    energy = cme / 2
    p, k = mp.sqrt(energy**2 - mx**2), mp.sqrt(energy**2 - ma**2)
    kx, kz = k * mp.sqrt(1 - cosine**2), k * cosine
    operator = mp.zeros(4)
    for sign in [-1, 1]:
        qx, qz = -sign * kx, p - sign * kz
        denominator = -(qx**2) - qz**2 - mx**2
        operator += (
            gamma5 * (-qx * gamma1 - qz * gamma3 + mx * identity) * gamma5 / denominator
        )
    norm = mp.sqrt(energy + mx)
    result = mp.mpf(0)
    for spin in [0, 1]:
        basis = [mp.mpf(int(spin == i)) for i in range(2)]
        lower = [p * basis[0] / (energy + mx), -p * basis[1] / (energy + mx)]
        u = norm * mp.matrix(basis + lower)
        for antispin in [0, 1]:
            anti = [mp.mpf(int(antispin == i)) for i in range(2)]
            upper = [-p * anti[0] / (energy + mx), p * anti[1] / (energy + mx)]
            v = norm * mp.matrix(upper + anti)
            amplitude = (v.transpose_conj() * gamma0 * operator * u)[0]
            result += abs(amplitude) ** 2 / 4
    return result


def reference_rate(cme, mx, ma, coupling):
    """60-digit external spinors, full angular quadrature, identical-aa factor."""
    # Exact binary64 inputs distinguish input rounding from production error.
    with mp.workdps(60):
        e, m, a, g = [mp.mpf(float(value)) for value in (cme, mx, ma, coupling)]
        integral = mp.quad(lambda z: external_spin_sum(e, m, a, z), [-1, 0, 1])
        result = g**4 * mp.sqrt(1 - 4 * a**2 / e**2) * integral / (32 * mp.pi * e**2)
        return float(result), mp.nstr(result, 58)


def compare(pair, energy, mx, ma, coupling, label):
    reference, text = reference_rate(energy, mx, ma, coupling)
    actual = pair.annihilation_rate(energy, mx, ma, coupling)
    return {
        "label": label,
        "cme_mev": float(energy),
        "dm_mass_mev": mx,
        "mediator_mass_mev": ma,
        "g_chi": coupling,
        "rate_mev_minus_2": actual,
        "external_spinor_rate_mev_minus_2": text,
        "relative_residual": actual / reference - 1,
    }


def git(repo, *arguments):
    return subprocess.check_output(
        ["git", "-C", str(repo), *arguments], text=True
    ).strip()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    repo, output = args.repo.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(repo))
    pair = importlib.import_module("hazma.pseudo_scalar_mediator._pair")
    imported = Path(pair.__file__).resolve()
    imported.relative_to(repo)  # Refuse a stale editable import from another checkout.
    source_paths = [
        "hazma/pseudo_scalar_mediator/_pair.py",
        "test/pseudo_scalar_mediator/test_pair.py",
    ]
    source_before = {name: digest(repo / name) for name in source_paths}
    head = git(repo, "rev-parse", "HEAD")
    status = git(repo, "status", "--porcelain=v1", "--untracked-files=all")
    mx, ma, coupling = 147.0, 112.0, 0.31
    offsets = np.array([1e-10, 1e-7, 1e-4, 1e-2, 0.05, 0.1])
    rate_checks = [
        compare(pair, 2 * mx * (1 + delta), mx, ma, coupling, "pair-open")
        | {"fractional_threshold_offset": float(delta)}
        for delta in offsets
    ]
    threshold_cards = [
        (147.0, 112.0, 2, "Incoming", "#0072b2", "-"),
        (80.0, 170.0, 5, "Outgoing", "#d55e00", "--"),
        (100.0, 100.0, 7, "Coincident", "#009e73", "-."),
    ]
    threshold_checks = []
    for m, a, power, label, _, _ in threshold_cards:
        for delta in [1e-9, 1e-5, 1e-3]:
            threshold_checks.append(
                compare(pair, 2 * max(m, a) * (1 + delta), m, a, coupling, label)
                | {"threshold_power": power, "fractional_threshold_offset": delta}
            )

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["cmr10"],
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
            "axes.unicode_minus": False,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(8, 6.6), layout="constrained")
    ax_rate, ax_residual, ax_threshold, ax_box = axes.ravel()
    deltas = np.geomspace(1e-11, 0.13, 300)
    energies = 2 * mx * (1 + deltas)
    ax_rate.loglog(
        energies - 2 * mx,
        pair.annihilation_rate(energies, mx, ma, coupling),
        color="#0072b2",
        label="Coherent exact rate",
    )
    ax_rate.loglog(
        [row["cme_mev"] - 2 * mx for row in rate_checks],
        [float(row["external_spinor_rate_mev_minus_2"]) for row in rate_checks],
        "o",
        color="#d55e00",
        ms=4,
        label="60-digit spinors",
    )
    ax_rate.set(
        title="Pair-open production",
        xlabel=r"$\sqrt{s}-2m_\chi$ [MeV]",
        ylabel=r"$\sigma v_{\rm M}$ [MeV$^{-2}$]",
    )
    ax_rate.legend(frameon=False, loc="upper left")
    ax_rate.text(
        0.97,
        0.06,
        r"$m_\chi=147,\ m_a=112$ MeV" + "\n" + r"$g_\chi=0.31$",
        transform=ax_rate.transAxes,
        ha="right",
        fontsize=9,
    )
    for label, checks, color, marker in [
        ("Pair-open", rate_checks, "#0072b2", "o"),
        ("Threshold cards", threshold_checks, "#d55e00", "x"),
    ]:
        ax_residual.semilogx(
            [row["fractional_threshold_offset"] for row in checks],
            [row["relative_residual"] / 1e-14 for row in checks],
            linestyle="none",
            marker=marker,
            ms=4,
            color=color,
            label=label,
        )
    ax_residual.axhline(0, color="0.5", linewidth=0.7)
    ax_residual.set(
        title="Independent spinor comparison",
        xlabel=r"$(\sqrt{s}-E_{\rm th})/E_{\rm th}$",
        ylabel=r"Relative residual [$10^{-14}$]",
    )
    ax_residual.legend(frameon=False, loc="best")
    max_residual = max(
        abs(row["relative_residual"]) for row in rate_checks + threshold_checks
    )
    exponent = int(np.floor(np.log10(max_residual))) if max_residual else 0
    mantissa = max_residual / 10.0**exponent
    ax_residual.text(
        0.96,
        0.05,
        rf"Max: ${mantissa:.1f}\times10^{{{exponent}}}$",
        transform=ax_residual.transAxes,
        ha="right",
        fontsize=9,
    )
    beta = np.geomspace(1e-6, 0.05, 250)
    for m, a, power, label, color, style in threshold_cards:
        threshold = 2 * max(m, a)
        es = threshold / np.sqrt(1 - beta**2)
        measured = np.sqrt((es - threshold) * (es + threshold)) / es
        if power == 2:
            q = a / m
            coefficient = (
                4
                * coupling**4
                * (1 - q * q) ** 2.5
                / (24 * np.pi * m**2 * (2 - q * q) ** 4)
            )
        elif power == 5:
            r = 1 - (m / a) ** 2
            coefficient = coupling**4 * r / (2 * np.pi * a**2) * (1 / 3 - r / 5)
        else:
            coefficient = coupling**4 / (6 * np.pi * m**2)
        scaled = pair.annihilation_rate(es, m, a, coupling) / (
            coefficient * measured**power
        )
        ax_threshold.semilogx(
            measured,
            scaled,
            color=color,
            linestyle=style,
            label=label + rf": $\beta^{power}$",
        )
        matches = [row for row in threshold_checks if row["label"] == label]
        oracle_beta = np.array(
            [
                np.sqrt((row["cme_mev"] - threshold) * (row["cme_mev"] + threshold))
                / row["cme_mev"]
                for row in matches
            ]
        )
        oracle_scaled = np.array(
            [float(row["external_spinor_rate_mev_minus_2"]) for row in matches]
        ) / (coefficient * oracle_beta**power)
        ax_threshold.semilogx(
            oracle_beta, oracle_scaled, "o", color=color, ms=3, markerfacecolor="white"
        )
    ax_threshold.set(
        title="Threshold cancellations",
        xlabel=r"Threshold speed $\beta$",
        ylabel="Rate / leading analytic rate",
    )
    ax_threshold.legend(frameon=False, loc="lower left")
    energy, branching = 310.0, 0.37
    speed = np.sqrt(1 - (2 * ma / energy) ** 2)
    lower, upper = energy / 4 * (1 - speed), energy / 4 * (1 + speed)
    height = 4 * branching / (upper - lower)
    photons = np.linspace(0, 160, 2000)
    box = pair.photon_line_box(photons, energy, ma, branching)
    ax_box.plot(photons, box, color="#0072b2", linewidth=1.8)
    for edge, name in [(lower, "-"), (upper, "+")]:
        ax_box.axvline(edge, color="#d55e00", linestyle="--", linewidth=1.1)
        ax_box.plot(
            edge,
            height,
            "o",
            color="#d55e00",
            ms=6,
            markerfacecolor="white",
            markeredgewidth=1.6,
        )
        ax_box.annotate(
            rf"$E_{name}={edge:.1f}$",
            (edge, height),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
        )
    ax_box.set(
        title=r"Two isotropic $a\to\gamma\gamma$ decays",
        xlabel="Photon energy [MeV]",
        ylabel=r"$dN_\gamma/dE$ [MeV$^{-1}$]",
        ylim=(-0.0007, 0.019),
    )
    ax_box.text(
        0.05,
        0.15,
        r"$N_\gamma=4\,\mathrm{BR}_{\gamma\gamma}=1.48$"
        + "\n"
        + r"$\int E\,dN_\gamma=114.7$ MeV",
        transform=ax_box.transAxes,
        fontsize=9,
    )
    ax_box.text(
        0.96,
        0.50,
        r"$\mathrm{BR}_{\gamma\gamma}=0.37$" + "\n" + r"$\sqrt{s}=310$ MeV",
        transform=ax_box.transAxes,
        ha="right",
        fontsize=9,
    )
    for index, ax in enumerate(axes.ravel()):
        ax.grid(alpha=0.15)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.8)
        ax.text(-0.12, 1.06, "abcd"[index], transform=ax.transAxes, fontweight="bold")
    fig.savefig(output / "pair_acceptance.png", dpi=100)
    fig.savefig(output / "pair_acceptance.pdf")
    count = quad(
        lambda e: pair.photon_line_box(e, energy, ma, branching),
        lower,
        upper,
        epsabs=1e-12,
        epsrel=1e-12,
    )[0]
    photon_energy = quad(
        lambda e: e * pair.photon_line_box(e, energy, ma, branching),
        lower,
        upper,
        epsabs=1e-10,
        epsrel=1e-12,
    )[0]
    interior = np.linspace(lower, upper, 31)[1:-1]
    box_error = float(
        np.max(
            np.abs(pair.photon_line_box(interior, energy, ma, branching) / height - 1)
        )
    )
    source_after = {name: digest(repo / name) for name in source_paths}
    if source_before != source_after or head != git(repo, "rev-parse", "HEAD"):
        raise RuntimeError("Source changed during figure evaluation.")
    checks = {
        "independent_spinor_rates_rtol_4e_minus_14": max_residual <= 4e-14,
        "photon_count_rtol_2e_minus_14": abs(count / (4 * branching) - 1) <= 2e-14,
        "photon_energy_rtol_2e_minus_14": abs(photon_energy / (energy * branching) - 1)
        <= 2e-14,
        "photon_box_height_rtol_2e_minus_14": box_error <= 2e-14,
    }
    receipt = {
        "schema": "hazma-pair-figure-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_head": head,
        "source_branch": git(repo, "branch", "--show-current"),
        "source_status_porcelain": status.splitlines(),
        "source_dirty": bool(status),
        "imported_module_relative_path": str(imported.relative_to(repo)),
        "source_sha256": source_after,
        "figure_script_sha256": digest(Path(__file__).resolve()),
        "public_inputs": {
            "interaction": "L_int=-i g_chi a chibar gamma5 chi",
            "pair_open_card": {
                "dm_mass_mev": mx,
                "mediator_mass_mev": ma,
                "g_chi": coupling,
            },
            "production_offsets": offsets.tolist(),
            "threshold_cards": [
                {"dm_mass_mev": m, "mediator_mass_mev": a, "power": power}
                for m, a, power, *_ in threshold_cards
            ],
            "threshold_offsets": [1e-9, 1e-5, 1e-3],
            "photon_box": {
                "cme_mev": energy,
                "mediator_mass_mev": ma,
                "branching_fraction": branching,
                "branching_role": "test weight; physical model supplies decay branching",
            },
        },
        "rate_checks": rate_checks,
        "threshold_checks": threshold_checks,
        "maximum_absolute_relative_spinor_residual": max_residual,
        "checks": checks,
        "photon_box": {
            "lower_endpoint_mev": lower,
            "upper_endpoint_mev": upper,
            "count_integral": count,
            "expected_count": 4 * branching,
            "energy_integral_mev": photon_energy,
            "expected_energy_mev": energy * branching,
            "maximum_interior_relative_residual": box_error,
        },
        "dimensions_pixels": [800, 660],
        "artifacts": ["pair_acceptance.png", "pair_acceptance.pdf", "receipt.json"],
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    if not all(checks.values()):
        raise RuntimeError("Numerical figure acceptance failed; inspect receipt.json.")
    print(
        json.dumps(
            {
                "source_head": head,
                "source_dirty": bool(status),
                "spinor_samples": len(rate_checks) + len(threshold_checks),
                "maximum_absolute_relative_spinor_residual": max_residual,
                "photon_count": count,
                "photon_energy_mev": photon_energy,
            }
        )
    )


if __name__ == "__main__":
    main()

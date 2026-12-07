"""Exclusive three-pion stable yields and independent count closure.

Supply --repo for one clean integrated checkout and --output for artifacts.
--reference-only renders count arithmetic and endpoint support without Hazma.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid

INPUT = dict(
    dm_mass_mev=40.0,
    mediator_mass_mev=320.0,
    scale_mev=1e6,
    g_p=0.07,
    c_g=1.0,
    theory="hls",
)
ARITHMETIC_ATOL = 1e-15
MIN_POINTS = 101
N_PIONS = 3
Q = 450.0
ANOMALY_MASS = 850.0
BRANCHES = dict(dalitz=0.01174, pion_mu=0.999877, pion_e=0.000123)
MASS = dict(e=0.5109989461, charged=139.57039, neutral=134.9768)
CHANNELS = ("pi pi pi0", "pi0 pi0 pi0")
LABELS = (r"$\pi^+\pi^-\pi^0$", r"$3\pi^0$")
COLORS = ("#0072B2", "#D55E00", "#009E73")


def counts() -> dict[str, list[float]]:
    """e+ per event and flavor-summed neutrino counts, without production BF."""
    bd, bm, be = BRANCHES.values()
    assert abs(bm + be - 1.0) < ARITHMETIC_ATOL
    return {
        "positron": [bm + be + bd, 3 * bd],
        "charged_neutrino": [2 * (bm + be), 4 * bm, 0.0],
    }


def endpoints(production_mass: float) -> dict[str, float]:
    """Conservative lab support with common-mass production and fixed gamma.

    A pion's maximal production energy is (q²-3m_prod²)/(2q). Physical
    decay masses replace m_prod at fixed gamma, so this is not a physical-
    mass three-body endpoint. A neutrino obeys E* <= (m_pi²-m_e²)/(2m_pi).
    The neutral Dalitz positron obeys E* <= m_pi0/2. The direct charged
    pi->e nu positron has E*=(m_pi²+m_e²)/(2m_pi), giving the conservative
    positron bound even though that branch is rare.
    """
    gamma = (Q**2 - 3 * production_mass**2) / (2 * Q * production_mass)
    if gamma <= 1:
        raise ValueError("The synthetic source requires open three-pion production")
    gb = np.sqrt(gamma**2 - 1)
    mc, mn, me = MASS["charged"], MASS["neutral"], MASS["e"]
    ec = (mc**2 + me**2) / (2 * mc)
    pc = (mc**2 - me**2) / (2 * mc)
    return dict(
        gamma_max=gamma,
        charged_positron=gamma * ec + gb * pc,
        neutral_positron=gamma * mn / 2 + gb * np.sqrt((mn / 2) ** 2 - me**2),
        neutrino=(gamma + gb) * (mc**2 - me**2) / (2 * mc),
    )


def load(repo: Path) -> tuple[object, str]:
    sys.path.insert(0, str(repo.resolve()))
    names = (
        "hazma",
        "hazma._core",
        "hazma.pseudo_scalar_mediator._model",
        "hazma.pseudo_scalar_mediator._source",
    )
    modules = [importlib.import_module(name) for name in names]
    for module in modules:
        if not Path(module.__file__).resolve().is_relative_to(repo.resolve() / "hazma"):
            raise RuntimeError(
                "An implementation import lies outside the requested checkout"
            )
    if subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain"], text=True
    ).strip():
        raise RuntimeError("A clean integrated checkout is required")
    head = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    source = modules[3].PseudoScalarSource(**INPUT)
    return (
        modules[2].PseudoScalarMediator.from_source(source, anomaly_mass=ANOMALY_MASS),
        head,
    )


def main() -> None:  # noqa: PLR0912, PLR0915 - linear standalone figure workflow
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--points", type=int, default=401)
    args = parser.parse_args()
    if not args.reference_only and args.repo is None:
        parser.error("--repo is required for an implementation comparison")
    if args.points < MIN_POINTS:
        parser.error("--points must be at least 101")
    args.output.mkdir(parents=True, exist_ok=True)
    expected = counts()
    np.testing.assert_allclose(expected["positron"], [1.01174, 0.03522], rtol=1e-15)
    np.testing.assert_allclose(
        expected["charged_neutrino"], [2.0, 3.999508, 0.0], rtol=1e-15
    )
    receipt = dict(
        synthetic=True,
        reference_arithmetic_status="passed",
        differential_count_rtol=0.01,
        grid_convergence_rtol=0.005,
        input=INPUT,
        cme_mev=Q,
        anomaly_mass_mev=ANOMALY_MASS,
        decay_branches=BRANCHES,
        reference_counts=expected,
        reference="Pion decay multiplicity and accepted PDG branch arithmetic; exact conditional marginal normalization; two-body endpoint bounds",
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        git_head=None,
        implementation_status="unrun",
        errors={},
        approximation="Common-mass production; physical decay masses at fixed pion gamma",
    )
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    model = None
    # Reference support uses the neutral-pion common mass; integrated mode
    # obtains that declared mass from the actual production provider.
    production_mass = MASS["neutral"]
    marginals = {}
    if not args.reference_only:
        model, receipt["git_head"] = load(args.repo)
        provider = model._source_rates.three_pion
        production_mass = float(provider.pion_mass)
        response = model._source_rates.unit_response(Q)
        for fs, channel in zip(CHANNELS, ("pi+ pi- pi0", "pi0 pi0 pi0"), strict=True):
            assert model.annihilation_sigma_v_funcs()[fs](Q) > 0
            pions = provider.marginal_nodes(Q, channel=channel, response=response)
            assert len(pions) == N_PIONS
            for pion in pions:
                np.testing.assert_allclose(np.sum(pion.weights), 1.0, rtol=2e-10)
            marginals[fs] = [
                dict(
                    label=p.label,
                    charge=int(p.charge),
                    weight_sum=float(np.sum(p.weights)),
                    energy_mean_mev=float(np.sum(p.energies * p.weights)),
                )
                for p in pions
            ]
            np.testing.assert_allclose(
                sum(row["energy_mean_mev"] for row in marginals[fs]), Q, rtol=2e-10
            )
    support = endpoints(production_mass)
    receipt["production_mass_mev"] = production_mass
    receipt["support_bounds_mev"] = support
    receipt["conditional_marginals"] = marginals
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["cmr10"],
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
            "font.size": 11,
            "axes.labelsize": 12,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    if model is None:
        ax = axes[0, 0]
        ax.bar(
            [0, 1],
            [1.0, 0.0],
            label=r"Charged cascade + $\pi^+\to e^+\nu$",
            color=COLORS[0],
        )
        ax.bar(
            [0, 1],
            [BRANCHES["dalitz"], 3 * BRANCHES["dalitz"]],
            bottom=[1.0, 0.0],
            label=r"Neutral Dalitz: $B_D$, $3B_D$",
            color=COLORS[1],
        )
        ax.set_xticks([0, 1], LABELS)
        ax.set_ylim(0, 1.2)
        ax.set(
            ylabel="Positrons per exclusive event", title="Independent count arithmetic"
        )
        ax.legend(frameon=False, fontsize=9)
        for x, value in enumerate(expected["positron"]):
            ax.text(x, value + 0.035, f"{value:.5f}", ha="center")
        axes[0, 1].bar([0, 1, 2], expected["charged_neutrino"], color=COLORS)
        axes[0, 1].set_xticks(
            [0, 1, 2],
            [
                r"$\nu_e+\bar\nu_e$",
                r"$\nu_\mu+\bar\nu_\mu$",
                r"$\nu_\tau+\bar\nu_\tau$",
            ],
        )
        axes[0, 1].set(
            ylabel="Neutrinos per charged event",
            title=r"Both charged pions counted once",
        )
        for name, value, y in (
            ("Charged e+", support["charged_positron"], 2),
            ("Dalitz e+", support["neutral_positron"], 1),
            ("Neutrino", support["neutrino"], 0),
        ):
            axes[1, 0].plot(
                [0 if y == 0 else MASS["e"], value],
                [y, y],
                lw=6,
                label=name,
                color=COLORS[2 - y],
            )
        axes[1, 0].set(
            xlabel="Product total energy [MeV]",
            yticks=[],
            title="Conservative kinematic support",
        )
        axes[1, 0].legend(frameon=False)
        axes[1, 1].text(
            0.5,
            0.5,
            "Differential spectra and cumulative closure\nawait a clean integrated implementation.\n\nNo spectral shape is inferred from counts.",
            ha="center",
            va="center",
            transform=axes[1, 1].transAxes,
        )
        axes[1, 1].set(xticks=[], yticks=[])
    else:
        # Nested uniform grids expose integration error without normalizing
        # the differential spectra to the known particle counts.
        emax = max(support.values()) * 1.03
        grid = np.linspace(0.0, emax, 2 * args.points - 1)
        positrons = [np.asarray(model.dnde_positron(grid, Q, fs)) for fs in CHANNELS]
        neutrinos = np.asarray(model.dnde_neutrino(grid, Q, CHANNELS[0]))
        np.testing.assert_equal(
            model.dnde_neutrino(grid, Q, CHANNELS[1]), np.zeros((3, len(grid)))
        )
        assert neutrinos.shape == (3, len(grid))
        for values in (*positrons, neutrinos):
            assert np.all(np.isfinite(values)) and np.min(values) >= -ARITHMETIC_ATOL
        cumulative_e = [
            cumulative_trapezoid(row, grid, initial=0.0) for row in positrons
        ]
        cumulative_nu = cumulative_trapezoid(neutrinos, grid, axis=-1, initial=0.0)
        measured = [float(row[-1]) for row in cumulative_e] + cumulative_nu[
            :, -1
        ].tolist()
        reference = expected["positron"] + expected["charged_neutrino"]
        for index, (value, target) in enumerate(zip(measured, reference, strict=True)):
            receipt["errors"][str(index)] = dict(
                measured=value, reference=target, absolute=value - target
            )
            # 1% is a figure-grid quadrature gate, not a decay-kernel precision claim.
            np.testing.assert_allclose(value, target, rtol=0.01, atol=1e-12)
        for fine, values in zip(measured, (*positrons, *neutrinos), strict=True):
            coarse = trapezoid(values[::2], grid[::2])
            np.testing.assert_allclose(coarse, fine, rtol=0.005, atol=1e-12)
        for index, (_fs, label, color) in enumerate(
            zip(CHANNELS, LABELS, COLORS[:2], strict=True)
        ):
            axes[0, 0].plot(grid, positrons[index], color=color, label=label)
            axes[1, 0].plot(
                grid,
                cumulative_e[index] / expected["positron"][index],
                color=color,
                label=label,
            )
            end = support["charged_positron" if index == 0 else "neutral_positron"]
            np.testing.assert_allclose(positrons[index][grid > end], 0.0, atol=1e-14)
        for index, label in enumerate(
            (
                r"$\nu_e+\bar\nu_e$",
                r"$\nu_\mu+\bar\nu_\mu$",
                r"$\nu_\tau+\bar\nu_\tau=0$",
            )
        ):
            axes[0, 1].plot(
                grid,
                neutrinos[index],
                color=COLORS[index],
                ls=("-", "--", ":")[index],
                label=label,
            )
            if expected["charged_neutrino"][index]:
                axes[1, 1].plot(
                    grid,
                    cumulative_nu[index] / expected["charged_neutrino"][index],
                    color=COLORS[index],
                    ls=("-", "--")[index],
                    label=label,
                )
        np.testing.assert_allclose(
            neutrinos[:, grid > support["neutrino"]], 0.0, atol=1e-14
        )
        for ax in axes[0]:
            ax.set(ylabel=r"$dN/dE$ [MeV$^{-1}$ per event]")
        for ax in axes[1]:
            ax.axhline(1.0, color=".4", ls=":")
            ax.set(
                ylabel="Cumulative yield / independent count",
                xlabel="Product total energy [MeV]",
            )
        axes[0, 0].set_title("Exclusive positron yields: neutral Dalitz included")
        axes[0, 0].set_yscale("log")
        axes[0, 0].set_ylim(bottom=1e-8)
        axes[0, 1].set_title("Charged channel: flavor-resolved neutrinos")
        axes[0, 0].axvline(
            support["neutral_positron"], color=COLORS[1], alpha=0.55, ls=":"
        )
        axes[0, 0].axvline(
            support["charged_positron"], color=COLORS[0], alpha=0.55, ls=":"
        )
        axes[0, 1].axvline(support["neutrino"], color=".4", alpha=0.55, ls=":")
        for ax in axes.ravel():
            ax.legend(frameon=False, fontsize=10)
            ax.set_xlim(0, emax)
        receipt["implementation_status"] = "passed"
        receipt["integration_points"] = len(grid)
    for ax in axes.ravel():
        ax.grid(alpha=0.17)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.8)
    title = "Synthetic three-pion events at 450 MeV"
    if not model:
        title += "\nIndependent count preview"
    fig.suptitle(title, fontsize=13)
    fig.text(
        0.5,
        0.015,
        r"$B_D=0.01174$; $N_{e^+}(3\pi^0)=3B_D$, $N_{e^+}(\pi^+\pi^-\pi^0)=1+B_D$; no production branching applied.",
        ha="center",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 0.99))
    for ext in ("png", "pdf", "svg"):
        fig.savefig(args.output / ("hadronic_stable." + ext), dpi=100)
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    plt.close(fig)
    print(receipt["implementation_status"])


if __name__ == "__main__":
    main()

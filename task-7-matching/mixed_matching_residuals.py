"""Plot comparisons from the exact-head mixed_matching_figure.py receipt."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.evaluation.read_text())
    inputs = data["inputs"]
    scale = inputs["alpha_em"] * inputs["lepton_coefficient"] / (
        np.pi * inputs["scale_mev"]
    )
    colors = ["#1764ab", "#c24d13", "#14806b"]
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["cmr10"],
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
            "axes.labelsize": 11,
            "axes.linewidth": 0.8,
        }
    )
    figure, (pair_axis, photon_axis) = plt.subplots(
        1, 2, figsize=(8, 2.85), layout="constrained"
    )
    for entry, color in zip(data["pair"], colors, strict=True):
        samples = [
            sample
            for sample in entry["samples"]
            if sample["beta"] > 0 and sample["spinor_rate_mev_minus2"] > 0
        ]
        pair_axis.semilogx(
            [sample["beta"] for sample in samples],
            [
                1e12 * (sample["rate_mev_minus2"] / sample["spinor_rate_mev_minus2"] - 1)
                for sample in samples
            ],
            "o",
            ms=3,
            mfc="none",
            color=color,
            label=entry["label"],
        )
    for entry in data["photon"]:
        positive_contact = entry["c_gamma"] > 0
        marker = "o" if entry["flavor"] == "e" else "s"
        q_ratio = [
            row["q_mev"] / (2 * entry["mass_mev"]) for row in entry["samples"]
        ]
        components = ["real", "imag"] if positive_contact else ["real"]
        for component in components:
            color = colors[0 if positive_contact else 1]
            if component == "imag":
                color = colors[2]
            photon_axis.plot(
                q_ratio,
                [
                    1e12
                    * (
                        row[f"h_{component}_mev_minus1"]
                        - row[f"integral_{component}_mev_minus1"]
                    )
                    / scale
                    for row in entry["samples"]
                ],
                marker,
                ms=3.5,
                mfc="none",
                color=color,
            )
    pair_axis.set(
        title="Pair rate vs. explicit spinors",
        xlabel=r"$\beta_\chi$",
        ylabel=r"$(\mathrm{kernel}/\mathrm{ref.}-1)\times10^{12}$",
    )
    photon_axis.set(
        title="Photon amplitude vs. triangle integral",
        xlabel=r"$q/(2m_f)$",
        ylabel=r"$(h-h_{\rm ref})/h_0\times 10^{12}$",
    )
    pair_axis.legend(frameon=False, loc="upper right", fontsize=8)
    photon_axis.axvline(1, color=".42", lw=0.8, ls=":")
    photon_axis.text(
        0.05,
        0.10,
        "Circles: electron\nSquares: muon",
        ha="left",
        va="bottom",
        fontsize=8,
        transform=photon_axis.transAxes,
    )
    for axis in (pair_axis, photon_axis):
        axis.grid(True, color=".88", linewidth=0.5)
        axis.axhline(0, color=".5", lw=0.6)
        axis.tick_params(labelsize=9)
        for spine in axis.spines.values():
            spine.set_visible(True)
    figure.savefig(args.output, dpi=100)


if __name__ == "__main__":
    main()

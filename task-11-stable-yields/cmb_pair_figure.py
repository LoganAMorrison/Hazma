"""Show the effect of resolving narrow mediator-pair boxes in the CMB fold."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad

MODEL = dict(
    dm_mass_mev=55.00001, mediator_mass_mev=55.0, scale_mev=1000.0, g_p=1.0, g_s=0.5
)
COUPLINGS = ({"c_gamma": 0.5184522156033251}, {"g_f": {"e": 1.2e-5}})
BEFORE = (2.942640674991531e-7, 1.027534190297518e-7)
BEFORE_HEAD = "1116ed55e43de14a9e1a17319289ca33baab9b42"
BLUE, ORANGE, GRAY = "#1764ab", "#c24d13", "#555555"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    head = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    assert not subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain"], text=True
    ).strip()

    sys.path.insert(0, str(repo))
    import hazma
    from hazma import parameters
    from hazma.cmb import f_eff_ep, f_eff_g, vx_cmb
    from hazma.pseudo_scalar_mediator import PseudoScalarMediator, PseudoScalarSource

    assert repo in Path(hazma.__file__).resolve().parents
    q = 2 * MODEL["dm_mass_mev"]
    center = q / 4
    beta = (
        np.sqrt(
            (q - 2 * MODEL["mediator_mass_mev"]) * (q + 2 * MODEL["mediator_mass_mev"])
        )
        / q
    )
    electron_mass = parameters.electron_mass
    electron_factor = np.sqrt(1 - (2 * electron_mass / MODEL["mediator_mass_mev"]) ** 2)
    half_widths = center * beta * np.array([1, electron_factor])
    labels = ("Photons", r"$e^+ + e^-$")
    observed, references = [], []
    args.output.mkdir(parents=True, exist_ok=True)
    for index, couplings in enumerate(COUPLINGS):
        photon = index == 0
        model = PseudoScalarMediator.from_source(
            PseudoScalarSource(**MODEL, **couplings)
        )
        produced = model.annihilation_branching_fractions(q)
        widths = model.partial_widths()
        channel = "g g" if photon else "e e"
        efficiency = (
            f_eff_g
            if photon
            else lambda e: f_eff_ep(max(e - electron_mass, f_eff_ep.x[0]))
        )
        half_width = half_widths[index]

        def deposited(standard_energy: float) -> float:
            energy = center + half_width * standard_energy
            return energy * efficiency(energy)

        box = 2 * produced["a a"] * widths[channel] / widths["total"] / q
        direct = produced[channel] * efficiency(q / 2)
        references.append(float(box * quad(deposited, -1, 1)[0] + direct))
        f_eff = model.f_eff_g if photon else model.f_eff_ep
        observed.append(float(f_eff(x_kd=np.inf)))
    np.testing.assert_allclose(observed, references, rtol=5e-5, atol=0)

    restricted_input = dict(
        mx=100.0000001,
        ma=100.0,
        g_chi=1.0,
        g_mu=0.02,
        scale=1.0,
        photon_contact=0.0006519873813766962,
    )
    restricted = PseudoScalarMediator(**restricted_input)
    restricted_q = 2 * restricted.mx * (1 + 0.5 * vx_cmb(restricted.mx, 1e-4) ** 2)
    restricted_branch = restricted.annihilation_branching_fractions(restricted_q)
    restricted_width = restricted.partial_widths()
    edge = 2 * restricted.ma
    half = np.sqrt((restricted_q - edge) * (restricted_q + edge)) / 4
    restricted_center = restricted_q / 4

    def restricted_deposited(x: float) -> float:
        energy = restricted_center + half * x
        return energy * f_eff_g(energy)

    scale = (
        2
        * restricted_branch["a a"]
        * (restricted_width["g g"] / restricted_width["total"])
        / (2 * restricted.mx)
    )
    restricted_reference = float(
        scale * quad(restricted_deposited, -1, 1)[0]
        + restricted_branch["g g"]
        * f_eff_g(restricted_q / 2)
        * restricted_q
        / (2 * restricted.mx)
    )
    restricted_actual = float(restricted.f_eff_g())
    np.testing.assert_allclose(
        restricted_actual, restricted_reference, rtol=5e-5, atol=0
    )

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["cmr10"],
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
            "axes.linewidth": 0.8,
            "axes.labelsize": 11,
        }
    )
    fig, (compare, support) = plt.subplots(1, 2, figsize=(8, 3), layout="constrained")
    index = np.arange(2)
    compare.scatter(
        index - 0.15, BEFORE, marker="s", color=ORANGE, label="Whole-range fold"
    )
    compare.scatter(index, observed, color=BLUE, label="Support-aware fold")
    compare.scatter(
        index + 0.15,
        references,
        marker="_",
        s=75,
        color=GRAY,
        label="Independent integral",
    )
    compare.set(
        title="CMB deposition at incoming rest",
        xticks=index,
        xticklabels=labels,
        xlim=(-0.42, 1.42),
        yscale="log",
        ylim=(5e-8, 4),
        ylabel=r"$f_{\mathrm{eff}}$",
    )
    compare.legend(frameon=False, fontsize=9, loc="center right")
    maximum = half_widths[0] * 1e3
    support.plot(
        [-1.4 * maximum, -maximum, -maximum, maximum, maximum, 1.4 * maximum],
        [0, 0, 1, 1, 0, 0],
        color=BLUE,
        lw=1.8,
    )
    for edge in (-maximum, maximum):
        support.axvline(edge, color=GRAY, ls=":", lw=0.8)
    support.set(
        title="Photon box support",
        xlabel=r"$E_\gamma-q/4$ [keV]",
        ylabel="Photon density / box height",
        ylim=(-0.1, 1.35),
    )
    support.text(
        0.5,
        0.9,
        r"$q=110.00002 {\mathrm{MeV}}$",
        transform=support.transAxes,
        ha="center",
        fontsize=10,
    )
    for axis in (compare, support):
        axis.grid(True, color=".88", linewidth=0.5)
        axis.tick_params(labelsize=9)
        for spine in axis.spines.values():
            spine.set_visible(True)
    fig.savefig(args.output / "narrow-pair-cmb.png", dpi=100)
    receipt = dict(
        commit=head,
        parent_card=MODEL,
        visible_sources=COUPLINGS,
        q_mev=q,
        photon_and_electron_half_widths_mev=half_widths.tolist(),
        observed_f_eff=observed,
        reference_f_eff=references,
        before_commit=BEFORE_HEAD,
        before_f_eff=BEFORE,
        restricted_photon_default=dict(
            input=restricted_input,
            q_mev=restricted_q,
            measured_f_eff=restricted_actual,
            reference_f_eff=restricted_reference,
        ),
        reference="Direct phase-space box and production lines, folded with the same deposition tables. The box calculation uses exact endpoints and counts four photons or charge-summed four leptons per pair.",
        command="python cmb_pair_figure.py --repo . --output figures",
    )
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()

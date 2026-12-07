"""Reproduce the restricted two-state photon benchmark.

Run with the target Hazma environment's Python:
    python coherent_figure.py --repo /path/to/Hazma --output /path/to/figures

Requires numpy, matplotlib, mpmath and the target Hazma checkout. All reference
equations and card parameters are included here; no companion files are read.
The reference solves the two-state field equations in GeV with LAPACK rather
than using Hazma's MeV analytic adjugate and cancelled photon numerator.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np
from matplotlib.lines import Line2D

CARD = dict(
    mediator_mass=320.0,
    dm_mass=40.0,
    g_chi=0.07,
    scale=1e6,
    photon_contact=-3.0,
    isovector=1.0,
    pion_mass=134.9768,
    decay_constant=92.2,
    alpha=1 / 137.035999,
)
BLUE, ORANGE, GRAY = "#165a9f", "#c45c17", "#666666"


def reference(q_mev):
    """Return coherent and separately summed intensities in MeV^-2.

    K = s Z - M^2 + i(B_gamma + B_chi), with each cut inserted once.
    For y = solve(K, g), R = s^2 |h.y|^2/(64 pi); R_inc omits the
    cross term between the two field components. The latter is a diagnostic,
    not a physical alternative rate. GeV^-2 converts to MeV^-2 by 10^-6.
    """
    q = np.asarray(q_mev) / 1000
    s = q**2
    f, lam = CARD["decay_constant"] / 1000, CARD["scale"] / 1000
    ma, mpi, mx = (
        CARD[key] / 1000 for key in ("mediator_mass", "pion_mass", "dm_mass")
    )
    eps = CARD["isovector"] * f / lam
    h = CARD["alpha"] / np.pi * np.array([CARD["photon_contact"] / (2 * lam), 1 / f])
    g = np.array([CARD["g_chi"], 0.0])
    z = np.array([[1 + eps**2, -eps], [-eps, 1]])
    beta = np.sqrt(np.maximum(0, 1 - (2 * mx / q) ** 2))
    bg = s[:, None, None] ** 2 * np.outer(h, h) / (64 * np.pi)
    bd = (s * beta)[:, None, None] * np.outer(g, g) / (8 * np.pi)
    k = s[:, None, None] * z - np.diag([ma**2, mpi**2]) + 1j * (bg + bd)
    y = np.linalg.solve(k, np.broadcast_to(g, (len(q), 2))[..., None])[..., 0]
    components = y * h
    prefactor = s**2 / (64 * np.pi) / 1e6
    return (
        prefactor * abs(components.sum(axis=1)) ** 2,
        prefactor * (abs(components) ** 2).sum(axis=1),
    )


def poles():
    """Locate zeros of det K on the local complex continuation, in MeV."""
    mp.mp.dps = 70
    alpha = 1 / mp.mpf("137.035999")
    f, lam, mpi = mp.mpf("92.2"), mp.mpf("1000000"), mp.mpf("134.9768")
    ma, mx, g = mp.mpf("320"), mp.mpf("40"), mp.mpf(".07")
    eps = f / lam
    ha, hp = -3 * alpha / (2 * mp.pi * lam), alpha / (mp.pi * f)

    def determinant(s):
        bg = s**2 / (64 * mp.pi)
        bd = s * mp.sqrt(1 - 4 * mx**2 / s) * g**2 / (8 * mp.pi)
        a = s * (1 + eps**2) - ma**2 + 1j * (bg * ha**2 + bd)
        b = -s * eps + 1j * bg * ha * hp
        d = s - mpi**2 + 1j * bg * hp**2
        return a * d - b**2

    result = []
    for mass, width in [(mpi, mp.mpf(".0000078")), (ma, mp.mpf(".061"))]:
        seed = mass**2 - 1j * mass * width
        s = mp.findroot(
            determinant, (seed, seed * (1 + mp.mpf("1e-10"))), tol=mp.mpf("1e-60")
        )
        q = mp.sqrt(s)
        result.append(
            dict(
                center_MeV=float(q.real),
                width_MeV=float(-2 * q.imag),
                determinant_residual_MeV4=str(abs(determinant(s))),
            )
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    repo, output = args.repo.resolve(), args.output.resolve()
    sys.path.insert(0, str(repo))
    import hazma
    from hazma.pseudo_scalar_mediator._neutral import NeutralPionSystem

    if not Path(hazma.__file__).resolve().is_relative_to(repo):
        raise RuntimeError("Hazma must import from --repo")
    output.mkdir(parents=True, exist_ok=True)
    model = NeutralPionSystem(**CARD)
    modes = poles()
    zero = np.sqrt(3) * CARD["pion_mass"]
    pole_windows = [
        m["center_MeV"] + np.linspace(-5, 5, 501) * m["width_MeV"] for m in modes
    ]
    zero_window = zero + np.linspace(-0.1, 0.1, 501)
    overview = np.unique(
        np.concatenate([np.linspace(80, 400, 1601), *pole_windows, zero_window])
    )
    windows = [overview, zero_window, *pole_windows]
    xs = [
        overview,
        zero_window - zero,
        (pole_windows[0] - modes[0]["center_MeV"]) * 1e6,
        pole_windows[1] - modes[1]["center_MeV"],
    ]
    labels = [
        r"$q$ [MeV]",
        r"$q-q_0$ [MeV]",
        r"$q-\mathrm{Re}\,q_{\pi}$ [eV]",
        r"$q-\mathrm{Re}\,q_a$ [MeV]",
    ]
    titles = [
        "Overview: both modes sampled",
        "Destructive interference",
        "Pion-like mode",
        "Mediator-like mode",
    ]
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["cmr10"],
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
            "font.size": 14,
            "axes.labelsize": 15,
            "legend.fontsize": 12,
        }
    )
    fig = plt.figure(figsize=(10, 10.4))
    outer = fig.add_gridspec(
        2, 1, hspace=0.39, left=0.13, right=0.98, bottom=0.07, top=0.89
    )
    grids = [
        slot.subgridspec(2, 2, height_ratios=[3, 1], hspace=0.12, wspace=0.26)
        for slot in outer
    ]
    summary, arrays = [], {}
    for index, (q, x, xlabel, title) in enumerate(zip(windows, xs, labels, titles)):
        grid, col = grids[index // 2], index % 2
        ax = fig.add_subplot(grid[0, col])
        residual_ax = fig.add_subplot(grid[1, col], sharex=ax)
        actual = model.photon_rate(q)
        ref, inc = reference(q)
        residual = (actual - ref) / inc
        # A log plot cannot represent the analytic zero. Keep the raw values
        # in the data/receipt, but omit their roundoff floor from both traces.
        exact_zero = q == zero
        shown_actual, shown_ref = actual.copy(), ref.copy()
        shown_actual[exact_zero] = np.nan
        shown_ref[exact_zero] = np.nan
        ax.semilogy(x, inc, color=GRAY, linestyle=":", linewidth=1.3)
        ax.semilogy(x, shown_actual, color=BLUE, linewidth=2)
        ax.semilogy(
            x,
            shown_ref,
            color=ORANGE,
            linestyle=(0, (4, 4)),
            linewidth=1.1,
            marker="o",
            markersize=3,
            markerfacecolor="none",
            markevery=max(1, len(q) // 14),
        )
        residual_ax.plot(x, residual, color=BLUE, linewidth=0.9)
        residual_ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        residual_ax.axhline(0, color=GRAY, linewidth=0.6)
        residual_ax.set_xlabel(xlabel)
        ax.set_title(title, pad=9)
        ax.tick_params(labelbottom=False)
        for panel in (ax, residual_ax):
            panel.grid(True, alpha=0.16)
            panel.margins(x=0.02)
            for spine in panel.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.8)
        if col == 0:
            ax.set_ylabel(r"$\sigma v_{\rm M}$ [MeV$^{-2}$]", labelpad=8)
            residual_ax.set_ylabel(r"$\Delta/R_{\rm inc}$", labelpad=8)
        if index == 0:
            ax.text(
                0.32,
                0.95,
                "Peak centers included;\nwidths resolved below",
                va="top",
                transform=ax.transAxes,
                fontsize=12,
            )
            ax.annotate(
                "constructive",
                xy=(100, model.photon_rate(100)),
                xytext=(182, 2e-16),
                color=BLUE,
                fontsize=12,
                arrowprops=dict(arrowstyle="->", linewidth=0.7, color=BLUE),
            )
        if index == 1:
            ax.set_ylim(1e-33, 1e-21)
            ax.annotate(
                r"$q_0=\sqrt{3}m_\pi$: exact zero",
                xy=(0, 1.2e-33),
                xytext=(0, 2e-31),
                ha="center",
                fontsize=12,
                arrowprops=dict(arrowstyle="->", linewidth=0.9),
            )
        if index >= 2:
            unit, factor = ("eV", 1e6) if index == 2 else ("MeV", 1)
            ax.text(
                0.04,
                0.95,
                rf"$\Gamma={modes[index-2]['width_MeV']*factor:.4g}$ {unit}",
                transform=ax.transAxes,
                va="top",
                fontsize=12,
            )
        away = ref > 1e-12 * inc
        summary.append(
            dict(
                window=title,
                points=len(q),
                max_abs_delta_over_incoherent=float(np.max(abs(residual))),
                max_relative_away_from_zero=float(
                    np.max(abs(actual[away] / ref[away] - 1))
                ),
            )
        )
        arrays.update(
            {
                f"window_{index}_{key}": value
                for key, value in dict(
                    q_MeV=q, hazma=actual, reference=ref, incoherent=inc
                ).items()
            }
        )

    handles = [
        Line2D([], [], color=BLUE, linewidth=2, label="Hazma coherent"),
        Line2D(
            [],
            [],
            color=ORANGE,
            linestyle="--",
            marker="o",
            markersize=4,
            markerfacecolor="none",
            label="Independent solve",
        ),
        Line2D(
            [], [], color=GRAY, linestyle=":", label=r"$R_{\rm inc}$ (no cross term)"
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.995),
        ncol=2,
        frameon=False,
    )
    fig.text(
        0.54,
        0.925,
        r"$\Delta=R_{\rm Hazma}-R_{\rm ref}$; residuals normalized by $R_{\rm inc}$",
        ha="center",
        fontsize=12,
    )
    fig.savefig(output / "coherent-comparison.png", dpi=160)
    fig.savefig(output / "coherent-comparison.pdf")
    # This view checks readability at the intended compact display width.
    fig.savefig(output / "coherent-comparison-800px.png", dpi=80)
    plt.close(fig)
    np.savez(output / "coherent-data.npz", **arrays)

    def git(*arguments):
        return subprocess.check_output(
            ["git", "-C", str(repo), *arguments], text=True
        ).strip()

    source = repo / "hazma/pseudo_scalar_mediator/_neutral.py"
    metadata = dict(
        evaluated_utc=datetime.now(timezone.utc).isoformat(),
        git_revision=git("rev-parse", "HEAD"),
        dirty=bool(git("status", "--porcelain")),
        git_status=git("status", "--porcelain"),
        implementation_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        public_card=CARD,
        card_units="masses, scale, decay constant: MeV; others dimensionless",
        reference_method="Independent GeV LAPACK solve(K,g), coherent contraction h.y; rates converted to MeV^-2",
        pole_method="70-digit mpmath determinant roots, local complex continuation of dark-pair square root",
        modes=modes,
        windows=summary,
        residual_definition="(R_Hazma-R_reference)/R_incoherent; no division by a vanishing coherent rate",
        exact_zero=dict(
            q_MeV=float(zero),
            analytic_rate_MeV_minus2=0,
            hazma_roundoff_rate_MeV_minus2=float(model.photon_rate(zero)),
            reference_roundoff_rate_MeV_minus2=float(reference(np.array([zero]))[0][0]),
            display="Exact-zero roundoff omitted from log traces and annotated",
        ),
        sampling="Overview includes all 501-point +/-5-width pole grids and 501-point zero grid",
        scope="Restricted LO isovector (a, pi0), photon and Dirac dark-pair cuts only; q<=400 MeV and q<3 m_pi",
        versions=dict(
            python=sys.version.split()[0],
            numpy=np.__version__,
            matplotlib=matplotlib.__version__,
            mpmath=mp.__version__,
        ),
    )
    (output / "evaluation.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                git_revision=metadata["git_revision"],
                dirty=metadata["dirty"],
                windows=summary,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

"""Compare Hazma three-pion rates with independent two-invariant quadrature.

Requires the Hazma checkout under test and NumPy, SciPy and Matplotlib.
Run: python three_pion_figure.py --repo /path/to/Hazma --output /path/to/figures
No reference implementation or data outside this file is needed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad

CARD = dict(
    mediator_mass=480.0,
    dm_mass=100.0,
    g_chi=0.2,
    scale=9220.0,
    photon_contact=-3.0,
    isovector=1.0,
    pion_mass=134.9768,
    decay_constant=92.2,
    alpha=1 / 137.035999,
)
CHANNELS = ("pi+ pi- pi0", "pi0 pi0 pi0")


def independent_integral(q: float, neutral: bool, card: dict[str, float]) -> float:
    r"""Return I=integral dPhi3 V²/S in MeV² over the physical Dalitz plot.

    dPhi3=dx dy/(128 pi³ Q²); x=(p+ + p-)². In sigma coordinates
    V_charged=(x-m²)/F², V_neutral=Q²/F², and S_neutral=3!.
    y spans center +/- width/2. Both invariants are integrated adaptively;
    no Hazma phase-space or amplitude helper enters this reference.
    """
    m, f = card["pion_mass"], card["decay_constant"]
    if q <= 3 * m:
        return 0.0
    low, high = 4 * m * m, (q - m) ** 2

    def outer(x: float) -> float:
        width = math.sqrt(max(((q - m) ** 2 - x) * ((q + m) ** 2 - x), 0.0))
        width *= math.sqrt(max(1 - 4 * m * m / x, 0.0))
        center = (q * q + 3 * m * m - x) / 2
        vertex = q * q / f**2 if neutral else (x - m * m) / f**2
        weight = vertex**2 / (128 * math.pi**3 * q * q * (6 if neutral else 1))
        return quad(
            lambda y: weight,
            center - width / 2,
            center + width / 2,
            epsabs=1e-15,
            epsrel=2e-11,
        )[0]

    return quad(outer, low, high, epsabs=1e-15, epsrel=2e-11, limit=200)[0]


def independent_rates(q: float, card: dict[str, float]) -> np.ndarray:
    """Assemble all four Gram cuts independently and solve K y = (g_chi,0)."""
    m, f, scale = card["pion_mass"], card["decay_constant"], card["scale"]
    eps, s = card["isovector"] * f / scale, q * q
    integrals = np.array(
        [independent_integral(q, state, card) for state in (False, True)]
    )
    if q <= 3 * m or q < 2 * card["dm_mass"]:
        return np.zeros(2)
    direction = np.array([-eps, 1.0])
    h = (
        card["alpha"]
        / math.pi
        * np.array([card["photon_contact"] / (2 * scale), 1 / f])
    )
    photon = s * s * np.outer(h, h) / (64 * math.pi)
    dark = np.diag(
        [
            s
            * card["g_chi"] ** 2
            * math.sqrt(1 - 4 * card["dm_mass"] ** 2 / s)
            / (8 * math.pi),
            0.0,
        ]
    )
    hadrons = integrals.sum() * np.outer(direction, direction) / 2
    matrix = s * np.array([[1 + eps * eps, -eps], [-eps, 1.0]])
    matrix -= np.diag([card["mediator_mass"] ** 2, m * m])
    response = np.linalg.solve(
        matrix + 1j * (photon + dark + hadrons), [card["g_chi"], 0.0]
    )
    return integrals * abs(direction @ response) ** 2 / 2


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def plot_rates(  # noqa: PLR0913 -- Explicit plot inputs keep units and provenance visible.
    output: Path,
    q: np.ndarray,
    actual: np.ndarray,
    *,
    reference: np.ndarray,
    residual: np.ndarray,
    maxima: np.ndarray,
    threshold: float,
    commit: str,
    provisional: bool,
) -> None:
    """Render the rate/reference panels and their relative differences."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["cmr10"],
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
            "font.size": 12,
            "axes.labelsize": 13,
            "axes.titlesize": 15,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
        }
    )
    fig, axes = plt.subplots(
        2, 2, figsize=(10, 7.7), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    names = (r"$\pi^+\pi^-\pi^0$", r"$\pi^0\pi^0\pi^0$")
    colors = ("#1768AC", "#A23B72")
    for column, (name, color) in enumerate(zip(names, colors, strict=True)):
        top, bottom = axes[:, column]
        top.plot(q, actual[:, column], color=color, lw=2.2, label="Hazma")
        top.plot(
            q,
            reference[:, column],
            color="#242424",
            ls="--",
            lw=1.25,
            label="Independent Dalitz",
        )
        top.set_yscale("log")
        top.set_title(name)
        top.legend(frameon=False, fontsize=11, loc="lower right")
        bottom.plot(
            q, residual[:, column] * 1e10, color=color, lw=1.1, marker=".", markersize=3
        )
        bottom.axhline(0, color="0.35", ls="--", lw=0.8)
        bottom.text(
            0.96,
            0.94,
            r"max $|\Delta| =$ " + f"{maxima[column]:.1e}",
            transform=bottom.transAxes,
            ha="right",
            va="top",
            fontsize=11,
        )
        bound = max(float(maxima[column] * 1e10) * 1.5, 0.001)
        bottom.set_ylim(-bound, bound)
        bottom.set_xlabel(r"Invariant energy $Q$ [MeV]")
        for axis in (top, bottom):
            axis.set_xlim(threshold - 2, 600)
            axis.axvline(threshold, color="0.35", ls=":", lw=1)
            axis.grid(True, alpha=0.16, which="major")
            for spine in axis.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.9)
        top.text(
            0.03,
            0.96,
            r"$3m_\pi=$ " + f"{threshold:.3f} MeV",
            transform=top.transAxes,
            va="top",
            fontsize=11,
        )
    axes[0, 0].set_ylabel(r"$\sigma v_{\rm M\o ller}$ [MeV$^{-2}$]")
    axes[1, 0].set_ylabel(r"$(\mathrm{Hazma}/\mathrm{ref.}-1)\times10^{10}$")
    title = "Three-pion exclusive rates: common-mass LO isovector source"
    fig.suptitle(title, y=0.98, fontsize=16)
    foot = ("PROVISIONAL | " if provisional else "") + commit[:12]
    foot += r" | $m_a=480$, $m_\chi=100$, $F=92.2$, $\Lambda=9220$ MeV; $g_\chi=0.2$, $c_\gamma=-3$"
    fig.text(0.5, 0.017, foot, ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.045, 1, 0.95), h_pad=1.0, w_pad=1.5)
    fig.savefig(output / "three-pion-rates.png", dpi=160)
    fig.savefig(output / "three-pion-rates.pdf")
    fig.savefig(output / "three-pion-rates-800.png", dpi=80)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--provisional",
        action="store_true",
        help="Mark evaluation of uncommitted or staged sources.",
    )
    args = parser.parse_args()
    repo, output = args.repo.resolve(), args.output.resolve()
    sys.path.insert(0, str(repo))
    neutral = importlib.import_module("hazma.pseudo_scalar_mediator._neutral")
    cuts = importlib.import_module("hazma.pseudo_scalar_mediator._three_pion")
    model = neutral.NeutralPionSystem(**CARD)
    output.mkdir(parents=True, exist_ok=True)
    threshold = 3 * CARD["pion_mass"]
    q = np.unique(
        np.r_[
            threshold - 2,
            threshold,
            threshold + np.geomspace(0.01, 2, 15),
            np.linspace(threshold + 2, 600, 130),
            np.linspace(474, 486, 55),
            420,
            450,
            480,
            500,
            600,
        ]
    )
    rates = model.three_pion_rates(q)
    actual = np.column_stack([rates[ch] for ch in CHANNELS])
    reference = np.array([independent_rates(float(value), CARD) for value in q])
    residual = np.full_like(actual, np.nan)
    np.divide(actual - reference, reference, out=residual, where=reference != 0)
    # The tolerance accommodates Dalitz-bound cancellation nearest threshold;
    # it is much tighter than any claimed LO model precision.
    np.testing.assert_allclose(actual, reference, rtol=3e-9, atol=0)
    np.testing.assert_array_equal(actual[q <= threshold], 0)
    maxima = np.nanmax(abs(residual), axis=0)
    status = git(repo, "status", "--porcelain=v1", "--untracked-files=all")
    provisional = args.provisional or bool(status)
    sources = {}
    for module in (neutral, cuts):
        path = Path(module.__file__).resolve()
        try:
            origin = str(path.relative_to(repo))
        except ValueError:
            origin = "external-overlay/" + path.name
        sources[module.__name__] = dict(
            origin=origin, sha256=hashlib.sha256(path.read_bytes()).hexdigest()
        )
    metadata = dict(
        commit=git(repo, "rev-parse", "HEAD"),
        branch=git(repo, "branch", "--show-current"),
        git_status=status,
        provisional=provisional,
        sources=sources,
        inputs=CARD,
        input_units={
            key: (
                "MeV"
                if key
                in ("mediator_mass", "dm_mass", "scale", "pion_mass", "decay_constant")
                else "dimensionless"
            )
            for key in CARD
        },
        q_mev=q.tolist(),
        maximum_relative_residual=maxima.tolist(),
        comparison_rtol=3e-9,
        comparison_atol=0,
        quadrature=dict(epsabs=1e-15, epsrel=2e-11, limit=200),
        versions=dict(
            python=sys.version,
            numpy=np.__version__,
            scipy=importlib.import_module("scipy").__version__,
            matplotlib=matplotlib.__version__,
        ),
        generated_utc=datetime.now(timezone.utc).isoformat(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    np.savetxt(
        output / "rates.csv",
        np.column_stack([q, actual, reference, residual]),
        delimiter=",",
        header="Q_MeV,Hazma_charged_MeV^-2,Hazma_neutral_MeV^-2,reference_charged_MeV^-2,reference_neutral_MeV^-2,relative_residual_charged,relative_residual_neutral",
        comments="",
    )
    plot_rates(
        output,
        q,
        actual,
        reference=reference,
        residual=residual,
        maxima=maxima,
        threshold=threshold,
        commit=metadata["commit"],
        provisional=provisional,
    )
    caption = (
        "Exclusive charged and neutral three-pion annihilation rates per incoming pair "
        "through their common threshold to 600 MeV. Solid curves use "
        "NeutralPionSystem.three_pion_rates; dashed curves use independent adaptive "
        "two-invariant Dalitz integration and dense inversion of the full four-cut "
        "neutral matrix. The neutral identity factor 1/3! enters once. Lower panels "
        "show relative differences only where the reference is nonzero; closed and "
        "exact-threshold rates are verified as zero. Residuals measure implementation "
        "agreement, not physical accuracy. The LO common-mass model omits isospin "
        "breaking, rescattering, dispersive self-energies and higher orders. "
        "Inputs, evaluated commit, complete status and source hashes are in metadata.json. "
        + (
            "PROVISIONAL: uncommitted source/overlay; regenerate on the exact committed head."
            if provisional
            else "Evaluated committed checkout."
        )
    )
    (output / "caption.md").write_text(caption + "\n")
    print(
        json.dumps(
            dict(
                provisional=provisional,
                maximum_relative_residual=maxima.tolist(),
                samples=len(q),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

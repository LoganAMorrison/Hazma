"""Reproduce a synthetic LO U(3) exclusive photon benchmark.

python flavor_figure.py --repo /path/to/Hazma --output /path/to/figures

Requires the integrated Hazma package, numpy, scipy, matplotlib and mpmath.
The independent reference constructs the original four-field action here and
solves it at 60 digits, without importing any Hazma action or matching helper.
All masses, f, B0 and Lambda use MeV; all plotted rates use MeV^-2.
"""

import argparse
import hashlib
import importlib
import json
import subprocess
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
from scipy.linalg import eigh

SOURCE = dict(
    dm_mass_mev=40.0,
    mediator_mass_mev=700.0,
    scale_mev=1e6,
    c_f={"u": 0.7, "d": -0.2, "s": 0.4},
    g_f={"u": 2e-6, "d": -1e-6, "s": 3e-6},
    c_g=0.6,
    c_gamma=-1.3,
    g_p=0.07,
    g_s=0.0,
    qa="minv",
    representative="no-mass-mixing",
    theory="chpt",
)
ACTION = dict(
    anomaly_mass=800.0,
    decay_constant=92.2,
    condensate=134.9768**2 / 6,
    alpha=1 / 137.035999,
)
MATTER_MASSES = [2.16, 4.67, 95.0]
BLUE, ORANGE, GREEN = "#165a9f", "#c45c17", "#21815b"


def original_action():
    """Return Z, M^2, h and dark-source column for the linear-density anchor.

    This card has no heavy/lepton coefficients, so the local G is c_g/Lambda
    and the photon vertex is real. Z includes the full kinetic square. R=0
    in these original coordinates; a coordinate rotation must transport R.
    """
    mp.mp.dps = 60
    d = lambda x: mp.mpf(str(x))
    f, b0, alpha = (d(ACTION[k]) for k in ("decay_constant", "condensate", "alpha"))
    lam, ma, m0 = (
        d(SOURCE["scale_mev"]),
        d(SOURCE["mediator_mass_mev"]),
        d(ACTION["anomaly_mass"]),
    )
    t = mp.matrix(
        [
            [mp.mpf(".5"), -mp.mpf(".5"), 0],
            [1 / mp.sqrt(12), 1 / mp.sqrt(12), -2 / mp.sqrt(12)],
            [1 / mp.sqrt(6)] * 3,
        ]
    )
    axial = mp.matrix([d(SOURCE["c_f"][k]) / (2 * lam) for k in ("u", "d", "s")])
    density = mp.matrix([d(SOURCE["g_f"][k]) for k in ("u", "d", "s")])
    eps = 2 * f * t * axial
    z = mp.eye(4)
    z[0, 0] += (eps.T * eps)[0]
    for i in range(3):
        z[0, i + 1] = z[i + 1, 0] = -eps[i]
    mass = mp.zeros(4)
    hessian = 4 * b0 * t * mp.diag([d(x) for x in MATTER_MASSES]) * t.T
    hessian[2, 2] += m0**2
    mixing = 2 * f * b0 * t * density
    shift = f * d(SOURCE["c_g"]) / (mp.sqrt(6) * lam)
    mixing[2] += m0**2 * shift
    mass[0, 0] = ma**2 + m0**2 * shift**2
    for i in range(3):
        mass[0, i + 1] = mass[i + 1, 0] = mixing[i]
        for j in range(3):
            mass[i + 1, j + 1] = hessian[i, j]
    h = mp.matrix(
        [
            alpha * d(SOURCE["c_gamma"]) / (2 * mp.pi * lam),
            *list(
                6
                * alpha
                / (mp.pi * f)
                * t
                * mp.matrix([mp.mpf(4) / 9, mp.mpf(1) / 9, mp.mpf(1) / 9])
            ),
        ]
    )
    g = mp.matrix([d(SOURCE["g_p"]), 0, 0, 0])
    return z, mass, h, g


def reference(points, matrices):
    """Solve (q²Z-M²+i B_gamma+i B_chi)y=g; return rates in MeV^-2."""
    z, mass, h, g = matrices
    rates, incoherent = [], []
    for point in points:
        q = mp.mpf(float(point))
        s = q * q
        beta = mp.sqrt(max(mp.mpf(0), 1 - (2 * SOURCE["dm_mass_mev"] / q) ** 2))
        photon_cut = s * s / (64 * mp.pi) * h.conjugate() * h.T
        dark_cut = s * beta / (8 * mp.pi) * g.conjugate() * g.T
        y = mp.lu_solve(s * z - mass + 1j * (photon_cut + dark_cut), g)
        factor = s * s / (64 * mp.pi)
        rates.append(float(factor * abs((h.T * y)[0]) ** 2))
        incoherent.append(float(factor * sum(abs(h[i] * y[i]) ** 2 for i in range(4))))
    return np.asarray(rates), np.asarray(incoherent)


def independent_modes(matrices):
    """Return real modes and leading resolved-cut narrow estimates, not poles."""
    z, mass, h, g = [np.asarray(x.tolist(), dtype=float) for x in matrices]
    h, g = h.ravel(), g.ravel()
    squares, vectors = eigh(mass, z)
    masses = np.sqrt(squares)
    photon = masses**3 * abs(h @ vectors) ** 2 / (64 * np.pi)
    beta = np.sqrt(np.maximum(0, 1 - (2 * SOURCE["dm_mass_mev"] / masses) ** 2))
    dark = masses * beta * abs(g @ vectors) ** 2 / (8 * np.pi)
    return masses, photon, dark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo, output = args.repo.resolve(), args.output.resolve()
    sys.path.insert(0, str(repo))
    import hazma
    from hazma.pseudo_scalar_mediator._coherent_flavor import CoherentFlavorSystem
    from hazma.pseudo_scalar_mediator._source import PseudoScalarSource

    if not Path(hazma.__file__).resolve().is_relative_to(repo):
        raise RuntimeError("Hazma must import from --repo")
    output.mkdir(parents=True, exist_ok=True)
    source = PseudoScalarSource(**SOURCE)
    system = CoherentFlavorSystem(source=source, **ACTION)
    np.testing.assert_array_equal(system.light_quark_masses, MATTER_MASSES)
    rotated = replace(
        system,
        source=replace(source, qa=(1 / 3, 1 / 3, 1 / 3)),
        canonical_representation=False,
    )
    matrices = original_action()
    masses, gamma_widths, dark_widths = independent_modes(matrices)
    widths = gamma_widths + dark_widths
    narrow_windows = [
        mass + np.linspace(-5, 5, 301) * width for mass, width in zip(masses, widths)
    ]
    overview = np.unique(np.concatenate([np.linspace(80, 1000, 1381), *narrow_windows]))
    windows = [overview, narrow_windows[2], narrow_windows[1], narrow_windows[3]]
    xs = [
        overview,
        windows[1] - masses[2],
        (windows[2] - masses[1]) * 1000,
        (windows[3] - masses[3]) * 1000,
    ]
    labels = [
        r"$q$ [MeV]",
        r"$q-m_{a,\rm LO}$ [MeV]",
        r"$q-m_{8,\rm LO}$ [keV]",
        r"$q-m_{0,\rm LO}$ [keV]",
    ]
    titles = [
        "Synthetic U(3) photon response",
        "Mediator-like mode",
        "LO octet-like mode",
        "LO singlet-like mode",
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
        2, 1, hspace=0.4, left=0.13, right=0.98, bottom=0.07, top=0.86
    )
    grids = [
        slot.subgridspec(2, 2, height_ratios=[3, 1], hspace=0.12, wspace=0.27)
        for slot in outer
    ]
    arrays, summary = {}, []
    for index, (q, x, label, title) in enumerate(zip(windows, xs, labels, titles)):
        ref, inc = reference(q, matrices)
        actual, raw = system.photon_rate(q), rotated.photon_rate(q)
        residual, covariance = (actual - ref) / inc, (raw - actual) / inc
        assert np.all(np.isfinite(actual)) and np.all(actual >= 0)
        assert np.all(np.isfinite(raw)) and np.all(raw >= 0)
        grid, col = grids[index // 2], index % 2
        ax = fig.add_subplot(grid[0, col])
        res = fig.add_subplot(grid[1, col], sharex=ax)
        ax.semilogy(x, actual, color=BLUE, linewidth=2)
        ax.semilogy(
            x,
            ref,
            color=ORANGE,
            linestyle=(0, (4, 4)),
            linewidth=1.2,
            marker="o",
            markerfacecolor="none",
            markersize=3,
            markevery=max(1, len(q) // 14),
        )
        ax.semilogy(x, raw, color=GREEN, linestyle=(0, (1, 4)), linewidth=1.1)
        ax.yaxis.set_minor_formatter(NullFormatter())
        res.axhline(0, color=".5", linewidth=0.6, zorder=0)
        res.plot(x, residual, color=BLUE, linewidth=0.9)
        res.plot(x, covariance, color=GREEN, linestyle=(0, (2, 3)), linewidth=1.1)
        res.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        res.set_xlabel(label)
        ax.set_title(title, pad=9)
        ax.tick_params(labelbottom=False)
        for panel in (ax, res):
            panel.grid(True, alpha=0.16)
            panel.margins(x=0.02)
            for spine in panel.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.8)
        if col == 0:
            ax.set_ylabel(r"$\sigma v_{\rm M}$ [MeV$^{-2}$]", labelpad=8)
            res.set_ylabel(r"$\Delta/R_{\rm inc}$", labelpad=8)
        if index == 0:
            ax.axvline(80, color=".4", linestyle=":", linewidth=0.8)
            ax.text(
                0.04,
                0.97,
                r"$2m_\chi=80$ MeV",
                transform=ax.transAxes,
                va="top",
                fontsize=12,
            )
            ax.text(
                0.04,
                0.86,
                "All four mode centers sampled",
                transform=ax.transAxes,
                va="top",
                fontsize=11,
            )
        else:
            mode = [None, 2, 1, 3][index]
            factor, unit = (1, "MeV") if mode == 2 else (1000, "keV")
            ax.text(
                0.04,
                0.95,
                rf"$\Gamma_{{\rm res}}\simeq{widths[mode]*factor:.4g}$ {unit}",
                transform=ax.transAxes,
                va="top",
                fontsize=12,
            )
        summary.append(
            dict(
                window=title,
                points=len(q),
                max_abs_implementation_minus_reference_over_incoherent=float(
                    np.max(abs(residual))
                ),
                max_abs_raw_minus_canonical_over_incoherent=float(
                    np.max(abs(covariance))
                ),
                max_relative_implementation_minus_reference=float(
                    np.max(abs(actual / ref - 1))
                ),
                max_relative_raw_minus_canonical=float(np.max(abs(raw / actual - 1))),
            )
        )
        arrays.update(
            {
                f"window_{index}_{key}": value
                for key, value in dict(
                    q_MeV=q, hazma=actual, reference=ref, raw_qa=raw, incoherent=inc
                ).items()
            }
        )
    handles = [
        Line2D([], [], color=BLUE, linewidth=2, label="Hazma canonical"),
        Line2D(
            [],
            [],
            color=ORANGE,
            linestyle="--",
            marker="o",
            markersize=4,
            markerfacecolor="none",
            label="Independent full solve",
        ),
        Line2D([], [], color=GREEN, linestyle=":", label=r"Raw $Q_a=(1,1,1)/3$"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.997),
        ncol=2,
        frameon=False,
    )
    fig.text(
        0.54,
        0.933,
        r"Residuals: blue $(H-R)/R_{\rm inc}$; green $(Q_a-H)/R_{\rm inc}$",
        ha="center",
        fontsize=12,
    )
    fig.text(
        0.54,
        0.911,
        "Widths: leading narrow estimates from resolved cuts",
        ha="center",
        fontsize=11,
    )
    for name, dpi in [
        ("flavor-comparison.png", 160),
        ("flavor-comparison-800px.png", 80),
    ]:
        fig.savefig(output / name, dpi=dpi)
    fig.savefig(output / "flavor-comparison.pdf")
    plt.close(fig)
    np.savez(output / "flavor-data.npz", **arrays)

    def git(*arguments):
        return subprocess.check_output(
            ["git", "-C", str(repo), *arguments], text=True
        ).strip()

    module_hashes, outside_checkout = {}, []
    for name in ("_coherent_flavor", "_source", "_matching", "_mixed_cp"):
        module = importlib.import_module("hazma.pseudo_scalar_mediator." + name)
        path = Path(module.__file__).resolve()
        module_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if not path.is_relative_to(repo):
            outside_checkout.append(name)
    dirty = bool(git("status", "--porcelain"))
    metadata = dict(
        evaluated_utc=datetime.now(timezone.utc).isoformat(),
        git_revision=git("rev-parse", "HEAD"),
        dirty=dirty,
        provisional=dirty or bool(outside_checkout),
        overlay_used=bool(outside_checkout),
        outside_checkout_modules=outside_checkout,
        module_sha256=module_hashes,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        command='"$REPO/.venv/bin/python" flavor_figure.py --repo "$REPO" --output "$OUTPUT"',
        public_source_card=json.loads(source.to_json()),
        action_parameters=ACTION,
        evaluated_light_matter_masses_MeV=system.light_quark_masses.tolist(),
        source_is_synthetic=True,
        singlet_axial_invariant_MeV_minus1=float(
            sum(SOURCE["c_f"].values()) / (2 * SOURCE["scale_mev"])
            + SOURCE["c_g"] / (2 * SOURCE["scale_mev"])
        ),
        singlet_response_at_500_MeV=[
            float(x)
            for x in (
                system.source_response(500)[3].real,
                system.source_response(500)[3].imag,
            )
        ],
        reference_method="60-digit mpmath LU solve of independently assembled original-basis 4x4 kinetic, mass and common-cut matrices; no production matching or action helpers",
        narrow_estimates=[
            dict(
                mass_MeV=float(m),
                photon_width_MeV=float(wg),
                dark_width_MeV=float(wd),
                resolved_width_MeV=float(wg + wd),
            )
            for m, wg, wd in zip(masses, gamma_widths, dark_widths)
        ],
        width_definition="Real generalized modes v.T Z v=1; Gamma_res=sum v.dagger B_F(m^2)v/m; leading resolved-cut narrow estimates, not exact poles or full physical eta widths",
        raw_qa=dict(
            qa=[1 / 3] * 3,
            canonical_representation=False,
            representative=source.representative,
        ),
        sampling="Overview includes 301-point +/-5 resolved-width windows about all four real modes; three selected modes are resolved separately",
        windows=summary,
        scope="Synthetic LO U(3), 80<=q<=1000 MeV; photon and dark-pair cuts only for this card. No physical hadronic total, fitted meson masses or inclusive line shape.",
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
                provisional=metadata["provisional"],
                overlay_used=metadata["overlay_used"],
                windows=summary,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

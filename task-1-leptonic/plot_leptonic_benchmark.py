"""Render the public leptonic benchmark against explicit Dirac spin sums.

Run from a Hazma checkout with NumPy and Matplotlib available:
python plot_leptonic_benchmark.py --repo . --output figures
All energies are MeV and couplings dimensionless. The oracle constructs
Dirac spinors explicitly, sums external spins, and integrates cos(theta)
from -1 to 1 with eight-point Gauss-Legendre quadrature. It imports no
Hazma rate or width function. There is no initial population factor.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def spinor(momentum, mass, spin, antiparticle=False):
    energy, px, py, pz = momentum
    root = math.sqrt(energy + mass)
    basis = ([1, 0], [0, 1])[spin]
    small = [
        (pz * basis[0] + (px - 1j * py) * basis[1]) / root,
        ((px + 1j * py) * basis[0] - pz * basis[1]) / root,
    ]
    large = [root * v for v in basis]
    return small + large if antiparticle else large + small


def bilinear(left, right):
    # gamma5 exchanges upper/lower pairs; gamma0 supplies the signs.
    return 1j * sum(
        left[i].conjugate() * (1 if i < 2 else -1) * right[(i + 2) % 4]
        for i in range(4)
    )


def decay_oracle(q, mass, coupling):
    if q <= 2 * mass:
        return 0.0
    energy = q / 2
    momentum = math.sqrt((energy - mass) * (energy + mass))
    amplitude = sum(
        abs(
            coupling
            * bilinear(
                spinor((energy, 0, 0, momentum), mass, a),
                spinor((energy, 0, 0, -momentum), mass, b, True),
            )
        )
        ** 2
        for a in range(2)
        for b in range(2)
    )
    # Distinguishable two-body decay: dPhi2 integrated = beta/(8 pi),
    # decay flux = 1/(2q); no parent spin average.
    return amplitude * (2 * momentum / q) / (16 * math.pi * q)


def rate_oracle(q, mx, ma, width, gx, gf, mf):
    if q < 2 * mx or q <= 2 * mf:
        return 0.0
    energy = q / 2
    incoming = math.sqrt(max(0, (energy - mx) * (energy + mx)))
    outgoing = math.sqrt((energy - mf) * (energy + mf))
    initial = sum(
        abs(
            bilinear(
                spinor((energy, 0, 0, -incoming), mx, b, True),
                spinor((energy, 0, 0, incoming), mx, a),
            )
        )
        ** 2
        / 4
        for a in range(2)
        for b in range(2)
    )
    nodes, weights = np.polynomial.legendre.leggauss(8)
    integrated = 0.0
    for cosine, weight in zip(nodes, weights):
        sine = math.sqrt(1 - cosine * cosine)
        final = sum(
            abs(
                bilinear(
                    spinor((energy, outgoing * sine, 0, outgoing * cosine), mf, a),
                    spinor(
                        (energy, -outgoing * sine, 0, -outgoing * cosine), mf, b, True
                    ),
                )
            )
            ** 2
            for a in range(2)
            for b in range(2)
        )
        # sigma*v_M = integral dcos(theta) |M|^2 beta_f/(16 pi s).
        integrated += (
            weight * initial * final * (2 * outgoing / q) / (16 * math.pi * q * q)
        )
    return (
        gx * gx * gf * gf * integrated / abs(complex(q * q - ma * ma, ma * width)) ** 2
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(repo))
    from hazma.parameters import electron_mass as me, muon_mass as mmu
    from hazma.pseudo_scalar_mediator import _rates as rates

    mx, ma, gx, ge, gmu = 55.0, 250.0, 0.2, 0.008, -0.025
    width = rates.leptonic_widths(ma, mx, gx, ge, gmu)["total"]
    independent_width = sum(
        decay_oracle(ma, mass, g) for mass, g in [(mx, gx), (me, ge), (mmu, gmu)]
    )
    masses = np.unique(np.r_[np.linspace(190, 290, 260), 2 * mmu, 2 * mmu + 0.001, ma])
    energies = np.unique(
        np.r_[np.linspace(110, 290, 320), np.linspace(248, 252, 180), ma]
    )
    calculated_width = rates.partial_width(masses, gmu, mmu)
    oracle_width = np.array([decay_oracle(q, mmu, gmu) for q in masses])
    calculated_rate = rates.annihilation_rate(energies, mx, ma, gx, ge, me, width)
    oracle_rate = np.array(
        [rate_oracle(q, mx, ma, independent_width, gx, ge, me) for q in energies]
    )
    width_mask = oracle_width > 0
    width_residual = calculated_width[width_mask] / oracle_width[width_mask] - 1
    rate_residual = calculated_rate / oracle_rate - 1
    # Tight enough to expose normalization or unit errors while allowing
    # independent square-root evaluation close to threshold.
    np.testing.assert_allclose(calculated_width, oracle_width, rtol=1e-11, atol=0)
    np.testing.assert_allclose(calculated_rate, oracle_rate, rtol=1e-11, atol=0)
    assert rates.partial_width(2 * mmu, gmu, mmu) == 0
    assert calculated_rate[0] > 0
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["cmr10"],
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
            "font.size": 12,
            "axes.labelsize": 13,
            "legend.fontsize": 11,
            "axes.unicode_minus": False,
        }
    )
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(10, 5.2),
        sharex="col",
        gridspec_kw={"height_ratios": [3, 1]},
        layout="constrained",
    )
    blue, orange = "#1262A3", "#DA7A22"
    axw, axr = axes[0]
    axw.plot(masses, calculated_width * 1e3, color=blue, lw=2, label="Hazma")
    axw.plot(
        masses,
        oracle_width * 1e3,
        color=orange,
        lw=1.6,
        ls="--",
        label="Spin-sum oracle",
    )
    axr.plot(energies, calculated_rate, color=blue, lw=2)
    axr.plot(energies, oracle_rate, color=orange, lw=1.6, ls="--")
    axw.set(
        title=r"Muon-pair decay threshold", ylabel=r"$\Gamma(a\to\mu^+\mu^-)$ [keV]"
    )
    axr.set(
        title=r"Electron-pair annihilation",
        ylabel=r"$\sigma v_{\mathrm{M}}$ [MeV$^{-2}$]",
        yscale="log",
    )
    axw.axvline(2 * mmu, color="0.45", ls=":", lw=1)
    axw.text(2 * mmu + 2, 0.88, r"$2m_\mu$", transform=axw.get_xaxis_transform())
    axr.axvline(ma, color="0.45", ls=":", lw=1)
    axr.text(ma + 3, 0.88, r"$m_a$", transform=axr.get_xaxis_transform())
    axr.text(0.04, 0.9, r"$2m_\chi=110\ {\rm MeV}$", transform=axr.transAxes)
    axw.legend(loc="lower right", frameon=False)
    axes[1, 0].plot(masses[width_mask], width_residual * 1e12, color=blue, lw=1)
    axes[1, 1].plot(energies, rate_residual * 1e12, color=blue, lw=1)
    axes[1, 0].set_xlabel(r"Mediator mass $m_a$ [MeV]")
    axes[1, 1].set_xlabel(r"Center-of-mass energy $\sqrt{s}$ [MeV]")
    for ax in axes[1]:
        ax.set_ylabel(r"$10^{12}(H/O-1)$")
        ax.axhline(0, color=orange, ls="--", lw=1)
        ax.set_ylim(-1, 1)
    width_scale = max(1, 1.25 * np.max(np.abs(width_residual)) * 1e12)
    axes[1, 0].set_ylim(-width_scale, width_scale)
    for column, limits in zip(axes.T, [(190, 290), (110, 290)]):
        for ax in column:
            ax.set_xlim(*limits)
            ax.grid(True, which="major", alpha=0.16)
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.8)
    fig.suptitle(
        r"Dirac pseudoscalar benchmark  $m_\chi=55$ MeV, $g_\chi=0.2$, $g_e=0.008$, $g_\mu=-0.025$",
        fontsize=13,
    )
    for extension in ["png", "pdf"]:
        fig.savefig(args.output / f"leptonic_benchmark.{extension}", dpi=190)
    source = Path(rates.__file__)
    revision = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    status = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain"], text=True
    )
    metadata = {
        "head": revision,
        "source_state": (
            "uncommitted snapshot" if status else "committed clean snapshot"
        ),
        "rates_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "benchmark": {
            "m_chi_MeV": mx,
            "m_a_MeV": ma,
            "g_chi": gx,
            "g_e": ge,
            "g_mu": gmu,
            "electron_mass_MeV": me,
            "muon_mass_MeV": mmu,
        },
        "total_width_MeV": width,
        "oracle_total_width_MeV": independent_width,
        "max_width_relative_residual": float(np.max(np.abs(width_residual))),
        "max_rate_relative_residual": float(np.max(np.abs(rate_residual))),
        "rate_at_threshold_MeV_minus2": float(calculated_rate[0]),
        "rate_at_pole_MeV_minus2": float(calculated_rate[energies == ma][0]),
        "checks": "PASS: widths and rates rtol=1e-11, exact muon threshold, incoming s-wave finite",
        "git_status": status,
    }
    (args.output / "evaluation.json").write_text(json.dumps(metadata, indent=2) + "\n")
    np.savetxt(
        args.output / "width_scan.csv",
        np.c_[masses, calculated_width, oracle_width],
        delimiter=",",
        header="mediator_mass_MeV,Hazma_width_MeV,oracle_width_MeV",
    )
    np.savetxt(
        args.output / "rate_scan.csv",
        np.c_[energies, calculated_rate, oracle_rate],
        delimiter=",",
        header="cme_MeV,Hazma_rate_MeV_minus2,oracle_rate_MeV_minus2",
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()

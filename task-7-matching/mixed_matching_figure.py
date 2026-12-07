"""Render synthetic mixed-CP rates and elementary photon matching checks.

Usage: python mixed_matching_figure.py --repo /path/to/Hazma --output figures
The comparisons use explicit external Dirac spinors and a finite-mass
Feynman-parameter integral, without importing the repository's test oracles.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad


def spinor_rate(q: float, mx: float, ma: float, gs: float, gp: float) -> float:
    """Coherent t/u exchange, averaged over four incoming spin states.

    All masses and q use MeV; the identical-boson rate uses MeV^-2.
    The angular integral runs over cos(theta) in [-1,1], with 1/2!.
    """
    unit = np.eye(4)
    g0 = np.diag([1, 1, -1, -1])
    g1 = np.array([[0, 0, 0, 1], [0, 0, 1, 0], [0, -1, 0, 0], [-1, 0, 0, 0]])
    g3 = np.array([[0, 0, 1, 0], [0, 0, 0, -1], [-1, 0, 0, 0], [0, 1, 0, 0]])
    g5 = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]])
    energy = q / 2
    p = np.sqrt((energy - mx) * (energy + mx))
    k = np.sqrt((energy - ma) * (energy + ma))
    vertex = gs * unit + 1j * gp * g5
    norm = np.sqrt(energy + mx)

    def density(z: float) -> float:
        kx, kz = k * np.sqrt(1 - z * z), k * z
        operator = np.zeros((4, 4), dtype=complex)
        for sign in [-1, 1]:
            qx, qz = -sign * kx, p - sign * kz
            operator += (
                vertex
                @ (-qx * g1 - qz * g3 + mx * unit)
                @ vertex
                / (-qx * qx - qz * qz - mx * mx)
            )
        total = 0.0
        for spin in np.eye(2):
            u = norm * np.r_[spin, p / (energy + mx) * spin * [1, -1]]
            for anti in np.eye(2):
                v = norm * np.r_[-p / (energy + mx) * anti * [1, -1], anti]
                total += abs(v.conj() @ g0 @ operator @ u) ** 2 / 4
        return total

    integral = quad(density, -1, 1, epsabs=1e-30, epsrel=2e-12)[0]
    return 2 * k / q * integral / (32 * np.pi * q * q)


def integral_loop(q: float, mass: float) -> complex:
    r"""Mass-basis triangle from -2m^2 integral dx dy/(m^2-q^2 xy-i0).

    x runs from 0 to 1, y from 0 to 1-x. The y integration is analytic;
    the real logarithmic singularities are split explicitly, and the
    negative imaginary cut is integrated over the interval between roots.
    This dimensionless reference does not use arcsin/acosh loop formulas.
    """
    if q == 0:
        return -1 + 0j
    ratio = (q / mass) ** 2
    roots = []
    if q > 2 * mass:
        beta = np.sqrt(1 - 4 / ratio)
        left = 2 / ratio / (1 + beta)
        roots = [left, 1 - left]

    def integrand(x: float) -> float:
        if x == 0:
            return -ratio
        argument = 1 - ratio * x * (1 - x)
        return np.log(abs(argument)) / x

    real = quad(
        integrand, 0, 1, points=roots or [0.5], epsabs=1e-10, epsrel=2e-11, limit=200
    )[0]
    imag = -np.pi * np.log(roots[1] / roots[0]) if roots else 0.0
    return 2 / ratio * (real + 1j * imag)


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def main() -> None:  # noqa: PLR0915 - the four-panel composition is sequential.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(repo))
    import hazma.parameters  # noqa: PLC0415 - select --repo before importing Hazma.
    from hazma.parameters import alpha_em, standard_model_masses  # noqa: PLC0415
    from hazma.pseudo_scalar_mediator import (  # noqa: PLC0415
        _matching,
        _mixed_cp,
        _rates,
        _source,
    )

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["cmr10"],
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 12,
            "legend.fontsize": 10,
            "axes.linewidth": 0.8,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(8, 7.4), layout="constrained")
    colors = ["#1764ab", "#c24d13", "#14806b"]
    mx, ma = 147.0, 112.0
    beta = np.geomspace(1e-4, 0.5, 160)
    near_beta = np.linspace(0, 0.12, 160)
    reference_beta = np.geomspace(1e-4, 0.5, 18)
    near_reference = np.linspace(0, 0.12, 11)
    records = []
    pair_error = 0.0
    cases = [
        ("Pure S", 0.4, 0),
        ("Pure P", 0, 0.4),
        ("Mixed", 0.4 / np.sqrt(2), 0.4 / np.sqrt(2)),
    ]
    for label, gs, gp in cases:
        color = colors[len(records)]
        q = 2 * mx / np.sqrt(1 - beta**2)
        actual = _mixed_cp.pair_annihilation_rate(q, mx, ma, gs, gp)
        axes[0, 0].loglog(beta, actual, color=color, label=label)
        nq = 2 * mx / np.sqrt(1 - near_beta**2)
        near = _mixed_cp.pair_annihilation_rate(nq, mx, ma, gs, gp)
        axes[0, 1].plot(near_beta, near, color=color, label=label)
        rows = []
        for ax, bs in [(axes[0, 0], reference_beta), (axes[0, 1], near_reference)]:
            energies = 2 * mx / np.sqrt(1 - bs**2)
            expected = np.array([spinor_rate(e, mx, ma, gs, gp) for e in energies])
            sampled = _mixed_cp.pair_annihilation_rate(energies, mx, ma, gs, gp)
            positive = expected > 0
            error = float(np.max(np.abs(sampled[positive] / expected[positive] - 1)))
            pair_error = max(pair_error, error)
            ax.plot(
                bs,
                expected,
                "o",
                ms=3.3,
                mfc="white",
                mec=color,
                mew=0.8,
                linestyle="none",
            )
            rows.extend(
                [
                    dict(
                        beta=float(b),
                        q_mev=float(e),
                        rate_mev_minus2=float(a),
                        spinor_rate_mev_minus2=float(r),
                    )
                    for b, e, a, r in zip(bs, energies, sampled, expected, strict=True)
                ]
            )
        records.append(dict(label=label, g_s=gs, g_p=gp, samples=rows))
    axes[0, 0].set(
        title=r"(a) Pure couplings: $p$ wave",
        xlabel=r"$\beta_\chi=\sqrt{1-4m_\chi^2/q^2}$",
        ylabel=r"$\sigma v_{\rm M}$ [MeV$^{-2}$]",
    )
    axes[0, 0].legend(frameon=False, loc="lower right")
    axes[0, 0].text(
        0.04,
        0.86,
        r"$m_\chi=147$, $m_a=112$ MeV" + "\n" + r"$g_S^2+g_P^2=0.16$",
        transform=axes[0, 0].transAxes,
        va="top",
        fontsize=10,
    )
    axes[0, 1].set(
        title=r"(b) Mixed coupling: finite $s$ wave",
        xlabel=r"$\beta_\chi$ (threshold at 0)",
        ylabel=r"$\sigma v_{\rm M}$ [MeV$^{-2}$]",
        xlim=(-0.004, 0.124),
    )
    axes[0, 1].text(
        0.04,
        0.72,
        "Lines: kernel\nCircles: explicit spinors",
        transform=axes[0, 1].transAxes,
        fontsize=10,
    )
    axes[0, 1].axvline(0, color=".4", ls=":", lw=0.8)

    photon_records = []
    photon_abs_error = 0.0
    photon_scaled_error = 0.0
    scale, coefficient = 1e5, 0.8
    for ax, flavor, letter in zip(axes[1], ["e", "mu"], ["c", "d"], strict=True):
        mass = standard_model_masses[flavor]
        threshold = 2 * mass
        q = threshold * np.unique(
            np.r_[
                np.linspace(0.15, 0.96, 100),
                np.linspace(0.96, 1.04, 101),
                np.linspace(1.04, 2.5, 160),
            ]
        )
        reference_q = threshold * np.array(
            [
                0.15,
                0.4,
                0.7,
                0.9,
                0.98,
                0.999,
                1.0,
                1.001,
                1.02,
                1.1,
                1.3,
                1.7,
                2.1,
                2.5,
            ]
        )
        loop_ref = np.array([integral_loop(e, mass) for e in reference_q])
        for sign, color in [(1, colors[0]), (-1, colors[1])]:
            card = _source.PseudoScalarSource(
                dm_mass_mev=mx,
                mediator_mass_mev=ma,
                scale_mev=scale,
                g_f={flavor: coefficient * mass / scale},
                c_gamma=sign * 2 * coefficient,
            )
            actual = _matching.regular_photon_amplitude(card, q)
            expected = alpha_em / np.pi * coefficient / scale * (sign + loop_ref)
            sampled = _matching.regular_photon_amplitude(card, reference_q)
            abs_error = float(np.max(np.abs(sampled - expected)))
            photon_abs_error = max(photon_abs_error, abs_error)
            photon_scaled_error = max(
                photon_scaled_error,
                abs_error / (alpha_em / np.pi * coefficient / scale),
            )
            ax.plot(
                q,
                actual.real,
                color=color,
                label=r"Re $h$, " + ("+" if sign == 1 else "-") + "local",
            )
            ax.plot(
                reference_q,
                expected.real,
                "o",
                color=color,
                mfc="white",
                ms=3.3,
                mew=0.8,
                linestyle="none",
            )
            if sign == 1:
                ax.plot(
                    q, actual.imag, color=colors[2], ls="--", label=r"Im $h$ (both)"
                )
                ax.plot(
                    reference_q,
                    expected.imag,
                    "s",
                    color=colors[2],
                    mfc="white",
                    ms=3,
                    mew=0.8,
                    linestyle="none",
                )
            photon_records.append(
                dict(
                    flavor=flavor,
                    mass_mev=mass,
                    g_f=coefficient * mass / scale,
                    c_gamma=sign * 2 * coefficient,
                    samples=[
                        dict(
                            q_mev=float(e),
                            h_real_mev_minus1=float(a.real),
                            h_imag_mev_minus1=float(a.imag),
                            integral_real_mev_minus1=float(r.real),
                            integral_imag_mev_minus1=float(r.imag),
                        )
                        for e, a, r in zip(reference_q, sampled, expected, strict=True)
                    ],
                )
            )
        ax.axvline(threshold, color=".35", ls=":", lw=1)
        ax.axhline(0, color=".5", lw=0.6)
        ax.set(
            title=f"({letter}) "
            + ("Electron" if flavor == "e" else "Muon")
            + " triangle + signed contact",
            xlabel=r"$q$ [MeV]",
            ylabel=r"$h(q)$ [MeV$^{-1}$]",
            xlim=(0.15 * threshold, 2.5 * threshold),
        )
        ax.text(
            0.40,
            0.94,
            r"$2m_{" + ("e" if flavor == "e" else r"\mu") + r"}$",
            transform=ax.transAxes,
            va="top",
            fontsize=11,
        )
        ax.legend(frameon=False, loc="lower right", fontsize=9)
    for ax in axes.flat:
        ax.grid(True, color=".88", linewidth=0.5)
        for spine in ax.spines.values():
            spine.set_visible(True)
        ax.tick_params(labelsize=10)
    fig.savefig(out / "mixed_matching.png", dpi=100)
    fig.savefig(out / "mixed_matching.pdf")
    plt.close(fig)
    sources = {}
    for module in [_matching, _mixed_cp, _source, _rates, hazma.parameters]:
        path = Path(module.__file__)
        sources[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    receipt = dict(
        command="python mixed_matching_figure.py --repo <Hazma-checkout> --output <figure-directory>",
        revision=git(repo, "rev-parse", "HEAD"),
        dirty_status=git(repo, "status", "--porcelain=v1"),
        source_sha256=sources,
        inputs=dict(
            dm_mass_mev=mx,
            mediator_mass_mev=ma,
            coupling_norm_squared=0.16,
            alpha_em=alpha_em,
            scale_mev=scale,
            lepton_coefficient=coefficient,
            other_fermion_sources=0,
            c_g=0,
            c_f=0,
        ),
        reference=dict(
            pair="Explicit u/v spinors; coherent fermion t/u exchange; 1/4 spin average; 1/2! phase space; angular quadrature epsrel=2e-12",
            photon="Feynman-parameter triangle -2m^2 integral_0^1 dx integral_0^(1-x) dy / (m^2-q^2*x*y-i0); split logarithmic integral epsrel=2e-11, epsabs=1e-10; analytic negative cut",
        ),
        residuals=dict(
            pair_max_relative=pair_error,
            photon_max_absolute_mev_minus1=photon_abs_error,
            photon_max_error_over_natural_amplitude=photon_scaled_error,
        ),
        pair=records,
        photon=photon_records,
    )
    (out / "evaluation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    # Float64 spinor cancellations and split logarithmic quadrature determine
    # these conservative budgets; no observable approximation is involved.
    pair_budget, photon_budget = 2e-8, 2e-9
    assert pair_error < pair_budget, pair_error
    assert photon_scaled_error < photon_budget, photon_scaled_error
    print(json.dumps(receipt["residuals"], indent=2))


if __name__ == "__main__":
    main()

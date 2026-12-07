#!/usr/bin/env python3
"""Exclusive bare-field radiative checks; all dimensionful inputs use MeV.

Reference: Balkin et al., arXiv:2506.15637, sections 5.1–5.2, equations
(56), (59)–(65). This implements unsimplified flavor traces and physical
polarization determinants independently of the production kernels.
Run with a Hazma checkout containing the radiative provider and its dependencies.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.legendre import leggauss

BLUE = "#1765ad"
ORANGE = "#cc671b"


def reference_amplitude(q, t, z, d, p):
    """Uncontracted U(3) flavor sums; return coherent outgoing amplitude."""
    charge = np.diag([2 / 3, -1 / 3, -1 / 3])
    plus = np.zeros((3, 3))
    plus[0, 1] = 1 / np.sqrt(2)
    minus = plus.T
    diagonal = np.diag(d)
    tr = lambda x: 2 * np.trace(x)
    matrices = [diagonal, plus, minus]
    triple = np.zeros((3, 3))
    for order in itertools.permutations(range(3)):
        inversions = sum(order[i] > order[j] for i in range(3) for j in range(i + 1, 3))
        triple += (
            (-1) ** inversions
            * matrices[order[0]]
            @ matrices[order[1]]
            @ matrices[order[2]]
        )
    g = np.sqrt(12 * np.pi)
    contact = tr(charge @ triple) / (3 * g**2 * 92.2**2)
    beta = np.sqrt(np.maximum(0, 1 - 4 * p.charged_pion_mass**2 / t))
    inv = [
        t,
        p.charged_pion_mass**2 + (q * q - t) * (1 - beta * z) / 2,
        p.charged_pion_mass**2 + (q * q - t) * (1 + beta * z) / 2,
    ]

    def bw(x):
        b = np.sqrt(np.maximum(0, 1 - 4 * p.charged_pion_mass**2 / x))
        b0 = np.sqrt(1 - 4 * p.charged_pion_mass**2 / p.rho_mass**2)
        width = p.rho_width * np.sqrt(x) / p.rho_mass * (b / b0) ** 3
        return 1 / (x - p.rho_mass**2 + 1j * np.sqrt(x) * width)

    exchange = np.zeros(np.broadcast_shapes(t.shape, z.shape), complex)
    for vector in [np.diag([0.5, -0.5, 0]), plus, minus]:
        dagger = vector.T.conj()
        a = tr(vector @ (charge @ diagonal + diagonal @ charge)) * tr(
            dagger @ (plus @ minus - minus @ plus)
        )
        b = -tr(dagger @ (charge @ plus + plus @ charge)) * tr(
            vector @ (diagonal @ minus - minus @ diagonal)
        )
        c = tr(dagger @ (charge @ minus + minus @ charge)) * tr(
            vector @ (diagonal @ plus - plus @ diagonal)
        )
        exchange += a * bw(inv[0]) + b * bw(inv[1]) + c * bw(inv[2])
    scale = 3 * np.sqrt(4 * np.pi / 137.035999) * g * g / (4 * np.pi**2)
    return scale * (contact + exchange), scale * contact, scale * exchange


def reference_density(q, energies, z, d, p):
    """dB/dE dz from explicit dipion-frame polarization determinants."""
    t = q * q - 2 * q * energies[:, None]
    t = np.maximum(t, 4 * p.charged_pion_mass**2)
    z = z[None, :]
    root = np.sqrt(t)
    momentum = np.sqrt(np.maximum(0, t / 4 - p.charged_pion_mass**2))
    shape = np.broadcast_shapes(t.shape, z.shape)
    photon = np.zeros(shape + (4,))
    pion_plus = photon.copy()
    pion_minus = photon.copy()
    photon[..., 0] = photon[..., 3] = (q * q - t) / (2 * root)
    pion_plus[..., 0] = pion_minus[..., 0] = root / 2
    pion_plus[..., 1] = momentum * np.sqrt(1 - z * z)
    pion_plus[..., 3] = momentum * z
    pion_minus[..., 1:] = -pion_plus[..., 1:]
    spin_sum = np.zeros(shape)
    for polarization in np.eye(4)[1:3]:
        eps = np.broadcast_to(polarization, shape + (4,))
        spin_sum += (
            np.linalg.det(np.stack([eps, photon, pion_plus, pion_minus], axis=-2)) ** 2
        )
    beta = 2 * momentum / root
    # Sequential dPhi3/dt dz, optical 1/2, and |dt/dE|=2q.
    measure = (q * q - t) * beta / (256 * np.pi**3 * q * q) * spin_sum * q
    amplitude, contact, exchange = reference_amplitude(q, t, z, d, p)
    return measure * abs(amplitude) ** 2, measure * (
        abs(contact) ** 2 + abs(exchange) ** 2
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(repo))
    from hazma import parameters as p
    from hazma.pseudo_scalar_mediator._radiative import (
        ChiralRadiativeVertices,
        pipi_gamma_cut,
        pipi_gamma_density,
    )
    import hazma.pseudo_scalar_mediator._radiative as provider

    if not Path(provider.__file__).resolve().is_relative_to(repo):
        raise RuntimeError("Imported provider is outside --repo")
    d = np.array([1.0, -0.4, 0.6]) / (2 * 92.2)
    vertices = ChiralRadiativeVertices(
        flavor_columns=(tuple(d),), decay_constant=92.2, alpha=1 / 137.035999
    )
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["cmr10"],
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
            "font.size": 12,
            "axes.titlesize": 13,
            "legend.fontsize": 10,
            "axes.labelsize": 12,
        }
    )
    fig = plt.figure(figsize=(8, 8.8))
    grid = fig.add_gridspec(3, 2, height_ratios=[1, 1.6, 0.55])
    axes = [
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[1, :]),
        fig.add_subplot(grid[2, :]),
    ]
    errors = {}
    arrays = {}
    maximum_energy = 1100.0
    for ax, channel, mass, generator in zip(
        axes[:2],
        ["omega gamma", "phi gamma"],
        [p.omega_mass, p.phi_mass],
        [np.diag([0.5, 0.5, 0]), np.diag([0, 0, 1 / np.sqrt(2)])],
    ):
        delta = np.geomspace(1e-3, maximum_energy - mass, 180)
        qs = mass + delta
        actual = np.array(
            [vertices.vector_cuts(float(q))[channel][0, 0].real / q for q in qs]
        )
        trace = 2 * np.trace(np.diag(d) @ generator @ np.diag([2 / 3, -1 / 3, -1 / 3]))
        # Eq. (56): alpha_g=3 and no photon identity factor.
        reference = (
            9
            * (1 / 137.035999)
            * 3
            * trace**2
            * qs**3
            * (1 - mass**2 / qs**2) ** 3
            / (32 * np.pi**3)
        )
        errors[channel] = float(np.max(abs(actual / reference - 1)))
        norm = 1e6
        ax.plot(delta, actual / delta**3 * norm, color=BLUE, label="Hazma")
        ax.plot(
            delta, reference / delta**3 * norm, color=ORANGE, ls="--", label="Eq. (56)"
        )
        ax.set(
            xscale="log",
            xlabel=r"$q-m_V$ [MeV]",
            ylabel=r"$10^6\Gamma/(q-m_V)^3$ [MeV$^{-2}$]",
            title=r"$\omega\gamma$" if channel.startswith("omega") else r"$\phi\gamma$",
        )
        ax.text(
            0.04,
            0.08,
            r"$\Gamma(q\leq m_V)=0$"
            + f"\n"
            + rf"$\Gamma({maximum_energy:g}\,\mathrm{{MeV}})=$"
            + f"{actual[-1]:.3g} MeV",
            transform=ax.transAxes,
            fontsize=10,
        )
        ax.legend(frameon=False, loc="center left")
        arrays[channel] = dict(
            q=qs.tolist(), width_MeV=actual.tolist(), reference_MeV=reference.tolist()
        )
    q = 900.0
    endpoint = (q * q - 4 * p.charged_pion_mass**2) / (2 * q)
    energies = np.linspace(0, endpoint, 701)
    z, w = leggauss(96)
    t = np.maximum(q * q - 2 * q * energies[:, None], 4 * p.charged_pion_mass**2)
    h = vertices.pion_form_factor(q, t, z[None, :])
    actual = (
        2
        * q
        * np.sum(
            pipi_gamma_density(q, t, z[None, :], h, pion_mass=p.charged_pion_mass)[
                ..., 0, 0
            ].real
            * w,
            axis=1,
        )
    )
    zr, wr = leggauss(192)
    density, incoherent = reference_density(q, energies, zr, d, p)
    reference = density @ wr
    incoherent = incoherent @ wr
    # Exact physical support overrides roundoff in q²-2q E at the endpoint.
    actual[[0, -1]] = 0
    reference[[0, -1]] = 0
    incoherent[[0, -1]] = 0
    # Independent energy integral fixes the conditional count normalization.
    xe, we = leggauss(256)
    ee = (xe + 1) * endpoint / 2
    total_reference = float(
        np.sum((reference_density(q, ee, zr, d, p)[0] @ wr) * we) * endpoint / 2
    )
    total_actual = float(
        pipi_gamma_cut(q, vertices.pion_form_factor, pion_mass=p.charged_pion_mass)[
            0, 0
        ].real
    )
    actual /= total_actual
    reference /= total_reference
    incoherent /= total_reference
    scale = 1000
    axes[2].plot(energies, actual * scale, color=BLUE, label="Hazma, coherent")
    axes[2].plot(
        energies,
        reference * scale,
        color=ORANGE,
        ls="--",
        label="Flavor traces + polarizations",
    )
    axes[2].plot(
        energies,
        incoherent * scale,
        color="#777777",
        ls=":",
        label=r"$|A_c|^2+|A_\rho|^2$ (same normalization)",
    )
    rho_energy = (q * q - p.rho_mass**2) / (2 * q)
    axes[2].axvline(rho_energy, ymax=0.64, color="#555555", lw=0.8, alpha=0.7)
    axes[2].annotate(
        r"$t=m_\rho^2$",
        xy=(rho_energy, 0.11),
        xycoords=("data", "axes fraction"),
        xytext=(8, 0),
        textcoords="offset points",
        fontsize=11,
    )
    axes[2].set(
        xlim=(0, endpoint),
        xlabel=r"Prompt photon energy $E_\gamma$ [MeV]",
        ylabel=r"$10^3\,dN_\gamma/dE_\gamma$ [MeV$^{-1}$]",
        title=r"$q=900$ MeV: $\pi^+\pi^-\gamma$ conditional prompt spectrum",
    )
    axes[2].legend(frameon=False, loc="upper left")
    residual = (actual - reference) * scale
    axes[3].plot(energies, residual, color=BLUE)
    axes[3].axhline(0, color=ORANGE, ls="--", lw=1)
    axes[3].set(
        xlim=(0, endpoint),
        xlabel=r"$E_\gamma$ [MeV]",
        ylabel=r"$10^3\Delta(dN/dE)$ [MeV$^{-1}$]",
    )
    axes[3].text(
        0.98,
        0.88,
        "Hazma − reference",
        transform=axes[3].transAxes,
        ha="right",
        fontsize=10,
    )
    axes[3].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    for ax in axes:
        ax.grid(True, alpha=0.16)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.8)
    fig.suptitle(
        "Exclusive radiative cuts: independent normalization checks\n"
        + r"Synthetic bare column $d=(1,-0.4,0.6)/(2\times92.2\,\mathrm{MeV})$",
        fontsize=14,
    )
    fig.subplots_adjust(
        left=0.105, right=0.985, bottom=0.13, top=0.86, hspace=0.7, wspace=0.3
    )
    fig.text(
        0.5,
        0.035,
        r"$\int dE_\gamma\,dN_\gamma/dE_\gamma=1$; endpoints: $0$ and "
        + f"{endpoint:.6f} MeV\n"
        + "Bare-field LO HLS benchmark; exclusive prompt channels.",
        ha="center",
        fontsize=10,
    )
    fig.savefig(args.output / "radiative.png", dpi=100)
    fig.savefig(args.output / "radiative.pdf")
    width_figure, width_axes = plt.subplots(
        1, 2, figsize=(8, 2.6), layout="constrained"
    )
    for axis, channel, mass, title in zip(
        width_axes,
        ["omega gamma", "phi gamma"],
        [p.omega_mass, p.phi_mass],
        [r"$\omega\gamma$", r"$\phi\gamma$"],
        strict=True,
    ):
        sample = arrays[channel]
        delta = np.asarray(sample["q"]) - mass
        relative = np.asarray(sample["width_MeV"]) / sample["reference_MeV"] - 1
        axis.semilogx(delta, relative * 1e10, color=BLUE)
        axis.axhline(0, color=ORANGE, ls="--", lw=0.8)
        axis.set(
            xlabel=r"$q-m_V$ [MeV]",
            ylabel=r"$10^{10}(\Gamma/\Gamma_{\rm ref}-1)$",
            title=title,
        )
        axis.grid(True, alpha=0.16)
        for spine in axis.spines.values():
            spine.set_visible(True)
    width_figure.savefig(args.output / "vector-width-residuals.png", dpi=100)
    errors.update(
        pipi_cut_relative=abs(total_actual / total_reference - 1),
        spectrum_max_absolute_MeV_inverse=float(np.max(abs(actual - reference))),
    )
    assert max(errors["omega gamma"], errors["phi gamma"]) < 1e-8
    assert errors["pipi_cut_relative"] < 3e-8
    assert errors["spectrum_max_absolute_MeV_inverse"] < 1e-9
    assert actual[0] == actual[-1] == reference[0] == reference[-1] == 0
    commit = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--short"], text=True
    )
    receipt = dict(
        commit=commit,
        dirty_provisional=bool(dirty),
        status=dirty,
        provider_sha256=hashlib.sha256(
            Path(provider.__file__).read_bytes()
        ).hexdigest(),
        benchmark=dict(
            flavor_MeV_inverse=d.tolist(),
            q_MeV=q,
            maximum_vector_energy_MeV=maximum_energy,
            f_MeV=92.2,
            alpha=1 / 137.035999,
            m_pi_MeV=p.charged_pion_mass,
            m_rho_MeV=p.rho_mass,
            m_omega_MeV=p.omega_mass,
            m_phi_MeV=p.phi_mass,
            width_rho_MeV=p.rho_width,
            endpoint_MeV=endpoint,
        ),
        normalization=dict(
            B_production_MeV2=total_actual,
            B_reference_MeV2=total_reference,
            Gamma_production_MeV=total_actual / q,
        ),
        errors=errors,
        command="python radiative_figure.py --repo . --output figures",
        references=[
            "https://arxiv.org/html/2506.15637v2#S5.SS1",
            "https://arxiv.org/html/2506.15637v2#S5.SS2",
        ],
    )
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    arrays["spectrum"] = dict(
        energy_MeV=energies.tolist(),
        production_per_MeV=actual.tolist(),
        reference_per_MeV=reference.tolist(),
        incoherent_same_norm_per_MeV=incoherent.tolist(),
    )
    (args.output / "curves.json").write_text(json.dumps(arrays) + "\n")
    print(json.dumps(errors, indent=2))


if __name__ == "__main__":
    main()

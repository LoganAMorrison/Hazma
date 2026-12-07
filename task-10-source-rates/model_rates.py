"""Synthetic isolated-source figure; run with --repo CHECKOUT --output DIRECTORY.

--reference-only validates and renders analytic references without importing Hazma.
The integrated run requires a single checkout containing all implementation modules.
No source paths are written to the publishable receipt.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

INPUT = dict(
    dm_mass_mev=130.0,
    mediator_mass_mev=300.0,
    scale_mev=1e6,
    g_s=0.12,
    g_p=0.18,
    g_f={"e": 0.03, "mu": 0.07},
)
CONSTANTS = dict(
    electron_mass_mev=0.5109989461, muon_mass_mev=105.6583745, alpha_em=1 / 137.04
)
CHANNELS = ("e e", "mu mu", "x x", "g g")
LABELS = (r"$e^+e^-$", r"$\mu^+\mu^-$", r"$\chi\bar\chi$", r"$\gamma\gamma$")
COLORS = ("#0072B2", "#D55E00", "#009E73", "#9A52A0")
STYLES = ("-", "--", "-.", ":")


def beta(q: float | np.ndarray, mass: float) -> np.ndarray:
    return np.sqrt(np.maximum(0.0, 1 - (2 * mass / np.asarray(q)) ** 2))


def reference_widths(q: float | np.ndarray) -> dict[str, np.ndarray]:
    """Tree Dirac widths plus mass-basis lepton triangle, all in MeV.

    Γ_f=M g_f² β_f/(8π); Γ_chi=M(g_p² β+g_s² β³)/(8π).
    For L_gamma=h a F Ftilde/4, Γ_gg=M³ |h|²/(64π).
    Triangle continuation: tau arcsin²(1/sqrt(tau)), q²+i0.
    """
    q = np.asarray(q, dtype=float)
    result = {}
    amplitude = np.zeros_like(q, dtype=complex)
    for flavor, mass in (
        ("e", CONSTANTS["electron_mass_mev"]),
        ("mu", CONSTANTS["muon_mass_mev"]),
    ):
        coupling = INPUT["g_f"][flavor]
        result[f"{flavor} {flavor}"] = q * coupling**2 * beta(q, mass) / (8 * np.pi)
        # Complex arcsin directly supplies the causal above-threshold branch;
        # the overall sign of h is irrelevant for these two same-sign sources.
        tau = (2 * mass / q) ** 2
        loop = tau * np.arcsin((q / (2 * mass)).astype(complex)) ** 2
        amplitude += coupling / mass * loop
    b = beta(q, INPUT["dm_mass_mev"])
    result["x x"] = q * (INPUT["g_p"] ** 2 * b + INPUT["g_s"] ** 2 * b**3) / (8 * np.pi)
    h = CONSTANTS["alpha_em"] / np.pi * amplitude
    result["g g"] = q**3 * abs(h) ** 2 / (64 * np.pi)
    result["total"] = sum(result.values())
    return result


def reference_rate(q: float | np.ndarray, width: float) -> np.ndarray:
    """Exclusive muon sigma v_M in MeV^-2, per incoming Dirac pair.

    Spin average gives s(g_p²+g_s² β_chi²)/2; the outgoing spin sum
    gives 2s g_mu². Integrated two-body phase space gives β_mu/(8πs)
    after Møller flux. The constant-width inverse has |D|^-2 below.
    """
    q = np.asarray(q)
    s = q**2
    initial = INPUT["g_p"] ** 2 + INPUT["g_s"] ** 2 * beta(q, INPUT["dm_mass_mev"]) ** 2
    denominator = (s - INPUT["mediator_mass_mev"] ** 2) ** 2 + (
        INPUT["mediator_mass_mev"] * width
    ) ** 2
    rate = (
        s
        * initial
        * INPUT["g_f"]["mu"] ** 2
        * beta(q, CONSTANTS["muon_mass_mev"])
        / (8 * np.pi * denominator)
    )
    return np.where(q >= 2 * INPUT["dm_mass_mev"], rate, 0)


def validate_reference() -> dict[str, str]:
    """Pinned phase-space and pole scaling checks; no implementation import."""
    np.testing.assert_allclose(beta(10.0, 4.0), 0.6, rtol=2e-15)
    np.testing.assert_equal(beta(np.array([7.0, 8.0]), 4.0), [0.0, 0.0])
    # At β=3/5, scalar and pseudoscalar widths carry β³ and β respectively.
    q = 325.0  # 2 mx/q = 4/5
    expected = q * (0.18**2 * 0.6 + 0.12**2 * 0.216) / (8 * np.pi)
    np.testing.assert_allclose(reference_widths(q)["x x"], expected, rtol=2e-15)
    m = INPUT["mediator_mass_mev"]
    np.testing.assert_allclose(
        reference_rate(m, 2.0) / reference_rate(m, 1.0), 0.25, rtol=2e-15
    )
    return {
        "pinned_beta_3_over_5": "passed",
        "threshold_exact_zero": "passed",
        "mixed_dark_width_beta_and_beta_cubed": "passed",
        "pole_inverse_width_squared": "passed",
    }


def load_model(repo: Path) -> tuple[type, type, str]:
    repo = repo.resolve()
    sys.path.insert(0, str(repo))
    hazma = importlib.import_module("hazma")

    if not Path(hazma.__file__).resolve().is_relative_to(repo / "hazma"):
        raise RuntimeError(
            "Hazma import does not resolve inside the requested repository"
        )
    modules = [
        importlib.import_module("hazma.pseudo_scalar_mediator." + name)
        for name in ("_model", "_source")
    ]
    for module in modules:
        if not Path(module.__file__).resolve().is_relative_to(repo / "hazma"):
            raise RuntimeError(
                "Model/source import resolves outside the requested repository"
            )
    head = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = bool(
        subprocess.check_output(
            ["git", "-C", str(repo), "status", "--porcelain"], text=True
        ).strip()
    )
    # A clean checkout makes the recorded commit a reproducible implementation.
    if dirty:
        raise RuntimeError(
            "Use a clean integrated checkout to associate results with a commit"
        )
    return modules[0].PseudoScalarMediator, modules[1].PseudoScalarSource, head


def main() -> None:  # noqa: PLR0912, PLR0915 - linear figure and receipt workflow
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.reference_only and args.repo is None:
        parser.error("--repo is required for an implementation comparison")
    checks = validate_reference()
    receipt = dict(
        schema=1,
        synthetic=True,
        input=INPUT,
        constants=CONSTANTS,
        reference="Dirac two-body spin sums and phase space; constant-width Breit-Wigner; mass-basis lepton triangle",
        convention="sigma v_Moller per distinguishable incoming pair; no population factor",
        checks=checks,
        git_head=None,
        import_verified=False,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        implementation_status="unrun",
        errors={},
    )
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    Model = Source = None
    if not args.reference_only:
        Model, Source, receipt["git_head"] = load_model(args.repo)
        receipt["import_verified"] = True
        receipt["implementation_status"] = "passed"
    masses = np.unique(
        np.r_[np.linspace(180, 340, 241), 2 * CONSTANTS["muon_mass_mev"], 260.0]
    )
    expected = reference_widths(masses)
    widths = {key: np.asarray(value) for key, value in expected.items()}
    if Model:
        rows = [
            Model.from_source(
                Source(**{**INPUT, "mediator_mass_mev": float(m)})
            ).partial_widths()
            for m in masses
        ]
        widths = {
            key: np.array([row[key] for row in rows]) for key in (*CHANNELS, "total")
        }
        for key in widths:
            # Independent elementary analytic formulas agree near machine precision.
            np.testing.assert_allclose(
                widths[key], expected[key], rtol=2e-11, atol=1e-18
            )
            receipt["errors"]["width_" + key] = float(
                np.max(abs(widths[key] - expected[key]))
            )
    natural_width = float(reference_widths(INPUT["mediator_mass_mev"])["total"])
    q = INPUT["mediator_mass_mev"] + natural_width * np.linspace(-4, 4, 401)
    factors = (1.0, 0.5, 2.0)
    refs = [reference_rate(q, natural_width * f) for f in factors]
    rates = refs
    branch_difference = None
    if Model:
        source = Source(**INPUT)
        natural = Model.from_source(source)
        physical = natural.partial_widths()
        physical_branches = natural.decay_branching_fractions()
        natural_width = physical["total"]
        models = [natural] + [
            Model.from_source(replace(source, width_override_mev=f * natural_width))
            for f in factors[1:]
        ]
        rates = [
            np.asarray(model.annihilation_sigma_v_funcs()["mu mu"](q))
            for model in models
        ]
        for model, f, rate, ref in zip(models, factors, rates, refs, strict=True):
            assert model.partial_widths() == physical
            assert model.decay_branching_fractions() == physical_branches
            np.testing.assert_allclose(
                model.annihilation_resonances(),
                [(300.0, f * natural_width)],
                rtol=2e-11,
            )
            np.testing.assert_allclose(rate, ref, rtol=2e-11, atol=0.0)
        branch_difference = 0.0
        receipt["errors"]["maximum_rate_relative"] = float(
            max(
                np.max(abs(rate / ref - 1))
                for rate, ref in zip(rates, refs, strict=True)
            )
        )
    receipt["errors"]["override_physical_branch_max_absolute"] = branch_difference
    receipt["natural_width_mev"] = natural_width
    receipt["physical_branching_at_300_mev"] = {
        key: float(reference_widths(300.0)[key] / reference_widths(300.0)["total"])
        for key in CHANNELS
    }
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
    fig, axes = plt.subplots(
        2, 2, figsize=(10.5, 7.1), gridspec_kw={"height_ratios": [1, 0.85]}
    )
    width_ax, pole_ax, branch_ax, residual_ax = axes.ravel()
    for key, label, color, style in zip(CHANNELS, LABELS, COLORS, STYLES, strict=True):
        width_ax.plot(masses, widths[key], label=label, color=color, ls=style, lw=2)
        branch_ax.plot(
            masses, widths[key] / widths["total"], color=color, ls=style, lw=2
        )
    width_ax.set(
        yscale="log",
        ylim=(1e-8, 2),
        ylabel=r"Partial width $\Gamma_F$ [MeV]",
        title="Physical partial widths",
    )
    width_ax.legend(frameon=False, ncol=2)
    branch_ax.set(
        xlabel=r"Mediator mass $m_a$ [MeV]",
        ylabel=r"Physical decay branching $B_F$",
        ylim=(-0.03, 1.03),
    )
    for ax in (width_ax, branch_ax):
        ax.set_xlim(180, 340)
        for threshold, name in (
            (2 * CONSTANTS["muon_mass_mev"], r"$2m_\mu$"),
            (260.0, r"$2m_\chi$"),
        ):
            ax.axvline(threshold, color=".4", lw=0.8, ls=":")
            if ax is width_ax:
                ax.text(threshold + 2, 0.6, name, fontsize=11)
    peak = float(reference_rate(300.0, natural_width))
    for f, rate, ref, color, style in zip(
        factors, rates, refs, COLORS[:3], STYLES[:3], strict=True
    ):
        pole_ax.plot(
            q,
            rate / peak,
            label=rf"$\Gamma_{{prop}}={f:g}\Gamma_{{phys}}$",
            color=color,
            ls=style,
            lw=2,
        )
        if Model:
            pole_ax.plot(
                q[::20], (ref / peak)[::20], "o", color=color, ms=3, fillstyle="none"
            )
            residual_ax.plot(q, rate / ref - 1, color=color, ls=style)
    pole_ax.set(
        ylabel=r"$\sigma v_{\mathrm{M}}\,/\,(\sigma v_{\mathrm{M}})_{\mathrm{natural\ pole}}$",
        title=r"$\chi\bar\chi\to\mu^+\mu^-$: propagator-width test",
    )
    pole_ax.legend(frameon=False, fontsize=10)
    coefficient, exponent = f"{peak:.2e}".split("e")
    pole_ax.text(
        0.03,
        0.97,
        "Natural peak\n" + rf"${coefficient}\times10^{{{int(exponent)}}}$ MeV$^{{-2}}$",
        transform=pole_ax.transAxes,
        va="top",
        fontsize=10,
    )
    residual_ax.set(
        xlabel=r"CM energy $\sqrt{s}$ [MeV]",
        ylabel="Model / analytic reference - 1",
    )
    if not Model:
        residual_ax.text(
            0.5,
            0.55,
            "Implementation residuals deferred\nRun against a clean integrated checkout",
            transform=residual_ax.transAxes,
            ha="center",
            va="center",
            fontsize=12,
        )
        residual_ax.set_yticks([])
    else:
        span = max(
            2e-15,
            2
            * max(
                np.max(abs(rate / ref - 1))
                for rate, ref in zip(rates, refs, strict=True)
            ),
        )
        residual_ax.set_ylim(-span, span)
        residual_ax.axhline(0, color=".4", lw=0.8)
        residual_ax.text(
            0.5,
            0.85,
            "Physical widths and branching identical for all overrides",
            transform=residual_ax.transAxes,
            ha="center",
            fontsize=9,
        )
    for ax in (pole_ax, residual_ax):
        ax.set_xlim(q[0], q[-1])
        ax.xaxis.set_major_locator(MaxNLocator(5))
    for ax in axes.ravel():
        ax.grid(alpha=0.17)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.8)
    title = "Synthetic isolated lepton source"
    if not Model:
        title += "\nAnalytic reference preview"
    fig.suptitle(title, fontsize=13, y=0.985)
    fig.text(
        0.5,
        0.015,
        r"$m_\chi=130$ MeV, $g_s=0.12$, $g_p=0.18$, $g_e=0.03$, $g_\mu=0.07$; $\Lambda=10^6$ MeV; all other sources zero.",
        ha="center",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 0.99))
    for extension in ("png", "pdf", "svg"):
        fig.savefig(args.output / ("model_rates." + extension), dpi=100)
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    plt.close(fig)
    print(
        json.dumps(
            {
                "reference_checks": checks,
                "implementation_status": receipt["implementation_status"],
            }
        )
    )


if __name__ == "__main__":
    main()

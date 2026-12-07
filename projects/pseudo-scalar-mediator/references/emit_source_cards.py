"""Regenerate synthetic source-card examples; these are not validated models.

Run from an editable Hazma checkout with
``python projects/pseudo-scalar-mediator/references/emit_source_cards.py``.
The deliberately simple masses and couplings are illustrative user inputs.
The Yukawa family alone reads shared Hazma SM masses and Higgs vev.
"""

from pathlib import Path

from hazma.pseudo_scalar_mediator._source import PseudoScalarSource


def main() -> None:
    inputs = dict(dm_mass_mev=50.0, mediator_mass_mev=200.0, scale_mev=1.0e6)
    common = dict(inputs, g_p=0.2)
    cards = {
        "yukawa": PseudoScalarSource.yukawa(0.01, **common),
        "gluonic": PseudoScalarSource.gluonic(0.01, **common),
        "isovector": PseudoScalarSource.isovector(0.01, **common),
        "electron-only": PseudoScalarSource.electron_only(0.01, **common),
        "mixed-cp": PseudoScalarSource.mixed_cp(g_s=0.1, g_p=0.2, g_e=0.01, **inputs),
    }
    directory = (
        Path(__file__).resolve().parents[3] / "hazma/pseudo_scalar_mediator/benchmarks"
    )
    directory.mkdir(exist_ok=True)
    for name, card in cards.items():
        (directory / f"source-{name}.json").write_text(card.to_json() + "\n")


if __name__ == "__main__":
    main()

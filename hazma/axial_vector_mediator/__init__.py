"""Spin-one mediator with vector and axial couplings to Dirac dark matter.

Energies, masses and widths use MeV, and rates and cross sections use
MeV⁻², per dark-matter pair.
"""

from ._couplings import LeptonCouplings
from ._model import AxialVectorMediator
from ._uv import (
    AnomalyReport,
    GenerationCharges,
    H1H2SBounds,
    UVModelCard,
    minimal_h1h2s_bounds,
)

__all__ = [
    "AnomalyReport",
    "AxialVectorMediator",
    "GenerationCharges",
    "H1H2SBounds",
    "LeptonCouplings",
    "UVModelCard",
    "minimal_h1h2s_bounds",
]

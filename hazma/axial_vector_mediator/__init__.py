"""Spin-one mediator with vector and axial couplings to Dirac dark matter.

Energies, masses and widths use MeV, and rates and cross sections use
MeV⁻², per dark-matter pair.
"""

from hazma.hazma_errors import PerturbativityWarning, UnsupportedDomainError

from ._couplings import LeptonCouplings
from ._domains import DomainDeclaration, DomainFlags, domain_declarations
from ._invisible import InvisibleMesonDecays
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
    "DomainDeclaration",
    "DomainFlags",
    "GenerationCharges",
    "H1H2SBounds",
    "InvisibleMesonDecays",
    "LeptonCouplings",
    "PerturbativityWarning",
    "UVModelCard",
    "UnsupportedDomainError",
    "domain_declarations",
    "minimal_h1h2s_bounds",
]

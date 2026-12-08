"""Spin-zero mediators coupled to Dirac dark matter.

Masses, energies and widths use MeV. Rates and cross sections are per
incoming particle/antiparticle pair in MeV^-2.
"""

from ._model import PseudoScalarMediator
from ._source import PseudoScalarSource

__all__ = ["PseudoScalarMediator", "PseudoScalarSource"]

"""Conditional stable yields depend on a finite response direction, not scale."""

import numpy as np
import pytest

from hazma.pseudo_scalar_mediator import _generic_yields
from hazma.pseudo_scalar_mediator._flavor_three_pion import FlavorThreePionCuts


@pytest.mark.parametrize("scale", [1.7e308, 1e-320])
def test_finite_complex_response_extreme_scales_preserve_direction(
    scale: float,
) -> None:
    response = np.array([complex(scale, scale), 0j, 0j, 0j])
    normalized = _generic_yields._response(response)
    assert np.all(np.isfinite(normalized))
    assert normalized == pytest.approx(np.array([1 + 1j, 0j, 0j, 0j]), rel=2e-15)
    provider = FlavorThreePionCuts(axial=(1e-3, 0.0, 0.0))
    energies = np.array([1.0, 10.0, 50.0])
    expected = _generic_yields.three_pion_spectrum(
        energies,
        450.0,
        provider=provider,
        response=np.array([1 + 1j, 0j, 0j, 0j]),
        channel="pi+ pi- pi0",
        product="positron",
    )
    actual = _generic_yields.three_pion_spectrum(
        energies,
        450.0,
        provider=provider,
        response=response,
        channel="pi+ pi- pi0",
        product="positron",
    )
    assert actual == pytest.approx(expected, rel=2e-13, abs=1e-15)

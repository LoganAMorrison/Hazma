"""Direct binding contracts for simplified mediator-pair production."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from hazma._core import axial_vector_mediator as core

DARK = (100.0, 0.3, -0.7, 75.0)


def test_batch_rates_follow_independent_trace_pins() -> None:
    """The trace oracle pins include threshold, finite energy and strided input."""
    energies = np.array([200.0, -1.0, 201.0, -1.0, 280.0])[::2]
    actual = core.mediator_pair_sigma_v(energies, DARK)
    expected = [6.806761655392896e-7, 7.678578885089483e-7, 5.489108130049317e-6]
    # Independent trace and explicit-spinor quadratures agree within 2e-9.
    assert_allclose(actual, expected, rtol=2e-9, atol=0.0)
    assert actual.shape == energies.shape
    assert actual.dtype == np.float64
    empty = core.mediator_pair_sigma_v(np.array([], dtype=float), DARK)
    assert empty.shape == (0,)
    assert empty.dtype == np.float64


def test_threshold_density_order_and_absence() -> None:
    expected = (0.3876882776686312, 0.22462344466273756, 0.3876882776686313)
    # Exact analytic density against independent threshold spin traces.
    assert_allclose(core.mediator_pair_threshold_helicities(DARK), expected, rtol=1e-12)
    pure_axial = (100.0, 0.0, 0.00760666, 75.0)
    assert core.mediator_pair_threshold_helicities(pure_axial) == (0.5, 0.0, 0.5)
    for dark in [(100.0, 0.0, 0.0, 75.0), (*DARK[:3], 100.0), (*DARK[:3], 110.0)]:
        assert core.mediator_pair_threshold_helicities(dark) is None
        rates = core.mediator_pair_sigma_v(np.array([199.0, 200.0]), dark)
        assert np.array_equal(rates, [0.0, 0.0])


@pytest.mark.parametrize("invalid", [0.0, -1.0, np.nan, np.inf])
def test_rejects_invalid_energies(invalid: float) -> None:
    with pytest.raises(ValueError, match="energy must be finite and positive"):
        core.mediator_pair_sigma_v(np.array([200.0, invalid]), DARK)


@pytest.mark.parametrize(
    "dark",
    [(0.0, 0.3, -0.7, 75.0), (*DARK[:3], -75.0), (100.0, np.nan, -0.7, 75.0)],
)
def test_both_bindings_validate_dark_parameters(
    dark: tuple[float, float, float, float],
) -> None:
    with pytest.raises(ValueError, match="finite"):
        core.mediator_pair_sigma_v(np.array([], dtype=float), dark)
    with pytest.raises(ValueError, match="finite"):
        core.mediator_pair_threshold_helicities(dark)

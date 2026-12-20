"""Shared evidence threshold for changes in price level."""

import math

import numpy as np
from numpy.typing import NDArray


def supports_level_shift(
    simple_error: float,
    shifted_error: float,
    count: int,
    *,
    offsets: int = 1,
    tolerance: float = 0.0,
) -> bool:
    # The same prices choose both the position and the size of the shift.
    # Penalize this search in units of the remaining mean squared error.
    penalty = offsets * 3 * math.log(count) * shifted_error / count
    return bool(simple_error - shifted_error > max(tolerance, penalty))


def center_level(values: NDArray[np.float64]) -> None:
    """Center a nonempty log-price slice in place, keeping a flat level exactly zero."""
    values -= values[0]
    values -= values.mean()

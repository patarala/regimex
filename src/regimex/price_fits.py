"""Shared line fits and evidence thresholds for price segments."""

import math

import numpy as np
from numpy.typing import NDArray

type Floats = NDArray[np.float64]


def line_residuals_in_place(
    count: Floats, x: Floats, y: Floats, xx: Floats, xy: Floats, yy: Floats
) -> Floats:
    """Return squared errors in yy, consuming five private arrays of raw sums."""
    # Keep counts for the coverage check. Empty and single-price spans can
    # occur in a batch before the caller masks inadmissible candidates.
    n = np.maximum(count, 1.0)
    xy -= x * y / n
    np.square(x, out=x)
    np.square(y, out=y)
    x /= n
    y /= n
    xx -= x
    yy -= y

    np.maximum(xx, 1e-12, out=xx)
    np.square(xy, out=xy)
    xy /= xx
    yy -= xy
    np.maximum(yy, 0.0, out=yy)
    return yy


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


def center_level(values: Floats) -> None:
    """Center a nonempty log-price slice in place, keeping a flat level exactly zero."""
    values -= values[0]
    values -= values.mean()

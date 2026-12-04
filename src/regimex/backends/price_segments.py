"""Price-block statistics shared by adaptive forests and Segment MoE."""

import math
from collections.abc import Iterator

import numpy as np
from numpy.typing import NDArray

from regimex.contracts import Observation
from regimex.directions import AnalysisConfig, observation_blocks
from regimex.features import log_price_changes

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]


def price_blocks(
    rows: tuple[Observation, ...], config: AnalysisConfig, *, legacy_prices: bool = False
) -> Iterator[tuple[int, Floats, Floats, float]]:
    """Prepare log prices, line-fit moments and noise from each available block."""
    for start, stop, status in observation_blocks(rows, config):
        if status != "observed":
            continue
        raw = np.array([row.last_price for row in rows[start:stop]], dtype=np.float64)
        present = np.isfinite(raw)
        if legacy_prices:
            log_price = np.log(raw)
            log_price -= log_price[present][0]
            diff = np.diff(log_price)
        else:
            log_price = log_price_changes(raw, float(raw[present][0]))
            diff = log_price_changes(raw[1:], raw[:-1])
        size = len(raw)
        x = np.arange(size, dtype=np.float64) * present
        y = np.where(present, log_price, 0.0)
        moments = np.column_stack((present, x, y, x * x, x * y, y * y))
        prefix = np.vstack((np.zeros(6), moments.cumsum(axis=0)))
        diff = diff[np.isfinite(diff)]
        noise = config.noise_floor
        if len(diff):
            noise = max(noise, 1.4826 * float(np.median(np.abs(diff - np.median(diff)))))
        yield start, log_price, prefix, noise


def line_residuals(prefix: Floats, start: int | Ints, stop: int | Ints) -> Floats:
    """Residual sum of squares for separate intercepts and slopes on each span."""
    return line_residuals_from_moments((prefix[stop] - prefix[start]).T)


def line_residuals_from_moments(moments: Floats) -> Floats:
    """Compute the line-fit error from counts and sums of x, y, x², xy and y²."""
    count, x, y, xx, xy, yy = moments
    n = np.maximum(count, 1.0)
    spread = xx - x * x / n
    covariance = xy - x * y / n
    return np.asarray(np.maximum(0.0, yy - y * y / n - covariance**2 / np.maximum(spread, 1e-12)))


def line_fit(x: Floats, y: Floats) -> tuple[float, float]:
    """Return the slope and R² on centered step coordinates."""
    centered = y - y.mean()
    xy = float(x @ centered)
    xx = max(float(x @ x), 1e-12)
    movement = xy / xx
    fit = min(1.0, xy**2 / max(xx * float(centered @ centered), 1e-24))
    return movement, fit


def piece_evidence(values: Floats) -> tuple[float, float, float, float]:
    """Fit a common slope on either side of a possible price-level change."""
    finite = np.isfinite(values)
    x = np.flatnonzero(finite).astype(float)
    y = values[finite]
    if len(y) < 2:
        return 0.0, 0.0, 0.0, 0.0
    x = (x - x.mean()) / (len(values) - 1)
    y = y - y.mean()
    xx, xy, yy = x @ x, x @ y, y @ y

    # Candidate zero fits one intercept. Subtracting the between-group sums of
    # squares below fits two intercepts with one shared slope at each eligible cut.
    cuts = np.arange(2, len(y) - 1)
    sum_x, sum_y = x.cumsum()[cuts - 1], y.cumsum()[cuts - 1]
    sizes = 1 / cuts + 1 / (len(y) - cuts)
    within_xx = np.maximum(np.r_[xx, xx - sum_x * sum_x * sizes], 1e-24)
    within_xy = np.r_[xy, xy - sum_x * sum_y * sizes]
    within_yy = np.maximum(np.r_[yy, yy - sum_y * sum_y * sizes], 0.0)
    error = np.maximum(within_yy - within_xy * within_xy / within_xx, 0.0)
    tolerance = 32 * np.finfo(float).eps * max(float(yy), 1e-18)
    # Prefer the unsplit fit when a level change does not reduce residual error.
    best = np.flatnonzero(error <= error.min() + tolerance)[0]
    movement = np.clip(100 * within_xy / within_xx, -300, 300)
    fit = np.clip(within_xy * within_xy / within_xx / np.maximum(within_yy, 1e-20), 0, 1)
    return float(movement[best]), float(fit[best]), float(movement[0]), float(fit[0])


def scaled_movement(value: float, scale: float) -> float:
    ratio = float(value) / float(scale)
    if math.isfinite(ratio):
        return float(np.arcsinh(ratio))
    # The ratio overflowed, but asinh is still finite and rounds to log(2 * |ratio|).
    return math.copysign(math.log(2) + math.log(abs(value)) - math.log(scale), value)

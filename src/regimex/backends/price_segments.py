"""Price-block statistics shared by adaptive forests and Segment MoE."""

import math
from collections.abc import Iterable, Iterator
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from regimex.contracts import Observation
from regimex.directions import AnalysisConfig, observation_availability
from regimex.features import log_price_changes
from regimex.observation_availability import known_no_executions
from regimex.price_fits import center_level, line_residuals_in_place, supports_level_shift

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]


class PriceBlock(NamedTuple):
    start: int
    prices: Floats
    changes: Floats
    no_executions: bytes | None = None
    legacy_prices: bool = False


def checked_price_blocks(
    blocks: Iterable[PriceBlock], *, legacy_prices: bool
) -> Iterator[PriceBlock]:
    """Log differences and log ratios can diverge after feature standardization."""
    for block in blocks:
        if block.legacy_prices != legacy_prices:
            raise ValueError("prepared prices use a different log transform from the fitted model")
        yield block


def observed_prices(
    rows: tuple[Observation, ...], config: AnalysisConfig, *, legacy_prices: bool = False
) -> Iterator[PriceBlock]:
    """Build price channels separately within each observed block."""
    availability = observation_availability(rows, config)
    no_executions = availability.no_executions
    for start, stop, status in availability.blocks:
        if status != "observed":
            continue
        raw = np.fromiter(
            (row.last_price for row in rows[start:stop]), dtype=np.float64, count=stop - start
        )
        first = np.isfinite(raw).argmax()
        if legacy_prices:
            log_price = np.log(raw)
            log_price -= log_price[first]
            diff = np.diff(log_price)
        else:
            log_price = log_price_changes(raw, float(raw[first]))
            diff = log_price_changes(raw[1:], raw[:-1])
        flags = (
            no_executions[start:stop]
            if no_executions is not None
            else bytes(known_no_executions(row) for row in rows[start:stop])
        )
        yield PriceBlock(start, log_price, diff, flags, legacy_prices)


def price_blocks(
    rows: tuple[Observation, ...],
    config: AnalysisConfig,
    *,
    legacy_prices: bool = False,
    require_prints: bool = False,
) -> Iterator[tuple[int, Floats, Floats, float]]:
    prices = observed_prices(rows, config, legacy_prices=legacy_prices)
    return profile_blocks(prices, config, require_prints=require_prints)


def profile_blocks(
    blocks: Iterable[PriceBlock], config: AnalysisConfig, *, require_prints: bool = False
) -> Iterator[tuple[int, Floats, Floats, float]]:
    """Prepare line-fit moments and noise for segment partitioning."""
    for block in blocks:
        log_price, diff, no_executions = block.prices, block.changes, block.no_executions
        present = np.isfinite(log_price)
        if require_prints and no_executions is not None and b"\x01" in no_executions:
            measured = present & ~np.frombuffer(no_executions, dtype=np.bool_)
            if np.count_nonzero(measured) < config.minimum_observations:
                # The close is available, but repeats without a trade cannot
                # support a slope. Keep gaps and the shared TCN input intact.
                log_price = np.where(present, 0.0, np.nan)
                diff = np.diff(log_price)
        size = len(log_price)
        x = np.arange(size, dtype=np.float64) * present
        y = np.where(present, log_price, 0.0)
        # Each column accumulates independently in chronological order.
        prefix = np.empty((size + 1, 6), order="F")
        prefix[0] = 0
        prefix[1:, 0], prefix[1:, 1], prefix[1:, 2] = present, x, y
        np.multiply(x, x, out=prefix[1:, 3])
        np.multiply(x, y, out=prefix[1:, 4])
        np.multiply(y, y, out=prefix[1:, 5])
        np.cumsum(prefix[1:], axis=0, out=prefix[1:])
        yield block.start, log_price, prefix, block_noise(diff, config.noise_floor)


def block_noise(changes: Floats, floor: float) -> float:
    finite = changes[np.isfinite(changes)]
    # A strict majority of zeros fixes both the median and its absolute deviation.
    if not len(finite) or 2 * np.count_nonzero(finite) < len(finite):
        return floor
    return max(floor, 1.4826 * float(np.median(np.abs(finite - np.median(finite)))))


def magnitude_quantiles(magnitudes: Floats, levels: tuple[float, ...]) -> Floats:
    """Linear quantiles of a nonempty finite vector of absolute log returns."""
    # Each vector fits one instrument grid. Sorting once avoids the setup
    # cost of a general quantile reduction for each of the four return lags.
    ordered = np.sort(magnitudes)
    result = np.empty(len(levels))
    for index, level in enumerate(levels):
        rank = (len(ordered) - 1) * level
        left = int(rank)
        fraction = rank - left
        lo = float(ordered[left])
        hi = float(ordered[math.ceil(rank)])
        # Match NumPy's rounding from the nearer endpoint for stored models.
        if fraction < 0.5:
            result[index] = lo + fraction * (hi - lo)
        else:
            result[index] = hi - (1 - fraction) * (hi - lo)
    return result


def line_residuals(prefix: Floats, start: int | Ints, stop: int | Ints) -> Floats:
    """Residual sum of squares for separate intercepts and slopes on each span."""
    spans = prefix[stop] - prefix[start]
    errors = line_residuals_in_place(*spans.reshape(-1, 6).T)
    return errors.reshape(spans.shape[:-1])


def line_fit(x: Floats, y: Floats) -> tuple[float, float]:
    """Return the slope and R² on centered step coordinates."""
    centered = y - y.mean()
    xy = float(x @ centered)
    xx = max(float(x @ x), 1e-12)
    movement = xy / xx
    fit = min(1.0, xy**2 / max(xx * float(centered @ centered), 1e-24))
    return movement, fit


def _describe_fit(spread: float, covariance: float, variation: float) -> tuple[float, float]:
    movement = 100 * covariance / spread
    fit = covariance * covariance / spread / max(variation, 1e-20)
    return min(max(movement, -300.0), 300.0), min(max(fit, 0.0), 1.0)


def piece_evidence(
    values: Floats, *, penalize_shift: bool = False, measured_span: bool = False
) -> tuple[float, float, float, float]:
    """Fit a common slope on either side of a possible price-level change."""
    steps = np.flatnonzero(np.isfinite(values))
    y = values[steps]
    if len(y) < 2:
        return 0.0, 0.0, 0.0, 0.0
    x = steps.astype(float)
    if measured_span:
        # A leading or trailing pause is outside the fitted movement. Internal
        # gaps still contribute their full duration between measured prices.
        x -= x[0]
        width = x[-1]
    else:
        width = len(values) - 1
    x = (x - x.mean()) / width
    if penalize_shift and len(y) >= 4:
        center_level(y)
    else:
        y -= y.mean()
    xx = max(float(x @ x), 1e-24)
    xy, yy = float(x @ y), float(y @ y)
    simple = _describe_fit(xx, xy, yy)
    tolerance = 32 * np.finfo(float).eps * (yy if penalize_shift else max(yy, 1e-18))
    error = max(0.0, yy - xy * xy / xx)
    # No split can reduce the error below zero. The unsplit fit wins ties.
    if len(y) < 4 or error <= tolerance:
        return (*simple, *simple)

    # Removing between-group sums of squares fits two intercepts with one slope.
    cuts = np.arange(2, len(y) - 1)
    sum_x = x.cumsum()[1:-2]
    sum_y = y.cumsum()[1:-2]
    sizes = 1 / cuts + 1 / (len(y) - cuts)
    within_xx = np.maximum(xx - sum_x * sum_x * sizes, 1e-24)
    within_xy = xy - sum_x * sum_y * sizes
    within_yy = np.maximum(yy - sum_y * sum_y * sizes, 0.0)
    errors = np.maximum(within_yy - within_xy * within_xy / within_xx, 0.0)
    threshold = errors.min() + tolerance
    if not penalize_shift and error <= threshold:
        return (*simple, *simple)
    best = int((errors <= threshold).argmax())
    if penalize_shift:
        if not supports_level_shift(error, errors[best], len(y)):
            return (*simple, *simple)
        # A large level change can hide a small slope in the differences of
        # prefix sums. Refit the winning split on the original prices.
        cut = best + 2
        y = values[steps]
        for side in (slice(None, cut), slice(cut, None)):
            x[side] -= x[side].mean()
            center_level(y[side])
        adjusted = _describe_fit(float(x @ x), float(x @ y), float(y @ y))
    else:
        adjusted = _describe_fit(
            float(within_xx[best]), float(within_xy[best]), float(within_yy[best])
        )
    return (*adjusted, *simple)


def scaled_movement(value: float, scale: float) -> float:
    ratio = float(value) / float(scale)
    if math.isfinite(ratio):
        return float(np.arcsinh(ratio))
    # The ratio overflowed, but asinh is still finite and rounds to log(2 * |ratio|).
    return math.copysign(math.log(2) + math.log(abs(value)) - math.log(scale), value)

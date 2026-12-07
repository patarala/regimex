"""Multiscale piecewise-linear evidence for the adaptive direction forest."""

import math
from itertools import pairwise

import numpy as np

from regimex.backends.price_segments import (
    Floats,
    Ints,
    line_fit,
    line_residuals,
    line_residuals_from_moments,
    price_blocks,
    scaled_movement,
)
from regimex.contracts import Observation
from regimex.directions import AnalysisConfig

_SCALES = (0.625, 1.0, 1.625)
_MEASURES = (
    "line_movement",
    "line_fit",
    "intercept_adjusted_movement",
    "intercept_adjusted_fit",
    "supported_movement",
    "log_length",
    "previous_movement",
    "previous_fit",
    "next_movement",
    "next_fit",
)
FEATURE_NAMES = tuple(f"scale_{scale:g}_{name}" for scale in _SCALES for name in _MEASURES)
FEATURE_VERSION = "adaptive-multiscale/1.2"
LEGACY_FEATURE_VERSION = "adaptive-multiscale/1.0"


def _required_prices(size: int, config: AnalysisConfig, legacy_coverage: bool) -> Ints:
    """Minimum observed prices for every possible span length."""
    lengths = np.arange(size + 1)
    threshold = config.minimum_price_coverage
    product = lengths * threshold
    if legacy_coverage:
        counts = np.ceil(product).astype(np.int64)
    else:
        counts = product.astype(np.int64)
        # Compare the attainable fraction exactly as the decoder does. Rounding
        # the product upward would, for example, require 56 prices for 55% of 100.
        counts[1:] += counts[1:] / lengths[1:] < threshold
    return np.maximum(counts, config.minimum_observations)


def _best_predecessors(
    prefix: Floats,
    nodes: Ints,
    min_duration: int,
    stride: int,
    required_prices: Ints,
    penalties: Floats,
) -> Ints:
    """Choose the lowest-cost previous cut for each penalty and grid endpoint."""
    moments = np.ascontiguousarray(prefix[nodes].T)
    limits = nodes.searchsorted(nodes - min_duration, side="right")
    # On a complete grid every span meets the fractional coverage threshold.
    # A constant requirement also depends only on the number of observed prices.
    # In either case eligible starts form a prefix of the ordered candidate nodes.
    minimum_prices = required_prices[0]
    count_only = moments[0, -1] == nodes[-1] or np.all(required_prices == minimum_prices)
    if count_only:
        counts = moments[0]
        limits = np.minimum(limits, counts.searchsorted(counts - minimum_prices, side="right"))
    costs = np.full((len(penalties), len(nodes)), np.inf)
    costs[:, 0] = 0
    parents = np.zeros(costs.shape, dtype=np.int64)
    levels = np.arange(len(penalties))
    columns = np.arange(len(nodes))
    # Prefer independently solvable endpoints. Even when nearby costs depend
    # on one another, calculating their residuals in small batches is cheaper.
    batch_size = 16 if len(penalties) == 1 else min(16, max(8, min_duration // stride))
    first_reachable = int(limits.searchsorted(0, side="right"))
    for first in range(first_reachable, len(nodes), batch_size):
        stop = min(first + batch_size, len(nodes))
        limit = limits[stop - 1]
        spans = moments[:, first:stop, None] - moments[:, None, :limit]
        residual = line_residuals_from_moments(spans)
        if not count_only:
            lengths = nodes[first:stop, None] - nodes[:limit]
            residual[spans[0] < required_prices[np.maximum(lengths, 0)]] = np.inf
        # When every eligible start is in an earlier batch, all endpoints can
        # use the same table of completed costs. Otherwise update them in order.
        if limit <= first:
            residual[columns[:limit] >= limits[first:stop, None]] = np.inf
            options = costs[:, None, :limit] + residual
            best = options.argmin(axis=2)
            parents[:, first:stop] = best
            costs[:, first:stop] = options[levels[:, None], np.arange(stop - first), best]
            costs[:, first:stop] += penalties[:, None]
        elif len(penalties) == 1:
            # Segment MoE fits one penalty. Keep this recurrence one-dimensional.
            row_cost, row_parent, penalty = costs[0], parents[0], penalties[0]
            for i in range(first, stop):
                count = limits[i]
                candidates = row_cost[:count] + residual[i - first, :count]
                index = candidates.argmin()
                row_parent[i] = index
                row_cost[i] = candidates[index] + penalty
        else:
            for i in range(first, stop):
                count = limits[i]
                options = costs[:, :count] + residual[i - first, :count]
                best = options.argmin(axis=1)
                parents[:, i] = best
                costs[:, i] = options[levels, best] + penalties
    return parents


def _partitions(
    prefix: Floats,
    start: int,
    config: AnalysisConfig,
    noise: float,
    scales: tuple[float, ...],
    *,
    legacy_coverage: bool = False,
) -> list[list[int]]:
    """Fit the requested scales jointly on a bounded grid, then refine cuts at single steps."""
    size = len(prefix) - 1
    width = config.min_duration
    if size < 2 * width or prefix[-1, 0] < 2 * config.minimum_observations:
        return [[0, size] for _ in scales]
    with np.errstate(over="ignore"):
        scaled_noise = math.sqrt(config.boundary_penalty) * noise * math.sqrt(math.log(size))
        penalties = np.asarray(scales) * scaled_noise * scaled_noise
    if not np.isfinite(penalties).all():
        return [[0, size] for _ in scales]
    # Every additional piece costs at least one penalty, even with zero fit error.
    # The unsplit span is the first predecessor, so it also wins a tied cost.
    known = prefix[-1, 0]
    required_fraction = config.minimum_price_coverage
    covered = (
        known >= size * required_fraction if legacy_coverage else known / size >= required_fraction
    )
    active = np.ones(len(scales), dtype=np.bool_)
    if known >= config.minimum_observations and covered:
        unsplit = 0.0 if prefix[-1, 5] == 0 else float(line_residuals(prefix, 0, size))
        active = ~(unsplit <= penalties)
        if not active.any():
            return [[0, size] for _ in scales]
    # At most 512 interior candidates keep the dynamic program bounded on long exports.
    stride = max(2, math.ceil(size / 512))
    inside = np.arange((-start) % stride, size, stride)
    nodes = np.r_[0, inside[(inside >= width) & (inside <= size - width)], size]
    required_prices = _required_prices(size, config, legacy_coverage)
    parents = iter(
        _best_predecessors(prefix, nodes, width, stride, required_prices, penalties[active])
    )
    results = []
    refined: dict[tuple[int, ...], list[int]] = {}
    for needs_search in active:
        if not needs_search:
            results.append([0, size])
            continue
        previous = next(parents)
        i = len(nodes) - 1
        cuts = [size]
        while i:
            i = int(previous[i])
            cuts.append(int(nodes[i]))
        cuts.reverse()
        if len(cuts) > 2:
            coarse = tuple(cuts)
            if coarse in refined:
                cuts = refined[coarse].copy()
            else:
                _refine_cuts(prefix, cuts, width, stride, required_prices)
                refined[coarse] = cuts
        results.append(cuts)
    return results


def _refine_cuts(prefix: Floats, cuts: list[int], width: int, stride: int, required: Ints) -> None:
    """Refine left to right, reusing span costs at neighboring candidate positions."""
    coarse = np.asarray(cuts)
    offsets = np.arange(-stride, stride + 1)
    positions = np.clip(coarse[:, None] + offsets, 0, coarse[-1])
    if len(cuts) == 3:
        # Only one row of the previous-cut grid and one column of the next
        # grid are ever read. With one cut all the other pairs would be discarded.
        for i in range(1, len(cuts) - 1):
            left, right = cuts[i - 1], cuts[i + 1]
            options = positions[i]
            lengths = options - left
            remaining = right - options
            left_moments = prefix[options] - prefix[left]
            right_moments = prefix[right] - prefix[options]
            costs = line_residuals_from_moments(left_moments.T) + line_residuals_from_moments(
                right_moments.T
            )
            eligible = (
                (lengths >= width)
                & (remaining >= width)
                & (left_moments[:, 0] >= required[np.maximum(lengths, 0)])
                & (right_moments[:, 0] >= required[np.maximum(remaining, 0)])
            )
            costs[~eligible] = np.inf
            cuts[i] = int(options[costs.argmin()])
        return
    # Tabulate each adjacent pair once. The middle column is the coarse grid.
    # A preceding cut already moved, while the following cut is still on that grid.
    # Bound temporary moment arrays to a few thousand adjacent candidate pairs.
    batch_size = max(1, 4096 // len(offsets) ** 2)
    previous = stride
    for first in range(1, len(cuts) - 1, batch_size):
        stop = min(first + batch_size, len(cuts) - 1)
        starts = positions[first - 1 : stop, :, None]
        stops = positions[first : stop + 1, None, :]
        lengths = stops - starts
        spans = prefix[stops] - prefix[starts]
        costs = line_residuals_from_moments(np.moveaxis(spans, -1, 0))
        eligible = (lengths >= width) & (spans[:, :, :, 0] >= required[np.maximum(lengths, 0)])
        costs[~eligible] = np.inf
        for i in range(stop - first):
            previous = int((costs[i, previous] + costs[i + 1, :, stride]).argmin())
            cuts[first + i] = int(positions[first + i, previous])


def profile_partition(
    prefix: Floats,
    start: int,
    config: AnalysisConfig,
    noise: float,
    *,
    legacy_coverage: bool = False,
) -> list[int]:
    """Return the cuts at the profile's own boundary penalty for Segment MoE."""
    return _partitions(prefix, start, config, noise, (1.0,), legacy_coverage=legacy_coverage)[0]


def _measure(values: Floats) -> tuple[float, float, float, float]:
    """Estimate sustained slope with and without an abrupt shift in the price level."""
    x = np.flatnonzero(np.isfinite(values)).astype(np.float64)
    y = values[np.isfinite(values)]
    if len(y) < 2:
        return 0.0, 0.0, 0.0, 0.0
    x = (x - x.mean()) / (len(values) - 1)
    y = y - y.mean()
    slope, fit = line_fit(x, y)
    variation = float(y @ y)
    threshold = (1 - fit) * variation - 1e-14 * max(variation, 1e-18)
    if len(y) < 4 or threshold <= 0:
        return slope, fit, slope, fit
    # Quantiles cover gradual transitions. Large innovations supply exact candidates
    # for discrete price changes whose position falls between two quantiles.
    changes = np.abs(np.diff(y))
    largest = np.argpartition(changes, -min(4, len(changes)))[-4:] + 1
    cuts = np.unique(np.r_[np.linspace(2, len(y) - 2, min(17, len(y) - 3)).round(), largest])
    cuts = cuts[(cuts >= 2) & (cuts <= len(y) - 2)].astype(np.int64)
    sx = np.cumsum(x)[cuts - 1]
    sy = np.cumsum(y)[cuts - 1]
    inv = 1 / cuts + 1 / (len(y) - cuts)
    xx = np.maximum(x @ x - sx * sx * inv, 1e-24)
    yy = np.maximum(variation - sy * sy * inv, 0.0)
    xy = x @ y - sx * sy * inv
    explained = xy**2 / xx
    residual = np.maximum(0.0, yy - explained)
    best = int(residual.argmin())
    if residual[best] >= threshold:
        return slope, fit, slope, fit
    return (
        slope,
        fit,
        float(xy[best] / xx[best]),
        min(1.0, float(explained[best] / max(yy[best], 1e-24))),
    )


def _support(moves: Floats, fits: Floats) -> Floats:
    """Pool adjacent slopes while their sign agrees and their fits remain credible."""
    if not np.any(moves[1:] * moves[:-1] > 0):
        return moves + moves - moves

    def cumulative(movement: Floats, fit: Floats) -> Floats:
        sums = movement.copy()
        for i in range(1, len(sums)):
            if movement[i] * movement[i - 1] > 0:
                sums[i] += sums[i - 1] * min(fit[i], fit[i - 1])
        return sums

    return cumulative(moves, fits) + cumulative(moves[::-1], fits[::-1])[::-1] - moves


def features(
    rows: tuple[Observation, ...],
    config: AnalysisConfig,
    *,
    legacy_coverage: bool = False,
    legacy_prices: bool = False,
) -> Floats:
    """Describe each step from observed prices in its own instrument and available block."""
    output = np.zeros((len(rows), len(FEATURE_NAMES)))
    scale = math.log1p(config.minimum_relative_change)
    for start, values, prefix, noise in price_blocks(rows, config, legacy_prices=legacy_prices):
        measures = {}
        partitions = _partitions(
            prefix, start, config, noise, _SCALES, legacy_coverage=legacy_coverage
        )
        for level, cuts in enumerate(partitions):
            for a, b in pairwise(cuts):
                if (a, b) not in measures:
                    measures[a, b] = _measure(values[a:b])
            piece = np.array([measures[a, b] for a, b in pairwise(cuts)])
            support = _support(piece[:, 2], piece[:, 3])
            first = level * len(_MEASURES)
            for i, (a, b) in enumerate(pairwise(cuts)):
                movement, fit, adjusted, adjusted_fit = piece[i]
                previous = piece[i - 1, 2:] if i else (0.0, 0.0)
                following = piece[i + 1, 2:] if i + 1 < len(piece) else (0.0, 0.0)
                output[start + a : start + b, first : first + len(_MEASURES)] = (
                    scaled_movement(movement, scale),
                    fit,
                    scaled_movement(adjusted, scale),
                    adjusted_fit,
                    scaled_movement(support[i], scale),
                    math.log1p(b - a),
                    scaled_movement(previous[0], scale),
                    previous[1],
                    scaled_movement(following[0], scale),
                    following[1],
                )
    return output

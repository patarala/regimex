"""Multiscale piecewise-linear evidence for the adaptive direction forest."""

import math
from enum import Enum, auto
from itertools import pairwise

import numpy as np

from regimex.backends.price_layout import PriceTransform
from regimex.backends.price_segments import (
    Floats,
    Ints,
    line_fit,
    line_residuals,
    price_blocks,
    scaled_movement,
)
from regimex.contracts import Observation
from regimex.directions import AnalysisConfig
from regimex.interval_coverage import minimum_price_counts
from regimex.price_fits import line_residuals_in_place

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
FEATURE_VERSION = "adaptive-multiscale/1.4"
LEGACY_FEATURE_VERSION = "adaptive-multiscale/1.0"


# Bound the quadratic table on long blocks. On short blocks searching every
# position costs less than a coarse search followed by local refinement.
_EXACT_CUT_LIMIT = 192
_MAX_CUTS = 512


class PartitionPolicy(Enum):
    ROUNDED_COVERAGE = auto()
    ABSOLUTE_GRID = auto()
    BLOCK_GRID = auto()


def _candidate_grid(
    start: int, size: int, config: AnalysisConfig, policy: PartitionPolicy
) -> tuple[Ints, int]:
    width = config.min_duration
    if policy != PartitionPolicy.BLOCK_GRID:
        stride = max(2, math.ceil(size / _MAX_CUTS))
        inside = np.arange((-start) % stride, size, stride)
        return np.r_[0, inside[(inside >= width) & (inside <= size - width)], size], stride

    # No admissible piece can be shorter than its required observation count.
    # Always include the two extreme cuts. They coincide when only one split fits.
    first = max(width, config.minimum_observations)
    last = size - first
    if last - first < _EXACT_CUT_LIMIT:
        return np.r_[0, np.arange(first, last + 1), size], 1
    stride = max(2, math.ceil((last - first - 1) / (_MAX_CUTS - 2)))
    interior = np.arange((first // stride + 1) * stride, last, stride)
    return np.r_[0, first, interior, last, size], stride


def _required_prices(size: int, config: AnalysisConfig, legacy_coverage: bool) -> Ints:
    """Minimum observed prices for every possible span length."""
    lengths = np.arange(size + 1)
    threshold = config.minimum_price_coverage
    if legacy_coverage:
        counts = np.ceil(lengths * threshold).astype(np.int64)
    else:
        counts = np.empty_like(lengths, dtype=np.int64)
        counts[0] = 0
        counts[1:] = minimum_price_counts(lengths[1:], threshold)
    return np.maximum(counts, config.minimum_observations)


def _covered_grid(nodes: Ints, stride: int, counts: Floats, required: Ints) -> tuple[Ints, int]:
    """Keep the coarse grid close to cuts that can belong to a feasible partition."""
    # Each side of any cut is a union of covered spans. Its coverage is their
    # length-weighted mean, so a cut that fails either side can never be used.
    first, last = int(nodes[1]), int(nodes[-2])
    covered = (counts >= required) & (counts[-1] - counts >= required[::-1])
    eligible = np.flatnonzero(covered[first : last + 1]) + first
    if len(eligible) <= max(_EXACT_CUT_LIMIT, len(nodes) - 2):
        return np.r_[0, eligible, nodes[-1]], 1
    if len(eligible) == last - first + 1:
        return nodes, stride

    # Project each anchor onto its nearest admissible neighbor. In particular,
    # a narrow feasible region between anchors can still seed local refinement.
    anchors = nodes[1:-1]
    right = eligible.searchsorted(anchors)
    before = eligible[np.maximum(right - 1, 0)]
    after = eligible[np.minimum(right, len(eligible) - 1)]
    closest = np.where(anchors - before <= after - anchors, before, after)
    return np.r_[0, np.unique(closest), nodes[-1]], stride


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
        residual = line_residuals_in_place(*spans)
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
            costs[:, first:stop] = options[levels[:, None], columns[: stop - first], best]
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
    policy: PartitionPolicy = PartitionPolicy.BLOCK_GRID,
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
    legacy_coverage = policy == PartitionPolicy.ROUNDED_COVERAGE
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
    nodes, stride = _candidate_grid(start, size, config, policy)
    required_prices = _required_prices(size, config, legacy_coverage)
    if policy == PartitionPolicy.BLOCK_GRID and stride > 1 and known < size:
        nodes, stride = _covered_grid(nodes, stride, prefix[:, 0], required_prices)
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
        if stride > 1 and len(cuts) > 2:
            coarse = tuple(cuts)
            if coarse in refined:
                cuts = refined[coarse].copy()
            else:
                _refine_cuts(prefix, cuts, width, stride, required_prices, policy=policy)
                refined[coarse] = cuts
        results.append(cuts)
    return results


def _span_costs(
    prefix: Floats, starts: Ints | int, stops: Ints | int, width: int, required: Ints
) -> Floats:
    lengths = stops - starts
    moments = prefix[stops] - prefix[starts]
    costs = line_residuals_in_place(*np.moveaxis(moments, -1, 0))
    allowed = (lengths >= width) & (moments[..., 0] >= required[np.maximum(lengths, 0)])
    costs[~allowed] = np.inf
    return costs


def _refine_cuts(
    prefix: Floats,
    cuts: list[int],
    width: int,
    stride: int,
    required: Ints,
    *,
    policy: PartitionPolicy = PartitionPolicy.BLOCK_GRID,
) -> None:
    """Search within one stride of each coarse cut, keeping both outer endpoints fixed."""
    offsets = np.arange(-stride, stride + 1)
    positions = np.clip(np.asarray(cuts)[:, None] + offsets, 0, cuts[-1])
    if len(cuts) == 3:
        candidates = positions[1]
        left = _span_costs(prefix, 0, candidates, width, required)
        right = _span_costs(prefix, candidates, cuts[-1], width, required)
        cuts[1] = int(candidates[(left + right).argmin()])
        return

    # Limit temporary moment arrays to a few thousand adjacent candidate pairs.
    batch_size = max(1, 4096 // len(offsets) ** 2)
    if policy != PartitionPolicy.BLOCK_GRID:
        # Earlier models picked each cut before moving the following one.
        previous = stride
        for first in range(1, len(cuts) - 1, batch_size):
            stop = min(first + batch_size, len(cuts) - 1)
            starts = positions[first - 1 : stop, :, None]
            stops = positions[first : stop + 1, None, :]
            costs = _span_costs(prefix, starts, stops, width, required)
            for i in range(stop - first):
                previous = int((costs[i, previous] + costs[i + 1, :, stride]).argmin())
                cuts[first + i] = int(positions[first + i, previous])
        return

    # Adjacent minimum-duration spans may need to move together. Keep the
    # cheapest path to each offset, then trace back from the fixed final step.
    parents = np.empty_like(positions)
    best = np.full(len(offsets), np.inf)
    best[stride] = 0.0
    for first in range(1, len(cuts), batch_size):
        stop = min(first + batch_size, len(cuts))
        starts = positions[first - 1 : stop - 1, None, :]
        stops = positions[first:stop, :, None]
        costs = _span_costs(prefix, starts, stops, width, required)
        for i, options in enumerate(costs, first):
            options += best
            parents[i] = options.argmin(axis=1)
            best = options.min(axis=1)

    index = stride
    for i in range(len(cuts) - 1, 1, -1):
        index = int(parents[i, index])
        cuts[i - 1] = int(positions[i - 1, index])


def profile_partition(
    prefix: Floats,
    start: int,
    config: AnalysisConfig,
    noise: float,
    *,
    policy: PartitionPolicy = PartitionPolicy.BLOCK_GRID,
) -> list[int]:
    """Return the cuts at the profile's own boundary penalty for Segment MoE."""
    return _partitions(prefix, start, config, noise, (1.0,), policy=policy)[0]


def _shift_candidates(prices: Floats) -> Ints:
    """Keep two prices on each side and include the largest price changes."""
    first, last = 2, len(prices) - 2
    divisions = 16
    if last - first <= divisions:
        return np.arange(first, last + 1)

    # Sixteenths of an integer span are exact in float64 on the instrument grid.
    # Rounding to even preserves the fitted forest's quantiles and sorted tie order.
    width = (last - first) / divisions
    cuts = {round(first + step * width) for step in range(divisions + 1)}
    changes = np.abs(np.diff(prices))
    for index in np.argpartition(changes, -4)[-4:]:
        cut = int(index) + 1
        if first <= cut <= last:
            cuts.add(cut)
    return np.asarray(sorted(cuts), dtype=np.int64)


def _measure(values: Floats) -> tuple[float, float, float, float]:
    """Estimate sustained slope with and without an abrupt shift in the price level."""
    steps = np.flatnonzero(np.isfinite(values))
    y = values[steps]
    if len(y) < 2:
        return 0.0, 0.0, 0.0, 0.0
    x = steps.astype(np.float64)
    x = (x - x.mean()) / (len(values) - 1)
    y = y - y.mean()
    slope, fit = line_fit(x, y)
    variation = float(y @ y)
    threshold = (1 - fit) * variation - 1e-14 * max(variation, 1e-18)
    if len(y) < 4 or threshold <= 0:
        return slope, fit, slope, fit
    cuts = _shift_candidates(y)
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
    policy: PartitionPolicy = PartitionPolicy.BLOCK_GRID,
    price_transform: PriceTransform = PriceTransform.STABLE_RATIOS,
    require_prints: bool = True,
) -> Floats:
    """Describe each step from observed prices in its own instrument and available block."""
    output = np.zeros((len(rows), len(FEATURE_NAMES)))
    scale = math.log1p(config.minimum_relative_change)
    blocks = price_blocks(
        rows, config, price_transform=price_transform, require_prints=require_prints
    )
    for start, values, prefix, noise in blocks:
        measures = {}
        partitions = _partitions(prefix, start, config, noise, _SCALES, policy=policy)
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

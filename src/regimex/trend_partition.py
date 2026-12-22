"""Minimum-error partition of a measured price path, before direction assignment."""

import math
from dataclasses import dataclass
from sys import float_info

import numpy as np
from numpy.typing import NDArray

from regimex.directions import AnalysisConfig
from regimex.interval_coverage import coverage_balance, permanent_coverage
from regimex.price_fits import line_residuals_in_place

type Floats = NDArray[np.float64]
type Indexes = NDArray[np.int64]
type Partition = list[tuple[int, int]]

# Limit each float64 moment matrix to 64 KiB.
_BATCH_ELEMENTS = 8192
# Screen a window once its unfiltered scores need two full batches.
# Its suffix contains at most 31 steps (see AnnotationPruning.lean).
_SCREEN_WINDOW = 32
_SCREEN_STARTS = 2 * _BATCH_ELEMENTS // _SCREEN_WINDOW
_ROUNDING_GUARD = 2048 * float_info.epsilon


def _split_penalty(weight: float, size: int, noise: float) -> float:
    log_size = math.log(size)
    try:
        penalty = weight * log_size * noise**2
    except OverflowError:
        penalty = math.inf
    if 0 < penalty < math.inf:
        return penalty
    # A small weight can offset a noise variance too large to represent on its
    # own. Combine the exponents before rounding the product to float64.
    coefficient, exponent = math.frexp(weight)
    scale, shift = math.frexp(noise)
    try:
        return math.ldexp(coefficient * log_size * scale * scale, exponent + 2 * shift)
    except OverflowError:
        return math.inf


def _moment_scale(centered: Floats) -> float:
    """Bound the size of the moments used to compare nested line fits."""
    # Prefix subtraction can lose precision for short spans far from the origin.
    # The moment and cost bounds for this comparison are in AnnotationPruning.lean.
    size = len(centered)
    if size > 4096:
        return math.inf
    scale = max(float(np.abs(centered).max()), float_info.epsilon)
    return size**3 * scale**2


@dataclass(frozen=True, slots=True)
class _Grid:
    steps: Indexes
    measured: NDArray[np.bool_]
    centered: Floats
    width: int
    # Exclusive upper bound on the start of a piece ending at each step.
    limits: Indexes
    penalty: float
    prefix: list[Floats]
    balance: Indexes | None

    def errors(self, starts: slice | Indexes, stops: Indexes | tuple[slice, None]) -> Floats:
        """Return the residual sum of squares for each requested line."""
        sums = (array[stops] - array[starts] for array in self.prefix)
        errors = line_residuals_in_place(*sums)
        if self.balance is not None:
            np.copyto(errors, np.inf, where=self.balance[stops] < self.balance[starts])
        return errors

    def suffix_errors(self, stops: Indexes) -> Floats:
        """Fit each extension of the first endpoint in local step coordinates."""
        span = slice(stops[0], stops[-1])
        known, y = self.measured[span], self.centered[span]
        x = np.arange(len(y), dtype=np.float64) * known
        moments = (known, x, y, x * x, x * y, y * y)
        return line_residuals_in_place(*(a.cumsum(dtype=np.float64) for a in moments))


@dataclass(frozen=True, slots=True)
class _Search:
    whole: float
    splits: Indexes
    prefix_cost: Floats
    suffix_error: Floats
    begin: int
    end: int
    intermediate_limit: int


def _search_window(grid: _Grid) -> Partition | _Search:
    """Compare zero and one split, then bound any search for additional splits."""
    steps, limits, penalty = grid.steps, grid.limits, grid.penalty
    size = len(steps) - 1
    zero, last = steps[:1], steps[-1:]
    # Preserve the order of the rounded additions used by the full recurrence.
    whole = float((-penalty + grid.errors(zero, last)[0]) + penalty)
    if whole <= penalty:
        return [(0, size)]
    splits = steps[grid.width : limits[-1]]
    splits = splits[limits[splits] > 0]
    if not len(splits):
        return [(0, size)]
    direct = (-penalty + grid.errors(zero, splits)) + penalty
    suffix = grid.errors(splits, last)
    options = (direct + suffix) + penalty
    best = int(options.argmin())
    if min(whole, options[best]) >= penalty + penalty:
        # Splitting a prefix costs at least one penalty. A direct fit wins
        # a tie at start zero. Only ends with room for a prior cut need work.
        pending = splits[(direct > penalty) & (limits[splits] > splits[0])]
        # A suffix costing at most one penalty never needs a further cut.
        # All final cuts must still participate in the last comparison.
        expensive = splits[suffix > penalty]
        if len(pending) and len(expensive):
            return _Search(
                whole,
                splits,
                direct,
                suffix,
                int(pending[0]),
                int(pending[-1]) + 1,
                int(expensive[-1]) + 1,
            )
    if whole <= options[best]:
        return [(0, size)]
    cut = int(splits[best])
    return [(0, cut), (cut, size)]


def _distinct(stops: Indexes, known: NDArray[np.bool_], cost: Floats) -> Indexes:
    distinct: Indexes = stops[known[stops - 1] | (cost[stops] != cost[stops - 1])]
    return distinct


@dataclass(slots=True)
class _Path:
    grid: _Grid
    limits: Indexes
    cost: Floats
    previous: Indexes

    def score(self, candidates: slice | Indexes, stops: Indexes) -> Floats:
        """Score consecutive endpoints and return all scores at the first one."""
        starts = self.grid.steps[candidates] if isinstance(candidates, slice) else candidates
        rows = slice(stops[0], stops[-1] + 1)
        options = self.grid.errors(candidates, (rows, None))
        options += self.cost[candidates]
        options += self.grid.penalty
        # Duration and execution count only increase with the endpoint.
        # Coverage can fall, so grid.errors checks it for every pair.
        limits = self.limits[rows, None]
        if starts[-1] >= limits[0, 0]:
            tail = starts.searchsorted(limits[0, 0])
            np.copyto(options[:, tail:], np.inf, where=starts[tail:] >= limits)
        best = options.argmin(axis=1)
        self.cost[rows] = options[self.grid.steps[: len(stops)], best]
        self.previous[rows] = starts[best]
        first: Floats = options[0]
        return first

    def score_window(self, starts: Indexes, stops: Indexes) -> Floats:
        """Discard a start for this window only if it loses at every later endpoint."""
        grid = self.grid
        first, rest = stops[0], stops[1:]
        limit = self.limits[first]
        region = slice(starts[0], limit)
        scores = grid.errors(region, stops[:1])
        scores += self.cost[region]
        scores += grid.penalty
        best = int(scores.argmin())
        winner = starts[best]
        self.cost[first], self.previous[first] = scores[best], winner

        # Without a coverage mask the first winner can extend to every endpoint.
        # A longer fit costs at least the two separate fits on the prefix and
        # suffix. Subtract the common suffix bound from each feasible upper bound.
        upper = grid.errors(slice(winner, winner + 1), rest)
        upper += self.cost[winner]
        upper += grid.penalty
        ceiling = (upper - grid.suffix_errors(stops)).max()
        counts = grid.prefix[0]
        # Every extension has at least as many observations as the first fit.
        # Only the prefix through this window contributes to its roundoff bound.
        samples = counts[first] - counts[region]
        scale = _moment_scale(grid.centered[: stops[-1]])
        slack = _ROUNDING_GUARD * (scale / samples + grid.penalty)
        # A start that becomes eligible inside the window has no initial score.
        keep = np.ones(len(starts), dtype=bool)
        keep[: len(scores)] = scores <= ceiling + slack
        keep[best] = True
        selected = starts[keep]
        if len(selected) == 1:
            self.cost[rest], self.previous[rest] = upper, winner
            return scores
        batch = max(1, _BATCH_ELEMENTS // len(selected))
        for offset in range(1, len(stops), batch):
            self.score(selected, stops[offset : offset + batch])
        return scores


def _optimal_path(grid: _Grid, search: _Search, minimum_count: int) -> Partition:
    """Solve only the remaining prefixes and reuse the scored suffixes."""
    steps, known, balance = grid.steps, grid.measured, grid.balance
    size, width, penalty = len(known), grid.width, grid.penalty
    limits = np.minimum(grid.limits, search.intermediate_limit)
    cost = np.full(size + 1, np.inf)
    cost[0] = -penalty
    cost[search.splits] = search.prefix_cost
    previous = np.zeros(size + 1, dtype=np.int64)
    path = _Path(grid, limits, cost, previous)
    slack = _ROUNDING_GUARD * (_moment_scale(grid.centered) / minimum_count + penalty)
    first = search.begin
    # With a known carried price, neighboring starts can have identical fit
    # moments. Keep the earliest such start when their prefix costs also match:
    # it qualifies for every duration and wins ties in the original recurrence.
    sparse_starts = balance is None and 2 * grid.prefix[0][-1] <= size
    retained = np.empty(size + 1, dtype=np.int64) if sparse_starts else None
    earliest = next_earliest = 0
    retained_count = 1
    if retained is not None:
        retained[0] = 0
        seeded = steps[search.splits[0] : first]
        distinct = _distinct(seeded, known, cost)
        retained[1 : 1 + len(distinct)] = distinct
        retained_count += len(distinct)
    prune_after = first
    if balance is not None:
        covered_after = permanent_coverage(balance)
    can_screen = balance is None and retained is None and width >= _SCREEN_WINDOW
    while first < search.end:
        if first >= prune_after:
            earliest = next_earliest
        if retained is None:
            max_starts = limits[min(search.end - 1, first + width - 1)] - earliest
        else:
            offset = int(retained[:retained_count].searchsorted(earliest))
            max_starts = retained_count - offset
        # Endpoints within one minimum duration cannot depend on one another.
        screen = (
            can_screen and limits[first] - earliest >= _SCREEN_STARTS and search.end > first + 1
        )
        batch_size = min(
            search.end - first,
            width,
            _SCREEN_WINDOW if screen else max(1, _BATCH_ELEMENTS // max_starts),
        )
        stops = steps[first : first + batch_size]
        limit = limits[stops[-1]]
        candidates: slice | Indexes = slice(earliest, limit)
        starts = steps[candidates]
        if retained is not None:
            earlier = retained[offset:retained_count]
            candidates = starts = earlier[: earlier.searchsorted(limit)]
        first_scores = path.score_window(starts, stops) if screen else path.score(candidates, stops)
        if first >= prune_after:
            # A single line through a longer span cannot beat separate fits on
            # either side of first. Once first itself is a legal cut, any start
            # already behind by more than one extra penalty can never win again.
            # Drop only a contiguous prefix so dense moments remain cheap slices.
            keep = first_scores <= (cost[first] + penalty) + slack
            after = int(limits.searchsorted(first, side="right"))
            if balance is not None:
                # A masked cost proves nothing about a longer span. Retain
                # such starts and defer pruning until the replacement cut
                # satisfies coverage at every remaining endpoint.
                keep |= balance[starts] > balance[first]
                after = max(after, int(covered_after[first]))
            if after <= size:
                next_earliest = int(starts[keep.argmax()])
                prune_after = after
        if retained is not None:
            distinct = _distinct(stops, known, cost)
            retained[retained_count : retained_count + len(distinct)] = distinct
            retained_count += len(distinct)
        first += len(stops)
    options = cost[search.splits] + search.suffix_error + penalty
    best_end = int(np.argmin(options))
    if search.whole <= options[best_end]:
        return [(0, size)]
    previous[-1] = search.splits[best_end]
    if not np.isfinite(options[best_end]):
        raise ValueError(
            "eligible observations cannot be partitioned with the configured constraints"
        )
    result = []
    stop = size
    while stop:
        start = int(previous[stop])
        result.append((start, stop))
        stop = start
    result.reverse()
    return result


def partition_trend(
    values: Floats,
    config: AnalysisConfig,
    *,
    price_coverage: NDArray[np.bool_] | None = None,
) -> Partition:
    """Choose piece boundaries by minimizing line-fit error plus a penalty per split."""
    size = len(values)
    if size < 2 * config.min_duration:
        return [(0, size)]
    known = np.isfinite(values)
    observed = values[known]
    covered = known if price_coverage is None else price_coverage
    covered_count = int(np.count_nonzero(covered))
    if (
        len(observed) < config.minimum_observations
        or covered_count / size < config.minimum_price_coverage
    ):
        raise ValueError(
            "eligible observations cannot be partitioned with the configured constraints"
        )
    # Two pieces need disjoint execution evidence. A flat path already attains
    # zero error with one piece, which wins any tie with a split path.
    if len(observed) < 2 * config.minimum_observations or np.all(observed == observed[0]):
        return [(0, size)]
    x = np.arange(size, dtype=np.float64)
    y = np.where(known, values - observed[0], 0.0)
    prefix = [
        np.concatenate((np.zeros(1), np.cumsum(array)))
        for array in (known, x * known, y, x * x * known, x * y, y * y)
    ]
    returns = np.diff(values)
    returns = returns[np.isfinite(returns)]
    scale = config.noise_floor
    if len(returns):
        scale = max(scale, 1.4826 * float(np.median(np.abs(returns - np.median(returns)))))
    penalty = _split_penalty(config.boundary_penalty, size, scale)
    if math.isinf(penalty):
        return [(0, size)]
    steps = np.arange(size + 1)
    width = max(config.min_duration, config.minimum_observations)
    # For dense execution evidence the count difference is exactly the length.
    if len(observed) == size:
        limits = steps - width + 1
    else:
        limits = np.minimum(
            steps - width + 1,
            prefix[0].searchsorted(prefix[0] - config.minimum_observations, side="right"),
        )
    balance = None
    if covered_count < size:
        counts = np.r_[0, np.cumsum(covered, dtype=np.int64)]
        candidate = coverage_balance(counts, config.minimum_price_coverage)
        # A few missing closes need no mask if every start that meets duration
        # and execution count already qualifies for price coverage.
        reachable = limits > 0
        if np.any(np.maximum.accumulate(candidate)[limits[reachable] - 1] > candidate[reachable]):
            balance = candidate

    grid = _Grid(steps, known, y, width, limits, penalty, prefix, balance)
    search = _search_window(grid)
    if isinstance(search, list):
        return search
    minimum_count = max(config.minimum_observations, width - (size - len(observed)))
    return _optimal_path(grid, search, minimum_count)

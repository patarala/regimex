"""Choose directions inside one observed block on the original step grid.

Both decoders share the exclusion tests. Saved profiles through 2.2 require
the original binary64 operations and tie order. Profile 2.3 adds the rounded
losses exactly and breaks ties by minimizing switches.
"""

import math
from itertools import accumulate, pairwise, permutations
from sys import float_info

import numpy as np
from numpy.typing import NDArray

from regimex.directions import DIRECTION_NAMES, EXACT_DECODER_VERSION, AnalysisConfig, Direction

# Keep a batch's candidate scores under 512 KiB unless one endpoint alone needs more.
_DECODER_COST_BUFFER_ELEMENTS = 65_536
_MIN_DECODER_PROBABILITY = 1e-12
# A block of at most 4,096 losses below 28 fits in 53 bits at this scale.
_SCREEN_UNIT = 2.0**-32

type _Path = list[tuple[int, int, Direction]]
type _Counts = NDArray[np.int64]
type _Losses = NDArray[np.float64]


def coverage_balance(known: _Counts, threshold: float) -> _Counts:
    """Coverage from s to t qualifies exactly when balance[t] >= balance[s]."""
    # Use the smallest attainable fraction accepted by the float comparison.
    # For instance 4/5 qualifies at 0.8 despite its binary representation.
    steps = np.arange(len(known), dtype=np.int64)
    lengths = steps[1:]
    needed = (threshold * lengths).astype(np.int64)
    needed += needed / lengths < threshold
    tightest = int(np.argmin(needed / lengths))
    return known * int(lengths[tightest]) - steps * int(needed[tightest])


def _integer_costs(losses: _Losses, penalty: float) -> tuple[list[list[int]], int]:
    """Give every rounded log loss and the switch penalty a common power-of-two unit."""
    # Binary64 has 53 significant bits. After clipping probabilities, positive
    # losses range from -log(nextafter(1, 0)) to -log(1e-12). Thus scaling
    # their significands to integers cannot overflow. A subnormal penalty
    # may need more bits, so apply any further shift to Python integers.
    _, exponents = np.frexp(losses)
    # Leave enough low bits for the switch count. Every interval consumes
    # at least one step, so even one extra pending switch cannot carry into
    # the exact loss. Subtracting a prefix keeps the low bits unchanged.
    switch_bits = len(losses).bit_length()
    loss_bits = 53 - int(exponents.min(initial=0))
    numerator, denominator = penalty.as_integer_ratio()
    penalty_bits = denominator.bit_length() - 1
    extra = max(0, penalty_bits - loss_bits)
    bits = loss_bits + switch_bits
    columns = np.ldexp(losses.T, bits).tolist()
    prefix = [list(accumulate(map(int, column), initial=0)) for column in columns]
    if extra:
        prefix = [[value << extra for value in column] for column in prefix]
    return prefix, numerator << (bits + extra - penalty_bits)


# For a fixed class, compare the cost offset (including the switch count)
# and then the start step. Adding the end's prefix is common to all starts.
type _Start = tuple[int, int]
_UNSPLIT: _Start = (0, 0)
_LABELS = range(len(DIRECTION_NAMES))
_OTHER_LABELS = _LABELS[1:]


class _PrefixMinima:
    """Fenwick tree of best starts per class, indexed by coverage balance."""

    def __init__(self, ranks: int) -> None:
        self._nodes = [[_UNSPLIT] * len(_LABELS) for _ in range(ranks + 1)]

    def add(self, rank: int, starts: list[_Start]) -> None:
        while rank < len(self._nodes):
            node = self._nodes[rank]
            changed = False
            for label in _LABELS:
                if starts[label] < node[label]:
                    node[label] = starts[label]
                    changed = True
            # Every ancestor already covers this node's entire range.
            if not changed:
                break
            rank += rank & -rank

    def through(self, rank: int) -> list[_Start]:
        best = self._nodes[rank]
        rank -= rank & -rank
        if not rank:
            return best
        best = best.copy()
        while rank:
            node = self._nodes[rank]
            for label in _LABELS:
                if node[label] < best[label]:
                    best[label] = node[label]
            rank -= rank & -rank
        return best


def _cuts(
    size: int, known: _Counts | None, minimum: int, config: AnalysisConfig, possible: _Counts | None
) -> tuple[list[int], list[int], list[int]]:
    """Return possible endpoints, prefix counts and one-based coverage ranks."""
    if possible is None:
        possible = np.arange(minimum, size - minimum + 1, dtype=np.int64)
    if known is None:
        return [*possible.tolist(), size], list(range(size + 1)), [1] * (size + 1)
    balance = coverage_balance(known, config.minimum_price_coverage)
    # Both sides of a boundary must be covered, since unions of covered spans
    # are covered. In particular every retained prefix admits the unsplit path.
    allowed = (
        (known >= config.minimum_observations)
        & (known[-1] - known >= config.minimum_observations)
        & (balance >= 0)
        & (balance <= balance[-1])
    )
    steps = possible[allowed[possible]]
    # A short gap need not constrain any legal interval. If every end covers
    # every start old enough to qualify, a single minimum per class suffices.
    if np.all(np.maximum.accumulate(balance)[:-minimum] <= balance[minimum:]):
        return [*steps.tolist(), size], known.tolist(), [1] * (size + 1)
    ranks = np.unique(balance, return_inverse=True)[1] + 1
    return [*steps.tolist(), size], known.tolist(), ranks.tolist()


def minimum_cost_path(
    losses: _Losses,
    known: _Counts | None,
    minimum: int,
    config: AnalysisConfig,
    possible: _Counts | None = None,
) -> _Path:
    """Minimize loss, then the number of switches, retaining the original time grid."""
    size = len(losses)
    ends, prices, ranks = _cuts(size, known, minimum, config, possible)
    if len(ends) == 1:
        # Rounding down costs less than one unit per step. Only a clear
        # winner can bypass exact addition, including the class tie rule.
        totals = np.floor(losses / _SCREEN_UNIT).sum(axis=0).tolist()
        winner = min(_LABELS, key=totals.__getitem__)
        if all(i == winner or total >= totals[winner] + size for i, total in enumerate(totals)):
            return [(0, size, Direction(DIRECTION_NAMES[winner]))]
    prefix, penalty = _integer_costs(losses, config.decoder_switch_penalty)
    switch_cost = penalty + 1
    rank_count = max(ranks)
    frontier = _PrefixMinima(rank_count) if rank_count > 1 else None
    best = [_UNSPLIT] * len(_LABELS)
    first = 0
    best_path = [(0, 0)] * (size + 1)
    next_cost = [0] * (size + 1)
    for stop in ends:
        # Duration and minimum count are monotone in stop. Coverage is not,
        # hence the prefix minimum over balances instead of a single best start.
        latest = stop - minimum
        price_limit = prices[stop] - config.minimum_observations
        while (step := ends[first]) <= latest and prices[step] <= price_limit:
            cost = next_cost[step]
            if frontier is None:
                # With a single rank, an eligible start stays eligible.
                # On ties, retain the earlier start already in the list.
                for label in _LABELS:
                    offset = cost - prefix[label][step]
                    if offset < best[label][0]:
                        best[label] = (offset, step)
            else:
                frontier.add(ranks[step], [(cost - column[step], step) for column in prefix])
            first += 1

        if frontier is not None:
            best = frontier.through(ranks[stop])
        winner = 0
        score = prefix[0][stop] + best[0][0]
        for label in _OTHER_LABELS:
            candidate = prefix[label][stop] + best[label][0]
            if candidate < score:
                score, winner = candidate, label
        best_path[stop] = (best[winner][1], winner)
        # One parent suffices. For another class the cheapest prefix is legal.
        # For the same class extending its existing run always beats paying
        # an extra switch, even at zero penalty, and preserves coverage.
        next_cost[stop] = score + switch_cost

    result = []
    stop = size
    while stop:
        step, label = best_path[stop]
        result.append((step, stop, Direction(DIRECTION_NAMES[label])))
        stop = step
    result.reverse()
    return result


def _always_eligible_after(
    known: NDArray[np.int64], minimum: int, config: AnalysisConfig
) -> NDArray[np.int64]:
    """For each start, find an end after which all longer intervals meet the constraints."""
    steps = np.arange(len(known), dtype=np.int64)
    if known[-1] == steps[-1]:
        return steps + max(minimum, config.minimum_observations)
    if config.minimum_price_coverage == 1:
        # A start before the last missing quote can never qualify at every
        # later end. After that gap the prefix count grows once per step.
        after_gap = int(np.flatnonzero(known[1:] == known[:-1])[-1]) + 1
        enough = np.minimum(steps + config.minimum_observations, len(known))
        enough[:after_gap] = len(known)
        return np.maximum(steps + minimum, enough)
    enough_prices = np.searchsorted(known, known + config.minimum_observations)
    balance = coverage_balance(known, config.minimum_price_coverage)
    suffix_minimum = np.minimum.accumulate(balance[::-1])[::-1]
    enough_coverage = np.searchsorted(suffix_minimum, balance)
    return np.maximum(np.maximum(steps + minimum, enough_prices), enough_coverage)


def _competitive_starts(
    candidates: NDArray[np.int64],
    previous_cost: NDArray[np.float64],
    cumulative: NDArray[np.float64],
    eligible_after: NDArray[np.int64],
    stop: int,
    penalty: float,
    roundoff: float,
) -> NDArray[np.int64]:
    # For a fixed class and end, all starts add the same end cost and switch penalty.
    # The unsplit prefix is eligible whenever a partition of it is eligible.
    # A split already eligible at every future end is also a permanent competitor.
    offsets = previous_cost.take(candidates, axis=1) - cumulative.take(candidates, axis=1)
    permanent = eligible_after[candidates] <= stop
    best = offsets.min(axis=1, where=permanent[None, :], initial=-penalty)
    keep = (offsets <= best[:, None] + roundoff).any(axis=0)
    return candidates[keep]


def _pointwise_path_is_optimal(
    losses: NDArray[np.float64],
    known: NDArray[np.int64] | None,
    boundaries: NDArray[np.int64],
    config: AnalysisConfig,
    tolerance: float,
) -> bool:
    lengths = np.diff(boundaries)
    if np.any(lengths < max(config.min_duration, config.minimum_observations)):
        return False
    if known is not None:
        counts = np.diff(known[boundaries])
        if np.any(counts < config.minimum_observations) or np.any(
            counts / lengths < config.minimum_price_coverage
        ):
            return False
    ordered = np.sort(losses, axis=1)
    margins = ordered[:, 1] - ordered[:, 0]
    if margins.min() <= tolerance:
        return False
    # A path that visits the winning label in every run must switch at least
    # as often. Missing a run can save at most its two neighboring switches,
    # but sacrifices at least the sum of its pointwise margins.
    smallest_run_gap = float(np.add.reduceat(margins, boundaries[:-1]).min())
    return (smallest_run_gap - tolerance) / 2 > config.decoder_switch_penalty


def _possible_switches(
    losses: NDArray[np.float64],
    known: NDArray[np.int64],
    changes: NDArray[np.int64],
    config: AnalysisConfig,
    minimum: int,
    tolerance: float,
) -> NDArray[np.int64]:
    """Keep every boundary that can beat a feasible path, including numerical ties."""
    size = len(losses)
    penalty = config.decoder_switch_penalty
    if config.decoder_version == EXACT_DECODER_VERSION:
        # Keep the cheap screen independent of summation order. On at most
        # 4096 rows with losses < 28, the sums below are exact multiples of
        # 2^-32 in binary64. Rounding down one loss and at most one switch per
        # step costs less than 2 * size units, even for an optimal path.
        if penalty >= math.ceil(-math.log(_MIN_DECODER_PROBABILITY)) * size:
            return np.empty(0, dtype=np.int64)
        unit = _SCREEN_UNIT
        losses = np.floor(losses / unit) * unit
        penalty = math.floor(penalty / unit) * unit
        tolerance = 2 * size * unit
    width = max(minimum, config.minimum_observations)
    # Subtract the unconstrained best loss at each step. The remaining loss and
    # switch penalties are nonnegative, so any feasible path gives an upper bound.
    regret = np.vstack(
        (
            np.zeros((1, losses.shape[1])),
            np.cumsum(losses - losses.min(axis=1, keepdims=True), axis=0),
        )
    )
    bound = regret[-1].min()
    if (bound - penalty) + tolerance < 0:
        return np.empty(0, dtype=np.int64)
    cuts = [0]
    for boundary in changes:
        if boundary - cuts[-1] >= width and size - boundary >= width:
            cuts.append(int(boundary))
    cuts.append(size)
    if len(cuts) > 2:
        counts = np.diff(known[cuts])
        if np.all(
            (counts >= config.minimum_observations)
            & (counts / np.diff(cuts) >= config.minimum_price_coverage)
        ):
            costs = np.diff(regret[cuts], axis=0)
            labels = costs.argmin(axis=1)
            switches = np.count_nonzero(labels[1:] != labels[:-1])
            if not switches or penalty <= bound / switches:
                bound = min(bound, costs.min(axis=1).sum() + penalty * switches)

    # A switch has two different classes on its flanks for at least width steps.
    # Even granting perfect predictions elsewhere, those costs and one switch
    # must fit within the bound. Check this necessary condition for all positions.
    positions = np.arange(width, size - width + 1, dtype=np.int64)
    left = regret[positions] - regret[positions - width]
    right = regret[positions + width] - regret[positions]
    best = np.full(len(positions), np.inf)
    for previous_label, next_label in permutations(range(losses.shape[1]), 2):
        np.minimum(best, left[:, previous_label] + right[:, next_label], out=best)
    cutoff = (bound - penalty) + tolerance
    keep: NDArray[np.bool_] = best <= cutoff
    if len(cuts) > 3 and penalty > 0:
        # A window straddling a change pays either its cheapest constant-class
        # regret or at least one switch. Charge only whole, disjoint windows
        # outside both mandatory flanks; switches on their edges cost nothing here.
        changes_in_path = np.asarray(cuts[1:-1])
        edges = np.r_[0, (changes_in_path[:-1] + changes_in_path[1:]) // 2, size]
        cheapest = np.diff(regret[edges], axis=0).min(axis=1)
        fees = np.r_[0.0, np.minimum(cheapest, penalty).cumsum()]
        before = edges.searchsorted(positions - width, side="right") - 1
        after = edges.searchsorted(positions + width)
        best += fees[before] + (fees[-1] - fees[after])
        # Profile 2.2 subtracts rounded prefixes and makes at most size further
        # additions. A second allowance is conservative for either profile.
        keep &= best <= cutoff + tolerance
    return positions[keep]


def decode_block(
    probabilities: NDArray[np.float64],
    known: NDArray[np.int64] | None,
    config: AnalysisConfig,
) -> _Path:
    """Decode validated scores with optional cumulative price counts."""
    size = len(probabilities)
    label_count = len(DIRECTION_NAMES)
    # Each step supplies at most one observation. This stronger spacing also
    # makes more endpoints independent when the count exceeds the duration.
    minimum = max(min(size, config.min_duration), config.minimum_observations)
    price_count = size if known is None else int(known[-1])
    if (
        price_count < config.minimum_observations
        or price_count / size < config.minimum_price_coverage
    ):
        raise ValueError("scores cannot be decoded with the observation constraints")
    # A path has at most size segments. Cover the rounding error of the original
    # prefix sums, path additions, and regret bounds before excluding any switch.
    maximum_cost = max(-math.log(_MIN_DECODER_PROBABILITY) * size, config.decoder_switch_penalty)
    tolerance = 64 * float_info.epsilon * size * maximum_cost
    exact = config.decoder_version == EXACT_DECODER_VERSION
    winners = probabilities.argmax(axis=1)
    changes = np.flatnonzero(winners[:-1] != winners[1:]) + 1
    unsplit = not len(changes) and config.decoder_switch_penalty > tolerance
    if not exact and not len(changes):
        winner = int(winners[0])
        first = probabilities[0]
        if unsplit:
            # A probability margin lower-bounds the log-loss margin. If an earlier
            # class could tie in the cumulative sums, use their original arithmetic.
            if winner == 0 or first[winner] - first[:winner].max() > tolerance:
                return [(0, size, Direction(DIRECTION_NAMES[winner]))]
        else:
            # With a tiny or zero switch penalty, require a strict margin at
            # every step. Clipping a tiny alternative still costs at least this gap.
            rival = max(probabilities[:, i].max() for i in range(label_count) if i != winner)
            if probabilities[:, winner].min() - max(rival, _MIN_DECODER_PROBABILITY) > tolerance:
                return [(0, size, Direction(DIRECTION_NAMES[winner]))]
    losses = -np.log(np.maximum(probabilities, _MIN_DECODER_PROBABILITY))
    if exact:
        # A class minimizing every step needs no switches, even when the first
        # argmax changes between rows that tie on different subsets of classes.
        common = np.flatnonzero((losses == losses.min(axis=1, keepdims=True)).all(axis=0))
        if len(common):
            return [(0, size, Direction(DIRECTION_NAMES[common[0]]))]
    can_split = size >= 2 * minimum and price_count >= 2 * config.minimum_observations
    if can_split and len(changes):
        boundaries = np.r_[0, changes, size]
        if _pointwise_path_is_optimal(losses, known, boundaries, config, tolerance):
            return [
                (int(start), int(stop), Direction(DIRECTION_NAMES[winners[start]]))
                for start, stop in pairwise(boundaries)
            ]
    counts = known if known is not None else np.arange(size + 1, dtype=np.int64)
    possible = (
        _possible_switches(losses, counts, changes, config, minimum, tolerance)
        if can_split and not unsplit
        else np.empty(0, dtype=np.int64)
    )
    if exact:
        return minimum_cost_path(losses, known, minimum, config, possible)
    return _original_path(losses, counts, known is None, config, minimum, possible)


def _original_path(
    losses: _Losses,
    known: _Counts,
    all_prices_known: bool,
    config: AnalysisConfig,
    minimum: int,
    possible: _Counts,
) -> _Path:
    """Preserve the arithmetic and first-minimum order used by saved 1.0 decoders."""
    size, label_count = losses.shape
    cumulative = np.vstack((np.zeros((1, label_count)), np.cumsum(losses, axis=0))).T.copy()
    if not len(possible):
        return [(0, size, Direction(DIRECTION_NAMES[int(cumulative[:, -1].argmin())]))]
    sparse = 2 * len(possible) < size
    grid = np.r_[0, possible, size] if sparse else np.arange(size + 1)
    eligible_after = _always_eligible_after(known, minimum, config) if len(grid) >= 256 else None
    if sparse:
        known = known[grid]
        cumulative = cumulative.take(grid, axis=1)
        if eligible_after is not None:
            # Candidate indices are compressed. Their deadlines stay in original steps.
            eligible_after = eligible_after[grid]
    starts = np.zeros((len(grid), label_count), dtype=np.int64)
    # At each possible split, cache the cheapest predecessor distinct from the
    # next label. Its cost and class are independent of the end of the new interval.
    previous_cost = np.full((label_count, len(grid)), np.inf)
    previous_label = np.zeros((label_count, len(grid)), dtype=np.int64)
    steps = np.arange(len(grid))
    classes = np.arange(label_count)
    retained = steps[:0]
    # The offset comparison reassociates two additions and a subtraction. All finite
    # prefix optima are bounded above by the unsplit cost. Keep near-ties and score
    # them in the original arithmetic and start order below.
    roundoff = (
        32
        * float_info.epsilon
        * max(1.0, float(cumulative[:, -1].max()), config.decoder_switch_penalty)
    )
    # Each split precedes its endpoint by at least minimum steps. Endpoints within
    # that distance share only already-computed predecessors and can run together.
    first_candidate = int(grid.searchsorted(minimum))
    first_stop = next_candidate = first_candidate
    while first_stop < len(grid):
        independent_end = (
            int(grid.searchsorted(grid[first_stop] + minimum))
            if sparse
            else min(first_stop + minimum, len(grid))
        )
        max_candidates = (
            first_stop if eligible_after is None else len(retained) + first_stop - next_candidate
        )
        batch_size = max(1, _DECODER_COST_BUFFER_ELEMENTS // (label_count * max(1, max_candidates)))
        end = min(first_stop + batch_size, independent_end)
        stops = steps[first_stop:end]
        stop_positions = grid[first_stop:end]
        known_at_stop = known[first_stop:end]
        end_cost = cumulative[:, first_stop:end].T
        cost = end_cost.copy()
        if not all_prices_known:
            eligible = (known_at_stop >= config.minimum_observations) & (
                known_at_stop / stop_positions >= config.minimum_price_coverage
            )
            cost[~eligible] = np.inf
        limit = (
            int(grid.searchsorted(stop_positions[-1] - minimum, side="right"))
            if sparse
            else end - minimum
        )
        candidates: slice | NDArray[np.int64] = slice(first_candidate, limit)
        candidate_steps = steps[candidates]
        if eligible_after is not None and len(candidate_steps):
            retained = _competitive_starts(
                np.concatenate((retained, steps[next_candidate:limit])),
                previous_cost,
                cumulative,
                eligible_after,
                int(grid[first_stop]),
                config.decoder_switch_penalty,
                roundoff,
            )
            # On dense ties the contiguous exhaustive scan is cheaper. Recompute this
            # batch with its full candidate count so the same memory bound still applies.
            if len(retained) >= 128 and 2 * len(retained) >= len(candidate_steps):
                eligible_after = None
                continue
            candidates = candidate_steps = retained
            next_candidate = limit
        row = steps[: len(stops)]
        if len(candidate_steps):
            lengths = stop_positions[:, None] - (grid[candidates] if sparse else candidate_steps)
            if all_prices_known:
                sufficient = lengths >= minimum
            else:
                counts = known_at_stop[:, None] - known[candidates]
                sufficient = (
                    (lengths >= minimum)
                    & (counts >= config.minimum_observations)
                    & (counts / lengths >= config.minimum_price_coverage)
                )
            # Keep the reduction axis contiguous when gathering a pruned set.
            if isinstance(candidates, slice):
                initial = previous_cost[:, candidates]
                prefix = cumulative[:, candidates]
            else:
                initial = previous_cost.take(candidates, axis=1)
                prefix = cumulative.take(candidates, axis=1)
            options = initial + end_cost[:, :, None]
            options -= prefix
            options += config.decoder_switch_penalty
            np.copyto(options, np.inf, where=~sufficient[:, None, :])
            offsets = options.argmin(axis=2)
            split_cost = options[row[:, None], classes, offsets]
            improved = split_cost < cost
            starts[first_stop:end] = np.where(improved, candidate_steps[offsets], 0)
            np.copyto(cost, split_cost, where=improved)

        # Stable class order also decides ties when reconstructing the path.
        first, second = np.argsort(cost, axis=1, kind="stable")[:, :2].T
        previous_cost[:, first_stop:end] = cost[row, first]
        previous_label[:, first_stop:end] = first
        previous_cost[first, stops] = cost[row, second]
        previous_label[first, stops] = second
        first_stop = end
    result = []
    if not np.isfinite(cost[-1]).any():
        raise ValueError("scores cannot be decoded with the observation constraints")
    stop = len(grid) - 1
    label = int(np.argmin(cost[-1]))
    while stop:
        start = int(starts[stop, label])
        result.append((int(grid[start]), int(grid[stop]), Direction(DIRECTION_NAMES[label])))
        label = int(previous_label[label, start])
        stop = start
    result.reverse()
    return result

"""Exact addition of binary64 path costs for the opt-in duration decoder."""

from itertools import accumulate
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from regimex.directions import DIRECTION_NAMES, AnalysisConfig, Direction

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
    bits = 53 - int(exponents.min(initial=0))
    numerator, denominator = penalty.as_integer_ratio()
    penalty_bits = denominator.bit_length() - 1
    extra = max(0, penalty_bits - bits)
    columns = np.ldexp(losses.T, bits).tolist()
    prefix = [list(accumulate(map(int, column), initial=0)) for column in columns]
    if extra:
        prefix = [[value << extra for value in column] for column in prefix]
    return prefix, numerator << (bits + extra - penalty_bits)


class _Start(NamedTuple):
    # Adding the end's prefix loss is common to all starts for the same class.
    # There is only one possible parent for a given step.
    offset: int
    switches: int
    step: int


_UNSPLIT = _Start(0, 0, 0)
_LABELS = range(len(DIRECTION_NAMES))


class _PrefixMinima:
    """Fenwick tree of best starts per class, indexed by coverage balance."""

    def __init__(self, ranks: int) -> None:
        self._nodes = [[_UNSPLIT] * len(_LABELS) for _ in range(ranks + 1)]

    def add(self, rank: int, step: int, offsets: list[int], switches: int) -> None:
        while rank < len(self._nodes):
            node = self._nodes[rank]
            for label, offset in enumerate(offsets):
                old = node[label]
                # Starts arrive in step order, so a tie retains the earlier step.
                if offset < old.offset or (offset == old.offset and switches < old.switches):
                    node[label] = _Start(offset, switches, step)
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
) -> list[tuple[int, int, Direction]]:
    """Minimize loss, then the number of switches, retaining the original time grid."""
    size = len(losses)
    ends, prices, ranks = _cuts(size, known, minimum, config, possible)
    prefix, penalty = _integer_costs(losses, config.decoder_switch_penalty)
    frontier = _PrefixMinima(max(ranks))
    first = 0
    best_path: dict[int, tuple[int, int]] = {}
    next_cost = [(0, 0)] * (size + 1)
    for stop in ends:
        # Duration and minimum count are monotone in stop. Coverage is not,
        # hence the prefix minimum over balances instead of a single best start.
        latest = stop - minimum
        price_limit = prices[stop] - config.minimum_observations
        while (step := ends[first]) <= latest and prices[step] <= price_limit:
            cost, switches = next_cost[step]
            offsets = [cost - column[step] for column in prefix]
            frontier.add(ranks[step], step, offsets, switches)
            first += 1

        chosen = frontier.through(ranks[stop])
        scores = [
            (prefix[label][stop] + item.offset, item.switches, label)
            for label, item in enumerate(chosen)
        ]
        loss, count, winner = min(scores)
        best_path[stop] = (chosen[winner].step, winner)
        # One parent suffices. For another class the cheapest prefix is legal.
        # For the same class extending its existing run always beats paying
        # an extra switch, even at zero penalty, and preserves coverage.
        next_cost[stop] = loss + penalty, count + 1

    result = []
    stop = size
    while stop:
        step, label = best_path[stop]
        result.append((step, stop, Direction(DIRECTION_NAMES[label])))
        stop = step
    result.reverse()
    return result

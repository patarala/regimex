"""Exact addition of binary64 path costs for the opt-in duration decoder."""

from collections import deque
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
    prefix = [list(accumulate((int(x) << extra for x in column), initial=0)) for column in columns]
    return prefix, numerator << (bits + extra - penalty_bits)


class _Start(NamedTuple):
    # Adding the end's prefix loss is common to all starts for the same class.
    # Tuple order resolves ties by switches, earlier starts, then parent class.
    offset: int
    switches: int
    step: int
    previous: int


_UNSPLIT = _Start(0, 0, 0, 0)
_LABELS = range(len(DIRECTION_NAMES))


class _PrefixMinima:
    """Fenwick tree of best starts per class, indexed by coverage balance."""

    def __init__(self, ranks: int) -> None:
        self._nodes = [[_UNSPLIT] * len(_LABELS) for _ in range(ranks + 1)]

    def add(self, rank: int, starts: list[_Start]) -> None:
        while rank < len(self._nodes):
            node = self._nodes[rank]
            for label in _LABELS:
                if starts[label] < node[label]:
                    node[label] = starts[label]
            rank += rank & -rank

    def through(self, rank: int) -> list[_Start]:
        best = [_UNSPLIT] * len(_LABELS)
        while rank:
            node = self._nodes[rank]
            for label in _LABELS:
                if node[label] < best[label]:
                    best[label] = node[label]
            rank -= rank & -rank
        return best


def _cuts(
    size: int, known: _Counts | None, minimum: int, config: AnalysisConfig
) -> tuple[list[int], list[int], list[int]]:
    """Return possible endpoints, prefix counts and one-based coverage ranks."""
    if known is None:
        return (
            [*range(minimum, size - minimum + 1), size],
            list(range(size + 1)),
            [1] * (size + 1),
        )
    balance = coverage_balance(known, config.minimum_price_coverage)
    # Both sides of a boundary must be covered, since unions of covered spans
    # are covered. In particular every retained prefix admits the unsplit path.
    allowed = (
        (known >= config.minimum_observations)
        & (known[-1] - known >= config.minimum_observations)
        & (balance >= 0)
        & (balance <= balance[-1])
    )
    steps = np.flatnonzero(allowed[minimum : size - minimum + 1]) + minimum
    ranks = np.unique(balance, return_inverse=True)[1] + 1
    return [*steps.tolist(), size], known.tolist(), ranks.tolist()


def minimum_cost_path(
    losses: _Losses,
    known: _Counts | None,
    minimum: int,
    config: AnalysisConfig,
) -> list[tuple[int, int, Direction]]:
    """Minimize loss, then the number of switches, retaining the original time grid."""
    size = len(losses)
    ends, prices, ranks = _cuts(size, known, minimum, config)
    prefix, penalty = _integer_costs(losses, config.decoder_switch_penalty)
    frontier = _PrefixMinima(max(ranks))
    pending: deque[tuple[int, list[_Start]]] = deque()
    paths: dict[int, list[_Start]] = {}
    for stop in ends:
        # Duration and minimum count are monotone in stop. Coverage is not,
        # hence the prefix minimum over balances instead of a single best start.
        while pending:
            step, starts = pending[0]
            if stop - step < minimum or prices[stop] - prices[step] < config.minimum_observations:
                break
            pending.popleft()
            frontier.add(ranks[step], starts)

        chosen = frontier.through(ranks[stop])
        paths[stop] = chosen
        ranked = sorted(
            (prefix[label][stop] + item.offset, item.switches, label)
            for label, item in enumerate(chosen)
        )
        if stop == size:
            break
        next_starts = []
        for label in _LABELS:
            # Continuing in the same class does not create a new interval.
            loss, count, previous = ranked[1] if label == ranked[0][2] else ranked[0]
            offset = loss + penalty - prefix[label][stop]
            next_starts.append(_Start(offset, count + 1, stop, previous))
        pending.append((stop, next_starts))

    result = []
    label = ranked[0][2]
    stop = size
    while stop:
        choice = paths[stop][label]
        result.append((choice.step, stop, Direction(DIRECTION_NAMES[label])))
        stop, label = choice.step, choice.previous
    result.reverse()
    return result

"""Price coverage on the original step grid, shared by labels, features and decoding."""

import numpy as np
from numpy.typing import NDArray

type _Counts = NDArray[np.int64]


def minimum_price_counts(lengths: _Counts, threshold: float) -> _Counts:
    """Smallest accepted observation count for each positive span length."""
    # Test the attainable fraction, since ceil(100 * 0.55) incorrectly requires 56.
    needed = (threshold * lengths).astype(np.int64)
    needed += needed / lengths < threshold
    return needed


def coverage_balance(known: _Counts, threshold: float) -> _Counts:
    """A span [s, t) qualifies exactly when balance[t] >= balance[s]."""
    # Use the least attainable accepted fraction on the whole grid. This
    # includes fractions such as 4/5 that round to the binary64 threshold.
    steps = np.arange(len(known), dtype=np.int64)
    lengths = steps[1:]
    needed = minimum_price_counts(lengths, threshold)
    tightest = int(np.argmin(needed / lengths))
    return known * int(lengths[tightest]) - steps * int(needed[tightest])


def permanent_coverage(balance: _Counts) -> _Counts:
    """For each start, the first end after which coverage never falls short again."""
    suffix_minimum = np.minimum.accumulate(balance[::-1])[::-1]
    return np.searchsorted(suffix_minimum, balance)

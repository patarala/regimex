"""Numerical contract for direction scores in training, evaluation and decoding."""

import numpy as np
from numpy.typing import NDArray

from regimex.directions import DIRECTION_NAMES, PROBABILITY_SUM_TOLERANCE


def validated_scores(
    probabilities: NDArray[np.float32] | NDArray[np.float64], rows: int
) -> NDArray[np.float64]:
    """Validate before converting to binary64. Never rescale the model output."""
    scores: NDArray[np.float32 | np.float64] = np.asarray(probabilities)
    if scores.shape != (rows, len(DIRECTION_NAMES)):
        raise ValueError("scores must have one row per observation and one column per direction")
    if scores.dtype.kind not in "fiu":
        raise ValueError("scores must be real numbers")
    if scores.size and not (scores.min() >= 0 and scores.max() <= 1):
        raise ValueError("scores must be finite values between zero and one")
    values = scores.astype(np.float64, copy=False)
    sideways, growth, decline = values.T
    if not (np.abs(sideways + growth + decline - 1) <= PROBABILITY_SUM_TOLERANCE).all():
        raise ValueError("each score row must sum to one")
    return values


def probabilities_valid(probabilities: NDArray[np.float64], rows: int) -> None:
    """Check a backend output without changing its values or dtype."""
    if not isinstance(probabilities, np.ndarray):
        raise ValueError("invalid class scores")
    try:
        validated_scores(probabilities, rows)
    except ValueError as exc:
        raise ValueError("invalid class scores") from exc

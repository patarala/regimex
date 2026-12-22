"""Numerical price transforms bound to saved feature versions."""

from enum import Enum, auto


class PriceTransform(Enum):
    STABLE_RATIOS = auto()
    LOG_DIFFERENCES = auto()
    CENTERED_LOG_DIFFERENCES = auto()

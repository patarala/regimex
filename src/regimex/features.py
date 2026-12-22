"""Observation features for retrospective analysis and training-only numeric preprocessing."""

from dataclasses import dataclass
from operator import attrgetter
from sys import float_info
from typing import Self

import numpy as np
from numpy.typing import NDArray

from regimex.backends.baseline_layout import FEATURE_NAMES as FEATURE_NAMES
from regimex.backends.baseline_layout import NUMERIC_NAMES as NUMERIC_NAMES
from regimex.backends.price_layout import PriceTransform
from regimex.contracts import Observation

FloatArray = NDArray[np.float32]
DoubleArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def _imbalance(buy: DoubleArray, sell: DoubleArray) -> DoubleArray:
    with np.errstate(over="ignore", invalid="ignore"):
        total = buy + sell
        result = np.divide(buy - sell, total, out=np.zeros_like(total), where=total != 0)
    overflow = np.isinf(total)
    if np.any(overflow):
        maximum = np.maximum(buy[overflow], sell[overflow])
        buy_scaled, sell_scaled = buy[overflow] / maximum, sell[overflow] / maximum
        result[overflow] = (buy_scaled - sell_scaled) / (buy_scaled + sell_scaled)
    return result


def log_price_changes(prices: DoubleArray, reference: float | DoubleArray) -> DoubleArray:
    """Compute log price ratios, retaining small changes and extreme finite endpoints."""
    # Separate logs cover ratios outside the normal float range. For other prices
    # take the log after division, preserving relative precision across price levels.
    with np.errstate(over="ignore", under="ignore"):
        change = (prices - reference) / reference
    small = np.abs(change) <= 0.5
    if small.all():
        return np.log1p(change)
    result = np.log(prices) - np.log(reference)
    with np.errstate(over="ignore", under="ignore"):
        ratio = prices / reference
    np.log(ratio, out=result, where=np.isfinite(ratio) & (ratio >= np.finfo(np.float64).tiny))
    np.log1p(change, out=result, where=small)
    return result


def price_path(prices: DoubleArray, transform: PriceTransform) -> tuple[DoubleArray, DoubleArray]:
    """Return n relative levels and n - 1 changes on the supplied grid."""
    first = np.isfinite(prices).argmax()
    if transform is PriceTransform.STABLE_RATIOS:
        return (
            log_price_changes(prices, float(prices[first])),
            log_price_changes(prices[1:], prices[:-1]),
        )
    # Older grid models took scalar logs, then differenced the uncentered values.
    # Segment models used vector logs and subtracted the origin before differencing.
    # Swapping these operations can move a value across a learned tree split.
    if transform is PriceTransform.LOG_DIFFERENCES:
        logs = np.fromiter((np.log(p) for p in prices), dtype=np.float64, count=len(prices))
        return logs - logs[first], np.diff(logs)
    if transform is PriceTransform.CENTERED_LOG_DIFFERENCES:
        levels = np.log(prices)
        levels -= levels[first]
        return levels, np.diff(levels)
    raise ValueError("Unknown price transform")


def log_price_channels(
    rows: tuple[Observation, ...], *, price_transform: PriceTransform = PriceTransform.STABLE_RATIOS
) -> FloatArray:
    """Relative log price and adjacent log return on one instrument's original grid."""
    if not rows or any(
        row.instrument_id != rows[0].instrument_id or row.step != i for i, row in enumerate(rows)
    ):
        raise ValueError("features require one ordered contiguous instrument sequence")
    prices = np.fromiter((row.last_price for row in rows), dtype=np.float64, count=len(rows))
    relative, returns = price_path(prices, price_transform)
    channels = np.empty((len(rows), 2), dtype=np.float32)
    channels[:, 0] = relative
    channels[0, 1] = np.nan
    channels[1:, 1] = returns
    return channels


def compute_features(
    rows: tuple[Observation, ...], *, price_transform: PriceTransform = PriceTransform.STABLE_RATIOS
) -> FloatArray:
    prices = log_price_channels(rows, price_transform=price_transform)
    values = np.full((len(rows), len(NUMERIC_NAMES)), np.nan, dtype=np.float64)
    values[:, :2] = prices
    values[:, 11] = np.abs(prices[:, 1])
    fields = attrgetter(
        "trade_count",
        "trade_volume",
        "buy_order_count",
        "buy_order_volume",
        "sell_order_count",
        "sell_order_volume",
        "best_bid",
        "best_ask",
    )
    market = np.asarray(list(map(fields, rows)), dtype=np.float64)
    values[:, 2:8] = market[:, :6]
    values[:, 8] = _imbalance(market[:, 2], market[:, 4])
    values[:, 9] = _imbalance(market[:, 3], market[:, 5])
    bid, ask = market[:, 6], market[:, 7]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        total = ask + bid
        values[:, 10] = (ask - bid) / (total / 2)
    rescale = np.isinf(total) | (total < 2 * float_info.min)
    if rescale.any():
        maximum = np.maximum(ask[rescale], bid[rescale])
        a, b = ask[rescale] / maximum, bid[rescale] / maximum
        values[rescale, 10] = (a - b) / ((a + b) / 2)
    np.log1p(values[:, 2:8], out=values[:, 2:8])
    result = np.empty((len(rows), len(FEATURE_NAMES)), dtype=np.float32)
    result[:, : len(NUMERIC_NAMES)] = values
    np.isnan(values, out=result[:, len(NUMERIC_NAMES) :])
    return result


@dataclass(frozen=True)
class Preprocessor:
    fill: DoubleArray
    mean: DoubleArray
    scale: DoubleArray

    @classmethod
    def fit(cls, training: FloatArray) -> Self:
        return cls._fit_channels(training, len(NUMERIC_NAMES))

    @classmethod
    def _fit_channels(cls, training: FloatArray, numeric_width: int) -> Self:
        if training.ndim != 2 or training.shape[1] != 2 * numeric_width or not len(training):
            raise ValueError("invalid training feature matrix")
        if np.isinf(training).any():
            raise ValueError("features contain infinite values")
        fill = np.zeros(training.shape[1], dtype=np.float64)
        for column in range(numeric_width):
            known = training[np.isfinite(training[:, column]), column]
            if len(known):
                # Partition the compact column in its input precision. Only the
                # middle pair needs widening before the average.
                left, right = (len(known) - 1) // 2, len(known) // 2
                known.partition((left, right))
                # NumPy's mean starts its sum at positive zero, including singleton medians.
                middle = 0.0 + float(known[left])
                if left != right:
                    middle = (middle + float(known[right])) / 2
                fill[column] = known.dtype.type(middle)
        numeric = training[:, :numeric_width]
        complete = np.where(np.isnan(numeric), fill[:numeric_width], numeric)
        mean = np.zeros_like(fill)
        scale = np.ones_like(fill)
        mean[:numeric_width] = complete.mean(axis=0)
        scale[:numeric_width] = complete.std(axis=0)
        scale[scale < 1e-12] = 1.0
        return cls(fill, mean, scale)

    def transform(self, values: FloatArray) -> FloatArray:
        if values.ndim != 2 or values.shape[1] != len(self.fill) or np.isinf(values).any():
            raise ValueError("incompatible features")
        with np.errstate(over="ignore"):
            complete = np.where(np.isnan(values), self.fill, values)
            complete -= self.mean
            complete /= self.scale
            result = complete.astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError("preprocessing produced nonfinite values")
        return result

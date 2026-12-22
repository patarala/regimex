"""Refine routed probabilities with the price shape around each original step."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise
from typing import Self

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from regimex.backends.multiscale_segments import PartitionPolicy, profile_partition
from regimex.backends.price_layout import PriceTransform
from regimex.backends.price_segments import (
    PriceBlock,
    block_noise,
    checked_price_blocks,
    magnitude_quantiles,
    observed_prices,
    piece_evidence,
)
from regimex.contracts import Observation
from regimex.directions import DIRECTION_NAMES, AnalysisConfig
from regimex.features import DoubleArray, FloatArray
from regimex.observation_availability import known_no_executions
from regimex.probabilities import probabilities_valid

# Column order is part of the numeric weight codec. The three routed log odds are
# followed by five neighboring pieces, four centered windows and block statistics.
_PIECE_WIDTH = 9
_RADII = (8, 16, 32, 64)
_CLASSES = len(DIRECTION_NAMES)
_PIECES_END = _CLASSES + 5 * _PIECE_WIDTH
_WINDOWS_END = _PIECES_END + 4 * len(_RADII)
_FEATURE_COUNT = _WINDOWS_END + 5
# Keep roughly half the binary64 significand after prefix subtraction. If the
# window spread is smaller, compute it locally before rounding to float32.
_RELATIVE_SPREAD_LIMIT = np.sqrt(np.finfo(np.float64).eps)


class ResidualFeatureVersion(StrEnum):
    PREFIX_MOMENTS = "routed-price-shape-residual/1.0"
    DISTINCT_PRINTS = "routed-price-shape-residual/1.1"


def residual_array_layout() -> dict[str, tuple[tuple[int, ...], np.dtype[np.float32]]]:
    shapes = {
        "residual.mean": (_FEATURE_COUNT,),
        "residual.scale": (_FEATURE_COUNT,),
        "residual.head.0.weight": (48, _FEATURE_COUNT),
        "residual.head.0.bias": (48,),
        "residual.head.2.weight": (24, 48),
        "residual.head.2.bias": (24,),
        "residual.head.4.weight": (_CLASSES, 24),
        "residual.head.4.bias": (_CLASSES,),
    }
    return {key: (shape, np.dtype(np.float32)) for key, shape in shapes.items()}


def _piece_features(signal: DoubleArray, executed: NDArray[np.bool_]) -> tuple[float, ...]:
    positions = np.flatnonzero(np.isfinite(signal))
    movement, fit, simple, simple_fit = piece_evidence(signal)
    width = len(signal)
    change = coverage = 0.0
    if len(positions) >= 2:
        left, right = positions[0], positions[-1]
        change = 100 * (signal[right] - signal[left])
        coverage = (right - left) / (width - 1)
    return (
        float(np.arcsinh(2 * movement)),
        fit,
        float(np.arcsinh(2 * simple)),
        simple_fit,
        float(np.arcsinh(2 * change)),
        float(np.log1p(width) / 6),
        len(positions) / width,
        coverage,
        float(executed.mean()),
    )


def _last_change_left(prices: DoubleArray, known: NDArray[np.bool_]) -> NDArray[np.int64]:
    """For each exclusive stop, locate the left print of the last unequal pair."""
    positions = np.flatnonzero(known)
    left, right = positions[:-1], positions[1:]
    changed = prices[left] != prices[right]
    latest = np.full(len(prices) + 1, -1, dtype=np.int64)
    latest[right[changed] + 1] = left[changed]
    np.maximum.accumulate(latest, out=latest)
    return latest


def _centered_moments(
    signal: DoubleArray, counts: DoubleArray, centers: NDArray[np.int64], radius: int
) -> tuple[DoubleArray, DoubleArray]:
    """Recompute small local variations without subtracting large prefix sums."""
    # A moving window can contain exactly the same prints for many steps.
    # Centering the values makes the covariance invariant to that time shift.
    left = counts[np.maximum(0, centers - radius)]
    right = counts[np.minimum(len(signal), centers + radius + 1)]
    first = np.r_[True, (left[1:] != left[:-1]) | (right[1:] != right[:-1])]
    distinct = centers[first]
    relative = np.arange(-radius, radius + 1)
    padded = np.pad(signal, radius, constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, len(relative))[distinct]
    present = np.isfinite(windows)
    # Subtract a price in the window first so the mean uses small differences.
    windows -= windows[np.arange(len(distinct)), present.argmax(axis=1), None]
    windows[~present] = 0
    windows -= (windows.sum(axis=1) / present.sum(axis=1))[:, None]
    windows[~present] = 0
    spread = np.einsum("ij,ij->i", windows, windows)
    covariance = windows @ relative
    original = np.cumsum(first) - 1
    return spread[original], covariance[original]


def _block_features(
    block: FloatArray,
    prices: DoubleArray,
    executed: NDArray[np.bool_],
    start: int,
    analysis: AnalysisConfig,
    version: ResidualFeatureVersion,
) -> None:
    size = len(prices)
    step = np.arange(size)
    known = executed & np.isfinite(prices)
    signal = np.where(known, prices, np.nan)
    y = np.where(known, prices, 0.0)
    moments = np.stack((known, step * known, y, step**2 * known, step * y, y**2))
    prefix = np.zeros((size + 1, 6), order="F")
    np.cumsum(moments, axis=1, out=prefix[1:].T)
    cuts = [0, size]
    if known.sum() >= 2 * analysis.minimum_observations:
        # Carried prices establish block availability. Only execution prices may
        # supply support for a split in this second, observation-only partition.
        profile = analysis.model_copy(update={"minimum_price_coverage": 1 / size})
        noise = block_noise(np.diff(signal), analysis.noise_floor)
        # These corrections were fitted using the absolute grid independently of the parent.
        cuts = profile_partition(
            prefix, start, profile, noise, policy=PartitionPolicy.ABSOLUTE_GRID
        )
    pieces = np.array([_piece_features(signal[a:b], known[a:b]) for a, b in pairwise(cuts)])
    neighbors = np.pad(pieces, ((2, 2), (0, 0)))
    for i, (left, right) in enumerate(pairwise(cuts)):
        block[left:right, _CLASSES:_PIECES_END] = neighbors[i : i + 5].ravel()
        local_steps = step[left:right]
        block[left:right, _WINDOWS_END] = np.minimum(local_steps - left, 64) / 64
        block[left:right, _WINDOWS_END + 1] = np.minimum(right - local_steps - 1, 64) / 64

    # Clipping the endpoints repeats the first and last prefix rows. All four
    # centered windows can read views of one padded prefix.
    padding = _RADII[-1]
    padded = np.pad(prefix, ((padding, padding), (0, 0)), mode="edge")
    last_change = (
        _last_change_left(prices, known)
        if version == ResidualFeatureVersion.DISTINCT_PRINTS
        else None
    )
    for i, radius in enumerate(_RADII):
        starts = np.maximum(0, step - radius)
        stops = np.minimum(size, step + radius + 1)
        before = padding - radius
        after = padding + radius + 1
        count, x, y, xx, xy, yy = (padded[after : after + size] - padded[before : before + size]).T
        denominator = np.maximum(count, 1)
        x_spread = xx - x * x / denominator
        y_spread = yy - y * y / denominator
        covariance = xy - x * y / denominator
        if last_change is not None:
            # Subtracting prefix moments can leave a nonzero covariance even
            # for a single print. A flat window has exactly zero dispersion.
            flat = last_change[stops] < starts
            covariance[flat] = 0
            y_spread[flat] = 0
            small = np.flatnonzero(~flat & (y_spread <= _RELATIVE_SPREAD_LIMIT * prefix[stops, 5]))
            if len(small):
                y_spread[small], covariance[small] = _centered_moments(
                    signal, prefix[:, 0], small, radius
                )
        slope = covariance / np.maximum(x_spread, 1e-12)
        floor = 1e-16 if last_change is None else np.finfo(np.float64).tiny
        fit = (covariance**2 / np.maximum(x_spread * y_spread, floor)).clip(0, 1)
        length = stops - starts
        column = _PIECES_END + 4 * i
        block[:, column : column + 4] = np.column_stack(
            (
                np.arcsinh(200 * slope * length),
                fit,
                count / length,
                np.arcsinh(200 * np.sqrt(np.maximum(y_spread / denominator, 0))),
            )
        )
    block[:, _WINDOWS_END + 2] = known.mean()
    moves = np.diff(prices)
    nonzero = np.abs(moves[np.isfinite(moves) & (moves != 0)])
    if len(nonzero):
        block[:, _WINDOWS_END + 3] = np.log1p(1000 * np.median(nonzero))
        upper = magnitude_quantiles(nonzero, (0.9,))[0]
        block[:, _WINDOWS_END + 4] = np.log1p(1000 * upper)


def residual_features(
    rows: tuple[Observation, ...],
    probabilities: DoubleArray,
    analysis: AnalysisConfig,
    *,
    price_series: Iterable[PriceBlock] | None = None,
    version: ResidualFeatureVersion = ResidualFeatureVersion.DISTINCT_PRINTS,
) -> tuple[FloatArray, FloatArray]:
    version = ResidualFeatureVersion(version)
    log_odds = np.log(probabilities.clip(1e-8, 1))
    log_odds -= log_odds.mean(axis=1, keepdims=True)
    features = np.zeros((len(rows), _FEATURE_COUNT), dtype=np.float32)
    features[:, :_CLASSES] = log_odds.clip(-10, 10)
    if price_series is None:
        price_series = observed_prices(rows, analysis)
    for block in checked_price_blocks(price_series, price_transform=PriceTransform.STABLE_RATIOS):
        span = slice(block.start, block.start + len(block.prices))
        no_executions = block.no_executions
        if no_executions is None:
            executed = np.fromiter(
                (not known_no_executions(row) for row in rows[span]),
                dtype=np.bool_,
                count=len(block.prices),
            )
        else:
            executed = ~np.frombuffer(no_executions, dtype=np.bool_)
        _block_features(features[span], block.prices, executed, block.start, analysis, version)
    return features, log_odds.astype(np.float32)


@dataclass(frozen=True, slots=True)
class ResidualCorrection:
    network: nn.Sequential
    mean: FloatArray
    scale: FloatArray
    mix: float
    feature_version: ResidualFeatureVersion

    @classmethod
    def from_arrays(
        cls,
        weights: Mapping[str, FloatArray | DoubleArray | NDArray[np.int64]],
        *,
        mix: float,
        feature_version: ResidualFeatureVersion = ResidualFeatureVersion.DISTINCT_PRINTS,
    ) -> Self:
        if not 0 < mix <= 1:
            raise ValueError("Residual mixing strength must be positive and at most one")
        layout = residual_array_layout()
        if {k for k in weights if k.startswith("residual.")} != set(layout):
            raise ValueError("Unexpected residual weight members")
        for name, (shape, dtype) in layout.items():
            array = weights[name]
            if array.shape != shape or array.dtype != dtype or not np.isfinite(array).all():
                raise ValueError(f"Invalid residual tensor {name}")
        mean = np.array(weights["residual.mean"], dtype=np.float32, copy=True)
        scale = np.array(weights["residual.scale"], dtype=np.float32, copy=True)
        if np.any(scale <= 0):
            raise ValueError("Residual feature scales must be positive")
        mean.setflags(write=False)
        scale.setflags(write=False)
        with torch.random.fork_rng(devices=[]):
            network = nn.Sequential(
                nn.Linear(_FEATURE_COUNT, 48),
                nn.SiLU(),
                nn.Linear(48, 24),
                nn.SiLU(),
                nn.Linear(24, _CLASSES),
            )
        network.load_state_dict(
            {key: torch.from_numpy(weights["residual.head." + key]) for key in network.state_dict()}
        )
        return cls(
            network.eval().requires_grad_(False),
            mean,
            scale,
            mix,
            ResidualFeatureVersion(feature_version),
        )

    @property
    def size_bytes(self) -> int:
        return (
            self.mean.nbytes
            + self.scale.nbytes
            + sum(param.numel() * param.element_size() for param in self.network.parameters())
        )

    @torch.inference_mode()
    def predict(
        self,
        rows: tuple[Observation, ...],
        probabilities: DoubleArray,
        analysis: AnalysisConfig,
        *,
        price_series: Iterable[PriceBlock] | None = None,
    ) -> DoubleArray:
        features, prior = residual_features(
            rows, probabilities, analysis, price_series=price_series, version=self.feature_version
        )
        inputs = torch.from_numpy(((features - self.mean) / self.scale).clip(-8, 8))
        prior_tensor = torch.from_numpy(prior)
        # The fitted head added its correction in float32. Retain the rounding
        # from that addition before blending log odds and normalizing in float64.
        output: Tensor = self.network(inputs)
        delta = ((output + prior_tensor) - prior_tensor).numpy()
        odds = prior.astype(np.float64) + self.mix * delta
        odds -= odds.max(axis=1, keepdims=True)
        values = np.exp(odds)
        probabilities = values / values.sum(axis=1, keepdims=True)
        probabilities_valid(probabilities, len(rows))
        return probabilities

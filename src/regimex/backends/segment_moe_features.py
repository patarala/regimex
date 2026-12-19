"""Compute Segment MoE features on observed price blocks, on the original time grid."""

from collections.abc import Iterable
from enum import StrEnum
from itertools import pairwise
from typing import Self

import numpy as np
from numpy.typing import NDArray

from regimex.backends.multiscale_segments import PartitionPolicy, profile_partition
from regimex.backends.price_segments import (
    Floats,
    PriceBlock,
    magnitude_quantiles,
    observed_prices,
    piece_evidence,
    profile_blocks,
)
from regimex.backends.segment_moe_layout import (
    BLOCK_FEATURE_COUNT,
    CONTEXT_LENGTH,
    NEIGHBOR_RADIUS,
    RETURN_LAGS,
    SEGMENT_FEATURE_COUNT,
)
from regimex.contracts import Observation
from regimex.directions import AnalysisConfig

type Float32Array = NDArray[np.float32]


class SegmentFeatureVersion(StrEnum):
    OBSERVED_PRICES = "segment-moe/1.0"
    ORIGINAL_STEPS = "segment-moe/1.1"
    INCLUSIVE_COVERAGE = "segment-moe/1.2"
    STABLE_LOG_RATIOS = "segment-moe/1.3"
    BLOCK_GRID = "segment-moe/1.4"
    EXECUTION_SUPPORT = "segment-moe/1.5"
    PENALIZED_SHIFT = "segment-moe/1.6"

    @property
    def partition_policy(self) -> PartitionPolicy:
        if self in (self.OBSERVED_PRICES, self.ORIGINAL_STEPS):
            return PartitionPolicy.ROUNDED_COVERAGE
        if self in (self.INCLUSIVE_COVERAGE, self.STABLE_LOG_RATIOS):
            return PartitionPolicy.ABSOLUTE_GRID
        return PartitionPolicy.BLOCK_GRID

    @classmethod
    def from_bundle(cls, value: str) -> Self:
        family, separator, version = value.partition("/")
        if family == "direction-persistence" and separator:
            value = f"segment-moe/{version}"
        try:
            return cls(value)
        except ValueError as exc:
            raise ValueError(f"unsupported Segment MoE feature layout {value!r}") from exc


CURRENT_SEGMENT_FEATURES = SegmentFeatureVersion.PENALIZED_SHIFT


def _block_evidence(values: Floats, version: SegmentFeatureVersion) -> Float32Array:
    """Describe the size and consistency of changes, independent of their direction."""
    # The first feature version measured lags in observations even across missing steps.
    prices = (
        values[np.isfinite(values)] if version == SegmentFeatureVersion.OBSERVED_PRICES else values
    )
    if len(prices) < 3 or np.all(prices == prices[0]):
        return np.zeros(BLOCK_FEATURE_COUNT, dtype=np.float32)
    features: list[float] = []
    for lag in RETURN_LAGS:
        changes = prices[lag:] - prices[:-lag]
        if version != SegmentFeatureVersion.OBSERVED_PRICES:
            changes = changes[np.isfinite(changes)]
        if len(changes) < 2:
            features.extend([0.0] * 7)
            continue
        magnitudes = np.abs(changes)
        nonzero = changes[magnitudes > 1e-12]
        rms = np.sqrt(np.mean(changes * changes))
        median, upper = np.log1p(1000 * magnitude_quantiles(magnitudes, (0.5, 0.9)))
        signs = np.sign(nonzero)
        features.extend(
            [
                np.log1p(1000 * rms),
                median,
                upper,
                np.mean(magnitudes) / (rms + 1e-12),
                np.abs(np.mean(changes)) / (rms + 1e-12),
                np.mean(signs[1:] * signs[:-1]) if len(signs) > 1 else 0.0,
                np.max(magnitudes) / (np.linalg.norm(changes) + 1e-12),
            ]
        )
    return np.asarray(features, dtype=np.float32)


def segment_features(
    rows: tuple[Observation, ...],
    config: AnalysisConfig,
    *,
    version: SegmentFeatureVersion | str = CURRENT_SEGMENT_FEATURES,
) -> tuple[NDArray[np.int64], Float32Array, Float32Array]:
    """Return original-grid spans, adjacent-piece evidence and block evidence per span."""
    legacy_prices = version in (
        SegmentFeatureVersion.OBSERVED_PRICES,
        SegmentFeatureVersion.ORIGINAL_STEPS,
        SegmentFeatureVersion.INCLUSIVE_COVERAGE,
    )
    prices = observed_prices(rows, config, legacy_prices=legacy_prices)
    return segment_features_from_blocks(prices, config, version=version)


def segment_features_from_blocks(
    price_series: Iterable[PriceBlock],
    config: AnalysisConfig,
    *,
    version: SegmentFeatureVersion | str = CURRENT_SEGMENT_FEATURES,
) -> tuple[NDArray[np.int64], Float32Array, Float32Array]:
    version = SegmentFeatureVersion(version)
    spans = []
    contexts = []
    blocks = []
    penalize_shift = version == SegmentFeatureVersion.PENALIZED_SHIFT
    require_prints = penalize_shift or version == SegmentFeatureVersion.EXECUTION_SUPPORT
    profiles = profile_blocks(price_series, config, require_prints=require_prints)
    for start, prices, prefix, noise in profiles:
        cuts = profile_partition(
            prefix,
            start,
            config,
            noise,
            policy=version.partition_policy,
        )
        pieces = np.array(
            [piece_evidence(prices[a:b], penalize_shift=penalize_shift) for a, b in pairwise(cuts)],
            np.float32,
        )
        # Reset the window at each availability boundary.
        neighbors = np.pad(pieces, ((NEIGHBOR_RADIUS, NEIGHBOR_RADIUS), (0, 0)))
        block = _block_evidence(prices, version)
        for index, (left, right) in enumerate(pairwise(cuts)):
            spans.append((start + left, start + right))
            contexts.append(neighbors[index : index + CONTEXT_LENGTH])
            blocks.append(block)
    return (
        np.asarray(spans, dtype=np.int64).reshape(-1, 2),
        np.asarray(contexts, dtype=np.float32).reshape(-1, CONTEXT_LENGTH, SEGMENT_FEATURE_COUNT),
        np.asarray(blocks, dtype=np.float32).reshape(-1, BLOCK_FEATURE_COUNT),
    )

"""Estimate the interval agreement of five possible temporal/segment mixtures."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise
from typing import Self

import numpy as np
from pydantic import Field, model_validator

from regimex.backends.price_segments import magnitude_quantiles
from regimex.backends.segment_moe_features import SegmentFeatureVersion
from regimex.contracts import StrictModel
from regimex.directions import DIRECTION_NAMES, DirectionSpan
from regimex.exports import ExportObservation
from regimex.features import DoubleArray, IntArray, log_price_changes
from regimex.interval_agreement import matched_iou_sum
from regimex.model_registry import RoutedExpertsParameters
from regimex.probabilities import probabilities_valid
from regimex.segmentation import DecoderGrid

MIXTURE_WEIGHTS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
# Equal estimated agreement favors a mixture of both experts.
_TIE_PRIORITY = np.array([2, 1, 3, 0, 4])
_RETURN_LAGS = (1, 4, 16, 64)
FEATURE_COUNT = 7 * len(_RETURN_LAGS) + 2 * 3 + 2
_ZERO_MOVE = 1e-12


class RoutedFeatureVersion(StrEnum):
    LOG_DIFFERENCES = "routed-temporal-segment/1.0"
    STABLE_LOG_RATIOS = "routed-temporal-segment/1.1"
    BLOCK_GRID = "routed-temporal-segment/1.2"
    EXECUTION_SUPPORT = "routed-temporal-segment/1.3"
    EXECUTION_GRID = "routed-temporal-segment/1.4"

    @property
    def segment_version(self) -> SegmentFeatureVersion:
        return _SEGMENT_VERSIONS[self]


_SEGMENT_VERSIONS = {
    RoutedFeatureVersion.LOG_DIFFERENCES: SegmentFeatureVersion.STABLE_LOG_RATIOS,
    RoutedFeatureVersion.STABLE_LOG_RATIOS: SegmentFeatureVersion.STABLE_LOG_RATIOS,
    RoutedFeatureVersion.BLOCK_GRID: SegmentFeatureVersion.BLOCK_GRID,
    RoutedFeatureVersion.EXECUTION_SUPPORT: SegmentFeatureVersion.EXECUTION_SUPPORT,
    RoutedFeatureVersion.EXECUTION_GRID: SegmentFeatureVersion.EXECUTION_GRID,
}
CURRENT_ROUTED_FEATURES = RoutedFeatureVersion.EXECUTION_GRID


def router_features(
    rows: tuple[ExportObservation, ...],
    segment: DoubleArray,
    temporal: DoubleArray,
    *,
    version: RoutedFeatureVersion = RoutedFeatureVersion.LOG_DIFFERENCES,
) -> DoubleArray:
    if not rows:
        raise ValueError("Router features require an instrument grid")
    version = RoutedFeatureVersion(version)
    for probabilities in (segment, temporal):
        probabilities_valid(probabilities, len(rows))
    prices = np.array([r.last_price for r in rows], dtype=np.float64)
    if version == RoutedFeatureVersion.LOG_DIFFERENCES:
        prices = np.log(prices)
    values: list[float] = []
    for lag in _RETURN_LAGS:
        changes = (
            prices[lag:] - prices[:-lag]
            if version == RoutedFeatureVersion.LOG_DIFFERENCES
            else log_price_changes(prices[lag:], prices[:-lag])
        )
        changes = changes[np.isfinite(changes)]
        if len(changes) < 2:
            values.extend([0.0] * 7)
            continue
        magnitude = np.abs(changes)
        moving = magnitude > _ZERO_MOVE
        signs = np.sign(changes[moving])
        values.append(float(moving.mean()))
        quantiles = magnitude_quantiles(magnitude, (0.25, 0.5, 0.9, 0.99))
        values.extend(np.log1p(1000 * quantiles).tolist())
        values.extend(
            (
                float(abs(changes.sum()) / (magnitude.sum() + _ZERO_MOVE)),
                float(np.mean(signs[1:] * signs[:-1])) if len(signs) > 1 else 0.0,
            )
        )
    for probabilities in (segment, temporal):
        sideways = probabilities[:, 0]
        values.extend(
            (
                float(probabilities.max(axis=1).mean()),
                float(sideways.mean()),
                float(np.abs(np.diff(sideways)).mean()) if len(sideways) > 1 else 0.0,
            )
        )
    values.extend(
        (
            float(np.abs(segment - temporal).mean()),
            float(np.mean(segment.argmax(axis=1) == temporal.argmax(axis=1))),
        )
    )
    return np.asarray(values, dtype=np.float64)


def _labeled_spans(
    spans: tuple[DirectionSpan, ...], windows: list[tuple[int, int]]
) -> list[DirectionSpan]:
    """Clip predictions to the contiguous regions with calibration targets."""
    selected = []
    first = 0
    for span in spans:
        if span.direction is None:
            continue
        while first < len(windows) and windows[first][1] <= span.start:
            first += 1
        for index in range(first, len(windows)):
            left, right = windows[index]
            if left >= span.stop:
                break
            if left <= span.start and span.stop <= right:
                selected.append(span)
                break
            selected.append(
                span.model_copy(
                    update={"start": max(span.start, left), "stop": min(span.stop, right)}
                )
            )
    return selected


def action_utilities(
    reference: tuple[DirectionSpan, ...],
    decoder: DecoderGrid,
    segment: DoubleArray,
    temporal: DoubleArray,
) -> DoubleArray:
    """Continuous matched interval overlap, pooled across supported directions."""
    length = len(decoder.observations)
    end = 0
    for span in reference:
        if (
            span.instrument_id != decoder.observations[0].instrument_id
            or not end <= span.start < span.stop <= length
        ):
            raise ValueError(
                "Router calibration targets must belong to one ordered instrument grid"
            )
        end = span.stop
    probabilities_valid(segment, length)
    probabilities_valid(temporal, length)
    if np.array_equal(segment, temporal):
        # Every routing action gives the same distribution, so all centered utilities are zero.
        return np.zeros(len(MIXTURE_WEIGHTS), dtype=np.float64)
    expected = [[s for s in reference if s.direction == name] for name in DIRECTION_NAMES]
    windows: list[tuple[int, int]] = []
    for span in reference:
        if span.direction is None:
            continue
        if windows and windows[-1][1] == span.start:
            windows[-1] = (windows[-1][0], span.stop)
        else:
            windows.append((span.start, span.stop))
    utilities = []
    for weight in MIXTURE_WEIGHTS:
        spans = decoder.spans_from_validated((1 - weight) * segment + weight * temporal)
        # A predictor may classify rows whose training target is -1.
        # Those rows cannot reward or penalize a routing decision.
        scored = _labeled_spans(spans, windows)
        observed = [[s for s in scored if s.direction == name] for name in DIRECTION_NAMES]
        support = sum(map(len, expected)) + sum(map(len, observed))
        total = sum(matched_iou_sum(a, b) for a, b in zip(expected, observed, strict=True))
        utilities.append(2 * total / support if support else 0.0)
    result = np.asarray(utilities)
    return result - result.mean()


class RouterCalibration(StrictModel):
    calibration_instruments: int = Field(ge=1)
    trees: int = Field(ge=1)
    trees_with_splits: int = Field(ge=0)
    min_samples_leaf: int = Field(ge=1)
    constant_temporal_weight: float | None = Field(
        default=None, ge=0, le=1, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def consistent_route(self) -> Self:
        if self.trees_with_splits > self.trees or (
            self.trees_with_splits and self.calibration_instruments < 2 * self.min_samples_leaf
        ):
            raise ValueError("Router split count is incompatible with its calibration population")
        if self.constant_temporal_weight is not None and (
            self.trees_with_splits or self.constant_temporal_weight not in MIXTURE_WEIGHTS
        ):
            raise ValueError("The fixed route must be a supported mixture from a constant forest")
        return self


def _weighted_root_value(utilities: DoubleArray, weights: DoubleArray) -> DoubleArray:
    # Keep the estimator's row order. Reassociating the sum can break ties.
    totals = np.zeros((len(utilities) + 1, len(MIXTURE_WEIGHTS)), dtype=np.float64)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            np.multiply(utilities, weights[:, None], dtype=np.float64, out=totals[1:])
            np.add.accumulate(totals, axis=0, out=totals)
            weight = np.add.accumulate(weights, dtype=np.float64)[-1]
            return np.asarray(totals[-1] / weight, dtype=np.float64)
    except FloatingPointError as exc:
        raise ValueError("Weighted router utility must be finite") from exc


@dataclass(frozen=True)
class UtilityForest:
    offsets: IntArray
    left: IntArray
    right: IntArray
    feature: IntArray
    threshold: DoubleArray
    value: DoubleArray

    def __post_init__(self) -> None:
        for array in self.arrays().values():
            array.setflags(write=False)

    def arrays(self) -> Mapping[str, IntArray | DoubleArray]:
        return {
            "offsets": self.offsets,
            "left": self.left,
            "right": self.right,
            "feature": self.feature,
            "threshold": self.threshold,
            "value": self.value,
        }

    def validate(self, parameters: RoutedExpertsParameters) -> None:
        count = len(self.left)
        if (
            self.offsets.shape != (parameters.trees + 1,)
            or self.offsets[0] != 0
            or self.offsets[-1] != count
            or np.any(self.offsets[1:] <= self.offsets[:-1])
            or any(
                a.shape != (count,) for a in (self.left, self.right, self.feature, self.threshold)
            )
            or self.value.shape != (count, len(MIXTURE_WEIGHTS))
            or any(a.dtype != np.int64 for a in (self.offsets, self.left, self.right, self.feature))
            or any(
                a.dtype != np.float64 or not np.isfinite(a).all()
                for a in (self.threshold, self.value)
            )
        ):
            raise ValueError("Invalid utility forest arrays")
        if count == parameters.trees:
            # With one node per tree every root must be a leaf.
            if np.any(self.feature != -2) or np.any(self.left != -1) or np.any(self.right != -1):
                raise ValueError("Invalid utility forest tree topology")
            return
        for first, stop in pairwise(self.offsets):
            if stop - first > (1 << (parameters.max_depth + 1)) - 1:
                raise ValueError("Utility forest exceeds its configured depth")
            indices = np.arange(first, stop)
            leaves = self.feature[indices] == -2
            branches = indices[~leaves]
            children = np.r_[self.left[branches], self.right[branches]]
            if (
                np.any(self.left[indices[leaves]] != -1)
                or np.any(self.right[indices[leaves]] != -1)
                or np.any(self.feature[branches] < 0)
                or np.any(self.feature[branches] >= FEATURE_COUNT)
                or np.any(self.left[branches] <= branches)
                or np.any(self.right[branches] <= branches)
                or not np.array_equal(np.sort(children), indices[1:])
            ):
                raise ValueError("Invalid utility forest tree topology")
            depths = np.zeros(stop - first, dtype=np.int64)
            for node in branches:
                depths[self.left[node] - first] = depths[self.right[node] - first] = (
                    depths[node - first] + 1
                )
            if depths.max() > parameters.max_depth:
                raise ValueError("Utility forest paths exceed maximum depth")

    def weight(self, features: DoubleArray) -> np.float64:
        # The fitted sklearn estimator compares float32 inputs with float64 thresholds.
        if features.shape != (FEATURE_COUNT,) or features.dtype.kind not in "iuf":
            raise ValueError("Utility forest requires one real router feature vector")
        with np.errstate(over="ignore"):
            row = features.astype(np.float32, copy=False)
        if not np.isfinite(row).all():
            raise ValueError("Utility forest features must be finite in tree precision")
        nodes = self.offsets[:-1].copy()
        while (moving := self.left[nodes] != -1).any():
            current = nodes[moving]
            goes_left = row[self.feature[current]] <= self.threshold[current]
            nodes[moving] = np.where(goes_left, self.left[current], self.right[current])
        return self._leaf_weight(nodes)

    def _leaf_weight(self, leaves: IntArray) -> np.float64:
        values = np.add.accumulate(self.value[leaves], axis=0)[-1] / len(leaves)
        return np.float64(MIXTURE_WEIGHTS[_TIE_PRIORITY[values[_TIE_PRIORITY].argmax()]])

    def constant_weight(self) -> np.float64 | None:
        # A validated forest has at least one node per tree. A root leaf reads no features.
        if len(self.left) != len(self.offsets) - 1:
            return None
        return self._leaf_weight(self.offsets[:-1])

    def calibration_summary(
        self, instruments: int, parameters: RoutedExpertsParameters
    ) -> RouterCalibration:
        sizes = np.diff(self.offsets)
        split_trees = int(np.count_nonzero(sizes > 1))
        if split_trees:
            # Each binary tree partitions the same instruments among (nodes + 1) / 2
            # leaves. Only an unsplit root may have fewer than min_samples_leaf rows.
            most_leaves = (int(sizes.max()) + 1) // 2
            if most_leaves * parameters.min_samples_leaf > instruments:
                raise ValueError("Router leaves exceed the calibration population")
        # A forest of root leaves returns the same mixture for any feature vector.
        return RouterCalibration(
            calibration_instruments=instruments,
            trees=len(self.offsets) - 1,
            trees_with_splits=split_trees,
            min_samples_leaf=parameters.min_samples_leaf,
            constant_temporal_weight=self.constant_weight(),
        )

    @staticmethod
    def can_split(instruments: int, parameters: RoutedExpertsParameters) -> bool:
        return instruments >= 2 * parameters.min_samples_leaf

    @classmethod
    def _single_leaf(cls, trees: int, value: DoubleArray) -> Self:
        return cls(
            np.arange(trees + 1, dtype=np.int64),
            np.full(trees, -1, dtype=np.int64),
            np.full(trees, -1, dtype=np.int64),
            np.full(trees, -2, dtype=np.int64),
            np.full(trees, -2.0),
            np.repeat(value[None, :], trees, axis=0),
        )

    @classmethod
    def fit(
        cls,
        x: DoubleArray | None,
        y: DoubleArray,
        weights: DoubleArray,
        parameters: RoutedExpertsParameters,
        seed: int,
    ) -> Self:
        if (
            y.ndim != 2
            or not len(y)
            or y.shape[1] != len(MIXTURE_WEIGHTS)
            or weights.shape != (len(y),)
            or (x is not None and x.shape != (len(y), FEATURE_COUNT))
        ):
            raise ValueError(
                "Router training arrays must align on instruments, features and actions"
            )
        features = None
        if x is not None:
            if x.dtype.kind not in "fiu":
                raise ValueError("Router features must be real numbers")
            with np.errstate(over="ignore"):
                features = x.astype(np.float32, copy=False)
            if not np.isfinite(features).all():
                raise ValueError("Router features must be finite in tree precision")
        if (
            any(a.dtype.kind not in "fiu" or not np.isfinite(a).all() for a in (y, weights))
            or not (weights > 0).all()
        ):
            raise ValueError(
                "Router training requires finite observations and positive group weights"
            )
        if not cls.can_split(len(y), parameters):
            # With bootstrap disabled every root sees the same ordered rows.
            return cls._single_leaf(parameters.trees, _weighted_root_value(y, weights))
        if features is None:
            raise ValueError("A router with enough instruments to split requires features")
        if not np.any(y) and weights.max() <= 1:
            # With zero utility for every action each root has zero impurity.
            return cls._single_leaf(parameters.trees, np.zeros(len(MIXTURE_WEIGHTS)))
        from sklearn.ensemble import ExtraTreesRegressor  # type: ignore[import-untyped]

        model = ExtraTreesRegressor(
            n_estimators=parameters.trees,
            max_depth=parameters.max_depth,
            min_samples_leaf=parameters.min_samples_leaf,
            max_features=1.0,
            bootstrap=False,
            random_state=seed % 2**32,
            n_jobs=1,
        ).fit(features, y, sample_weight=weights)
        offsets = [0]
        left: list[IntArray] = []
        right: list[IntArray] = []
        feature: list[IntArray] = []
        thresholds: list[DoubleArray] = []
        values: list[DoubleArray] = []
        for estimator in model.estimators_:
            tree = estimator.tree_
            for arrays, children in ((left, tree.children_left), (right, tree.children_right)):
                arrays.append(np.where(children < 0, -1, children + offsets[-1]))
            feature.append(tree.feature)
            thresholds.append(tree.threshold)
            values.append(tree.value[:, :, 0])
            offsets.append(offsets[-1] + tree.node_count)
        forest = cls(
            np.array(offsets, dtype=np.int64),
            np.concatenate(left),
            np.concatenate(right),
            np.concatenate(feature),
            np.concatenate(thresholds),
            np.concatenate(values),
        )
        forest.validate(parameters)
        return forest

"""Estimate the interval agreement of five possible temporal/segment mixtures."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise
from typing import Self

import numpy as np
from pydantic import Field

from regimex.contracts import StrictModel
from regimex.directions import DIRECTION_NAMES, DirectionSpan
from regimex.evaluation import probabilities_valid
from regimex.exports import ExportObservation
from regimex.features import DoubleArray, IntArray, log_price_changes
from regimex.interval_agreement import matched_iou_sum
from regimex.model_registry import RoutedExpertsParameters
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


def router_features(
    rows: tuple[ExportObservation, ...],
    segment: DoubleArray,
    temporal: DoubleArray,
    *,
    version: RoutedFeatureVersion = RoutedFeatureVersion.LOG_DIFFERENCES,
) -> DoubleArray:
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
        values.extend(np.log1p(1000 * np.quantile(magnitude, [0.25, 0.5, 0.9, 0.99])).tolist())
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
    if np.array_equal(segment, temporal):
        probabilities_valid(segment, len(decoder.observations))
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


@dataclass(frozen=True)
class UtilityForest:
    offsets: IntArray
    left: IntArray
    right: IntArray
    feature: IntArray
    threshold: DoubleArray
    value: DoubleArray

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
            or np.any(np.diff(self.offsets) <= 0)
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
        row = features.astype(np.float32)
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
        split_trees = int(np.count_nonzero(np.diff(self.offsets) > 1))
        if split_trees and instruments < 2 * parameters.min_samples_leaf:
            raise ValueError("Too few calibration instruments for the saved router splits")
        # A forest of root leaves returns the same mixture for any feature vector.
        return RouterCalibration(
            calibration_instruments=instruments,
            trees=len(self.offsets) - 1,
            trees_with_splits=split_trees,
            min_samples_leaf=parameters.min_samples_leaf,
            constant_temporal_weight=self.constant_weight(),
        )

    @classmethod
    def fit(
        cls,
        x: DoubleArray,
        y: DoubleArray,
        weights: DoubleArray,
        parameters: RoutedExpertsParameters,
        seed: int,
    ) -> Self:
        from sklearn.ensemble import ExtraTreesRegressor  # type: ignore[import-untyped]

        model = ExtraTreesRegressor(
            n_estimators=parameters.trees,
            max_depth=parameters.max_depth,
            min_samples_leaf=parameters.min_samples_leaf,
            max_features=1.0,
            random_state=seed % 2**32,
            n_jobs=1,
        ).fit(x, y, sample_weight=weights)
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

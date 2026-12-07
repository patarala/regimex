"""Direction interval matching, point diagnostics, and experiment-level uncertainty."""

import hashlib
import math
from bisect import bisect_left
from collections.abc import Iterator, Sequence
from itertools import pairwise
from typing import Literal, Protocol, cast

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue

from regimex.directions import DIRECTION_NAMES, DirectionSpan
from regimex.features import DoubleArray, IntArray
from regimex.interval_agreement import interval_iou as interval_iou
from regimex.interval_agreement import matched_iou_sum
from regimex.mixed_scores import (
    REFERENCE_SOURCES,
    MixedIntervalScores,
    ReferenceSource,
    SourceIntervalScore,
    interval_macro_f1,
    source_macro_f1,
)
from regimex.model_bundles import CheckpointScores
from regimex.storage import json_bytes

IOU_THRESHOLD = 0.5
STRICT_IOU_THRESHOLD = 0.75
BOUNDARY_TOLERANCE = 4
BOOTSTRAP_SEED = 1729
ExperimentCounts = tuple[IntArray, IntArray, IntArray, IntArray]
type _CountTable = IntArray | NDArray[np.object_]
_POINT_TABLE_INDEX = {name: index for index, name in enumerate((None, *DIRECTION_NAMES))}


class EvaluationSequence(Protocol):
    @property
    def experiment_id(self) -> str: ...

    @property
    def instrument_id(self) -> str: ...

    @property
    def step_count(self) -> int: ...


class IntervalEvaluationData(Protocol):
    """Evaluation references need grid identity and targets, without generator metadata."""

    @property
    def labels(self) -> IntArray: ...

    @property
    def offsets(self) -> IntArray: ...

    @property
    def info(self) -> tuple[EvaluationSequence, ...]: ...

    @property
    def references(self) -> tuple[tuple[DirectionSpan, ...], ...]: ...


def dense_labels(
    intervals: tuple[DirectionSpan, ...], length: int, *, instrument_id: str | None = None
) -> IntArray:
    if not intervals:
        raise ValueError("dense targets require a complete nonempty instrument grid")
    validate_interval_grid(
        intervals, intervals[0].instrument_id if instrument_id is None else instrument_id, length
    )
    # A validated partition writes every element exactly once, including gaps.
    result = np.empty(length, dtype=np.int64)
    for interval in intervals:
        result[interval.start : interval.stop] = _POINT_TABLE_INDEX[interval.direction] - 1
    return result


def probabilities_valid(probabilities: DoubleArray, rows: int) -> None:
    if (
        probabilities.dtype.kind not in "fiu"
        or probabilities.shape != (rows, len(DIRECTION_NAMES))
        or not probabilities.min(initial=1) >= 0
        or not probabilities.max(initial=0) <= 1
    ):
        raise ValueError("invalid class scores")
    # NumPy's three-element row reduction adds from left to right in binary64.
    sideways, growth, decline = probabilities.astype(np.float64, copy=False).T
    if not (np.abs(sideways + growth + decline - 1) <= 1e-6).all():
        raise ValueError("invalid class scores")


def _metrics(counts: IntArray) -> dict[str, JsonValue]:
    per_class: dict[str, JsonValue] = {}
    f1s = []
    for name, (correct, false_positive, false_negative) in zip(
        DIRECTION_NAMES, counts, strict=True
    ):
        true_positive = int(correct)
        positive = true_positive + int(false_positive)
        support = true_positive + int(false_negative)
        precision = true_positive / positive if positive else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * true_positive / (positive + support) if positive + support else 0.0
        f1s.append(f1)
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "predicted": positive,
            "matched": true_positive,
        }
    return {
        "macro_f1": sum(f1s) / len(f1s),
        "per_class": per_class,
        "class_names": list(DIRECTION_NAMES),
        "zero_support_policy": (
            "All three directions remain in macro-F1; undefined class F1 is zero."
        ),
    }


def _point_table(labels: IntArray, predicted: IntArray) -> IntArray:
    """Count (reference, prediction) pairs. Row and column zero represent unavailable steps."""
    if (
        labels.shape != predicted.shape
        or labels.ndim != 1
        or labels.dtype.kind not in "iu"
        or predicted.dtype.kind not in "iu"
    ):
        raise ValueError("metrics require matching one-dimensional target arrays")
    if any(
        values.min(initial=0) < -1 or values.max(initial=0) >= len(DIRECTION_NAMES)
        for values in (labels, predicted)
    ):
        raise ValueError("metric targets must be direction indices or -1 for unavailable")
    width = len(DIRECTION_NAMES) + 1
    bins = labels.astype(np.intp, copy=False) * width
    bins += predicted.astype(np.intp, copy=False)
    bins += width + 1  # Shift each of the two axes by one for the unavailable code.
    return np.bincount(bins, minlength=width * width).reshape(width, width)


def _point_direction_counts(table: IntArray) -> IntArray:
    # Row zero contains unlabeled reference steps and contributes to no class.
    # Column zero still counts as a miss for every observed reference.
    rows = table.tolist()[1:]
    return np.asarray(
        [
            (row[i], sum(col[i] for col in rows) - row[i], sum(row) - row[i])
            for i, row in enumerate(rows, 1)
        ],
        dtype=np.int64,
    )


def _point_counts(labels: IntArray, predicted: IntArray) -> tuple[IntArray, IntArray, IntArray]:
    """Return per-class counts, the labeled confusion matrix and abstentions."""
    table = _point_table(labels, predicted)
    return _point_direction_counts(table), table[1:, 1:], table[1:, 0]


def _point_metrics(table: IntArray) -> dict[str, JsonValue]:
    sample_count = int(table[1:].sum())
    result = _metrics(_point_direction_counts(table))
    result.update(
        {
            "confusion_matrix": cast(JsonValue, table[1:, 1:].tolist()),
            "abstentions_by_class": cast(JsonValue, table[1:, 0].tolist()),
            "sample_count": sample_count,
            "unavailable_reference_count": int(table[0].sum()),
            "defined": sample_count > 0,
        }
    )
    return result


def scores(labels: IntArray, predicted: IntArray) -> dict[str, JsonValue]:
    """Point diagnostics exclude unavailable references and penalize abstention."""
    return _point_metrics(_point_table(labels, predicted))


def _validate_iou_threshold(iou_threshold: float) -> None:
    if isinstance(iou_threshold, (bool, np.bool_)) or not 0 < iou_threshold <= 1:
        raise ValueError("interval IoU threshold must be greater than zero and at most one")


def matched_interval_indices(
    reference: Sequence[DirectionSpan],
    predicted: Sequence[DirectionSpan],
    *,
    iou_threshold: float = IOU_THRESHOLD,
) -> dict[int, int]:
    """Match two ordered, disjoint interval lists for one instrument and direction."""
    _validate_iou_threshold(iou_threshold)
    if iou_threshold == 1:
        # Positive integer endpoints on the supported grid give IoU one
        # exactly when both endpoints agree. Disjoint spans have unique starts.
        spans = {(span.start, span.stop): i for i, span in enumerate(predicted)}
        return {
            i: partner
            for i, span in enumerate(reference)
            if (partner := spans.get((span.start, span.stop))) is not None
        }
    matches: dict[int, int] = {}
    left = right = 0
    while left < len(reference) and right < len(predicted):
        expected, actual = reference[left], predicted[right]
        # Overlaps cannot cross: matching this pair can replace either interval's
        # later match without reducing the maximum number of pairs.
        if interval_iou(expected, actual) >= iou_threshold:
            matches[left] = right
            left += 1
            right += 1
        elif expected.stop <= actual.stop:
            # The earlier end cannot overlap the other list's next item.
            left += 1
        else:
            right += 1
    return matches


def _empty_segment_counts() -> list[list[int]]:
    return [[0, 0, 0] for _ in DIRECTION_NAMES]


def _add_direction_counts(
    row: list[int],
    expected: list[DirectionSpan],
    actual: list[DirectionSpan],
    threshold: float,
    single_iou: float | None,
) -> None:
    matched = (
        int(single_iou >= threshold)
        if single_iou is not None
        else len(matched_interval_indices(expected, actual, iou_threshold=threshold))
    )
    row[0] += matched
    row[1] += len(actual) - matched
    row[2] += len(expected) - matched


def _add_segment_counts(
    counts: list[list[int]],
    reference: tuple[DirectionSpan, ...],
    predicted: tuple[DirectionSpan, ...],
    *,
    iou_threshold: float = IOU_THRESHOLD,
    overlap: DoubleArray | None = None,
    strict_counts: list[list[int]] | None = None,
) -> None:
    """Add one sequence's matches and the requested diagnostics to their respective totals."""
    _validate_iou_threshold(iou_threshold)
    if len(reference) == len(predicted) and all(
        a.start == b.start and a.stop == b.stop for a, b in zip(reference, predicted, strict=True)
    ):
        # Aligned disjoint spans overlap only their opposite number, with IoU one.
        aligned = _empty_segment_counts()
        for a, b in zip(reference, predicted, strict=True):
            if a.direction == b.direction:
                if a.direction is not None:
                    aligned[_POINT_TABLE_INDEX[a.direction] - 1][0] += 1
            else:
                if a.direction is not None:
                    aligned[_POINT_TABLE_INDEX[a.direction] - 1][2] += 1
                if b.direction is not None:
                    aligned[_POINT_TABLE_INDEX[b.direction] - 1][1] += 1
        for direction, row in enumerate(aligned):
            for column, value in enumerate(row):
                counts[direction][column] += value
                if strict_counts is not None:
                    strict_counts[direction][column] += value
            if overlap is not None:
                overlap[direction] += row[0]
        return
    for direction, (expected, actual) in enumerate(_intervals_by_direction(reference, predicted)):
        if not expected and not actual:
            continue
        # With at most one possible pair, the best IoU determines every threshold count.
        single_iou = (
            matched_iou_sum(expected, actual) if len(expected) <= 1 or len(actual) <= 1 else None
        )
        _add_direction_counts(counts[direction], expected, actual, iou_threshold, single_iou)
        if strict_counts is not None:
            _add_direction_counts(
                strict_counts[direction], expected, actual, STRICT_IOU_THRESHOLD, single_iou
            )
        if overlap is not None:
            overlap[direction] += (
                single_iou if single_iou is not None else matched_iou_sum(expected, actual)
            )


def _segment_counts(
    reference: tuple[DirectionSpan, ...],
    predicted: tuple[DirectionSpan, ...],
    *,
    iou_threshold: float = IOU_THRESHOLD,
    overlap: DoubleArray | None = None,
    strict_counts: IntArray | list[list[int]] | None = None,
) -> IntArray:
    """Return one sequence's count table for reports and offline evaluation scripts."""
    counts = _empty_segment_counts()
    strict = _empty_segment_counts() if isinstance(strict_counts, np.ndarray) else strict_counts
    _add_segment_counts(
        counts,
        reference,
        predicted,
        iou_threshold=iou_threshold,
        overlap=overlap,
        strict_counts=strict,
    )
    if isinstance(strict_counts, np.ndarray):
        strict_counts += np.asarray(strict, dtype=np.int64)
    return np.asarray(counts, dtype=np.int64)


def _intervals_by_direction(
    reference: Sequence[DirectionSpan], predicted: Sequence[DirectionSpan]
) -> Iterator[tuple[list[DirectionSpan], list[DirectionSpan]]]:
    groups: dict[str, tuple[list[DirectionSpan], list[DirectionSpan]]] = {
        name: ([], []) for name in DIRECTION_NAMES
    }
    for span in reference:
        if span.direction is not None:
            groups[span.direction][0].append(span)
    for span in predicted:
        if span.direction is not None:
            groups[span.direction][1].append(span)
    return iter(groups.values())


def _interval_agreement(overlap: DoubleArray, counts: IntArray) -> dict[str, JsonValue]:
    # Each matched interval appears once in the reference and once in the predictions.
    totals = 2 * counts[:, 0] + counts[:, 1] + counts[:, 2]
    scores = np.divide(2 * overlap, totals, out=np.zeros_like(overlap), where=totals > 0)
    return {
        "macro": float(scores.mean()),
        "defined": bool(totals.any()),
        "per_class": dict(zip(DIRECTION_NAMES, map(float, scores), strict=True)),
    }


def _aligned_sequences(
    references: tuple[tuple[DirectionSpan, ...], ...],
    predictions: tuple[tuple[DirectionSpan, ...], ...],
) -> Iterator[tuple[tuple[DirectionSpan, ...], tuple[DirectionSpan, ...]]]:
    if not references:
        raise ValueError("Checkpoint scoring requires at least one instrument sequence")
    for reference, predicted in zip(references, predictions, strict=True):
        if not reference:
            raise ValueError("Checkpoint scoring requires complete reference grids")
        instrument, steps = reference[0].instrument_id, reference[-1].stop
        validate_interval_grid(reference, instrument, steps)
        validate_interval_grid(predicted, instrument, steps)
        yield reference, predicted


def segment_macro_f1(
    references: tuple[tuple[DirectionSpan, ...], ...],
    predictions: tuple[tuple[DirectionSpan, ...], ...],
    *,
    iou_threshold: float = IOU_THRESHOLD,
) -> float:
    """Score complete decoded sequences using the pooled counts from the full report."""
    counts = _empty_segment_counts()
    for reference, predicted in _aligned_sequences(references, predictions):
        _add_segment_counts(counts, reference, predicted, iou_threshold=iou_threshold)
    return interval_macro_f1(counts)


def segment_checkpoint_scores(
    references: tuple[tuple[DirectionSpan, ...], ...],
    predictions: tuple[tuple[DirectionSpan, ...], ...],
) -> CheckpointScores:
    """Pool decoded intervals across the validation set for both checkpoint measurements."""
    counts = _empty_segment_counts()
    overlap = np.zeros(len(DIRECTION_NAMES), dtype=np.float64)
    for reference, predicted in _aligned_sequences(references, predictions):
        _add_segment_counts(counts, reference, predicted, overlap=overlap)
    agreement = _interval_agreement(overlap, np.asarray(counts, dtype=np.int64))
    return CheckpointScores(
        validation_segment_macro_f1=interval_macro_f1(counts),
        validation_interval_agreement=cast(float, agreement["macro"])
        if agreement["defined"]
        else None,
    )


class MixedIntervalEvaluator:
    """Pool interval counts within each reference source before weighting the two F1 scores."""

    def __init__(self, sources: tuple[ReferenceSource, ...], group_ids: tuple[str, ...]) -> None:
        self.sources = sources
        self.group_ids = group_ids
        self.source_by_group: dict[str, ReferenceSource] = {}
        for source, group in zip(sources, group_ids, strict=True):
            if self.source_by_group.setdefault(group, source) != source:
                raise ValueError("An evaluation experiment cannot use two reference sources.")
        self.group_counts = {
            source: sum(value == source for value in self.source_by_group.values())
            for source in REFERENCE_SOURCES
        }

    def measure(
        self,
        references: tuple[tuple[DirectionSpan, ...], ...],
        predictions: tuple[tuple[DirectionSpan, ...], ...],
        *,
        with_agreement: bool = False,
    ) -> tuple[MixedIntervalScores, float | None]:
        totals = {source: _empty_segment_counts() for source in REFERENCE_SOURCES}
        overlap = np.zeros(len(DIRECTION_NAMES), dtype=np.float64) if with_agreement else None
        for source, (reference, predicted) in zip(
            self.sources, _aligned_sequences(references, predictions), strict=True
        ):
            _add_segment_counts(totals[source], reference, predicted, overlap=overlap)
        counts = {source: np.asarray(table, dtype=np.int64) for source, table in totals.items()}
        agreement = (
            _interval_agreement(overlap, counts["simulator"] + counts["known_direction"])
            if overlap is not None
            else None
        )
        return self.summarize(counts), cast(float, agreement["macro"]) if agreement and agreement[
            "defined"
        ] else None

    def summarize(self, counts: dict[ReferenceSource, IntArray]) -> MixedIntervalScores:
        def source_score(source: ReferenceSource) -> SourceIntervalScore | None:
            if not self.group_counts[source]:
                return None
            return SourceIntervalScore(
                group_count=self.group_counts[source],
                interval_macro_f1=source_macro_f1(counts[source].tolist()),
            )

        simulator, known = source_score("simulator"), source_score("known_direction")
        return MixedIntervalScores(
            simulator=simulator,
            known_direction=known,
            pooled_macro_f1=interval_macro_f1(
                (counts["simulator"] + counts["known_direction"]).tolist()
            ),
            equal_source_macro_f1=(simulator.interval_macro_f1 + known.interval_macro_f1) / 2
            if simulator
            and simulator.interval_macro_f1 is not None
            and known
            and known.interval_macro_f1 is not None
            else None,
        )


def _boundaries(intervals: tuple[DirectionSpan, ...]) -> list[int]:
    return [
        right.start
        for left, right in pairwise(intervals)
        if left.direction is not None and right.direction is not None
    ]


def _boundary_matches(reference: list[int], predicted: list[int]) -> int:
    if not reference or not predicted:
        return 0
    if reference == predicted:
        return len(reference)
    if (
        reference[-1] + BOUNDARY_TOLERANCE < predicted[0]
        or predicted[-1] + BOUNDARY_TOLERANCE < reference[0]
    ):
        return 0
    left = right = matched = 0
    while left < len(reference) and right < len(predicted):
        difference = reference[left] - predicted[right]
        if abs(difference) <= BOUNDARY_TOLERANCE:
            matched += 1
            left += 1
            right += 1
        elif difference < 0:
            left += 1
        else:
            right += 1
    return matched


def _aligned_lags(reference: list[int], predicted: list[int]) -> list[int]:
    """Pair as many transitions as possible, then minimize total absolute lag without a cutoff.

    Transitions supplied here have the same type and common available block.
    An optimal absolute-distance assignment can be ordered without crossings.
    Every transition in the shorter list therefore gets a pair.
    """
    if not reference or not predicted:
        return []
    if len(reference) == len(predicted):
        # Pairing every transition in order is the only full ordered assignment.
        return [b - a for a, b in zip(reference, predicted, strict=True)]
    if len(reference) < len(predicted):
        shorter, longer, sign = reference, predicted, 1
    else:
        shorter, longer, sign = predicted, reference, -1

    # Distinct nearest neighbors attain every pair's minimum cost simultaneously.
    # Prefer the later neighbor on a tie, as in the ordered assignment below.
    nearest_lags = []
    previous = -1
    surplus = len(longer) - len(shorter)
    for row, step in enumerate(shorter):
        # Earlier/later steps need room for distinct partners on either side.
        end = row + surplus + 1
        index = bisect_left(longer, step, row, end)
        if index == end or (index > row and step - longer[index - 1] < longer[index] - step):
            index -= 1
        if index <= previous:
            break
        nearest_lags.append(sign * (longer[index] - step))
        previous = index
    else:
        return nearest_lags

    if surplus == 1:
        # Moving the only skipped position changes one pair. On a tie the
        # earliest skip uses later partners, as in the general traceback.
        skip = cost = minimum = 0
        for row, step in enumerate(shorter):
            cost += abs(longer[row] - step) - abs(longer[row + 1] - step)
            if cost < minimum:
                minimum, skip = cost, row + 1
        return [sign * (longer[i + (i >= skip)] - step) for i, step in enumerate(shorter)]

    steps = np.asarray(longer, dtype=np.int64)
    best = np.zeros(surplus + 1, dtype=np.int64)
    paired = np.empty((len(shorter), surplus + 1), dtype=np.bool_)
    for index, step in enumerate(shorter):
        # Column k allows k skips in the longer prefix. Either pair its last
        # step here or skip it and keep the best cost from an earlier column.
        costs = best + np.abs(steps[index : index + surplus + 1] - step)
        best = np.minimum.accumulate(costs)
        paired[index] = costs == best  # Prefer the latest pair on equal cost.
    lags = []
    skipped = surplus
    for index in reversed(range(len(shorter))):
        while not paired[index, skipped]:
            skipped -= 1
        lags.append(sign * (longer[index + skipped] - shorter[index]))
    return list(reversed(lags))


def _interval_diagnostics(
    reference: tuple[DirectionSpan, ...], predicted: tuple[DirectionSpan, ...]
) -> tuple[IntArray, IntArray, list[int]]:
    """Count steps and typed transitions on two complete partitions of the same grid."""
    width = len(_POINT_TABLE_INDEX)
    table = [[0] * width for _ in range(width)]
    if len(reference) == 1 or len(predicted) == 1:
        fixed_reference = len(reference) == 1
        fixed, changing = (
            (reference[0], predicted) if fixed_reference else (predicted[0], reference)
        )
        fixed_class = _POINT_TABLE_INDEX[fixed.direction]
        previous_class = changes = 0
        for span in changing:
            index = _POINT_TABLE_INDEX[span.direction]
            row, col = (fixed_class, index) if fixed_reference else (index, fixed_class)
            table[row][col] += span.stop - span.start
            if previous_class and index and previous_class != index:
                changes += 1
            previous_class = index
        unmatched = [0, changes, 0] if fixed_reference else [0, 0, changes]
        return np.asarray(table, dtype=np.int64), np.asarray(unmatched, dtype=np.int64), []
    reference_transitions: dict[tuple[int, int, int], list[int]] = {}
    predicted_transitions: dict[tuple[int, int, int], list[int]] = {}
    reference_total = predicted_total = 0
    left = right = start = ended_gaps = 0
    previous_row = previous_column = 0
    while left < len(reference):
        expected, actual = reference[left], predicted[right]
        stop = min(expected.stop, actual.stop)
        row = _POINT_TABLE_INDEX[expected.direction]
        column = _POINT_TABLE_INDEX[actual.direction]
        table[row][column] += stop - start

        # A transition can be aligned only when both sides classify both adjacent steps.
        # All eligible transitions between the same gaps share the count of earlier gap ends.
        common = previous_row and previous_column and row and column
        if row != previous_row and previous_row and row:
            reference_total += 1
            if common:
                reference_transitions.setdefault((ended_gaps, previous_row, row), []).append(start)
        if column != previous_column and previous_column and column:
            predicted_total += 1
            if common:
                predicted_transitions.setdefault((ended_gaps, previous_column, column), []).append(
                    start
                )
        if expected.stop == stop:
            left += 1
            if not row:
                ended_gaps += 1
        if actual.stop == stop:
            right += 1
            if not column:
                ended_gaps += 1
        start = stop
        previous_row, previous_column = row, column

    matched = 0
    lags = []
    for group, expected_steps in reference_transitions.items():
        actual_steps = predicted_transitions.get(group)
        if actual_steps:
            matched += _boundary_matches(expected_steps, actual_steps)
            lags.extend(_aligned_lags(expected_steps, actual_steps))
    typed = np.asarray(
        [matched, predicted_total - matched, reference_total - matched], dtype=np.int64
    )
    return np.asarray(table, dtype=np.int64), typed, lags


def lag_summary(lags: list[int]) -> dict[str, JsonValue]:
    """Positive lag means that the predicted transition occurs later."""
    low, high = (min(lags), max(lags)) if lags else (None, None)
    if low == high and (low is None or abs(low) * len(lags) <= 2**53):
        mean = median = float(low) if low is not None else None
        absolute_mean = p90 = abs(mean) if mean is not None else None
        early = len(lags) if low is not None and low < 0 else 0
        late = len(lags) if low is not None and low > 0 else 0
    else:
        values = np.asarray(lags)
        absolute = np.abs(values)
        mean, median = float(np.mean(values)), float(np.median(values))
        absolute_mean, p90 = float(np.mean(absolute)), float(np.quantile(absolute, 0.9))
        early, late = int(np.count_nonzero(values < 0)), int(np.count_nonzero(values > 0))
    return {
        "count": len(lags),
        "mean_steps": mean,
        "median_steps": median,
        "mean_absolute_steps": absolute_mean,
        "p90_absolute_steps": p90,
        "minimum_steps": low,
        "maximum_steps": high,
        "early_count": early,
        "on_time_count": len(lags) - early - late,
        "late_count": late,
    }


def _typed_summary(counts: IntArray, lags: list[int]) -> dict[str, JsonValue]:
    matched, false_positive, false_negative = (int(value) for value in counts)
    reference, predicted = matched + false_negative, matched + false_positive
    return {
        "tolerance_steps": BOUNDARY_TOLERANCE,
        "precision": matched / predicted if predicted else 0.0,
        "recall": matched / reference if reference else 0.0,
        "f1": _boundary_score(counts),
        "matched": matched,
        "reference_count": reference,
        "predicted_count": predicted,
        "defined": bool(reference + predicted),
        "definition": (
            "Direction changes with identical before/after classes in a common available block."
        ),
        "alignment": {
            "method": (
                "Without a distance cutoff: maximum paired count, then minimum total absolute lag, "
                "independently within each transition type and common available block."
            ),
            "matched": len(lags),
            "unmatched_reference_count": reference - len(lags),
            "unmatched_prediction_count": predicted - len(lags),
            "signed_lag_steps": lag_summary(lags),
            "sign": "predicted_step - reference_step; positive means later",
            "limitation": (
                "Timing describes paired transitions only; unmatched counts remain separate. "
                "Distant pairs may represent distinct missing and extra events, "
                "so this alignment does not establish a pure timing error."
            ),
        },
    }


def validate_interval_grid(
    intervals: tuple[DirectionSpan, ...], instrument_id: str, length: int
) -> None:
    if isinstance(length, bool) or not isinstance(length, (int, np.integer)) or length < 1:
        raise ValueError("evaluation requires a positive integer grid length")
    previous = 0
    for interval in intervals:
        if (
            interval.instrument_id != instrument_id
            or interval.start != previous
            or not interval.start < interval.stop <= length
        ):
            raise ValueError(
                "evaluation intervals must cover their instrument without overlaps or gaps"
            )
        previous = interval.stop
    if previous != length:
        raise ValueError("evaluation intervals must cover the full sequence")


def _length_summary(lengths: list[int]) -> dict[str, JsonValue]:
    low, high = (min(lengths), max(lengths)) if lengths else (None, None)
    if low == high:
        middle = float(low) if low is not None else None
        short = float(low <= 2) if low is not None else None
    else:
        middle = float(np.median(lengths))
        short = sum(length <= 2 for length in lengths) / len(lengths)
    return {
        "interval_count": len(lengths),
        "minimum_steps": low,
        "median_steps": middle,
        "maximum_steps": high,
        "one_or_two_step_fraction": short,
    }


def point_macro_f1_from_counts(counts: IntArray | list[list[int]]) -> float:
    """Return NaN without labeled steps. An all-abstaining prediction can score zero."""
    rows = counts.tolist() if isinstance(counts, np.ndarray) else counts
    return interval_macro_f1(rows) if any(tp or fn for tp, _, fn in rows) else math.nan


def _experiment_rows(identifiers: list[str], *models: dict[str, ExperimentCounts]) -> _CountTable:
    directions = len(DIRECTION_NAMES)
    rows = np.empty((len(identifiers), len(models), 2 * directions + 2, 3), dtype=np.int64)
    for index, model in enumerate(models):
        for row, identifier in zip(rows[:, index], identifiers, strict=True):
            segment, point, boundary, typed = model[identifier]
            row[:directions] = segment
            row[directions:-2] = point
            row[-2] = boundary
            row[-1] = typed
    # A draw can repeat the largest count once per experiment. Reference support
    # also adds two counts, even when the population contains a single experiment.
    if int(rows.max()) > np.iinfo(np.int64).max // max(2, len(rows)):
        return rows.astype(object)
    return rows


def _resampled_counts(
    counts: _CountTable,
    draws: int,
    rng: np.random.Generator,
    index_samples: Iterator[list[int]] | None = None,
) -> Iterator[_CountTable]:
    """Pool all metrics (and, for paired draws, both models) by experiment multiplicity."""
    size = len(counts)
    flat = counts.reshape(size, -1)
    # Each draw pools one count per sampled experiment. When its upper bound
    # fits in binary64, every nonnegative product and partial sum is exact.
    # Larger counts retain integer arithmetic, including Python integers.
    exact_float = (
        flat.dtype == np.int64 and int(flat.min()) >= 0 and max(1, int(flat.max())) <= 2**53 // size
    )
    float_counts = flat.astype(np.float64) if exact_float else None
    # Bound the index and multiplicity tables. Even a single very large draw
    # needs one multiplicity per experiment in addition to the sampled indices.
    batch_size = min(256, max(1, 16_384 // size))
    for start in range(0, draws, batch_size):
        batch = min(batch_size, draws - start)
        if index_samples is None:
            indices = rng.integers(0, size, size=(batch, size))
        else:
            indices = np.empty((batch, size), dtype=np.int64)
            for row in indices:
                sample = next(index_samples, None)
                if (
                    sample is None
                    or len(sample) != size
                    or any(type(i) is not int or not 0 <= i < size for i in sample)
                ):
                    raise ValueError("A paired bootstrap draw needs one valid index per experiment")
                row[:] = sample
        indices += np.arange(batch)[:, None] * size
        weights = np.bincount(indices.ravel(), minlength=batch * size).reshape(batch, size)
        if float_counts is None:
            pooled = weights @ flat
        else:
            pooled = (weights @ float_counts).astype(np.int64)
        yield pooled.reshape(batch, *counts.shape[1:])


def _bootstrap_scores(rows: _CountTable) -> DoubleArray:
    """Score each pooled table with the same integer ratios as the recorded metrics."""
    directions = len(DIRECTION_NAMES)
    # Up through 2**53 the integer operands of each division are exact in
    # binary64. Above that bound, Python integer division rounds the ratio once.
    if rows.dtype != object and int(rows.max(initial=0)) > 2**53 // 4:
        rows = rows.astype(object)
    tp, fp, fn = rows.transpose(2, 0, 1)
    numerator = 2 * tp
    denominator = numerator + fp + fn
    ratios = (numerator / np.maximum(denominator, 1)).astype(np.float64, copy=False)

    scores = np.empty((len(rows), 4), dtype=np.float64)
    # Match the compensated Python sum in interval_macro_f1, even on ties
    # between models that differ only by a last-bit rounding error.
    scores[:, 0] = [sum(row) / directions for row in ratios[:, :directions].tolist()]
    scores[:, 1] = [sum(row) / directions for row in ratios[:, directions:-2].tolist()]
    has_reference = np.any((tp[:, directions:-2] != 0) | (fn[:, directions:-2] != 0), axis=1)
    scores[~has_reference, 1] = np.nan
    scores[:, 2:] = np.where(denominator[:, -2:] != 0, ratios[:, -2:], np.nan)
    return scores


def _draw_invariant(counts: _CountTable) -> bool:
    """Whether every nonempty sample has the first experiment's four scores."""
    tp, fp, fn = counts.transpose(2, 0, 1)
    if np.any((tp != 0) != (tp[0] != 0)) or int(counts.min()) < 0:
        return False
    # F1 depends only on the ratio between hits and total errors. Equal
    # ratios are preserved by summing any multiset of experiment counts.
    # Cross products are bounded by twice the largest count squared.
    if counts.dtype != object and int(counts.max()) >= 2**31:
        tp, fp, fn = counts.astype(object).transpose(2, 0, 1)
    errors = fp + fn
    if np.any(tp * errors[0] != tp[0] * errors):
        return False
    point = slice(len(DIRECTION_NAMES), -2)
    has_labels = np.any((tp[:, point] != 0) | (fn[:, point] != 0), axis=1)
    has_boundaries = (tp[:, -2:] != 0) | (errors[:, -2:] != 0)
    return bool(np.all(has_labels == has_labels[0]) and np.all(has_boundaries == has_boundaries[0]))


def _bootstrap(
    grouped: dict[str, ExperimentCounts], repetitions: int, *, keep_segment_draws: bool = False
) -> dict[str, JsonValue] | None:
    if type(repetitions) is not int or repetitions < 0:
        raise ValueError("bootstrap repetitions must be a nonnegative integer")
    if repetitions == 0:
        return None
    identifiers = sorted(grouped)
    if not identifiers:
        raise ValueError("bootstrap requires at least one experiment")
    metadata: dict[str, JsonValue] = {
        "method": "Whole experiments sampled with replacement, including all their instruments.",
        "seed": BOOTSTRAP_SEED,
        "repetitions": repetitions,
        "confidence_level": 0.95,
        "experiment_count": len(identifiers),
    }
    if len(identifiers) == 1:
        return {
            **metadata,
            "segment_macro_f1_percentile_interval": None,
            "point_macro_f1_percentile_interval": None,
            "point_macro_f1_undefined_draws": 0,
            "boundary_f1_percentile_interval": None,
            "typed_boundary_f1_percentile_interval": None,
            "boundary_f1_undefined_draws": 0,
            "typed_boundary_f1_undefined_draws": 0,
            "limitation": "A sampling interval requires at least two independent experiments.",
        }
    counts = _experiment_rows(identifiers, grouped)[:, 0]
    if repetitions > 1 and _draw_invariant(counts):
        draws = _bootstrap_scores(counts[:1])
        multiplicity = repetitions
    else:
        rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
        draws = np.concatenate(
            [_bootstrap_scores(pool) for pool in _resampled_counts(counts, repetitions, rng)]
        )
        multiplicity = 1
    segment_values = draws[:, 0]
    limits = (
        np.stack((draws[0], draws[0]))
        if len(draws) == 1
        else np.quantile(draws, (0.025, 0.975), axis=0)
    ).T.tolist()
    undefined_point, undefined_boundary, undefined_typed = (
        int(count) * multiplicity for count in np.isnan(draws[:, 1:]).sum(axis=0)
    )
    return {
        **metadata,
        **(
            {
                "segment_draws_pcg64": cast(
                    JsonValue,
                    segment_values.tolist()
                    if multiplicity == 1
                    else [float(segment_values[0])] * multiplicity,
                )
            }
            if keep_segment_draws
            else {}
        ),
        "segment_macro_f1_percentile_interval": limits[0],
        "point_macro_f1_undefined_draws": undefined_point,
        "point_macro_f1_percentile_interval": None if undefined_point else limits[1],
        "boundary_f1_percentile_interval": None if undefined_boundary else limits[2],
        "typed_boundary_f1_percentile_interval": None if undefined_typed else limits[3],
        "boundary_f1_undefined_draws": undefined_boundary,
        "typed_boundary_f1_undefined_draws": undefined_typed,
        "limitation": (
            "Intervals quantify experiment sampling variation, "
            "not label correctness or simulator transfer."
        ),
    }


def _boundary_score(counts: IntArray | list[int], *, undefined: float = 0.0) -> float:
    matched, false_positive, false_negative = (int(value) for value in counts)
    denominator = 2 * matched + false_positive + false_negative
    return 2 * matched / denominator if denominator else undefined


def paired_bootstrap(
    reference: dict[str, ExperimentCounts],
    candidate: dict[str, ExperimentCounts],
    *,
    repetitions: int,
    seed: int = BOOTSTRAP_SEED,
    index_samples: Iterator[list[int]] | None = None,
) -> dict[str, JsonValue]:
    """Compare aggregate-count scores using identical resampled experiments."""
    if (
        not reference
        or reference.keys() != candidate.keys()
        or type(repetitions) is not int
        or repetitions < 1
    ):
        raise ValueError("paired comparison requires aligned experiments and positive repetitions")
    identifiers = sorted(reference)
    for identifier in identifiers:
        if len(reference[identifier]) != 4 or len(candidate[identifier]) != 4:
            raise ValueError("paired comparison requires four count arrays per experiment")
        for index, (left, right) in enumerate(
            zip(reference[identifier], candidate[identifier], strict=True)
        ):
            shape = (3, 3) if index < 2 else (3,)
            if any(values.dtype != np.int64 or values.shape != shape for values in (left, right)):
                raise ValueError("paired comparison requires nonnegative integer counts")
    counts = _experiment_rows(identifiers, reference, candidate)
    if (counts < 0).any():
        raise ValueError("paired comparison requires nonnegative integer counts")
    first, second = counts[:, 0], counts[:, 1]
    if not np.array_equal(first[..., 0] + first[..., 2], second[..., 0] + second[..., 2]):
        raise ValueError("paired comparison reference populations differ")

    def differences(pooled: _CountTable) -> DoubleArray:
        # Keep each model's rows adjacent when scoring a pooled experiment sample.
        scores = _bootstrap_scores(pooled.reshape(-1, *counts.shape[2:])).reshape(-1, 2, 4)
        return scores[:, 1] - scores[:, 0]

    rng = np.random.Generator(np.random.PCG64(seed))
    draws = repetitions if len(identifiers) > 1 else 0
    by_experiment = differences(counts)
    # Identical models have zero delta on every defined draw. A metric whose
    # support status is the same in every experiment keeps it under resampling.
    # An explicit iterator still needs all its indices checked.
    if (
        draws
        and index_samples is None
        and np.array_equal(first, second)
        and np.all(np.isnan(by_experiment) == np.isnan(by_experiment[0]))
    ):
        samples = np.broadcast_to(by_experiment[0], (draws, 4))
    elif draws:
        samples = np.concatenate(
            [differences(pool) for pool in _resampled_counts(counts, draws, rng, index_samples)]
        )
    else:
        samples = np.empty((0, 4))
    pooled = differences(counts.sum(axis=0, keepdims=True))[0]
    metrics: dict[str, JsonValue] = {}
    for index, name in enumerate(
        ("segment_macro_f1", "point_macro_f1", "boundary_f1", "typed_boundary_f1")
    ):
        changes = by_experiment[:, index]
        values = samples[:, index]
        # A reflected lower quantile makes swapping models exactly negate the interval.
        interval = (
            [float(np.quantile(values, 0.025)), -float(np.quantile(-values, 0.025))]
            if draws and np.isfinite(values).all()
            else None
        )
        delta = float(pooled[index])
        metrics[name] = {
            "delta": delta if math.isfinite(delta) else None,
            "undefined_draws": int(np.isnan(values).sum()),
            "undefined_experiments": int(np.isnan(changes).sum()),
            "percentile_interval": cast(JsonValue, interval),
            "improved_experiments": int(np.count_nonzero(changes > 0)),
            "tied_experiments": int(np.count_nonzero(changes == 0)),
            "worse_experiments": int(np.count_nonzero(changes < 0)),
        }
    return {
        "method": (
            "Paired whole-experiment bootstrap; all instruments stay together and both models "
            "use the same sampled identities."
        ),
        "seed": seed,
        "repetitions": repetitions,
        "confidence_level": 0.95,
        "experiment_count": len(identifiers),
        "metrics": metrics,
        "limitation": "A sampling interval requires at least two independent experiments."
        if not draws
        else (
            "Sampling uncertainty conditional on these models and references; "
            "not independent label accuracy, training-seed variation "
            "or model-selection uncertainty. "
            "Reusing checkpoint-selection data limits inference about unseen experiments. "
            "Deltas aggregate counts, not experiment-level F1 averages."
        ),
    }


def _reference_grid_sha256(sequences: IntervalEvaluationData, indices: list[int]) -> str:
    grid = []
    for index in sorted(indices, key=lambda i: sequences.info[i].instrument_id):
        info = sequences.info[index]
        grid.append(
            {
                "instrument_id": info.instrument_id,
                "step_count": info.step_count,
                "intervals": [
                    {
                        "start": item.start,
                        "stop": item.stop,
                        "direction": item.direction.value if item.direction is not None else None,
                        "status": item.status,
                    }
                    for item in sequences.references[index]
                ],
            }
        )
    return hashlib.sha256(json_bytes(grid)).hexdigest()


def report(
    sequences: IntervalEvaluationData,
    predictions: tuple[tuple[DirectionSpan, ...], ...],
    reference_kind: Literal["automatic", "human"] = "automatic",
    bootstrap_repetitions: int = 200,
    *,
    keep_segment_draws: bool = False,
    mixed: MixedIntervalEvaluator | None = None,
    equal_source_primary: bool = True,
) -> dict[str, JsonValue]:
    """Score complete intervals; model scores or reference boundaries are not inputs."""
    if reference_kind not in {"automatic", "human"}:
        raise ValueError("unknown reference kind")
    if (
        len(predictions) != len(sequences.info)
        or len(sequences.references) != len(sequences.info)
        or sequences.offsets.dtype.kind not in "iu"
        or sequences.labels.ndim != 1
        or sequences.labels.dtype.kind not in "iu"
        or sequences.offsets.shape != (len(sequences.info) + 1,)
        or sequences.offsets[0] != 0
        or sequences.offsets[-1] != len(sequences.labels)
        or not len(sequences.info)
    ):
        raise ValueError("evaluation requires matching complete sequences and references")
    if len({(info.experiment_id, info.instrument_id) for info in sequences.info}) != len(
        sequences.info
    ):
        raise ValueError("evaluation cannot repeat an experiment/instrument sequence")
    if mixed is not None and mixed.group_ids != tuple(
        info.experiment_id for info in sequences.info
    ):
        raise ValueError("Mixed source assignments must align with the evaluation sequences")
    grouped: dict[str, ExperimentCounts] = {}
    grouped_lags: dict[str, list[int]] = {}
    sequence_indices: dict[str, list[int]] = {}
    segment_total = np.zeros((len(DIRECTION_NAMES), 3), dtype=np.int64)
    strict_segment_total = _empty_segment_counts()
    overlap = np.zeros(len(DIRECTION_NAMES), dtype=np.float64)
    point_total = np.zeros((len(DIRECTION_NAMES) + 1, len(DIRECTION_NAMES) + 1), dtype=np.int64)
    reference_lengths: list[int] = []
    predicted_lengths: list[int] = []
    boundary_correct = boundary_reference = boundary_predicted = 0
    for index, (info, reference, predicted) in enumerate(
        zip(sequences.info, sequences.references, predictions, strict=True)
    ):
        start, stop = int(sequences.offsets[index]), int(sequences.offsets[index + 1])
        if stop - start != info.step_count:
            raise ValueError("evaluation sequence lengths disagree with metadata")
        labels = dense_labels(reference, info.step_count, instrument_id=info.instrument_id)
        if not np.array_equal(labels, sequences.labels[start:stop]):
            raise ValueError("evaluation references disagree with dense targets")
        validate_interval_grid(predicted, info.instrument_id, info.step_count)
        segment_counts = _segment_counts(
            reference, predicted, overlap=overlap, strict_counts=strict_segment_total
        )
        point_table, typed_counts, lags = _interval_diagnostics(reference, predicted)
        point_total += point_table
        point_counts = _point_direction_counts(point_table)
        expected_boundaries = _boundaries(reference)
        actual_boundaries = _boundaries(predicted)
        matched = _boundary_matches(expected_boundaries, actual_boundaries)
        boundary_counts = np.asarray(
            [matched, len(actual_boundaries) - matched, len(expected_boundaries) - matched],
            dtype=np.int64,
        )
        grouped_lags.setdefault(info.experiment_id, []).extend(lags)
        sequence_indices.setdefault(info.experiment_id, []).append(index)
        segment_total += segment_counts
        if info.experiment_id in grouped:
            previous_segments, previous_points, previous_boundaries, previous_typed = grouped[
                info.experiment_id
            ]
            grouped[info.experiment_id] = (
                previous_segments + segment_counts,
                previous_points + point_counts,
                previous_boundaries + boundary_counts,
                previous_typed + typed_counts,
            )
        else:
            grouped[info.experiment_id] = (
                segment_counts,
                point_counts,
                boundary_counts,
                typed_counts,
            )
        reference_lengths.extend(
            item.stop - item.start for item in reference if item.direction is not None
        )
        predicted_lengths.extend(
            item.stop - item.start for item in predicted if item.direction is not None
        )
        boundary_correct += matched
        boundary_reference += len(expected_boundaries)
        boundary_predicted += len(actual_boundaries)
    point_metrics = _point_metrics(point_total)
    segment_metrics = _metrics(segment_total)
    segment_metrics["iou_threshold"] = IOU_THRESHOLD
    segment_metrics["matching"] = (
        "Maximum-cardinality one-to-one matching within experiment, instrument and direction."
    )
    eligible_count = int(point_total[1:, :].sum())
    predicted_count = int(point_total[:, 1:].sum())
    covered_count = int(point_total[1:, 1:].sum())
    boundary_denominator = boundary_reference + boundary_predicted
    result: dict[str, JsonValue] = {
        "evaluation_version": "2.5",
        "reference_kind": reference_kind,
        "reference_limitation": (
            "Agreement with automatic observation rules; "
            "not independent human accuracy or external simulator transfer."
            if reference_kind == "automatic"
            else "Agreement with explicitly attributed human references; "
            "reviewer disagreement remains possible."
        ),
        "segment_macro_f1": segment_metrics["macro_f1"],
        "point_macro_f1": point_metrics["macro_f1"],
        "primary_metric": "segment_macro_f1",
        "segment_metrics": segment_metrics,
        "interval_agreement": _interval_agreement(overlap, segment_total),
        "strict_segment_metrics": {
            **_metrics(np.asarray(strict_segment_total, dtype=np.int64)),
            "iou_threshold": STRICT_IOU_THRESHOLD,
        },
        "point_metrics": point_metrics,
        "boundary_metrics": {
            "tolerance_steps": BOUNDARY_TOLERANCE,
            "definition": (
                "Internal boundaries between adjacent classified intervals; "
                "availability edges excluded."
            ),
            "precision": boundary_correct / boundary_predicted if boundary_predicted else 0.0,
            "recall": boundary_correct / boundary_reference if boundary_reference else 0.0,
            "f1": 2 * boundary_correct / boundary_denominator if boundary_denominator else 0.0,
            "matched": boundary_correct,
            "reference_count": boundary_reference,
            "predicted_count": boundary_predicted,
            "defined": boundary_denominator > 0,
        },
        "typed_boundary_metrics": _typed_summary(
            np.stack([value[3] for value in grouped.values()]).sum(axis=0),
            [lag for identifier in sorted(grouped_lags) for lag in grouped_lags[identifier]],
        ),
        "fragmentation": {
            "reference": _length_summary(reference_lengths),
            "predicted": _length_summary(predicted_lengths),
            "predicted_to_reference_interval_ratio": len(predicted_lengths) / len(reference_lengths)
            if reference_lengths
            else None,
        },
        "coverage": {
            "observed_step_count": len(sequences.labels),
            "reference_classified_step_count": eligible_count,
            "predicted_classified_step_count": predicted_count,
            "reference_classified_fraction": eligible_count / len(sequences.labels),
            "predicted_classified_fraction": predicted_count / len(sequences.labels),
            "eligible_prediction_coverage": covered_count / eligible_count
            if eligible_count
            else None,
        },
        "experiment_count": len(grouped),
        "instrument_sequence_count": len(sequences.info),
        "observed_step_count": len(sequences.labels),
        "classified_step_count": predicted_count,
        "sample_count": eligible_count,
        "confidence_intervals": _bootstrap(
            grouped, bootstrap_repetitions, keep_segment_draws=keep_segment_draws
        ),
        "experiment_statistics": [
            {
                "experiment_id": identifier,
                **({"reference_source": mixed.source_by_group[identifier]} if mixed else {}),
                "reference_grid_sha256": _reference_grid_sha256(
                    sequences, sequence_indices[identifier]
                ),
                "segment_counts": cast(JsonValue, grouped[identifier][0].tolist()),
                "point_counts": cast(JsonValue, grouped[identifier][1].tolist()),
                "boundary_counts": cast(JsonValue, grouped[identifier][2].tolist()),
                "typed_boundary_counts": cast(JsonValue, grouped[identifier][3].tolist()),
                "typed_boundary_lags": cast(JsonValue, sorted(grouped_lags[identifier])),
                "segment_macro_f1": interval_macro_f1(grouped[identifier][0].tolist()),
                "point_macro_f1": interval_macro_f1(grouped[identifier][1].tolist()),
                "boundary_f1": _boundary_score(grouped[identifier][2]),
                "typed_boundary_f1": _boundary_score(grouped[identifier][3]),
            }
            for identifier in sorted(grouped)
        ],
        "experiment_statistics_layout": (
            "Each direction row and the boundary vector contain true positives, "
            "false positives, false negatives."
        ),
    }
    if mixed is not None:
        counts = {source: np.zeros_like(segment_total) for source in REFERENCE_SOURCES}
        for identifier, (interval_counts, *_) in grouped.items():
            counts[mixed.source_by_group[identifier]] += interval_counts
        summary = mixed.summarize(counts)
        result["mixed_interval_scores"] = summary.model_dump(mode="json")
        result["equal_source_macro_f1"] = summary.equal_source_macro_f1
        if equal_source_primary:
            result["primary_metric"] = "equal_source_macro_f1"
        result["reference_limitation"] = (
            "Exchange scores measure agreement with automatic price-based references. "
            "Controlled-drift scores measure agreement with the simulated direction schedule."
        )
    return result

"""Describe agreement for each reference interval on one instrument's grid."""

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from operator import attrgetter

import numpy as np

from regimex.directions import DIRECTION_NAMES, Direction, DirectionInterval, DirectionSpan
from regimex.evaluation import (
    interval_iou,
    matched_interval_indices,
    validate_interval_grid,
)
from regimex.features import DoubleArray, IntArray
from regimex.probabilities import probabilities_valid


class Outcome(StrEnum):
    MATCHED = "matched"
    SPLIT = "split"
    MERGED = "merged"
    LOW_OVERLAP = "low_overlap"
    ABSORBED = "absorbed_by_trend"
    WRONG_DIRECTION = "wrong_direction"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class SidewaysInterval:
    reference: DirectionInterval
    outcome: Outcome
    best_sideways_iou: float
    overlapping: tuple[DirectionInterval, ...]


@dataclass(frozen=True)
class SidewaysEvidence:
    raw_leaders: dict[str, int]
    decoded_sideways_steps: int
    retained_sideways_steps: int


def sideways_evidence(probabilities: DoubleArray, decoded: IntArray) -> SidewaysEvidence:
    """Count pointwise network preferences and their overlap with the decoded sideways steps."""
    if (
        decoded.ndim != 1
        or decoded.dtype.kind not in "iu"
        or ((decoded < -1) | (decoded >= len(DIRECTION_NAMES))).any()
    ):
        raise ValueError("Expected one direction index or unavailable status per step")
    probabilities_valid(probabilities, len(decoded))
    sideways, growth, decline = probabilities.T
    leads = (sideways > growth) & (sideways > decline)
    counts = dict(
        zip(
            DIRECTION_NAMES,
            (
                int(np.count_nonzero(leads)),
                int(np.count_nonzero((growth > sideways) & (growth > decline))),
                int(np.count_nonzero((decline > sideways) & (decline > growth))),
            ),
            strict=True,
        )
    )
    counts["tied"] = len(decoded) - sum(counts.values())
    chosen = decoded == DIRECTION_NAMES.index(Direction.SIDEWAYS)
    return SidewaysEvidence(counts, int(chosen.sum()), int(np.count_nonzero(chosen & leads)))


def _overlap_range(grid: Sequence[DirectionSpan], span: DirectionSpan) -> range:
    """Disjoint intervals are sorted by both endpoints. Touching endpoints do not overlap."""
    first = bisect_right(grid, span.start, key=attrgetter("stop"))
    end = bisect_left(grid, span.stop, lo=first, key=attrgetter("start"))
    return range(first, end)


@dataclass(frozen=True, slots=True)
class Diagnosis:
    outcomes: dict[int, Outcome]
    matches: dict[int, int]
    extras: list[int]


def diagnose(
    references: tuple[DirectionSpan, ...], predictions: tuple[DirectionSpan, ...]
) -> Diagnosis:
    """Explain one-to-one matches by index on two validated interval grids."""
    matches: dict[int, int] = {}
    merged: set[int] = set()
    for direction in Direction:
        left = [i for i, span in enumerate(references) if span.direction == direction]
        right = [i for i, span in enumerate(predictions) if span.direction == direction]
        expected = [references[i] for i in left]
        pairs = matched_interval_indices(expected, [predictions[j] for j in right])
        matches.update((left[i], right[j]) for i, j in pairs.items())
        merged.update(j for j in right if len(_overlap_range(expected, predictions[j])) > 1)

    outcomes: dict[int, Outcome] = {}
    for i, span in enumerate(references):
        if span.direction is None:
            continue
        if i in matches:
            outcomes[i] = Outcome.MATCHED
            continue
        overlaps = _overlap_range(predictions, span)
        candidates = [j for j in overlaps if predictions[j].direction == span.direction]
        if len(candidates) > 1:
            outcomes[i] = Outcome.SPLIT
        elif candidates:
            outcomes[i] = Outcome.MERGED if candidates[0] in merged else Outcome.LOW_OVERLAP
        elif all(predictions[j].direction is None for j in overlaps):
            outcomes[i] = Outcome.UNAVAILABLE
        elif (
            span.direction == Direction.SIDEWAYS
            and len(overlaps) == 1
            and _absorbed(references, i, predictions[overlaps.start])
        ):
            outcomes[i] = Outcome.ABSORBED
        else:
            outcomes[i] = Outcome.WRONG_DIRECTION
    used = set(matches.values())
    extras = [
        j for j, span in enumerate(predictions) if span.direction is not None and j not in used
    ]
    return Diagnosis(outcomes, matches, extras)


def _absorbed(references: tuple[DirectionSpan, ...], i: int, trend: DirectionSpan) -> bool:
    span = references[i]
    return (trend.start < span.start and references[i - 1].direction == trend.direction) or (
        trend.stop > span.stop and references[i + 1].direction == trend.direction
    )


def sideways_intervals(
    references: tuple[DirectionInterval, ...], predictions: tuple[DirectionInterval, ...]
) -> list[SidewaysInterval]:
    """Classify matches first, then describe the geometry of each missed reference."""
    if not references:
        raise ValueError("A reference instrument grid is required")
    for intervals in (references, predictions):
        validate_interval_grid(intervals, references[0].instrument_id, references[-1].stop)
    diagnosis = diagnose(references, predictions)
    records = []
    for index, expected in enumerate(references):
        if expected.direction != Direction.SIDEWAYS:
            continue
        indices = _overlap_range(predictions, expected)
        overlaps = predictions[indices.start : indices.stop]
        best_iou = max(
            (
                interval_iou(expected, item)
                for item in overlaps
                if item.direction == Direction.SIDEWAYS
            ),
            default=0.0,
        )
        records.append(SidewaysInterval(expected, diagnosis.outcomes[index], best_iou, overlaps))
    return records

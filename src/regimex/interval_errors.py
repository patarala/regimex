"""Describe agreement for each reference sideways interval on one instrument's grid."""

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from operator import attrgetter

import numpy as np

from regimex.directions import DIRECTION_NAMES, Direction, DirectionInterval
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


def _overlap_range(grid: Sequence[DirectionInterval], span: DirectionInterval) -> range:
    """Disjoint intervals are sorted by both endpoints. Touching endpoints do not overlap."""
    first = bisect_right(grid, span.start, key=attrgetter("stop"))
    end = bisect_left(grid, span.stop, lo=first, key=attrgetter("start"))
    return range(first, end)


def sideways_intervals(
    references: tuple[DirectionInterval, ...], predictions: tuple[DirectionInterval, ...]
) -> list[SidewaysInterval]:
    """Classify matches first, then describe the geometry of each missed reference."""
    if not references:
        raise ValueError("A reference instrument grid is required")
    for intervals in (references, predictions):
        validate_interval_grid(intervals, references[0].instrument_id, references[-1].stop)
    sideways = [item for item in references if item.direction == Direction.SIDEWAYS]
    if not sideways:
        return []
    predicted = [item for item in predictions if item.direction == Direction.SIDEWAYS]
    matched_starts = {sideways[i].start for i in matched_interval_indices(sideways, predicted)}
    merged_starts = {item.start for item in predicted if len(_overlap_range(sideways, item)) > 1}
    records = []
    for index, expected in enumerate(references):
        if expected.direction != Direction.SIDEWAYS:
            continue
        indices = _overlap_range(predictions, expected)
        overlaps = predictions[indices.start : indices.stop]
        candidates = [item for item in overlaps if item.direction == Direction.SIDEWAYS]
        best_iou = max((interval_iou(expected, item) for item in candidates), default=0.0)
        if expected.start in matched_starts:
            outcome = Outcome.MATCHED
        elif len(candidates) > 1:
            outcome = Outcome.SPLIT
        elif candidates:
            outcome = (
                Outcome.MERGED if candidates[0].start in merged_starts else Outcome.LOW_OVERLAP
            )
        elif all(item.direction is None for item in overlaps):
            outcome = Outcome.UNAVAILABLE
        elif len(overlaps) == 1 and (
            (
                overlaps[0].start < expected.start
                and references[index - 1].direction == overlaps[0].direction
            )
            or (
                overlaps[0].stop > expected.stop
                and references[index + 1].direction == overlaps[0].direction
            )
        ):
            outcome = Outcome.ABSORBED
        else:
            outcome = Outcome.WRONG_DIRECTION
        records.append(SidewaysInterval(expected, outcome, best_iou, overlaps))
    return records

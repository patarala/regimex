"""Interval F1 for the two reference sources in a mixed preparation."""

from collections.abc import Iterable, Sequence
from math import isclose
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from regimex.contracts import StrictModel

type ReferenceSource = Literal["simulator", "known_direction"]
REFERENCE_SOURCES: tuple[ReferenceSource, ReferenceSource] = ("simulator", "known_direction")

type MixedSelectionProtocol = Literal["equal-source-interval-f1/1.0"]
MIXED_SELECTION_PROTOCOL: MixedSelectionProtocol = "equal-source-interval-f1/1.0"
type Score = Annotated[float, Field(ge=0, le=1)]


def interval_macro_f1(counts: Sequence[Sequence[int]]) -> float:
    """All three directions contribute, including those absent in both sets of intervals."""
    return sum(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0 for tp, fp, fn in counts) / 3


def source_macro_f1(counts: Sequence[Sequence[int]]) -> float | None:
    if not any(tp + fn for tp, _, fn in counts):
        return None
    return interval_macro_f1(counts)


def _same_f1(recorded: float | None, calculated: float | None) -> bool:
    if recorded is None or calculated is None:
        return recorded is calculated
    return isclose(recorded, calculated, rel_tol=0, abs_tol=1e-12)


class SourceIntervalScore(StrictModel):
    group_count: Annotated[int, Field(gt=0)]
    interval_macro_f1: Score | None


class MixedIntervalScores(StrictModel):
    protocol: MixedSelectionProtocol = MIXED_SELECTION_PROTOCOL
    simulator: SourceIntervalScore | None
    known_direction: SourceIntervalScore | None
    pooled_macro_f1: Score
    equal_source_macro_f1: Score | None

    @model_validator(mode="after")
    def equal_weight_matches_sources(self) -> Self:
        sources = [
            source for source in (self.simulator, self.known_direction) if source is not None
        ]
        if not sources:
            raise ValueError("Mixed scores require at least one measured source.")
        if len(sources) == 1 and not _same_f1(
            self.pooled_macro_f1, sources[0].interval_macro_f1 or 0.0
        ):
            raise ValueError("A single measured source must reproduce the pooled interval F1")
        scores = [s.interval_macro_f1 for s in sources if s.interval_macro_f1 is not None]
        mean = sum(scores) / 2 if len(scores) == 2 else None
        if not _same_f1(self.equal_source_macro_f1, mean):
            raise ValueError("Equal-source F1 requires the arithmetic mean of both source scores.")
        return self

    def check_counts(
        self, groups: Iterable[tuple[ReferenceSource | None, Sequence[Sequence[int]]]]
    ) -> None:
        totals = {source: [[0, 0, 0] for _ in range(3)] for source in REFERENCE_SOURCES}
        sizes = dict.fromkeys(REFERENCE_SOURCES, 0)
        for source, counts in groups:
            if source is None:
                raise ValueError("Mixed scores differ from their experiment sources.")
            sizes[source] += 1
            for total, (tp, fp, fn) in zip(totals[source], counts, strict=True):
                total[0] += tp
                total[1] += fp
                total[2] += fn
        for source, score in zip(
            REFERENCE_SOURCES, (self.simulator, self.known_direction), strict=True
        ):
            if score is None and not sizes[source]:
                continue
            if (
                score is None
                or sizes[source] != score.group_count
                or not _same_f1(score.interval_macro_f1, source_macro_f1(totals[source]))
            ):
                raise ValueError("Source F1 disagrees with its per-experiment interval counts.")
        pooled = [
            [sum(counts[direction][i] for counts in totals.values()) for i in range(3)]
            for direction in range(3)
        ]
        if not _same_f1(self.pooled_macro_f1, interval_macro_f1(pooled)):
            raise ValueError("Pooled F1 disagrees with its per-experiment interval counts.")

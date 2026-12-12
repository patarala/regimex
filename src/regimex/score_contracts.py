"""Count-backed direction scores shared by comparison reports and evidence import."""

import math
from collections.abc import Iterable, Sequence
from operator import itemgetter
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from regimex.directions import DIRECTION_NAMES, DirectionSpan
from regimex.storage import content_hash

Score = Annotated[float, Field(ge=0, le=1)]
Count = Annotated[int, Field(ge=0)]
DirectionName = Literal["sideways", "growth", "decline"]


def reference_grid_sha256(instruments: Iterable[tuple[str, int, Sequence[DirectionSpan]]]) -> str:
    """Bind the scored intervals of one experiment independently of instrument order."""
    return content_hash(
        [
            {
                "instrument_id": instrument_id,
                "step_count": step_count,
                "intervals": [
                    {
                        "start": item.start,
                        "stop": item.stop,
                        "direction": item.direction.value if item.direction is not None else None,
                        "status": item.status,
                    }
                    for item in intervals
                ],
            }
            for instrument_id, step_count, intervals in sorted(instruments, key=itemgetter(0))
        ]
    )


def check_point_counts(rows: Sequence[Sequence[int]]) -> None:
    # A wrong prediction consumes a missed reference in a different class. Abstaining
    # consumes a missed reference without adding any false-positive prediction.
    missed = sum(fn for _, _, fn in rows)
    if sum(fp for _, fp, _ in rows) > missed or any(fp > missed - fn for _, fp, fn in rows):
        raise ValueError("Step confusion counts cannot come from the same reference population")


class MetricRecord(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True, allow_inf_nan=False)


class ClassScore(MetricRecord):
    precision: Score
    recall: Score
    f1: Score
    support: Count
    predicted: Count
    matched: Count

    @model_validator(mode="after")
    def valid_counts(self) -> Self:
        if self.matched > min(self.support, self.predicted):
            raise ValueError("matched count exceeds reference or prediction support")
        denominator = self.support + self.predicted
        expected = 2 * self.matched / denominator if denominator else 0.0
        precision = self.matched / self.predicted if self.predicted else 0.0
        recall = self.matched / self.support if self.support else 0.0
        if not all(
            math.isclose(actual, wanted, abs_tol=1e-12)
            for actual, wanted in (
                (self.f1, expected),
                (self.precision, precision),
                (self.recall, recall),
            )
        ):
            raise ValueError("class scores disagree with their counts")
        return self


class DirectionScores(MetricRecord):
    macro_f1: Score
    per_class: dict[DirectionName, ClassScore]
    class_names: list[DirectionName]
    iou_threshold: Score | None = None

    @model_validator(mode="after")
    def complete_classes(self) -> Self:
        if tuple(self.class_names) != DIRECTION_NAMES or set(self.per_class) != set(
            DIRECTION_NAMES
        ):
            raise ValueError("evaluation must contain the declared three direction classes")
        if not math.isclose(
            self.macro_f1, sum(item.f1 for item in self.per_class.values()) / 3, abs_tol=1e-12
        ):
            raise ValueError("macro-F1 disagrees with the three class scores")
        return self

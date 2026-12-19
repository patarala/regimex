"""Count-backed direction scores shared by comparison reports and evidence import."""

import math
from collections.abc import Iterable, Sequence
from operator import itemgetter
from typing import Annotated, Literal, Self, TypedDict

from pydantic import BaseModel, ConfigDict, Field, model_validator

from regimex.directions import DIRECTION_NAMES, DirectionSpan
from regimex.storage import content_hash

Score = Annotated[float, Field(ge=0, le=1)]
Count = Annotated[int, Field(ge=0)]
DirectionName = Literal["sideways", "growth", "decline"]
IOU_THRESHOLD = 0.5
STRICT_IOU_THRESHOLD = 0.75
BOUNDARY_TOLERANCE = 4
BOOTSTRAP_SEED = 1729
EVALUATION_REPETITIONS = 1_000
SamplingRepetitions = Annotated[int, Field(ge=1, le=EVALUATION_REPETITIONS, strict=True)]


def scores_agree(recorded: float | None, calculated: float | None) -> bool:
    """Apply one absolute rounding tolerance to independently computed metrics."""
    if recorded is None or calculated is None:
        return recorded is calculated
    return math.isclose(recorded, calculated, rel_tol=0, abs_tol=1e-12)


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


def check_bootstrap_f1(
    experiments: Sequence[Sequence[Sequence[int]]],
    interval: Sequence[float] | None,
    draws: Sequence[float] | None = None,
) -> None:
    """Bound F1 in every whole-experiment resample, including its interpolated quantiles."""
    if interval is None:
        return
    classes = len(experiments[0])
    minimum, maximum = [1.0] * classes, [0.0] * classes
    supports: set[frozenset[int]] = set()
    # Within each class, pooling averages F1 with the denominators as weights.
    # An absent class has zero weight and cannot dilute a present class's score.
    for counts in experiments:
        present = set()
        for i, (tp, fp, fn) in enumerate(counts):
            denominator = 2 * tp + fp + fn
            if not denominator:
                continue
            present.add(i)
            score = 2 * tp / denominator
            minimum[i] = min(minimum[i], score)
            maximum[i] = max(maximum[i], score)
        # A nonempty draw contains the union of its experiments' classes.
        # There are at most eight such sets for the three directions.
        support = frozenset(present)
        if support not in supports:
            supports |= {other | support for other in supports}
            supports.add(support)

    ranges = [
        (
            sum(minimum[i] for i in support) / classes - 1e-12,
            sum(maximum[i] for i in support) / classes + 1e-12,
        )
        for support in supports
    ]
    # An interpolated percentile can lie between two attainable ranges.
    if (
        interval[0] < min(low for low, _ in ranges)
        or interval[1] > max(high for _, high in ranges)
        or any(not any(low <= score <= high for low, high in ranges) for score in draws or ())
    ):
        raise ValueError("bootstrap scores exceed the range allowed by experiment counts")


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
            scores_agree(actual, wanted)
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
        if not scores_agree(self.macro_f1, sum(item.f1 for item in self.per_class.values()) / 3):
            raise ValueError("macro-F1 disagrees with the three class scores")
        return self


class PairedMetric(TypedDict):
    delta: float | None
    percentile_interval: list[float] | None
    undefined_draws: int
    undefined_experiments: int
    improved_experiments: int
    tied_experiments: int
    worse_experiments: int


class PairedBootstrap(TypedDict):
    method: str
    seed: int
    repetitions: int
    confidence_level: float
    experiment_count: int
    metrics: dict[str, PairedMetric]
    limitation: str

"""Paired interval F1 from saved validation counts, with no model runtime dependency."""

from collections.abc import Iterator, Sequence
from math import ceil, isclose
from operator import itemgetter
from random import Random
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from regimex.contracts import Identifier, StrictModel
from regimex.mixed_scores import (
    MIXED_SELECTION_PROTOCOL,
    MixedIntervalScores,
    MixedSelectionProtocol,
    interval_macro_f1,
)
from regimex.operations import Sha256

Score = Annotated[float, Field(strict=True, ge=0, le=1)]
Count = Annotated[int, Field(strict=True, ge=0)]
Counts = tuple[Count, Count, Count]
type EvaluationScope = Literal["fixed_model_validation", "controlled_final_benchmark"]


def paired_draws(size: int, repetitions: int, seed: int) -> Iterator[list[int]]:
    """Draw the same whole-experiment indices for both models in a stable order."""
    rng = Random(seed)
    population = range(size)
    for _ in range(repetitions):
        yield rng.choices(population, k=size)


class _Recorded(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class _Experiment(_Recorded):
    experiment_id: Identifier
    reference_source: Literal["simulator", "known_direction"] | None = None
    reference_grid_sha256: Sha256
    segment_counts: tuple[Counts, Counts, Counts]


class _Metric(_Recorded):
    iou_threshold: Annotated[float, Field(ge=0.5, le=0.5, strict=True)]
    class_names: tuple[Literal["sideways"], Literal["growth"], Literal["decline"]]


class _Sampling(_Recorded):
    seed: Count
    experiment_count: Annotated[int, Field(gt=0, strict=True)] | None = None
    repetitions: Annotated[int, Field(ge=1, le=1000, strict=True)]
    confidence_level: Annotated[float, Field(ge=0.95, le=0.95, strict=True)]
    segment_draws_pcg64: tuple[Score, ...] | None = None
    segment_macro_f1_percentile_interval: tuple[Score, Score] | None = None

    @model_validator(mode="after")
    def complete_draws(self) -> Self:
        interval = self.segment_macro_f1_percentile_interval
        if interval is not None and interval[0] > interval[1]:
            raise ValueError("Bootstrap quantiles must be ordered")
        if self.segment_draws_pcg64 and interval is None:
            raise ValueError("Cached draws require their reported percentile interval")
        if self.segment_draws_pcg64 and interval is not None:
            measured = _percentile_interval(sorted(self.segment_draws_pcg64))
            if any(
                not isclose(saved, calculated, rel_tol=0, abs_tol=1e-12)
                for saved, calculated in zip(interval, measured, strict=True)
            ):
                raise ValueError("cached draws do not reproduce the reported interval")
        return self


class _Evidence(_Recorded):
    scope: EvaluationScope
    primary_metric: Literal["segment_macro_f1", "equal_source_macro_f1"] = "segment_macro_f1"
    evaluation_version: Literal["2.3", "2.4", "2.5"]
    dataset_sha256: Sha256
    reference_sha256: Sha256
    reference_policy: Identifier | None = None
    reference_kind: Literal["automatic", "human"] | None = None
    analysis_profile_sha256: Sha256
    decoder_version: str
    experiment_count: Annotated[int, Field(gt=0, strict=True)]
    segment_macro_f1: Score | None = None
    equal_source_macro_f1: Score | None = None
    mixed_interval_scores: MixedIntervalScores | None = None
    segment_metrics: _Metric
    confidence_intervals: _Sampling
    experiment_statistics: tuple[_Experiment, ...]

    @model_validator(mode="after")
    def complete_population(self) -> Self:
        if self.confidence_intervals.experiment_count not in (None, self.experiment_count):
            raise ValueError("bootstrap population differs from the scored experiments")
        draws = self.confidence_intervals.segment_draws_pcg64
        if draws is not None and len(draws) != (
            self.confidence_intervals.repetitions if self.experiment_count > 1 else 0
        ):
            raise ValueError("saved draws do not cover the evaluation population")
        ids = {row.experiment_id for row in self.experiment_statistics}
        if len(ids) != self.experiment_count or len(ids) != len(self.experiment_statistics):
            raise ValueError("incomplete validation population")
        rows = self.experiment_statistics
        if self.segment_macro_f1 is not None:
            pooled = [
                [sum(row.segment_counts[c][i] for row in rows) for i in range(3)] for c in range(3)
            ]
            if not isclose(
                self.segment_macro_f1, interval_macro_f1(pooled), rel_tol=0, abs_tol=1e-12
            ):
                raise ValueError("Recorded overall score differs from the paired experiment counts")
        summary = self.mixed_interval_scores
        if summary:
            summary.check_counts((row.reference_source, row.segment_counts) for row in rows)
            if (
                "equal_source_macro_f1" in self.model_fields_set
                and self.equal_source_macro_f1 != summary.equal_source_macro_f1
            ) or (
                self.segment_macro_f1 is not None
                and summary.pooled_macro_f1 != self.segment_macro_f1
            ):
                raise ValueError(
                    "Recorded pooled or equal-source score differs from its source evidence"
                )
        elif (
            self.primary_metric == "equal_source_macro_f1" or self.equal_source_macro_f1 is not None
        ):
            raise ValueError("Equal-source scores require their source evidence")
        return self


class PairedValidationScore(StrictModel):
    selection_protocol: MixedSelectionProtocol | None = Field(
        default=None, exclude_if=lambda p: p is None
    )
    status: Literal[
        "available", "missing_evaluation", "insufficient_evidence", "different_population"
    ]
    experiment_count: int | None = None
    scores: tuple[float, float] | None = None
    delta: float | None = None
    percentile_interval: tuple[float, float] | None = None


def _percentile_interval(ordered: Sequence[float]) -> tuple[float, float]:
    # Interpolate both tails at the same distance from their nearest endpoint.
    position = (len(ordered) - 1) * 0.025
    low, high = int(position), ceil(position)
    fraction = position - low
    return (
        ordered[low] + fraction * (ordered[high] - ordered[low]),
        ordered[-low - 1] + fraction * (ordered[-high - 1] - ordered[-low - 1]),
    )


def _score_counts(columns: list[tuple[list[int], list[int]]], sample: Sequence[int]) -> float:
    score = 0.0
    select = itemgetter(*sample)
    for matched, total in columns:
        denominator = sum(select(total)) if len(sample) > 1 else total[sample[0]]
        if denominator:
            hits = sum(select(matched)) if len(sample) > 1 else matched[sample[0]]
            score += 2 * hits / denominator
    return score / 3


def _columns(rows: list[_Experiment]) -> list[tuple[list[int], list[int]]]:
    columns = []
    for index in range(3):
        counts = [row.segment_counts[index] for row in rows]
        columns.append(([tp for tp, _, _ in counts], [2 * tp + fp + fn for tp, fp, fn in counts]))
    return columns


def compare_interval_scores(
    first: object, second: object, *, scope: EvaluationScope = "fixed_model_validation"
) -> PairedValidationScore:
    """Resample fixed-weight evaluation evidence, including all instruments of each experiment."""
    try:
        a, b = _Evidence.model_validate(first), _Evidence.model_validate(second)
    except ValidationError:
        return PairedValidationScore(status="insufficient_evidence")
    if a.scope != scope or b.scope != scope:
        return PairedValidationScore(status="insufficient_evidence")
    fields = (
        "dataset_sha256",
        "reference_sha256",
        "reference_policy",
        "reference_kind",
        "analysis_profile_sha256",
        "decoder_version",
        "segment_metrics",
        "experiment_count",
    )
    if any(getattr(a, key) != getattr(b, key) for key in fields):
        return PairedValidationScore(status="different_population")
    sampling = a.confidence_intervals
    if (sampling.seed, sampling.repetitions) != (
        b.confidence_intervals.seed,
        b.confidence_intervals.repetitions,
    ):
        return PairedValidationScore(status="different_population")
    left = sorted(a.experiment_statistics, key=lambda row: row.experiment_id)
    right = sorted(b.experiment_statistics, key=lambda row: row.experiment_id)
    for x, y in zip(left, right, strict=True):
        if x.reference_source and y.reference_source and x.reference_source != y.reference_source:
            return PairedValidationScore(status="different_population")
        if (x.experiment_id, x.reference_grid_sha256) != (
            y.experiment_id,
            y.reference_grid_sha256,
        ) or any(
            m + fn != n + gn
            for (m, _, fn), (n, _, gn) in zip(x.segment_counts, y.segment_counts, strict=True)
        ):
            return PairedValidationScore(status="different_population")
    left_columns, right_columns = _columns(left), _columns(right)
    size = len(left)

    def scores_for(sample: Sequence[int]) -> tuple[float, float]:
        return _score_counts(left_columns, sample), _score_counts(right_columns, sample)

    equal_source = a.primary_metric == b.primary_metric == "equal_source_macro_f1"
    values: list[float] = []
    population = range(size)
    if equal_source:
        if any(x.reference_source != y.reference_source for x, y in zip(left, right, strict=True)):
            return PairedValidationScore(status="different_population")
        strata = [
            [i for i, row in enumerate(left) if row.reference_source == source]
            for source in ("simulator", "known_direction")
        ]
        has_labels = [any(tp + fn for tp, _, fn in row.segment_counts) for row in left]
        if sum(map(len, strata)) != size or any(
            not any(has_labels[i] for i in group) for group in strata
        ):
            return PairedValidationScore(status="insufficient_evidence")

        def equal_scores(
            first_source: Sequence[int], second_source: Sequence[int]
        ) -> tuple[float, float]:
            x, y = scores_for(first_source), scores_for(second_source)
            return (x[0] + y[0]) / 2, (x[1] + y[1]) / 2

        scores = equal_scores(*strata)
        # Keep each source's experiment count and give its resulting F1 half the weight.
        if all(len(source) > 1 for source in strata):
            rng = Random(sampling.seed)
            for _ in range(sampling.repetitions):
                samples = [rng.choices(group, k=len(group)) for group in strata]
                if any(not any(has_labels[i] for i in sample) for sample in samples):
                    values.clear()
                    break
                first_score, second_score = equal_scores(*samples)
                values.append(second_score - first_score)
            values.sort()
    else:
        scores = scores_for(population)
        if size > 1:
            left_draws = sampling.segment_draws_pcg64
            right_draws = b.confidence_intervals.segment_draws_pcg64
            if left_draws is not None and right_draws is not None:
                values = sorted(y - x for x, y in zip(left_draws, right_draws, strict=True))
            else:
                for sample in paired_draws(size, sampling.repetitions, sampling.seed):
                    first_score, second_score = scores_for(sample)
                    values.append(second_score - first_score)
                values.sort()

    interval = _percentile_interval(values) if values else None
    return PairedValidationScore(
        status="available",
        selection_protocol=MIXED_SELECTION_PROTOCOL if equal_source else None,
        experiment_count=size,
        scores=scores,
        delta=scores[1] - scores[0],
        percentile_interval=interval,
    )

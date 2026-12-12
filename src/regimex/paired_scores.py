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
    REFERENCE_SOURCES,
    MixedIntervalScores,
    MixedSelectionProtocol,
    interval_macro_f1,
)
from regimex.operations import Sha256
from regimex.score_contracts import ClassScore, DirectionName, check_bootstrap_f1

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
    segment_macro_f1: Score | None = None

    @model_validator(mode="after")
    def consistent_score(self) -> Self:
        if self.segment_macro_f1 is not None and not isclose(
            self.segment_macro_f1, interval_macro_f1(self.segment_counts), rel_tol=0, abs_tol=1e-12
        ):
            raise ValueError("Experiment interval F1 differs from its counts")
        return self

    @property
    def reference_support(self) -> tuple[int, ...]:
        return tuple(tp + fn for tp, _, fn in self.segment_counts)


class _Metric(_Recorded):
    iou_threshold: Annotated[float, Field(ge=0.5, le=0.5, strict=True)]
    class_names: tuple[Literal["sideways"], Literal["growth"], Literal["decline"]]
    # Older comparison inputs can carry just the matching rule and the counts.
    macro_f1: Score | None = None
    per_class: dict[DirectionName, ClassScore] | None = None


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


class IntervalEvidence(_Recorded):
    """Count-backed evidence shared by report publication and paired comparisons."""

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
        interval = self.confidence_intervals.segment_macro_f1_percentile_interval
        if self.experiment_count > 1:
            check_bootstrap_f1([row.segment_counts for row in rows], interval, draws)
        elif interval is not None and self.evaluation_version != "2.3":
            raise ValueError("A sampling interval requires at least two experiments")
        pooled = [
            [sum(row.segment_counts[c][i] for row in rows) for i in range(3)] for c in range(3)
        ]
        score = interval_macro_f1(pooled)
        for recorded in (self.segment_macro_f1, self.segment_metrics.macro_f1):
            if recorded is not None and not isclose(recorded, score, rel_tol=0, abs_tol=1e-12):
                raise ValueError("Recorded overall score differs from the paired experiment counts")
        per_class = self.segment_metrics.per_class
        if per_class is not None:
            for index, (tp, fp, fn) in enumerate(pooled):
                item = per_class.get(self.segment_metrics.class_names[index])
                expected = tp, tp + fp, tp + fn
                if item is None or (item.matched, item.predicted, item.support) != expected:
                    raise ValueError("Interval class totals differ from the experiment counts")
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


def _packed_pairs(left: list[_Experiment], right: list[_Experiment]) -> tuple[list[int], int]:
    """Pack both models' (hits, denominator) pairs so one integer sum pools a draw."""
    rows = [
        tuple(
            value
            for model in pair
            for tp, fp, fn in model.segment_counts
            for value in (tp, 2 * tp + fp + fn)
        )
        for pair in zip(left, right, strict=True)
    ]
    # A draw can repeat the largest lane once per experiment. No carry
    # crosses its boundary, even when counts exceed a native integer.
    bits = max(1, (len(rows) * max(map(max, rows))).bit_length())
    return [sum(x << (i * bits) for i, x in enumerate(row)) for row in rows], bits


def _unpack_scores(pooled: int, bits: int) -> tuple[float, float]:
    mask = (1 << bits) - 1
    scores = []
    for _model in range(2):
        directions = []
        for _name in range(3):
            hits = pooled & mask
            pooled >>= bits
            total = pooled & mask
            pooled >>= bits
            if total:
                directions.append(2 * hits / total)
        scores.append(sum(directions) / 3)
    return scores[0], scores[1]


def compare_interval_scores(
    first: object, second: object, *, scope: EvaluationScope = "fixed_model_validation"
) -> PairedValidationScore:
    """Resample fixed-weight evaluation evidence, including all instruments of each experiment."""
    try:
        a, b = IntervalEvidence.model_validate(first), IntervalEvidence.model_validate(second)
    except ValidationError:
        return PairedValidationScore(status="insufficient_evidence")
    if a.scope != scope or b.scope != scope:
        return PairedValidationScore(status="insufficient_evidence")
    # Both matching rules already require IoU 0.50 and the same three classes.
    # The measured scores in segment_metrics can differ between the models.
    fields = (
        "dataset_sha256",
        "reference_sha256",
        "reference_policy",
        "reference_kind",
        "analysis_profile_sha256",
        "decoder_version",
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
    equal_source = a.primary_metric == b.primary_metric == "equal_source_macro_f1"
    for baseline, candidate in zip(left, right, strict=True):
        source_recorded = (
            baseline.reference_source is not None and candidate.reference_source is not None
        )
        if (
            equal_source or source_recorded
        ) and baseline.reference_source != candidate.reference_source:
            return PairedValidationScore(status="different_population")
        if (
            baseline.experiment_id != candidate.experiment_id
            or baseline.reference_grid_sha256 != candidate.reference_grid_sha256
            or baseline.reference_support != candidate.reference_support
        ):
            return PairedValidationScore(status="different_population")
    return _paired_estimate(left, right, sampling, equal_source=equal_source)


def _paired_estimate(
    left: list[_Experiment], right: list[_Experiment], sampling: _Sampling, *, equal_source: bool
) -> PairedValidationScore:
    size = len(left)
    groups: list[Sequence[int]] = [range(size)]
    has_labels = [any(row.reference_support) for row in left] if equal_source else []
    if equal_source:
        groups = [
            [i for i, row in enumerate(left) if row.reference_source == source]
            for source in REFERENCE_SOURCES
        ]
        if sum(map(len, groups)) != size or any(not any(has_labels[i] for i in g) for g in groups):
            return PairedValidationScore(status="insufficient_evidence")

    packed, bits = _packed_pairs(left, right)

    def scores_for(samples: Sequence[Sequence[int]]) -> tuple[float, float]:
        first = second = 0.0
        for indices in samples:
            pooled = sum(itemgetter(*indices)(packed)) if len(indices) > 1 else packed[indices[0]]
            left_score, right_score = _unpack_scores(pooled, bits)
            first += left_score
            second += right_score
        return first / len(samples), second / len(samples)

    scores = scores_for(groups)
    interval = None
    if all(len(group) > 1 for group in groups):
        if (not equal_source or all(has_labels)) and all(
            a.segment_counts == b.segment_counts for a, b in zip(left, right, strict=True)
        ):
            # Every possible paired draw has a defined score and the same counts on both sides.
            interval = (0.0, 0.0)
        else:
            rng = Random(sampling.seed)
            deltas = []
            for _ in range(sampling.repetitions):
                samples = [rng.choices(group, k=len(group)) for group in groups]
                if equal_source and any(
                    not any(has_labels[i] for i in sample) for sample in samples
                ):
                    break
                first_score, second_score = scores_for(samples)
                deltas.append(second_score - first_score)
            else:
                interval = _percentile_interval(sorted(deltas))

    return PairedValidationScore(
        status="available",
        selection_protocol=MIXED_SELECTION_PROTOCOL if equal_source else None,
        experiment_count=size,
        scores=scores,
        delta=scores[1] - scores[0],
        percentile_interval=interval,
    )

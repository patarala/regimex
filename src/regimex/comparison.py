"""Render comparable saved evaluations without running models or reading datasets."""

import json
import math
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, JsonValue, model_validator

from regimex.contracts import MAX_STEPS, Identifier
from regimex.directions import DIRECTION_NAMES
from regimex.interval_sampling import check_equal_source_interval
from regimex.mixed_scores import (
    MixedIntervalScores,
    ReferenceSource,
)
from regimex.operations import Sha256
from regimex.paired_scores import compare_interval_scores, paired_draws
from regimex.report_assets import report_assets
from regimex.report_licenses import license_notices
from regimex.score_contracts import (
    ClassScore,
    Count,
    DirectionName,
    DirectionScores,
    MetricRecord,
    Score,
    check_bootstrap_f1,
    check_point_counts,
)
from regimex.storage import content_hash, digest, output_directory, write_json

COMPARISON_VERSION = "model-comparison/2.7"


class _IntervalAgreement(MetricRecord):
    macro: Score
    per_class: dict[DirectionName, Score]
    defined: bool

    def check_population(
        self,
        intervals: DirectionScores,
        strict: DirectionScores | None,
        experiments: list[_Experiment],
    ) -> None:
        if set(self.per_class) != set(DIRECTION_NAMES) or not math.isclose(
            self.macro, sum(self.per_class.values()) / len(DIRECTION_NAMES), abs_tol=1e-12
        ):
            raise ValueError("interval agreement requires the mean of all three directions")
        has_intervals = False
        for index, name in enumerate(intervals.class_names):
            counts = intervals.per_class[name]
            total = counts.support + counts.predicted
            has_intervals |= total > 0
            # Each positive pair consumes a distinct correctly classified step
            # and one interval from each side in the same experiment.
            pairs = 0
            for experiment in experiments:
                hits, extra, missed = experiment.segment_counts[index]
                pairs += min(hits + min(extra, missed), experiment.point_counts[index][0])
            matched = counts.matched
            tighter = strict.per_class[name].matched if strict is not None else 0
            # A 0.75 match covers more than half of both spans. Neither can
            # have another 0.50 partner, so every maximum 0.50 matching includes it.
            minimum = (matched + 0.5 * tighter) / total if total else 0.0
            # In any matching at most the recorded counts can clear each cutoff.
            # Below p/q, an integer-grid IoU falls short by at least 1/(q * MAX_STEPS).
            credit = (pairs - matched) * (0.5 - 1 / (2 * MAX_STEPS))
            if strict is None:
                credit += matched
            else:
                credit += tighter + (matched - tighter) * (0.75 - 1 / (4 * MAX_STEPS))
            maximum = 2 * credit / total if total else 0.0
            if self.per_class[name] > maximum + 1e-12:
                raise ValueError("interval agreement exceeds the available one-to-one pairs")
            if self.per_class[name] < minimum - 1e-12:
                raise ValueError("interval agreement is below the overlap of known matches")
        if self.defined != has_intervals:
            raise ValueError("interval agreement availability disagrees with the interval counts")


class _BoundaryScores(MetricRecord):
    precision: Score
    recall: Score
    f1: Score
    tolerance_steps: Count
    matched: Count
    reference_count: Count
    predicted_count: Count
    defined: bool

    @model_validator(mode="after")
    def consistent_counts(self) -> Self:
        values = ClassScore(
            precision=self.precision,
            recall=self.recall,
            f1=self.f1,
            support=self.reference_count,
            predicted=self.predicted_count,
            matched=self.matched,
        )
        if self.defined != bool(values.support + values.predicted):
            raise ValueError("boundary defined flag disagrees with boundary counts")
        if self.tolerance_steps != 4:
            raise ValueError("unsupported boundary matching tolerance")
        return self


class _LagSummary(MetricRecord):
    count: Count
    mean_steps: float | None
    median_steps: float | None
    mean_absolute_steps: Annotated[float, Field(ge=0)] | None
    p90_absolute_steps: Annotated[float, Field(ge=0)] | None
    minimum_steps: int | None
    maximum_steps: int | None
    early_count: Count
    on_time_count: Count
    late_count: Count


class _Alignment(MetricRecord):
    matched: Count
    unmatched_reference_count: Count
    unmatched_prediction_count: Count
    signed_lag_steps: _LagSummary


class _TypedBoundaryScores(_BoundaryScores):
    alignment: _Alignment

    @model_validator(mode="after")
    def consistent_alignment(self) -> Self:
        aligned = self.alignment
        if (
            aligned.matched < self.matched
            or aligned.matched + aligned.unmatched_reference_count != self.reference_count
            or aligned.matched + aligned.unmatched_prediction_count != self.predicted_count
            or aligned.signed_lag_steps.count != aligned.matched
        ):
            raise ValueError("typed transition alignment disagrees with boundary counts")
        return self


class _LengthSummary(MetricRecord):
    interval_count: Count
    minimum_steps: Count | None
    median_steps: Annotated[float, Field(ge=0)] | None
    maximum_steps: Count | None
    one_or_two_step_fraction: Score | None

    @model_validator(mode="after")
    def ordered_durations(self) -> Self:
        values = (
            self.minimum_steps,
            self.median_steps,
            self.maximum_steps,
            self.one_or_two_step_fraction,
        )
        if self.interval_count == 0:
            if any(value is not None for value in values):
                raise ValueError("empty interval sets cannot have duration statistics")
        elif (
            any(value is None for value in values)
            or self.minimum_steps is None
            or self.minimum_steps < 1
            or self.median_steps is None
            or self.maximum_steps is None
            or not self.minimum_steps <= self.median_steps <= self.maximum_steps
        ):
            raise ValueError("interval duration statistics are incomplete or unordered")
        elif self.one_or_two_step_fraction is not None:
            middle = self.median_steps
            if (
                not (middle * (2 if self.interval_count % 2 == 0 else 1)).is_integer()
                or (self.interval_count == 1 and self.minimum_steps != self.maximum_steps)
                or (
                    self.interval_count == 2
                    and 2 * middle != self.minimum_steps + self.maximum_steps
                )
            ):
                raise ValueError("median duration cannot come from the recorded interval lengths")
            short = self.one_or_two_step_fraction * self.interval_count
            nearest_count = round(short)
            if (
                not math.isclose(short, nearest_count, rel_tol=0, abs_tol=math.ulp(short))
                or (nearest_count > 0) != (self.minimum_steps <= 2)
                or (nearest_count == self.interval_count) != (self.maximum_steps <= 2)
                or (2 * nearest_count > self.interval_count and middle > 2)
                or (2 * nearest_count < self.interval_count and middle < 3)
                or (
                    2 * nearest_count == self.interval_count
                    and not self.minimum_steps + 3 <= 2 * middle <= 2 + self.maximum_steps
                )
            ):
                raise ValueError(
                    "short interval fraction disagrees with duration counts or extrema"
                )
        return self

    def covers_steps(self, steps: int) -> bool:
        if not self.interval_count:
            return steps == 0
        assert self.minimum_steps is not None and self.maximum_steps is not None
        low, high = self.minimum_steps, self.maximum_steps
        if self.interval_count <= 2:
            return steps == (low if self.interval_count == 1 else low + high)
        assert self.median_steps is not None
        half = self.interval_count // 2
        median = self.median_steps
        # A sorted sample must accommodate both extrema and its middle value(s).
        if self.interval_count % 2:
            return half * (low + median) + high <= steps <= low + half * (median + high)
        lower = (half - 1) * low + 2 * median + (half - 2) * math.ceil(median) + high
        upper = low + (half - 2) * math.floor(median) + 2 * median + (half - 1) * high
        return lower <= steps <= upper


class _Fragmentation(MetricRecord):
    reference: _LengthSummary
    predicted: _LengthSummary
    predicted_to_reference_interval_ratio: Annotated[float, Field(ge=0)] | None

    @model_validator(mode="after")
    def count_ratio(self) -> Self:
        expected = (
            self.predicted.interval_count / self.reference.interval_count
            if self.reference.interval_count
            else None
        )
        if expected is None:
            if self.predicted_to_reference_interval_ratio is not None:
                raise ValueError("interval ratio is undefined without reference intervals")
        elif self.predicted_to_reference_interval_ratio is None or not math.isclose(
            expected, self.predicted_to_reference_interval_ratio, abs_tol=1e-12
        ):
            raise ValueError("fragmentation ratio disagrees with interval counts")
        return self


class _Coverage(MetricRecord):
    observed_step_count: Annotated[int, Field(gt=0)]
    reference_classified_step_count: Count
    predicted_classified_step_count: Count
    reference_classified_fraction: Score
    predicted_classified_fraction: Score
    eligible_prediction_coverage: Score | None

    @model_validator(mode="after")
    def valid_coverage(self) -> Self:
        for count, fraction in (
            (self.reference_classified_step_count, self.reference_classified_fraction),
            (self.predicted_classified_step_count, self.predicted_classified_fraction),
        ):
            if count > self.observed_step_count or not math.isclose(
                fraction, count / self.observed_step_count, abs_tol=1e-12
            ):
                raise ValueError("classified coverage disagrees with observed grid counts")
        if (self.eligible_prediction_coverage is None) != (
            self.reference_classified_step_count == 0
        ):
            raise ValueError("eligible coverage must be defined exactly when references exist")
        return self


class _PointScores(DirectionScores):
    confusion_matrix: list[list[Count]] | None = None
    abstentions_by_class: list[Count] | None = None
    sample_count: Count | None = None
    unavailable_reference_count: Count | None = None
    defined: bool | None = None

    @model_validator(mode="after")
    def consistent_confusion(self) -> Self:
        support = sum(item.support for item in self.per_class.values())
        if self.sample_count is not None and self.sample_count != support:
            raise ValueError("per-step sample count differs from the labeled population")
        if self.defined is not None and self.defined != bool(support):
            raise ValueError("per-step score availability disagrees with its reference population")
        matrix = self.confusion_matrix
        if matrix is None and self.abstentions_by_class is None:
            return self
        if (
            matrix is None
            or len(matrix) != 3
            or any(len(row) != 3 for row in matrix)
            or self.abstentions_by_class is None
            or len(self.abstentions_by_class) != 3
        ):
            raise ValueError("per-step confusion requires all three classes and their abstentions")
        for i, name in enumerate(self.class_names):
            counts = self.per_class[name]
            if (
                matrix[i][i] != counts.matched
                or sum(matrix[i]) + self.abstentions_by_class[i] != counts.support
                or sum(row[i] for row in matrix) != counts.predicted
            ):
                raise ValueError("per-step confusion and abstentions disagree with class scores")
        return self


class _Confidence(MetricRecord):
    segment_draws_pcg64: list[Score] | None = None
    seed: Count
    repetitions: Annotated[int, Field(gt=0)]
    confidence_level: Score
    experiment_count: Annotated[int, Field(gt=0)]
    segment_macro_f1_percentile_interval: list[Score] | None
    equal_source_macro_f1_percentile_interval: list[Score] | None = None
    point_macro_f1_percentile_interval: list[Score] | None
    point_macro_f1_undefined_draws: Count | None = None
    boundary_f1_percentile_interval: list[Score] | None
    typed_boundary_f1_percentile_interval: list[Score] | None
    boundary_f1_undefined_draws: Count | None = None
    typed_boundary_f1_undefined_draws: Count | None = None

    def check_population(self, experiments: list[_Experiment]) -> None:
        if self.experiment_count == 1:
            return
        check_bootstrap_f1(
            [e.segment_counts for e in experiments],
            self.segment_macro_f1_percentile_interval,
            self.segment_draws_pcg64,
        )
        support: list[tuple[set[int], int]] = [
            (set(), self.repetitions),
            (set(range(len(experiments))), 0),
        ]
        for rows, interval, missing in (
            (
                [e.point_counts for e in experiments],
                self.point_macro_f1_percentile_interval,
                self.point_macro_f1_undefined_draws,
            ),
            (
                [[e.boundary_counts] for e in experiments],
                self.boundary_f1_percentile_interval,
                self.boundary_f1_undefined_draws,
            ),
            (
                [[e.typed_boundary_counts] for e in experiments],
                self.typed_boundary_f1_percentile_interval,
                self.typed_boundary_f1_undefined_draws,
            ),
        ):
            if missing is not None:
                # Empty experiments add no counts to a defined draw. For per-step
                # F1, check_point_counts excludes false positives without labels.
                active = {i for i, counts in enumerate(rows) if any(any(row) for row in counts)}
                support.append((active, missing))
                rows = [rows[i] for i in active]
            if rows:
                check_bootstrap_f1(rows, interval)
        # All metrics use the same draws. A metric supported by a subset of
        # experiments must be undefined at least as often as the broader one.
        for a, missing_a in support:
            for b, missing_b in support:
                if missing_a < missing_b and a <= b:
                    raise ValueError("undefined bootstrap draws disagree with experiment support")

    @model_validator(mode="after")
    def ordered_limits(self) -> Self:
        if self.confidence_level != 0.95:
            raise ValueError("comparison requires 95% confidence intervals")
        draws = self.repetitions if self.experiment_count > 1 else 0
        if self.segment_draws_pcg64 is not None and len(self.segment_draws_pcg64) != draws:
            raise ValueError("saved interval scores must cover every bootstrap draw")
        legacy = (
            self.boundary_f1_undefined_draws is None
            and self.typed_boundary_f1_undefined_draws is None
        )
        for interval, undefined in (
            (self.segment_macro_f1_percentile_interval, 0),
            (self.point_macro_f1_percentile_interval, self.point_macro_f1_undefined_draws or 0),
            (self.boundary_f1_percentile_interval, self.boundary_f1_undefined_draws or 0),
            (
                self.typed_boundary_f1_percentile_interval,
                self.typed_boundary_f1_undefined_draws or 0,
            ),
        ):
            if undefined > draws:
                raise ValueError("undefined draw count exceeds the number of bootstrap samples")
            if interval is None:
                if draws and not undefined:
                    raise ValueError("defined bootstrap draws require a confidence interval")
            elif undefined or (not draws and not legacy):
                raise ValueError("confidence interval requires defined scores in every draw")
            elif len(interval) != 2 or interval[0] > interval[1]:
                raise ValueError("confidence intervals require two ordered endpoints")
        if self.segment_draws_pcg64:
            import numpy as np

            limits = np.quantile(self.segment_draws_pcg64, [0.025, 0.975])
            if self.segment_macro_f1_percentile_interval is None or any(
                not math.isclose(saved, calculated, rel_tol=0, abs_tol=1e-12)
                for saved, calculated in zip(
                    self.segment_macro_f1_percentile_interval, limits, strict=True
                )
            ):
                raise ValueError(
                    "stored interval differs from the percentiles of the saved bootstrap draws"
                )
        return self


class _Experiment(MetricRecord):
    reference_source: ReferenceSource | None = None
    experiment_id: str
    reference_grid_sha256: Sha256
    segment_macro_f1: Score
    point_macro_f1: Score
    boundary_f1: Score
    segment_counts: list[list[Count]]
    point_counts: list[list[Count]]
    boundary_counts: list[Count]
    typed_boundary_counts: list[Count]
    typed_boundary_f1: Score
    typed_boundary_lags: list[int]

    @model_validator(mode="after")
    def consistent_scores(self) -> Self:
        def f1(counts: list[int]) -> float:
            matched, false_positive, false_negative = counts
            denominator = 2 * matched + false_positive + false_negative
            return 2 * matched / denominator if denominator else 0.0

        for counts, score in (
            (self.segment_counts, self.segment_macro_f1),
            (self.point_counts, self.point_macro_f1),
        ):
            if len(counts) != 3 or any(len(row) != 3 for row in counts):
                raise ValueError("experiment direction counts require three rows of three values")
            if not math.isclose(sum(f1(row) for row in counts) / 3, score, abs_tol=1e-12):
                raise ValueError("experiment F1 disagrees with its counts")
        check_point_counts(self.point_counts)
        for (hits, _, missed), (steps, _, abstained_or_wrong) in zip(
            self.segment_counts, self.point_counts, strict=True
        ):
            if hits + missed > steps + abstained_or_wrong:
                raise ValueError(
                    "reference intervals exceed their classified steps in an experiment"
                )
            if hits > steps:
                raise ValueError("matched intervals exceed correctly classified steps")
        for boundary_counts, score in (
            (self.boundary_counts, self.boundary_f1),
            (self.typed_boundary_counts, self.typed_boundary_f1),
        ):
            if len(boundary_counts) != 3 or not math.isclose(
                f1(boundary_counts), score, abs_tol=1e-12
            ):
                raise ValueError("experiment boundary F1 disagrees with its counts")
        matched, false_positive, false_negative = self.typed_boundary_counts
        timing_matches, extra, missed = self.boundary_counts
        if (
            matched > timing_matches
            or matched + false_positive > timing_matches + extra
            or matched + false_negative > timing_matches + missed
        ):
            raise ValueError("typed transitions must be a subset of timing boundaries")
        if (
            not matched
            <= len(self.typed_boundary_lags)
            <= matched + min(false_positive, false_negative)
        ):
            raise ValueError("experiment alignment size disagrees with typed boundary counts")
        return self


class _Evaluation(MetricRecord):
    evaluation_version: Literal["2.3", "2.4", "2.5"]
    scope: Literal["fixed_model_validation", "controlled_final_benchmark"]
    model_version_id: Identifier
    bundle_sha256: Sha256
    dataset_sha256: Sha256
    reference_sha256: Sha256
    reference_policy: Identifier
    reference_kind: Literal["automatic", "human"]
    training_reference_kind: Literal["automatic", "human"]
    training_reference_policy: Identifier
    training_reference_sha256: Sha256
    validation_selection_reference_sha256: Sha256
    analysis_profile_sha256: Sha256
    decoder_version: Identifier
    inference_runtime: dict[str, JsonValue]
    mixed_interval_scores: MixedIntervalScores | None = None
    equal_source_macro_f1: Score | None = None
    primary_metric: Literal["segment_macro_f1", "equal_source_macro_f1"] = "segment_macro_f1"
    segment_macro_f1: Score
    point_macro_f1: Score
    segment_metrics: DirectionScores
    strict_segment_metrics: DirectionScores | None = None
    interval_agreement: _IntervalAgreement | None = None
    point_metrics: _PointScores
    boundary_metrics: _BoundaryScores
    typed_boundary_metrics: _TypedBoundaryScores
    fragmentation: _Fragmentation
    coverage: _Coverage
    experiment_count: Annotated[int, Field(gt=0)]
    instrument_sequence_count: Annotated[int, Field(gt=0)]
    confidence_intervals: _Confidence
    experiment_statistics: list[_Experiment]

    def _validate_mixed_scores(self) -> None:
        summary = self.mixed_interval_scores
        if self.primary_metric == "equal_source_macro_f1" and summary is None:
            raise ValueError("Equal-source evaluation requires source scores.")
        expected = summary.equal_source_macro_f1 if summary is not None else None
        if "equal_source_macro_f1" in self.model_fields_set:
            if self.equal_source_macro_f1 != expected:
                raise ValueError("Equal-source macro-F1 differs from its source scores.")
        elif summary is not None:
            self.equal_source_macro_f1 = expected
        if summary is not None:
            if summary.pooled_macro_f1 != self.segment_macro_f1 or any(
                row.reference_source is None for row in self.experiment_statistics
            ):
                raise ValueError("Mixed scores differ from the pooled score or experiment sources.")
            summary.check_counts(
                (r.reference_source, r.segment_counts) for r in self.experiment_statistics
            )

    @model_validator(mode="after")
    def consistent_summary(self) -> Self:
        if (
            self.segment_macro_f1 != self.segment_metrics.macro_f1
            or self.point_macro_f1 != self.point_metrics.macro_f1
            or len({item.experiment_id for item in self.experiment_statistics})
            != self.experiment_count
            or len(self.experiment_statistics) != self.experiment_count
            or self.confidence_intervals.experiment_count != self.experiment_count
        ):
            raise ValueError("evaluation summary differs from class or experiment metrics")
        if (
            not self.experiment_count
            <= self.instrument_sequence_count
            <= self.coverage.observed_step_count
        ):
            raise ValueError(
                "instrument series must cover every experiment and contain observed steps"
            )
        self._validate_mixed_scores()
        if self.evaluation_version != "2.3" and (
            self.confidence_intervals.boundary_f1_undefined_draws is None
            or self.confidence_intervals.typed_boundary_f1_undefined_draws is None
        ):
            raise ValueError("evaluation requires undefined draw counts for boundary metrics")
        if (
            self.evaluation_version == "2.5"
            and self.confidence_intervals.point_macro_f1_undefined_draws is None
        ):
            raise ValueError("evaluation requires an undefined draw count for per-step macro-F1")
        if self.segment_metrics.iou_threshold != 0.5:
            raise ValueError("unsupported interval matching IoU threshold")
        strict = self.strict_segment_metrics
        if strict is not None:
            if strict.iou_threshold != 0.75:
                raise ValueError("unsupported strict interval matching IoU threshold")
            for name in self.segment_metrics.class_names:
                primary, tighter = self.segment_metrics.per_class[name], strict.per_class[name]
                if (primary.support, primary.predicted) != (
                    tighter.support,
                    tighter.predicted,
                ) or tighter.matched > primary.matched:
                    raise ValueError("strict interval counts disagree with the primary evaluation")
        reference_steps = sum(item.support for item in self.point_metrics.per_class.values())
        eligible_predicted_steps = sum(
            item.predicted for item in self.point_metrics.per_class.values()
        )
        predictions_without_reference = (
            self.coverage.predicted_classified_step_count - eligible_predicted_steps
        )
        unlabeled_steps = self.coverage.observed_step_count - reference_steps
        if (
            self.point_metrics.unavailable_reference_count is not None
            and self.point_metrics.unavailable_reference_count != unlabeled_steps
        ):
            raise ValueError("per-step unavailable reference count disagrees with coverage")
        if (
            reference_steps != self.coverage.reference_classified_step_count
            or not 0 <= predictions_without_reference <= unlabeled_steps
            or (
                reference_steps
                and not math.isclose(
                    eligible_predicted_steps / reference_steps,
                    self.coverage.eligible_prediction_coverage or 0.0,
                    abs_tol=1e-12,
                )
            )
            or sum(item.support for item in self.segment_metrics.per_class.values())
            != self.fragmentation.reference.interval_count
            or sum(item.predicted for item in self.segment_metrics.per_class.values())
            != self.fragmentation.predicted.interval_count
        ):
            raise ValueError("coverage or interval totals disagree with class counts")
        if not self.fragmentation.reference.covers_steps(reference_steps) or not (
            self.fragmentation.predicted.covers_steps(self.coverage.predicted_classified_step_count)
        ):
            raise ValueError(
                "interval durations cannot cover the recorded number of classified steps"
            )
        for key, metrics in (
            ("segment_counts", self.segment_metrics),
            ("point_counts", self.point_metrics),
        ):
            for index, name in enumerate(self.segment_metrics.class_names):
                score = metrics.per_class[name]
                actual = [
                    sum(getattr(item, key)[index][column] for item in self.experiment_statistics)
                    for column in range(3)
                ]
                if actual != [
                    score.matched,
                    score.predicted - score.matched,
                    score.support - score.matched,
                ]:
                    raise ValueError("experiment direction counts disagree with evaluation totals")
        if self.interval_agreement is not None:
            self.interval_agreement.check_population(
                self.segment_metrics, strict, self.experiment_statistics
            )
        for key, boundaries in (
            ("boundary_counts", self.boundary_metrics),
            ("typed_boundary_counts", self.typed_boundary_metrics),
        ):
            totals = [
                sum(getattr(item, key)[column] for item in self.experiment_statistics)
                for column in range(3)
            ]
            if totals != [
                boundaries.matched,
                boundaries.predicted_count - boundaries.matched,
                boundaries.reference_count - boundaries.matched,
            ]:
                raise ValueError("experiment boundary counts disagree with evaluation totals")
        self.confidence_intervals.check_population(self.experiment_statistics)
        confidence = self.confidence_intervals
        if confidence.equal_source_macro_f1_percentile_interval is not None:
            if self.mixed_interval_scores is None:
                raise ValueError("Equal-source interval requires source scores")
            check_equal_source_interval(
                (
                    (row.experiment_id, row.reference_source, row.segment_counts)
                    for row in self.experiment_statistics
                ),
                confidence.equal_source_macro_f1_percentile_interval,
                seed=confidence.seed,
                repetitions=confidence.repetitions,
            )
        from regimex.evaluation import lag_summary

        lags = [lag for item in self.experiment_statistics for lag in item.typed_boundary_lags]
        if self.typed_boundary_metrics.alignment.signed_lag_steps.model_dump() != lag_summary(lags):
            raise ValueError("typed lag summary disagrees with experiment alignments")
        return self


def _paired_comparison(reference: _Evaluation, candidate: _Evaluation) -> dict[str, JsonValue]:
    import numpy as np

    from regimex.evaluation import ExperimentCounts, paired_bootstrap

    def counts(value: _Evaluation) -> dict[str, ExperimentCounts]:
        return {
            item.experiment_id: (
                np.asarray(item.segment_counts, dtype=np.int64),
                np.asarray(item.point_counts, dtype=np.int64),
                np.asarray(item.boundary_counts, dtype=np.int64),
                np.asarray(item.typed_boundary_counts, dtype=np.int64),
            )
            for item in value.experiment_statistics
        }

    result: dict[str, JsonValue] = {
        "reference_model_version_id": reference.model_version_id,
        "candidate_model_version_id": candidate.model_version_id,
        **paired_bootstrap(
            counts(reference),
            counts(candidate),
            repetitions=reference.confidence_intervals.repetitions,
            seed=reference.confidence_intervals.seed,
            index_samples=paired_draws(
                reference.experiment_count,
                reference.confidence_intervals.repetitions,
                reference.confidence_intervals.seed,
            ),
        ),
    }
    if reference.primary_metric == candidate.primary_metric == "equal_source_macro_f1":
        paired = compare_interval_scores(
            reference.model_dump(mode="json"),
            candidate.model_dump(mode="json"),
            scope=reference.scope,
        )
        result["equal_source_difference"] = paired.model_dump(mode="json")
    return result


def render_model_comparison(evaluations: tuple[dict[str, JsonValue], ...], output: Path) -> None:
    """Create an offline comparison of fixed models evaluated on identical references.

    Inputs are the saved JSON reports returned by the administrative evaluation
    workflow. This renderer neither authorizes nor performs final evaluation.
    """
    parsed = tuple(_Evaluation.model_validate(item) for item in evaluations)
    if len(parsed) < 2:
        raise ValueError("comparison requires at least two fixed-model evaluations")
    if len({item.model_version_id for item in parsed}) != len(parsed):
        raise ValueError("comparison model version IDs must be unique")
    if len({item.bundle_sha256 for item in parsed}) != len(parsed):
        raise ValueError("A model bundle cannot identify multiple model versions")
    first = parsed[0]
    shared = (
        "evaluation_version",
        "scope",
        "dataset_sha256",
        "reference_sha256",
        "reference_policy",
        "reference_kind",
        "analysis_profile_sha256",
        "decoder_version",
        "experiment_count",
        "instrument_sequence_count",
    )
    source_by_group: dict[str, ReferenceSource] = {}
    for evaluation in parsed:
        if evaluation.mixed_interval_scores is not None:
            for entry in evaluation.experiment_statistics:
                source = entry.reference_source
                if (
                    source is None
                    or source_by_group.setdefault(entry.experiment_id, source) != source
                ):
                    raise ValueError(
                        "Comparison assigns an experiment to different reference sources."
                    )
    for item in parsed[1:]:
        if any(getattr(item, key) != getattr(first, key) for key in shared):
            raise ValueError("comparison requires the same dataset, references and analysis policy")
        reference_experiments = {
            entry.experiment_id: entry for entry in first.experiment_statistics
        }
        for entry in item.experiment_statistics:
            expected = reference_experiments.get(entry.experiment_id)
            if expected is None or (
                entry.reference_grid_sha256 != expected.reference_grid_sha256
                or any(
                    actual[0] + actual[2] != wanted[0] + wanted[2]
                    for name in ("segment_counts", "point_counts")
                    for actual, wanted in zip(
                        getattr(entry, name), getattr(expected, name), strict=True
                    )
                )
                or entry.boundary_counts[0] + entry.boundary_counts[2]
                != expected.boundary_counts[0] + expected.boundary_counts[2]
                or entry.typed_boundary_counts[0] + entry.typed_boundary_counts[2]
                != expected.typed_boundary_counts[0] + expected.typed_boundary_counts[2]
            ):
                raise ValueError("comparison reference populations differ within an experiment")
        if (
            {entry.experiment_id for entry in item.experiment_statistics}
            != {entry.experiment_id for entry in first.experiment_statistics}
            or item.boundary_metrics.tolerance_steps != first.boundary_metrics.tolerance_steps
            or item.fragmentation.reference != first.fragmentation.reference
            or item.coverage.observed_step_count != first.coverage.observed_step_count
            or item.coverage.reference_classified_step_count
            != first.coverage.reference_classified_step_count
            or any(
                getattr(item.confidence_intervals, key) != getattr(first.confidence_intervals, key)
                for key in ("seed", "repetitions", "confidence_level")
            )
            or any(
                getattr(item, name).per_class[direction].support
                != getattr(first, name).per_class[direction].support
                for name in ("segment_metrics", "point_metrics")
                for direction in DIRECTION_NAMES
            )
        ):
            raise ValueError("comparison evaluation populations or uncertainty policies differ")
    payload = {
        "version": COMPARISON_VERSION,
        "evaluations": [item.model_dump(mode="json") for item in parsed],
        "evaluation_sha256": [content_hash(item) for item in evaluations],
        "paired_comparisons": [_paired_comparison(first, item) for item in parsed[1:]],
    }
    encoded = (
        json.dumps(payload, ensure_ascii=True, allow_nan=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    with output_directory(output) as target:
        (target / "LICENSES.md").write_bytes(license_notices().encode("utf-8"))
        (target / "index.html").write_text(
            report_assets("model-comparison.html").replace("__COMPARISON_JSON__", encoded),
            encoding="utf-8",
        )
        (target / "comparison.js").write_text(
            report_assets("model-comparison.js"), encoding="utf-8"
        )
        css = report_assets("report-theme.css", "model-comparison.css")
        (target / "comparison.css").write_text(css, encoding="utf-8")
        write_json(target / "evaluations.json", list(evaluations))
        write_json(target / "paired-comparisons.json", payload["paired_comparisons"])
        write_json(
            target / "report-manifest.json",
            {
                "version": COMPARISON_VERSION,
                "evaluation_sha256": payload["evaluation_sha256"],
                "files": {path.name: digest(path) for path in sorted(target.iterdir())},
            },
        )

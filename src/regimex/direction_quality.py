"""Pooled interval scores from per-group counts supplied by an offline evaluator."""

import hashlib
import math
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from regimex.contracts import Count, StrictModel
from regimex.json_input import decode_json
from regimex.mixed_scores import ReferenceSource, interval_macro_f1
from regimex.model_bundles import TrainingEvidence
from regimex.operations import Sha256
from regimex.storage import content_hash, read_file

type Reference = ReferenceSource
type Split = Literal["train", "validation", "independent"]
type IntervalMetric = Literal["decoded_segment_macro_f1/iou-0.50"]
type IntervalCounts = tuple[Count, Count, Count]
type ValidationAggregation = Literal["equal_reference_weight"]
COMPOSITE_REFERENCE_POLICY = "simulator-and-known-direction"


class GroupCounts(StrictModel):
    group_sha256: Sha256
    # The evaluator pools all instruments and paired views that share a group.
    counts: tuple[IntervalCounts, IntervalCounts, IntervalCounts]


class CohortIdentity(StrictModel):
    reference: Reference
    split: Split
    reference_sha256: Sha256


class MeasuredCohort(CohortIdentity):
    groups: Annotated[tuple[GroupCounts, ...], Field(min_length=1)]


class DirectionScore(CohortIdentity):
    group_count: Annotated[int, Field(gt=0)]
    interval_macro_f1: Annotated[float, Field(ge=0, le=1)]
    cohort_sha256: Sha256
    measurement_sha256: Sha256


def _validate_cells(rows: tuple[CohortIdentity, ...]) -> None:
    cohorts: set[tuple[Reference, Split]] = set()
    reference_cells: dict[str, tuple[Reference, Split]] = {}
    for row in rows:
        cell = (row.reference, row.split)
        if cell in cohorts:
            raise ValueError("Each reference and split must have a single direction score.")
        cohorts.add(cell)
        previous = reference_cells.setdefault(row.reference_sha256, cell)
        if previous[0] != row.reference:
            raise ValueError("A reference digest cannot identify two different reference types.")
        if previous[1] != row.split:
            raise ValueError("The same reference digest cannot belong to multiple splits.")


class DirectionQualityEvidence(StrictModel):
    metric: IntervalMetric
    bundle_sha256: Sha256
    protocol_sha256: Sha256
    report_sha256: Sha256
    validation_aggregation: ValidationAggregation | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    rows: Annotated[tuple[DirectionScore, ...], Field(min_length=1, max_length=6)]

    def _selection_components(self, training: TrainingEvidence) -> set[str]:
        if self.validation_aggregation is None:
            return set()
        identity = training.validation_references
        rows = [row for row in self.rows if row.split == "validation"]
        pair = {row.reference: row for row in rows}
        if (
            identity.kind != "automatic"
            or identity.policy != COMPOSITE_REFERENCE_POLICY
            or len(rows) != 2
            or pair.keys() != {"simulator", "known_direction"}
        ):
            raise ValueError("Equal-weight validation requires both declared selection references.")
        # The selection manifest commits to these roles in this order, independent of report order.
        digests = [pair["simulator"].reference_sha256, pair["known_direction"].reference_sha256]
        if len(set(digests)) != 2 or content_hash(digests) != identity.content_sha256:
            raise ValueError("The validation reference pair differs from the selection manifest.")
        mean = sum(row.interval_macro_f1 for row in rows) / 2
        if not math.isclose(mean, training.validation_segment_macro_f1, rel_tol=0, abs_tol=1e-12):
            raise ValueError("Equal-weight validation must reproduce the bundle's selection score.")
        return set(digests)

    def validate_for(self, bundle_sha256: str, training: TrainingEvidence) -> None:
        if self.bundle_sha256 != bundle_sha256:
            raise ValueError("Direction scores belong to another bundle.")
        _validate_cells(self.rows)
        cohorts: dict[str, int] = {}
        measurements: dict[str, tuple[str, float]] = {}
        cohort_splits: dict[str, Split] = {}
        for row in self.rows:
            if cohort_splits.setdefault(row.cohort_sha256, row.split) != row.split:
                raise ValueError("Direction evidence splits contain overlapping groups.")
            if cohorts.setdefault(row.cohort_sha256, row.group_count) != row.group_count:
                raise ValueError("A cohort identity cannot describe different numbers of groups")
            value = (row.cohort_sha256, row.interval_macro_f1)
            if measurements.setdefault(row.measurement_sha256, value) != value:
                raise ValueError("A measurement digest cannot describe different groups or scores")
        train_labels = [training.labels]
        validation_labels = [training.validation_references]
        train = {s.references_sha256 for s in training.additional_training_sources}
        complete_lineage = True
        for parent in training.iter_parent_models():
            train_labels.append(parent.labels)
            validation_labels.append(parent.validation_references)
            if parent.additional_training_reference_hashes is not None:
                train.update(parent.additional_training_reference_hashes)
            elif parent.additional_dataset_hashes:
                complete_lineage = False
        catalogued = {r.content_sha256: r.kind for r in (*train_labels, *validation_labels)}
        train.update(r.content_sha256 for r in train_labels)
        validation = {r.content_sha256 for r in validation_labels}
        components = self._selection_components(training)
        if components & train:
            raise ValueError("The validation reference pair overlaps training labels.")
        validation.update(components)
        exposed = train | validation
        # A report can reveal a parent's composite reference even when its rows claim
        # to be independent. Recognize such commitments without admitting selection scores.
        commitments = {
            identity.content_sha256
            for identity in (*train_labels, *validation_labels)
            if identity.policy == COMPOSITE_REFERENCE_POLICY
        }
        if commitments:
            simulator = {r.reference_sha256 for r in self.rows if r.reference == "simulator"}
            drift = {r.reference_sha256 for r in self.rows if r.reference == "known_direction"}
            for exchange_digest in simulator:
                for drift_digest in drift:
                    if content_hash([exchange_digest, drift_digest]) in commitments:
                        exposed.update((exchange_digest, drift_digest))
        for row in self.rows:
            if row.reference_sha256 in commitments:
                raise ValueError("A single-source score must identify its component references.")
            if row.split == "train" and row.reference_sha256 not in train:
                raise ValueError("Training scores must identify references used to fit the model.")
            if row.split == "validation" and row.reference_sha256 not in validation:
                raise ValueError("Validation scores must identify the model selection references.")
            if (
                row.split == "validation"
                and row.reference_sha256 == training.validation_references.content_sha256
                and not math.isclose(
                    row.interval_macro_f1,
                    training.validation_segment_macro_f1,
                    rel_tol=0,
                    abs_tol=1e-12,
                )
            ):
                raise ValueError(
                    "Full validation scores must reproduce the bundle's selection score."
                )
            if row.split == "independent":
                if row.reference_sha256 in exposed:
                    raise ValueError("Independent scores refer to training or validation labels.")
                if not complete_lineage:
                    raise ValueError(
                        "Independent scores require the parents' supplemental training references."
                    )
            kind = catalogued.get(row.reference_sha256)
            if kind is not None and (kind != "automatic" or row.reference != "simulator"):
                raise ValueError("Direction reference type differs from the bundle's labels.")


class DirectionQualityReport(StrictModel):
    metric: IntervalMetric
    class_names: tuple[Literal["sideways"], Literal["growth"], Literal["decline"]]
    bundle_sha256: Sha256
    protocol_sha256: Sha256
    validation_aggregation: ValidationAggregation | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    rows: Annotated[tuple[MeasuredCohort, ...], Field(min_length=1, max_length=6)]

    def summarize(self, report_sha256: str) -> DirectionQualityEvidence:
        scores: list[DirectionScore] = []
        _validate_cells(self.rows)
        splits: dict[str, Split] = {}
        for row in self.rows:
            groups = sorted(row.groups, key=lambda group: group.group_sha256)
            ids = [group.group_sha256 for group in groups]
            if len(ids) != len(set(ids)):
                raise ValueError("A group may only contribute once to the same direction score.")
            for identity in ids:
                if splits.setdefault(identity, row.split) != row.split:
                    raise ValueError("Direction report splits contain overlapping groups.")
            totals = [[0, 0, 0] for _ in range(3)]
            for group in groups:
                for total, counts in zip(totals, group.counts, strict=True):
                    for index, count in enumerate(counts):
                        total[index] += count
            if not any(tp + fn for tp, _, fn in totals):
                raise ValueError("Direction scores require reference intervals.")
            scores.append(
                DirectionScore(
                    reference=row.reference,
                    split=row.split,
                    reference_sha256=row.reference_sha256,
                    group_count=len(ids),
                    interval_macro_f1=interval_macro_f1(totals),
                    cohort_sha256=content_hash(ids),
                    measurement_sha256=content_hash([g.model_dump(mode="json") for g in groups]),
                )
            )
        return DirectionQualityEvidence(
            metric=self.metric,
            bundle_sha256=self.bundle_sha256,
            protocol_sha256=self.protocol_sha256,
            report_sha256=report_sha256,
            validation_aggregation=self.validation_aggregation,
            rows=tuple(scores),
        )


def read_direction_quality(path: Path) -> DirectionQualityEvidence:
    data = read_file(path, 8 * 1024**2)
    decode_json(data)
    return DirectionQualityReport.model_validate_json(data).summarize(
        hashlib.sha256(data).hexdigest()
    )

"""Public fields of administrative jobs returned by the catalog, training and benchmark APIs."""

from datetime import UTC, datetime
from typing import Annotated
from uuid import UUID

from pydantic import AwareDatetime, Field, JsonValue

from regimex.admin_contracts import (
    AdminRunRecord,
    EvaluationSpec,
    ImportedTrainingSpec,
    TrainingSpec,
)
from regimex.api_operations import OperationView
from regimex.contracts import Identifier, StrictModel
from regimex.external_evaluations import ExternalEvaluation
from regimex.external_latency import ExternalLatencyEvidence
from regimex.history_contracts import DisplayName
from regimex.model_registry import canonical_architecture_id, configured_parameter_count
from regimex.training_statistics import TrainingRunStatistics


class ImportedTrainingView(ImportedTrainingSpec):
    external_evaluations: tuple[ExternalEvaluation, ...]
    external_latency: ExternalLatencyEvidence | None


class AdminRunView(StrictModel):
    run_id: UUID
    job: OperationView
    output: dict[str, JsonValue] | None
    weights_deletion_id: UUID | None = None
    archived_at: AwareDatetime | None = None
    polling_url: str
    training: TrainingSpec | ImportedTrainingView | None = None
    final_benchmark_id: Identifier | None = Field(
        default=None, exclude_if=lambda item: item is None
    )
    external_evaluations: tuple[ExternalEvaluation, ...] = Field(
        default=(), exclude_if=lambda items: not items
    )
    external_latency: ExternalLatencyEvidence | None = Field(
        default=None, exclude_if=lambda item: item is None
    )
    trainable_parameters: int | None = None
    statistics: TrainingRunStatistics | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    display_name: DisplayName | None = None
    name_revision: Annotated[int, Field(ge=0)] = 0


_PUBLIC_FIELDS = frozenset(
    {
        "dataset_id",
        "dataset_sha256",
        "reference_set_id",
        "reference_sha256",
        "model_version_id",
        "architecture_id",
        "bundle_sha256",
        "manifest_sha256",
        "quality_status",
        "validation_segment_macro_f1",
        "evaluation_run_id",
        "published_model_version_id",
    }
)
_TRAINING_FIELDS = _PUBLIC_FIELDS | {"versions"}


def _public_output(record: AdminRunRecord) -> dict[str, JsonValue] | None:
    if record.output is None:
        return None
    training = isinstance(record.spec, (TrainingSpec, ImportedTrainingSpec))
    fields = _TRAINING_FIELDS if training else _PUBLIC_FIELDS
    output = {key: value for key, value in record.output.items() if key in fields}
    if isinstance(architecture := output.get("architecture_id"), str):
        output["architecture_id"] = canonical_architecture_id(architecture)
    return output


def admin_run_view(record: AdminRunRecord, *, include_final: bool = False) -> AdminRunView:
    training: TrainingSpec | ImportedTrainingView | None = None
    count = None
    statistics = None
    evaluations: tuple[ExternalEvaluation, ...] = ()
    latency = None
    benchmark_id = None
    if isinstance(record.spec, ImportedTrainingSpec):
        training = ImportedTrainingView(
            **record.spec.model_dump(),
            external_evaluations=record.external_evaluations,
            external_latency=record.external_latency,
        )
        parameters = (training.configuration or {}).get("parameters")
        if isinstance(parameters, dict):
            count = configured_parameter_count(training.architecture_id, parameters)
    elif isinstance(record.spec, TrainingSpec):
        training = record.spec
        evaluations = record.external_evaluations
        latency = record.external_latency
        statistics = TrainingRunStatistics.from_operation(
            record.operation, record.output, now=datetime.now(UTC)
        )
        saved_count = (record.output or {}).get("trainable_parameters")
        count = (
            saved_count
            if type(saved_count) is int
            else configured_parameter_count(training.architecture_id, training.parameters)
        )
    elif include_final and isinstance(record.spec, EvaluationSpec):
        benchmark_id = record.spec.benchmark_id

    if training is not None:
        training = training.model_copy(
            update={"architecture_id": canonical_architecture_id(training.architecture_id)}
        )
    return AdminRunView(
        run_id=record.run_id,
        job=OperationView.from_operation(record.operation),
        training=training,
        final_benchmark_id=benchmark_id,
        external_evaluations=evaluations,
        external_latency=latency,
        trainable_parameters=count,
        statistics=statistics,
        display_name=record.display_name,
        name_revision=record.name_revision,
        output=_public_output(record),
        weights_deletion_id=record.weights_deletion_id,
        archived_at=record.archived_at,
        polling_url=f"/api/v1/admin-runs/{record.run_id}",
    )

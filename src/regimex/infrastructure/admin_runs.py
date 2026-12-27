"""Administrative run reads. A row binds the request, reservation and operation at one instant."""

import hashlib
from dataclasses import dataclass
from datetime import datetime
from typing import cast
from uuid import UUID

from psycopg.rows import class_row
from psycopg.types.json import Jsonb
from pydantic import JsonValue, RootModel, TypeAdapter

from regimex.admin_contracts import (
    AdminKind,
    AdminRunRecord,
    AdminSpec,
    EvaluationSpec,
    ImportedTrainingSpec,
    PublicationSpec,
    TrainingArchiveFilter,
    TrainingSpec,
)
from regimex.external_evaluations import ExternalEvaluation
from regimex.external_latency import ExternalLatencyEvidence
from regimex.infrastructure.history_search import matching_architectures, search_query
from regimex.infrastructure.job_records import decode_operation
from regimex.infrastructure.read_sessions import Connection
from regimex.service_contracts import Conflict, NotFound
from regimex.storage import json_bytes

_SPEC = RootModel[AdminSpec | ImportedTrainingSpec]
_EVALUATIONS = TypeAdapter(tuple[ExternalEvaluation, ...])
_OUTPUT = TypeAdapter(dict[str, JsonValue])

_RUNS = """
    SELECT r.operation_id AS run_id, r.kind, r.request::text, r.output,
           o.document::text, o.owner_id, o.kind AS operation_kind, o.state, o.heartbeat_at,
           t.model_version_id, t.committed_model_version_id, t.dataset_id,
           t.labels_reference_set_id, t.validation_reference_set_id, t.external,
           t.display_name, COALESCE(t.name_revision, 0) AS name_revision, t.archived_at,
           t.external_evaluations::text, t.external_latency::text, m.weights_deletion_id,
           e.model_version_id AS evaluation_model_version_id,
           e.dataset_id AS evaluation_dataset_id, e.reference_set_id AS evaluation_reference_set_id,
           p.model_version_id AS publication_model_version_id,
           p.evaluation_run_id, p.imported_training_run_id
    FROM regimex_admin_runs r
    JOIN regimex_operations o ON o.operation_id = r.operation_id
    LEFT JOIN regimex_training_runs t ON t.operation_id = r.operation_id
    LEFT JOIN regimex_models m ON m.model_version_id = t.committed_model_version_id
    LEFT JOIN regimex_evaluation_requests e ON e.operation_id = r.operation_id
    LEFT JOIN regimex_publication_requests p ON p.operation_id = r.operation_id
"""


@dataclass(slots=True)
class _Run:
    run_id: UUID
    kind: str
    request: str
    output: object
    document: str
    owner_id: str
    operation_kind: str
    state: str
    heartbeat_at: datetime | None
    model_version_id: str | None
    committed_model_version_id: str | None
    dataset_id: str | None
    labels_reference_set_id: str | None
    validation_reference_set_id: str | None
    external: bool | None
    display_name: str | None
    name_revision: int
    archived_at: datetime | None
    external_evaluations: str | None
    external_latency: str | None
    weights_deletion_id: UUID | None
    evaluation_model_version_id: str | None
    evaluation_dataset_id: str | None
    evaluation_reference_set_id: str | None
    publication_model_version_id: str | None
    evaluation_run_id: UUID | None
    imported_training_run_id: UUID | None

    def _verify_reservation(self, spec: AdminSpec | ImportedTrainingSpec) -> None:
        expected_evaluation = (
            (spec.model_version_id, spec.dataset_id, spec.reference_set_id)
            if isinstance(spec, EvaluationSpec)
            else (None, None, None)
        )
        if (
            self.evaluation_model_version_id,
            self.evaluation_dataset_id,
            self.evaluation_reference_set_id,
        ) != expected_evaluation:
            raise Conflict("The registered evaluation request differs from the saved run.")
        expected_publication = (
            (spec.model_version_id, spec.evaluation_run_id, spec.imported_training_run_id)
            if isinstance(spec, PublicationSpec)
            else (None, None, None)
        )
        if (
            self.publication_model_version_id,
            self.evaluation_run_id,
            self.imported_training_run_id,
        ) != expected_publication:
            raise Conflict("The registered publication request differs from the saved run.")
        if not isinstance(spec, TrainingSpec | ImportedTrainingSpec):
            if self.model_version_id is not None:
                raise Conflict("Only training operations may own a training reservation.")
            return
        expected_commit = spec.model_version_id if self.state == "succeeded" else None
        inputs = (self.dataset_id, self.labels_reference_set_id, self.validation_reference_set_id)
        expected_inputs = (
            (spec.dataset_id, spec.labels_reference_set_id, spec.validation_reference_set_id)
            if isinstance(spec, TrainingSpec)
            else (None, None, None)
        )
        if (
            self.model_version_id != spec.model_version_id
            or self.committed_model_version_id != expected_commit
            or self.external != isinstance(spec, ImportedTrainingSpec)
            or inputs != expected_inputs
        ):
            raise Conflict("The training reservation differs from the saved run.")

    def record(self) -> AdminRunRecord:
        operation = decode_operation(
            (
                self.document,
                self.run_id,
                self.owner_id,
                self.operation_kind,
                self.state,
                self.heartbeat_at,
            )
        )
        if self.kind != operation.kind or operation.resource_id != str(self.run_id):
            raise Conflict("The administrative operation differs from its registered run.")
        spec = _SPEC.model_validate_json(self.request).root
        self._verify_reservation(spec)
        output = None if self.output is None else _OUTPUT.validate_python(self.output, strict=True)
        if (
            output is not None
            and hashlib.sha256(json_bytes(output)).hexdigest() != operation.result_sha256
        ):
            raise Conflict("Administrative output differs from its committed digest.")
        return AdminRunRecord(
            run_id=self.run_id,
            operation=operation,
            spec=spec,
            output=output,
            display_name=self.display_name,
            name_revision=self.name_revision,
            weights_deletion_id=self.weights_deletion_id,
            archived_at=self.archived_at,
            external_evaluations=_EVALUATIONS.validate_json(self.external_evaluations)
            if self.external_evaluations is not None
            else (),
            external_latency=ExternalLatencyEvidence.model_validate_json(self.external_latency)
            if self.external_latency is not None
            else None,
        )


def get(connection: Connection, run_id: UUID, *, owner_id: str | None) -> AdminRunRecord:
    """Only internal job execution can read without the caller's owner ID."""
    with connection.cursor(row_factory=class_row(_Run)) as cursor:
        row = cursor.execute(
            f"""
            {_RUNS}
            WHERE r.operation_id = %(run)s
              AND (%(owner)s::text IS NULL OR o.owner_id = %(owner)s)
            """,
            {"run": run_id, "owner": owner_id},
        ).fetchone()
    if row is None:
        raise NotFound()
    return row.record()


def for_model(connection: Connection, owner_id: str, version: str) -> AdminRunRecord | None:
    with connection.cursor(row_factory=class_row(_Run)) as cursor:
        row = cursor.execute(
            f"""
            {_RUNS}
            WHERE o.owner_id = %s AND t.model_version_id = %s
            """,
            (owner_id, version),
        ).fetchone()
    return row.record() if row is not None else None


def reusable_validation(
    connection: Connection, owner_id: str, spec: EvaluationSpec
) -> AdminRunRecord | None:
    # Older records omit the two defaults. Prefer a finished evaluation if several exist.
    with connection.cursor(row_factory=class_row(_Run)) as cursor:
        row = cursor.execute(
            f"""
            {_RUNS}
            WHERE o.owner_id = %s AND e.model_version_id = %s
              AND e.dataset_id = %s AND e.reference_set_id = %s
              AND (%s || r.request::jsonb) = %s
              AND o.state IN ('succeeded', 'queued', 'running', 'cancel_requested')
            ORDER BY (o.state = 'succeeded') DESC,
                     (o.document->>'created_at')::timestamptz, o.operation_id
            LIMIT 1
            """,
            (
                owner_id,
                spec.model_version_id,
                spec.dataset_id,
                spec.reference_set_id,
                Jsonb({"partition": "validation", "benchmark_id": None}),
                Jsonb(spec.model_dump(mode="json")),
            ),
        ).fetchone()
    return row.record() if row is not None else None


def recent_fits(
    connection: Connection, owner_id: str, dataset_id: str
) -> tuple[AdminRunRecord, ...]:
    with connection.cursor(row_factory=class_row(_Run)) as cursor:
        cursor.execute(
            f"""
            {_RUNS}
            WHERE o.owner_id = %s AND o.kind = 'training'
              AND o.state = 'succeeded' AND t.dataset_id = %s
            ORDER BY (o.document->>'created_at')::timestamptz DESC, r.operation_id DESC
            LIMIT 100
            """,
            (owner_id, dataset_id),
        )
        return tuple(row.record() for row in cursor)


def group_members(
    connection: Connection, owner_id: str, keys: list[str]
) -> tuple[AdminRunRecord, ...]:
    with connection.cursor(row_factory=class_row(_Run)) as cursor:
        cursor.execute(
            f"""
            {_RUNS}
            WHERE o.owner_id = %s AND o.kind = 'training' AND o.idempotency_key = ANY(%s)
            ORDER BY o.idempotency_key
            """,
            (owner_id, keys),
        )
        return tuple(row.record() for row in cursor)


def _validation_inputs(training: TrainingSpec | ImportedTrainingSpec) -> tuple[str, dict[str, str]]:
    # Imported fits refer to immutable input digests. Native runs pin the actual IDs.
    if isinstance(training, ImportedTrainingSpec):
        identity = "d.content_sha256 = %(population)s AND rs.content_sha256 = %(references)s"
        parameters = {
            "population": training.evidence.validation_population_sha256,
            "references": training.evidence.validation_references.content_sha256,
        }
    else:
        identity = "d.dataset_id = %(dataset)s AND rs.reference_set_id = %(reference_set)s"
        parameters = {
            "dataset": training.dataset_id,
            "reference_set": training.validation_reference_set_id,
        }
    return (
        f"""
        (e.dataset_id, e.reference_set_id) IN (
            SELECT d.dataset_id, rs.reference_set_id
            FROM regimex_datasets d
            JOIN regimex_reference_sets rs USING (dataset_id, owner_id)
            WHERE d.owner_id = %(owner)s AND rs.partition = 'validation' AND {identity}
        )
    """,
        parameters,
    )


def saved_validation_identity(
    connection: Connection, owner_id: str, training: TrainingSpec | ImportedTrainingSpec
) -> tuple[UUID, str] | None:
    inputs, parameters = _validation_inputs(training)
    row = connection.execute(
        f"""
        SELECT e.run_id, obj.sha256
        FROM regimex_evaluation_records e
        JOIN regimex_objects obj ON obj.object_key = e.report_key
        JOIN regimex_operations o ON o.operation_id = e.run_id
        WHERE e.owner_id = %(owner)s AND e.model_version_id = %(version)s
          AND o.owner_id = e.owner_id AND o.kind = 'evaluation' AND o.state = 'succeeded'
          AND {inputs}
        ORDER BY (o.document->>'created_at')::timestamptz, e.run_id
        LIMIT 1
        """,
        {"owner": owner_id, "version": training.model_version_id, **parameters},
    ).fetchone()
    return None if row is None else (cast(UUID, row[0]), cast(str, row[1]))


def _training_actions(
    training: TrainingSpec | ImportedTrainingSpec, *, include_final: bool
) -> tuple[str, dict[str, str]]:
    inputs, parameters = _validation_inputs(training)
    parameters["version"] = training.model_version_id
    actions = [
        "(r.kind = 'publication' AND p.model_version_id = %(version)s)",
        f"""(r.kind = 'evaluation' AND r.request->>'benchmark_id' IS NULL
            AND COALESCE(r.request->>'partition', 'validation') = 'validation'
            AND e.model_version_id = %(version)s AND {inputs})""",
    ]
    if include_final and isinstance(training, TrainingSpec) and training.benchmark_selection_id:
        parameters["benchmark"] = training.benchmark_selection_id
        actions.append(
            """(r.kind = 'evaluation' AND r.request->>'partition' = 'test'
                AND r.request->>'benchmark_id' = %(benchmark)s
                AND e.model_version_id = %(version)s)"""
        )
    return "(" + " OR ".join(actions) + ")", parameters


def history(
    connection: Connection,
    owner_id: str,
    *,
    kind: AdminKind | None,
    training: TrainingSpec | ImportedTrainingSpec | None,
    include_final: bool,
    archive: TrainingArchiveFilter,
    q: str,
    limit: int,
    offset: int,
) -> tuple[AdminRunRecord, ...]:
    filters = ["o.owner_id = %(owner)s"]
    parameters: dict[str, object] = {"owner": owner_id, "limit": limit, "offset": offset}
    if kind is not None:
        filters.append("r.kind = %(kind)s")
        parameters["kind"] = kind
    if archive == "active":
        filters.append("t.archived_at IS NULL")
    elif archive == "archived":
        filters.append("t.archived_at IS NOT NULL")
    if search := search_query(q):
        if kind != "training":
            raise ValueError("Only training runs support history search.")
        filters.append(
            """(strpos(concat_ws(' ', t.display_name_search, t.identifiers_search,
                                t.operation_id::text), %(search)s) > 0
                OR r.request->>'architecture_id' = ANY(%(architectures)s))"""
        )
        parameters.update(search=search, architectures=matching_architectures(search))
    if training is not None:
        action_filter, values = _training_actions(training, include_final=include_final)
        filters.append(action_filter)
        parameters.update(values)
    with connection.cursor(row_factory=class_row(_Run)) as cursor:
        cursor.execute(
            f"""
            {_RUNS}
            WHERE {" AND ".join(filters)}
            ORDER BY (o.document->>'created_at')::timestamptz DESC, r.operation_id DESC
            LIMIT %(limit)s OFFSET %(offset)s
            """,
            parameters,
        )
        return tuple(row.record() for row in cursor)

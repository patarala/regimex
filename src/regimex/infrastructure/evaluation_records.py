"""Reconcile saved metrics, the private report and the operation that produced them."""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast
from uuid import UUID

import psycopg
from pydantic import JsonValue, ValidationError

from regimex.admin_contracts import EvaluationRecord, public_evaluation_metrics
from regimex.canonical_json import content_hash, json_bytes
from regimex.infrastructure.database import _checked_operation
from regimex.infrastructure.object_store import ObjectInfo
from regimex.operations import Operation, ResolvedModel
from regimex.report_contracts import MAX_REPORT_BYTES
from regimex.service_contracts import CapacityExceeded, Conflict, NotFound

Connection = psycopg.Connection[tuple[object, ...]]
type ReportReader = Callable[[ObjectInfo], dict[str, JsonValue]]


@dataclass(frozen=True, slots=True)
class EvaluationReceipt:
    record: EvaluationRecord
    metrics_sha256: str
    needs_report: bool

    def verified(self, read_report: ReportReader | None) -> EvaluationRecord:
        """Check report-only receipts after the database connection has been released."""
        if self.needs_report:
            if read_report is None:
                raise Conflict("The stored metrics require verification against the report.")
            metrics = public_evaluation_metrics(read_report(self.record.report))
            if content_hash(metrics) != self.metrics_sha256:
                raise Conflict("The stored metrics differ from the committed evaluation report.")
        return self.record

    def approved(self, digest: str | None) -> EvaluationRecord:
        """Recheck the approval inside the publication transaction without storage I/O."""
        if (digest is not None or self.needs_report) and digest != self.metrics_sha256:
            raise Conflict("The evaluation metrics do not match the publication approval.")
        return self.record


def _check_public_metrics(record: EvaluationRecord) -> None:
    if "validation_examples" in record.metrics:
        raise Conflict(
            "Validation examples belong in the private report, outside published metrics."
        )


def evaluation_output(record: EvaluationRecord) -> dict[str, JsonValue]:
    if record.report.size_bytes > MAX_REPORT_BYTES:
        raise CapacityExceeded("The evaluation report exceeds its byte limit.")
    _check_public_metrics(record)
    metrics = json_bytes(record.metrics)
    if len(metrics) > MAX_REPORT_BYTES:
        raise CapacityExceeded(f"Evaluation metrics must not exceed {MAX_REPORT_BYTES} bytes.")
    # The report can contain private examples, so its digest cannot verify the public subset.
    return {
        "evaluation_run_id": str(record.run_id),
        "report_sha256": record.report.sha256,
        "metrics_sha256": hashlib.sha256(metrics).hexdigest(),
        "quality_status": record.quality_status,
    }


_RECEIPT = (
    "obj.document,obj.object_key,obj.sha256,obj.size_bytes,obj.version_id,a.output,"
    "o.document,o.operation_id,o.owner_id,o.kind,o.state,o.heartbeat_at"
)
_REPORT_SOURCE = (
    "FROM regimex_evaluation_records e "
    "JOIN regimex_objects obj ON obj.object_key=e.report_key "
    "JOIN regimex_admin_runs a ON a.operation_id=e.run_id AND a.kind='evaluation' "
    "JOIN regimex_operations o ON o.operation_id=e.run_id AND o.owner_id=e.owner_id "
    "AND o.kind='evaluation' AND o.state='succeeded' "
)


def _check_receipt(
    report: ObjectInfo, row: tuple[object, ...]
) -> tuple[Operation, dict[str, JsonValue]]:
    document, key, digest, size, version, output, *operation_columns = row
    try:
        operation = _checked_operation(tuple(operation_columns))
        registered = ObjectInfo.model_validate(document)
    except ValidationError as exc:
        raise Conflict("The registered evaluation receipt is malformed.") from exc
    if (
        (report.key, report.sha256, report.size_bytes, report.version_id)
        != (key, digest, size, version)
        or report != registered
        or not isinstance(output, dict)
        or output.get("report_sha256") != report.sha256
        or output.get("evaluation_run_id") != str(operation.operation_id)
        or operation.resource_id != str(operation.operation_id)
        or content_hash(output) != operation.result_sha256
    ):
        raise Conflict(
            "The evaluation report differs from the registered object generation or receipt."
        )
    return operation, output


def read_report_object(connection: Connection, owner_id: str, run_id: UUID) -> ObjectInfo:
    # A private download needs only the object receipt, even for a multi-megabyte evaluation.
    row = connection.execute(
        f"SELECT e.document->'report',{_RECEIPT} {_REPORT_SOURCE}"
        "WHERE e.run_id=%s AND e.owner_id=%s",
        (run_id, owner_id),
    ).fetchone()
    if row is None:
        raise NotFound()
    try:
        report = ObjectInfo.model_validate(row[0])
    except ValidationError as exc:
        raise Conflict("The stored evaluation report metadata is malformed.") from exc
    _check_receipt(report, row[1:])
    return report


# These are single-row lookups by primary key. One statement keeps a consistent snapshot
# without asking the planner to enumerate join orders for the whole publication history.
_RECORD = f"""
    e.document::text,
    (SELECT q.model_version_id=e.model_version_id AND q.dataset_id=e.dataset_id
        AND q.reference_set_id=e.reference_set_id
        AND q.model_version_id=a.request->>'model_version_id'
        AND q.dataset_id=a.request->>'dataset_id'
        AND q.reference_set_id=a.request->>'reference_set_id'
     FROM regimex_evaluation_requests q WHERE q.operation_id=e.run_id),
    (SELECT ARRAY[m.model_version_id,m.bundle_sha256,m.document->>'inference_policy_sha256']
     FROM regimex_models m WHERE m.model_version_id=e.model_version_id),
    e.dataset_id,
    (SELECT d.content_sha256 FROM regimex_datasets d
     WHERE d.dataset_id=e.dataset_id AND d.owner_id=e.owner_id),
    e.reference_set_id,
    (SELECT s.content_sha256 FROM regimex_reference_sets s
     WHERE s.reference_set_id=e.reference_set_id AND s.dataset_id=e.dataset_id
       AND s.owner_id=e.owner_id AND s.partition=a.request->>'partition'),
    a.request->>'partition',
    {_RECEIPT}
"""


def _read_record(row: tuple[object, ...]) -> EvaluationReceipt:
    document, requested, model, dataset, data_hash, references, ref_hash, partition, *receipt = row
    try:
        record = EvaluationRecord.model_validate_json(cast(str, document))
    except ValidationError as exc:
        raise Conflict("The stored evaluation is malformed.") from exc
    operation, output = _check_receipt(record.report, tuple(receipt))
    if (
        requested is not True
        or output.get("quality_status") != record.quality_status
        or record.run_id != operation.operation_id
        or record.owner_id != operation.owner_id
        or model != [record.model_version_id, record.bundle_sha256, record.inference_policy_sha256]
        or operation.model != ResolvedModel.from_record(record)
        or (record.dataset_id, record.dataset_sha256) != (dataset, data_hash)
        or (record.reference_set_id, record.reference_sha256) != (references, ref_hash)
        or record.partition != partition
    ):
        raise Conflict("The stored evaluation differs from its registered identity.")
    _check_public_metrics(record)
    digest = content_hash(record.metrics)
    if "metrics_sha256" in output and output["metrics_sha256"] != digest:
        raise Conflict("The stored metrics differ from the committed evaluation.")
    # A report without private examples has exactly the public metrics digest.
    needs_report = "metrics_sha256" not in output and record.report.sha256 != digest
    return EvaluationReceipt(record, digest, needs_report)


def read_evaluation(connection: Connection, owner_id: str, run_id: UUID) -> EvaluationReceipt:
    row = connection.execute(
        f"SELECT {_RECORD} {_REPORT_SOURCE}WHERE e.run_id=%s AND e.owner_id=%s", (run_id, owner_id)
    ).fetchone()
    if row is None:
        raise NotFound()
    return _read_record(row)


def published_evaluation(connection: Connection, model_version_id: str) -> EvaluationReceipt | None:
    # Choose the latest publication first. An activation without an evaluation must never
    # inherit an older publication's scores.
    row = connection.execute(
        f"""
        SELECT (
            p.owner_id=e.owner_id AND p.model_version_id=e.model_version_id
            AND a.request->>'partition'='validation'
            AND (SELECT pr.evaluation_run_id=e.run_id AND pr.model_version_id=e.model_version_id
                 FROM regimex_publication_requests pr WHERE pr.operation_id=p.operation_id)
            AND (SELECT po.owner_id=e.owner_id AND po.state='succeeded' AND po.kind='publication'
                    AND po.document->'model'=o.document->'model'
                 FROM regimex_operations po WHERE po.operation_id=p.operation_id)
            AND (SELECT pa.kind='publication' AND pa.request->>'evaluation_run_id'=e.run_id::text
                    AND pa.request->>'model_version_id'=e.model_version_id
                 FROM regimex_admin_runs pa WHERE pa.operation_id=p.operation_id)
        ) AS approved,
        (SELECT pa.request->>'approved_metrics_sha256'
         FROM regimex_admin_runs pa WHERE pa.operation_id=p.operation_id),
        {_RECORD}
        {_REPORT_SOURCE}
        JOIN (
            SELECT evaluation_run_id,operation_id,owner_id,model_version_id
            FROM regimex_publication_audit WHERE model_version_id=%s
            ORDER BY published_at DESC,publication_id DESC LIMIT 1
        ) p ON p.evaluation_run_id=e.run_id
        """,
        (model_version_id,),
    ).fetchone()
    if row is None:
        return None
    if row[0] is not True:
        raise Conflict("The publication audit differs from the approved evaluation.")
    receipt = _read_record(row[2:])
    if row[1] is not None and row[1] != receipt.metrics_sha256:
        raise Conflict("The publication audit differs from the approved metrics.")
    return receipt

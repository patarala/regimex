"""Validate persisted operations and analysis reports before using their metadata."""

import json
import logging
from typing import cast
from uuid import UUID

from pydantic import ValidationError

from regimex.infrastructure.object_store import ObjectIntegrityError
from regimex.operations import OPERATION_VERSION, Operation
from regimex.report_contracts import SAVED_REPORT_RENDERERS, AnalysisReportRecord
from regimex.service_contracts import Conflict, UnsupportedContract

OPERATION_COLUMNS = """
    o.document::text, o.operation_id, o.owner_id, o.kind, o.state, o.heartbeat_at
"""


def _check_version(raw: str, field: str, supported: tuple[str, ...]) -> None:
    # Historical documents can fail several checks. Keep the specific version
    # error without decoding every successful read twice.
    try:
        fields = json.loads(raw)
    except ValueError, RecursionError:
        return
    if isinstance(fields, dict) and fields.get(field) not in supported:
        raise UnsupportedContract() from None


def decode_operation(row: tuple[object, ...]) -> Operation:
    raw = row[0]
    if not isinstance(raw, str):
        raise Conflict("The stored operation is missing.")
    try:
        operation = Operation.model_validate_json(raw)
    except ValidationError as exc:
        _check_version(raw, "version", (OPERATION_VERSION,))
        raise Conflict("The stored operation is malformed.") from exc
    if "version" not in operation.model_fields_set:
        raise UnsupportedContract()
    if (
        operation.operation_id,
        operation.owner_id,
        operation.kind,
        operation.state,
        operation.heartbeat_at,
    ) != row[1:]:
        raise Conflict("The operation document differs from its stored identity or lease.")
    return operation


REPORT_METADATA = """
    r.document::text, r.analysis_id, r.snapshot_id, r.owner_id,
    r.model_version_id, r.result_sha256, r.object_key
"""


def split_analysis_report(
    row: tuple[object, ...],
) -> tuple[AnalysisReportRecord | None, tuple[object, ...]]:
    """Check REPORT_METADATA and leave the remaining columns to the caller."""
    document, analysis_id, snapshot_id, owner, model_version, digest, key, *remaining = row
    if analysis_id is None:
        return None, tuple(remaining)
    raw = cast(str, document)
    try:
        report = AnalysisReportRecord.model_validate_json(raw)
    except ValidationError as exc:
        _check_version(raw, "renderer_version", SAVED_REPORT_RENDERERS)
        raise ObjectIntegrityError("Invalid saved analysis report metadata.") from exc
    if "renderer_version" not in report.model_fields_set:
        raise UnsupportedContract()
    if (
        report.analysis_id,
        report.snapshot_id,
        report.owner_id,
        report.model.model_version_id,
        report.result_sha256,
        report.object.key,
    ) != (analysis_id, snapshot_id, owner, model_version, digest, key):
        raise Conflict("The analysis report differs from its stored identity.")
    return report, tuple(remaining)


def log_invalid_operation(operation_id: UUID) -> None:
    # Validation errors may include private data from the operation document.
    logging.getLogger("regimex.recovery").error(
        "Skipped an inconsistent operation during recovery",
        extra={"action": "invalid_operation", "operation_id": str(operation_id)},
    )

"""Validate persisted operations and analysis reports before using their metadata."""

import logging
from uuid import UUID

from pydantic import ValidationError

from regimex.infrastructure.object_store import ObjectIntegrityError
from regimex.operations import OPERATION_VERSION, Operation
from regimex.report_contracts import SAVED_REPORT_RENDERERS, AnalysisReportRecord
from regimex.service_contracts import Conflict, UnsupportedContract
from regimex.storage import json_bytes


def decode_operation(row: tuple[object, ...]) -> Operation:
    document = row[0]
    if isinstance(document, dict) and document.get("version") != OPERATION_VERSION:
        raise UnsupportedContract()
    try:
        operation = Operation.model_validate_json(json_bytes(document))
    except ValidationError as exc:
        raise Conflict("The stored operation is malformed.") from exc
    if (
        operation.operation_id,
        operation.owner_id,
        operation.kind,
        operation.state,
        operation.heartbeat_at,
    ) != row[1:]:
        raise Conflict("The operation document differs from its stored identity or lease.")
    return operation


def decode_analysis_report(document: object) -> AnalysisReportRecord:
    if (
        isinstance(document, dict)
        and document.get("renderer_version") not in SAVED_REPORT_RENDERERS
    ):
        raise UnsupportedContract()
    try:
        return AnalysisReportRecord.model_validate_json(json_bytes(document))
    except ValidationError as exc:
        raise ObjectIntegrityError("Invalid saved analysis report metadata.") from exc


def log_invalid_operation(operation_id: UUID) -> None:
    # Validation errors may include private data from the operation document.
    logging.getLogger("regimex.recovery").error(
        "Skipped an inconsistent operation during recovery",
        extra={"action": "invalid_operation", "operation_id": str(operation_id)},
    )

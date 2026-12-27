"""Read the same snapshot and job identities for history, results and offline recovery."""

from typing import TYPE_CHECKING, cast
from uuid import UUID

from pydantic import ValidationError

from regimex.canonical_json import content_hash
from regimex.infrastructure.job_records import (
    OPERATION_COLUMNS,
    REPORT_METADATA,
    decode_operation,
    split_analysis_report,
)
from regimex.infrastructure.object_store import ObjectIntegrityError
from regimex.infrastructure.snapshot_records import (
    SNAPSHOT_COLUMNS,
    decode_snapshot,
    snapshot_scope,
)
from regimex.operations import Operation
from regimex.report_contracts import AnalysisReportRecord
from regimex.service_contracts import (
    AnalysisRecord,
    AnalysisSummary,
    Conflict,
    NotFound,
    Principal,
    SnapshotRecord,
)

if TYPE_CHECKING:
    from regimex.infrastructure.read_sessions import Row

# Summary and result readers check report availability without loading report metadata.
_ANALYSIS_METADATA = f"""
    a.analysis_id, a.result IS NOT NULL, a.model_version_id,
    {OPERATION_COLUMNS},
    {SNAPSHOT_COLUMNS}
"""
SUMMARY_COLUMNS = f"""
    EXISTS (SELECT 1 FROM regimex_analysis_reports r WHERE r.analysis_id = a.analysis_id),
    {_ANALYSIS_METADATA}
"""
RECORD_COLUMNS = f"a.result, {SUMMARY_COLUMNS}"
REPORT_COLUMNS = f"{REPORT_METADATA}, {_ANALYSIS_METADATA}"


def analysis_scope(
    principal: Principal, *, include_report: bool = False
) -> tuple[str, list[object]]:
    scope, values = snapshot_scope(principal)
    report = (
        "LEFT JOIN regimex_analysis_reports r ON r.analysis_id = a.analysis_id"
        if include_report
        else ""
    )
    query = f"""
        FROM regimex_analyses a
        JOIN regimex_operations o ON o.operation_id = a.operation_id
        JOIN regimex_snapshots s ON s.snapshot_id = a.snapshot_id AND s.owner_id = o.owner_id
        {report}
        WHERE {scope}
    """
    return query, values


def summary_query(principal: Principal, analysis_id: UUID) -> tuple[str, list[object]]:
    scope, parameters = analysis_scope(principal)
    return (
        f"SELECT {SUMMARY_COLUMNS} {scope} AND a.analysis_id = %s",
        [*parameters, analysis_id],
    )


def summarize(
    analysis_id: UUID,
    snapshot: SnapshotRecord,
    operation: Operation,
    *,
    result_available: bool,
    report_available: bool,
) -> AnalysisSummary:
    if (
        operation.kind != "analysis"
        or operation.resource_id != str(analysis_id)
        or operation.owner_id != snapshot.owner_id
        or operation.model is None
    ):
        raise Conflict("The stored job does not belong to this analysis and snapshot.")
    if report_available and not result_available:
        raise Conflict("The analysis report is visible without a committed result.")
    if (operation.state == "succeeded") != result_available:
        raise Conflict("The analysis result visibility differs from its committed state.")
    return AnalysisSummary(
        analysis_id=analysis_id,
        snapshot_id=snapshot.snapshot_id,
        snapshot_sha256=snapshot.content_sha256,
        source_id=snapshot.source_id,
        run_id=snapshot.run_id,
        source_snapshot_id=snapshot.source_snapshot_id,
        instrument_ids=snapshot.instrument_ids,
        step_count=snapshot.step_count,
        operation=operation,
        result_available=result_available,
        report_available=report_available,
    )


def snapshot_and_latest_analysis(row: Row) -> tuple[SnapshotRecord, AnalysisSummary | None]:
    (
        has_report,
        analysis_id,
        has_result,
        model_version_id,
        job,
        job_id,
        owner,
        kind,
        state,
        heartbeat,
        *metadata,
    ) = row
    snapshot = decode_snapshot(tuple(metadata))
    if analysis_id is None:
        return snapshot, None
    operation = decode_operation((job, job_id, owner, kind, state, heartbeat))
    if operation.model is None or operation.model.model_version_id != model_version_id:
        raise Conflict("The stored model does not belong to this analysis.")
    return snapshot, summarize(
        cast(UUID, analysis_id),
        snapshot,
        operation,
        result_available=cast(bool, has_result),
        report_available=cast(bool, has_report),
    )


def decode_summary(row: Row | None) -> AnalysisSummary:
    if row is None:
        raise NotFound()
    _, summary = snapshot_and_latest_analysis(row)
    if summary is None:
        raise Conflict("The stored analysis identity is missing.")
    return summary


def decode_report(row: Row | None) -> tuple[AnalysisSummary, AnalysisReportRecord | None]:
    if row is None:
        raise NotFound()
    report, metadata = split_analysis_report(row)
    summary = decode_summary((report is not None, *metadata))
    if report is not None and not report.matches_analysis(summary):
        raise ObjectIntegrityError("report identity differs from its committed analysis")
    return summary, report


def analysis_and_snapshot(row: Row | None) -> tuple[AnalysisRecord, SnapshotRecord]:
    """Decode the payload and its access scope from one database snapshot."""
    if row is None:
        raise NotFound()
    raw, *metadata = row
    snapshot, summary = snapshot_and_latest_analysis(tuple(metadata))
    if summary is None:
        raise Conflict("The stored analysis identity is missing.")
    try:
        record = AnalysisRecord.model_validate(
            {
                "analysis_id": summary.analysis_id,
                "snapshot_id": snapshot.snapshot_id,
                "operation": summary.operation,
                "result": raw,
            }
        )
    except ValidationError as exc:
        raise Conflict("The persisted analysis result is invalid.") from exc
    if record.result is not None and content_hash(record.result) != record.operation.result_sha256:
        raise Conflict("The persisted analysis result does not match its committed digest.")
    return record, snapshot

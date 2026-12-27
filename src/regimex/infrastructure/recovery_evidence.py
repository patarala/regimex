"""Verify the offline archive against the service schema and rotate object generations."""

import hashlib
from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import batched
from typing import cast
from uuid import uuid4

from psycopg import sql
from psycopg.types.json import Json, Jsonb
from pydantic import JsonValue, TypeAdapter

from regimex.admin_contracts import DatasetRecord, EvaluationRecord, ReferenceSetRecord
from regimex.contracts import MAX_INPUT_BYTES, StrictModel
from regimex.infrastructure.analysis_records import REPORT_COLUMNS, decode_report
from regimex.infrastructure.maintenance import Connection
from regimex.infrastructure.object_store import ObjectInfo
from regimex.infrastructure.postgres_schema import SCHEMA_REVISION, SCHEMA_TABLES, has_revision
from regimex.json_input import decode_json
from regimex.recovery_contracts import RecoveryLimits, TableEvidence
from regimex.recovery_deadline import check_deadline
from regimex.report_contracts import AnalysisReportRecord
from regimex.service_contracts import Conflict, ModelRecord, SnapshotRecord
from regimex.storage import json_bytes

_JSON_OBJECT = TypeAdapter(dict[str, JsonValue])
_VERSION_FIELDS: dict[str, tuple[str, type[StrictModel]]] = {
    "regimex_snapshots": ("snapshot_id", SnapshotRecord),
    "regimex_models": ("model_version_id", ModelRecord),
    "regimex_datasets": ("dataset_id", DatasetRecord),
    "regimex_reference_sets": ("reference_set_id", ReferenceSetRecord),
    "regimex_evaluation_records": ("run_id", EvaluationRecord),
    "regimex_analysis_reports": ("analysis_id", AnalysisReportRecord),
}
_MEMBER_TABLES = {
    "regimex_models": "regimex_model_members",
    "regimex_datasets": "regimex_dataset_members",
    "regimex_reference_sets": "regimex_reference_objects",
}


@dataclass(slots=True)
class _RowDigests:
    limit: int
    deadline: float
    hashes: list[bytes] = field(default_factory=list)

    def add(self, row: dict[str, JsonValue]) -> None:
        check_deadline(self.deadline)
        if len(self.hashes) >= self.limit:
            raise ValueError("A database table exceeds its recovery row limit.")
        self.hashes.append(hashlib.sha256(json_bytes(row)).digest())

    def evidence(self) -> TableEvidence:
        # Each batch is 256 KiB of SHA-256 digests, independent of document sizes.
        check_deadline(self.deadline)
        self.hashes.sort()
        checksum = hashlib.sha256()
        for start in range(0, len(self.hashes), 8192):
            check_deadline(self.deadline)
            checksum.update(b"".join(self.hashes[start : start + 8192]))
        return TableEvidence(rows=len(self.hashes), portable_sha256=checksum.hexdigest())


def _json_object(value: object) -> dict[str, JsonValue]:
    return _JSON_OBJECT.validate_python(value)


def _object(value: JsonValue) -> dict[str, JsonValue]:
    if not isinstance(value, dict):
        raise ValueError("Recovery metadata requires an object.")
    return value


def _list(value: JsonValue) -> list[JsonValue]:
    if not isinstance(value, list):
        raise ValueError("Recovery metadata requires a list.")
    return value


def _text(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("Recovery metadata requires a string.")
    return value


def _tables(connection: Connection, schema: str) -> tuple[str, ...]:
    return tuple(
        _text(row[0])
        for row in connection.execute(
            "SELECT tablename FROM pg_catalog.pg_tables WHERE schemaname=%s ORDER BY tablename",
            (schema,),
        )
    )


def _indexed_fields(record: StrictModel) -> dict[str, str | None]:
    # row_to_json represents UUID columns as strings. Compare the same values
    # a lookup would use before replacing any storage-specific version IDs.
    match record:
        case SnapshotRecord():
            return {
                "snapshot_id": str(record.snapshot_id),
                "owner_id": record.owner_id,
                "source_id": record.source_id,
                "run_id": record.run_id,
                "source_snapshot_id": record.source_snapshot_id,
                "content_sha256": record.content_sha256,
                "object_key": record.object.key,
            }
        case ModelRecord():
            if record.inference_runtime.policy_sha256 != record.inference_policy_sha256:
                raise ValueError("The stored inference runtime differs from its policy digest.")
            return {
                "model_version_id": record.model_version_id,
                "architecture_id": record.architecture_id,
                "bundle_sha256": record.bundle_sha256,
                "manifest_key": record.manifest.key,
            }
        case DatasetRecord():
            provenance = record.generation_provenance
            return {
                "dataset_id": record.dataset_id,
                "owner_id": record.owner_id,
                "content_sha256": record.manifest.content_sha256,
                "split_sha256": record.manifest.split_manifest_sha256,
                "generation_provenance_key": provenance.key if provenance else None,
            }
        case ReferenceSetRecord():
            return {
                "reference_set_id": record.references.reference_set_id,
                "dataset_id": record.dataset_id,
                "owner_id": record.owner_id,
                "partition": record.references.partition,
                "content_sha256": record.references.content_sha256,
            }
        case EvaluationRecord():
            return {
                "run_id": str(record.run_id),
                "owner_id": record.owner_id,
                "model_version_id": record.model_version_id,
                "dataset_id": record.dataset_id,
                "reference_set_id": record.reference_set_id,
                "report_key": record.report.key,
            }
        case AnalysisReportRecord():
            return {
                "analysis_id": str(record.analysis_id),
                "snapshot_id": str(record.snapshot_id),
                "owner_id": record.owner_id,
                "model_version_id": record.model.model_version_id,
                "result_sha256": record.result_sha256,
                "object_key": record.object.key,
            }
    raise TypeError("Unknown versioned recovery record.")


def _member_rows(record: StrictModel) -> Iterator[dict[str, JsonValue]]:
    """Reconstruct the rows written alongside each catalog document."""
    if isinstance(record, ModelRecord):
        for path, info in record.members.items():
            yield {
                "model_version_id": record.model_version_id,
                "member_path": path,
                "object_key": info.key,
            }
    elif isinstance(record, DatasetRecord):
        pairs = zip(record.snapshot_ids, record.manifest.members, strict=True)
        for position, (snapshot_id, member) in enumerate(pairs):
            yield {
                "dataset_id": record.dataset_id,
                "position": position,
                "snapshot_id": str(snapshot_id),
                "partition": member.partition,
            }
    elif isinstance(record, ReferenceSetRecord):
        for position, annotation in enumerate(record.annotations):
            yield {
                "reference_set_id": record.references.reference_set_id,
                "position": position,
                "source_namespace": annotation.source_namespace,
                "source_snapshot_id": annotation.snapshot_id,
                "object_key": annotation.object.key,
            }


def _verified_document(
    table: str, row: dict[str, JsonValue], members: _RowDigests, *, preserve_fields: bool
) -> dict[str, JsonValue]:
    document = _object(row["document"])
    model = _VERSION_FIELDS[table][1]
    record = model.model_validate_json(json_bytes(document))
    for column, value in _indexed_fields(record).items():
        if column not in row or row[column] != value:
            raise ValueError(f"{table}.{column} differs from its stored document.")
    for member in _member_rows(record):
        members.add(member)
    # Older manifests hashed the validated record including its default fields.
    if not preserve_fields:
        return _json_object(record.model_dump(mode="json"))
    return document


def _rewrite_document(
    table: str,
    document: dict[str, JsonValue],
    replacements: dict[str, ObjectInfo],
    old: dict[str, ObjectInfo],
) -> dict[str, JsonValue]:
    # Only rotate generations. Keep field omission and JSON number types intact.
    result = deepcopy(document)
    locations: list[tuple[dict[str, JsonValue], str]] = []
    if table in {"regimex_snapshots", "regimex_analysis_reports"}:
        locations = [(result, "object")]
    elif table == "regimex_models":
        members = _object(result["members"])
        locations = [(result, "manifest"), *((members, key) for key in members)]
    elif table == "regimex_datasets":
        if result.get("generation_provenance") is not None:
            locations = [(result, "generation_provenance")]
    elif table == "regimex_reference_sets":
        locations = [(_object(item), "object") for item in _list(result["annotations"])]
    elif table == "regimex_evaluation_records":
        locations = [(result, "report")]
    for container, key in locations:
        info = ObjectInfo.model_validate(container[key])
        if info.key not in old or old[info.key] != info:
            raise ValueError("An embedded object reference differs from the backup object ledger.")
        container[key] = replacements[info.key].model_dump(mode="json")
    return result


def _verify_accounting(connection: Connection) -> None:
    inconsistent = connection.execute(
        """
        WITH owned AS (
            SELECT object_key, owner_id, source_id FROM regimex_snapshots
            UNION
            SELECT r.object_key, r.owner_id, s.source_id
            FROM regimex_analysis_reports r
            JOIN regimex_snapshots s ON s.snapshot_id = r.snapshot_id
        )
        SELECT 1
        FROM owned
        JOIN regimex_objects o USING (object_key)
        LEFT JOIN regimex_storage_reservations q USING (object_key)
        WHERE q.object_key IS NULL
           OR (q.owner_id, q.source_id, q.sha256, q.size_bytes)
                IS DISTINCT FROM (owned.owner_id, owned.source_id, o.sha256, o.size_bytes)
        LIMIT 1
        """
    ).fetchone()
    if inconsistent is not None:
        raise ValueError("Stored resource accounting differs from registered object ownership.")
    inconsistent = connection.execute(
        """
        SELECT 1
        FROM regimex_storage_reservations q
        LEFT JOIN regimex_integrations i
          ON i.source_namespace = q.source_id
         AND (i.owner_id = q.owner_id OR EXISTS (
             SELECT 1 FROM regimex_integration_subjects s
             WHERE s.effective_owner_id = q.owner_id
               AND s.integration_owner_id = i.owner_id
               AND s.source_namespace = i.source_namespace
         ))
        WHERE q.integration_id IS DISTINCT FROM i.integration_id
        LIMIT 1
        """
    ).fetchone()
    if inconsistent is not None:
        raise ValueError("Storage accounting differs from its integration owner binding.")


def _archive_query(schema: str, table: str) -> sql.Composed:
    if table != "regimex_analyses":
        return sql.SQL("SELECT row_to_json(t) FROM {}.{} t").format(
            sql.Identifier(schema), sql.Identifier(table)
        )
    # Keep the original JSON numbers and keys. Only the analysis row contributes
    # to the portable hash. The joins verify its bindings in the same scan.
    return sql.SQL(
        """
        SELECT convert_to(row_to_json(a)::text, 'UTF8'),
               m.bundle_sha256, m.document->>'inference_policy_sha256', {report}
        FROM {schema}.regimex_analyses a
        LEFT JOIN {schema}.regimex_operations o ON o.operation_id = a.operation_id
        LEFT JOIN {schema}.regimex_snapshots s ON s.snapshot_id = a.snapshot_id
        LEFT JOIN {schema}.regimex_models m ON m.model_version_id = a.model_version_id
        LEFT JOIN {schema}.regimex_analysis_reports r ON r.analysis_id = a.analysis_id
        """
    ).format(schema=sql.Identifier(schema), report=sql.SQL(REPORT_COLUMNS))


def _verified_analysis(record: tuple[object, ...]) -> dict[str, JsonValue]:
    raw, bundle, policy, *metadata = record
    summary, report = decode_report(tuple(metadata))
    model = summary.operation.model
    if model is None or (model.bundle_sha256, model.inference_policy_sha256) != (bundle, policy):
        raise ValueError("The pinned analysis model differs from its registry entry.")
    row = _json_object(decode_json(cast(bytes, raw)))
    if row["result"] is not None:
        result = _object(row["result"])
        payload = json_bytes(result)
        if (
            len(payload) > MAX_INPUT_BYTES
            or hashlib.sha256(payload).hexdigest() != summary.operation.result_sha256
            or (report is not None and not report.matches_result(result))
        ):
            raise ValueError("The saved analysis result differs from its job or report.")
    return row


def _portable_row(
    table: str,
    row: dict[str, JsonValue],
    portable: dict[str, ObjectInfo],
    old: dict[str, ObjectInfo],
    members: _RowDigests,
    *,
    preserve_fields: bool,
) -> dict[str, JsonValue]:
    if table == "regimex_objects":
        info = ObjectInfo.model_validate(row["document"])
        if old.get(info.key) != info or (
            row["object_key"],
            row["sha256"],
            row["size_bytes"],
            row["version_id"],
        ) != (info.key, info.sha256, info.size_bytes, info.version_id):
            raise ValueError("Object ledger columns/document differ from the manifest.")
        row["version_id"] = "portable-content"
        row["document"] = portable[info.key].model_dump(mode="json")
    elif table in _VERSION_FIELDS:
        row["document"] = _rewrite_document(
            table,
            _verified_document(table, row, members, preserve_fields=preserve_fields),
            portable,
            old,
        )
    elif table == "regimex_maintenance_identity":
        # Restore issues a new installation ID. The manifest records
        # the source ID separately when verifying the database copy.
        row = {"singleton": row["singleton"], "physical_identity": "portable"}
    return row


def table_evidence(
    connection: Connection,
    schema: str,
    old: dict[str, ObjectInfo],
    limits: RecoveryLimits,
    *,
    expected_revision: str,
    deadline: float,
    added_claims: frozenset[tuple[str, str]] = frozenset(),
    pending_restore: bool = False,
    preserve_fields: bool = True,
) -> dict[str, TableEvidence]:
    # Sorting row digests makes the checksum independent of row order without
    # keeping every analysis document in memory.
    portable = {
        key: value.model_copy(update={"version_id": "portable-content"})
        for key, value in old.items()
    }
    evidence = {}
    expected_members = {}
    if not has_revision(connection, expected_revision):
        raise ValueError("Database archive revision differs from its recovery manifest.")
    tables = _tables(connection, schema)
    if expected_revision == SCHEMA_REVISION:
        missing = set(SCHEMA_TABLES).difference(tables)
        if missing:
            raise ValueError("Missing service tables: " + ", ".join(sorted(missing)))
    if connection.execute(
        "SELECT 1 FROM regimex_deletion_plans "
        "WHERE applied_at IS NOT NULL AND completed_at IS NULL LIMIT 1"
    ).fetchone():
        raise Conflict("Complete pending resource deletions before backup or restoration.")
    if (
        expected_revision >= "0016_s3_coordination"
        and connection.execute("SELECT 1 FROM regimex_s3_pending_writes LIMIT 1").fetchone()
    ):
        raise Conflict("Reconcile pending S3 writes before backup or restoration.")
    _verify_accounting(connection)
    for table in tables:
        if table == "regimex_restore_state" and pending_restore:
            if connection.execute("SELECT 1 FROM regimex_restore_state LIMIT 1").fetchone():
                raise ValueError("The restored database guard became ready before verification.")
            row_digest = hashlib.sha256(json_bytes({"singleton": True, "ready": True})).digest()
            evidence[table] = TableEvidence(
                rows=1, portable_sha256=hashlib.sha256(row_digest).hexdigest()
            )
            continue
        rows = _RowDigests(limits.max_rows_per_table, deadline)
        members = _RowDigests(limits.max_rows_per_table, deadline)
        with connection.cursor(name="backup_rows_" + uuid4().hex) as cursor:
            # A saved analysis can be 16 MiB. The default 100-row fetch would
            # otherwise defeat bounded backup memory on a populated service.
            cursor.itersize = 1
            cursor.execute(_archive_query(schema, table))
            for record in cursor:
                check_deadline(deadline)
                row = (
                    _verified_analysis(record)
                    if table == "regimex_analyses"
                    else _json_object(record[0])
                )
                if (
                    table == "regimex_object_version_claims"
                    and (_text(row["object_key"]), _text(row["version_id"])) in added_claims
                ):
                    if row["state"] != "registered":
                        raise ValueError("Restoration created an unexpected version claim.")
                    continue
                normalized = _portable_row(
                    table, row, portable, old, members, preserve_fields=preserve_fields
                )
                rows.add(normalized)
        evidence[table] = rows.evidence()
        if table in _MEMBER_TABLES:
            expected_members[_MEMBER_TABLES[table]] = members.evidence()
    # Compare both sides after the scan so neither table order nor missing rows
    # can hide an inconsistent binding. Only one table's member digests stay live.
    for table, expected in expected_members.items():
        if evidence.get(table) != expected:
            raise ValueError(f"{table} differs from its stored documents.")
    return evidence


def _registered_claims(
    connection: Connection, replacements: dict[str, ObjectInfo]
) -> frozenset[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for batch in batched(replacements.values(), 1000, strict=False):
        for key, version, state in connection.execute(
            """
            SELECT c.object_key, c.version_id, c.state
            FROM regimex_object_version_claims c
            JOIN unnest(%s::text[], %s::text[]) AS n(object_key, version_id)
                USING (object_key, version_id)
            """,
            ([item.key for item in batch], [item.version_id for item in batch]),
        ):
            if state != "registered":
                raise ValueError(
                    "A restored live object generation collides with a deletion fence."
                )
            found.add((_text(key), _text(version)))
    return frozenset(found)


def rotate_generations(
    connection: Connection,
    old: dict[str, ObjectInfo],
    replacements: dict[str, ObjectInfo],
    *,
    deadline: float,
) -> frozenset[tuple[str, str]]:
    """Replace live generations and report only claims added during this restore."""
    if replacements.keys() != old.keys() or any(
        item != old[key].model_copy(update={"version_id": item.version_id})
        for key, item in replacements.items()
    ):
        raise ValueError("Restored object inventory differs from the verified backup.")
    all_claims = frozenset((info.key, info.version_id) for info in replacements.values())
    added_claims = all_claims - _registered_claims(connection, replacements)
    for key, info in replacements.items():
        check_deadline(deadline)
        connection.execute(
            "UPDATE regimex_objects SET version_id=%s,document=%s WHERE object_key=%s",
            (info.version_id, Jsonb(info.model_dump(mode="json")), key),
        )
    for table, (primary, _) in _VERSION_FIELDS.items():
        with connection.cursor(name="restore_records_" + uuid4().hex) as rows:
            rows.itersize = 1
            rows.execute(
                sql.SQL("SELECT {},document FROM {}").format(
                    sql.Identifier(primary), sql.Identifier(table)
                )
            )
            for identifier, document in rows:
                check_deadline(deadline)
                replacement = _rewrite_document(table, _json_object(document), replacements, old)
                connection.execute(
                    sql.SQL("UPDATE {} SET document=%s WHERE {}=%s").format(
                        sql.Identifier(table), sql.Identifier(primary)
                    ),
                    (Json(replacement), identifier),
                )
    if _registered_claims(connection, replacements) != all_claims:
        raise ValueError("Restored live objects lack their registered generation claims.")
    return added_claims

"""Read catalog documents and check their identity against the indexed columns."""

from collections.abc import Iterator
from dataclasses import dataclass

from psycopg.rows import class_row

from regimex.admin_contracts import DatasetRecord, ReferenceSetRecord
from regimex.directions import SAVED_DIRECTION_POLICIES
from regimex.infrastructure.read_sessions import Connection, stream_rows
from regimex.service_contracts import Conflict, Forbidden, NotFound, UnsupportedContract


@dataclass(slots=True)
class DatasetRow:
    document: str
    dataset_id: str
    owner_id: str
    content_sha256: str
    split_sha256: str
    generation_provenance_key: str | None

    def verified(self) -> DatasetRecord:
        record = DatasetRecord.model_validate_json(self.document)
        provenance = record.generation_provenance
        if (
            record.dataset_id != self.dataset_id
            or record.owner_id != self.owner_id
            or record.manifest.content_sha256 != self.content_sha256
            or record.manifest.split_manifest_sha256 != self.split_sha256
            or (provenance.key if provenance else None) != self.generation_provenance_key
        ):
            raise Conflict("The stored dataset differs from its registered identity.")
        return record


def get_dataset(connection: Connection, owner_id: str, dataset_id: str) -> DatasetRecord:
    with connection.cursor(row_factory=class_row(DatasetRow)) as cursor:
        row = cursor.execute(
            """
            SELECT document::text, dataset_id, owner_id, content_sha256, split_sha256,
                   generation_provenance_key
            FROM regimex_datasets
            WHERE dataset_id = %s AND owner_id = %s
            """,
            (dataset_id, owner_id),
        ).fetchone()
    if row is None:
        raise NotFound()
    return row.verified()


def iter_datasets(
    connection: Connection, owner_id: str, *, development_only: bool, limit: int, offset: int
) -> Iterator[DatasetRecord]:
    with stream_rows(
        connection,
        """
        SELECT d.document::text, d.dataset_id, d.owner_id, d.content_sha256, d.split_sha256,
               d.generation_provenance_key
        FROM regimex_datasets d
        WHERE d.owner_id = %s AND (NOT %s OR EXISTS (
            SELECT 1 FROM regimex_benchmark_history_datasets h
            WHERE h.dataset_id = d.dataset_id AND h.owner_id = d.owner_id
              AND h.dataset_sha256 = d.content_sha256
        ))
        ORDER BY d.dataset_id
        LIMIT %s OFFSET %s
        """,
        (owner_id, development_only, limit, offset),
        row_factory=class_row(DatasetRow),
    ) as rows:
        for row in rows:
            yield row.verified()


@dataclass(slots=True)
class _ReferenceRow:
    document: str | None
    partition: str
    reference_set_id: str
    owner_id: str
    dataset_id: str
    content_sha256: str
    kind: str | None
    policy: str | None

    def verified(self) -> ReferenceSetRecord:
        # The query withholds the payload when either copy of the partition is sealed.
        if self.document is None:
            raise Forbidden("Final-reference access requires the dedicated benchmark workflow.")
        if self.kind == "automatic" and self.policy not in SAVED_DIRECTION_POLICIES:
            raise UnsupportedContract()
        record = ReferenceSetRecord.model_validate_json(self.document)
        if (
            record.references.partition != self.partition
            or record.references.reference_set_id != self.reference_set_id
            or record.owner_id != self.owner_id
            or record.dataset_id != self.dataset_id
            or record.references.content_sha256 != self.content_sha256
        ):
            raise Conflict("The stored reference set differs from its registered identity.")
        return record


def get_reference(
    connection: Connection, owner_id: str, reference_set_id: str, *, allow_test: bool = False
) -> ReferenceSetRecord:
    with connection.cursor(row_factory=class_row(_ReferenceRow)) as cursor:
        row = cursor.execute(
            """
            SELECT CASE WHEN %s OR (partition <> 'test'
                       AND document #>> '{references,partition}' IS DISTINCT FROM 'test')
                       THEN document::text END AS document,
                   partition, reference_set_id, owner_id, dataset_id, content_sha256,
                   document #>> '{references,kind}' AS kind,
                   document #>> '{references,policy}' AS policy
            FROM regimex_reference_sets
            WHERE reference_set_id = %s AND owner_id = %s
            """,
            (allow_test, reference_set_id, owner_id),
        ).fetchone()
    if row is None:
        raise NotFound()
    return row.verified()


def iter_references(
    connection: Connection,
    owner_id: str,
    *,
    dataset_id: str | None,
    allow_test: bool,
    limit: int,
    offset: int,
) -> Iterator[ReferenceSetRecord]:
    if dataset_id is not None:
        owned = connection.execute(
            "SELECT 1 FROM regimex_datasets WHERE dataset_id = %s AND owner_id = %s",
            (dataset_id, owner_id),
        ).fetchone()
        if owned is None:
            raise NotFound()
    with stream_rows(
        connection,
        """
        SELECT CASE WHEN %s OR document #>> '{references,partition}' IS DISTINCT FROM 'test'
                    THEN document::text END AS document,
               partition, reference_set_id, owner_id, dataset_id, content_sha256,
               document #>> '{references,kind}' AS kind,
               document #>> '{references,policy}' AS policy
        FROM regimex_reference_sets
        WHERE owner_id = %s AND (%s::text IS NULL OR dataset_id = %s)
          AND (%s OR partition <> 'test')
        ORDER BY reference_set_id
        LIMIT %s OFFSET %s
        """,
        (allow_test, owner_id, dataset_id, dataset_id, allow_test, limit, offset),
        row_factory=class_row(_ReferenceRow),
    ) as rows:
        for row in rows:
            yield row.verified()

"""Verify recovery against the relational membership written by the service."""

import time
from collections.abc import Iterator
from typing import TYPE_CHECKING, LiteralString

import pytest
from support.postgres import Postgres
from test_admin_repository import ready_training
from test_service_database import _model

if TYPE_CHECKING:
    from regimex.infrastructure.database import DatabaseRepository
    from regimex.infrastructure.maintenance import Connection
    from regimex.recovery_contracts import TableEvidence


@pytest.fixture(scope="module")
def catalog(postgres: Postgres) -> Iterator[DatabaseRepository]:
    from regimex.infrastructure.admin_repository import AdminRepository

    with postgres.database("recovery_bindings_") as database:
        ready_training(AdminRepository(database))
        _model(database)
        yield database


def _evidence(
    connection: Connection, schema: str, *, preserve_fields: bool = True
) -> dict[str, TableEvidence]:
    from regimex.infrastructure.recovery_database import _object_inventory
    from regimex.infrastructure.recovery_evidence import table_evidence
    from regimex.recovery_contracts import RECOVERY_REVISION, RecoveryLimits

    limits = RecoveryLimits()
    return table_evidence(
        connection,
        schema,
        {info.key: info for info in _object_inventory(connection, limits)},
        limits,
        expected_revision=RECOVERY_REVISION,
        deadline=time.monotonic() + 30,
        preserve_fields=preserve_fields,
    )


@pytest.mark.parametrize("preserve_fields", [True, False])
def test_recovery_accepts_catalog_members_in_both_document_formats(
    catalog: DatabaseRepository, preserve_fields: bool
) -> None:
    with catalog.connection() as connection:
        evidence = _evidence(connection, catalog.schema, preserve_fields=preserve_fields)
    assert evidence["regimex_model_members"].rows == 1
    assert evidence["regimex_dataset_members"].rows == 3
    assert evidence["regimex_reference_objects"].rows == 2


@pytest.mark.parametrize(
    ("table", "change"),
    [
        ("regimex_model_members", "DELETE FROM regimex_model_members"),
        (
            "regimex_model_members",
            "INSERT INTO regimex_model_members (model_version_id, member_path, object_key) "
            "SELECT model_version_id, 'extra.npz', object_key FROM regimex_model_members",
        ),
        (
            "regimex_model_members",
            "UPDATE regimex_model_members SET object_key = "
            "(SELECT manifest_key FROM regimex_models)",
        ),
        (
            "regimex_dataset_members",
            "UPDATE regimex_dataset_members SET partition = 'test' WHERE partition = 'train'",
        ),
        (
            "regimex_dataset_members",
            "UPDATE regimex_dataset_members SET position = 3 WHERE position = 0",
        ),
        (
            "regimex_reference_objects",
            "UPDATE regimex_reference_objects SET source_snapshot_id = 'different'",
        ),
        (
            "regimex_reference_objects",
            "UPDATE regimex_reference_objects SET object_key = "
            "(SELECT object_key FROM regimex_model_members)",
        ),
    ],
    ids=["missing", "extra", "weights", "partition", "position", "source", "annotations"],
)
def test_recovery_rejects_members_that_disagree_with_catalog_documents(
    catalog: DatabaseRepository, table: str, change: LiteralString
) -> None:
    with catalog.connection() as connection, connection.transaction(force_rollback=True):
        assert connection.execute(change).rowcount > 0
        with pytest.raises(ValueError, match=table):
            _evidence(connection, catalog.schema)

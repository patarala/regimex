"""Build a disposable PostgreSQL source and create an archive on demand."""

from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

import pytest
from pydantic import SecretStr

from support.postgres import Postgres

pytest.importorskip("psycopg")
pytest.importorskip("alembic")
pytest.importorskip("procrastinate")

from regimex.application import recovery
from regimex.application.service import AnalysisService
from regimex.exports import ExportV2
from regimex.infrastructure.database import DatabaseRepository
from regimex.infrastructure.maintenance import ServicesStoppedAttestation
from regimex.infrastructure.object_store import LocalObjectStore, ObjectStore
from regimex.model_registry import ArchitectureRegistry
from regimex.recovery_contracts import BackupResult, PostgresTools


def stopped() -> ServicesStoppedAttestation:
    return ServicesStoppedAttestation(
        stopped_at=datetime.now(UTC),
        statement="This test owns the disposable database/store; every service process is stopped.",
        api_stopped=True,
        analysis_workers_stopped=True,
        administrative_workers_stopped=True,
        maintenance_stopped=True,
        garbage_collection_stopped=True,
        exclusive_object_access=True,
    )


def local(root: Path) -> LocalObjectStore:
    return LocalObjectStore(root, max_object_bytes=16 * 1024**2, max_total_bytes=128 * 1024**2)


def analysis_service(
    database: DatabaseRepository, store: ObjectStore, root: Path
) -> AnalysisService:
    return AnalysisService(database, store, ArchitectureRegistry.discover(), root)


@pytest.fixture(scope="module")
def tools() -> PostgresTools:
    try:
        return PostgresTools.discover()
    except ValueError, FileNotFoundError:
        pytest.skip(
            "offline recovery tests need matching PGDUMP_BIN/PGRESTORE_BIN or tools on PATH"
        )


@dataclass(frozen=True)
class DatabaseFactory:
    postgres: Postgres
    cleanup: ExitStack

    def __call__(self, schema: str, *, migrated: bool = False) -> DatabaseRepository:
        return self.cleanup.enter_context(
            self.postgres.isolated_database(schema, migrated=migrated)
        )


@pytest.fixture
def databases(postgres: Postgres) -> Iterator[DatabaseFactory]:
    with ExitStack() as cleanup:
        yield DatabaseFactory(postgres, cleanup)


@pytest.fixture(scope="module")
def module_databases(postgres: Postgres) -> Iterator[DatabaseFactory]:
    """Only keep databases needed by shared archives or concurrent transfers."""
    with ExitStack() as cleanup:
        yield DatabaseFactory(postgres, cleanup)


@dataclass(frozen=True)
class RecoveryArchive:
    directory: Path
    result: BackupResult

    @property
    def schema(self) -> str:
        return self.result.manifest.schema_name


@dataclass(frozen=True)
class RecoverySource:
    source: DatabaseRepository
    service: AnalysisService
    store: LocalObjectStore
    snapshot_id: UUID
    token: str = field(repr=False)

    def archive(self, directory: Path, tools: PostgresTools) -> RecoveryArchive:
        result = recovery.backup_service(
            SecretStr(self.source._dsn),
            self.source.schema,
            self.store,
            directory,
            tools=tools,
            attestation=stopped(),
        )
        return RecoveryArchive(directory, result)


def make_source(databases: DatabaseFactory, root: Path) -> RecoverySource:
    database = databases("recovery_scope", migrated=True)
    store = local(root / "source-objects")
    service = analysis_service(database, store, root / "source-work")
    token = database.create_token("recovery-user", "user")
    export = ExportV2.model_validate_json(
        (Path(__file__).parents[1] / "fixtures/experiment-v2.json").read_bytes()
    )
    snapshot = service.create_snapshot(database.authenticate(token), export)
    return RecoverySource(database, service, store, snapshot.snapshot_id, token)


@pytest.fixture
def minimal(databases: DatabaseFactory, tmp_path: Path) -> RecoverySource:
    return make_source(databases, tmp_path)

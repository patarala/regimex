"""Build a disposable PostgreSQL source and create an archive on demand."""

import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from pydantic import SecretStr

psycopg = pytest.importorskip("psycopg")
pytest.importorskip("alembic")
pytest.importorskip("procrastinate")

from psycopg import sql
from psycopg.conninfo import make_conninfo

from regimex.application import recovery
from regimex.application.service import AnalysisService
from regimex.exports import ExportV2
from regimex.infrastructure.database import DatabaseRepository
from regimex.infrastructure.maintenance import ServicesStoppedAttestation
from regimex.infrastructure.object_store import LocalObjectStore, ObjectStore
from regimex.model_registry import ArchitectureRegistry
from regimex.recovery_contracts import BackupResult, PostgresTools

DatabaseFactory = Callable[[str], DatabaseRepository]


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


@pytest.fixture(scope="module")
def databases() -> Iterator[DatabaseFactory]:
    maintenance = os.environ.get("REGIMEX_TEST_DATABASE_DSN")
    if not maintenance:
        pytest.skip(
            "set REGIMEX_TEST_DATABASE_DSN to a disposable PostgreSQL cluster with CREATEDB"
        )
    created = []

    def create(schema: str = "public") -> DatabaseRepository:
        name = "regimex_recovery_" + uuid4().hex
        with psycopg.connect(maintenance, autocommit=True) as connection:
            try:
                connection.execute(
                    sql.SQL("CREATE DATABASE {} TEMPLATE template0").format(sql.Identifier(name))
                )
            except psycopg.errors.InsufficientPrivilege:
                pytest.skip("offline restore needs CREATEDB on the disposable test cluster")
        created.append(name)
        return DatabaseRepository(make_conninfo(maintenance, dbname=name), schema=schema)

    try:
        yield create
    finally:
        with psycopg.connect(maintenance, autocommit=True) as connection:
            for name in reversed(created):
                connection.execute(
                    sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name))
                )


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
    database = databases("recovery_scope")
    database.migrate()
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

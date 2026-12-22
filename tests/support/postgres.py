"""Fresh PostgreSQL schemas for tests that share a disposable cluster."""

import os
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest

if TYPE_CHECKING:
    from regimex.infrastructure.database import DatabaseRepository
    from regimex.infrastructure.s3_coordination import S3Coordinator

_TEMPLATE_SCHEMA = "regimex_template"


@pytest.fixture
def s3_coordinator(postgres: Postgres) -> Iterator[S3Coordinator]:
    from regimex.infrastructure.s3_coordination import S3Coordinator

    with postgres.database("s3_test_") as database:
        yield S3Coordinator(database)


def _drop_database(dsn: str, name: str) -> None:
    import psycopg
    from psycopg import sql

    with psycopg.connect(dsn, autocommit=True) as connection:
        connection.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(name)))


@contextmanager
def _temporary_database(dsn: str, template: str) -> Iterator[tuple[str, str]]:
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import make_conninfo

    name = "regimex_test_" + uuid4().hex
    target = sql.Identifier(name)
    with ExitStack() as cleanup:
        with psycopg.connect(dsn, autocommit=True) as connection:
            connection.execute(
                sql.SQL("CREATE DATABASE {} TEMPLATE {} ALLOW_CONNECTIONS false").format(
                    target, sql.Identifier(template)
                )
            )
            # Register only names we successfully created. Leaked connections must fail teardown.
            cleanup.callback(_drop_database, dsn, name)
            connection.execute(sql.SQL("REVOKE CONNECT ON DATABASE {} FROM PUBLIC").format(target))
            connection.execute(sql.SQL("ALTER DATABASE {} ALLOW_CONNECTIONS true").format(target))
        yield name, make_conninfo(dsn, dbname=name)


@dataclass(frozen=True)
class Postgres:
    _dsn: str = field(repr=False)
    _can_create_database: bool
    _template: str | None = None

    @contextmanager
    def database(self, prefix: str) -> Iterator[DatabaseRepository]:
        """Keep independently requested fixtures isolated, even within a single test."""
        import psycopg
        from psycopg import sql

        from regimex.infrastructure.database import DatabaseRepository

        schema = prefix + uuid4().hex
        if self._template is None:
            repository = DatabaseRepository(self._dsn, schema=schema)
            try:
                repository.migrate()
                yield repository
            finally:
                with psycopg.connect(self._dsn, autocommit=True) as connection:
                    connection.execute(
                        sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema))
                    )
            return

        with self.isolated_database(schema, migrated=True) as repository:
            yield repository

    @contextmanager
    def isolated_database(
        self, schema: str, *, migrated: bool = False
    ) -> Iterator[DatabaseRepository]:
        """Restore targets need a new, empty database even when cloning is enabled."""
        import psycopg
        from psycopg import sql

        from regimex.infrastructure.database import DatabaseRepository

        if not self._can_create_database:
            pytest.skip("offline restore needs CREATEDB on the disposable test cluster")
        # template0 already has a public schema, so we cannot rename a copy to public.
        template = self._template if migrated and schema != "public" else None
        with _temporary_database(self._dsn, template or "template0") as (_, dsn):
            repository = DatabaseRepository(dsn, schema=schema)
            if template is None:
                if migrated:
                    repository.migrate()
                yield repository
                return
            with psycopg.connect(dsn) as connection:
                connection.execute(
                    sql.SQL("ALTER SCHEMA {} RENAME TO {}").format(
                        sql.Identifier(_TEMPLATE_SCHEMA), sql.Identifier(schema)
                    )
                )
                # A database copy also duplicates the installation identity seeded by 0001.
                updated = connection.execute(
                    sql.SQL(
                        "UPDATE {}.regimex_maintenance_identity "
                        "SET installation_id=gen_random_uuid(), created_at=DEFAULT WHERE singleton"
                    ).format(sql.Identifier(schema))
                )
                assert updated.rowcount == 1
            yield repository


@pytest.fixture(scope="session")
def postgres() -> Iterator[Postgres]:
    dsn = os.environ.get("REGIMEX_TEST_DATABASE_DSN")
    if not dsn:
        pytest.skip("set REGIMEX_TEST_DATABASE_DSN to a disposable PostgreSQL database")
    psycopg = pytest.importorskip("psycopg", reason="install the service extra")
    pytest.importorskip("alembic", reason="install the service extra")
    pytest.importorskip("procrastinate", reason="install the service extra")

    with psycopg.connect(dsn) as connection:
        can_create = connection.execute(
            "SELECT rolcreatedb OR rolsuper FROM pg_roles WHERE rolname=current_user"
        ).fetchone() == (True,)
    if not can_create or os.environ.get("REGIMEX_TEST_DATABASE_CLONES") != "1":
        yield Postgres(dsn, can_create)
        return

    from psycopg import sql

    from regimex.infrastructure.database import DatabaseRepository

    with _temporary_database(dsn, "template0") as (name, source):
        DatabaseRepository(source, schema=_TEMPLATE_SCHEMA).migrate()
        with psycopg.connect(dsn, autocommit=True) as connection:
            connection.execute(
                sql.SQL("ALTER DATABASE {} ALLOW_CONNECTIONS false").format(sql.Identifier(name))
            )
        yield Postgres(dsn, can_create, name)

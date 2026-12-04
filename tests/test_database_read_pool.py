"""PostgreSQL session reuse at the HTTP process boundary."""

import pytest

pytest.importorskip("psycopg", reason="install the service extra")

import psycopg
from test_api import PersistentAPI, persistent_api

from regimex.infrastructure.auth_repository import AuthRepository
from regimex.infrastructure.maintenance import service_application_name
from regimex.service_contracts import ServiceError, Unauthorized

__all__ = ["persistent_api"]


def test_read_pool_reuses_clean_sessions_and_closes_at_shutdown(
    persistent_api: PersistentAPI,
) -> None:
    database = persistent_api.repository
    with database.serve_reads(max_size=1):
        with database.read_connection() as first:
            pid = first.info.backend_pid
            first.execute("SET application_name = 'first-borrower'")
            first.execute("SELECT pg_advisory_lock(%s::bigint)", (pid,))
        with (
            pytest.raises(psycopg.errors.ReadOnlySqlTransaction),
            database.read_connection() as read,
        ):
            assert read.info.backend_pid == pid
            assert read.execute("SHOW application_name").fetchone() == (
                service_application_name(database.schema),
            )
            assert read.execute("SELECT current_schema()").fetchone() == (database.schema,)
            read.execute("DELETE FROM regimex_restore_state")
        with database.connection() as writer:
            assert writer.info.backend_pid != pid
            assert writer.execute(
                "SELECT pg_try_advisory_xact_lock(%s::bigint)", (pid,)
            ).fetchone() == (True,)
        with database.read_connection() as recovered:
            assert recovered.info.backend_pid == pid
            assert recovered.execute("SELECT 1").fetchone() == (1,)
    assert first.closed
    with database.read_connection() as direct:
        assert direct.info.backend_pid != pid


def test_reused_sessions_see_revocation_restore_and_database_disconnect(
    persistent_api: PersistentAPI,
) -> None:
    database = persistent_api.repository
    auth = AuthRepository(database)
    session = auth.issue_session(persistent_api.tokens["alice"]).cookie_value.get_secret_value()
    with database.connection() as admin, database.serve_reads(max_size=1):
        admin.autocommit = True
        assert auth.authenticate_session(session).principal.owner_id == "alice"
        with database.read_connection() as reader:
            pid = reader.info.backend_pid
        admin.execute("SELECT pg_terminate_backend(%s, 5000)", (pid,))
        with database.read_connection() as replacement:
            assert replacement.info.backend_pid != pid
        admin.execute("DELETE FROM regimex_restore_state")
        with pytest.raises(ServiceError) as error:
            auth.authenticate_session(session)
        assert error.value.code == "restore_incomplete"
        admin.execute("INSERT INTO regimex_restore_state(singleton,ready) VALUES(true,true)")
        auth.revoke_session(session)
        with pytest.raises(Unauthorized):
            auth.authenticate_session(session)

"""PostgreSQL session reuse at the HTTP process boundary."""

import pytest

pytest.importorskip("psycopg", reason="install the service extra")

import psycopg
from test_api import PersistentAPI, persistent_api

from regimex.infrastructure import read_sessions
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


def test_lookup_keeps_null_rows_and_clears_session_state(persistent_api: PersistentAPI) -> None:
    database = persistent_api.repository
    nulls = "SELECT NULL::text,NULL::bytea WHERE %s"
    assert database.read_record(nulls, (True,)) == (None, None)
    with database.serve_reads(max_size=1):
        for binary in (True, False):
            assert database.read_record(nulls, (True,), binary=binary) == (None, None)
            assert database.read_record(nulls, (False,), binary=binary) is None
            value = bytes(range(256))
            assert database.read_record("SELECT %s::bytea", (value,), binary=binary) == (value,)

        marked = database.read_record(
            "SELECT pg_backend_pid(),set_config('application_name',%s,false)", ("temporary",)
        )
        assert marked is not None
        assert database.read_record(
            "SELECT pg_backend_pid(),current_setting('application_name')", ()
        ) == (marked[0], service_application_name(database.schema))


def test_lookup_checks_restore_before_returning_and_reconnects(
    persistent_api: PersistentAPI,
) -> None:
    database = persistent_api.repository
    with database.connection() as admin, database.serve_reads(max_size=1):
        admin.autocommit = True
        old = database.read_record("SELECT pg_backend_pid()", ())
        assert old is not None
        admin.execute("SELECT pg_terminate_backend(%s,5000)", old)
        new = database.read_record("SELECT pg_backend_pid()", ())
        assert new is not None and old != new
        admin.execute("DELETE FROM regimex_restore_state")
        for present in (False, True):
            with pytest.raises(ServiceError) as error:
                database.read_record("SELECT 1 WHERE %s", (present,))
            assert error.value.code == "restore_incomplete"
        admin.execute("DROP TABLE regimex_restore_state")
        with pytest.raises(ServiceError) as error:
            database.read_record("SELECT 1", ())
        assert error.value.code == "schema_unavailable"


@pytest.mark.parametrize("pooled", [False, True])
def test_panel_batch_ends_its_transaction_on_success_and_failure(
    persistent_api: PersistentAPI, pooled: bool
) -> None:
    from contextlib import nullcontext

    db = persistent_api.repository
    item = read_sessions.Statement("SELECT %s::text", ("owner'; %s",))
    invalid = read_sessions.Statement("SELECT 1 / %s", (0,))
    with (
        db.serve_reads(max_size=1) if pooled else nullcontext(),
        db.read_connection(autocommit=True) as connection,
    ):
        with read_sessions.read_snapshot(connection, item, item) as panels:
            assert panels == ([("owner'; %s",)], [("owner'; %s",)])
            assert connection.execute("SHOW transaction_isolation").fetchone() == (
                "repeatable read",
            )
            with (
                pytest.raises(psycopg.ProgrammingError, match="idle"),
                read_sessions.read_snapshot(connection, item),
            ):
                pytest.fail("A nested panel read must not claim its caller's transaction")
            assert connection.execute("SELECT 1").fetchone() == (1,)
        assert connection.info.transaction_status == psycopg.pq.TransactionStatus.IDLE
        with (
            pytest.raises(psycopg.errors.DivisionByZero),
            read_sessions.read_snapshot(connection, item, invalid),
        ):
            pytest.fail("A failed batch must not expose partial results")
        assert connection.info.transaction_status == psycopg.pq.TransactionStatus.IDLE
        with (
            pytest.raises(ValueError, match="decode failed"),
            read_sessions.read_snapshot(connection, item),
        ):
            raise ValueError("decode failed")
        assert connection.info.transaction_status == psycopg.pq.TransactionStatus.IDLE
        assert connection.execute("SELECT 2").fetchone() == (2,)


@pytest.mark.parametrize("pooled", [False, True])
def test_read_snapshot_is_read_only_consistent_and_released_after_errors(
    persistent_api: PersistentAPI, pooled: bool
) -> None:
    from contextlib import nullcontext

    db = persistent_api.repository
    with db.connection() as writer:
        writer.execute("CREATE TABLE sample_revisions (revision integer)")
        writer.execute("INSERT INTO sample_revisions VALUES (1)")

    query = "SELECT revision FROM sample_revisions"
    with db.serve_reads(max_size=1) if pooled else nullcontext():
        with db.read_snapshot() as reader:
            assert reader.execute(query).fetchone() == (1,)
            with db.connection() as writer:
                writer.execute("UPDATE sample_revisions SET revision = 2")
            assert reader.execute(query).fetchone() == (1,)
            with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
                reader.execute("DELETE FROM sample_revisions")
        with db.read_snapshot() as reader:
            assert reader.execute(query).fetchone() == (2,)

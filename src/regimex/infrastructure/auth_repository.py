"""Database authority for browser sessions and asserted integration subjects."""

import hashlib
import re
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import cast
from uuid import uuid4

from pydantic import SecretStr, TypeAdapter

from regimex.access_contracts import ExternalIdentifier, IntegrationScope
from regimex.auth_contracts import IssuedSession, SessionRecord
from regimex.infrastructure.database import DatabaseRepository
from regimex.infrastructure.identity_namespaces import new_subject_owner
from regimex.infrastructure.integration_limits import IntegrationLimitsRepository, lock_integration
from regimex.infrastructure.integration_repository import authenticate_token, require_integration
from regimex.infrastructure.read_sessions import Connection, Row
from regimex.service_contracts import (
    CapacityExceeded,
    Forbidden,
    Principal,
    ServiceError,
    Unauthorized,
)
from regimex.storage import content_hash

SESSION = re.compile(r"rgxs_[A-Za-z0-9_-]{43}\Z")
_EXTERNAL = TypeAdapter(ExternalIdentifier)

_ACTIVE_SESSION = """
SELECT s.session_id, s.created_at, LEAST(s.expires_at, t.expires_at) AS expires_at,
       t.token_id, t.owner_id, t.role
FROM regimex_sessions s JOIN regimex_tokens t ON t.token_id = s.token_id
WHERE s.session_sha256 = %s AND s.expires_at > clock_timestamp()
  AND t.revoked_at IS NULL
  AND (t.expires_at IS NULL OR t.expires_at > clock_timestamp())
  AND t.role IN ('user', 'admin') AND t.source_namespace IS NULL
"""


def session_hash(raw_session: str) -> str:
    if SESSION.fullmatch(raw_session) is None:
        raise Unauthorized()
    return hashlib.sha256(raw_session.encode("ascii")).hexdigest()


@dataclass(frozen=True, slots=True)
class SessionRead:
    """A verified cookie and its connection, valid only within open_session."""

    record: SessionRecord
    database: DatabaseRepository
    connection: Connection


class AuthRepository:
    def __init__(self, database: DatabaseRepository) -> None:
        self.database = database

    def issue_session(
        self, raw_token: str, *, ttl_seconds: int = 1800, maximum_sessions: int = 8
    ) -> IssuedSession:
        if type(ttl_seconds) is not int or not 60 <= ttl_seconds <= 8 * 3600:
            raise ValueError("Session lifetime must be between one minute and eight hours.")
        if type(maximum_sessions) is not int or not 1 <= maximum_sessions <= 32:
            raise ValueError("The active session limit must be between one and 32.")
        raw_session = "rgxs_" + secrets.token_urlsafe(32)
        with self.database.connection() as connection:
            principal = authenticate_token(connection, raw_token, lock=True)
            if principal.role == "integration":
                raise Forbidden("Integration credentials cannot create browser sessions.")
            now_row = connection.execute(
                "SELECT clock_timestamp(),expires_at FROM regimex_tokens WHERE token_id=%s",
                (principal.token_id,),
            ).fetchone()
            assert now_row is not None
            now = cast(datetime, now_row[0])
            expires_at = now + timedelta(seconds=ttl_seconds)
            if now_row[1] is not None:
                expires_at = min(expires_at, cast(datetime, now_row[1]))
                if expires_at <= now:
                    raise Unauthorized()
            connection.execute(
                "DELETE FROM regimex_sessions WHERE token_id=%s AND expires_at<=%s",
                (principal.token_id, now),
            )
            count = connection.execute(
                "SELECT count(*) FROM regimex_sessions WHERE token_id=%s", (principal.token_id,)
            ).fetchone()
            assert count is not None
            if cast(int, count[0]) >= maximum_sessions:
                raise CapacityExceeded(
                    "This token has reached its browser session limit. "
                    "Sign out in another browser or wait for an existing session to expire."
                )
            record = SessionRecord(
                session_id=uuid4(),
                principal=principal,
                created_at=now,
                expires_at=expires_at,
            )
            connection.execute(
                "INSERT INTO regimex_sessions "
                "(session_id,token_id,session_sha256,created_at,expires_at) "
                "VALUES (%s,%s,%s,%s,%s)",
                (
                    record.session_id,
                    principal.token_id,
                    session_hash(raw_session),
                    now,
                    record.expires_at,
                ),
            )
        return IssuedSession(SecretStr(raw_session), record)

    def authenticate_session(self, raw_session: str) -> SessionRecord:
        with self.open_session(raw_session) as session:
            return session.record

    @contextmanager
    def open_session(self, raw_session: str) -> Iterator[SessionRead]:
        checksum = session_hash(raw_session)
        with self.database.open_lookup(_ACTIVE_SESSION, (checksum,)) as (connection, row):
            yield SessionRead(self._record(row), self.database, connection)

    @staticmethod
    def _record(row: Row | None) -> SessionRecord:
        if row is None:
            raise Unauthorized()
        session_id, created, expires, token_id, owner_id, role = row
        return SessionRecord.model_validate(
            {
                "session_id": session_id,
                "created_at": created,
                "expires_at": expires,
                "principal": {"token_id": token_id, "owner_id": owner_id, "role": role},
            }
        )

    def revoke_session(self, raw_session: str) -> None:
        checksum = session_hash(raw_session)
        with self.database.connection() as connection:
            row = connection.execute(
                f"""
                DELETE FROM regimex_sessions AS target
                USING ({_ACTIVE_SESSION}) AS active
                WHERE target.session_id = active.session_id
                RETURNING active.*
                """,
                (checksum,),
            ).fetchone()
            # Only the request that deleted a valid session may clear its cookie.
            self._record(row)

    def bind_subject(
        self,
        raw_token: str,
        subject: str,
        run_id: str,
        *,
        maximum_subjects: int = 100_000,
        required_scopes: tuple[IntegrationScope, ...] = (),
        limits: IntegrationLimitsRepository | None = None,
    ) -> Principal:
        subject = _EXTERNAL.validate_python(subject, strict=True)
        run_id = _EXTERNAL.validate_python(run_id, strict=True)
        if type(maximum_subjects) is not int or not 1 <= maximum_subjects <= 1_000_000:
            raise ValueError("The integration subject bound must be between one and one million.")
        subject_sha256 = content_hash({"version": "external-subject/1.0", "subject": subject})
        with self.database.connection() as connection:
            principal = authenticate_token(connection, raw_token, touch=False)
            try:
                if principal.role != "integration" or principal.source_namespace is None:
                    raise Forbidden(
                        "Only a registered integration backend can assert an external subject."
                    )
                lock_integration(self.database, connection, principal, token_update=True)
                principal = authenticate_token(connection, raw_token)
                require_integration(connection, principal, scopes=required_scopes)
                self.database._lock(
                    connection,
                    "integration:" + content_hash([principal.owner_id, principal.source_namespace]),
                )
                row = connection.execute(
                    "SELECT effective_owner_id FROM regimex_integration_subjects "
                    "WHERE integration_owner_id=%s AND source_namespace=%s AND subject_sha256=%s",
                    (principal.owner_id, principal.source_namespace, subject_sha256),
                ).fetchone()
                if row is None:
                    count = connection.execute(
                        "SELECT count(*) FROM regimex_integration_subjects "
                        "WHERE integration_owner_id=%s AND source_namespace=%s",
                        (principal.owner_id, principal.source_namespace),
                    ).fetchone()
                    assert count is not None
                    if cast(int, count[0]) >= maximum_subjects:
                        raise CapacityExceeded(
                            "The integration has reached its registered subject limit."
                        )
                    owner_id = new_subject_owner(connection)
                    connection.execute(
                        "INSERT INTO regimex_integration_subjects "
                        "(integration_owner_id,source_namespace,subject_sha256,effective_owner_id) "
                        "VALUES (%s,%s,%s,%s)",
                        (principal.owner_id, principal.source_namespace, subject_sha256, owner_id),
                    )
                else:
                    owner_id = cast(str, row[0])
                bound = principal.model_copy(update={"owner_id": owner_id, "run_scope": run_id})
                if limits is not None:
                    limits.consume_in_transaction(connection, bound)
                return bound
            except ServiceError as error:
                if principal.role == "integration":
                    error.integration_id = principal.integration_id
                    error.token_id = principal.token_id
                raise

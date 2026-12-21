"""Transfer private training state across retries, including retries on another host."""

import hashlib
import logging
from dataclasses import dataclass
from uuid import UUID

import psycopg

from regimex.infrastructure.database import DatabaseRepository
from regimex.service_contracts import StaleAttempt
from regimex.training_recovery import MAX_CHECKPOINT_BYTES

_LOG = logging.getLogger("regimex.training")


def active_training_attempt(
    connection: psycopg.Connection[tuple[object, ...]], operation_id: UUID, token: UUID
) -> int:
    operation = DatabaseRepository._operation(connection, operation_id, lock=True)
    if (
        operation.kind != "training"
        or operation.attempt_token != token
        or operation.state != "running"
    ):
        raise StaleAttempt()
    return operation.attempt


@dataclass(frozen=True, slots=True)
class TrainingCheckpoints:
    database: DatabaseRepository

    def save(self, run_id: UUID, token: UUID, data: bytes) -> None:
        if not 0 < len(data) <= MAX_CHECKPOINT_BYTES:
            raise ValueError("Invalid training checkpoint size")
        digest = hashlib.sha256(data).hexdigest()
        with self.database.connection(heartbeat=True) as connection:
            attempt = active_training_attempt(connection, run_id, token)
            connection.execute(
                """INSERT INTO regimex_training_checkpoints (operation_id, attempt, sha256, payload)
                   VALUES (%s, %s, %s, %s)
                   ON CONFLICT (operation_id) DO UPDATE SET
                       attempt=excluded.attempt, sha256=excluded.sha256,
                       payload=excluded.payload""",
                (run_id, attempt, digest, data),
            )

    def load(self, run_id: UUID, token: UUID) -> bytes | None:
        with self.database.connection() as connection:
            attempt = active_training_attempt(connection, run_id, token)
            row = connection.execute(
                "SELECT payload,sha256 FROM regimex_training_checkpoints "
                "WHERE operation_id=%s AND attempt < %s",
                (run_id, attempt),
                binary=True,
            ).fetchone()
        if row is None:
            return None
        data, digest = row
        if not isinstance(data, bytes) or hashlib.sha256(data).hexdigest() != digest:
            _LOG.warning("Ignoring a damaged training checkpoint for run %s", run_id)
            return None
        return data

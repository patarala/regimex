"""Client-side deadlines for short lease transactions, including network stalls."""

import time

import psycopg
from psycopg.abc import PQGen


class HeartbeatConnection(psycopg.Connection[tuple[object, ...]]):
    """Bound the complete transaction without duplicating repository SQL.

    Server statement timeouts cannot bound a connection that stops delivering
    server responses. Psycopg's wait timeout covers that client-side wait too.
    A timed-out connection is discarded before context-manager rollback, which
    would otherwise make another round trip through the stalled transport.
    """

    timeout_seconds: float = 15.0
    _deadline: float | None = None

    @property
    def timed_out(self) -> bool:
        return self._deadline is not None and time.monotonic() >= self._deadline

    def start_renewal(self) -> None:
        """A new heartbeat gets a new deadline only after the previous commit."""
        if self.closed:
            raise psycopg.OperationalError("The heartbeat session closed between renewals.")
        if self.info.transaction_status != psycopg.pq.TransactionStatus.IDLE:
            raise psycopg.ProgrammingError("A heartbeat transaction is still in progress.")
        self._deadline = None

    def wait[T](self, gen: PQGen[T], interval: float = 0.1, timeout: float | None = None) -> T:
        if self._deadline is None:
            self._deadline = time.monotonic() + self.timeout_seconds
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            self.close()
            raise psycopg.OperationalError("Heartbeat database transaction timed out.")
        limit = remaining if timeout is None else min(remaining, timeout)
        try:
            return super().wait(gen, interval=interval, timeout=limit)
        except psycopg.OperationalError:
            self.close()
            if self.timed_out:
                raise psycopg.OperationalError(
                    "Heartbeat database transaction timed out."
                ) from None
            raise

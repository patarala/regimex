"""Index the current benchmark registry with a verified replay checkpoint."""

import psycopg
from alembic import op

from regimex.infrastructure.benchmark_journal import audit_registry, save_checkpoint

revision = "0020_benchmark_checkpoint"
down_revision = "0019_attempt_history"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """CREATE TABLE regimex_benchmark_checkpoint (
            singleton boolean PRIMARY KEY CHECK (singleton),
            revision bigint NOT NULL REFERENCES regimex_benchmark_revisions(revision),
            registry jsonb NOT NULL)"""
    )
    # Bind the first checkpoint to the complete verified pre-upgrade chain.
    connection = op.get_bind().connection.driver_connection
    if not isinstance(connection, psycopg.Connection):
        raise TypeError("Benchmark migration requires the service's PostgreSQL connection.")
    save_checkpoint(connection, audit_registry(connection))


def downgrade() -> None:
    raise RuntimeError("Database downgrades are not supported.")

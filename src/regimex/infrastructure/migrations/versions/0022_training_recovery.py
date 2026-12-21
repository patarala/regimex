"""Keep a bounded, replaceable snapshot for an unfinished neural fit."""

from alembic import op

revision = "0022_training_recovery"
down_revision = "0021_workspace_search"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """CREATE TABLE regimex_training_checkpoints (
            operation_id uuid PRIMARY KEY REFERENCES regimex_training_runs(operation_id)
                ON DELETE CASCADE,
            attempt integer NOT NULL CHECK (attempt > 0),
            sha256 text NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'),
            payload bytea NOT NULL CHECK (octet_length(payload) BETWEEN 1 AND 16777216))"""
    )


def downgrade() -> None:
    raise RuntimeError("Database downgrades are not supported.")

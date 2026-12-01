"""Keep diagnostics from training attempts that ended without publishing weights."""

from alembic import op

revision = "0019_attempt_history"
down_revision = "0018_imported_publication"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """CREATE TABLE regimex_training_attempts (
               operation_id uuid NOT NULL REFERENCES regimex_training_runs(operation_id)
                   ON DELETE CASCADE,
               attempt integer NOT NULL CHECK (attempt > 0),
               outcome text NOT NULL CHECK (outcome IN ('failed','cancelled','retry')),
               ended_at timestamptz NOT NULL,
               failure jsonb,
               recorded_points integer NOT NULL CHECK (recorded_points >= 0),
               measurements jsonb NOT NULL,
               PRIMARY KEY (operation_id, attempt)
           )"""
    )


def downgrade() -> None:
    raise RuntimeError("Database downgrades are not supported.")

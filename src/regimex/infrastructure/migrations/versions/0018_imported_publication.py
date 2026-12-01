"""Record the verified imported run when an administrator activates its model."""

from alembic import op

revision = "0018_imported_publication"
down_revision = "0017_training_preparations"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """ALTER TABLE regimex_publication_requests
           ALTER COLUMN evaluation_run_id DROP NOT NULL,
           ADD COLUMN imported_training_run_id uuid REFERENCES regimex_training_runs(operation_id),
           ADD CONSTRAINT publication_has_one_source CHECK
               (num_nonnulls(evaluation_run_id, imported_training_run_id) = 1)"""
    )


def downgrade() -> None:
    raise RuntimeError("Database downgrades are not supported.")

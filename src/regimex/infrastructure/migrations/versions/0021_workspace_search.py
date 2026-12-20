"""Backfill searchable run and connection metadata without loading model outputs or keys."""

from alembic import op
from sqlalchemy import text

from regimex.infrastructure.history_search import search_text, training_identifiers

revision = "0021_workspace_search"
down_revision = "0020_benchmark_checkpoint"
branch_labels = None
depends_on = None


def upgrade() -> None:
    connection = op.get_bind()
    op.execute(
        "ALTER TABLE regimex_training_runs "
        "ADD COLUMN display_name_search text, ADD COLUMN identifiers_search text"
    )
    runs = text(
        "SELECT t.operation_id, t.display_name, r.request->>'architecture_id' AS architecture_id, "
        "t.model_version_id, t.dataset_id FROM regimex_training_runs t "
        "JOIN regimex_admin_runs r USING (operation_id)"
    ).execution_options(yield_per=500)
    with connection.execute(runs) as rows:
        for batch in rows.partitions(500):
            connection.execute(
                text(
                    "UPDATE regimex_training_runs SET display_name_search=:name, "
                    "identifiers_search=:identifiers WHERE operation_id=:id"
                ),
                [
                    {
                        "id": row.operation_id,
                        "name": search_text(row.display_name or ""),
                        "identifiers": training_identifiers(
                            row.architecture_id, row.model_version_id, row.dataset_id
                        ),
                    }
                    for row in batch
                ],
            )
    op.execute(
        "ALTER TABLE regimex_training_runs ALTER COLUMN display_name_search SET NOT NULL, "
        "ALTER COLUMN identifiers_search SET NOT NULL"
    )

    op.execute("ALTER TABLE regimex_integrations ADD COLUMN metadata_search text")
    connections = text(
        "SELECT integration_id,display_name,owner_id,source_namespace FROM regimex_integrations"
    ).execution_options(yield_per=500)
    with connection.execute(connections) as rows:
        for batch in rows.partitions(500):
            connection.execute(
                text(
                    "UPDATE regimex_integrations SET metadata_search=:value "
                    "WHERE integration_id=:id"
                ),
                [
                    {
                        "id": row.integration_id,
                        "value": search_text(row.display_name, row.owner_id, row.source_namespace),
                    }
                    for row in batch
                ],
            )
    op.execute("ALTER TABLE regimex_integrations ALTER COLUMN metadata_search SET NOT NULL")


def downgrade() -> None:
    raise RuntimeError("Database downgrades are not supported.")

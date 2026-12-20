"""Recreate revision 0020 in an isolated migration fixture."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from psycopg import Connection


def before_workspace_search(connection: Connection[tuple[object, ...]]) -> None:
    connection.execute(
        "ALTER TABLE regimex_training_runs DROP COLUMN display_name_search, "
        "DROP COLUMN identifiers_search"
    )
    connection.execute("ALTER TABLE regimex_integrations DROP COLUMN metadata_search")
    connection.execute("UPDATE alembic_version SET version_num='0020_benchmark_checkpoint'")

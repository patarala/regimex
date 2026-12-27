"""PostgreSQL schema names and the single migration head required by the service."""

import re
from typing import TYPE_CHECKING, Annotated, Final

from pydantic import Field

if TYPE_CHECKING:
    from regimex.infrastructure.maintenance import Connection

SCHEMA_REVISION: Final = "0022_training_recovery"

_SERVICE_NAME = r"^[a-z][a-z0-9_]{0,62}$"
# Offline tools also accept archives whose schema starts with an underscore.
_ARCHIVE_NAME = r"^[a-z_][a-z0-9_]{0,62}$"
ServiceSchema = Annotated[str, Field(pattern=_SERVICE_NAME)]
ArchiveSchema = Annotated[str, Field(pattern=_ARCHIVE_NAME)]


def service_schema(name: str) -> str:
    if re.fullmatch(_SERVICE_NAME, name) is None:
        raise ValueError("database schema must be a lowercase PostgreSQL identifier")
    return name


def archive_schema(name: str) -> str:
    if re.fullmatch(_ARCHIVE_NAME, name) is None:
        raise ValueError("Maintenance requires a bounded lowercase PostgreSQL schema identifier.")
    return name


def has_revision(connection: Connection, expected: str) -> bool:
    # Alembic can store more than one head after diverging migrations.
    rows = connection.execute("SELECT version_num FROM alembic_version LIMIT 2").fetchall()
    return rows == [(expected,)]

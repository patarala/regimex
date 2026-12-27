"""Bind immutable object keys to one verified content digest and storage generation."""

from psycopg.types.json import Jsonb
from pydantic import ValidationError

from regimex.infrastructure.object_store import ObjectInfo
from regimex.infrastructure.read_sessions import Connection, Row
from regimex.infrastructure.resource_lifecycle import require_object_key
from regimex.service_contracts import Conflict


def decode_object(row: Row) -> ObjectInfo:
    try:
        info = ObjectInfo.model_validate(row[0])
    except ValidationError as exc:
        raise Conflict("The stored object metadata is malformed.") from exc
    if (info.key, info.sha256, info.size_bytes, info.version_id) != row[1:]:
        raise Conflict("The registered object metadata differs from its stored generation.")
    return info


def registered_object(connection: Connection, key: str) -> ObjectInfo | None:
    row = connection.execute(
        """
        SELECT document, object_key, sha256, size_bytes, version_id
        FROM regimex_objects WHERE object_key = %s
        """,
        (key,),
    ).fetchone()
    return decode_object(row) if row is not None else None


def register_object(connection: Connection, value: ObjectInfo) -> None:
    require_object_key(connection, value.key)
    row = connection.execute(
        """
        INSERT INTO regimex_objects (object_key, sha256, size_bytes, version_id, document)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (object_key) DO NOTHING
        RETURNING document, object_key, sha256, size_bytes, version_id
        """,
        (value.key, value.sha256, value.size_bytes, value.version_id, Jsonb(value.model_dump())),
    ).fetchone()
    stored = decode_object(row) if row is not None else registered_object(connection, value.key)
    if stored != value:
        raise Conflict("The immutable object key already identifies different bytes or a version.")

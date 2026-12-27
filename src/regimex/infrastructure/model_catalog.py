"""PostgreSQL model lookup, publication visibility and deployment selection."""

from typing import cast

from regimex.infrastructure.read_sessions import Connection, ReadQuery, Row
from regimex.service_contracts import Conflict, ModelRecord, NotFound, Principal

type CatalogPage = tuple[tuple[ModelRecord, ...], str | None]

MODEL_COLUMNS = """
    m.document::text, m.model_version_id, m.architecture_id, m.bundle_sha256, m.manifest_key
"""

_PUBLISHED = """
    EXISTS (
        SELECT 1 FROM regimex_publication_audit p
        WHERE p.model_version_id = m.model_version_id
    )
"""


def decode_model(row: Row) -> ModelRecord:
    model = ModelRecord.model_validate_json(cast(str, row[0]))
    identity = (
        model.model_version_id,
        model.architecture_id,
        model.bundle_sha256,
        model.manifest.key,
    )
    if identity != row[1:]:
        raise Conflict("The model document differs from its registered identity.")
    if model.inference_runtime.policy_sha256 != model.inference_policy_sha256:
        raise Conflict("The stored inference runtime differs from its policy digest.")
    return model


def get_model(
    connection: Connection,
    version: str,
    *,
    lock: bool = False,
    published_only: bool = False,
) -> ModelRecord:
    """Resolve the active alias and optionally pin the model against weight deletion."""
    lock_clause = "FOR SHARE OF m" if lock else ""
    row = connection.execute(
        f"""
        SELECT {MODEL_COLUMNS}
        FROM regimex_models m
        WHERE m.model_version_id = CASE WHEN %(version)s = 'active'
            THEN (SELECT model_version_id FROM regimex_deployment WHERE singleton)
            ELSE %(version)s END
          AND m.weights_deletion_id IS NULL
          AND (NOT %(published_only)s OR {_PUBLISHED})
        {lock_clause}
        """,
        {"version": version, "published_only": published_only},
    ).fetchone()
    if row is None:
        raise NotFound("No registered model matches the requested version or active deployment.")
    return decode_model(row)


_PAGE_IDS = f"""
    SELECT m.model_version_id
    FROM regimex_models m
    WHERE m.weights_deletion_id IS NULL AND (NOT %s OR {_PUBLISHED})
    ORDER BY m.model_version_id
    LIMIT %s OFFSET %s
"""


def list_models(
    connection: Connection, principal: Principal, *, limit: int, offset: int, published_only: bool
) -> tuple[ModelRecord, ...]:
    rows = connection.execute(
        f"""
        WITH page AS ({_PAGE_IDS})
        SELECT {MODEL_COLUMNS}
        FROM page JOIN regimex_models m USING (model_version_id)
        ORDER BY m.model_version_id
        """,
        (published_only or principal.role != "admin", limit, offset),
    ).fetchall()
    return tuple(map(decode_model, rows))


def catalog_query(
    principal: Principal, *, limit: int, offset: int, published_only: bool
) -> ReadQuery[CatalogPage]:
    # The active version can be outside the page, including after the last page.
    # Join IDs first so an active model on the page has only one document to verify.
    require_publication = principal.role != "admin"
    return ReadQuery(
        f"""
        WITH page AS ({_PAGE_IDS}),
        active AS (
            SELECT m.model_version_id
            FROM regimex_deployment d
            JOIN regimex_models m USING (model_version_id)
            WHERE d.singleton AND m.weights_deletion_id IS NULL AND (NOT %s OR {_PUBLISHED})
        )
        SELECT page.model_version_id IS NOT NULL AS on_page,
               active.model_version_id IS NOT NULL AS deployed,
               {MODEL_COLUMNS}
        FROM page FULL JOIN active USING (model_version_id)
        JOIN regimex_models m USING (model_version_id)
        ORDER BY m.model_version_id
        """,
        (published_only or require_publication, limit, offset, require_publication),
        _decode_page,
    )


def _decode_page(rows: list[Row]) -> CatalogPage:
    items = []
    active_version = None
    for on_page, deployed, *fields in rows:
        model = decode_model(tuple(fields))
        if on_page:
            items.append(model)
        if deployed:
            active_version = model.model_version_id
    return tuple(items), active_version

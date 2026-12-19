"""Scoped experiment history and optimistic naming without rewriting observations."""

import unicodedata
from typing import TYPE_CHECKING, cast
from uuid import UUID

from regimex.history_contracts import (
    ExperimentName,
    ExperimentNameUpdate,
    ExperimentSummary,
    WorkspaceLimits,
    WorkspaceSummary,
)
from regimex.service_contracts import (
    AnalysisHistoryFilter,
    Conflict,
    Forbidden,
    HistoryState,
    Principal,
)

if TYPE_CHECKING:
    from regimex.infrastructure.database import DatabaseRepository
    from regimex.infrastructure.read_sessions import ReadQuery, Row
    from regimex.infrastructure.storage_quotas import StorageQuotaRepository


def search_text(*parts: str) -> str:
    return unicodedata.normalize("NFC", " ".join(parts)).casefold()


def analysis_scope(principal: Principal) -> tuple[str, list[object]]:
    query = (
        "FROM regimex_analyses a JOIN regimex_operations o "
        "ON a.operation_id=o.operation_id JOIN regimex_snapshots s "
        "ON a.snapshot_id=s.snapshot_id WHERE o.owner_id=%s AND s.owner_id=o.owner_id"
    )
    parameters: list[object] = [principal.owner_id]
    if principal.role == "integration":
        query += " AND s.source_id=%s"
        parameters.append(principal.source_namespace)
        if principal.run_scope is not None:
            query += " AND s.run_id=%s"
            parameters.append(principal.run_scope)
    return query, parameters


def analysis_filters(filters: AnalysisHistoryFilter) -> tuple[str, list[object]]:
    clauses = ["true"]
    parameters: list[object] = []
    if filters.state == "active":
        clauses.append("o.state IN ('queued','running','cancel_requested')")
    elif filters.state is not None:
        clauses.append("o.state=%s")
        parameters.append(filters.state)
    if search := filters.q.strip():
        clauses.append(
            "strpos(concat_ws(' ',s.display_name_search,s.identifiers_search,"
            "a.model_version_search,a.analysis_id::text),%s) > 0"
        )
        parameters.append(search_text(search))
    return " AND ".join(clauses), parameters


class HistoryRepository:
    def __init__(self, database: DatabaseRepository) -> None:
        self.database = database

    def workspace(
        self, principal: Principal, limits: WorkspaceLimits, quotas: StorageQuotaRepository
    ) -> WorkspaceSummary:
        """Read all panels at one point in time, before returning the connection."""
        from regimex.infrastructure import read_sessions
        from regimex.infrastructure.deletion_repository import DeletionRepository

        if principal.role == "integration":
            raise Forbidden("The workspace is available to user and administrator accounts.")
        experiments = self._experiment_query(principal, limit=limits.experiments)
        catalog = self.database.model_catalog_query(
            principal, limit=limits.models, offset=0, published_only=True
        )
        storage = quotas.owner_usage_query(principal)
        with self.database.read_connection() as connection:
            deletions = DeletionRepository(self.database).pending_query(
                connection, principal, limit=limits.deletions, offset=0
            )
            experiment_rows, model_rows, usage_rows, deletion_rows = read_sessions.read_snapshot(
                connection, experiments, catalog, storage, deletions
            )
            # Pending plans can require more pages from this same transaction.
            receipts = deletions.decode(deletion_rows)
        models, active = catalog.decode(model_rows)
        return WorkspaceSummary(
            experiments=experiments.decode(experiment_rows),
            models=models,
            active_model_version_id=active,
            storage=storage.decode(usage_rows),
            deletions=receipts,
        )

    def list_experiments(
        self,
        principal: Principal,
        *,
        limit: int = 100,
        offset: int = 0,
        q: str = "",
        state: HistoryState | None = None,
    ) -> tuple[ExperimentSummary, ...]:
        with self.database.read_connection(single_statement=True) as connection:
            return self._experiment_query(
                principal, limit=limit, offset=offset, q=q, state=state
            ).fetch(connection)

    def _experiment_query(
        self,
        principal: Principal,
        *,
        limit: int,
        offset: int = 0,
        q: str = "",
        state: HistoryState | None = None,
    ) -> ReadQuery[tuple[ExperimentSummary, ...]]:
        from regimex.infrastructure.read_sessions import ReadQuery

        self.database._page(limit, offset)
        predicate, filter_parameters = analysis_filters(AnalysisHistoryFilter(q=q, state=state))
        scope = (
            "FROM regimex_snapshots s LEFT JOIN (regimex_analyses a "
            "JOIN regimex_operations o ON a.operation_id=o.operation_id) "
            "ON a.snapshot_id=s.snapshot_id AND o.owner_id=s.owner_id WHERE s.owner_id=%s"
        )
        scope_parameters: list[object] = [principal.owner_id]
        if principal.role == "integration":
            scope += " AND s.source_id=%s"
            scope_parameters.append(principal.source_namespace)
            if principal.run_scope is not None:
                scope += " AND s.run_id=%s"
                scope_parameters.append(principal.run_scope)
        # Rank matches first, but count the whole snapshot before dropping nonmatches.
        # Fetch the full documents only after choosing and paginating the latest runs.
        query = f"""
            WITH candidates AS (
                SELECT s.snapshot_id, a.analysis_id,
                       COALESCE(o.document->>'created_at', s.document->>'created_at')::timestamptz
                           AS created_at,
                       o.state='succeeded' AS successful, ({predicate}) AS matches
                {scope}
            ), latest AS (
                SELECT DISTINCT ON (snapshot_id) snapshot_id, analysis_id, created_at, matches,
                       count(analysis_id) OVER snapshot_group AS analysis_count,
                       count(*) FILTER (WHERE successful) OVER snapshot_group AS successful_count,
                       count(analysis_id) FILTER (WHERE matches) OVER snapshot_group
                           AS matching_count
                FROM candidates
                WINDOW snapshot_group AS (
                    PARTITION BY snapshot_id
                    ORDER BY matches DESC NULLS LAST, created_at DESC, analysis_id DESC
                    ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING
                )
                ORDER BY snapshot_id, matches DESC NULLS LAST, created_at DESC, analysis_id DESC
            ), page AS (
                SELECT * FROM latest WHERE matches
                ORDER BY created_at DESC, analysis_id DESC NULLS LAST, snapshot_id DESC
                LIMIT %s OFFSET %s
            )
            SELECT s.display_name, s.name_revision, p.analysis_count, p.successful_count,
                   p.matching_count, {self.database.summary_columns()}
            FROM page p JOIN regimex_snapshots s ON s.snapshot_id=p.snapshot_id
            LEFT JOIN regimex_analyses a ON a.analysis_id=p.analysis_id
            LEFT JOIN regimex_operations o ON o.operation_id=a.operation_id
            ORDER BY p.created_at DESC, p.analysis_id DESC NULLS LAST, p.snapshot_id DESC
        """
        parameters = [*filter_parameters, *scope_parameters, limit, offset]
        return ReadQuery(query, parameters, self._summaries)

    def _summaries(self, rows: list[Row]) -> tuple[ExperimentSummary, ...]:
        summaries = []
        for row in rows:
            name, revision, count, successful, matching, *summary_row = row
            snapshot, latest = self.database.snapshot_and_latest_analysis(tuple(summary_row))
            summaries.append(
                ExperimentSummary(
                    snapshot_id=snapshot.snapshot_id,
                    source_id=snapshot.source_id,
                    run_id=snapshot.run_id,
                    instrument_ids=snapshot.instrument_ids,
                    step_count=snapshot.step_count,
                    created_at=snapshot.created_at,
                    display_name=cast(str | None, name),
                    name_revision=cast(int, revision),
                    analysis_count=cast(int, count),
                    successful_analysis_count=cast(int, successful),
                    matching_analysis_count=cast(int, matching),
                    latest_analysis=latest,
                )
            )
        return tuple(summaries)

    def rename(
        self, principal: Principal, snapshot_id: UUID, update: ExperimentNameUpdate
    ) -> ExperimentName:
        update = ExperimentNameUpdate.model_validate_json(update.model_dump_json())
        with self.database.connection() as connection:
            snapshot = self.database._snapshot(connection, snapshot_id)
            self.database._authorize_snapshot(principal, snapshot)
            row = connection.execute(
                "UPDATE regimex_snapshots SET display_name=%s,display_name_search=%s,"
                "name_revision=name_revision+(display_name IS DISTINCT FROM %s)::integer "
                "WHERE snapshot_id=%s AND name_revision=%s RETURNING display_name,name_revision",
                (
                    update.display_name,
                    None if update.display_name is None else search_text(update.display_name),
                    update.display_name,
                    snapshot_id,
                    update.expected_revision,
                ),
            ).fetchone()
            if row is None:
                raise Conflict("The experiment name changed. Refresh it before saving again.")
            return ExperimentName(
                snapshot_id=snapshot_id,
                display_name=cast(str | None, row[0]),
                revision=cast(int, row[1]),
            )

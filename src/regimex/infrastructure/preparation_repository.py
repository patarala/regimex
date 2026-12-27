"""Schedule the next stage in the same transaction that publishes the previous result."""

from collections.abc import Iterator, Mapping
from typing import NamedTuple, cast
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb
from pydantic import TypeAdapter, ValidationError

from regimex.admin_contracts import (
    AdminRunRecord,
    GenerationSpec,
    ReferenceGenerationSpec,
    admin_request_hash,
)
from regimex.contracts import Identifier
from regimex.infrastructure import admin_runs
from regimex.infrastructure.admin_repository import AdminRepository, Connection
from regimex.infrastructure.database import _checked_operation, _log_invalid_operation
from regimex.infrastructure.intake_repository import IntakeRequest
from regimex.operations import OPERATION_VERSION, LaunchSource, Operation
from regimex.preparation import (
    STAGES,
    PreparationPage,
    PreparationPlan,
    PreparationRequest,
    PreparationView,
    Stage,
    selection_id,
)
from regimex.service_contracts import CapacityExceeded, Conflict, NotFound, Principal, ServiceError
from regimex.storage import json_bytes

_OUTPUTS = TypeAdapter(dict[Stage, Identifier])
_JOBS = TypeAdapter(dict[Stage, GenerationSpec | ReferenceGenerationSpec])
_PREPARATIONS = """
    SELECT p.preparation_id, p.created_at, p.plan, p.stage, p.outputs, o.document,
           b.benchmark_id, c.benchmark_id IS NOT NULL, p.owner_id,
           o.operation_id, o.owner_id, o.kind, o.state, o.heartbeat_at
    FROM regimex_training_preparations p
    JOIN regimex_operations o USING (operation_id)
    LEFT JOIN regimex_benchmark_bindings b
      ON b.benchmark_id = p.selection_id AND b.owner_id = p.owner_id
    LEFT JOIN regimex_benchmark_choices c ON c.benchmark_id = b.benchmark_id
"""


def _stage_kind(stage: object) -> str:
    return "generation" if stage in ("development", "final") else "reference"


def _stored_plan(raw: object) -> PreparationPlan:
    # Imported plans duplicated the pinned seeds inside the request. Verify the
    # stored copy before exposing the current request shape. Never rewrite a plan.
    if isinstance(raw, dict) and isinstance(raw.get("request"), dict):
        request = raw["request"]
        if "browser_seeds" in request:
            request = request.copy()
            seeds = request.pop("browser_seeds")
            expected = {"development": raw.get("development_seed"), "final": raw.get("final_seed")}
            if seeds != expected or any(type(value) is not int for value in seeds.values()):
                raise Conflict("The saved preparation settings are inconsistent.")
            raw = {**raw, "request": request}
    try:
        return PreparationPlan.model_validate(raw)
    except ValidationError:
        raise Conflict("The saved preparation settings are inconsistent.") from None


def _completed_outputs(
    stage: Stage, outputs: object, *, allow_finished: bool = False
) -> dict[Stage, str]:
    if stage not in STAGES:
        raise Conflict("The preparation has an unknown stage.")
    try:
        saved = _OUTPUTS.validate_python(outputs)
    except ValidationError:
        raise Conflict("The saved preparation outputs are invalid.") from None
    completed = set(STAGES[: STAGES.index(stage)])
    if allow_finished and stage == "test" and stage in saved:
        completed.add("test")
    if saved.keys() != completed:
        raise Conflict("Preparation outputs differ from its completed stages.")
    return saved


def _checked_output(
    spec: object,
    plan: PreparationPlan,
    stage: Stage,
    outputs: dict[Stage, str],
    published: Mapping[str, object] | None = None,
) -> str:
    # Retries generate new target IDs. Compare the pinned settings using the actual target
    # and resolve version defaults exactly as the worker did for older jobs.
    actual: GenerationSpec | ReferenceGenerationSpec
    if isinstance(spec, GenerationSpec):
        key, target = "dataset_id", spec.dataset_id
        actual = spec.model_copy(update={"generator_version": spec.saved_generator_version})
    elif isinstance(spec, ReferenceGenerationSpec):
        key, target = "reference_set_id", spec.reference_set_id
        actual = spec.model_copy(update={"policy": spec.saved_policy})
    else:
        raise Conflict("The saved preparation refers to a different type of job.")
    if actual != plan.next_job(stage, outputs, output_id=target):
        raise Conflict("The saved job settings differ from this preparation.")
    if published is not None and published.get(key) != target:
        raise Conflict("The saved job did not publish its registered preparation output.")
    return target


class _Advance(NamedTuple):
    stage: Stage
    outputs: dict[Stage, str]
    job: GenerationSpec | ReferenceGenerationSpec | None
    selection: str | None


def _pending_stage(connection: Connection, operation_id: UUID) -> tuple[object, ...] | None:
    # A previous output must be the owner's published target for that stage. Fetch the
    # small job requests through the target indexes, leaving dataset manifests on disk.
    return connection.execute(
        """SELECT p.plan,p.stage,p.outputs,p.owner_id,
              (SELECT json_object_agg(prior.stage,r.request)
               FROM (
                   SELECT s.stage,t.operation_id
                   FROM (VALUES ('development'),('final')) s(stage)
                   JOIN regimex_generation_targets t ON t.dataset_id=p.outputs->>s.stage
                   JOIN regimex_datasets d ON d.dataset_id=t.dataset_id AND d.owner_id=p.owner_id
                   UNION ALL
                   SELECT s.stage,t.operation_id
                   FROM (VALUES ('train'),('validation')) s(stage)
                   JOIN regimex_reference_targets t ON t.reference_set_id=p.outputs->>s.stage
                   JOIN regimex_reference_sets f ON f.reference_set_id=t.reference_set_id
                       AND f.owner_id=p.owner_id AND f.partition=s.stage
                       AND f.dataset_id=p.outputs->>'development'
               ) prior JOIN regimex_admin_runs r USING (operation_id)
               JOIN regimex_operations o USING (operation_id)
               WHERE o.owner_id=p.owner_id AND o.state='succeeded')
           FROM regimex_training_preparations p
           WHERE p.operation_id=%s AND NOT (p.stage='test' AND p.outputs ? 'test') FOR UPDATE""",
        (operation_id,),
    ).fetchone()


def _next_stage(row: tuple[object, ...], run: AdminRunRecord) -> _Advance:
    raw_plan, raw_stage, raw_outputs, owner, raw_jobs = row
    if owner != run.operation.owner_id or run.operation.state != "succeeded":
        raise Conflict("Only the owner's completed job can advance its preparation.")
    stage = cast(Stage, raw_stage)
    plan = _stored_plan(raw_plan)
    outputs = _completed_outputs(stage, raw_outputs)
    jobs = _JOBS.validate_json(json_bytes(raw_jobs)) if raw_jobs is not None else {}
    if jobs.keys() != outputs.keys() or any(
        _checked_output(spec, plan, prior, outputs) != outputs[prior]
        for prior, spec in jobs.items()
    ):
        raise Conflict("The preparation does not match the owner's completed jobs.")
    outputs[stage] = _checked_output(run.spec, plan, stage, outputs, run.output)
    if stage == "test":
        selection = selection_id(
            run.operation.owner_id, outputs["development"], outputs["final"], outputs["test"]
        )
        return _Advance(stage, outputs, None, selection)
    stage = STAGES[STAGES.index(stage) + 1]
    return _Advance(stage, outputs, plan.next_job(stage, outputs), None)


class _Preparation(NamedTuple):
    view: PreparationView
    plan: PreparationPlan
    launch_source: LaunchSource | None


class PreparationRepository:
    def __init__(self, admin: AdminRepository) -> None:
        self.admin = admin
        self.database = admin.database

    @staticmethod
    def _decode(row: tuple[object, ...]) -> _Preparation:
        (
            preparation_id,
            created,
            plan,
            stage,
            outputs,
            document,
            benchmark,
            frozen,
            owner,
            *columns,
        ) = row
        operation = _checked_operation((document, *columns))
        if (
            operation.owner_id != owner
            or operation.kind != _stage_kind(stage)
            or operation.resource_id != str(operation.operation_id)
        ):
            raise Conflict("The preparation stage does not belong to its registered operation.")
        saved = _completed_outputs(
            cast(Stage, stage), outputs, allow_finished=operation.state == "succeeded"
        )
        if benchmark is not None and (
            "test" not in saved
            or benchmark
            != selection_id(operation.owner_id, saved["development"], saved["final"], saved["test"])
        ):
            raise Conflict("The preparation selection differs from its completed datasets.")
        stored = _stored_plan(plan)
        view = PreparationView.model_validate(
            {
                "preparation_id": preparation_id,
                "created_at": created,
                "request": stored.request,
                "stage": stage,
                "operation_id": operation.operation_id,
                "state": operation.state,
                "failure": operation.failure.message if operation.failure else None,
                "outputs": saved,
                "benchmark_id": benchmark,
                "selection_closed": frozen,
                "workspace_url": f"/training/new?preparation={preparation_id}",
            }
        )
        return _Preparation(view, stored, operation.launch_source)

    def _find(
        self, connection: Connection, owner: str, preparation_id: UUID, *, lock: bool = False
    ) -> _Preparation | None:
        lock_clause = "FOR UPDATE OF p" if lock else ""
        row = connection.execute(
            f"""
            {_PREPARATIONS}
            WHERE p.owner_id = %s AND p.preparation_id = %s
            {lock_clause}
            """,
            (owner, preparation_id),
        ).fetchone()
        return self._decode(row) if row is not None else None

    def _read(
        self, connection: Connection, owner: str, preparation_id: UUID, *, lock: bool = False
    ) -> _Preparation:
        record = self._find(connection, owner, preparation_id, lock=lock)
        if record is None:
            raise NotFound()
        return record

    def get(self, principal: Principal, preparation_id: UUID) -> PreparationView:
        self.database._admin(principal)
        with self.database.read_connection(single_statement=True) as connection:
            return self._read(connection, principal.owner_id, preparation_id).view

    def list(self, principal: Principal, limit: int, offset: int) -> PreparationPage:
        self.database._admin(principal)
        self.database._page(limit, offset)
        with self.database.read_connection(single_statement=True) as connection:
            rows = connection.execute(
                f"""
                {_PREPARATIONS}
                WHERE p.owner_id = %s
                ORDER BY p.created_at DESC, p.preparation_id DESC
                LIMIT %s OFFSET %s
                """,
                (principal.owner_id, limit, offset),
            ).fetchall()
        return PreparationPage(
            items=tuple(self._decode(row).view for row in rows), limit=limit, offset=offset
        )

    def _enqueue(
        self,
        connection: Connection,
        owner: str,
        spec: GenerationSpec | ReferenceGenerationSpec,
        launch_source: LaunchSource | None,
    ) -> UUID:
        request = IntakeRequest(
            idempotency_key=str(uuid4()), request_sha256=admin_request_hash(spec, None)
        )
        self.admin._validate_spec(connection, owner, spec)
        return self.admin._insert_run(connection, owner, spec, request, launch_source).run_id

    def start(
        self,
        principal: Principal,
        preparation_id: UUID,
        request: PreparationRequest,
        *,
        launch_source: LaunchSource | None,
        max_experiments: int,
        max_pending: int,
    ) -> PreparationView:
        self.database._admin(principal)
        owner = principal.owner_id
        with self.database.connection() as connection:
            self.database._lock(connection, f"owner:{owner}")
            replay = self._find(connection, owner, preparation_id)
            if replay is not None:
                if replay.view.request != request:
                    raise Conflict("This preparation ID already belongs to a different request.")
                return replay.view
            if max(request.development, request.final) > max_experiments:
                raise CapacityExceeded(
                    f"A dataset can contain at most {max_experiments} generated experiments."
                )
            # With the preparation's 25% validation split and two reserved final groups,
            # these are the smallest counts that put both sources in each scored partition.
            if request.population == "exchange_and_drift" and (
                request.development < 8 or request.final < 4
            ):
                raise ServiceError(
                    "invalid_data",
                    "Mixed preparation requires at least 8 development and 4 final experiments.",
                    422,
                )
            self.admin._check_capacity(connection, owner, max_pending)
            plan = PreparationPlan.create(request)
            operation_id = self._enqueue(
                connection, owner, plan.next_job("development", {}), launch_source
            )
            connection.execute(
                "INSERT INTO regimex_training_preparations "
                "(owner_id,preparation_id,plan,stage,operation_id) "
                "VALUES (%s,%s,%s,'development',%s)",
                (owner, preparation_id, Jsonb(plan.model_dump(mode="json")), operation_id),
            )
            return self._read(connection, owner, preparation_id).view

    def advance(self, connection: Connection, run: AdminRunRecord) -> None:
        row = _pending_stage(connection, run.run_id)
        if row is not None:
            self._apply_stage(connection, run.operation, _next_stage(row, run))

    def _apply_stage(self, connection: Connection, completed: Operation, change: _Advance) -> None:
        next_id = completed.operation_id
        if change.job is not None:
            # The new job takes the completed job's quota slot in this transaction.
            next_id = self._enqueue(
                connection, completed.owner_id, change.job, completed.launch_source
            )
        connection.execute(
            "UPDATE regimex_training_preparations SET operation_id=%s,stage=%s,outputs=%s,"
            "selection_id=%s WHERE operation_id=%s",
            (
                next_id,
                change.stage,
                Jsonb(change.outputs),
                change.selection,
                completed.operation_id,
            ),
        )

    def _missed_stages(self, max_pending: int, limit: int) -> Iterator[tuple[str, UUID]]:
        # A worker from the previous release can finish a stage during a rolling update.
        # Page past invalid rows without holding a transaction open during repairs.
        after: tuple[object, ...] = ()
        while True:
            cursor = "AND (p.created_at,p.preparation_id,p.owner_id)>(%s,%s,%s) " if after else ""
            with self.database.connection() as connection:
                missed = connection.execute(
                    "SELECT p.created_at,p.preparation_id,p.owner_id,p.operation_id "
                    "FROM regimex_training_preparations p JOIN regimex_operations o "
                    "USING (operation_id) WHERE NOT (p.outputs ? p.stage) AND o.state='succeeded' "
                    "AND o.document->'version'=%s "
                    "AND (p.stage='test' OR (SELECT count(*) FROM regimex_operations busy "
                    "WHERE busy.owner_id=p.owner_id AND busy.state IN "
                    "('queued','running','cancel_requested')) < %s) "
                    f"{cursor}ORDER BY p.created_at,p.preparation_id,p.owner_id LIMIT %s",
                    (Jsonb(OPERATION_VERSION), max_pending, *after, limit),
                ).fetchall()
            for _, _, owner, operation_id in missed:
                yield cast(str, owner), cast(UUID, operation_id)
            if len(missed) < limit:
                return
            after = missed[-1][:3]

    def recover(self, max_pending: int, *, limit: int = 100) -> int:
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("recovery limit must be 1..1000")
        recovered = 0
        for owner, operation_id in self._missed_stages(max_pending, limit):
            with self.database.connection() as connection:
                self.database._lock(connection, f"owner:{owner}")
                row = _pending_stage(connection, operation_id)
                if row is None:
                    continue
                if row[1] != "test":
                    # Between releases the completed job's quota slot may have been claimed.
                    try:
                        self.admin._check_capacity(connection, owner, max_pending)
                    except CapacityExceeded:
                        continue
                try:
                    run = admin_runs.get(connection, operation_id, owner_id=owner)
                    change = _next_stage(row, run)
                except Conflict, ValidationError:
                    _log_invalid_operation(operation_id)
                    continue
                self._apply_stage(connection, run.operation, change)
                recovered += 1
                if recovered == limit:
                    break
        return recovered

    def retry(
        self, principal: Principal, preparation_id: UUID, failed_operation: UUID, max_pending: int
    ) -> PreparationView:
        self.database._admin(principal)
        owner = principal.owner_id
        with self.database.connection() as connection:
            self.database._lock(connection, f"owner:{owner}")
            record = self._read(connection, owner, preparation_id, lock=True)
            current = record.view
            if current.operation_id != failed_operation:
                return current
            if current.state not in {"failed", "cancelled"}:
                raise Conflict("Only a failed or cancelled preparation stage can be retried.")
            self.admin._check_capacity(connection, owner, max_pending)
            run_id = self._enqueue(
                connection,
                owner,
                record.plan.next_job(current.stage, current.outputs),
                record.launch_source,
            )
            connection.execute(
                "UPDATE regimex_training_preparations SET operation_id=%s WHERE operation_id=%s",
                (run_id, failed_operation),
            )
            return self._read(connection, owner, preparation_id).view

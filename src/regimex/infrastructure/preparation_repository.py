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
from regimex.directions import is_mixed_direction_policy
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
_SELECT = """SELECT p.preparation_id,p.created_at,p.plan,p.stage,p.outputs,o.document,
    b.benchmark_id,c.benchmark_id IS NOT NULL,p.owner_id,
    o.operation_id,o.owner_id,o.kind,o.state,o.heartbeat_at
    FROM regimex_training_preparations p JOIN regimex_operations o USING (operation_id)
    LEFT JOIN regimex_benchmark_bindings b
      ON b.benchmark_id=p.selection_id AND b.owner_id=p.owner_id
    LEFT JOIN regimex_benchmark_choices c ON c.benchmark_id=b.benchmark_id
    WHERE p.owner_id=%s"""


def _stage_kind(stage: object) -> str:
    return "generation" if stage in ("development", "final") else "reference"


def _stored_plan(raw: object) -> PreparationPlan:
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
    # and resolve version defaults exactly as the worker did for older browser jobs.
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
    key: str | None
    selection: str | None


def _pending_stage(connection: Connection, operation_id: UUID) -> tuple[object, ...] | None:
    # A previous output must be the owner's published target for that stage. Fetch the
    # small job requests through the target indexes, leaving dataset manifests on disk.
    return connection.execute(
        """SELECT p.plan,p.stage,p.outputs,p.preparation_id,p.owner_id,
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
    raw_plan, raw_stage, raw_outputs, preparation_id, owner, raw_jobs = row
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
        return _Advance(stage, outputs, None, None, selection)
    stage = STAGES[STAGES.index(stage) + 1]
    key = f"{preparation_id}:{stage}:0" if plan.request.browser_seeds else None
    return _Advance(stage, outputs, plan.next_job(stage, outputs), key, None)


class PreparationRepository:
    def __init__(self, admin: AdminRepository) -> None:
        self.admin = admin
        self.database = admin.database

    @staticmethod
    def _view(row: tuple[object, ...]) -> PreparationView:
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
        return PreparationView.model_validate(
            {
                "preparation_id": preparation_id,
                "created_at": created,
                "request": _stored_plan(plan).request,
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

    def _read(self, connection: Connection, owner: str, preparation_id: UUID) -> PreparationView:
        row = connection.execute(
            _SELECT + " AND p.preparation_id=%s", (owner, preparation_id)
        ).fetchone()
        if row is None:
            raise NotFound()
        return self._view(row)

    def get(self, principal: Principal, preparation_id: UUID) -> PreparationView:
        self.database._admin(principal)
        with self.database.connection() as connection:
            return self._read(connection, principal.owner_id, preparation_id)

    def list(self, principal: Principal, limit: int, offset: int) -> PreparationPage:
        self.database._admin(principal)
        self.database._page(limit, offset)
        with self.database.connection() as connection:
            rows = connection.execute(
                _SELECT + " ORDER BY p.created_at DESC,p.preparation_id DESC LIMIT %s OFFSET %s",
                (principal.owner_id, limit, offset),
            ).fetchall()
            return PreparationPage(
                items=tuple(self._view(row) for row in rows), limit=limit, offset=offset
            )

    def _enqueue(
        self,
        connection: Connection,
        owner: str,
        spec: GenerationSpec | ReferenceGenerationSpec,
        launch_source: LaunchSource | None,
        key: str | None = None,
    ) -> UUID:
        request = IntakeRequest(
            idempotency_key=key or str(uuid4()), request_sha256=admin_request_hash(spec, None)
        )
        self.admin._validate_spec(connection, owner, spec)
        return self.admin._insert_run(connection, owner, spec, request, launch_source).run_id

    def _browser_job(
        self,
        connection: Connection,
        owner: str,
        preparation_id: UUID,
        stage: Stage,
        plan: PreparationPlan,
    ) -> tuple[AdminRunRecord | None, PreparationPlan]:
        # Previous browser versions submitted stages independently with these receipt keys.
        row = connection.execute(
            "SELECT operation_id FROM regimex_operations WHERE owner_id=%s AND kind=%s "
            "AND idempotency_key ~ %s ORDER BY split_part(idempotency_key, ':', 3)::bigint DESC, "
            "operation_id DESC LIMIT 1 FOR UPDATE",
            (owner, _stage_kind(stage), f"^{preparation_id}:{stage}:[0-9]{{1,10}}$"),
        ).fetchone()
        if row is None:
            return None, plan
        run = self.admin._run(connection, cast(UUID, row[0]))
        if stage == "development" and isinstance(run.spec, GenerationSpec):
            plan = plan.model_copy(update={"generator_version": run.spec.saved_generator_version})
        elif stage == "train" and isinstance(run.spec, ReferenceGenerationSpec):
            policy = run.spec.saved_policy
            # Later reference stages must use the policy under which training labels were made.
            if is_mixed_direction_policy(policy) == is_mixed_direction_policy(plan.policy):
                plan = plan.model_copy(update={"policy": policy})
        return run, plan

    def _begin(
        self,
        connection: Connection,
        owner: str,
        preparation_id: UUID,
        plan: PreparationPlan,
        launch_source: LaunchSource | None,
        max_pending: int,
    ) -> None:
        outputs: dict[Stage, str] = {}
        for stage in STAGES:
            previous = None
            key = None
            if plan.request.browser_seeds is not None:
                previous, plan = self._browser_job(connection, owner, preparation_id, stage, plan)
                key = f"{preparation_id}:{stage}:0"
            if previous is None:
                self.admin._check_capacity(connection, owner, max_pending)
                spec = plan.next_job(stage, outputs)
                run_id = self._enqueue(connection, owner, spec, launch_source, key)
                break
            target = _checked_output(previous.spec, plan, stage, outputs, previous.output)
            run_id = previous.run_id
            if previous.operation.state != "succeeded":
                break
            outputs[stage] = target
        selection = (
            selection_id(owner, outputs["development"], outputs["final"], outputs["test"])
            if "test" in outputs
            else None
        )
        connection.execute(
            "INSERT INTO regimex_training_preparations "
            "(owner_id,preparation_id,plan,stage,operation_id,outputs,selection_id) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s)",
            (
                owner,
                preparation_id,
                Jsonb(plan.model_dump(mode="json")),
                stage,
                run_id,
                Jsonb(outputs),
                selection,
            ),
        )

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
            previous = connection.execute(
                _SELECT + " AND p.preparation_id=%s", (owner, preparation_id)
            ).fetchone()
            if previous is not None:
                replay = self._view(previous)
                if replay.request != request:
                    raise Conflict("This preparation ID already belongs to a different request.")
                return replay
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
            self._begin(
                connection,
                owner,
                preparation_id,
                PreparationPlan.create(request),
                launch_source,
                max_pending,
            )
            return self._read(connection, owner, preparation_id)

    def advance(self, connection: Connection, run: AdminRunRecord) -> None:
        row = _pending_stage(connection, run.run_id)
        if row is not None:
            self._apply_stage(connection, run.operation, _next_stage(row, run))

    def _apply_stage(self, connection: Connection, completed: Operation, change: _Advance) -> None:
        next_id = completed.operation_id
        if change.job is not None:
            # The new job takes the completed job's quota slot in this transaction.
            next_id = self._enqueue(
                connection, completed.owner_id, change.job, completed.launch_source, change.key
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
                    run = self.admin._run(connection, operation_id)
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
            row = connection.execute(
                _SELECT + " AND p.preparation_id=%s FOR UPDATE OF p", (owner, preparation_id)
            ).fetchone()
            if row is None:
                raise NotFound()
            current = self._view(row)
            if current.operation_id != failed_operation:
                return current
            if current.state not in {"failed", "cancelled"}:
                raise Conflict("Only a failed or cancelled preparation stage can be retried.")
            self.admin._check_capacity(connection, owner, max_pending)
            plan = _stored_plan(row[2])
            previous = _checked_operation((row[5], *row[9:]))
            key = None
            if plan.request.browser_seeds:
                attempt = int(previous.idempotency_key.rsplit(":", 1)[1]) + 1
                key = f"{preparation_id}:{current.stage}:{attempt}"
            run_id = self._enqueue(
                connection,
                owner,
                plan.next_job(current.stage, current.outputs),
                previous.launch_source,
                key,
            )
            connection.execute(
                "UPDATE regimex_training_preparations SET operation_id=%s WHERE operation_id=%s",
                (run_id, failed_operation),
            )
            return self._read(connection, owner, preparation_id)

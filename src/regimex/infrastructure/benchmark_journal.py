"""Append-only benchmark changes and a digest-bound checkpoint for ordinary reads."""

import hashlib
from collections.abc import Callable
from typing import Annotated, Literal

import psycopg
from psycopg.types.json import Jsonb
from pydantic import AwareDatetime, Field

from regimex.benchmark_contracts import RegistryState
from regimex.benchmarks import (
    SHA256,
    BenchmarkRegistry,
    BenchmarkReservation,
    ChoiceFreeze,
    DatasetHistory,
    HistoryAttestation,
    Record,
    RegistryRevision,
    _preserves_history,
)
from regimex.contracts import Identifier
from regimex.service_contracts import Conflict
from regimex.storage import content_hash, json_bytes

Connection = psycopg.Connection[tuple[object, ...]]
_CHECKPOINT_INTERVAL = 32


class ReservationEvents(Record):
    benchmark_id: Identifier
    selection_started_at: AwareDatetime | None = None
    freeze: ChoiceFreeze | None = None
    opened_at: AwareDatetime | None = None


class RegistryChange(Record):
    version: Literal["benchmark-registry-change/1.0"] = "benchmark-registry-change/1.0"
    revision: Annotated[int, Field(ge=0)]
    previous_sha256: SHA256 | None
    registry_sha256: SHA256
    added_history: tuple[DatasetHistory, ...]
    attestation: HistoryAttestation | Literal["unchanged"] | None
    reservations: tuple[BenchmarkReservation, ...]
    events: tuple[ReservationEvents, ...]

    @classmethod
    def from_registry(cls, prior: RegistryState, registry: BenchmarkRegistry) -> RegistryChange:
        old = prior.registry
        events = []
        for before, after in zip(old.benchmarks, registry.benchmarks, strict=False):
            if before != after:
                events.append(
                    ReservationEvents(
                        benchmark_id=after.benchmark_id,
                        selection_started_at=after.selection_started_at
                        if before.selection_started_at is None
                        else None,
                        freeze=after.freeze if before.freeze is None else None,
                        opened_at=after.opened_at if before.opened_at is None else None,
                    )
                )
        return cls(
            revision=prior.revision + 1,
            previous_sha256=prior.sha256,
            registry_sha256=content_hash(registry.model_dump(mode="json")),
            added_history=registry.history[len(old.history) :],
            attestation=registry.history_attestation
            if old.history_attestation != registry.history_attestation
            else "unchanged",
            reservations=registry.benchmarks[len(old.benchmarks) :],
            events=tuple(events),
        )

    def apply(self, prior: BenchmarkRegistry) -> BenchmarkRegistry:
        pending = {item.benchmark_id: item for item in self.events}
        if len(pending) != len(self.events):
            raise ValueError("duplicate benchmark events")
        reservations = []
        for reservation in prior.benchmarks:
            event = pending.pop(reservation.benchmark_id, None)
            if event is not None:
                updates = {
                    name: value
                    for name in ("selection_started_at", "freeze", "opened_at")
                    if (value := getattr(event, name)) is not None
                }
                if not updates or any(getattr(reservation, name) is not None for name in updates):
                    raise ValueError("benchmark event is empty or already recorded")
                reservation = reservation.model_copy(update=updates)
            reservations.append(reservation)
        if pending:
            raise ValueError("event refers to an unknown reservation")
        registry = BenchmarkRegistry(
            history=prior.history + self.added_history,
            history_attestation=prior.history_attestation
            if self.attestation == "unchanged"
            else self.attestation,
            benchmarks=(*reservations, *self.reservations),
        )
        if content_hash(registry.model_dump(mode="json")) != self.registry_sha256:
            raise ValueError("benchmark change produces an unexpected registry")
        return registry


def _revision(row: tuple[object, ...]) -> RegistryRevision | RegistryChange:
    number, checksum, previous, document = row
    if not isinstance(document, dict):
        raise Conflict("The immutable benchmark revision chain failed integrity checks.")
    encoded = json_bytes(document)
    if hashlib.sha256(encoded).hexdigest() != checksum:
        raise Conflict("The immutable benchmark revision chain failed integrity checks.")
    try:
        version = document.get("version")
        if version == "benchmark-registry-revision/1.0":
            revision: RegistryRevision | RegistryChange = RegistryRevision.model_validate_json(
                encoded
            )
        elif version == "benchmark-registry-change/1.0":
            revision = RegistryChange.model_validate_json(encoded)
        else:
            raise ValueError("unknown benchmark journal version")
    except ValueError as exc:
        raise Conflict("The immutable benchmark revision failed integrity checks.") from exc
    if revision.revision != number or revision.previous_sha256 != previous:
        raise Conflict("The immutable benchmark revision chain failed integrity checks.")
    return revision


def _checkpoint(connection: Connection) -> RegistryState:
    row = connection.execute(
        "SELECT r.revision,r.sha256,r.previous_sha256,r.document,c.registry "
        "FROM regimex_benchmark_checkpoint c JOIN regimex_benchmark_revisions r "
        "ON r.revision=c.revision"
    ).fetchone()
    if row is None:
        return RegistryState(revision=-1, sha256=None, registry=BenchmarkRegistry())
    revision = _revision(row[:4])
    saved = json_bytes(row[4])
    if isinstance(revision, RegistryRevision):
        # A full revision already validated this registry. Compare canonical bytes
        # so digest-bound number types cannot change in the checkpoint copy.
        if saved != json_bytes(revision.registry.model_dump(mode="json")):
            raise Conflict("The benchmark checkpoint failed integrity checks.")
        registry = revision.registry
    else:
        if hashlib.sha256(saved).hexdigest() != revision.registry_sha256:
            raise Conflict("The benchmark checkpoint failed integrity checks.")
        registry = BenchmarkRegistry.model_validate_json(saved)
    return RegistryState(
        revision=revision.revision,
        sha256=str(row[1]),
        registry=registry,
    )


def save_checkpoint(connection: Connection, state: RegistryState) -> None:
    if state.revision >= 0:
        connection.execute(
            "INSERT INTO regimex_benchmark_checkpoint (singleton,revision,registry) "
            "VALUES (true,%s,%s) ON CONFLICT (singleton) DO UPDATE SET "
            "revision=excluded.revision,registry=excluded.registry",
            (state.revision, Jsonb(state.registry.model_dump(mode="json"))),
        )


def load_registry(connection: Connection) -> RegistryState:
    return _replay(connection, _checkpoint(connection), batch_size=_CHECKPOINT_INTERVAL)


def audit_registry(
    connection: Connection,
    *,
    verify_checkpoint: bool = True,
    progress: Callable[[], None] | None = None,
) -> RegistryState:
    if verify_checkpoint:
        _checkpoint(connection)
    genesis = RegistryState(revision=-1, sha256=None, registry=BenchmarkRegistry())
    return _replay(connection, genesis, batch_size=1, progress=progress)


def _replay(
    connection: Connection,
    state: RegistryState,
    *,
    batch_size: int,
    progress: Callable[[], None] | None = None,
) -> RegistryState:
    # Stream old full snapshots during audit and migration; only the current
    # state and a bounded cursor batch need to fit in memory.
    with connection.cursor(name="regimex_benchmark_replay") as cursor:
        cursor.itersize = batch_size
        cursor.execute(
            "SELECT revision,sha256,previous_sha256,document FROM regimex_benchmark_revisions "
            "WHERE revision>%s ORDER BY revision",
            (state.revision,),
        )
        for row in cursor:
            if progress is not None:
                progress()
            revision = _revision(row)
            if revision.revision != state.revision + 1 or revision.previous_sha256 != state.sha256:
                raise Conflict("The immutable benchmark revision chain failed integrity checks.")
            try:
                if isinstance(revision, RegistryRevision):
                    registry = revision.registry
                    _preserves_history(state.registry, registry)
                else:
                    registry = revision.apply(state.registry)
            except ValueError as exc:
                raise Conflict(
                    "The benchmark revision failed historical integrity checks."
                ) from exc
            state = RegistryState(revision=revision.revision, sha256=str(row[1]), registry=registry)
    return state


def append_registry(
    connection: Connection, state: RegistryState, registry: BenchmarkRegistry
) -> RegistryState:
    registry = BenchmarkRegistry.model_validate_json(registry.model_dump_json())
    _preserves_history(state.registry, registry)
    if registry == state.registry:
        return state
    revision = RegistryChange.from_registry(state, registry)
    document = revision.model_dump(mode="json")
    checksum = content_hash(document)
    connection.execute(
        "INSERT INTO regimex_benchmark_revisions (revision,sha256,previous_sha256,document) "
        "VALUES (%s,%s,%s,%s)",
        (revision.revision, checksum, state.sha256, Jsonb(document)),
    )
    updated = RegistryState(revision=revision.revision, sha256=checksum, registry=registry)
    if updated.revision % _CHECKPOINT_INTERVAL == 0:
        save_checkpoint(connection, updated)
    return updated

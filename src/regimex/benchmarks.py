"""Final-benchmark reservations and attested observation exposure history.

Inventory and blindness statements are attestations, not proof of unseen data.
The application persists validated revisions transactionally in PostgreSQL.
"""

import hashlib
from datetime import datetime
from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, ConfigDict, Field, model_validator

from regimex.contracts import Identifier, Seed, StrictModel
from regimex.storage import json_bytes

SHA256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Partition = Literal["train", "validation", "test", "external", "development", "final-review"]


class Record(StrictModel):
    # Revalidate records at persistence boundaries, including model_copy updates.
    model_config = ConfigDict(revalidate_instances="always")


class BenchmarkMember(Record):
    source_namespace: Identifier
    experiment_id: Identifier
    group_id: Identifier
    seed: Seed | None = None
    # Omit absent scope to retain the digests of historical attestations.
    seed_namespace: Identifier | None = Field(default=None, exclude_if=lambda value: value is None)
    observation_hashes: Annotated[tuple[SHA256, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def scoped_seed(self) -> Self:
        if self.seed_namespace is not None and self.seed is None:
            raise ValueError("a seed namespace requires a seed")
        return self


def _member_keys(member: BenchmarkMember) -> set[tuple[str, ...]]:
    """Index every independence constraint without pairwise historical scans."""
    keys = {
        ("experiment", member.source_namespace, member.experiment_id),
        ("group", member.group_id),
        *(("observation", value) for value in member.observation_hashes),
    }
    if member.seed is not None:
        key = ("seed", str(member.seed))
        keys.add((*key, member.seed_namespace) if member.seed_namespace is not None else key)
    return keys


def exposure_keys_overlap(left: set[tuple[str, ...]], right: set[tuple[str, ...]]) -> bool:
    if not left.isdisjoint(right):
        return True
    if len(left) > len(right):
        left, right = right, left
    # An unscoped seed in an older attestation matches every generator with
    # that seed. Only such a key on the small side can require a scan of the large side.
    has_unscoped_seed = False
    for key in left:
        if len(key) == 2 and key[0] == "seed":
            has_unscoped_seed = True
        elif len(key) == 3 and key[0] == "seed" and key[:2] in right:
            return True
    return has_unscoped_seed and any(
        len(key) == 3 and key[0] == "seed" and key[:2] in left for key in right
    )


class PartitionMembership(Record):
    partition: Partition
    member: BenchmarkMember


class DatasetHistory(Record):
    dataset_id: Identifier
    dataset_sha256: SHA256
    recorded_at: AwareDatetime
    memberships: Annotated[tuple[PartitionMembership, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def isolated_partitions(self) -> Self:
        experiments = {
            (row.member.source_namespace, row.member.experiment_id) for row in self.memberships
        }
        if len(experiments) != len(self.memberships):
            raise ValueError("dataset contains duplicate experiment membership")
        first = self.memberships[0].partition
        if all(row.partition == first for row in self.memberships):
            return self
        partitions: dict[Partition, set[tuple[str, ...]]] = {}
        for item in self.memberships:
            partitions.setdefault(item.partition, set()).update(_member_keys(item.member))
        previous: set[tuple[str, ...]] = set()
        for keys in partitions.values():
            if exposure_keys_overlap(keys, previous):
                raise ValueError("dataset history has overlapping partitions")
            previous.update(keys)
        return self


class HistoryAttestation(Record):
    """A named assertion of inventory completeness, scoped to source namespaces."""

    source_namespaces: Annotated[tuple[Identifier, ...], Field(min_length=1)]
    attested_by: Identifier
    statement: Annotated[str, Field(min_length=1, max_length=4096)]
    at: AwareDatetime
    history_sha256: SHA256

    @model_validator(mode="after")
    def meaningful_attestation(self) -> Self:
        if not self.statement.strip() or not self.attested_by.strip():
            raise ValueError("An inventory attestation requires a named author and statement")
        if len(set(self.source_namespaces)) != len(self.source_namespaces):
            raise ValueError("history attestation contains duplicate namespaces")
        return self


class DirectionSemantics(Record):
    """Identity of compatible classes, interval bounds, availability and decoder.

    The profile digest binds the actual interval/availability configuration;
    annotation algorithm and reviewer identity belong to reference provenance.
    """

    version: Literal["direction-semantics/1.0"] = "direction-semantics/1.0"
    profile_sha256: SHA256
    decoder_version: Identifier
    classes: tuple[Literal["sideways"], Literal["growth"], Literal["decline"]] = (
        "sideways",
        "growth",
        "decline",
    )
    interval_bounds: Literal["[start,stop)"] = "[start,stop)"
    availability: tuple[Literal["observed"], Literal["no_trades"], Literal["insufficient_data"]] = (
        "observed",
        "no_trades",
        "insufficient_data",
    )


def check_reference_review(
    kind: Literal["automatic", "human"],
    reviewer: str | None,
    *,
    blind_review: bool,
    independent: bool,
) -> None:
    if kind == "automatic" and (reviewer is not None or blind_review or independent):
        raise ValueError("automatic references cannot claim independent human review")
    if kind == "human" and (reviewer is None or not reviewer.strip()):
        raise ValueError("human references require a reviewer")
    if independent and not blind_review:
        raise ValueError("independent human references require blind-review attestation")


class ReferenceProvenance(Record):
    reference_set_sha256: SHA256
    kind: Literal["automatic", "human"]
    policy: Identifier
    semantics: DirectionSemantics
    reviewer: Identifier | None = None
    blind_review: bool = False
    independent: bool = False

    @model_validator(mode="after")
    def honest_independence(self) -> Self:
        check_reference_review(
            self.kind, self.reviewer, blind_review=self.blind_review, independent=self.independent
        )
        return self


class ChoiceFreeze(Record):
    at: AwareDatetime
    choices_sha256: SHA256
    model_artifact_sha256: SHA256
    training_dataset_hashes: Annotated[tuple[SHA256, ...], Field(min_length=1)]
    training_reference: ReferenceProvenance
    history_count: Annotated[int, Field(ge=0)]
    history_sha256: SHA256
    inventory_attestation: HistoryAttestation

    @model_validator(mode="after")
    def distinct_training_datasets(self) -> Self:
        if len(set(self.training_dataset_hashes)) != len(self.training_dataset_hashes):
            raise ValueError("A freeze cannot count one training dataset multiple times")
        return self


class BenchmarkReservation(Record):
    benchmark_id: Identifier
    reserved_at: AwareDatetime
    members: Annotated[tuple[BenchmarkMember, ...], Field(min_length=1)]
    reference: ReferenceProvenance
    history_count: Annotated[int, Field(ge=0)]
    history_sha256: SHA256
    inventory_attestation: HistoryAttestation
    selection_started_at: AwareDatetime | None = None
    freeze: ChoiceFreeze | None = None
    opened_at: AwareDatetime | None = None

    @model_validator(mode="after")
    def ordered_events(self) -> Self:
        namespaces = set(self.inventory_attestation.source_namespaces)
        if (
            self.inventory_attestation.history_sha256 != self.history_sha256
            or self.inventory_attestation.at > self.reserved_at
            or any(member.source_namespace not in namespaces for member in self.members)
        ):
            raise ValueError("reservation requires a prior complete-history attestation")
        identities: set[tuple[str, ...]] = set()
        seen_seeds: set[int] = set()
        for member in self.members:
            keys = _member_keys(member)
            repeated_seed = member.seed is not None and (
                ("seed", str(member.seed)) in identities
                or (member.seed_namespace is None and member.seed in seen_seeds)
            )
            if repeated_seed or not keys.isdisjoint(identities):
                raise ValueError(
                    "benchmark contains duplicate experiments or observations, groups or seeds"
                )
            identities.update(keys)
            if member.seed is not None:
                seen_seeds.add(member.seed)
        if self.selection_started_at is not None and self.selection_started_at <= self.reserved_at:
            raise ValueError("selection must start after benchmark reservation")
        if self.freeze is not None:
            if self.selection_started_at is None or self.freeze.at <= self.selection_started_at:
                raise ValueError("choices must freeze after selection starts")
            if self.freeze.training_reference.semantics != self.reference.semantics:
                raise ValueError("training labels and final references have incompatible semantics")
            if (
                self.freeze.history_count < self.history_count
                or self.freeze.inventory_attestation.history_sha256 != self.freeze.history_sha256
                or self.freeze.inventory_attestation.at > self.freeze.at
                or not namespaces.issubset(self.freeze.inventory_attestation.source_namespaces)
            ):
                raise ValueError("freeze requires a prior complete-history attestation")
        if self.opened_at is not None and (self.freeze is None or self.opened_at <= self.freeze.at):
            raise ValueError("benchmark may open only after choices freeze")
        return self


def _history_hashes(history: tuple[DatasetHistory, ...], counts: set[int]) -> dict[int, str]:
    # Every historical digest uses the canonical JSON array, including its final newline.
    # Retain prefix digests only where a reservation or attestation refers to them.
    if not counts:
        return {}
    state = hashlib.sha256(b"[")
    hashes = {}
    for count in range(max(counts) + 1):
        if count:
            if count > 1:
                state.update(b",")
            state.update(json_bytes(history[count - 1].model_dump(mode="json")).rstrip(b"\n"))
        if count in counts:
            prefix = state.copy()
            prefix.update(b"]\n")
            hashes[count] = prefix.hexdigest()
    return hashes


def history_hash(history: tuple[DatasetHistory, ...]) -> str:
    return _history_hashes(history, {len(history)})[len(history)]


class BenchmarkRegistry(Record):
    version: Literal["benchmark-registry/1.0"] = "benchmark-registry/1.0"
    history: tuple[DatasetHistory, ...] = ()
    history_attestation: HistoryAttestation | None = None
    benchmarks: tuple[BenchmarkReservation, ...] = ()

    @model_validator(mode="after")
    def independent_reservations(self) -> Self:
        recorded = {item.dataset_sha256: i for i, item in enumerate(self.history, 1)}
        if len(recorded) != len(self.history):
            raise ValueError("dataset history is already registered")
        if len({item.benchmark_id for item in self.benchmarks}) != len(self.benchmarks):
            raise ValueError("benchmark identifier is already reserved")
        bindings = [
            (event.history_count, event.history_sha256, event.inventory_attestation)
            for reservation in self.benchmarks
            for event in (reservation, reservation.freeze)
            if event is not None
        ]
        if self.history_attestation is not None:
            bindings.append(
                (
                    len(self.history),
                    self.history_attestation.history_sha256,
                    self.history_attestation,
                )
            )
        if not bindings:
            return self
        counts = {count for count, _, _ in bindings}
        if max(counts) > len(self.history):
            raise ValueError("reservation or freeze history identity disagrees with the registry")
        hashes = _history_hashes(self.history, counts)
        first_namespace: dict[str, int] = {}
        latest: list[datetime] = []
        for i, item in enumerate(self.history, 1):
            latest.append(max(latest[-1], item.recorded_at) if latest else item.recorded_at)
            for row in item.memberships:
                first_namespace.setdefault(row.member.source_namespace, i)
        for count, expected, attestation in bindings:
            if expected != hashes[count] or expected != attestation.history_sha256:
                raise ValueError(
                    "attestation or freeze history identity disagrees with the registry"
                )
            namespaces = set(attestation.source_namespaces)
            if any(
                start <= count and name not in namespaces for name, start in first_namespace.items()
            ):
                raise ValueError("history attestation does not cover the complete recorded history")
            if count and latest[count - 1] > attestation.at:
                raise ValueError("history must be recorded before its completeness attestation")
        if not self.benchmarks:
            return self
        prior_keys = {
            identity
            for item in self.history
            for row in item.memberships
            for identity in _member_keys(row.member)
        }
        for reservation in self.benchmarks:
            reservation_keys = {
                key for member in reservation.members for key in _member_keys(member)
            }
            if exposure_keys_overlap(reservation_keys, prior_keys):
                raise ValueError("benchmark overlaps a prior partition, seed group, or observation")
            prior_keys.update(reservation_keys)
            if reservation.freeze is not None:
                freeze = reservation.freeze
                if any(
                    recorded.get(key, len(self.history) + 1) > freeze.history_count
                    for key in freeze.training_dataset_hashes
                ):
                    raise ValueError("choice freeze references an unregistered training dataset")
        return self


def _replace(registry: BenchmarkRegistry, **updates: object) -> BenchmarkRegistry:
    return BenchmarkRegistry.model_validate(
        {**registry.model_dump(exclude=set(updates)), **updates}
    )


def register_history(registry: BenchmarkRegistry, history: DatasetHistory) -> BenchmarkRegistry:
    """Register a complete dataset; overlapping historical datasets remain recorded."""
    return _replace(registry, history=(*registry.history, history), history_attestation=None)


def attest_history(
    registry: BenchmarkRegistry,
    *,
    source_namespaces: tuple[str, ...],
    attested_by: str,
    statement: str,
    at: AwareDatetime,
) -> BenchmarkRegistry:
    return _replace(
        registry,
        history_attestation=HistoryAttestation(
            source_namespaces=source_namespaces,
            attested_by=attested_by,
            statement=statement,
            at=at,
            history_sha256=history_hash(registry.history),
        ),
    )


def _require_attestation(
    registry: BenchmarkRegistry, reservation: BenchmarkReservation | None = None
) -> HistoryAttestation:
    attestation = registry.history_attestation
    if attestation is None:
        raise ValueError("complete historical inventory must be explicitly attested")
    if reservation is not None:
        required = set(reservation.inventory_attestation.source_namespaces)
        if reservation.freeze is not None:
            required.update(reservation.freeze.inventory_attestation.source_namespaces)
        if not required.issubset(attestation.source_namespaces):
            raise ValueError("Current inventory must retain the reserved and frozen source scope")
    return attestation


def reserve_benchmark(
    registry: BenchmarkRegistry,
    *,
    benchmark_id: str,
    members: tuple[BenchmarkMember, ...],
    reference: ReferenceProvenance,
    at: AwareDatetime,
) -> BenchmarkRegistry:
    """Reserve metadata before selection, without loading observations or references."""
    attestation = _require_attestation(registry)
    namespaces = set(attestation.source_namespaces)
    if at < attestation.at or any(member.source_namespace not in namespaces for member in members):
        raise ValueError("reservation requires a prior attestation covering its source namespaces")
    reservation = BenchmarkReservation(
        benchmark_id=benchmark_id,
        reserved_at=at,
        members=members,
        reference=reference,
        history_count=len(registry.history),
        history_sha256=attestation.history_sha256,
        inventory_attestation=attestation,
    )
    return _replace(registry, benchmarks=(*registry.benchmarks, reservation))


def _update_reservation(
    registry: BenchmarkRegistry, benchmark_id: str, **updates: object
) -> BenchmarkRegistry:
    if benchmark_id not in {item.benchmark_id for item in registry.benchmarks}:
        raise ValueError("unknown benchmark reservation")
    reservations = tuple(
        BenchmarkReservation.model_validate({**item.model_dump(), **updates})
        if item.benchmark_id == benchmark_id
        else item
        for item in registry.benchmarks
    )
    return _replace(registry, benchmarks=reservations)


def _reservation(registry: BenchmarkRegistry, benchmark_id: str) -> BenchmarkReservation:
    for item in registry.benchmarks:
        if item.benchmark_id == benchmark_id:
            return item
    raise ValueError("unknown benchmark reservation")


def record_selection_started(
    registry: BenchmarkRegistry, benchmark_id: str, *, at: AwareDatetime
) -> BenchmarkRegistry:
    """Record the boundary before callers perform any new model selection."""
    reservation = _reservation(registry, benchmark_id)
    attestation = _require_attestation(registry, reservation)
    if at < attestation.at:
        raise ValueError("selection start requires a prior complete-history attestation")
    if reservation.selection_started_at is not None:
        raise ValueError("selection start is already recorded")
    return _update_reservation(registry, benchmark_id, selection_started_at=at)


def freeze_choices(
    registry: BenchmarkRegistry,
    benchmark_id: str,
    *,
    at: AwareDatetime,
    choices_sha256: str,
    model_artifact_sha256: str,
    training_dataset_hashes: tuple[str, ...],
    training_reference: ReferenceProvenance,
) -> BenchmarkRegistry:
    reservation = _reservation(registry, benchmark_id)
    attestation = _require_attestation(registry, reservation)
    if at < attestation.at or reservation.freeze is not None:
        raise ValueError("freeze requires a current attestation and previously unfrozen choices")
    freeze = ChoiceFreeze(
        at=at,
        choices_sha256=choices_sha256,
        model_artifact_sha256=model_artifact_sha256,
        training_dataset_hashes=training_dataset_hashes,
        training_reference=training_reference,
        history_count=len(registry.history),
        history_sha256=attestation.history_sha256,
        inventory_attestation=attestation,
    )
    return _update_reservation(registry, benchmark_id, freeze=freeze)


def open_benchmark(
    registry: BenchmarkRegistry, benchmark_id: str, *, at: AwareDatetime
) -> BenchmarkRegistry:
    """Record explicit exposure before the caller reads final references or scores.

    This function returns no reference data. The application authorizes access
    and commits the exposure before the evaluator reads any final references.
    """
    reservation = _reservation(registry, benchmark_id)
    attestation = _require_attestation(registry, reservation)
    if at < attestation.at or reservation.opened_at is not None:
        raise ValueError(
            "opening requires a current attestation and a previously unopened benchmark"
        )
    return _update_reservation(registry, benchmark_id, opened_at=at)


class RegistryRevision(Record):
    version: Literal["benchmark-registry-revision/1.0"] = "benchmark-registry-revision/1.0"
    revision: Annotated[int, Field(ge=0)]
    previous_sha256: SHA256 | None
    registry: BenchmarkRegistry


def _preserves_history(previous: BenchmarkRegistry, current: BenchmarkRegistry) -> None:
    if current.history[: len(previous.history)] != previous.history or len(
        current.benchmarks
    ) < len(previous.benchmarks):
        raise ValueError("registry revisions cannot remove or rewrite recorded history")
    for old, new in zip(previous.benchmarks, current.benchmarks, strict=False):
        if old == new:
            continue
        immutable = old.model_dump(exclude={"selection_started_at", "freeze", "opened_at"})
        if immutable != new.model_dump(exclude={"selection_started_at", "freeze", "opened_at"}):
            raise ValueError("registry revisions cannot rewrite benchmark reservations")
        for field in ("selection_started_at", "freeze", "opened_at"):
            value = getattr(old, field)
            if value is not None and value != getattr(new, field):
                raise ValueError(
                    "registry revisions cannot rewrite selection, freeze, or open events"
                )

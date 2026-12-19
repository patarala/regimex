"""Attested benchmark lifecycle without reading final annotation payloads.

The service gate cannot establish that an operator has not inspected raw data or
files outside it. Inventory and review independence remain scoped attestations.
"""

import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

from psycopg.types.json import Jsonb

from regimex.admin_contracts import DatasetRecord, EvaluationSpec, ReferenceSetRecord, TrainingSpec
from regimex.application.service import read_bundle_manifest
from regimex.benchmark_contracts import (
    BenchmarkBinding,
    BenchmarkView,
    FinalEvaluationGrant,
    FrozenChoice,
    RegistryState,
    TrainingInventorySummary,
    TrainingPreparation,
    benchmark_member,
    dataset_identity_keys,
    matches_recorded_member,
    require_selection_dataset,
)
from regimex.benchmarks import (
    BenchmarkRegistry,
    DatasetHistory,
    DirectionSemantics,
    PartitionMembership,
    ReferenceProvenance,
    _member_keys,
    attest_history,
    freeze_choices,
    open_benchmark,
    record_selection_started,
    register_history,
    reserve_benchmark,
)
from regimex.data_catalog import (
    content_hash,
    training_profile_id,
    validate_reference_membership,
)
from regimex.directions import DEFAULT_ANALYSIS_PROFILE, TrainingProfileId
from regimex.infrastructure.admin_repository import AdminRepository
from regimex.infrastructure.benchmark_repository import BenchmarkRepository, Connection, Transition
from regimex.infrastructure.database import DatabaseRepository
from regimex.infrastructure.object_store import ObjectIntegrityError, ObjectStore
from regimex.model_bundles import ModelBundle
from regimex.preparation import selection_id
from regimex.service_contracts import Conflict, Forbidden, NotFound, Principal, ServiceError


def _reference(record: ReferenceSetRecord) -> ReferenceProvenance:
    metadata = record.references
    return ReferenceProvenance(
        reference_set_sha256=metadata.content_sha256,
        kind=metadata.kind,
        policy=metadata.policy,
        semantics=metadata.semantics,
        reviewer=metadata.reviewer,
        blind_review=metadata.blind_review,
        independent=metadata.independent,
    )


def _event_time(registry: BenchmarkRegistry) -> datetime:
    known = [item.recorded_at for item in registry.history]
    if registry.history_attestation is not None:
        known.append(registry.history_attestation.at)
    for item in registry.benchmarks:
        known.append(item.reserved_at)
        if item.selection_started_at is not None:
            known.append(item.selection_started_at)
        if item.freeze is not None:
            known.append(item.freeze.at)
        if item.opened_at is not None:
            known.append(item.opened_at)
    return max(
        datetime.now(UTC),
        max(known, default=datetime.min.replace(tzinfo=UTC)) + timedelta(microseconds=1),
    )


class BenchmarkService:
    def __init__(
        self,
        repository: DatabaseRepository,
        admin_repository: AdminRepository,
        store: ObjectStore,
        work_root: Path,
    ) -> None:
        self.database = repository
        self.admin_repository = admin_repository
        self.repository = BenchmarkRepository(repository)
        self.store = store
        self.work_root = work_root
        self.work_root.mkdir(parents=True, exist_ok=True, mode=0o700)

    def _change(self, principal: Principal, transition: Transition) -> RegistryState:
        try:
            return self.repository.change(principal, transition)
        except ServiceError:
            raise
        except ValueError as exc:
            raise Conflict(str(exc)) from exc

    def get_registry(self, principal: Principal) -> RegistryState:
        return self.repository.get_registry(principal)

    def get_benchmark(self, principal: Principal, benchmark_id: str) -> BenchmarkView:
        return self.repository.get_benchmark(principal, benchmark_id)

    def selection_benchmarks(
        self,
        principal: Principal,
        dataset_id: str,
        analysis_profile_id: TrainingProfileId = DEFAULT_ANALYSIS_PROFILE,
    ) -> tuple[str, ...]:
        return self.repository.selection_benchmarks(principal, dataset_id, analysis_profile_id)

    def _record_dataset_history(
        self,
        connection: Connection,
        state: RegistryState,
        principal: Principal,
        dataset: DatasetRecord,
    ) -> RegistryState:
        dataset_id = dataset.dataset_id
        existing = connection.execute(
            "SELECT dataset_sha256 FROM regimex_benchmark_history_datasets "
            "WHERE dataset_id=%s AND owner_id=%s",
            (dataset_id, principal.owner_id),
        ).fetchone()
        if existing is not None:
            if existing != (dataset.manifest.content_sha256,) or not any(
                (entry.dataset_id, entry.dataset_sha256)
                == (dataset.dataset_id, dataset.manifest.content_sha256)
                for entry in state.registry.history
            ):
                raise Conflict("The development history differs from its catalog binding.")
            return state
        keys = dataset_identity_keys(dataset.manifest.members)
        if self.repository.overlaps_registered_datasets(connection, keys, "reserved"):
            raise Conflict("Development history overlaps a reserved benchmark dataset.")
        history = DatasetHistory(
            dataset_id=dataset_id,
            dataset_sha256=dataset.manifest.content_sha256,
            recorded_at=_event_time(state.registry),
            memberships=tuple(
                PartitionMembership(partition=member.partition, member=benchmark_member(member))
                for member in dataset.manifest.members
            ),
        )
        prior = next(
            (
                entry
                for entry in state.registry.history
                if entry.dataset_sha256 == history.dataset_sha256
            ),
            None,
        )
        if prior is not None and (
            prior.dataset_id != dataset_id
            or len(prior.memberships) != len(history.memberships)
            or not all(
                saved.partition == expected.partition
                and matches_recorded_member(saved.member, expected.member)
                for saved, expected in zip(prior.memberships, history.memberships, strict=True)
            )
        ):
            raise Conflict("The imported exposure history differs from the local dataset.")
        registry = (
            state.registry if prior is not None else register_history(state.registry, history)
        )
        # Bind the local source runs to a revision containing the exposure event.
        # An exposure already imported from outside needs no new journal event.
        updated = self.repository.append(connection, state, registry)
        connection.execute(
            "INSERT INTO regimex_benchmark_history_datasets "
            "(dataset_id,owner_id,dataset_sha256,registered_revision) VALUES (%s,%s,%s,%s)",
            (dataset_id, principal.owner_id, dataset.manifest.content_sha256, updated.revision),
        )
        return updated

    def register_dataset_history(self, principal: Principal, dataset_id: str) -> RegistryState:
        self.database._admin(principal)
        with self.database.connection() as connection:
            self.repository.lock(connection)
            state = self.repository.load(connection)
            dataset = self.admin_repository._dataset(connection, principal.owner_id, dataset_id)
            try:
                return self._record_dataset_history(connection, state, principal, dataset)
            except ServiceError:
                raise
            except ValueError as exc:
                raise Conflict(str(exc)) from exc

    def import_history(self, principal: Principal, history: DatasetHistory) -> RegistryState:
        history = DatasetHistory.model_validate_json(history.model_dump_json())
        if history.recorded_at > datetime.now(UTC):
            raise Conflict("Imported exposure history cannot be recorded in the future.")

        def transition(connection: Connection, state: RegistryState) -> BenchmarkRegistry:
            for existing in state.registry.history:
                if existing.dataset_sha256 == history.dataset_sha256:
                    if existing == history:
                        return state.registry
                    raise Conflict(
                        "An imported history identity already has other immutable metadata."
                    )
            keys = {key for row in history.memberships for key in _member_keys(row.member)}
            if self.repository.overlaps_registered_datasets(connection, keys, "reserved"):
                raise Conflict("Imported exposure history overlaps a reserved benchmark dataset.")
            return register_history(state.registry, history)

        return self._change(principal, transition)

    def attest(
        self, principal: Principal, source_namespaces: tuple[str, ...], statement: str
    ) -> RegistryState:
        return self._change(
            principal,
            lambda connection, state: attest_history(
                state.registry,
                source_namespaces=source_namespaces,
                attested_by=principal.owner_id,
                statement=statement,
                at=_event_time(state.registry),
            ),
        )

    def _reserve_dataset(
        self,
        connection: Connection,
        state: RegistryState,
        principal: Principal,
        benchmark_id: str,
        dataset: DatasetRecord,
        reference_set_id: str,
    ) -> BenchmarkRegistry:
        dataset_id = dataset.dataset_id
        require_selection_dataset(dataset.manifest)
        references = self.admin_repository._reference(
            connection, principal.owner_id, reference_set_id, allow_test=True
        )
        if references.dataset_id != dataset_id or references.references.partition != "test":
            raise Forbidden(
                "A benchmark requires the chosen dataset's complete test reference set."
            )
        validate_reference_membership(dataset.manifest, references.references)
        keys = dataset_identity_keys(dataset.manifest.members)
        if self.repository.overlaps_registered_datasets(connection, keys, "reserved"):
            raise Conflict("A fresh benchmark dataset overlaps an earlier reserved dataset.")
        # Check source-run overlap in addition to content fingerprints so
        # partial exports from the same run cannot cross partitions.
        if self.repository.overlaps_registered_datasets(connection, keys, "history"):
            raise Conflict("The benchmark dataset overlaps a prior raw dataset partition.")
        at = _event_time(state.registry)
        reference = _reference(references)
        # Check all of B against all historical partitions, even though only
        # its test members become the final benchmark reservation.
        reserve_benchmark(
            state.registry,
            benchmark_id=benchmark_id,
            members=tuple(benchmark_member(member) for member in dataset.manifest.members),
            reference=reference,
            at=at,
        )
        registry = reserve_benchmark(
            state.registry,
            benchmark_id=benchmark_id,
            members=tuple(
                benchmark_member(member)
                for member in dataset.manifest.members
                if member.partition == "test"
            ),
            reference=reference,
            at=at,
        )
        binding = BenchmarkBinding(
            owner_id=principal.owner_id,
            benchmark_id=benchmark_id,
            dataset_id=dataset_id,
            dataset_sha256=dataset.manifest.content_sha256,
            reference_set_id=reference_set_id,
            reference_sha256=references.references.content_sha256,
        )
        connection.execute(
            "INSERT INTO regimex_benchmark_bindings "
            "(benchmark_id,owner_id,dataset_id,reference_set_id,document) "
            "VALUES (%s,%s,%s,%s,%s)",
            (
                benchmark_id,
                principal.owner_id,
                dataset_id,
                reference_set_id,
                Jsonb(binding.model_dump()),
            ),
        )
        return registry

    def reserve(
        self,
        principal: Principal,
        benchmark_id: str,
        dataset_id: str,
        reference_set_id: str,
    ) -> BenchmarkView:
        def transition(connection: Connection, state: RegistryState) -> BenchmarkRegistry:
            dataset = self.admin_repository._dataset(connection, principal.owner_id, dataset_id)
            return self._reserve_dataset(
                connection, state, principal, benchmark_id, dataset, reference_set_id
            )

        self._change(principal, transition)
        return self.get_benchmark(principal, benchmark_id)

    @staticmethod
    def _preparation_sources(
        registry: BenchmarkRegistry, development: DatasetRecord, final: DatasetRecord
    ) -> tuple[str, ...]:
        # A new attestation must retain the full scope of older reservations and freezes.
        attestations = [registry.history_attestation]
        for previous in registry.benchmarks:
            attestations.append(previous.inventory_attestation)
            if previous.freeze:
                attestations.append(previous.freeze.inventory_attestation)
        sources = {
            name
            for attestation in attestations
            if attestation
            for name in attestation.source_namespaces
        }
        sources.update(
            row.member.source_namespace for item in registry.history for row in item.memberships
        )
        for dataset in (development, final):
            sources.update(member.source_namespace for member in dataset.manifest.members)
        return tuple(sorted(sources))

    def preparation_inventory(
        self, principal: Principal, dataset_id: str, final_dataset_id: str
    ) -> TrainingInventorySummary:
        self.database._admin(principal)
        with self.database.connection() as connection:
            connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            state = self.repository.load(connection)
            development = self.admin_repository._dataset(connection, principal.owner_id, dataset_id)
            final = self.admin_repository._dataset(connection, principal.owner_id, final_dataset_id)
            return TrainingInventorySummary(
                revision=state.revision,
                dataset_count=len(state.registry.history),
                source_namespaces=self._preparation_sources(state.registry, development, final),
            )

    def prepare_selection(
        self, principal: Principal, request: TrainingPreparation
    ) -> BenchmarkView:
        """Expose development data and reserve final data as one confirmed transition."""
        self.database._admin(principal)
        with self.database.connection() as connection:
            self.repository.lock(connection)
            state = self.repository.load(connection)
            benchmark_id = selection_id(
                principal.owner_id,
                request.dataset_id,
                request.final_dataset_id,
                request.final_reference_set_id,
            )
            prior = next(
                (b for b in state.registry.benchmarks if b.benchmark_id == benchmark_id), None
            )
            if prior is not None:
                view = self.repository.view(connection, state, principal.owner_id, benchmark_id)
                development = self.admin_repository._dataset(
                    connection, principal.owner_id, request.dataset_id
                )
                if (
                    view.binding.dataset_id != request.final_dataset_id
                    or view.binding.reference_set_id != request.final_reference_set_id
                    or not any(
                        (item.dataset_id, item.dataset_sha256)
                        == (development.dataset_id, development.manifest.content_sha256)
                        for item in state.registry.history[: prior.history_count]
                    )
                    or prior.selection_started_at is None
                ):
                    raise Conflict("This benchmark already belongs to another preparation.")
                if prior.freeze is not None or prior.opened_at is not None:
                    raise Conflict("This benchmark has completed model selection.")
                self.repository.require_inventory_scope(state, view)
                self.repository.require_reserved_seed_groups(connection, view)
                if training_profile_id(prior.reference.semantics) is None:
                    raise Conflict("This benchmark uses an unsupported training profile.")
                return view
            if state.revision != request.expected_registry_revision:
                raise Conflict(
                    "The benchmark inventory changed. Review it again before confirming."
                )
            development = self.admin_repository._dataset(
                connection, principal.owner_id, request.dataset_id
            )
            final = self.admin_repository._dataset(
                connection, principal.owner_id, request.final_dataset_id
            )
            require_selection_dataset(development.manifest)
            sources = self._preparation_sources(state.registry, development, final)
            try:
                state = self._record_dataset_history(connection, state, principal, development)
                attested = attest_history(
                    state.registry,
                    source_namespaces=sources,
                    attested_by=principal.owner_id,
                    statement=request.inventory_statement,
                    at=_event_time(state.registry),
                )
                state = self.repository.append(connection, state, attested)
                reserved = self._reserve_dataset(
                    connection,
                    state,
                    principal,
                    benchmark_id,
                    final,
                    request.final_reference_set_id,
                )
                if training_profile_id(reserved.benchmarks[-1].reference.semantics) is None:
                    raise Conflict("Final references must use a supported training profile.")
                state = self.repository.append(connection, state, reserved)
                started = record_selection_started(reserved, benchmark_id, at=_event_time(reserved))
                state = self.repository.append(connection, state, started)
                return self.repository.view(connection, state, principal.owner_id, benchmark_id)
            except ServiceError:
                raise
            except ValueError as exc:
                raise Conflict(str(exc)) from exc

    def start_selection(self, principal: Principal, benchmark_id: str) -> BenchmarkView:
        def transition(connection: Connection, state: RegistryState) -> BenchmarkRegistry:
            view = self.repository.view(connection, state, principal.owner_id, benchmark_id)
            self.repository.require_inventory_scope(state, view)
            self.repository.require_reserved_seed_groups(connection, view)
            return record_selection_started(
                state.registry, benchmark_id, at=_event_time(state.registry)
            )

        self._change(principal, transition)
        return self.get_benchmark(principal, benchmark_id)

    def _manifest(self, model_version_id: str) -> ModelBundle:
        if model_version_id == "active":
            raise Forbidden("Choice freezing requires an immutable model version.")
        model = self.database.get_model(model_version_id)
        if model.model_version_id != model_version_id:
            raise ObjectIntegrityError("The model manifest differs from its registered identity.")
        with tempfile.TemporaryDirectory(prefix="freeze-", dir=self.work_root) as temporary:
            path = Path(temporary) / "manifest.json"
            return read_bundle_manifest(self.store, model, path)

    def freeze(
        self, principal: Principal, benchmark_id: str, model_version_id: str
    ) -> BenchmarkView:
        self.database._admin(principal)
        # Materialize only the bounded manifest. Weights and annotation objects
        # are not needed to bind choices already verified during registration.
        manifest = self._manifest(model_version_id)

        def transition(connection: Connection, state: RegistryState) -> BenchmarkRegistry:
            view = self.repository.view(connection, state, principal.owner_id, benchmark_id)
            self.repository.require_inventory_scope(state, view)
            self.repository.require_reserved_seed_groups(connection, view)
            active = connection.execute(
                "SELECT 1 FROM regimex_admin_runs a JOIN regimex_operations o "
                "ON a.operation_id=o.operation_id WHERE a.kind='training' "
                "AND a.request->>'benchmark_selection_id'=%s "
                "AND o.state IN ('queued','running','cancel_requested') LIMIT 1",
                (benchmark_id,),
            ).fetchone()
            if active is not None:
                raise Conflict(
                    "Choices cannot freeze while selection training is pending or running."
                )
            model = self.database._model(connection, model_version_id, lock=True)
            semantics = DirectionSemantics(
                profile_sha256=manifest.analysis_profile_sha256,
                decoder_version=manifest.decoder_version,
            )
            labels = manifest.training.labels
            if labels.direction_semantics_sha256 != content_hash(semantics.model_dump(mode="json")):
                raise Conflict(
                    "Frozen training-label semantics differ from the model's decoder profile."
                )
            try:
                record = self.admin_repository._reference(
                    connection, principal.owner_id, labels.reference_set_id
                )
            except NotFound:
                if labels.kind != "automatic":
                    raise Forbidden(
                        "Human training labels require their persisted review provenance."
                    ) from None
                training_reference = ReferenceProvenance(
                    reference_set_sha256=labels.content_sha256,
                    kind=labels.kind,
                    policy=labels.policy,
                    semantics=semantics,
                )
            else:
                if record.references.identity() != labels:
                    raise Conflict(
                        "The frozen training-label identity differs from its registered provenance."
                    )
                training_reference = _reference(record)
            choices_sha256 = content_hash(
                {
                    "version": "frozen-model-choice/1.0",
                    "model_version_id": model_version_id,
                    "bundle_sha256": model.bundle_sha256,
                    "inference_policy_sha256": model.inference_policy_sha256,
                    "training": manifest.training.model_dump(mode="json"),
                    "analysis_profile_sha256": manifest.analysis_profile_sha256,
                }
            )
            registry = freeze_choices(
                state.registry,
                benchmark_id,
                at=_event_time(state.registry),
                choices_sha256=choices_sha256,
                model_artifact_sha256=model.bundle_sha256,
                training_dataset_hashes=manifest.training.training_dataset_hashes,
                training_reference=training_reference,
            )
            frozen = FrozenChoice(
                benchmark_id=benchmark_id,
                owner_id=principal.owner_id,
                model_version_id=model_version_id,
                bundle_sha256=model.bundle_sha256,
                inference_policy_sha256=model.inference_policy_sha256,
                choices_sha256=choices_sha256,
            )
            connection.execute(
                "INSERT INTO regimex_benchmark_choices (benchmark_id,model_version_id,document) "
                "VALUES (%s,%s,%s)",
                (benchmark_id, model_version_id, Jsonb(frozen.model_dump())),
            )
            return registry

        self._change(principal, transition)
        return self.get_benchmark(principal, benchmark_id)

    def open(self, principal: Principal, benchmark_id: str) -> BenchmarkView:
        def transition(connection: Connection, state: RegistryState) -> BenchmarkRegistry:
            view = self.repository.view(connection, state, principal.owner_id, benchmark_id)
            self.repository.require_inventory_scope(state, view)
            self.repository.require_reserved_seed_groups(connection, view)
            return open_benchmark(state.registry, benchmark_id, at=_event_time(state.registry))

        self._change(principal, transition)
        return self.get_benchmark(principal, benchmark_id)

    def authorize_selection(
        self, principal: Principal, spec: TrainingSpec, dataset: DatasetRecord
    ) -> None:
        self.database._admin(principal)
        with self.database.connection() as connection:
            self.repository.validate_selection(connection, principal.owner_id, spec, dataset)

    def authorize_final_evaluation(
        self, principal: Principal, benchmark_id: str, model_version_id: str
    ) -> FinalEvaluationGrant:
        self.database._admin(principal)
        with self.database.connection() as connection:
            self.repository.lock(connection)
            binding = self.repository.binding(connection, principal.owner_id, benchmark_id)
            dataset = self.admin_repository._dataset(
                connection, principal.owner_id, binding.dataset_id
            )
            references = self.admin_repository._reference(
                connection, principal.owner_id, binding.reference_set_id, allow_test=True
            )
            model = self.database._model(connection, model_version_id)
            spec = EvaluationSpec(
                model_version_id=model_version_id,
                dataset_id=binding.dataset_id,
                reference_set_id=binding.reference_set_id,
                partition="test",
                benchmark_id=benchmark_id,
            )
            return self.repository.validate_final_evaluation(
                connection, principal.owner_id, spec, model, dataset, references
            )

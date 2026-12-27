"""Serialized benchmark revisions and transaction-bound scientific access checks."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, cast

import psycopg
from psycopg.rows import class_row
from psycopg.types.json import Jsonb

from regimex.admin_contracts import DatasetRecord, EvaluationSpec, ReferenceSetRecord, TrainingSpec
from regimex.benchmark_contracts import (
    BenchmarkBinding,
    BenchmarkView,
    FinalEvaluationGrant,
    FrozenChoice,
    RegistryState,
    benchmark_member,
    dataset_identity_keys,
    matches_recorded_member,
    require_selection_dataset,
)
from regimex.benchmarks import (
    BenchmarkRegistry,
    BenchmarkReservation,
    DirectionSemantics,
    _member_keys,
    exposure_keys_overlap,
)
from regimex.data_catalog import TRAINING_SEMANTICS
from regimex.directions import TrainingProfileId
from regimex.infrastructure.benchmark_journal import append_registry, load_registry
from regimex.infrastructure.catalog_records import DatasetRow, get_dataset
from regimex.infrastructure.database import DatabaseRepository
from regimex.infrastructure.read_sessions import stream_rows
from regimex.service_contracts import Conflict, Forbidden, ModelRecord, NotFound, Principal
from regimex.storage import json_bytes

Connection = psycopg.Connection[tuple[object, ...]]
Transition = Callable[[Connection, RegistryState], BenchmarkRegistry]


@dataclass(slots=True)
class _BoundDataset(DatasetRow):
    bound_owner: str
    bound_sha256: str

    def checked_dataset(self) -> DatasetRecord:
        if self.owner_id != self.bound_owner or self.content_sha256 != self.bound_sha256:
            raise Conflict("The dataset differs from its benchmark catalog binding.")
        return self.verified()


@dataclass(slots=True)
class _Selection(_BoundDataset):
    benchmark_id: str
    frozen: bool


class BenchmarkRepository:
    def __init__(self, database: DatabaseRepository) -> None:
        self.database = database

    @staticmethod
    def lock(connection: Connection) -> None:
        connection.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended("
            "current_schema() || ':regimex-benchmark-registry',0))"
        )

    load = staticmethod(load_registry)
    append = staticmethod(append_registry)

    @staticmethod
    def overlaps_registered_datasets(
        connection: Connection,
        keys: set[tuple[str, ...]],
        inventory: Literal["reserved", "history"],
    ) -> bool:
        if inventory == "reserved":
            bindings = """
                SELECT dataset_id, owner_id, document->>'dataset_sha256' AS dataset_sha256
                FROM regimex_benchmark_bindings
            """
        else:
            bindings = """
                SELECT dataset_id, owner_id, dataset_sha256
                FROM regimex_benchmark_history_datasets
            """
        # Each manifest can contain 10,000 snapshots. Stop the scan at the first overlap.
        with connection.cursor(
            name="regimex_dataset_overlap", row_factory=class_row(_BoundDataset)
        ) as rows:
            rows.itersize = 1
            rows.execute(
                f"""
                WITH bindings AS ({bindings})
                SELECT d.document::text, d.dataset_id, d.owner_id, d.content_sha256,
                       d.split_sha256, d.generation_provenance_key,
                       b.owner_id AS bound_owner, b.dataset_sha256 AS bound_sha256
                FROM bindings b JOIN regimex_datasets d USING (dataset_id)
                """
            )
            for row in rows:
                previous = row.checked_dataset()
                if exposure_keys_overlap(keys, dataset_identity_keys(previous.manifest.members)):
                    return True
        return False

    def get_registry(self, principal: Principal) -> RegistryState:
        principal.require_admin()
        with self.database.read_snapshot() as connection:
            return self.load(connection)

    def change(self, principal: Principal, transition: Transition) -> RegistryState:
        principal.require_admin()
        with self.database.connection() as connection:
            self.lock(connection)
            state = self.load(connection)
            return self.append(connection, state, transition(connection, state))

    @staticmethod
    def save_binding(connection: Connection, binding: BenchmarkBinding) -> None:
        connection.execute(
            """
            INSERT INTO regimex_benchmark_bindings
                (benchmark_id, owner_id, dataset_id, reference_set_id, document)
            VALUES (%s, %s, %s, %s, %s)
            """,
            (
                binding.benchmark_id,
                binding.owner_id,
                binding.dataset_id,
                binding.reference_set_id,
                Jsonb(binding.model_dump()),
            ),
        )

    @staticmethod
    def binding(connection: Connection, owner_id: str, benchmark_id: str) -> BenchmarkBinding:
        row = connection.execute(
            "SELECT document,dataset_id,reference_set_id FROM regimex_benchmark_bindings "
            "WHERE benchmark_id=%s AND owner_id=%s",
            (benchmark_id, owner_id),
        ).fetchone()
        if row is None:
            raise NotFound()
        binding = BenchmarkBinding.model_validate_json(json_bytes(row[0]))
        if (
            binding.owner_id,
            binding.benchmark_id,
            binding.dataset_id,
            binding.reference_set_id,
        ) != (owner_id, benchmark_id, *row[1:]):
            raise Conflict(
                "The benchmark binding differs from its registered dataset or references."
            )
        return binding

    @staticmethod
    def require_idle_selection(connection: Connection, benchmark_id: str) -> None:
        active = connection.execute(
            """
            SELECT 1
            FROM regimex_admin_runs a JOIN regimex_operations o USING (operation_id)
            WHERE a.kind = 'training' AND a.request->>'benchmark_selection_id' = %s
              AND o.state IN ('queued', 'running', 'cancel_requested')
            LIMIT 1
            """,
            (benchmark_id,),
        ).fetchone()
        if active is not None:
            raise Conflict("Choices cannot freeze while selection training is pending or running.")

    @staticmethod
    def save_choice(connection: Connection, choice: FrozenChoice) -> None:
        connection.execute(
            """
            INSERT INTO regimex_benchmark_choices (benchmark_id, model_version_id, document)
            VALUES (%s, %s, %s)
            """,
            (choice.benchmark_id, choice.model_version_id, Jsonb(choice.model_dump())),
        )

    @staticmethod
    def choice(connection: Connection, benchmark_id: str) -> FrozenChoice | None:
        row = connection.execute(
            "SELECT document,model_version_id FROM regimex_benchmark_choices WHERE benchmark_id=%s",
            (benchmark_id,),
        ).fetchone()
        if row is None:
            return None
        choice = FrozenChoice.model_validate_json(json_bytes(row[0]))
        if (choice.benchmark_id, choice.model_version_id) != (benchmark_id, row[1]):
            raise Conflict("The frozen choice differs from its registered model.")
        return choice

    @classmethod
    def view(
        cls, connection: Connection, state: RegistryState, owner_id: str, benchmark_id: str
    ) -> BenchmarkView:
        binding = cls.binding(connection, owner_id, benchmark_id)
        for reservation in state.registry.benchmarks:
            if reservation.benchmark_id == benchmark_id:
                if state.sha256 is None:
                    break
                frozen = cls.choice(connection, benchmark_id)
                if (reservation.freeze is None) != (frozen is None):
                    raise Conflict("The benchmark freeze and immutable model binding disagree.")
                if binding.reference_sha256 != reservation.reference.reference_set_sha256:
                    raise Conflict("The final references differ from the reservation.")
                if (
                    frozen is not None
                    and reservation.freeze is not None
                    and (frozen.owner_id, frozen.bundle_sha256, frozen.choices_sha256)
                    != (
                        owner_id,
                        reservation.freeze.model_artifact_sha256,
                        reservation.freeze.choices_sha256,
                    )
                ):
                    raise Conflict("The chosen model differs from its frozen journal evidence.")
                return BenchmarkView(
                    binding=binding,
                    reservation=reservation,
                    frozen_choice=frozen,
                    registry_revision=state.revision,
                    registry_sha256=state.sha256,
                )
        raise Conflict("The benchmark binding is absent from its immutable journal.")

    def get_benchmark(self, principal: Principal, benchmark_id: str) -> BenchmarkView:
        principal.require_admin()
        with self.database.read_snapshot() as connection:
            return self.view(connection, self.load(connection), principal.owner_id, benchmark_id)

    @staticmethod
    def _has_inventory_scope(state: RegistryState, reservation: BenchmarkReservation) -> bool:
        attestation = state.registry.history_attestation
        required = set(reservation.inventory_attestation.source_namespaces)
        if reservation.freeze is not None:
            required.update(reservation.freeze.inventory_attestation.source_namespaces)
        return attestation is not None and required.issubset(attestation.source_namespaces)

    @classmethod
    def require_inventory_scope(cls, state: RegistryState, view: BenchmarkView) -> None:
        """A later assertion cannot narrow the scope that justified this benchmark."""
        if not cls._has_inventory_scope(state, view.reservation):
            raise Forbidden(
                "The current inventory attestation must retain "
                "the reserved and frozen source scope."
            )

    @staticmethod
    def require_reserved_seed_groups(
        connection: Connection, view: BenchmarkView, dataset: DatasetRecord | None = None
    ) -> None:
        dataset = dataset or get_dataset(connection, view.binding.owner_id, view.binding.dataset_id)
        if dataset.manifest.content_sha256 != view.binding.dataset_sha256:
            raise Conflict("The reserved split differs from its benchmark dataset.")
        require_selection_dataset(dataset.manifest)
        reserved = tuple(
            benchmark_member(item) for item in dataset.manifest.members if item.partition == "test"
        )
        recorded = view.reservation.members
        if len(reserved) != len(recorded) or not all(
            matches_recorded_member(saved, expected)
            for saved, expected in zip(recorded, reserved, strict=True)
        ):
            raise Conflict("The reserved test population differs from the benchmark dataset.")

    @staticmethod
    def _selection_is_open(reservation: BenchmarkReservation) -> bool:
        return (
            reservation.selection_started_at is not None
            and reservation.freeze is None
            and reservation.opened_at is None
        )

    @staticmethod
    def has_development_history(
        connection: Connection, state: RegistryState, owner_id: str, dataset: DatasetRecord
    ) -> bool:
        if dataset.owner_id != owner_id:
            raise Forbidden()
        row = connection.execute(
            """
            SELECT dataset_sha256 FROM regimex_benchmark_history_datasets
            WHERE dataset_id = %s AND owner_id = %s
            """,
            (dataset.dataset_id, owner_id),
        ).fetchone()
        if row is None:
            return False
        digest = dataset.manifest.content_sha256
        if row != (digest,) or not any(
            (item.dataset_id, item.dataset_sha256) == (dataset.dataset_id, digest)
            for item in state.registry.history
        ):
            raise Conflict("The development history differs from its catalog binding.")
        return True

    @staticmethod
    def bind_history(connection: Connection, dataset: DatasetRecord, revision: int) -> None:
        connection.execute(
            """
            INSERT INTO regimex_benchmark_history_datasets
                (dataset_id, owner_id, dataset_sha256, registered_revision)
            VALUES (%s, %s, %s, %s)
            """,
            (dataset.dataset_id, dataset.owner_id, dataset.manifest.content_sha256, revision),
        )

    def selection_benchmarks(
        self, principal: Principal, dataset_id: str, analysis_profile_id: TrainingProfileId
    ) -> tuple[str, ...]:
        principal.require_admin()
        with self.database.read_snapshot() as connection:
            # A consistent snapshot keeps browsing from blocking a freeze. Submission
            # checks the same reservation again under the registry lock.
            dataset = get_dataset(connection, principal.owner_id, dataset_id)
            state = self.load(connection)
            if not dataset.manifest.has_modeling_groups or not self.has_development_history(
                connection, state, principal.owner_id, dataset
            ):
                return ()
            candidates = [
                reservation.benchmark_id
                for reservation in state.registry.benchmarks
                if self._selection_is_open(reservation)
                and self._has_inventory_scope(state, reservation)
                and reservation.reference.semantics == TRAINING_SEMANTICS[analysis_profile_id]
            ]
            if not candidates:
                return ()
            with stream_rows(
                connection,
                """
                SELECT b.benchmark_id, c.benchmark_id IS NOT NULL AS frozen,
                       b.owner_id AS bound_owner, b.document->>'dataset_sha256' AS bound_sha256,
                       d.document::text, d.dataset_id, d.owner_id, d.content_sha256,
                       d.split_sha256, d.generation_provenance_key
                FROM regimex_benchmark_bindings b
                JOIN regimex_datasets d ON d.dataset_id = b.dataset_id AND d.owner_id = b.owner_id
                LEFT JOIN regimex_benchmark_choices c ON c.benchmark_id = b.benchmark_id
                WHERE b.owner_id = %s AND b.benchmark_id = ANY(%s)
                ORDER BY b.benchmark_id
                """,
                (principal.owner_id, candidates),
                row_factory=class_row(_Selection),
            ) as rows:
                eligible = []
                for row in rows:
                    if row.frozen:
                        raise Conflict("The benchmark freeze and immutable model binding disagree.")
                    if row.checked_dataset().manifest.has_modeling_groups:
                        eligible.append(row.benchmark_id)
            return tuple(eligible)

    @classmethod
    def validate_selection(
        cls,
        connection: Connection,
        owner_id: str,
        spec: TrainingSpec,
        dataset: DatasetRecord,
        *,
        training_semantics: DirectionSemantics | None = None,
    ) -> None:
        cls.lock(connection)
        if spec.benchmark_selection_id is None:
            raise Forbidden("Managed model selection requires a reserved benchmark.")
        state = cls.load(connection)
        view = cls.view(connection, state, owner_id, spec.benchmark_selection_id)
        cls.require_inventory_scope(state, view)
        require_selection_dataset(dataset.manifest)
        cls.require_reserved_seed_groups(connection, view)
        if not cls._selection_is_open(view.reservation):
            raise Forbidden("Selection requires a current attestation and an open selection phase.")
        expected = TRAINING_SEMANTICS.get(spec.analysis_profile_id)
        if (
            expected is None
            or view.reservation.reference.semantics != expected
            or (training_semantics is not None and training_semantics != expected)
        ):
            raise Conflict("The reserved benchmark uses incompatible direction semantics.")
        if spec.dataset_id != dataset.dataset_id or not cls.has_development_history(
            connection, state, owner_id, dataset
        ):
            raise Forbidden(
                "The complete immutable development dataset must be registered as history."
            )

    @classmethod
    def validate_final_reference_import(
        cls, connection: Connection, owner_id: str, dataset: DatasetRecord
    ) -> None:
        """Seal final references before any history or reservation can expose them."""
        cls.lock(connection)
        if dataset.owner_id != owner_id:
            raise NotFound()
        state = cls.load(connection)
        exposed_message = "Final references require a dataset independent of all exposure history."
        if any(
            history.dataset_sha256 == dataset.manifest.content_sha256
            for history in state.registry.history
        ):
            raise Forbidden(exposed_message)
        keys = dataset_identity_keys(dataset.manifest.members)
        historical = {
            key
            for history in state.registry.history
            for membership in history.memberships
            for key in _member_keys(membership.member)
        }
        if exposure_keys_overlap(keys, historical):
            raise Forbidden(exposed_message)
        if cls.overlaps_registered_datasets(
            connection, keys, "reserved"
        ) or cls.overlaps_registered_datasets(connection, keys, "history"):
            raise Forbidden(
                "Final references cannot rewrite a reserved or previously exposed dataset."
            )

    @classmethod
    def validate_final_evaluation(
        cls,
        connection: Connection,
        owner_id: str,
        spec: EvaluationSpec,
        model: ModelRecord,
        dataset: DatasetRecord,
        references: ReferenceSetRecord,
    ) -> FinalEvaluationGrant:
        cls.lock(connection)
        benchmark_id = getattr(spec, "benchmark_id", None)
        if spec.partition != "test" or not isinstance(benchmark_id, str):
            raise Forbidden("Final evaluation requires an explicit dedicated benchmark request.")
        state = cls.load(connection)
        view = cls.view(connection, state, owner_id, benchmark_id)
        cls.require_inventory_scope(state, view)
        frozen = view.frozen_choice
        if (
            view.reservation.opened_at is None
            or view.reservation.freeze is None
            or frozen is None
            or state.registry.history_attestation is None
        ):
            raise Forbidden(
                "Final references remain closed until choices freeze and exposure is recorded."
            )
        binding = view.binding
        if (
            model.model_version_id != frozen.model_version_id
            or model.bundle_sha256 != frozen.bundle_sha256
            or model.inference_policy_sha256 != frozen.inference_policy_sha256
            or spec.model_version_id != frozen.model_version_id
            or dataset.owner_id != owner_id
            or dataset.dataset_id != binding.dataset_id
            or dataset.manifest.content_sha256 != binding.dataset_sha256
            or spec.dataset_id != binding.dataset_id
            or references.owner_id != owner_id
            or references.dataset_id != binding.dataset_id
            or references.references.reference_set_id != binding.reference_set_id
            or references.references.content_sha256 != binding.reference_sha256
            or references.references.partition != "test"
            or spec.reference_set_id != binding.reference_set_id
            or frozen.choices_sha256 != view.reservation.freeze.choices_sha256
        ):
            raise Forbidden(
                "Final evaluation differs from its frozen model, dataset or references."
            )
        cls.require_reserved_seed_groups(connection, view, dataset)
        return FinalEvaluationGrant(
            **binding.model_dump(exclude={"partition"}),
            model_version_id=frozen.model_version_id,
            bundle_sha256=frozen.bundle_sha256,
            inference_policy_sha256=frozen.inference_policy_sha256,
            choices_sha256=frozen.choices_sha256,
            opened_at=view.reservation.opened_at,
            registry_revision=state.revision,
            registry_sha256=cast(str, state.sha256),
        )

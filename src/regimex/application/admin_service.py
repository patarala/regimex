"""Administrative lifecycle use cases; scientific imports stay in child processes."""

import tempfile
from collections.abc import Callable, Iterator
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache, partial
from pathlib import Path
from typing import TYPE_CHECKING, cast
from uuid import UUID

import psycopg
from pydantic import JsonValue, ValidationError

from regimex.admin_contracts import (
    AdminKind,
    AdminRunRecord,
    AdminSpec,
    AnnotationObject,
    CatalogBinding,
    DatasetRecord,
    DatasetSpec,
    EvaluationRecord,
    EvaluationSpec,
    FinalReferenceImportSpec,
    GenerationSpec,
    ImportedTrainingSpec,
    PlannedTrainingRun,
    PublicationSpec,
    ReferenceGenerationSpec,
    ReferenceImportSpec,
    ReferenceSetRecord,
    RequestDigest,
    RequestFingerprint,
    TrainingArchiveFilter,
    TrainingAttempt,
    TrainingGroupPlan,
    TrainingMetrics,
    TrainingProgress,
    TrainingRunName,
    TrainingSpec,
    admin_request_hash,
    checked_admin_spec,
)
from regimex.application.admin_results import AdminResultCommitter
from regimex.application.attempt_supervision import AttemptSupervisor
from regimex.application.model_storage import (
    inspect_bundle,
    materialize_bundle,
    read_bundle_manifest,
    validate_registered_model,
)
from regimex.application.service import AnalysisService
from regimex.application.training_checkpoint import CheckpointRelay
from regimex.application.training_estimates import TrainingEstimates, estimate_fits
from regimex.application.training_metrics import build_training_metrics
from regimex.application.training_progress import relay_training_progress
from regimex.benchmark_contracts import FinalEvaluationGrant, require_selection_dataset
from regimex.benchmarks import DirectionSemantics
from regimex.computation_worker import (
    ChildLimits,
    ComputationFailure,
    resource_failure,
    supervise_child,
)
from regimex.contracts import MAX_INPUT_BYTES, StrictModel
from regimex.data_catalog import (
    ReferencePayload,
    SplitGroup,
    analysis_profile_hash,
    content_hash,
    create_reference_member,
    seal_dataset,
    seal_reference_set,
    validate_evaluation_inputs,
    validate_reference_membership,
)
from regimex.deletion_contracts import DeletionPreview
from regimex.directions import (
    DIRECTION_POLICY,
    MIXED_DIRECTION_POLICY,
    TRAINING_PROFILES,
    AnalysisConfig,
    DirectionAnnotations,
    is_mixed_direction_policy,
)
from regimex.exports import ExportV2, SnapshotGrid
from regimex.history_contracts import DisplayNameUpdate, validate_display_name
from regimex.infrastructure.deletion_repository import DeletionRepository
from regimex.infrastructure.intake_repository import IntakeRequest
from regimex.infrastructure.object_store import (
    ObjectCapacityError,
    ObjectInfo,
    ObjectIntegrityError,
    ObjectUpload,
    materialize_object,
    upload_objects,
)
from regimex.infrastructure.preparation_repository import PreparationRepository
from regimex.json_input import decode_json
from regimex.market_identity import (
    DRIFT_SOURCE_ID,
    imported_seed_group,
)
from regimex.mixed_scores import MIXED_SELECTION_PROTOCOL, MixedSelectionProtocol
from regimex.model_bundles import BundleMember, ModelBundle
from regimex.model_registry import (
    LEGACY_SEGMENT_MOE_ID,
    SEGMENT_MOE_ID,
    FixedUpdatePolicy,
    RegistryError,
    TrainingPolicy,
    canonical_architecture_id,
)
from regimex.operations import LaunchSource, OperationFailure, ResolvedModel
from regimex.paired_scores import PairedValidationScore, compare_interval_scores
from regimex.preparation import PreparationPage, PreparationRequest, PreparationView
from regimex.report_contracts import MAX_REPORT_BYTES
from regimex.resource_limits import (
    MIN_WORKER_MEMORY_BYTES,
    WORKER_MEMORY_REQUIREMENT,
    require_thread_budget,
)
from regimex.service_contracts import (
    CapacityExceeded,
    Conflict,
    Forbidden,
    ModelRecord,
    NotFound,
    Principal,
    ServiceError,
    SnapshotRecord,
    StaleAttempt,
)
from regimex.service_settings import ServiceSettings
from regimex.storage import json_bytes
from regimex.training_groups import MAX_TRAINING_GROUP_SIZE
from regimex.training_recovery import MAX_CHECKPOINT_BYTES

if TYPE_CHECKING:
    from regimex.infrastructure.admin_repository import AdminRepository

SelectionAuthorization = Callable[[Principal, TrainingSpec, DatasetRecord], None]
FinalAuthorization = Callable[[Principal, str, str], FinalEvaluationGrant]


@dataclass(frozen=True, slots=True)
class _InputPlan:
    context: dict[str, JsonValue]
    copies: tuple[tuple[ObjectInfo, Path], ...]
    model: ModelRecord | None


def _mixed_reference_sources(dataset: DatasetRecord, references: ReferenceSetRecord) -> set[str]:
    labels = references.references
    if labels.kind != "automatic" or not is_mixed_direction_policy(labels.policy):
        return set()
    sources = {m.source_id for m in dataset.manifest.members if m.partition == labels.partition}
    return sources if sources <= {"regimex-exchange", DRIFT_SOURCE_ID} else set()


def _validate_request[T, **P](function: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
    try:
        return function(*args, **kwargs)
    except ServiceError:
        raise
    except RegistryError as exc:
        raise ServiceError("unsupported_configuration", str(exc), 422) from exc
    except ValidationError as exc:
        raise ServiceError(
            "invalid_data", "The request failed strict configuration validation.", 422
        ) from exc
    except ValueError as exc:
        raise ServiceError("invalid_data", str(exc), 422) from exc


class AdminService:
    def __init__(
        self,
        analysis_service: AnalysisService,
        repository: AdminRepository,
        settings: ServiceSettings,
        *,
        authorize_selection: SelectionAuthorization | None = None,
        authorize_final_evaluation: FinalAuthorization | None = None,
    ) -> None:
        self.analysis_service = analysis_service
        self.repository = repository
        self.settings = settings
        self.preparations = PreparationRepository(repository)
        self.authorize_selection = authorize_selection
        self.authorize_final_evaluation = authorize_final_evaluation
        self._paired_evaluations = lru_cache(maxsize=64)(self._compare_saved_evaluations)

    @staticmethod
    def _admin(principal: Principal) -> None:
        if principal.role != "admin":
            raise Forbidden()

    @staticmethod
    def _profile(analysis: AnalysisConfig, profile_id: str) -> None:
        if TRAINING_PROFILES.get(profile_id) != analysis:
            raise ServiceError(
                "unsupported_configuration",
                "Use the same supported analysis profile and settings for all reference sets.",
                422,
            )

    def _submit(
        self,
        principal: Principal,
        spec: AdminSpec,
        *,
        idempotency_key: str,
        launch_source: LaunchSource | None = None,
        request_sha256: RequestDigest | None = None,
        display_name: str | None = None,
        _final_grant: FinalEvaluationGrant | None = None,
    ) -> AdminRunRecord:
        self._admin(principal)
        spec = _validate_request(checked_admin_spec, spec)
        checksum = request_sha256 or admin_request_hash(spec, display_name)
        previous = self.repository.find_replay(principal, spec.kind, idempotency_key, checksum)
        if previous is not None:
            return previous
        try:
            if isinstance(spec, GenerationSpec):
                if spec.plan.experiment_count > self.max_generation_experiments:
                    raise CapacityExceeded(
                        f"A dataset can contain at most {self.max_generation_experiments} "
                        "generated experiments."
                    )
                spec = spec.pin_versions()
            elif isinstance(spec, ReferenceGenerationSpec):
                self._profile(spec.analysis, spec.analysis_profile_id)
                dataset = self.repository.get_dataset(principal, spec.dataset_id)
                if spec.policy is None:
                    has_drift = any(
                        member.source_id == DRIFT_SOURCE_ID for member in dataset.manifest.members
                    )
                    spec = spec.model_copy(
                        update={"policy": MIXED_DIRECTION_POLICY if has_drift else DIRECTION_POLICY}
                    )
            elif isinstance(spec, TrainingSpec):
                protocol = self._check_training(principal, (spec,))
                spec = spec.model_copy(update={"selection_protocol": protocol})
            elif isinstance(spec, EvaluationSpec):
                spec = self._check_evaluation(principal, spec, _final_grant)
            else:
                spec = self._check_publication(principal, spec)
        except ServiceError:
            accepted = self.repository.find_replay(principal, spec.kind, idempotency_key, checksum)
            if accepted is not None:
                return accepted
            raise
        return self.repository.submit(
            principal,
            spec,
            idempotency_key=idempotency_key,
            launch_source=launch_source,
            request_sha256=checksum,
            max_pending=self.settings.max_admin_pending_per_owner,
            display_name=display_name,
        )

    def _check_training(
        self, principal: Principal, specs: tuple[TrainingSpec, ...]
    ) -> MixedSelectionProtocol | None:
        spec = specs[0]
        dataset = self.repository.get_dataset(principal, spec.dataset_id)
        require_selection_dataset(dataset.manifest)
        labels = self.repository.get_reference_set(principal, spec.labels_reference_set_id)
        validation = self.repository.get_reference_set(principal, spec.validation_reference_set_id)
        if (
            labels.references.partition != "train"
            or validation.references.partition != "validation"
        ):
            raise ServiceError(
                "invalid_data",
                "Training requires train labels and validation references.",
                422,
            )
        for references in (labels.references, validation.references):
            _validate_request(validate_reference_membership, dataset.manifest, references)
        if labels.references.semantics != validation.references.semantics:
            raise ServiceError(
                "invalid_data", "Training and validation direction semantics differ.", 422
            )
        self._profile(labels.references.analysis_profile, spec.analysis_profile_id)
        if (
            labels.references.semantics.decoder_version
            != labels.references.analysis_profile.decoder_version
        ):
            raise ServiceError(
                "unsupported_configuration", "The decoder must match the training profile.", 422
            )
        for index, candidate in enumerate(specs, 1):
            try:
                self._check_training_configuration(candidate)
            except ServiceError as exc:
                if len(specs) == 1:
                    raise
                raise ServiceError(exc.code, f"Run {index}: {exc}", exc.status_code) from exc
        if self.authorize_selection is None:
            raise Forbidden("Training requires an authorized reserved-benchmark selection scope.")
        for candidate in specs:
            self.authorize_selection(principal, candidate, dataset)
        sources = _mixed_reference_sources(dataset, validation)
        return MIXED_SELECTION_PROTOCOL if len(sources) == 2 else None

    def _check_training_configuration(self, spec: TrainingSpec) -> None:
        descriptor = _validate_request(
            lambda: self.analysis_service.registry.get(spec.architecture_id)
        )
        if spec.measure_warm_inference and not descriptor.is_builtin:
            raise ServiceError(
                "unsupported_configuration", "Warm inference timing requires a built-in model.", 422
            )
        _validate_request(lambda: descriptor.validate_parameters(spec.parameters))
        _validate_request(lambda: descriptor.validate_training_policy(spec.policy))
        if spec.training_runtime.memory_budget_bytes < MIN_WORKER_MEMORY_BYTES:
            raise ServiceError("unsupported_configuration", WORKER_MEMORY_REQUIREMENT, 422)
        self._training_budget(spec, trains_by_epoch=descriptor.trains_by_epoch)

    def _training_budget(self, spec: TrainingSpec, *, trains_by_epoch: bool) -> None:
        if (
            spec.training_runtime.time_budget_seconds > self.settings.admin_time_budget_seconds
            or spec.training_runtime.memory_budget_bytes > self.settings.admin_memory_budget_bytes
            or len(spec.policy.seeds) > self.settings.max_training_seeds
            or (
                spec.policy.updates > self.settings.max_training_updates
                if isinstance(spec.policy, FixedUpdatePolicy)
                else isinstance(spec.policy, TrainingPolicy)
                and trains_by_epoch
                and spec.policy.epochs > self.settings.max_training_epochs
            )
        ):
            raise CapacityExceeded("Training exceeds the allowed computation budget.")

    def _check_evaluation(
        self,
        principal: Principal,
        spec: EvaluationSpec,
        final_grant: FinalEvaluationGrant | None,
    ) -> EvaluationSpec:
        model = self.analysis_service.get_model(principal, spec.model_version_id)
        dataset = self.repository.get_dataset(principal, spec.dataset_id)
        if spec.partition == "test" and (
            final_grant is None
            or (
                final_grant.benchmark_id,
                final_grant.model_version_id,
                final_grant.dataset_id,
                final_grant.reference_set_id,
            )
            != (
                spec.benchmark_id,
                spec.model_version_id,
                spec.dataset_id,
                spec.reference_set_id,
            )
        ):
            raise Forbidden("Final evaluation requires a frozen benchmark authorization.")
        evaluation_refs = self.repository.get_reference_set(
            principal, spec.reference_set_id, allow_test=final_grant is not None
        )
        if evaluation_refs.references.partition != spec.partition:
            raise Forbidden("Ordinary evaluation cannot access final references.")
        _validate_request(
            validate_reference_membership, dataset.manifest, evaluation_refs.references
        )
        if spec.partition == "validation":
            # Final evaluations already bind the manifest when the benchmark is frozen.
            manifest = inspect_bundle(
                self.analysis_service.store, model, self.analysis_service.work_root
            )
            _validate_request(
                validate_evaluation_inputs, manifest, dataset.manifest, evaluation_refs.references
            )

        mixed = bool(_mixed_reference_sources(dataset, evaluation_refs))
        imported = None
        if mixed:
            run = self.repository.get_training_run_for_model(principal, model.model_version_id)
            if run is not None and isinstance(run.spec, ImportedTrainingSpec):
                metrics = self.repository.get_training_metrics(principal, run.run_id)
                if (
                    metrics
                    and metrics.direction_quality
                    and metrics.direction_quality.validation_aggregation
                ):
                    # The verified sidecar can arrive after this model's training run was recorded.
                    metrics.direction_quality.validate_for(model.bundle_sha256, run.spec.evidence)
                    imported = metrics.selection_protocol
        return spec.model_copy(
            update={
                "mixed_protocol": MIXED_SELECTION_PROTOCOL if mixed else None,
                "imported_selection_protocol": imported,
            }
        )

    def _check_publication(self, principal: Principal, spec: PublicationSpec) -> PublicationSpec:
        model = self.analysis_service.get_model(principal, spec.model_version_id)
        if spec.imported_training_run_id is not None:
            run = self.repository.get_run(principal, spec.imported_training_run_id)
            if not isinstance(run.spec, ImportedTrainingSpec) or (
                run.spec.model_version_id != model.model_version_id
            ):
                raise Conflict("Publication requires this model's verified imported run.")
            return spec
        assert spec.evaluation_run_id is not None
        evaluation = self.get_evaluation(principal, spec.evaluation_run_id)
        if ResolvedModel.from_record(model) != ResolvedModel.from_record(evaluation):
            raise ServiceError(
                "invalid_data",
                "Publication evaluation differs from the immutable model or policy.",
                422,
            )
        return spec.model_copy(update={"approved_metrics_sha256": content_hash(evaluation.metrics)})

    def start_preparation(
        self,
        principal: Principal,
        preparation_id: UUID,
        request: PreparationRequest,
        launch_source: LaunchSource,
    ) -> PreparationView:
        return self.preparations.start(
            principal,
            preparation_id,
            request,
            launch_source=launch_source,
            max_experiments=self.max_generation_experiments,
            max_pending=self.settings.max_admin_pending_per_owner,
        )

    def get_preparation(self, principal: Principal, preparation_id: UUID) -> PreparationView:
        return self.preparations.get(principal, preparation_id)

    def list_preparations(self, principal: Principal, limit: int, offset: int) -> PreparationPage:
        return self.preparations.list(principal, limit, offset)

    def retry_preparation(
        self, principal: Principal, preparation_id: UUID, operation_id: UUID
    ) -> PreparationView:
        return self.preparations.retry(
            principal, preparation_id, operation_id, self.settings.max_admin_pending_per_owner
        )

    def submit_generation(
        self,
        principal: Principal,
        spec: GenerationSpec,
        *,
        idempotency_key: str,
        launch_source: LaunchSource | None = None,
        request_sha256: str | None = None,
    ) -> AdminRunRecord:
        return self._submit(
            principal,
            spec,
            idempotency_key=idempotency_key,
            launch_source=launch_source,
            request_sha256=request_sha256,
        )

    def generate_references(
        self,
        principal: Principal,
        spec: ReferenceGenerationSpec,
        *,
        idempotency_key: str,
        launch_source: LaunchSource | None = None,
        request_sha256: RequestDigest | None = None,
    ) -> AdminRunRecord:
        return self._submit(
            principal,
            spec,
            idempotency_key=idempotency_key,
            launch_source=launch_source,
            request_sha256=request_sha256,
        )

    def submit_training(
        self,
        principal: Principal,
        spec: TrainingSpec,
        *,
        idempotency_key: str,
        launch_source: LaunchSource | None = None,
        request_sha256: RequestDigest | None = None,
        display_name: str | None = None,
    ) -> AdminRunRecord:
        display_name = validate_display_name(display_name)
        if canonical_architecture_id(spec.architecture_id) == SEGMENT_MOE_ID:
            spec = spec.model_copy(update={"architecture_id": SEGMENT_MOE_ID})
            if request_sha256 is None:
                previous = spec.model_copy(update={"architecture_id": LEGACY_SEGMENT_MOE_ID})
                request_sha256 = RequestFingerprint(
                    sha256=admin_request_hash(spec, display_name),
                    previous_hashes=(admin_request_hash(previous, display_name),),
                )
        return self._submit(
            principal,
            spec,
            idempotency_key=idempotency_key,
            launch_source=launch_source,
            request_sha256=request_sha256,
            display_name=display_name,
        )

    @property
    def max_training_group_size(self) -> int:
        return min(MAX_TRAINING_GROUP_SIZE, self.settings.max_admin_pending_per_owner)

    @property
    def warm_inference_architectures(self) -> tuple[str, ...]:
        return tuple(
            item.architecture_id
            for item in self.analysis_service.registry.descriptors
            if item.is_builtin
        )

    def estimate_training(
        self, principal: Principal, requests: tuple[TrainingSpec, ...]
    ) -> TrainingEstimates:
        self._admin(principal)
        if (
            not 1 <= len(requests) <= MAX_TRAINING_GROUP_SIZE
            or len({spec.selection_inputs() for spec in requests}) != 1
        ):
            raise ServiceError("invalid_data", "Estimate runs on the same selection data.", 422)
        for spec in requests:
            self._check_training_configuration(spec)
        return estimate_fits(
            requests, self.repository.recent_fits(principal, requests[0].dataset_id)
        )

    def get_training_group(
        self, principal: Principal, group_id: UUID
    ) -> tuple[AdminRunRecord, ...]:
        self._admin(principal)
        records = self.repository.find_training_group(principal, group_id)
        if not records:
            raise NotFound()
        return records

    def submit_training_group(
        self,
        principal: Principal,
        group_id: UUID,
        runs: tuple[PlannedTrainingRun, ...],
        *,
        launch_source: LaunchSource | None = None,
    ) -> tuple[AdminRunRecord, ...]:
        self._admin(principal)
        plan = _validate_request(TrainingGroupPlan, group_id=group_id, runs=runs)
        checksum = plan.request_hash()
        previous = self.repository.find_training_group(principal, group_id, expected_hash=checksum)
        if previous:
            return previous
        try:
            if len(runs) > self.max_training_group_size:
                raise ServiceError(
                    "invalid_data",
                    f"This service accepts up to {self.max_training_group_size} runs per group.",
                    422,
                )
            protocol = self._check_training(principal, tuple(run.spec for run in runs))
        except ServiceError:
            accepted = self.repository.find_training_group(
                principal, group_id, expected_hash=checksum
            )
            if accepted:
                return accepted
            raise
        checked = tuple(
            PlannedTrainingRun(
                spec=run.spec.model_copy(update={"selection_protocol": protocol}),
                display_name=run.display_name,
            )
            for run in runs
        )
        return self.repository.submit_training_group(
            principal,
            TrainingGroupPlan(group_id=group_id, runs=checked),
            launch_source=launch_source,
            max_pending=self.settings.max_admin_pending_per_owner,
        )

    def submit_evaluation(
        self,
        principal: Principal,
        spec: EvaluationSpec,
        *,
        idempotency_key: str,
        launch_source: LaunchSource | None = None,
        request_sha256: str | None = None,
    ) -> AdminRunRecord:
        if spec.partition != "validation":
            raise Forbidden("Use the dedicated benchmark endpoint for final evaluation.")
        return self._submit(
            principal,
            spec,
            idempotency_key=idempotency_key,
            launch_source=launch_source,
            request_sha256=request_sha256,
        )

    def submit_final_evaluation(
        self,
        principal: Principal,
        benchmark_id: str,
        model_version_id: str,
        *,
        idempotency_key: str,
        launch_source: LaunchSource | None = None,
        request_sha256: str | None = None,
    ) -> AdminRunRecord:
        self._admin(principal)
        checksum = request_sha256 or content_hash(
            {"benchmark_id": benchmark_id, "model_version_id": model_version_id}
        )
        previous = self.repository.find_replay(principal, "evaluation", idempotency_key, checksum)
        if previous is not None:
            return previous
        if self.authorize_final_evaluation is None:
            raise Forbidden("Final benchmark authorization is unavailable.")
        grant = self.authorize_final_evaluation(principal, benchmark_id, model_version_id)
        spec = EvaluationSpec(
            model_version_id=model_version_id,
            dataset_id=grant.dataset_id,
            reference_set_id=grant.reference_set_id,
            partition="test",
            benchmark_id=benchmark_id,
        )
        return self._submit(
            principal,
            spec,
            idempotency_key=idempotency_key,
            launch_source=launch_source,
            request_sha256=checksum,
            _final_grant=grant,
        )

    def submit_publication(
        self,
        principal: Principal,
        spec: PublicationSpec,
        *,
        idempotency_key: str,
        launch_source: LaunchSource | None = None,
        request_sha256: str | None = None,
    ) -> AdminRunRecord:
        return self._submit(
            principal,
            spec,
            idempotency_key=idempotency_key,
            launch_source=launch_source,
            request_sha256=request_sha256,
        )

    def get_run(self, principal: Principal, run_id: UUID) -> AdminRunRecord:
        return self.repository.get_run(principal, run_id)

    def rename_training_run(
        self, principal: Principal, run_id: UUID, update: DisplayNameUpdate
    ) -> TrainingRunName:
        return self.repository.rename_training_run(principal, run_id, update)

    def set_training_archive(
        self, principal: Principal, run_ids: tuple[UUID, ...], *, archived: bool
    ) -> None:
        self.repository.set_training_archive(principal, run_ids, archived=archived)

    def training_attempts(self, principal: Principal, run_id: UUID) -> tuple[TrainingAttempt, ...]:
        return self.repository.training_attempts(principal, run_id)

    def training_progress(
        self, principal: Principal, run_id: UUID, *, attempt: int | None, after: int
    ) -> TrainingProgress:
        return self.repository.training_progress(principal, run_id, attempt=attempt, after=after)

    def _training_bundle(
        self, principal: Principal, run_id: UUID, root: Path
    ) -> tuple[TrainingSpec | ImportedTrainingSpec, ModelRecord, ModelBundle]:
        run = self.get_run(principal, run_id)
        if not isinstance(run.spec, (TrainingSpec, ImportedTrainingSpec)):
            raise NotFound()
        if run.output is None:
            raise Conflict("Training has no completed result.")
        if run.weights_deletion_id is not None:
            raise Conflict("These model weights have already been discarded.")
        model = self.analysis_service.get_model(principal, run.spec.model_version_id)
        if run.output.get("bundle_sha256") != model.bundle_sha256:
            raise ObjectIntegrityError("training output differs from its registered model")
        manifest = read_bundle_manifest(self.analysis_service.store, model, root / "manifest.json")
        expected_id = (
            run.spec.evidence.run_id if isinstance(run.spec, ImportedTrainingSpec) else str(run_id)
        )
        if manifest.training.run_id != expected_id:
            raise ObjectIntegrityError("model training provenance differs from the run")
        return run.spec, model, manifest

    def _save_existing_metrics(
        self,
        principal: Principal,
        run_id: UUID,
        spec: TrainingSpec | ImportedTrainingSpec,
        model: ModelRecord,
        manifest: ModelBundle,
        root: Path,
    ) -> TrainingMetrics:
        def read_history(member: BundleMember) -> bytes:
            path = root / "history.json"
            materialize_object(self.analysis_service.store, model.members[member.path], path)
            return path.read_bytes()

        metrics = build_training_metrics(spec, manifest, read_history=read_history)
        return self.repository.save_training_metrics(
            principal, run_id, bundle_sha256=model.bundle_sha256, metrics=metrics
        )

    def training_metrics(self, principal: Principal, run_id: UUID) -> TrainingMetrics:
        saved = self.repository.get_training_metrics(principal, run_id)
        if saved is not None:
            return saved
        with tempfile.TemporaryDirectory(dir=self.analysis_service.work_root) as tmp:
            root = Path(tmp)
            try:
                spec, model, manifest = self._training_bundle(principal, run_id, root)
            except NotFound, Conflict:
                # A concurrent discard must save the history before retiring the model.
                saved = self.repository.get_training_metrics(principal, run_id)
                if saved is not None:
                    return saved
                raise
            return self._save_existing_metrics(principal, run_id, spec, model, manifest, root)

    def preview_weight_deletion(self, principal: Principal, run_id: UUID) -> DeletionPreview:
        self._admin(principal)
        with tempfile.TemporaryDirectory(dir=self.analysis_service.work_root) as tmp:
            root = Path(tmp)
            spec, model, manifest = self._training_bundle(principal, run_id, root)
            if self.repository.get_training_metrics(principal, run_id) is None:
                self._save_existing_metrics(principal, run_id, spec, model, manifest, root)
            member = next(item for item in manifest.members if item.role == "weights")
            return DeletionRepository(self.repository.database).preview_weights(
                principal,
                run_id,
                model.members[member.path],
                store_scope_id=self.analysis_service.store.scope_id,
            )

    def list_runs(
        self,
        principal: Principal,
        *,
        kind: AdminKind | None = None,
        archive: TrainingArchiveFilter = "all",
        q: str = "",
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[AdminRunRecord, ...]:
        return self.repository.list_runs(
            principal, kind=kind, archive=archive, q=q, limit=limit, offset=offset
        )

    def training_actions(
        self,
        principal: Principal,
        run_id: UUID,
        *,
        include_final: bool = False,
        limit: int,
        offset: int,
    ) -> tuple[AdminRunRecord, ...]:
        run = self.get_run(principal, run_id)
        if not isinstance(run.spec, (TrainingSpec, ImportedTrainingSpec)):
            raise NotFound()
        return self.repository.list_runs(
            principal, training=run.spec, include_final=include_final, limit=limit, offset=offset
        )

    def compare_training_validation(
        self, principal: Principal, first_id: UUID, second_id: UUID
    ) -> PairedValidationScore:
        first_run = self.get_run(principal, first_id)
        second_run = self.get_run(principal, second_id)
        first, second = first_run.spec, second_run.spec
        if not isinstance(first, (TrainingSpec, ImportedTrainingSpec)) or not isinstance(
            second, (TrainingSpec, ImportedTrainingSpec)
        ):
            raise NotFound()
        if first_id == second_id:
            raise Conflict("Select two different training runs.")
        if any(run.operation.state != "succeeded" for run in (first_run, second_run)):
            return PairedValidationScore(status="missing_evaluation")
        a = self.repository.saved_validation_identity(principal, first)
        b = self.repository.saved_validation_identity(principal, second)
        if a is None or b is None:
            return PairedValidationScore(status="missing_evaluation")
        return self._paired_evaluations(principal, a, b)

    def _compare_saved_evaluations(
        self, principal: Principal, first: tuple[UUID, str], second: tuple[UUID, str]
    ) -> PairedValidationScore:
        # Authorize both runs and resolve their current report digests before every cache lookup.
        a = self.get_evaluation(principal, first[0])
        b = self.get_evaluation(principal, second[0])
        if a.report.sha256 != first[1] or b.report.sha256 != second[1]:
            raise Conflict("The saved validation evaluation changed. Refresh the comparison.")
        score = compare_interval_scores(a.metrics, b.metrics)
        if score.status == "available":
            return score.model_copy(update={"evaluation_ids": (first[0], second[0])})
        return score

    def get_dataset(self, principal: Principal, dataset_id: str) -> DatasetRecord:
        return self.repository.get_dataset(principal, dataset_id)

    @property
    def max_generation_experiments(self) -> int:
        return self.settings.max_generation_experiments

    def list_datasets(
        self,
        principal: Principal,
        *,
        development_only: bool = False,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[DatasetRecord, ...]:
        return self.repository.list_datasets(
            principal, development_only=development_only, limit=limit, offset=offset
        )

    def iter_datasets(
        self,
        principal: Principal,
        *,
        development_only: bool = False,
        limit: int = 100,
        offset: int = 0,
    ) -> Iterator[DatasetRecord]:
        return self.repository.iter_datasets(
            principal, development_only=development_only, limit=limit, offset=offset
        )

    def get_reference_set(self, principal: Principal, reference_set_id: str) -> ReferenceSetRecord:
        return self.repository.get_reference_set(principal, reference_set_id)

    def get_final_reference_metadata(
        self, principal: Principal, reference_set_id: str
    ) -> ReferenceSetRecord:
        record = self.repository.get_reference_set(principal, reference_set_id, allow_test=True)
        if record.references.partition != "test":
            raise NotFound()
        return record

    def list_reference_sets(
        self,
        principal: Principal,
        *,
        dataset_id: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[ReferenceSetRecord, ...]:
        return self.repository.list_reference_sets(
            principal, dataset_id=dataset_id, limit=limit, offset=offset
        )

    def iter_reference_sets(
        self,
        principal: Principal,
        *,
        dataset_id: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Iterator[ReferenceSetRecord]:
        return self.repository.iter_reference_sets(
            principal, dataset_id=dataset_id, limit=limit, offset=offset
        )

    def get_evaluation(self, principal: Principal, run_id: UUID) -> EvaluationRecord:
        return self.repository.get_evaluation(principal, run_id, read_report=self._read_report)

    def get_metrics(
        self, principal: Principal, model_version_id: str = "active"
    ) -> dict[str, JsonValue]:
        model = self.analysis_service.get_model(principal, model_version_id)
        evaluation = self.repository.get_publication_evaluation(
            model.model_version_id, read_report=self._read_report
        )
        return {
            "model_version_id": model.model_version_id,
            "bundle_sha256": model.bundle_sha256,
            "inference_policy_sha256": model.inference_policy_sha256,
            "quality_status": model.quality_status,
            "evaluation_available": evaluation is not None,
            "evaluation_run_id": None if evaluation is None else str(evaluation.run_id),
            "dataset_sha256": None if evaluation is None else evaluation.dataset_sha256,
            "reference_sha256": None if evaluation is None else evaluation.reference_sha256,
            "metrics": None if evaluation is None else evaluation.metrics,
        }

    @staticmethod
    def _import_binding(
        snapshot: SnapshotRecord,
        export: ExportV2,
        declared: SplitGroup | None,
        existing: CatalogBinding | None,
    ) -> CatalogBinding:
        group = _validate_request(
            imported_seed_group, export, declared or (existing.split_group if existing else None)
        )
        if existing is not None:
            if group != existing.split_group:
                raise Conflict("The split group differs from the snapshot's registered group.")
            return existing
        return CatalogBinding(
            snapshot_id=snapshot.snapshot_id,
            source_namespace=content_hash([snapshot.owner_id, snapshot.source_id, snapshot.run_id]),
            split_group=group
            or SplitGroup(
                namespace=content_hash([snapshot.owner_id, snapshot.source_id]),
                group_id=snapshot.run_id,
                seed=None,
            ),
        )

    @staticmethod
    def _sync_request(
        spec: StrictModel, idempotency_key: str | None, request_sha256: RequestDigest | None
    ) -> IntakeRequest | None:
        checksum = request_sha256
        if idempotency_key is not None and checksum is None:
            checksum = content_hash(spec.model_dump(mode="json"))
        return IntakeRequest.optional(idempotency_key, checksum)

    def create_dataset(
        self,
        principal: Principal,
        spec: DatasetSpec,
        *,
        idempotency_key: str | None = None,
        request_sha256: str | None = None,
    ) -> DatasetRecord:
        self._admin(principal)
        spec = _validate_request(DatasetSpec.checked_copy, spec)
        request = self._sync_request(spec, idempotency_key, request_sha256)
        previous = self.repository.find_dataset_replay(principal, request)
        if previous is not None:
            return previous
        if len(spec.members) > self.settings.max_generation_experiments:
            raise CapacityExceeded("Dataset membership exceeds the server experiment limit.")
        members = []
        bindings = []
        inputs = self.repository.catalog_inputs(
            principal, tuple(selection.snapshot_id for selection in spec.members)
        )
        for selection, (snapshot, existing) in zip(spec.members, inputs, strict=True):
            export = self.analysis_service.read_snapshot_export(snapshot)
            binding = self._import_binding(snapshot, export, selection.split_group, existing)
            members.append(binding.member_for_validated_export(export, selection.partition))
            bindings.append(binding)
        record = DatasetRecord(
            dataset_id=spec.dataset_id,
            owner_id=principal.owner_id,
            manifest=_validate_request(lambda: seal_dataset(spec.dataset_id, tuple(members))),
            snapshot_ids=tuple(member.snapshot_id for member in spec.members),
            created_at=datetime.now(UTC),
        )
        return self.repository.add_dataset(
            principal,
            record,
            bindings=tuple(bindings),
            idempotency_key=None if request is None else request.idempotency_key,
            request_sha256=None if request is None else request.digest,
        )

    def import_references(
        self,
        principal: Principal,
        spec: ReferenceImportSpec,
        *,
        idempotency_key: str | None = None,
        request_sha256: RequestDigest | None = None,
    ) -> ReferenceSetRecord:
        self._admin(principal)
        if spec.partition not in {"train", "validation"}:
            raise ServiceError(
                "invalid_data", "Ordinary reference imports require train or validation.", 422
            )
        spec = _validate_request(ReferenceImportSpec.checked_copy, spec)
        request = self._sync_request(spec, idempotency_key, request_sha256)
        previous = self.repository.find_reference_replay(principal, request)
        if previous is not None:
            return previous
        try:
            return self.repository.add_reference_set(
                principal,
                self._human_reference_record(principal, spec),
                idempotency_key=idempotency_key,
                request_sha256=None if request is None else request.request_sha256,
            )
        except ServiceError:
            accepted = self.repository.find_reference_replay(principal, request)
            if accepted is not None:
                return accepted
            raise

    def import_final_references(
        self,
        principal: Principal,
        spec: FinalReferenceImportSpec,
        *,
        idempotency_key: str | None = None,
        request_sha256: RequestDigest | None = None,
    ) -> ReferenceSetRecord:
        """Seal independently supplied final annotations before reservation or exposure."""
        self._admin(principal)
        if spec.partition != "test":
            raise ServiceError(
                "invalid_data", "Final reference imports require the test partition.", 422
            )
        spec = _validate_request(FinalReferenceImportSpec.checked_copy, spec)
        request = self._sync_request(spec, idempotency_key, request_sha256)
        previous = self.repository.find_reference_replay(principal, request, final=True)
        if previous is not None:
            return previous
        try:
            self.repository.check_final_reference_import(principal, spec.dataset_id)
            record = self._human_reference_record(principal, spec)
            return self.repository.add_final_reference_set(
                principal,
                record,
                idempotency_key=None if request is None else request.idempotency_key,
                request_sha256=None if request is None else request.request_sha256,
            )
        except ServiceError:
            # A concurrent request may have committed before reservation made
            # further imports unavailable. Its receipt still replays the result.
            accepted = self.repository.find_reference_replay(principal, request, final=True)
            if accepted is not None:
                return accepted
            raise

    def _human_reference_record(
        self, principal: Principal, spec: ReferenceImportSpec | FinalReferenceImportSpec
    ) -> ReferenceSetRecord:
        self._profile(spec.analysis, spec.analysis_profile_id)
        dataset = self.get_dataset(principal, spec.dataset_id)
        expected = [
            (snapshot_id, member)
            for snapshot_id, member in zip(
                dataset.snapshot_ids, dataset.manifest.members, strict=True
            )
            if member.partition == spec.partition
        ]
        requested = tuple(item.snapshot_id for item in spec.annotations)
        if requested != tuple(identity for identity, _ in expected):
            raise ServiceError(
                "invalid_data", "Human annotations must cover the complete ordered partition.", 422
            )
        members = []
        snapshots = self.analysis_service.repository.get_snapshots(principal, requested)
        for (_, member), item, snapshot in zip(expected, spec.annotations, snapshots, strict=True):
            annotations = item.annotation
            if (
                annotations.reference_kind != "human"
                or annotations.reviewer != spec.reviewer
                or annotations.policy_config != spec.analysis.model_dump(mode="json")
            ):
                raise ServiceError(
                    "invalid_data",
                    "Human annotations must match the supplied reviewer and analysis profile.",
                    422,
                )
            export = self.analysis_service.read_snapshot_export(snapshot)
            _validate_request(self._validate_annotations, export, annotations)
            members.append(create_reference_member(member, annotations))
        references = _validate_request(
            lambda: seal_reference_set(
                ReferencePayload(
                    reference_set_id=spec.reference_set_id,
                    dataset_sha256=dataset.manifest.content_sha256,
                    partition=spec.partition,
                    kind="human",
                    policy="human-directions/1.0",
                    semantics=DirectionSemantics(
                        profile_sha256=analysis_profile_hash(spec.analysis),
                        decoder_version=spec.analysis.decoder_version,
                    ),
                    analysis_profile=spec.analysis,
                    reviewer=spec.reviewer,
                    blind_review=spec.blind_review,
                    independent=spec.independent,
                    members=tuple(members),
                )
            )
        )
        with tempfile.TemporaryDirectory(
            prefix="human-reference-", dir=self.analysis_service.work_root
        ) as temporary:
            reference_key = content_hash([principal.owner_id, spec.reference_set_id])
            files: dict[str, ObjectUpload] = {}
            for reference_member, item in zip(references.members, spec.annotations, strict=True):
                checksum = reference_member.annotations_sha256
                if checksum in files:
                    continue
                data = json_bytes(item.annotation.model_dump(mode="json"))
                if len(data) > MAX_INPUT_BYTES:
                    raise CapacityExceeded("Administrative JSON payload exceeds 16 MiB.")
                path = Path(temporary) / f"{checksum}.json"
                path.write_bytes(data)
                files[checksum] = ObjectUpload(
                    f"references/{reference_key}/{checksum}.json", path, checksum, len(data)
                )
            try:
                receipts = upload_objects(self.analysis_service.store, tuple(files.values()))
            except ObjectCapacityError as exc:
                raise CapacityExceeded("Administrative storage capacity is exhausted.") from exc
        uploaded = {info.sha256: info for info in receipts}
        objects = tuple(
            AnnotationObject(
                source_namespace=record.source_namespace,
                snapshot_id=record.snapshot_id,
                object=uploaded[record.annotations_sha256],
            )
            for record in references.members
        )
        return ReferenceSetRecord(
            dataset_id=dataset.dataset_id,
            owner_id=principal.owner_id,
            references=references,
            annotations=objects,
            created_at=datetime.now(UTC),
        )

    @staticmethod
    def _validate_annotations(export: ExportV2, annotations: DirectionAnnotations) -> None:
        annotations.validate_for(
            SnapshotGrid.from_export(export), export_sha256=export.content_sha256
        )

    def get_reference_annotations(
        self,
        principal: Principal,
        reference_set_id: str,
        *,
        limit: int | None = None,
        offset: int = 0,
    ) -> tuple[DirectionAnnotations, ...]:
        self.repository.database._page(1 if limit is None else limit, offset)
        record = self.get_reference_set(principal, reference_set_id)
        if record.references.partition == "test":
            raise Forbidden("Final reference contents remain sealed.")
        result = []
        end = None if limit is None else offset + limit
        selected = zip(
            record.annotations[offset:end], record.references.members[offset:end], strict=True
        )
        with tempfile.TemporaryDirectory(
            prefix="reference-read-", dir=self.analysis_service.work_root
        ) as temporary:
            path = Path(temporary) / "annotation.json"
            for item, member in selected:
                if item.object.size_bytes > MAX_INPUT_BYTES:
                    raise ObjectIntegrityError("Stored annotation exceeds the input size limit.")
                materialize_object(self.analysis_service.store, item.object, path)
                try:
                    data = path.read_bytes()
                    decode_json(data)
                    annotation = DirectionAnnotations.model_validate_json(data)
                except ValueError as exc:
                    raise ObjectIntegrityError("Stored annotations are invalid.") from exc
                if (
                    not annotation.matches_snapshot(member.snapshot_id, member.export_sha256)
                    or annotation.policy != record.references.policy
                    or annotation.reference_kind != record.references.kind
                    or annotation.reviewer != record.references.reviewer
                    or AnalysisConfig.model_validate(annotation.policy_config)
                    != record.references.analysis_profile
                ):
                    raise ObjectIntegrityError(
                        "Stored annotations differ from their registered reference set."
                    )
                result.append(annotation)
                path.unlink()
        return tuple(result)

    def read_evaluation_report(self, principal: Principal, run_id: UUID) -> dict[str, JsonValue]:
        report = self.repository.evaluation_report_object(principal, run_id)
        return self._read_report(report)

    def _read_report(self, report: ObjectInfo) -> dict[str, JsonValue]:
        if report.size_bytes > MAX_REPORT_BYTES:
            raise ObjectIntegrityError("Stored evaluation report exceeds its size limit.")
        with tempfile.TemporaryDirectory(
            prefix="evaluation-read-", dir=self.analysis_service.work_root
        ) as temporary:
            path = Path(temporary) / "evaluation.json"
            materialize_object(self.analysis_service.store, report, path)
            try:
                document = decode_json(path.read_bytes())
                if not isinstance(document, dict):
                    raise ValueError("Expected an evaluation object.")
                return cast(dict[str, JsonValue], document)
            except ValueError as exc:
                raise ObjectIntegrityError("Stored evaluation report is invalid.") from exc

    def _inputs(
        self, principal: Principal, spec: AdminSpec, root: Path, beat: Callable[[], None]
    ) -> _InputPlan:
        (root / "input").mkdir()
        if isinstance(spec, GenerationSpec):
            return _InputPlan({}, (), None)
        context: dict[str, JsonValue] = {}
        copies: list[tuple[ObjectInfo, Path]] = []
        model = None
        final_grant = None
        if isinstance(spec, EvaluationSpec) and spec.partition == "test":
            if self.authorize_final_evaluation is None or spec.benchmark_id is None:
                raise Forbidden(
                    "Final evaluation requires a current frozen benchmark authorization."
                )
            final_grant = self.authorize_final_evaluation(
                principal, spec.benchmark_id, spec.model_version_id
            )
            if (final_grant.dataset_id, final_grant.reference_set_id) != (
                spec.dataset_id,
                spec.reference_set_id,
            ):
                raise Forbidden("The queued evaluation differs from its frozen benchmark grant.")
            context["final_grant"] = final_grant.model_dump(mode="json")
        if isinstance(spec, (TrainingSpec, EvaluationSpec, ReferenceGenerationSpec)):
            dataset = self.get_dataset(principal, spec.dataset_id)
            context["dataset"] = dataset.model_dump(mode="json")
            partitions = (
                {spec.partition} if not isinstance(spec, TrainingSpec) else {"train", "validation"}
            )
            snapshots: list[JsonValue] = []
            selected = [
                (index, member)
                for index, member in enumerate(dataset.manifest.members)
                if member.partition in partitions
            ]
            records = self.analysis_service.repository.get_snapshots(
                principal, tuple(dataset.snapshot_ids[index] for index, _ in selected)
            )
            for (index, member), snapshot in zip(selected, records, strict=True):
                if (
                    snapshot.snapshot_id != dataset.snapshot_ids[index]
                    or (
                        snapshot.source_id,
                        snapshot.run_id,
                        snapshot.source_snapshot_id,
                        snapshot.content_sha256,
                    )
                    != (member.source_id, member.run_id, member.snapshot_id, member.export_sha256)
                    or (
                        snapshot.instrument_ids
                        and (snapshot.instrument_ids, snapshot.step_count)
                        != (member.instrument_ids, member.step_count)
                    )
                ):
                    raise ObjectIntegrityError(
                        "Stored snapshot differs from its dataset membership."
                    )
                binding = CatalogBinding(
                    snapshot_id=snapshot.snapshot_id,
                    source_namespace=member.source_namespace,
                    split_group=member.split_group,
                )
                path = f"input/snapshot-{index}.json"
                copies.append((snapshot.object, root / path))
                snapshots.append({"binding": binding.model_dump(mode="json"), "path": path})
                beat()
            context["snapshots"] = snapshots
            if isinstance(spec, (TrainingSpec, EvaluationSpec)):
                reference_ids = (
                    (spec.labels_reference_set_id, spec.validation_reference_set_id)
                    if isinstance(spec, TrainingSpec)
                    else (spec.reference_set_id,)
                )
                sets = [
                    self.repository.get_reference_set(
                        principal, identity, allow_test=final_grant is not None
                    )
                    for identity in reference_ids
                ]
                context["reference_sets"] = [item.model_dump(mode="json") for item in sets]
                annotations: list[JsonValue] = []
                for references in sets:
                    if references.dataset_id != dataset.dataset_id:
                        raise ObjectIntegrityError("Stored references belong to another dataset.")
                    validate_reference_membership(dataset.manifest, references.references)
                    if (
                        references.references.partition not in {"train", "validation"}
                        and final_grant is None
                    ):
                        raise Forbidden(
                            "Training and ordinary evaluation cannot materialize final references."
                        )
                    for item in references.annotations:
                        path = f"input/annotation-{len(annotations)}.json"
                        copies.append((item.object, root / path))
                        annotations.append(
                            {
                                "source_namespace": item.source_namespace,
                                "snapshot_id": item.snapshot_id,
                                "path": path,
                            }
                        )
                        beat()
                context["annotations"] = annotations
        if isinstance(spec, (EvaluationSpec, PublicationSpec)):
            model = self.analysis_service.repository.get_model(spec.model_version_id)
            context["model"] = model.model_dump(mode="json")
            beat()
        return _InputPlan(context, tuple(copies), model)

    def _materialize_inputs(
        self, plan: _InputPlan, payload: dict[str, JsonValue], root: Path, beat: Callable[[], None]
    ) -> int:
        model_objects = (
            () if plan.model is None else (plan.model.manifest, *plan.model.members.values())
        )
        if any(info.size_bytes > MAX_INPUT_BYTES for info, _ in plan.copies):
            raise ObjectIntegrityError(
                "A stored snapshot or annotation exceeds the input size limit."
            )
        used = len(json_bytes(payload))
        total = (
            used
            + sum(info.size_bytes for info, _ in plan.copies)
            + sum(info.size_bytes for info in model_objects)
        )
        if total > self.settings.admin_scratch_budget_bytes:
            raise CapacityExceeded(
                "Materialized inputs and request metadata exceed the scratch budget."
            )

        def before_copy(info: ObjectInfo) -> None:
            nonlocal used
            beat()
            if used + info.size_bytes > self.settings.admin_scratch_budget_bytes:
                raise CapacityExceeded("Input materialization exceeds the scratch budget.")
            used += info.size_bytes

        for info, path in plan.copies:
            before_copy(info)
            materialize_object(self.analysis_service.store, info, path, checkpoint=beat)
            beat()
        if plan.model is not None:
            materialize_bundle(
                self.analysis_service.store,
                plan.model,
                root / "input/model",
                before_copy=before_copy,
                checkpoint=beat,
            )
            beat()
        return self.settings.admin_scratch_budget_bytes - total

    def run_admin(self, operation_id: UUID) -> AdminRunRecord | None:
        operation = self.analysis_service.repository.claim_operation(operation_id, queue="admin")
        if operation is None:
            return None
        token = operation.attempt_token
        assert token is not None
        try:
            with (
                AttemptSupervisor(
                    lambda stage: self.analysis_service.repository.heartbeat_operation(
                        operation_id, token, stage
                    ),
                    heartbeat_seconds=self.settings.heartbeat_seconds,
                    time_budget_seconds=self.settings.admin_time_budget_seconds,
                ) as heartbeat,
                tempfile.TemporaryDirectory(
                    prefix=f"admin-{operation_id}-", dir=self.analysis_service.work_root
                ) as temporary,
                ExitStack() as observers,
            ):
                run = self.repository.get_run_internal(operation_id)
                if isinstance(run.spec, ImportedTrainingSpec):
                    raise Conflict("An imported training result cannot be executed by a worker.")
                principal = Principal(
                    owner_id=operation.owner_id, role="admin", token_id=UUID(int=0)
                )
                memory = self.settings.admin_memory_budget_bytes
                threads = 1
                initial_threads = None
                recovery_budget = 0
                if isinstance(run.spec, TrainingSpec):
                    runtime = run.spec.training_runtime
                    descriptor = _validate_request(
                        self.analysis_service.registry.get, run.spec.architecture_id
                    )
                    self._training_budget(run.spec, trains_by_epoch=descriptor.trains_by_epoch)
                    if descriptor.trains_by_epoch:
                        recovery_budget = MAX_CHECKPOINT_BYTES
                    heartbeat.limit_time_budget(runtime.time_budget_seconds)
                    memory = runtime.memory_budget_bytes
                    initial_threads = runtime.threads
                    threads = max(runtime.threads, run.spec.inference_runtime.threads)
                root = Path(temporary)
                beat = heartbeat.poll
                inputs = self._inputs(principal, run.spec, root, beat)
                if inputs.model is not None:
                    if operation.model != ResolvedModel.from_record(inputs.model):
                        raise ObjectIntegrityError("The administrative job's pinned model changed.")
                    validate_registered_model(inputs.model)
                    threads = inputs.model.inference_runtime.threads
                require_thread_budget(threads)
                payload: dict[str, JsonValue] = {
                    "spec": run.spec.model_dump(mode="json"),
                    "run_id": str(run.run_id),
                    "owner_id": principal.owner_id,
                    "inputs": inputs.context,
                }
                if isinstance(run.spec, TrainingSpec) and run.spec.measure_warm_inference:
                    # The isolated child shares the supervisor's monotonic clock.
                    payload["training_deadline"] = heartbeat.deadline
                if recovery_budget:
                    payload["recovery_bytes"] = recovery_budget
                remaining_space = self._materialize_inputs(inputs, payload, root, beat)
                beat()
                heartbeat.check("administrative-computation")
                if isinstance(run.spec, TrainingSpec):
                    checkpoints = self.repository.checkpoints
                    relay = CheckpointRelay(root, partial(checkpoints.save, operation_id, token))
                    if recovery_budget:
                        # Allow for the incoming checkpoint, the current one and its
                        # atomic replacement. Keep at least half the space for outputs.
                        recovery_budget = min(recovery_budget, remaining_space // 6)
                        payload["recovery_bytes"] = recovery_budget
                    if operation.attempt > 1 and recovery_budget:
                        saved = checkpoints.load(operation_id, token)
                        if saved and len(saved) <= recovery_budget:
                            relay.stage(saved)
                        del saved
                        beat()
                    observers.enter_context(
                        relay_training_progress(
                            root,
                            operation_id,
                            partial(self.repository.append_training_progress, operation_id, token),
                            checkpoint=relay.flush if recovery_budget else None,
                        )
                    )
                remaining = heartbeat.remaining_seconds
                result = supervise_child(
                    payload,
                    root,
                    limits=ChildLimits(
                        remaining,
                        memory,
                        self.settings.admin_scratch_budget_bytes,
                        threads,
                        initial_threads=initial_threads,
                    ),
                    heartbeat=beat,
                )
                heartbeat.check("committing")
                return AdminResultCommitter(
                    analysis_service=self.analysis_service,
                    repository=self.repository,
                    run=run,
                    principal=principal,
                    root=root,
                    input_files=inputs.copies,
                    heartbeat=beat,
                ).commit(result)
        except StaleAttempt:
            return self.repository.get_run_internal(operation_id)
        except Exception as exc:
            if isinstance(exc, ComputationFailure):
                failure = exc.failure
            elif isinstance(exc, CapacityExceeded):
                failure = OperationFailure(code="capacity_limit", message=exc.message[:1024])
            elif (resource_error := resource_failure(exc)) is not None:
                failure = resource_error
            elif isinstance(exc, ObjectIntegrityError):
                failure = OperationFailure(
                    code="incompatible_artifact",
                    message="A stored object failed integrity verification.",
                )
            elif isinstance(exc, ServiceError):
                failure = OperationFailure(
                    code="unsupported_configuration"
                    if exc.code in {"unsupported_configuration", "forbidden"}
                    else "invalid_data",
                    message=exc.message[:1024],
                )
            elif isinstance(exc, ValueError):
                failure = OperationFailure(
                    code="invalid_data",
                    message="Administrative data or artifact validation failed.",
                )
            else:
                failure = OperationFailure(
                    code="infrastructure_failure",
                    message="The administrative worker could not complete its attempt.",
                    retryable=isinstance(
                        exc,
                        (
                            OSError,
                            psycopg.OperationalError,
                            psycopg.InterfaceError,
                            psycopg.errors.SerializationFailure,
                            psycopg.errors.DeadlockDetected,
                        ),
                    ),
                )
            with suppress(StaleAttempt):
                self.analysis_service.repository.fail_operation(operation_id, token, failure)
            return self.repository.get_run_internal(operation_id)

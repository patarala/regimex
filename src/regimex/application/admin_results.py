"""Validate child artifacts and commit them under the original administrative attempt."""

import hashlib
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID

from pydantic import JsonValue, TypeAdapter

from regimex.admin_contracts import (
    AdminRunRecord,
    AnnotationObject,
    CatalogBinding,
    DatasetRecord,
    EvaluationRecord,
    EvaluationSpec,
    GenerationSpec,
    ReferenceGenerationSpec,
    ReferenceSetRecord,
    TrainingSpec,
)
from regimex.application.generation import (
    GeneratedSource,
    generated_snapshot_id,
    verify_generation_provenance,
)
from regimex.application.scratch import private_computation_file
from regimex.application.service import AnalysisService
from regimex.application.training_metrics import build_training_metrics
from regimex.contracts import MAX_INPUT_BYTES, StrictModel
from regimex.data_catalog import (
    ReferenceMember,
    SnapshotMember,
    SourceSnapshot,
    content_hash,
    member_from_validated_snapshot,
    validate_reference_membership,
)
from regimex.directions import (
    DIRECTION_NAMES,
    AnalysisConfig,
    DirectionAnnotations,
)
from regimex.exports import SnapshotGrid, parse_export_v2, parse_snapshot_upload
from regimex.infrastructure.object_store import ObjectInfo
from regimex.market_identity import DRIFT_SOURCE_ID
from regimex.model_bundles import verify_bundle_manifest, verify_model_bundle
from regimex.model_registry import configured_parameter_count
from regimex.paired_scores import IntervalEvidence
from regimex.report_contracts import MAX_REPORT_BYTES
from regimex.score_contracts import reference_grid_sha256
from regimex.service_contracts import CapacityExceeded, ModelRecord, Principal, SnapshotRecord
from regimex.storage import json_bytes, read_file

_METRICS = TypeAdapter(dict[str, JsonValue])

if TYPE_CHECKING:
    from regimex.infrastructure.admin_repository import AdminRepository


def _model[T: StrictModel](value: object, model: type[T]) -> T:
    return model.model_validate_json(json_bytes(value))


def _dict(value: JsonValue) -> dict[str, JsonValue]:
    if not isinstance(value, dict):
        raise ValueError("expected a computation result object")
    return value


def _list(value: JsonValue) -> list[JsonValue]:
    if not isinstance(value, list):
        raise ValueError("expected a computation result list")
    return value


def _result_path(root: Path, value: JsonValue) -> Path:
    return private_computation_file(root, value, directory="output")


@dataclass(frozen=True, slots=True)
class _VerifiedSnapshot:
    binding: CatalogBinding
    path: Path
    sha256: str


@dataclass(frozen=True, slots=True)
class AdminResultCommitter:
    """Keep verified object uploads separate from the transactional visibility boundary.

    Each instance belongs to one claimed attempt. Repository completion methods
    recheck its fence and resource identities in the same transaction as the commit.
    """

    analysis_service: AnalysisService
    repository: AdminRepository
    run: AdminRunRecord
    principal: Principal
    root: Path
    input_files: tuple[tuple[ObjectInfo, Path], ...]
    heartbeat: Callable[[], None]

    @property
    def _token(self) -> UUID:
        token = self.run.operation.attempt_token
        assert token is not None
        return token

    @property
    def _prefix(self) -> str:
        return f"admin/{self.run.run_id}/{self._token}"

    def _read_input(self, info: ObjectInfo, path: Path) -> bytes:
        # A child can modify its local inputs. Recheck the copy against the original object.
        self.heartbeat()
        local = private_computation_file(
            self.root, str(path.relative_to(self.root)), directory="input"
        )
        data = read_file(local, MAX_INPUT_BYTES)
        if len(data) != info.size_bytes or hashlib.sha256(data).hexdigest() != info.sha256:
            raise ValueError("Materialized input differs from its registered bytes.")
        return data

    def commit(self, result: dict[str, JsonValue]) -> AdminRunRecord:
        spec = self.run.spec
        if isinstance(spec, GenerationSpec):
            return self._generation(spec, result)
        if isinstance(spec, ReferenceGenerationSpec):
            return self._references(spec, result)
        if isinstance(spec, TrainingSpec):
            return self._training(spec, result)
        if isinstance(spec, EvaluationSpec):
            return self._evaluation(spec, result)
        if result.keys() != {"verified"} or result["verified"] is not True:
            raise ValueError("publication requires a successful saved-model verification")
        self.heartbeat()
        return self.repository.complete_publication(self.run.run_id, self._token)

    def _verify_snapshot(
        self, spec: GenerationSpec, raw: JsonValue, member: SnapshotMember, source: GeneratedSource
    ) -> _VerifiedSnapshot:
        self.heartbeat()
        owner = self.principal.owner_id
        item = _dict(raw)
        binding = _model(item["binding"], CatalogBinding)
        path = _result_path(self.root, item["path"])
        data = read_file(path, MAX_INPUT_BYTES)
        export, canonical = parse_snapshot_upload(data)
        # Retries must reuse the same storage key and quota reservation.
        if data != canonical:
            raise ValueError("Generated snapshots require canonical export bytes.")
        # Bind the upload to the bytes just validated, even if the file changes.
        object_sha256 = hashlib.sha256(data).hexdigest()
        del data, canonical
        if (
            item.get("snapshot_id") != str(binding.snapshot_id)
            or binding.snapshot_id != generated_snapshot_id(owner, export.source.run_id)
            or binding.source_namespace
            != content_hash([owner, export.source.source_id, export.source.run_id])
        ):
            raise ValueError("Generated snapshot binding differs from its source run.")
        if export.time_grid.step_count != spec.plan.step_count:
            raise ValueError("Generated snapshot differs from the requested time grid.")
        expected_version: str | None = spec.saved_generator_version
        if (
            export.source.source_id == DRIFT_SOURCE_ID
            and spec.plan.population == "exchange_and_drift"
        ):
            expected_version = spec.drift_generator_version
        elif export.source.source_id != "regimex-exchange":
            raise ValueError("Generated snapshot uses an unexpected source generator.")
        if (
            export.source.source_version != expected_version
            or export.producer.version != expected_version
            or export.producer.name != export.source.source_id
        ):
            raise ValueError("generated snapshot differs from its pinned generator version")
        source.check_export(export)
        if (
            member_from_validated_snapshot(
                SourceSnapshot(
                    source_namespace=binding.source_namespace,
                    split_group=binding.split_group,
                    export=export,
                ),
                member.partition,
            )
            != member
        ):
            raise ValueError("generated snapshot differs from sealed dataset membership")
        return _VerifiedSnapshot(binding, path, object_sha256)

    def _generation(self, spec: GenerationSpec, result: dict[str, JsonValue]) -> AdminRunRecord:
        from regimex.data_catalog import DatasetManifest

        manifest = _model(result["manifest"], DatasetManifest)
        entries = _list(result["snapshots"])
        if (
            manifest.dataset_id != spec.dataset_id
            or len(entries) != spec.plan.experiment_count
            or len(manifest.members) != len(entries)
        ):
            raise ValueError("generation output identity or experiment count differs")
        # Reject a mismatched receipt before any of the snapshots consume storage quota.
        owner = self.principal.owner_id
        provenance_path = _result_path(self.root, result["provenance_path"])
        size = provenance_path.stat().st_size
        if size > self.analysis_service.store.max_object_bytes:
            raise CapacityExceeded("Generation provenance exceeds the object size limit.")
        data = read_file(provenance_path, size)
        sources = verify_generation_provenance(
            data, spec, manifest, owner, result.get("assignment_sha256")
        )
        provenance_sha256 = hashlib.sha256(data).hexdigest()
        del data
        # Reject malformed batches before reserving quota. Keep only the upload
        # identity and digest so large datasets need just one export in memory.
        files = [
            self._verify_snapshot(spec, raw, member, source)
            for raw, member, source in zip(entries, manifest.members, sources, strict=True)
        ]
        snapshots = []
        bindings = []
        for upload, member in zip(files, manifest.members, strict=True):
            binding = upload.binding
            self.heartbeat()
            info = self.analysis_service.store_generated_snapshot(
                self.principal.owner_id,
                binding.snapshot_id,
                member,
                upload.path,
                expected_sha256=upload.sha256,
                checkpoint=self.heartbeat,
            )
            snapshots.append(
                SnapshotRecord(
                    snapshot_id=binding.snapshot_id,
                    owner_id=self.principal.owner_id,
                    source_id=member.source_id,
                    run_id=member.run_id,
                    source_snapshot_id=member.snapshot_id,
                    content_sha256=member.export_sha256,
                    object=info,
                    created_at=datetime.now(UTC),
                    instrument_ids=member.instrument_ids,
                    step_count=member.step_count,
                )
            )
            bindings.append(binding)
            self.heartbeat()
        provenance = self.analysis_service.store.put(
            f"{self._prefix}/generation-provenance.json",
            provenance_path,
            expected_sha256=provenance_sha256,
            checkpoint=self.heartbeat,
        )
        dataset = DatasetRecord(
            dataset_id=spec.dataset_id,
            owner_id=self.principal.owner_id,
            manifest=manifest,
            snapshot_ids=tuple(item.snapshot_id for item in snapshots),
            generation=spec,
            generation_provenance=provenance,
            created_at=datetime.now(UTC),
        )
        self.heartbeat()
        return self.repository.complete_generation(
            self.run.run_id,
            self._token,
            dataset=dataset,
            snapshots=tuple(snapshots),
            bindings=tuple(bindings),
        )

    def _verify_annotation(
        self,
        spec: ReferenceGenerationSpec,
        raw: JsonValue,
        member: ReferenceMember,
        snapshot: tuple[ObjectInfo, Path],
    ) -> Path:
        item = _dict(raw)
        path = _result_path(self.root, item["path"])
        data = read_file(path, MAX_INPUT_BYTES)
        annotations = DirectionAnnotations.model_validate_json(data)
        if (
            item.get("source_namespace") != member.source_namespace
            or item.get("snapshot_id") != member.snapshot_id
            or not annotations.matches_snapshot(member.snapshot_id, member.export_sha256)
            or AnalysisConfig.model_validate(annotations.policy_config) != spec.analysis
            or annotations.policy != spec.saved_policy
            or data != json_bytes(annotations.model_dump(mode="json"))
            or hashlib.sha256(data).hexdigest() != member.annotations_sha256
        ):
            raise ValueError("generated annotation differs from its sealed reference identity")
        del data
        export = parse_export_v2(self._read_input(*snapshot))
        if export.content_sha256 != member.export_sha256:
            raise ValueError("Reference snapshot differs from its dataset member.")
        annotations.validate_for(SnapshotGrid.from_export(export))
        self.heartbeat()
        return path

    def _references(
        self, spec: ReferenceGenerationSpec, result: dict[str, JsonValue]
    ) -> AdminRunRecord:
        from regimex.data_catalog import ReferenceSet

        references = _model(result["references"], ReferenceSet)
        dataset = self.repository.get_dataset(self.principal, spec.dataset_id)
        validate_reference_membership(dataset.manifest, references)
        if (
            references.reference_set_id != spec.reference_set_id
            or references.partition != spec.partition
            or references.analysis_profile != spec.analysis
            or references.semantics.decoder_version != spec.analysis.decoder_version
            or references.kind != "automatic"
            or references.policy != spec.saved_policy
        ):
            raise ValueError("generated references differ from the immutable request")
        documents = _list(result["annotations"])
        if len(documents) != len(references.members) or len(documents) != len(self.input_files):
            raise ValueError("generated references do not cover their complete partition")
        # Validate the entire partition before reserving quota for its first object.
        paths = [
            self._verify_annotation(spec, raw, member, snapshot)
            for raw, member, snapshot in zip(
                documents, references.members, self.input_files, strict=True
            )
        ]
        objects = []
        for index, (path, reference_member) in enumerate(
            zip(paths, references.members, strict=True)
        ):
            info = self.analysis_service.store.put(
                f"{self._prefix}/annotation-{index}.json",
                path,
                expected_sha256=reference_member.annotations_sha256,
                checkpoint=self.heartbeat,
            )
            objects.append(
                AnnotationObject(
                    source_namespace=reference_member.source_namespace,
                    snapshot_id=reference_member.snapshot_id,
                    object=info,
                )
            )
            self.heartbeat()
        record = ReferenceSetRecord(
            dataset_id=dataset.dataset_id,
            owner_id=self.principal.owner_id,
            references=references,
            annotations=tuple(objects),
            created_at=datetime.now(UTC),
        )
        self.heartbeat()
        return self.repository.complete_reference(self.run.run_id, self._token, record)

    def _training(self, spec: TrainingSpec, result: dict[str, JsonValue]) -> AdminRunRecord:
        from regimex.application.training import CandidateTrainingResult

        candidate = _model(result["candidate"], CandidateTrainingResult)
        bundle_root = _result_path(self.root, "output/bundle/manifest.json").parent
        descriptor = self.analysis_service.registry.get(spec.architecture_id)
        bundle_manifest = verify_model_bundle(
            bundle_root,
            manifest_sha256=candidate.manifest_sha256,
            architecture_id=spec.architecture_id,
            implementation_version=descriptor.implementation_version,
        )
        dataset = self.repository.get_dataset(self.principal, spec.dataset_id)
        train_refs = self.repository.get_reference_set(self.principal, spec.labels_reference_set_id)
        validation_refs = self.repository.get_reference_set(
            self.principal, spec.validation_reference_set_id
        )
        evidence = bundle_manifest.training
        if (
            candidate.dataset_sha256 != dataset.manifest.content_sha256
            or candidate.validation_reference_sha256 != validation_refs.references.content_sha256
            or candidate.training_runtime != spec.training_runtime
            or candidate.verification_runtime != spec.inference_runtime
            or evidence.seeds != spec.policy.seeds
            or evidence.split_manifest_sha256 != dataset.manifest.split_manifest_sha256
            or evidence.labels != train_refs.references.identity()
            or evidence.validation_references != validation_refs.references.identity()
            or evidence.validation_population_sha256 != dataset.manifest.content_sha256
            or bundle_manifest.analysis_profile != spec.analysis_profile_id
            or not bundle_manifest.matches_analysis(validation_refs.references.analysis_profile)
            or bundle_manifest.decoder_version
            != validation_refs.references.semantics.decoder_version
            or bundle_manifest.model_version_id != spec.model_version_id
            or (
                bundle_manifest.training.mixed_validation.protocol
                if bundle_manifest.training.mixed_validation
                else None
            )
            != spec.selection_protocol
            or candidate.validation_segment_macro_f1
            != bundle_manifest.training.validation_segment_macro_f1
            or candidate.model_version_id != bundle_manifest.model_version_id
            or candidate.architecture_id != bundle_manifest.architecture_id
            or bundle_manifest.training.dataset_sha256 != dataset.manifest.content_sha256
            or bundle_manifest.training.run_id != str(self.run.run_id)
        ):
            raise ValueError("candidate bundle provenance differs from the training operation")
        row_counts = {"train": 0, "validation": 0}
        for member in dataset.manifest.members:
            if member.partition in row_counts:
                row_counts[member.partition] += member.step_count * len(member.instrument_ids)
        if (candidate.fit_statistics.train_rows, candidate.fit_statistics.validation_rows) != (
            row_counts["train"],
            row_counts["validation"],
        ):
            raise ValueError(
                "Candidate row counts differ from the training and validation partitions."
            )
        metrics = build_training_metrics(
            spec,
            bundle_manifest,
            read_history=lambda member: (bundle_root / member.path).read_bytes(),
        )
        manifest_object = self.analysis_service.store.put(
            f"{self._prefix}/bundle/manifest.json",
            bundle_root / "manifest.json",
            expected_sha256=candidate.manifest_sha256,
            checkpoint=self.heartbeat,
        )
        members = {}
        for bundle_member in bundle_manifest.members:
            members[bundle_member.path] = self.analysis_service.store.put(
                f"{self._prefix}/bundle/{bundle_member.path}",
                bundle_root / bundle_member.path,
                expected_sha256=bundle_member.sha256,
                checkpoint=self.heartbeat,
            )
            self.heartbeat()
        model = ModelRecord(
            model_version_id=spec.model_version_id,
            architecture_id=bundle_manifest.architecture_id,
            bundle_sha256=candidate.manifest_sha256,
            manifest=manifest_object,
            members=members,
            inference_runtime=spec.inference_runtime,
            inference_policy_sha256=spec.inference_runtime.policy_sha256,
            created_at=datetime.now(UTC),
        )
        self.heartbeat()
        return self.repository.complete_training(
            self.run.run_id,
            self._token,
            model,
            metrics=metrics,
            fit_statistics=candidate.fit_statistics,
            trainable_parameters=configured_parameter_count(spec.architecture_id, spec.parameters),
        )

    def _verify_evaluation_references(
        self,
        metrics: dict[str, JsonValue],
        members: list[SnapshotMember],
        references: ReferenceSetRecord,
        *,
        mixed: bool,
    ) -> None:
        # Comparisons pair experiments by these IDs, grids and per-class reference counts.
        evidence = IntervalEvidence.model_validate(metrics)
        if (
            evidence.segment_macro_f1 is None
            or evidence.segment_metrics.macro_f1 is None
            or evidence.segment_metrics.per_class is None
            or any(row.segment_macro_f1 is None for row in evidence.experiment_statistics)
        ):
            raise ValueError("Evaluation report is missing interval scores.")
        if (evidence.mixed_interval_scores is not None) != mixed or (
            "equal_source_macro_f1" in metrics
        ) != mixed:
            raise ValueError("Evaluation scores differ from the requested protocol.")
        rows = {row.experiment_id: row for row in evidence.experiment_statistics}
        paths = dict(self.input_files)
        for member, annotation in zip(members, references.annotations, strict=True):
            row = rows.get(content_hash([member.source_namespace, member.snapshot_id]))
            path = paths.get(annotation.object)
            source = None
            if mixed:
                source = "known_direction" if member.source_id == DRIFT_SOURCE_ID else "simulator"
            if path is None or row is None or row.reference_source != source:
                raise ValueError("Evaluation experiments differ from the requested partition.")
            intervals = DirectionAnnotations.model_validate_json(
                self._read_input(annotation.object, path)
            ).intervals
            grid = reference_grid_sha256(
                (name, member.step_count, [i for i in intervals if i.instrument_id == name])
                for name in member.instrument_ids
            )
            support = Counter(i.direction.value for i in intervals if i.direction is not None)
            if row.reference_grid_sha256 != grid or row.reference_support != tuple(
                support[name] for name in DIRECTION_NAMES
            ):
                raise ValueError("Evaluation intervals differ from the sealed reference set.")

    def _evaluation(self, spec: EvaluationSpec, result: dict[str, JsonValue]) -> AdminRunRecord:
        model = self.analysis_service.repository.get_model(spec.model_version_id)
        dataset = self.repository.get_dataset(self.principal, spec.dataset_id)
        reference_record = self.repository.get_reference_set(
            self.principal, spec.reference_set_id, allow_test=spec.partition == "test"
        )
        references = reference_record.references
        manifest = verify_bundle_manifest(
            self.root / "input/model", manifest_sha256=model.bundle_sha256
        )
        training = manifest.training
        if (
            manifest.model_version_id != model.model_version_id
            or manifest.architecture_id != model.architecture_id
            or manifest.analysis_profile_sha256 != references.semantics.profile_sha256
            or manifest.decoder_version != references.semantics.decoder_version
            or (
                spec.partition == "validation"
                and training.validation_population_sha256 != dataset.manifest.content_sha256
            )
        ):
            raise ValueError("Evaluation inputs differ from the pinned model.")
        report_path = _result_path(self.root, result["report_path"])
        with report_path.open("rb") as stream:
            data = stream.read(MAX_REPORT_BYTES + 1)
        if len(data) > MAX_REPORT_BYTES:
            raise CapacityExceeded(f"Evaluation report must not exceed {MAX_REPORT_BYTES} bytes.")
        expected = result["report_sha256"]
        if not isinstance(expected, str):
            raise ValueError("Missing evaluation report digest.")
        metrics = _METRICS.validate_json(data, strict=True)
        del data
        if content_hash(metrics) != expected:
            raise ValueError("Evaluation report differs from the computed metrics.")
        members = [
            member for member in dataset.manifest.members if member.partition == spec.partition
        ]
        equal_source = spec.mixed_protocol is not None and (
            training.mixed_validation is not None or spec.imported_selection_protocol is not None
        )
        expected_identity = {
            "scope": "fixed_model_validation"
            if spec.partition == "validation"
            else "controlled_final_benchmark",
            "benchmark_id": spec.benchmark_id,
            "model_version_id": model.model_version_id,
            "bundle_sha256": model.bundle_sha256,
            "dataset_sha256": dataset.manifest.content_sha256,
            "experiment_count": len(members),
            "instrument_sequence_count": sum(len(m.instrument_ids) for m in members),
            "observed_step_count": sum(m.step_count * len(m.instrument_ids) for m in members),
            "reference_sha256": references.content_sha256,
            "reference_policy": references.policy,
            "reference_kind": references.kind,
            "independent": references.independent,
            "blind_review": references.blind_review,
            "training_reference_kind": training.labels.kind,
            "training_reference_policy": training.labels.policy,
            "training_reference_sha256": training.labels.content_sha256,
            "validation_selection_reference_sha256": training.validation_references.content_sha256,
            "analysis_profile_sha256": manifest.analysis_profile_sha256,
            "decoder_version": manifest.decoder_version,
            "inference_runtime": model.inference_runtime.model_dump(mode="json"),
            "quality_status": model.quality_status,
            "primary_metric": "equal_source_macro_f1" if equal_source else "segment_macro_f1",
        }
        # JSON distinguishes review flags from 0/1 and binds the exact runtime numbers.
        reported = {key: metrics[key] for key in expected_identity if key in metrics}
        if json_bytes(reported) != json_bytes(expected_identity):
            raise ValueError("Evaluation report provenance differs from the requested evaluation.")
        if spec.partition != "validation" and "validation_examples" in metrics:
            raise ValueError("only validation reports can contain missed interval examples")
        self._verify_evaluation_references(
            metrics, members, reference_record, mixed=spec.mixed_protocol is not None
        )
        self.heartbeat()
        info = self.analysis_service.store.put(
            f"{self._prefix}/evaluation.json",
            report_path,
            expected_sha256=expected,
            checkpoint=self.heartbeat,
        )
        # Published models expose summary metrics to other users. Price windows and
        # reference intervals belong only in the owner's verified evaluation artifact.
        evaluation = EvaluationRecord(
            run_id=self.run.run_id,
            owner_id=self.principal.owner_id,
            model_version_id=model.model_version_id,
            bundle_sha256=model.bundle_sha256,
            inference_policy_sha256=model.inference_policy_sha256,
            dataset_id=dataset.dataset_id,
            dataset_sha256=dataset.manifest.content_sha256,
            reference_set_id=references.reference_set_id,
            reference_sha256=references.content_sha256,
            partition=spec.partition,
            report=info,
            metrics={key: value for key, value in metrics.items() if key != "validation_examples"},
            created_at=datetime.now(UTC),
        )
        self.heartbeat()
        return self.repository.complete_evaluation(self.run.run_id, self._token, evaluation)

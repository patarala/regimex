"""Backend-independent envelope and integrity checks, before any weight codec runs.

An accepted envelope authenticates recorded bytes and metadata. It does not
establish that weights, preprocessing, or settings form a usable model; every
backend must validate its codec and scientific invariants before inference.
"""

import errno
import hashlib
import os
import stat
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from fractions import Fraction
from itertools import chain
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal, Self

from pydantic import BaseModel, Field, model_validator

from regimex.contracts import Identifier, Seed, StrictModel
from regimex.directions import AnalysisConfig, is_mixed_direction_policy
from regimex.json_input import decode_json
from regimex.mixed_scores import MixedIntervalScores
from regimex.model_registry import canonical_architecture_id
from regimex.operations import Sha256
from regimex.storage import content_hash

BundleRole = Literal["configuration", "preprocessing", "weights", "validation", "history"]
REQUIRED_ROLES = frozenset({"configuration", "preprocessing", "weights", "validation", "history"})
MAX_BUNDLE_MANIFEST_BYTES = 256 * 1024


class BundleIntegrityError(ValueError):
    """The materialized files differ from their committed bytes or layout."""


class BundleMember(StrictModel):
    path: Annotated[str, Field(min_length=1, max_length=256)]
    role: BundleRole
    size_bytes: Annotated[int, Field(ge=1, le=512 * 1024 * 1024)]
    sha256: Sha256

    @model_validator(mode="after")
    def safe_relative_path(self) -> Self:
        if (
            self.path == "manifest.json"
            or "\\" in self.path
            or ":" in self.path
            or "\x00" in self.path
            or PurePosixPath(self.path).is_absolute()
            or any(part in {"", ".", ".."} for part in self.path.split("/"))
        ):
            raise ValueError("bundle member must have a safe relative POSIX path")
        return self


class ReferenceIdentity(StrictModel):
    reference_set_id: Identifier
    kind: Literal["automatic", "human"]
    policy: Identifier
    content_sha256: Sha256
    direction_semantics_sha256: Sha256


class AdditionalTrainingSource(StrictModel):
    """Bind a supplemental labeled population and its contribution to the fit."""

    source_id: Identifier
    exports_sha256: Sha256
    references_sha256: Sha256
    recipe_sha256: Sha256
    manifest_sha256: Sha256
    experiment_count: Annotated[int, Field(gt=0)]
    classified_steps: Annotated[int, Field(gt=0)]
    weight_fraction: Annotated[float, Field(gt=0, lt=1)]


class ParentModelEvidence(StrictModel):
    """Preserve the fitted population of a model reused in a derived bundle."""

    model_version_id: Identifier
    manifest_sha256: Sha256
    dataset_sha256: Sha256
    split_manifest_sha256: Sha256
    labels: ReferenceIdentity
    validation_references: ReferenceIdentity
    additional_dataset_hashes: tuple[Sha256, ...] = Field(
        default=(), exclude_if=lambda values: not values
    )
    # An older parent record can name additional datasets without identifying their labels.
    additional_training_reference_hashes: tuple[Sha256, ...] | None = Field(
        default=None, exclude_if=lambda values: values is None
    )
    parent_models: tuple[ParentModelEvidence, ...] = Field(
        default=(), exclude_if=lambda models: not models
    )

    @classmethod
    def from_bundle(cls, bundle: ModelBundle, manifest_sha256: str) -> Self:
        training = bundle.training
        additional_datasets = tuple(
            h for h in training.training_dataset_hashes if h != training.dataset_sha256
        )
        return cls(
            model_version_id=bundle.model_version_id,
            manifest_sha256=manifest_sha256,
            dataset_sha256=training.dataset_sha256,
            split_manifest_sha256=training.split_manifest_sha256,
            labels=training.labels,
            validation_references=training.validation_references,
            additional_dataset_hashes=additional_datasets,
            additional_training_reference_hashes=(
                tuple(s.references_sha256 for s in training.additional_training_sources)
                if additional_datasets
                else None
            ),
            parent_models=training.parent_models,
        )


class CheckpointMetrics(StrictModel):
    """Decoded validation measurements in training histories and live progress."""

    validation_segment_macro_f1: float | None = Field(default=None, ge=0, le=1)
    validation_interval_agreement: float | None = Field(
        default=None, ge=0, le=1, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def agreement_requires_scoring(self) -> Self:
        if (
            self.validation_interval_agreement is not None
            and self.validation_segment_macro_f1 is None
        ):
            raise ValueError("interval agreement requires a scored validation checkpoint")
        return self


class CheckpointScores(CheckpointMetrics):
    validation_segment_macro_f1: float = Field(ge=0, le=1)


type RepeatStopReason = Literal["early_stopping", "epoch_limit", "update_limit"]


class RepeatOutcome(StrictModel):
    """A repeat's final step and earliest best-scoring checkpoint."""

    seed: Seed
    step: Annotated[int, Field(ge=1)]
    reason: RepeatStopReason
    best_step: int | None = Field(default=None, ge=1, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def checkpoint_was_reached(self) -> Self:
        if self.best_step is not None and self.best_step > self.step:
            raise ValueError("the best checkpoint must precede or equal the final step")
        return self


class TrainingEvidence(StrictModel):
    run_id: Identifier
    dataset_sha256: Sha256
    split_manifest_sha256: Sha256
    labels: ReferenceIdentity
    validation_references: ReferenceIdentity
    validation_dataset_sha256: Sha256 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    seeds: Annotated[tuple[Seed, ...], Field(min_length=1)]
    selected_seed: Seed
    mixed_validation: MixedIntervalScores | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    selection_metric: Literal["decoded_segment_macro_f1/iou-0.50"]
    validation_segment_macro_f1: Annotated[float, Field(ge=0, le=1)]
    repeat_outcomes: tuple[RepeatOutcome, ...] = Field(
        default=(), exclude_if=lambda values: not values
    )
    additional_training_sources: tuple[AdditionalTrainingSource, ...] = Field(
        default=(), exclude_if=lambda sources: not sources
    )

    parent_models: tuple[ParentModelEvidence, ...] = Field(
        default=(), exclude_if=lambda models: not models
    )

    @property
    def validation_population_sha256(self) -> str:
        """Imported fits can validate on a separately registered dataset."""
        return self.validation_dataset_sha256 or self.dataset_sha256

    def iter_parent_models(self) -> Iterator[ParentModelEvidence]:
        pending = list(reversed(self.parent_models))
        while pending:
            parent = pending.pop()
            yield parent
            pending.extend(reversed(parent.parent_models))

    @property
    def training_dataset_hashes(self) -> tuple[str, ...]:
        datasets = [
            self.dataset_sha256,
            *(s.exports_sha256 for s in self.additional_training_sources),
        ]
        if self.validation_dataset_sha256:
            datasets.append(self.validation_dataset_sha256)
        for parent in self.iter_parent_models():
            datasets.extend((parent.dataset_sha256, *parent.additional_dataset_hashes))
        return tuple(dict.fromkeys(datasets))

    @model_validator(mode="after")
    def compatible_references(self) -> Self:
        if self.mixed_validation and (
            self.mixed_validation.equal_source_macro_f1 != self.validation_segment_macro_f1
            or self.validation_references.kind != "automatic"
            or not is_mixed_direction_policy(self.validation_references.policy)
        ):
            raise ValueError(
                "Mixed validation scores must reproduce the selected checkpoint score."
            )
        sources = [
            self.dataset_sha256,
            *(s.exports_sha256 for s in self.additional_training_sources),
        ]
        if len(set(sources)) != len(sources):
            raise ValueError("each training dataset must have a unique identity")
        if len({parent.manifest_sha256 for parent in self.parent_models}) != len(
            self.parent_models
        ):
            raise ValueError("each parent model must have a unique manifest")
        reference_identities: dict[str, ReferenceIdentity] = {}
        parents_by_digest: dict[str, ParentModelEvidence] = {}
        lineage: Iterable[TrainingEvidence | ParentModelEvidence] = chain(
            (self,), self.iter_parent_models()
        )
        for record in lineage:
            for identity in (record.labels, record.validation_references):
                if reference_identities.setdefault(identity.content_sha256, identity) != identity:
                    raise ValueError(
                        "A reference digest cannot identify conflicting annotation metadata"
                    )
            if not isinstance(record, ParentModelEvidence):
                continue
            parent = record
            if len({model.manifest_sha256 for model in parent.parent_models}) != len(
                parent.parent_models
            ):
                raise ValueError("Repeated immediate parent in the recorded model ancestry")
            if (
                parent.labels.direction_semantics_sha256
                != parent.validation_references.direction_semantics_sha256
            ):
                raise ValueError(
                    "A parent model cannot have incompatible training and validation semantics"
                )
            if parents_by_digest.setdefault(parent.manifest_sha256, parent) != parent:
                raise ValueError("a parent manifest cannot identify conflicting training evidence")
        if sum(Fraction(str(s.weight_fraction)) for s in self.additional_training_sources) >= 1:
            raise ValueError(
                "additional training sources must leave weight for the primary dataset"
            )
        if len(set(self.seeds)) != len(self.seeds) or self.selected_seed not in self.seeds:
            raise ValueError("selected seed must belong to a unique recorded search")
        if self.repeat_outcomes and (
            tuple(outcome.seed for outcome in self.repeat_outcomes) != self.seeds
            or any(outcome.best_step is None for outcome in self.repeat_outcomes)
        ):
            raise ValueError(
                "repeat outcomes must record a best checkpoint for every seed in order"
            )
        if (
            self.labels.direction_semantics_sha256
            != self.validation_references.direction_semantics_sha256
        ):
            raise ValueError("training and validation direction semantics differ")
        return self


def analysis_profile_hash(profile: AnalysisConfig) -> str:
    return content_hash(profile.model_dump(mode="json"))


class ModelBundle(StrictModel):
    bundle_version: Literal["1.0"]
    model_version_id: Identifier
    architecture_id: Identifier
    implementation_version: Identifier
    interface_version: Literal["1.0"]
    observation_version: Literal["2.1"]
    feature_version: Identifier
    preprocessing_version: Identifier
    decoder_version: Identifier
    analysis_profile: Identifier
    analysis_profile_sha256: Sha256
    class_names: tuple[Literal["sideways"], Literal["growth"], Literal["decline"]]
    training: TrainingEvidence
    # Full resolved settings and environment belong to checksummed JSON members.
    build_id: Identifier
    environment_sha256: Sha256
    members: Annotated[tuple[BundleMember, ...], Field(min_length=5, max_length=64)]

    @property
    def member_paths(self) -> dict[BundleRole, str]:
        return {member.role: member.path for member in self.members}

    def matches_analysis(self, analysis: AnalysisConfig) -> bool:
        """Bind the saved decoder and settings to the same restored profile."""
        return (
            self.decoder_version == analysis.decoder_version
            and self.analysis_profile_sha256 == analysis_profile_hash(analysis)
        )

    @classmethod
    def from_manifest_bytes(cls, data: bytes) -> Self:
        try:
            decode_json(data)
        except ValueError as exc:
            raise BundleIntegrityError(
                "bundle manifest contains invalid or ambiguous JSON"
            ) from exc
        return cls.model_validate_json(data)

    @model_validator(mode="after")
    def complete_bundle(self) -> Self:
        paths = {member.path for member in self.members}
        if any(
            str(directory) in paths or directory == PurePosixPath("manifest.json")
            for path in paths
            for directory in PurePosixPath(path).parents
        ):
            raise ValueError("bundle paths cannot use a required file as a directory")
        if len(paths) != len(self.members):
            raise ValueError("bundle member paths must be unique")
        roles = [member.role for member in self.members]
        if set(roles) != REQUIRED_ROLES or len(roles) != len(REQUIRED_ROLES):
            raise ValueError("bundle requires exactly one member for every required role")
        if sum(member.size_bytes for member in self.members) > 1024 * 1024 * 1024:
            raise ValueError("bundle exceeds its total materialized size limit")
        return self


def _read_json_bytes(descriptor: int, limit: int) -> bytes:
    size = os.fstat(descriptor).st_size
    if size > limit:
        raise ValueError("bundle JSON exceeds its input size limit")
    with os.fdopen(descriptor, "rb", closefd=False) as stream:
        data = stream.read(size + 1)
    if len(data) != size:
        raise ValueError("bundle JSON size changed while reading")
    return data


def read_bundle_json[T: BaseModel](path: Path, record: type[T], *, limit: int = 1 << 20) -> T:
    """Read a verified bundle member within its codec's size limit."""
    with _directory(path.parent) as parent, _regular_file(parent, path.name) as descriptor:
        data = _read_json_bytes(descriptor, limit)
        decode_json(data)
        return record.model_validate_json(data)


@contextmanager
def _open_verified_manifest(root: Path, manifest_sha256: str) -> Iterator[tuple[int, ModelBundle]]:
    """Keep the original directory open for callers that also verify its members."""
    try:
        with _directory(root) as root_descriptor:
            with _regular_file(root_descriptor, "manifest.json") as manifest_descriptor:
                try:
                    manifest_bytes = _read_json_bytes(
                        manifest_descriptor, MAX_BUNDLE_MANIFEST_BYTES
                    )
                except ValueError as exc:
                    raise BundleIntegrityError(str(exc)) from exc
            if hashlib.sha256(manifest_bytes).hexdigest() != manifest_sha256:
                raise BundleIntegrityError("bundle manifest differs from its committed digest")
            yield root_descriptor, ModelBundle.from_manifest_bytes(manifest_bytes)
    except OSError as exc:
        if exc.errno in {errno.ENOENT, errno.ENOTDIR, errno.ELOOP}:
            raise BundleIntegrityError(
                "bundle must contain readable regular files without symbolic links"
            ) from exc
        raise


def verify_bundle_manifest(root: Path, *, manifest_sha256: str) -> ModelBundle:
    """Verify committed metadata only. Loading weights requires verify_model_bundle."""
    with _open_verified_manifest(root, manifest_sha256) as (_, manifest):
        return manifest


def verify_model_bundle(
    root: Path, *, manifest_sha256: str, architecture_id: str, implementation_version: str
) -> ModelBundle:
    """Verify recorded bytes; backend loaders still validate arrays and settings.

    The caller must retain the materialized files immutably through backend
    loading. These integrity checks do not authorize later mutable replacements.
    """
    with _open_verified_manifest(root, manifest_sha256) as (root_descriptor, bundle):
        if (
            canonical_architecture_id(bundle.architecture_id)
            != canonical_architecture_id(architecture_id)
            or bundle.implementation_version != implementation_version
        ):
            raise ValueError("bundle architecture implementation is incompatible")
        expected = {member.path for member in bundle.members} | {"manifest.json"}
        _verify_entries(root_descriptor, expected)
        for member in bundle.members:
            with _regular_file(root_descriptor, member.path) as descriptor:
                if os.fstat(descriptor).st_size != member.size_bytes:
                    raise BundleIntegrityError(f"bundle member size differs: {member.path}")
                checksum = hashlib.sha256()
                remaining = member.size_bytes
                with os.fdopen(os.dup(descriptor), "rb") as stream:
                    while remaining:
                        block = stream.read(min(remaining, 1024 * 1024))
                        if not block:
                            raise BundleIntegrityError(f"bundle member size differs: {member.path}")
                        remaining -= len(block)
                        checksum.update(block)
                    if stream.read(1):
                        raise BundleIntegrityError(f"bundle member size differs: {member.path}")
                if checksum.hexdigest() != member.sha256:
                    raise BundleIntegrityError(f"bundle member checksum differs: {member.path}")
        return bundle


@contextmanager
def _directory(path: Path | str, *, parent: int | None = None) -> Iterator[int]:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        yield descriptor
    finally:
        os.close(descriptor)


@contextmanager
def _regular_file(root_descriptor: int, path: str) -> Iterator[int]:
    """Open every component without following links, including directory swaps."""
    parent = os.dup(root_descriptor)
    try:
        parts = path.split("/")
        for part in parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            os.close(parent)
            parent = child
        descriptor = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        try:
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise BundleIntegrityError("bundle members must be regular files")
            yield descriptor
        finally:
            os.close(descriptor)
    finally:
        os.close(parent)


def _verify_entries(root_descriptor: int, expected: set[str]) -> None:
    directories = {
        str(parent)
        for name in expected
        for parent in PurePosixPath(name).parents
        if str(parent) != "."
    }
    actual: set[str] = set()

    def visit(descriptor: int, prefix: str) -> None:
        with os.scandir(descriptor) as entries:
            for entry in entries:
                name = prefix + entry.name
                if entry.is_symlink():
                    raise BundleIntegrityError("bundle cannot contain symbolic links")
                if entry.is_dir(follow_symlinks=False) and name in directories:
                    with _directory(entry.name, parent=descriptor) as child:
                        visit(child, name + "/")
                elif entry.is_file(follow_symlinks=False) and name in expected:
                    actual.add(name)
                else:
                    raise BundleIntegrityError("bundle files differ from its manifest")

    visit(root_descriptor, "")
    if actual != expected:
        raise BundleIntegrityError("bundle files differ from its manifest")

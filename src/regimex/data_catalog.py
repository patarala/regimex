"""Immutable raw membership and independent supervision, before backend features.

These contracts contain no filesystem paths or storage implementation. Readers
are explicit capabilities supplied by the application. The training loader
requests only training labels and validation references; a final evaluator needs
a separate, authorized path. Content hashes establish identity, not authenticity.
"""

import hashlib
import json
from collections.abc import Callable, Iterable
from dataclasses import InitVar, dataclass, field
from operator import attrgetter
from types import MappingProxyType
from typing import Annotated, Literal, Self

from pydantic import ConfigDict, Field, ValidationInfo, model_validator

from regimex.benchmarks import DirectionSemantics, check_reference_review
from regimex.contracts import MAX_STEPS, Identifier, Observation, StrictModel
from regimex.directions import (
    DEFAULT_ANALYSIS_PROFILE,
    SAVED_DIRECTION_POLICIES,
    TRAINING_PROFILES,
    AnalysisConfig,
    DirectionAnnotations,
    DirectionInterval,
)
from regimex.exports import SHA256, ExportV2, SnapshotValidation
from regimex.exports import SnapshotGrid as SnapshotGrid
from regimex.market_identity import (
    DRIFT_SOURCE_ID,
    drift_seed,
    drift_seed_group,
    imported_seed_group,
    native_seed_group,
)
from regimex.market_identity import SplitGroup as SplitGroup
from regimex.model_bundles import ModelBundle, ReferenceIdentity
from regimex.model_bundles import analysis_profile_hash as analysis_profile_hash
from regimex.model_errors import NoValidationDirections as NoValidationDirections
from regimex.storage import content_hash as content_hash
from regimex.storage import json_bytes

Partition = Literal["train", "validation", "test"]


class CatalogRecord(StrictModel):
    model_config = ConfigDict(revalidate_instances="always")


TRAINING_SEMANTICS = MappingProxyType(
    {
        name: DirectionSemantics(
            profile_sha256=analysis_profile_hash(profile), decoder_version=profile.decoder_version
        )
        for name, profile in TRAINING_PROFILES.items()
    }
)
CURRENT_TRAINING_SEMANTICS = TRAINING_SEMANTICS[DEFAULT_ANALYSIS_PROFILE]


def training_profile_id(semantics: DirectionSemantics) -> str | None:
    return next(
        (name for name, profile in TRAINING_SEMANTICS.items() if profile == semantics), None
    )


class SourceSnapshot(CatalogRecord):
    version: Literal["raw-snapshot/1.0"] = "raw-snapshot/1.0"
    source_namespace: Identifier
    split_group: SplitGroup
    export: ExportV2


def observation_hashes(export: ExportV2) -> tuple[str, ...]:
    """Conservative whole-instrument fingerprints preserving recorded exposures.

    IDs, source declarations, seeds and annotations cannot disguise duplicate
    observations. Missing values remain distinct from observed zero. This detects
    exact complete sequences, not shifted or differently sampled partial windows;
    source run/group identities prevent splitting windows of the same run.
    """
    rows_by_instrument: dict[str, list[Observation]] = {
        item.instrument_id: [] for item in export.instruments
    }
    for row in export.observations:
        rows_by_instrument[row.instrument_id].append(row)
    return tuple(sorted(observation_fingerprint(rows) for rows in rows_by_instrument.values()))


_FINGERPRINT_FIELDS = tuple(sorted(Observation.model_fields.keys() - {"instrument_id"}))
_FINGERPRINT_VALUES = attrgetter(*_FINGERPRINT_FIELDS)


def observation_fingerprint(rows: Iterable[Observation]) -> str:
    # Both the envelope and each scalar-only row are emitted in canonical key order.
    # Normalizing floating zeros preserves old fingerprints, including -0.0 volumes.
    values = [
        {
            name: 0.0 if isinstance(value, float) and value == 0 else value
            for name, value in zip(_FINGERPRINT_FIELDS, _FINGERPRINT_VALUES(row), strict=True)
        }
        for row in rows
    ]
    payload = json.dumps(
        {"rows": values, "version": "observations/1.0"}, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256((payload + "\n").encode("ascii")).hexdigest()


def _run_and_group_keys(
    source_namespace: str, source_id: str, run_id: str, group: SplitGroup | None
) -> set[tuple[str, ...]]:
    keys: set[tuple[str, ...]] = {("run", source_namespace, source_id, run_id)}
    if group is not None:
        keys.add(("group", group.namespace, group.group_id))
        if group.seed is not None:
            keys.add(("seed", group.namespace, str(group.seed)))
    return keys


class SnapshotMember(CatalogRecord):
    source_namespace: Identifier
    snapshot_id: Identifier
    source_id: Identifier
    run_id: Identifier
    export_sha256: SHA256
    observation_hashes: Annotated[tuple[SHA256, ...], Field(min_length=1, max_length=2)]
    instrument_ids: Annotated[tuple[Identifier, ...], Field(min_length=1, max_length=2)]
    step_count: Annotated[int, Field(ge=1, le=MAX_STEPS)]
    split_group: SplitGroup
    partition: Partition

    @classmethod
    def from_validated_export(
        cls,
        export: ExportV2,
        *,
        source_namespace: str,
        split_group: SplitGroup,
        partition: Partition,
        require_seed: bool = False,
    ) -> Self:
        """Reuse grid and digest checks from a freshly sealed or parsed export."""
        imported_seed_group(export, split_group, require_seed=require_seed)
        return cls(
            source_namespace=source_namespace,
            snapshot_id=export.source.snapshot_id,
            source_id=export.source.source_id,
            run_id=export.source.run_id,
            export_sha256=export.content_sha256,
            observation_hashes=observation_hashes(export),
            instrument_ids=tuple(item.instrument_id for item in export.instruments),
            step_count=export.time_grid.step_count,
            split_group=split_group,
            partition=partition,
        )

    def bind_export(self, export: ExportV2) -> SourceSnapshot:
        """Recover a local snapshot only if its export reproduces the reserved membership."""
        snapshot = SourceSnapshot(
            source_namespace=self.source_namespace, split_group=self.split_group, export=export
        )
        if member_from_validated_snapshot(snapshot, self.partition, require_seed=True) != self:
            raise ValueError(
                f"Export for {self.snapshot_id} differs from its registered dataset member."
            )
        return snapshot

    def run_and_group_keys(self) -> set[tuple[str, ...]]:
        return _run_and_group_keys(
            self.source_namespace, self.source_id, self.run_id, self.split_group
        )

    @model_validator(mode="after")
    def complete_instruments(self) -> Self:
        if len(set(self.instrument_ids)) != len(self.instrument_ids):
            raise ValueError("snapshot instrument identifiers must be unique")
        if len(self.observation_hashes) != len(self.instrument_ids):
            raise ValueError("snapshot requires one fingerprint per complete instrument")
        return self


def create_snapshot_member(snapshot: SourceSnapshot, partition: Partition) -> SnapshotMember:
    # Reparse nested instances too: model_copy/model_construct are not boundary validation.
    checked = SourceSnapshot.checked_copy(snapshot)
    return member_from_validated_snapshot(checked, partition)


def member_from_validated_snapshot(
    snapshot: SourceSnapshot, partition: Partition, *, require_seed: bool = False
) -> SnapshotMember:
    """Derive membership after the caller has validated the full snapshot and export digest."""
    return SnapshotMember.from_validated_export(
        snapshot.export,
        source_namespace=snapshot.source_namespace,
        split_group=snapshot.split_group,
        partition=partition,
        require_seed=require_seed,
    )


def _record_observations(
    partition_by_digest: dict[str, str], partition: str, digests: tuple[str, ...]
) -> None:
    # Identical instruments within a single experiment still share one statistical unit.
    for digest in set(digests):
        previous = partition_by_digest.get(digest)
        if previous is not None and previous != partition:
            raise ValueError("dataset partitions overlap by instrument observations")
        if previous is not None and partition != "train":
            raise ValueError(f"{partition} snapshots repeat the same instrument observations")
        partition_by_digest[digest] = partition


class DatasetPayload(CatalogRecord):
    version: Literal["raw-dataset/1.0"] = "raw-dataset/1.0"
    dataset_id: Identifier
    members: Annotated[tuple[SnapshotMember, ...], Field(min_length=3)]

    @model_validator(mode="after")
    def isolated_partitions(self) -> Self:
        if {member.partition for member in self.members} != {"train", "validation", "test"}:
            raise ValueError("dataset requires nonempty train, validation and test partitions")
        snapshots: set[tuple[str, str]] = set()
        partition_by_key: dict[tuple[str, ...], Partition] = {}
        partition_by_digest: dict[str, str] = {}
        for member in self.members:
            identity = (member.source_namespace, member.snapshot_id)
            if identity in snapshots:
                raise ValueError("dataset contains duplicate snapshot membership")
            snapshots.add(identity)
            _record_observations(partition_by_digest, member.partition, member.observation_hashes)
            for key in member.run_and_group_keys():
                if key in partition_by_key and partition_by_key[key] != member.partition:
                    raise ValueError("dataset partitions overlap by run, group or seed")
                partition_by_key[key] = member.partition
        return self


class DatasetManifest(DatasetPayload):
    content_sha256: SHA256

    @classmethod
    def for_modeling(cls, data: bytes | str) -> Self:
        """Open a saved training or scoring manifest, including checks on unopened partitions."""
        manifest = cls.model_validate_json(data)
        manifest.require_modeling_groups()
        return manifest

    def require_modeling_groups(self) -> None:
        self.require_native_seed_groups()
        _require_independent_evaluation_members(self.members)

    @property
    def has_modeling_groups(self) -> bool:
        try:
            self.require_modeling_groups()
        except ValueError:
            return False
        return True

    @property
    def has_native_seed_groups(self) -> bool:
        try:
            self.require_native_seed_groups()
        except ValueError:
            return False
        return True

    def require_native_seed_groups(self) -> None:
        for member in self.members:
            if member.source_id == DRIFT_SOURCE_ID:
                seed = drift_seed(member.run_id, member.step_count)
                if member.snapshot_id != member.run_id or member.split_group != drift_seed_group(
                    seed
                ):
                    raise ValueError(
                        "Controlled-drift dataset membership requires the original simulation seed."
                    )
            if member.source_id == "regimex-exchange":
                if member.split_group.seed is None:
                    raise ValueError(
                        "A native market snapshot in this dataset has no registered seed. "
                        "Regenerate it with its original seed before model selection."
                    )
                native_seed_group(member.run_id, member.split_group)

    @model_validator(mode="after")
    def immutable_identity(self) -> Self:
        if self.content_sha256 != content_hash(
            self.model_dump(mode="json", exclude={"content_sha256"})
        ):
            raise ValueError("dataset manifest content SHA-256 mismatch")
        return self

    @property
    def split_manifest_sha256(self) -> str:
        # Bind order, source identities and every grouping declaration, not names alone.
        return content_hash(
            {
                "version": "raw-splits/1.0",
                **self.model_dump(mode="json", include={"members"}),
            }
        )


def seal_dataset(dataset_id: str, members: tuple[SnapshotMember, ...]) -> DatasetManifest:
    payload = DatasetPayload(dataset_id=dataset_id, members=members)
    data = payload.model_dump(mode="json")
    return DatasetManifest.for_modeling(json_bytes({**data, "content_sha256": content_hash(data)}))


class ReferenceMember(CatalogRecord):
    source_namespace: Identifier
    snapshot_id: Identifier
    export_sha256: SHA256
    annotations_sha256: SHA256


def create_reference_member(
    member: SnapshotMember, annotations: DirectionAnnotations
) -> ReferenceMember:
    annotations = DirectionAnnotations.checked_copy(annotations)
    if not annotations.matches_snapshot(member.snapshot_id, member.export_sha256):
        raise ValueError("annotations reference a different snapshot")
    return ReferenceMember(
        source_namespace=member.source_namespace,
        snapshot_id=member.snapshot_id,
        export_sha256=member.export_sha256,
        annotations_sha256=content_hash(annotations.model_dump(mode="json")),
    )


class ReferencePayload(CatalogRecord):
    version: Literal["reference-set/1.0"] = "reference-set/1.0"
    reference_set_id: Identifier
    dataset_sha256: SHA256
    partition: Partition
    kind: Literal["automatic", "human"]
    policy: Identifier
    semantics: DirectionSemantics
    analysis_profile: AnalysisConfig
    reviewer: Identifier | None = None
    blind_review: bool = False
    independent: bool = False
    members: Annotated[tuple[ReferenceMember, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def compatible_profile_and_provenance(self) -> Self:
        if self.semantics.profile_sha256 != analysis_profile_hash(self.analysis_profile):
            raise ValueError("reference direction semantics differ from the annotation profile")
        check_reference_review(
            self.kind, self.reviewer, blind_review=self.blind_review, independent=self.independent
        )
        policies = ("human-directions/1.0",) if self.kind == "human" else SAVED_DIRECTION_POLICIES
        if self.policy not in policies:
            raise ValueError("reference policy must match its declared annotation kind")
        if len({(m.source_namespace, m.snapshot_id) for m in self.members}) != len(self.members):
            raise ValueError("reference set contains duplicate snapshot membership")
        return self


class ReferenceSet(ReferencePayload):
    content_sha256: SHA256

    @model_validator(mode="after")
    def immutable_identity(self) -> Self:
        if self.content_sha256 != content_hash(
            self.model_dump(mode="json", exclude={"content_sha256"})
        ):
            raise ValueError("reference set content SHA-256 mismatch")
        return self

    def identity(self) -> ReferenceIdentity:
        return ReferenceIdentity(
            reference_set_id=self.reference_set_id,
            kind=self.kind,
            policy=self.policy,
            content_sha256=self.content_sha256,
            direction_semantics_sha256=content_hash(self.semantics.model_dump(mode="json")),
        )


def seal_reference_set(payload: ReferencePayload) -> ReferenceSet:
    data = payload.model_dump(mode="json")
    return ReferenceSet.model_validate_json(
        json_bytes({**data, "content_sha256": content_hash(data)})
    )


class ValidatedAnnotations(CatalogRecord):
    """Deeply immutable annotation record with a validated analysis profile."""

    experiment_id: Identifier
    policy: Identifier
    analysis_profile: AnalysisConfig
    reference_kind: Literal["automatic", "human"]
    reviewer: Identifier | None
    intervals: tuple[DirectionInterval, ...]


class LabeledSnapshot(CatalogRecord):
    source_namespace: Identifier
    snapshot_id: Identifier
    export: ExportV2
    annotations: ValidatedAnnotations

    @property
    def experiment_id(self) -> str:
        """Align instruments across evaluations without exposing generation metadata."""
        return content_hash([self.source_namespace, self.snapshot_id])


@dataclass(slots=True)
class _CheckedPartitions(SnapshotValidation):
    """Keep evidence local to the load that checked each member and label."""

    samples: dict[tuple[str, str], tuple[SnapshotMember, LabeledSnapshot]] = field(
        default_factory=dict, init=False
    )

    def fingerprints(self, sample: LabeledSnapshot, partition: str) -> tuple[str, ...]:
        checked = self.samples.get((sample.source_namespace, sample.snapshot_id))
        if checked is None:
            raise ValueError("training sample is absent from the verified catalog")
        member, original = checked
        if (
            member.partition != partition
            or original.export is not sample.export
            or original.annotations != sample.annotations
        ):
            raise ValueError("training sample differs from its verified catalog entry")
        return member.observation_hashes


class RawTrainingData(CatalogRecord):
    """Checked train/validation values, without proof of their original allocation.

    Raw intake checks observable overlap and native seeds recoverable from the
    exports. The checked DatasetManifest and official loader also bind external
    group declarations, complete partition membership and test exclusion.
    """

    dataset_sha256: SHA256
    split_manifest_sha256: SHA256
    labels: ReferenceIdentity
    validation_references: ReferenceIdentity
    semantics: DirectionSemantics
    analysis_profile: AnalysisConfig
    train: Annotated[tuple[LabeledSnapshot, ...], Field(min_length=1)]
    validation: Annotated[tuple[LabeledSnapshot, ...], Field(min_length=1)]
    training_groups: tuple[SHA256, ...] | None = Field(default=None, exclude_if=lambda g: g is None)

    @model_validator(mode="after")
    def consistent_supervision_and_isolation(self, info: ValidationInfo) -> Self:
        checks = info.context if isinstance(info.context, _CheckedPartitions) else None
        if self.training_groups is not None and len(self.training_groups) != len(self.train):
            raise ValueError("training groups must align with training snapshots")
        profile = AnalysisConfig.checked_copy(self.analysis_profile)
        semantics = DirectionSemantics.checked_copy(self.semantics)
        if semantics.profile_sha256 != analysis_profile_hash(profile):
            raise ValueError("training direction semantics differ from the analysis profile")
        semantics_sha256 = content_hash(semantics.model_dump(mode="json"))
        identities: set[tuple[str, str]] = set()
        partition_by_key: dict[tuple[str, ...], str] = {}
        partition_by_digest: dict[str, str] = {}
        calibration_by_key: dict[tuple[str, ...], str] = {}
        for partition, samples, identity in (
            ("train", self.train, self.labels),
            ("validation", self.validation, self.validation_references),
        ):
            identity = ReferenceIdentity.checked_copy(identity)
            if identity.direction_semantics_sha256 != semantics_sha256:
                raise ValueError("training reference identity has incompatible direction semantics")
            for index, sample in enumerate(samples):
                export = sample.export
                if info.mode != "json" and not (
                    isinstance(info.context, SnapshotValidation) and info.context.contains(export)
                ):
                    # Python inputs may contain unchecked model_copy() updates.
                    export = ExportV2.checked_copy(export)
                if sample.snapshot_id != export.source.snapshot_id:
                    raise ValueError("training snapshot and export identities differ")
                if (
                    sample.annotations.reference_kind != identity.kind
                    or sample.annotations.policy != identity.policy
                    or sample.annotations.analysis_profile != profile
                ):
                    raise ValueError(
                        "training annotations differ from reference provenance or profile"
                    )
                snapshot_identity = (sample.source_namespace, sample.snapshot_id)
                if checks is None:
                    annotation_data = sample.annotations.model_dump()
                    annotation_data["policy_config"] = annotation_data.pop("analysis_profile")
                    annotation = DirectionAnnotations.model_validate(annotation_data)
                    annotation.validate_for(
                        SnapshotGrid.from_export(export), export_sha256=export.content_sha256
                    )
                    observations = observation_hashes(export)
                else:
                    observations = checks.fingerprints(sample, partition)
                if snapshot_identity in identities:
                    raise ValueError("training values contain duplicate snapshot identities")
                identities.add(snapshot_identity)
                keys = _run_and_group_keys(
                    sample.source_namespace,
                    export.source.source_id,
                    export.source.run_id,
                    imported_seed_group(export, None, require_seed=False),
                )
                for key in keys:
                    previous = partition_by_key.get(key)
                    if previous is not None and previous != partition:
                        raise ValueError(
                            "training and validation overlap by source run or seed group"
                        )
                    if previous == "validation":
                        raise ValueError(
                            "Validation requires one snapshot per independent run and seed group."
                        )
                    partition_by_key[key] = partition
                _record_observations(partition_by_digest, partition, observations)
                if partition == "train" and self.training_groups is not None:
                    group = self.training_groups[index]
                    keys.update(("observation", h) for h in observations)
                    if any(calibration_by_key.setdefault(key, group) != group for key in keys):
                        raise ValueError(
                            "Related training snapshots require one calibration group."
                        )
        return self


def _require_independent_evaluation_members(members: tuple[SnapshotMember, ...]) -> None:
    seen: set[tuple[str, ...]] = set()
    for member in members:
        if member.partition == "train":
            continue
        keys = member.run_and_group_keys()
        if seen.intersection(keys):
            raise ValueError("Evaluation requires one snapshot per independent run and seed group.")
        seen.update(keys)


def validate_reference_membership(
    dataset: DatasetManifest, references: ReferenceSet
) -> ReferencePartition:
    """Validate reference metadata without reading labels, including final references."""
    dataset = DatasetManifest.checked_copy(dataset)
    references = ReferenceSet.checked_copy(references)
    return ReferencePartition(dataset, references)


def validate_evaluation_inputs(
    model: ModelBundle, dataset: DatasetManifest, references: ReferenceSet
) -> None:
    """A fresh review can change the labels, but must keep the original scale and split."""
    if (
        references.partition == "validation"
        and model.training.validation_population_sha256 != dataset.content_sha256
    ):
        raise ValueError("Choose the validation dataset recorded by this model.")
    if (
        model.analysis_profile_sha256 != references.semantics.profile_sha256
        or model.decoder_version != references.semantics.decoder_version
    ):
        raise ValueError(
            "Choose references with the same analysis profile and decoder as the model."
        )


type SnapshotLoader = Callable[[SnapshotMember], SourceSnapshot | bytes]


def _checked_export(
    member: SnapshotMember, source: SourceSnapshot | bytes, checks: SnapshotValidation
) -> ExportV2:
    if isinstance(source, bytes):
        # The worker has the original export. Verify it directly against the catalog
        # without wrapping the rows in a snapshot just to serialize and parse it again.
        export = checks.parse(source)
        observed = SnapshotMember.from_validated_export(
            export,
            source_namespace=member.source_namespace,
            split_group=member.split_group,
            partition=member.partition,
        )
    else:
        snapshot = checks.check_copy(SourceSnapshot, source)
        export = snapshot.export
        observed = member_from_validated_snapshot(snapshot, member.partition)
    if observed != member:
        raise ValueError("loaded snapshot differs from its dataset identity")
    return export


@dataclass(frozen=True, slots=True)
class ReferencePartition:
    """An ordered set of snapshots paired with its checked reference metadata."""

    dataset: InitVar[DatasetManifest]
    references: ReferenceSet
    members: tuple[SnapshotMember, ...] = field(init=False)

    def __post_init__(self, dataset: DatasetManifest) -> None:
        references = self.references
        if references.dataset_sha256 != dataset.content_sha256:
            raise ValueError("reference set belongs to a different dataset identity")
        members = tuple(
            member for member in dataset.members if member.partition == references.partition
        )
        _require_independent_evaluation_members(members)
        expected = tuple(
            (member.source_namespace, member.snapshot_id, member.export_sha256)
            for member in members
        )
        actual = tuple(
            (member.source_namespace, member.snapshot_id, member.export_sha256)
            for member in references.members
        )
        if actual != expected:
            raise ValueError("reference set must cover its complete ordered dataset partition")
        object.__setattr__(self, "members", members)

    def load(
        self,
        *,
        snapshot_reader: SnapshotLoader,
        reference_reader: Callable[[ReferenceSet, ReferenceMember], DirectionAnnotations],
        checks: SnapshotValidation | None = None,
    ) -> tuple[LabeledSnapshot, ...]:
        if checks is None:
            checks = SnapshotValidation()
        result = []
        references = self.references
        for member, reference_member in zip(self.members, references.members, strict=True):
            export = _checked_export(member, snapshot_reader(member), checks)
            annotations = reference_reader(references, reference_member)
            annotations = DirectionAnnotations.checked_copy(annotations)
            if (
                content_hash(annotations.model_dump(mode="json"))
                != reference_member.annotations_sha256
            ):
                raise ValueError("loaded annotations content SHA-256 mismatch")
            profile = AnalysisConfig.model_validate(annotations.policy_config)
            if (
                annotations.reference_kind != references.kind
                or annotations.policy != references.policy
                or annotations.reviewer != references.reviewer
                or profile != references.analysis_profile
            ):
                raise ValueError(
                    "loaded annotations differ from their reference provenance or profile"
                )
            annotations.validate_for(
                SnapshotGrid.from_export(export),
                export_sha256=export.content_sha256,
            )
            # Keep split metadata out of the public record passed to the backends.
            sample = LabeledSnapshot.model_validate(
                {
                    "source_namespace": member.source_namespace,
                    "snapshot_id": member.snapshot_id,
                    "export": export,
                    "annotations": ValidatedAnnotations(
                        experiment_id=annotations.experiment_id,
                        policy=annotations.policy,
                        analysis_profile=profile,
                        reference_kind=annotations.reference_kind,
                        reviewer=annotations.reviewer,
                        intervals=annotations.intervals,
                    ),
                },
                context=checks,
            )
            result.append(sample)
            if isinstance(checks, _CheckedPartitions):
                checks.samples[member.source_namespace, member.snapshot_id] = member, sample
        return tuple(result)


@dataclass(frozen=True, slots=True)
class TrainingCatalog:
    """The dataset and readers needed to load just the training and validation partitions."""

    dataset: DatasetManifest
    labels: ReferenceSet
    validation_references: ReferenceSet
    snapshot_reader: SnapshotLoader
    reference_reader: Callable[[ReferenceSet, ReferenceMember], DirectionAnnotations]

    def load(self) -> RawTrainingData:
        return self.load_checked()[0]

    def load_checked(self) -> tuple[RawTrainingData, SnapshotValidation]:
        """Retain the parsed export identities until the model inputs have been grouped."""
        dataset = DatasetManifest.checked_copy(self.dataset)
        dataset.require_modeling_groups()
        labels = ReferenceSet.checked_copy(self.labels)
        validation_references = ReferenceSet.checked_copy(self.validation_references)
        if labels.partition != "train" or validation_references.partition != "validation":
            raise ValueError("training may read only train labels and validation references")
        train_partition = ReferencePartition(dataset, labels)
        validation_partition = ReferencePartition(dataset, validation_references)
        if labels.semantics != validation_references.semantics:
            raise ValueError(
                "training labels and validation references have incompatible semantics"
            )
        training_groups = _training_groups(dataset)
        checks = _CheckedPartitions()
        train = train_partition.load(
            snapshot_reader=self.snapshot_reader,
            reference_reader=self.reference_reader,
            checks=checks,
        )
        validation = validation_partition.load(
            snapshot_reader=self.snapshot_reader,
            reference_reader=self.reference_reader,
            checks=checks,
        )
        data = RawTrainingData.model_validate(
            {
                "training_groups": training_groups,
                "dataset_sha256": dataset.content_sha256,
                "split_manifest_sha256": dataset.split_manifest_sha256,
                "labels": labels.identity(),
                "validation_references": validation_references.identity(),
                "semantics": labels.semantics,
                "analysis_profile": labels.analysis_profile,
                "train": train,
                "validation": validation,
            },
            context=checks,
        )
        return data, checks


def _training_groups(dataset: DatasetManifest) -> tuple[str, ...]:
    """Keep connected runs, seeds and duplicate series together during expert calibration."""
    members = [member for member in dataset.members if member.partition == "train"]
    # The router orders groups by this key. An owner or upload ID would change
    # the calibration split for the same observations. A shared fingerprint
    # already joins its two snapshots, so distinct groups cannot share a minimum.
    identities = [min(member.observation_hashes) for member in members]
    parents = list(range(len(members)))
    first: dict[tuple[str, ...], int] = {}

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, member in enumerate(members):
        keys = member.run_and_group_keys() | {("observation", h) for h in member.observation_hashes}
        for key in keys:
            first_member = first.setdefault(key, index)
            if first_member == index:
                continue
            current, previous = root(index), root(first_member)
            if identities[current] < identities[previous]:
                parents[previous] = current
            else:
                parents[current] = previous
    return tuple(identities[root(index)] for index in range(len(members)))


def load_training_data(
    dataset: DatasetManifest,
    labels: ReferenceSet,
    validation_references: ReferenceSet,
    *,
    snapshot_reader: SnapshotLoader,
    reference_reader: Callable[[ReferenceSet, ReferenceMember], DirectionAnnotations],
) -> RawTrainingData:
    """Load raw train/validation data only, before backend-specific feature creation.

    Metadata is checked before either reader runs. Reader capabilities are local
    application dependencies; this function does not grant final-reference access
    or claim to sandbox a callback with broader external permissions.
    """
    return TrainingCatalog(
        dataset, labels, validation_references, snapshot_reader, reference_reader
    ).load()

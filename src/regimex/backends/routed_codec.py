"""Checked numeric weights and native envelopes for routed expert models."""

import hashlib
import json
import math
import tempfile
import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Annotated, Literal, cast
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

import numpy as np
import torch
from numpy.typing import NDArray
from pydantic import ConfigDict, Field, JsonValue, RootModel

from regimex.backends.epoch_history import (
    EpochRecord,
    HistoryRecord,
    ValidationRecord,
    validate_epoch_selection,
)
from regimex.backends.routed_experts import (
    ARCHITECTURE_ID,
    VERSION,
    ExpertPreprocessing,
    RoutedFitResult,
    RoutedPredictor,
    SegmentExperts,
    WorkspaceSettings,
    temporal_network,
)
from regimex.backends.routed_forest import (
    MIXTURE_WEIGHTS,
    RoutedFeatureVersion,
    RouterCalibration,
    UtilityForest,
)
from regimex.backends.routed_residual import (
    ResidualCorrection,
    ResidualFeatureVersion,
    residual_array_layout,
)
from regimex.backends.segment_moe import BlockScale
from regimex.backends.tcn_layout import TEMPORAL_NAMES
from regimex.backends.weight_archives import check_zip_directory
from regimex.contracts import StrictModel
from regimex.data_catalog import analysis_profile_hash, content_hash
from regimex.directions import DECODER_VERSION, DIRECTION_NAMES, AnalysisConfig
from regimex.features import DoubleArray, IntArray
from regimex.json_input import decode_json
from regimex.model_bundles import (
    MAX_BUNDLE_MANIFEST_BYTES,
    BundleMember,
    BundleRole,
    ModelBundle,
    ParentModelEvidence,
    TrainingEvidence,
    read_bundle_json,
    verify_model_bundle,
)
from regimex.model_contracts import BundleProvenance, FitResult
from regimex.model_registry import (
    InferenceRuntime,
    RoutedExpertsParameters,
    routed_experts_descriptor,
)
from regimex.operations import Sha256
from regimex.resource_limits import ResourceBudgetExceeded
from regimex.storage import digest, open_binary_input, output_directory, write_json
from regimex.temporal import TemporalPreprocessor
from regimex.torch_runtime import configure_torch_threads

_PREPROCESSING = "routed-expert-standardization/1.0"
_ROLES: dict[BundleRole, str] = {
    "configuration": "configuration.json",
    "history": "history.json",
    "validation": "validation.json",
    "preprocessing": "preprocessing.json",
    "weights": "weights.npz",
}
_MAX_WEIGHTS = 8 << 20
type Weights = NDArray[np.float32] | DoubleArray | IntArray


class NativeConfiguration(WorkspaceSettings):
    codec_version: Literal["routed-epochs/1.0"] = "routed-epochs/1.0"


class RoutedHistory(HistoryRecord):
    selected_router: RouterCalibration | None = Field(default=None, exclude_if=lambda v: v is None)


class ImportedConfiguration(StrictModel):
    codec_version: Literal["routed-calibration/1.0"] = "routed-calibration/1.0"
    parameters: RoutedExpertsParameters
    environment: dict[str, JsonValue]
    analysis: AnalysisConfig
    portable_manifest_sha256: Sha256
    weights_sha256: Sha256


class ResidualConfiguration(StrictModel):
    codec_version: Literal["routed-residual/1.0"] = "routed-residual/1.0"
    parameters: RoutedExpertsParameters
    environment: dict[str, JsonValue]
    analysis: AnalysisConfig
    parent_features: RoutedFeatureVersion
    residual_feature_version: ResidualFeatureVersion = Field(
        default=ResidualFeatureVersion.PREFIX_MOMENTS,
        exclude_if=lambda version: version == ResidualFeatureVersion.PREFIX_MOMENTS,
    )
    mix: float = Field(gt=0, le=1)
    weights_sha256: Sha256


type Configuration = Annotated[
    NativeConfiguration | ImportedConfiguration | ResidualConfiguration,
    Field(discriminator="codec_version"),
]


class ImportedHistory(StrictModel):
    source_manifest_sha256: Sha256
    calibration_seed: int


class ResidualHistory(StrictModel):
    parent_manifest_sha256: Sha256
    correction_sha256: Sha256
    selection_sha256: Sha256
    selected_epoch: int = Field(ge=1)
    selected_seed: int
    selected_mix: float = Field(gt=0, le=1)
    epochs: tuple[EpochRecord, ...] = Field(default=(), max_length=1000, exclude_if=lambda v: not v)


class ResidualSelection(StrictModel):
    """Fields shared by selection receipts from independent training workflows."""

    model_config = ConfigDict(extra="ignore")
    # Receipts written before versioned windows used prefix moments throughout.
    residual_feature_version: ResidualFeatureVersion = ResidualFeatureVersion.PREFIX_MOMENTS
    parent_manifest_sha256: Sha256
    correction_sha256: Sha256
    seed: int
    selected_epoch: int = Field(ge=1, le=1000)
    selected_mix: float = Field(gt=0, le=1)
    validation_segment_macro_f1: float = Field(ge=0, le=1)
    epochs_completed: int | None = Field(default=None, ge=1, le=1000)


def _validate_residual_checkpoint(evidence: TrainingEvidence, history: ResidualHistory) -> None:
    if not history.epochs and not evidence.repeat_outcomes:
        return
    if len(evidence.repeat_outcomes) != 1:
        raise ValueError("A residual training history requires one selected repeat")
    (outcome,) = evidence.repeat_outcomes
    if (
        outcome.seed != history.selected_seed
        or outcome.best_step != history.selected_epoch
        or outcome.step != len(history.epochs)
        or any(
            row.epoch != epoch or row.seed != outcome.seed
            for epoch, row in enumerate(history.epochs, 1)
        )
    ):
        raise ValueError("Residual training history differs from the selected repeat")
    scored = [row for row in history.epochs if row.validation_segment_macro_f1 is not None]
    best = max(scored, key=lambda row: cast(float, row.validation_segment_macro_f1), default=None)
    if (
        best is None
        or best.epoch != history.selected_epoch
        or best.validation_segment_macro_f1 != evidence.validation_segment_macro_f1
    ):
        raise ValueError("Residual checkpoint differs from its validation history")


class ImportedValidation(StrictModel):
    selected_seed: int
    score: float = Field(ge=0, le=1)


@dataclass(frozen=True)
class ArrayLayout:
    shape: tuple[int, ...]
    dtype: np.dtype[np.generic]
    dynamic_first: bool = False


def _layout(
    segment: SegmentExperts, temporal: torch.nn.Module, parameters: RoutedExpertsParameters
) -> dict[str, ArrayLayout]:
    layout = {
        f"{prefix}.{k}": ArrayLayout(tuple(t.shape), np.dtype("float32"))
        for prefix, network in (("segment", segment), ("tcn", temporal))
        for k, t in network.state_dict().items()
    }
    for key in ("fill", "mean", "scale"):
        layout["tcn_stats." + key] = ArrayLayout((len(TEMPORAL_NAMES),), np.dtype("float64"))
    layout["calibration.offsets"] = ArrayLayout((parameters.trees + 1,), np.dtype("int64"))
    nodes = parameters.trees * ((1 << (parameters.max_depth + 1)) - 1)
    for key in ("left", "right", "feature", "threshold", "value"):
        shape = (nodes, len(MIXTURE_WEIGHTS)) if key == "value" else (nodes,)
        layout["calibration." + key] = ArrayLayout(
            shape, np.dtype("float64" if key in ("threshold", "value") else "int64"), True
        )
    return layout


def _arrays(
    source: Path | bytes, layout: dict[str, ArrayLayout], budget: int
) -> dict[str, Weights]:
    result: dict[str, Weights] = {}
    try:
        with BytesIO(source) if isinstance(source, bytes) else open_binary_input(source) as raw:
            if raw.seek(0, 2) > _MAX_WEIGHTS:
                raise ValueError("Routed expert archive exceeds the codec size limit")
            # NPY member names are fixed by the model layout; the codec writes no ZIP comments.
            check_zip_directory(raw, len(layout), 256 * len(layout))
            with ZipFile(raw) as z:
                members = z.infolist()
                if len(members) != len(layout) or {m.filename for m in members} != {
                    k + ".npy" for k in layout
                }:
                    raise ValueError("Unexpected routed expert weight members")
                total = 0
                for member in members:
                    key = member.filename[:-4]
                    spec = layout[key]
                    if (
                        member.compress_type not in (ZIP_DEFLATED, ZIP_STORED)
                        or member.flag_bits & 1
                    ):
                        raise ValueError("Unsupported routed expert array encoding")
                    with z.open(member) as stream:
                        if np.lib.format.read_magic(stream) != (1, 0):
                            raise ValueError("Expected NPY 1.0 numeric arrays")
                        shape, fortran, dtype = np.lib.format.read_array_header_1_0(
                            stream, max_header_size=4096
                        )
                        shape_ok = (
                            shape == spec.shape
                            if not spec.dynamic_first
                            else len(shape) == len(spec.shape)
                            and 1 <= shape[0] <= spec.shape[0]
                            and shape[1:] == spec.shape[1:]
                        )
                        if not shape_ok or fortran or dtype != spec.dtype:
                            raise ValueError(f"Incompatible routed expert layout for {key}")
                        size = math.prod(shape) * dtype.itemsize
                        total += size
                        if total > budget:
                            raise ResourceBudgetExceeded(
                                "Routed expert weights exceed the inference model cache budget"
                            )
                        if total > _MAX_WEIGHTS or stream.tell() + size != member.file_size:
                            raise ValueError("Invalid routed expert array size")
                        payload = stream.read(size + 1)
                        if len(payload) != size:
                            raise ValueError("Truncated routed expert weights")
                        array = np.frombuffer(payload, dtype=dtype).reshape(shape).copy()
                        if not np.isfinite(array).all():
                            raise ValueError("Routed expert weights contain nonfinite values")
                        result[key] = array
    except (BadZipFile, EOFError, zlib.error) as exc:
        raise ValueError("Invalid routed expert archive") from exc
    return result


def _predictor(
    path: Path | bytes,
    parameters: RoutedExpertsParameters,
    scale: BlockScale,
    analysis: AnalysisConfig,
    runtime: InferenceRuntime,
    feature_version: RoutedFeatureVersion,
    *,
    correction: ResidualConfiguration | None = None,
) -> RoutedPredictor:
    with torch.random.fork_rng(devices=[]):
        segment, temporal = SegmentExperts(), temporal_network()
    layout = _layout(segment, temporal, parameters)
    if correction is not None:
        layout.update({key: ArrayLayout(*spec) for key, spec in residual_array_layout().items()})
    arrays = _arrays(path, layout, runtime.model_cache_budget_bytes)
    for prefix, m in (("segment", segment), ("tcn", temporal)):
        m.load_state_dict(
            {k: torch.from_numpy(arrays[f"{prefix}.{k}"]) for k in m.state_dict()}, strict=True
        )
        m.eval().requires_grad_(False)
    forest = UtilityForest(
        offsets=cast(IntArray, arrays["calibration.offsets"]),
        left=cast(IntArray, arrays["calibration.left"]),
        right=cast(IntArray, arrays["calibration.right"]),
        feature=cast(IntArray, arrays["calibration.feature"]),
        threshold=cast(DoubleArray, arrays["calibration.threshold"]),
        value=cast(DoubleArray, arrays["calibration.value"]),
    )
    forest.validate(parameters)
    fill, mean, std = (
        cast(DoubleArray, arrays["tcn_stats." + k]) for k in ("fill", "mean", "scale")
    )
    mask = len(TEMPORAL_NAMES) // 2
    if np.any(std <= 0) or fill[mask:].any() or mean[mask:].any() or not (std[mask:] == 1).all():
        raise ValueError("Invalid routed temporal standardization or missing-value masks")
    result = RoutedPredictor(
        segment,
        temporal,
        ExpertPreprocessing(scale, TemporalPreprocessor(fill, mean, std)),
        forest,
        analysis,
        feature_version=feature_version,
        correction=(
            ResidualCorrection.from_arrays(
                arrays, mix=correction.mix, feature_version=correction.residual_feature_version
            )
            if correction is not None
            else None
        ),
    )
    result.check_cache(runtime)
    return result


def _numeric_weights(model: RoutedPredictor, extra: Mapping[str, Weights] | None = None) -> bytes:
    arrays: dict[str, Weights] = {
        f"{prefix}.{key}": t.detach().cpu().numpy()
        for prefix, net in (("segment", model.segment), ("tcn", model.temporal))
        for key, t in net.state_dict().items()
    }
    pre = model.preprocessing.temporal
    arrays.update(
        {"tcn_stats.fill": pre.fill, "tcn_stats.mean": pre.mean, "tcn_stats.scale": pre.scale}
    )
    arrays.update({"calibration." + k: v for k, v in model.forest.arrays().items()})
    if extra is not None:
        arrays.update(extra)
    out = BytesIO()
    np.savez(out, allow_pickle=False, **arrays)
    return out.getvalue()


def _write(
    root: Path,
    records: Mapping[BundleRole, StrictModel],
    weights: bytes,
    provenance: BundleProvenance,
    feature_version: str,
) -> str:
    with output_directory(root) as stage:
        for role, record in records.items():
            write_json(stage / _ROLES[role], record.model_dump(mode="json"))
        (stage / _ROLES["weights"]).write_bytes(weights)
        manifest = ModelBundle(
            bundle_version="1.0",
            architecture_id=ARCHITECTURE_ID,
            implementation_version=VERSION,
            interface_version="1.0",
            observation_version="2.1",
            feature_version=feature_version,
            preprocessing_version=_PREPROCESSING,
            decoder_version=DECODER_VERSION,
            class_names=("sideways", "growth", "decline"),
            members=tuple(
                BundleMember(
                    role=r, path=p, size_bytes=(stage / p).stat().st_size, sha256=digest(stage / p)
                )
                for r, p in _ROLES.items()
            ),
            **provenance.model_dump(),
        )
        write_json(stage / "manifest.json", manifest.model_dump(mode="json"))
        return digest(stage / "manifest.json")


def write_fit(
    result: FitResult, root: Path, provenance: BundleProvenance, analysis: AnalysisConfig
) -> str:
    model = result.predictor
    if (
        not isinstance(result, RoutedFitResult)
        or not isinstance(model, RoutedPredictor)
        or model.workspace is None
        or model.correction is not None
    ):
        raise TypeError("Routed expert bundles require a fitted workspace predictor")
    config = NativeConfiguration.model_validate(model.workspace.model_dump())
    evidence = provenance.training
    if (
        analysis != model.analysis
        or config.analysis != analysis
        or analysis_profile_hash(analysis) != provenance.analysis_profile_sha256
        or result.environment != config.environment
        or content_hash(config.environment) != provenance.environment_sha256
        or config.training_policy.seeds != evidence.seeds
        or result.selected_seed != evidence.selected_seed
        or result.validation_score != evidence.validation_segment_macro_f1
        or set(result.selected_settings) != {"epoch"}
        or evidence.repeat_outcomes != result.repeat_outcomes
        or result.selected_router
        != model.forest.calibration_summary(
            result.selected_router.calibration_instruments, config.parameters
        )
    ):
        raise ValueError("Routed expert bundle disagrees with fitted evidence")
    validation = ValidationRecord(
        selected_seed=result.selected_seed,
        score=result.validation_score,
        selected_epoch=cast(int, result.selected_settings["epoch"]),
    )
    history = RoutedHistory.model_validate(
        {"epochs": result.history, "selected_router": result.selected_router}
    )
    validate_epoch_selection(
        ARCHITECTURE_ID, config.training_policy, validation, history, evidence.repeat_outcomes
    )
    return _write(
        root,
        {
            "configuration": config,
            "preprocessing": model.preprocessing.segment,
            "validation": validation,
            "history": history,
        },
        _numeric_weights(model),
        provenance,
        model.feature_version,
    )


def load(root: Path, manifest_sha256: str, runtime: InferenceRuntime) -> RoutedPredictor:
    runtime = InferenceRuntime.model_validate(runtime.model_dump())
    configure_torch_threads(runtime.threads)
    bundle = verify_model_bundle(
        root,
        manifest_sha256=manifest_sha256,
        architecture_id=ARCHITECTURE_ID,
        implementation_version=VERSION,
    )
    if (
        {m.role: m.path for m in bundle.members} != _ROLES
        or bundle.decoder_version != DECODER_VERSION
        or bundle.preprocessing_version != _PREPROCESSING
    ):
        raise ValueError("Incompatible routed expert codec or observation features")
    config = read_bundle_json(
        root / _ROLES["configuration"], RootModel[Configuration], limit=128 << 10
    ).root
    if isinstance(config, ResidualConfiguration):
        if bundle.feature_version != config.residual_feature_version:
            raise ValueError("Residual configuration requires observed price-shape features")
        feature_version = config.parent_features
    else:
        feature_version = RoutedFeatureVersion(bundle.feature_version)
    evidence = bundle.training
    if (
        analysis_profile_hash(config.analysis) != bundle.analysis_profile_sha256
        or content_hash(config.environment) != bundle.environment_sha256
    ):
        raise ValueError("Routed expert configuration disagrees with model provenance")
    selected_router = None
    if isinstance(config, NativeConfiguration):
        routed_experts_descriptor().validate_training_policy(config.training_policy)
        validation = read_bundle_json(root / _ROLES["validation"], ValidationRecord)
        history = read_bundle_json(root / _ROLES["history"], RoutedHistory, limit=16 << 20)
        selected_router = history.selected_router
        validate_epoch_selection(
            ARCHITECTURE_ID, config.training_policy, validation, history, evidence.repeat_outcomes
        )
        valid_seeds = config.training_policy.seeds
        selected_seed, score = validation.selected_seed, validation.score
    elif isinstance(config, ImportedConfiguration):
        imported = read_bundle_json(root / _ROLES["validation"], ImportedValidation)
        receipt = read_bundle_json(root / _ROLES["history"], ImportedHistory)
        if (
            feature_version != RoutedFeatureVersion.LOG_DIFFERENCES
            or receipt.source_manifest_sha256 != config.portable_manifest_sha256
            or evidence.repeat_outcomes
            or config.weights_sha256
            != next(m.sha256 for m in bundle.members if m.role == "weights")
        ):
            raise ValueError("Imported calibration source differs from the native envelope")
        valid_seeds = (receipt.calibration_seed,)
        selected_seed, score = imported.selected_seed, imported.score
    else:
        imported = read_bundle_json(root / _ROLES["validation"], ImportedValidation)
        residual = read_bundle_json(root / _ROLES["history"], ResidualHistory)
        _validate_residual_checkpoint(evidence, residual)
        if (
            tuple(p.manifest_sha256 for p in evidence.parent_models)
            != (residual.parent_manifest_sha256,)
            or config.mix != residual.selected_mix
            or config.weights_sha256
            != next(m.sha256 for m in bundle.members if m.role == "weights")
        ):
            raise ValueError("Residual correction differs from its fitted parent or weights")
        valid_seeds = (residual.selected_seed,)
        selected_seed, score = imported.selected_seed, imported.score
    if (
        valid_seeds != evidence.seeds
        or selected_seed != evidence.selected_seed
        or score != evidence.validation_segment_macro_f1
    ):
        raise ValueError("Routed expert validation differs from selection evidence")
    scale = read_bundle_json(root / _ROLES["preprocessing"], BlockScale)
    model = _predictor(
        root / _ROLES["weights"],
        config.parameters,
        scale,
        config.analysis,
        runtime,
        feature_version,
        correction=config if isinstance(config, ResidualConfiguration) else None,
    )
    if selected_router is not None and selected_router != model.forest.calibration_summary(
        selected_router.calibration_instruments, config.parameters
    ):
        raise ValueError("Selected router summary disagrees with saved weights")
    return model


def import_portable_bundle(
    portable_root: Path,
    output: Path,
    *,
    portable_manifest_sha256: str,
    provenance: BundleProvenance,
) -> str:
    """Wrap a verified numeric calibration with the caller's scientific evidence."""

    with open_binary_input(portable_root / "manifest.json") as stream:
        raw = stream.read((128 << 10) + 1)
    if len(raw) > 128 << 10 or hashlib.sha256(raw).hexdigest() != portable_manifest_sha256:
        raise ValueError("Portable routed expert manifest digest differs")
    metadata = decode_json(raw)
    if (
        metadata["codec"] != "regimex-retrospective-guarded-routing/1"
        or metadata["choice"] != "calibrated-trees"
        or metadata["role"] != "retained"
        or tuple(metadata["classes"]) != DIRECTION_NAMES
        or tuple(metadata["feature_names"]) != TEMPORAL_NAMES
        or metadata["grid"] != MIXTURE_WEIGHTS.tolist()
    ):
        raise ValueError("Unsupported portable routed expert model")
    scale = BlockScale.model_validate_json(json.dumps(metadata["segment_scale"]))
    config = ImportedConfiguration(
        parameters=RoutedExpertsParameters(),
        environment=metadata["environment"],
        analysis=AnalysisConfig.model_validate(metadata["decoder"]),
        portable_manifest_sha256=portable_manifest_sha256,
        weights_sha256=metadata["weights_sha256"],
    )
    evidence = provenance.training
    if (
        analysis_profile_hash(config.analysis) != provenance.analysis_profile_sha256
        or content_hash(config.environment) != provenance.environment_sha256
        or evidence.seeds != (evidence.selected_seed,)
        or evidence.repeat_outcomes
    ):
        raise ValueError("Portable routed expert source disagrees with calibration evidence")
    path = portable_root / "weights.npz"
    with open_binary_input(path) as stream:
        weights = stream.read(_MAX_WEIGHTS + 1)
    if len(weights) > _MAX_WEIGHTS or hashlib.sha256(weights).hexdigest() != config.weights_sha256:
        raise ValueError("Portable weight digest differs from its manifest")
    validation = ImportedValidation(
        score=evidence.validation_segment_macro_f1, selected_seed=evidence.selected_seed
    )
    history = ImportedHistory(
        source_manifest_sha256=portable_manifest_sha256, calibration_seed=evidence.selected_seed
    )
    # Decode the exact bytes that will be sealed, even if the transfer directory changes.
    # This portable codec calibrated the router on differences of absolute log prices.
    feature_version = RoutedFeatureVersion.LOG_DIFFERENCES
    _predictor(
        weights, config.parameters, scale, config.analysis, InferenceRuntime(), feature_version
    )
    return _write(
        output,
        {
            "configuration": config,
            "preprocessing": scale,
            "history": history,
            "validation": validation,
        },
        weights,
        provenance,
        feature_version,
    )


def import_residual_bundle(
    parent_root: Path,
    correction_path: Path,
    output: Path,
    *,
    parent_manifest_sha256: str,
    correction_sha256: str,
    selection_path: Path,
    selection_sha256: str,
    selected_epoch: int,
    mix: float,
    environment: dict[str, JsonValue],
    provenance: BundleProvenance,
    epochs: tuple[EpochRecord, ...] = (),
) -> str:
    """Seal the selected numeric correction and its verified, frozen Routed parent."""
    with open_binary_input(selection_path) as stream:
        raw_selection = stream.read((1 << 20) + 1)
    if (
        len(raw_selection) > 1 << 20
        or hashlib.sha256(raw_selection).hexdigest() != selection_sha256
    ):
        raise ValueError("Residual selection receipt differs from its pinned digest")
    decode_json(raw_selection)
    selection = ResidualSelection.model_validate_json(raw_selection)
    evidence = provenance.training
    if (
        selection.parent_manifest_sha256 != parent_manifest_sha256
        or selection.correction_sha256 != correction_sha256
        or selection.selected_epoch != selected_epoch
        or selection.selected_mix != mix
        or selection.seed != evidence.selected_seed
        or selection.validation_segment_macro_f1 != evidence.validation_segment_macro_f1
        or (selection.epochs_completed is not None and selection.epochs_completed != len(epochs))
    ):
        raise ValueError("Residual fit differs from its pinned selection receipt")
    parent = verify_model_bundle(
        parent_root,
        manifest_sha256=parent_manifest_sha256,
        architecture_id=ARCHITECTURE_ID,
        implementation_version=VERSION,
    )
    if (
        {m.role: m.path for m in parent.members} != _ROLES
        or parent.feature_version in ResidualFeatureVersion
        or parent.model_version_id == provenance.model_version_id
        or parent.analysis_profile != provenance.analysis_profile
        or parent.analysis_profile_sha256 != provenance.analysis_profile_sha256
        or content_hash(environment) != provenance.environment_sha256
        or evidence.parent_models
        != (ParentModelEvidence.from_bundle(parent, parent_manifest_sha256),)
        or evidence.seeds != (evidence.selected_seed,)
    ):
        raise ValueError("Residual fit provenance is incompatible with its frozen parent")
    history = ResidualHistory(
        parent_manifest_sha256=parent_manifest_sha256,
        correction_sha256=correction_sha256,
        selection_sha256=selection_sha256,
        selected_epoch=selected_epoch,
        selected_seed=evidence.selected_seed,
        selected_mix=mix,
        epochs=epochs,
    )
    _validate_residual_checkpoint(evidence, history)

    # Keep one private copy from verification through decoding. The caller may
    # replace the source files after the first manifest check.
    with tempfile.TemporaryDirectory(prefix="routed-parent-") as directory:
        snapshot = Path(directory)
        limits = {
            "manifest.json": MAX_BUNDLE_MANIFEST_BYTES,
            _ROLES["history"]: 16 << 20,
            _ROLES["weights"]: _MAX_WEIGHTS,
            _ROLES["configuration"]: 128 << 10,
            _ROLES["validation"]: 1 << 20,
            _ROLES["preprocessing"]: 1 << 20,
        }
        for name, limit in limits.items():
            with open_binary_input(parent_root / name) as stream:
                data = stream.read(limit + 1)
            if len(data) > limit:
                raise ValueError("Frozen routed parent exceeds its codec size limit")
            (snapshot / name).write_bytes(data)
        model = load(snapshot, parent_manifest_sha256, InferenceRuntime(threads=1))
        source = read_bundle_json(snapshot / _ROLES["configuration"], RootModel[Configuration]).root

    with open_binary_input(correction_path) as stream:
        correction = stream.read(_MAX_WEIGHTS + 1)
    if (
        len(correction) > _MAX_WEIGHTS
        or hashlib.sha256(correction).hexdigest() != correction_sha256
    ):
        raise ValueError("Residual weights differ from their selected digest")
    layout = {key: ArrayLayout(*spec) for key, spec in residual_array_layout().items()}
    arrays = _arrays(correction, layout, _MAX_WEIGHTS)
    ResidualCorrection.from_arrays(
        arrays, mix=mix, feature_version=selection.residual_feature_version
    )
    weights = _numeric_weights(model, arrays)
    if len(weights) > _MAX_WEIGHTS:
        raise ValueError("Combined routed weights exceed the codec size limit")
    configuration = ResidualConfiguration(
        parameters=source.parameters,
        environment=environment,
        analysis=model.analysis,
        parent_features=model.feature_version,
        residual_feature_version=selection.residual_feature_version,
        mix=mix,
        weights_sha256=hashlib.sha256(weights).hexdigest(),
    )
    return _write(
        output,
        {
            "configuration": configuration,
            "preprocessing": model.preprocessing.segment,
            "history": history,
            "validation": ImportedValidation(
                selected_seed=evidence.selected_seed,
                score=evidence.validation_segment_macro_f1,
            ),
        },
        weights,
        provenance,
        selection.residual_feature_version,
    )

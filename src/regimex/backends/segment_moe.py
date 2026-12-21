"""Train and restore Segment MoE from workspace observations."""

import copy
import platform
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Literal, cast

import numpy as np
import torch
from pydantic import Field, JsonValue, field_validator
from torch import Tensor, nn

from regimex.backends import SEGMENT_MOE_VERSION
from regimex.backends.checkpoints import ValidationCheckpoints
from regimex.backends.epoch_history import (
    HistoryRecord,
    ValidationRecord,
    validate_epoch_selection,
)
from regimex.backends.segment_moe_features import (
    CURRENT_SEGMENT_FEATURES,
    SegmentFeatureVersion,
    segment_features,
)
from regimex.backends.segment_moe_layout import (
    BLOCK_FEATURE_COUNT,
    CONTEXT_LENGTH,
    SEGMENT_FEATURE_COUNT,
)
from regimex.backends.segment_moe_network import SegmentMoE
from regimex.contracts import MAX_STEPS, StrictModel
from regimex.directions import DIRECTION_NAMES, AnalysisConfig
from regimex.features import DoubleArray, IntArray
from regimex.model_bundles import (
    BundleMember,
    BundleRole,
    ModelBundle,
    RepeatOutcome,
    analysis_profile_hash,
    read_bundle_json,
    verify_model_bundle,
)
from regimex.model_contracts import (
    BundleProvenance,
    FitResult,
    HistoryCallback,
    ObservationInputs,
    SelectionEvaluator,
    TrainingInputs,
    require_observation_inputs,
    score_checkpoint,
)
from regimex.model_registry import (
    SEGMENT_MOE_ID,
    InferenceRuntime,
    SegmentMoEParameters,
    TrainingPolicy,
    TrainingPolicySpec,
    TrainingRuntime,
    validate_segment_moe_policy,
)
from regimex.probabilities import probabilities_valid
from regimex.resource_limits import ResourceBudgetExceeded
from regimex.storage import content_hash, digest, output_directory, write_json
from regimex.torch_runtime import configure_torch_threads

VERSION = SEGMENT_MOE_VERSION
PREPROCESSING = "segment-moe-block-standardization/1.0"
_ROLES: dict[BundleRole, str] = {
    "configuration": "configuration.json",
    "history": "history.json",
    "weights": "weights.f32",
    "preprocessing": "preprocessing.json",
    "validation": "validation.json",
}
type _Moments = Annotated[
    tuple[float, ...], Field(min_length=BLOCK_FEATURE_COUNT, max_length=BLOCK_FEATURE_COUNT)
]


class BlockScale(StrictModel):
    mean: _Moments
    scale: Annotated[
        tuple[Annotated[float, Field(gt=0)], ...],
        Field(min_length=BLOCK_FEATURE_COUNT, max_length=BLOCK_FEATURE_COUNT),
    ]

    @classmethod
    def fit(cls, blocks: Tensor) -> BlockScale:
        values = blocks.to(dtype=torch.float64)
        return cls(
            mean=tuple(values.mean(dim=0).tolist()),
            scale=tuple(values.std(dim=0, correction=0).clamp_min(1e-4).tolist()),
        )

    def transform(self, blocks: Tensor) -> Tensor:
        mean = blocks.new_tensor(self.mean, dtype=torch.float64)
        scale = blocks.new_tensor(self.scale, dtype=torch.float64)
        return ((blocks - mean) / scale).clamp(-7, 7).to(dtype=blocks.dtype)


class Configuration(StrictModel):
    codec_version: Literal["segment-moe/1.0"] = "segment-moe/1.0"
    parameters: SegmentMoEParameters
    training_policy: TrainingPolicy
    training_runtime: TrainingRuntime
    analysis: AnalysisConfig
    environment: dict[str, JsonValue]

    @field_validator("codec_version", mode="before")
    @classmethod
    def read_previous_codec_name(cls, value: object) -> object:
        return "segment-moe/1.0" if value == "direction-persistence/1.0" else value


@dataclass(frozen=True)
class SegmentTable:
    spans: IntArray
    contexts: Tensor
    blocks: Tensor
    row_count: int

    @classmethod
    def prepare(
        cls,
        inputs: ObservationInputs,
        config: AnalysisConfig,
        check_budget: Callable[[], None] | None = None,
        *,
        feature_version: SegmentFeatureVersion = CURRENT_SEGMENT_FEATURES,
    ) -> SegmentTable:
        require_observation_inputs(inputs)
        spans, contexts, blocks = [], [], []
        offset = 0
        for rows in inputs.observations:
            if check_budget:
                check_budget()
            sequence_spans, context, block = segment_features(
                tuple(rows), config, version=feature_version
            )
            if len(inputs.observations) == 1:
                return cls(
                    sequence_spans, torch.from_numpy(context), torch.from_numpy(block), len(rows)
                )
            spans.append(sequence_spans + offset)
            contexts.append(context)
            blocks.append(block)
            offset += len(rows)
        return cls(
            np.concatenate(spans),
            torch.from_numpy(np.concatenate(contexts)),
            torch.from_numpy(np.concatenate(blocks)),
            offset,
        )

    def standardized(self, scale: BlockScale) -> SegmentTable:
        return replace(self, blocks=scale.transform(self.blocks))

    @torch.inference_mode()
    def predict(
        self, network: nn.Module, batch_size: int, check_budget: Callable[[], None] | None = None
    ) -> DoubleArray:
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("Segment inference batch size must be a positive integer")
        # The decoder determines availability. Uniform scores keep every original step aligned.
        result = np.full((self.row_count, 3), 1 / 3, dtype=np.float64)
        device = next(network.parameters()).device
        for start in range(0, len(self.spans), batch_size):
            if check_budget is not None:
                check_budget()
            stop = start + batch_size
            contexts = self.contexts[start:stop].to(device)
            blocks = self.blocks[start:stop].to(device)
            probabilities = network(contexts, blocks).to(device="cpu", dtype=torch.float64).numpy()
            spans = self.spans[start:stop]
            lefts, rights = spans.T
            # Bound the temporary repeat to one instrument grid. Long spans
            # can fill the destination directly without an expanded copy.
            if (
                len(spans) >= 16
                and len(probabilities) == len(spans)
                and 0 <= lefts[0] <= rights[-1] <= self.row_count
                and rights[-1] - lefts[0] <= MAX_STEPS
                and np.array_equal(lefts[1:], rights[:-1])
                and np.all(rights >= lefts)
            ):
                result[lefts[0] : rights[-1]] = np.repeat(probabilities, rights - lefts, axis=0)
            else:
                for (left, right), prob in zip(spans, probabilities, strict=True):
                    result[left:right] = prob
        probabilities_valid(result, self.row_count)
        return result


@dataclass(frozen=True)
class SegmentMoEPredictor:
    model: SegmentMoE
    scale: BlockScale
    configuration: Configuration
    feature_version: SegmentFeatureVersion = CURRENT_SEGMENT_FEATURES
    architecture_id = SEGMENT_MOE_ID
    implementation_version = VERSION
    class_names = DIRECTION_NAMES

    @property
    def analysis(self) -> AnalysisConfig:
        return self.configuration.analysis

    def predict(self, inputs: ObservationInputs, *, runtime: InferenceRuntime) -> DoubleArray:
        InferenceRuntime.model_validate(runtime.model_dump())
        _check_cache_budget(self.model, runtime)
        configure_torch_threads(runtime.threads)
        table = SegmentTable.prepare(inputs, self.analysis, feature_version=self.feature_version)
        return table.standardized(self.scale).predict(self.model, runtime.max_batch_size)


def _weight_bytes(model: SegmentMoE) -> int:
    return sum(tensor.numel() * tensor.element_size() for tensor in model.state_dict().values())


def _check_cache_budget(model: SegmentMoE, runtime: InferenceRuntime) -> None:
    # The bundle also stores two float64 moments per block feature.
    if _weight_bytes(model) + 2 * 8 * BLOCK_FEATURE_COUNT > runtime.model_cache_budget_bytes:
        raise ResourceBudgetExceeded("Segment MoE exceeds the inference model cache budget")


def _load_weights(model: SegmentMoE, path: Path) -> None:
    state = model.state_dict()
    size = _weight_bytes(model)
    with path.open("rb") as stream:
        data = stream.read(size + 1)
    if len(data) != size:
        raise ValueError("Segment MoE weights do not match the configured layout")
    values = np.frombuffer(data, dtype="<f4")
    if not np.isfinite(values).all():
        raise ValueError("Segment MoE weights contain nonfinite values")
    first = 0
    for name, template in sorted(state.items()):
        stop = first + template.numel()
        state[name] = torch.from_numpy(values[first:stop].astype(np.float32)).reshape(
            template.shape
        )
        first = stop
    model.load_state_dict(state)


@dataclass(frozen=True)
class TrainingSegments:
    contexts: Tensor
    blocks: Tensor
    targets: Tensor
    weights: Tensor

    @classmethod
    def from_table(
        cls, table: SegmentTable, labels: IntArray, reliability: DoubleArray | None = None
    ) -> TrainingSegments:
        # Prefix differences count known labels in each variable-length segment.
        observed = labels[:, None] == np.arange(len(DIRECTION_NAMES))
        starts, stops = table.spans.T
        if (
            len(starts)
            and starts[0] == 0
            and stops[-1] == len(labels)
            and np.array_equal(starts[1:], stops[:-1])
            and np.all(stops > starts)
        ):
            counts = np.add.reduceat(observed, starts, axis=0, dtype=np.int64)
        else:
            prefix = np.zeros((len(labels) + 1, len(DIRECTION_NAMES)), dtype=np.int64)
            np.cumsum(observed, axis=0, out=prefix[1:])
            counts = prefix[stops] - prefix[starts]
        if not counts.sum(axis=0).all():
            raise ValueError("Segment MoE requires training segments for all three directions")
        labeled_steps = counts.sum(axis=1)
        keep = labeled_steps > 0
        if keep.all():
            contexts, blocks = table.contexts.clone(), table.blocks.clone()
        else:
            contexts, blocks = table.contexts[keep], table.blocks[keep]
            counts, labeled_steps = counts[keep], labeled_steps[keep]
        # Preserve the segment-length prior when downweighting sensitive labels.
        weights = np.sqrt(labeled_steps)
        if reliability is None:
            distribution = counts / labeled_steps[:, None]
        else:
            if (
                reliability.shape != labels.shape
                or not ((reliability > 0) & (reliability <= 1)).all()
            ):
                raise ValueError("Reference reliability must lie in (0, 1] for every step")
            prefix_weight = np.zeros((len(labels) + 1, len(DIRECTION_NAMES)))
            np.cumsum(observed * reliability[:, None], axis=0, out=prefix_weight[1:])
            mass = prefix_weight[stops[keep]] - prefix_weight[starts[keep]]
            totals = mass.sum(axis=1)
            if not (totals > 0).all():
                raise ValueError("Each labeled segment needs positive training weight")
            distribution = mass / totals[:, None]
            weights *= totals / labeled_steps
        return cls(
            contexts,
            blocks,
            torch.tensor(distribution, dtype=torch.float32),
            torch.tensor(weights, dtype=torch.float32),
        )


def _train_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    segments: TrainingSegments,
    rng: np.random.Generator,
    batch_size: int,
    check_budget: Callable[[], None],
) -> float:
    device = next(model.parameters()).device
    order = torch.from_numpy(rng.permutation(len(segments.weights)))
    total_loss = 0.0
    total_weight = float(segments.weights.sum())
    mean_weight = total_weight / len(order)
    for start in range(0, len(order), batch_size):
        check_budget()
        batch = order[start : start + batch_size]
        predictions = model(segments.contexts[batch].to(device), segments.blocks[batch].to(device))
        targets = segments.targets[batch].to(device)
        weights = segments.weights[batch].to(device)
        cross_entropy = -(targets * predictions.clamp_min(1e-7).log()).sum(dim=1)
        weighted_loss = cross_entropy.dot(weights)
        optimizer.zero_grad(set_to_none=True)
        # A batch estimates the full weighted objective, even if it has only one segment.
        torch.autograd.backward(weighted_loss / (len(batch) * mean_weight))
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        total_loss += float(weighted_loss.detach())
    return total_loss / total_weight


@dataclass(frozen=True)
class _Checkpoint:
    model: SegmentMoE
    seed: int
    epoch: int
    score: float


def _select_checkpoint(
    segments: TrainingSegments,
    validation: SegmentTable,
    *,
    width: int,
    device: str,
    policy: TrainingPolicy,
    evaluator: SelectionEvaluator,
    on_history: HistoryCallback | None,
    on_repeat_end: Callable[[RepeatOutcome], None],
    check_budget: Callable[[], None],
) -> tuple[list[dict[str, JsonValue]], _Checkpoint]:
    history: list[dict[str, JsonValue]] = []
    best: _Checkpoint | None = None
    with torch.random.fork_rng(devices=[]):
        for seed in policy.seeds:
            torch.default_generator.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = SegmentMoE(width).to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=policy.learning_rate, weight_decay=policy.weight_decay
            )
            checkpoints = ValidationCheckpoints()
            for epoch in range(1, policy.epochs + 1):
                model.train()
                loss = _train_epoch(
                    model, optimizer, segments, rng, policy.batch_size, check_budget
                )
                row: dict[str, JsonValue] = {"seed": seed, "epoch": epoch, "training_loss": loss}
                if epoch in (1, policy.epochs) or epoch % policy.validation_interval == 0:
                    check_budget()
                    model.eval()
                    measurements = score_checkpoint(
                        evaluator, validation.predict(model, 128, check_budget)
                    )
                    row.update(measurements.model_dump())
                    score = measurements.validation_segment_macro_f1
                    if best is None or score > best.score:
                        best = _Checkpoint(copy.deepcopy(model), seed, epoch, score)
                    checkpoints.observe(epoch, score)
                history.append(row)
                stop_reason = checkpoints.epoch_stop_reason(epoch, policy)
                checkpoints.report(
                    seed,
                    epoch,
                    row,
                    stop_reason,
                    on_history=on_history,
                    on_repeat_end=on_repeat_end,
                )
                if stop_reason:
                    break
    # Every seed is evaluated at its first and last epoch.
    assert best is not None
    return history, best


class SegmentMoEBackend:
    architecture_id = SEGMENT_MOE_ID
    implementation_version = VERSION

    def fit(
        self,
        training: TrainingInputs,
        validation: ObservationInputs,
        *,
        parameters: StrictModel,
        policy: TrainingPolicySpec,
        analysis: AnalysisConfig,
        runtime: TrainingRuntime,
        evaluator: SelectionEvaluator,
    ) -> FitResult:
        if type(training) is not TrainingInputs or type(parameters) is not SegmentMoEParameters:
            raise TypeError("Segment MoE requires TrainingInputs and SegmentMoEParameters")
        require_observation_inputs(validation)
        parameters = SegmentMoEParameters.model_validate(parameters.model_dump())
        if (parameters.label_weighting == "stability") != (training.label_weights is not None):
            raise ValueError("Segment MoE label weights must match the selected weighting policy")
        validate_segment_moe_policy(policy)
        assert isinstance(policy, TrainingPolicy)
        TrainingPolicy.model_validate(policy.model_dump())
        TrainingRuntime.model_validate(runtime.model_dump())
        configure_torch_threads(runtime.threads)
        AnalysisConfig.model_validate(analysis.model_dump())
        if {item.experiment_id for item in training.observations.info} & {
            item.experiment_id for item in validation.info
        }:
            raise ValueError("training and validation experiments must be disjoint")
        total = training.observations.row_count + validation.row_count
        if 2048 * total + (4 << 20) > runtime.memory_budget_bytes:
            raise ResourceBudgetExceeded("Segment MoE inputs exceed the training memory budget")
        deadline = time.monotonic() + runtime.time_budget_seconds

        def check_budget() -> None:
            if time.monotonic() >= deadline:
                raise ResourceBudgetExceeded("Segment MoE exceeded the training time budget")

        train = SegmentTable.prepare(training.observations, analysis, check_budget)
        valid = SegmentTable.prepare(validation, analysis, check_budget)
        if not len(train.spans):
            raise ValueError("no observable training segments")
        scale = BlockScale.fit(train.blocks)
        segments = TrainingSegments.from_table(
            train.standardized(scale), training.targets, training.label_weights
        )
        valid = valid.standardized(scale)
        outcomes: list[RepeatOutcome] = []
        history, checkpoint = _select_checkpoint(
            segments,
            valid,
            width=parameters.hidden_width,
            device=runtime.device,
            policy=policy,
            evaluator=evaluator,
            on_history=training.on_history,
            on_repeat_end=outcomes.append,
            check_budget=check_budget,
        )
        check_budget()
        environment: dict[str, JsonValue] = {
            "python": platform.python_version(),
            "packages": {name: version(name) for name in ("regimex", "numpy", "torch")},
        }
        config = Configuration(
            parameters=parameters,
            training_policy=policy,
            training_runtime=runtime,
            analysis=analysis,
            environment=environment,
        )
        predictor = SegmentMoEPredictor(checkpoint.model.requires_grad_(False), scale, config)
        return FitResult(
            predictor,
            tuple(history),
            checkpoint.seed,
            checkpoint.score,
            {"epoch": checkpoint.epoch},
            environment,
            repeat_outcomes=tuple(outcomes),
        )

    def write_bundle(
        self,
        result: FitResult,
        root: Path,
        *,
        provenance: BundleProvenance,
        analysis: AnalysisConfig,
    ) -> str:
        predictor = result.predictor
        if not isinstance(predictor, SegmentMoEPredictor):
            raise TypeError("Segment MoE bundles require a fitted Segment MoE predictor")
        config = predictor.configuration
        if (
            analysis != config.analysis
            or analysis_profile_hash(analysis) != provenance.analysis_profile_sha256
            or result.environment != config.environment
            or content_hash(config.environment) != provenance.environment_sha256
            or provenance.training.seeds != config.training_policy.seeds
            or result.selected_seed != provenance.training.selected_seed
            or result.validation_score != provenance.training.validation_segment_macro_f1
            or set(result.selected_settings) != {"epoch"}
        ):
            raise ValueError("Segment MoE bundle provenance differs from its fitted configuration")
        validation = ValidationRecord(
            selected_seed=result.selected_seed,
            score=result.validation_score,
            selected_epoch=cast(int, result.selected_settings["epoch"]),
        )
        history = HistoryRecord.model_validate({"epochs": result.history})
        validate_epoch_selection(
            "Segment MoE",
            config.training_policy,
            validation,
            history,
            provenance.training.repeat_outcomes,
        )
        with output_directory(root) as out:
            for role, doc in [
                ("configuration", config),
                ("preprocessing", predictor.scale),
                ("validation", validation),
                ("history", history),
            ]:
                write_json(out / _ROLES[cast(BundleRole, role)], doc.model_dump(mode="json"))
            with (out / _ROLES["weights"]).open("wb") as stream:
                for _, tensor in sorted(predictor.model.state_dict().items()):
                    values = tensor.detach().cpu().numpy().astype("<f4", copy=False)
                    if not np.isfinite(values).all():
                        raise ValueError("Segment MoE contains nonfinite weights")
                    stream.write(values.tobytes())
            members = tuple(
                BundleMember(
                    path=path,
                    role=role,
                    size_bytes=(out / path).stat().st_size,
                    sha256=digest(out / path),
                )
                for role, path in _ROLES.items()
            )
            bundle = ModelBundle(
                bundle_version="1.0",
                architecture_id=SEGMENT_MOE_ID,
                implementation_version=VERSION,
                interface_version="1.0",
                observation_version="2.1",
                feature_version=predictor.feature_version.value,
                preprocessing_version=PREPROCESSING,
                decoder_version=analysis.decoder_version,
                class_names=("sideways", "growth", "decline"),
                members=members,
                **provenance.model_dump(),
            )
            write_json(out / "manifest.json", bundle.model_dump(mode="json"))
            checksum = digest(out / "manifest.json")
        return checksum

    def load_bundle(
        self, root: Path, *, manifest_sha256: str, runtime: InferenceRuntime
    ) -> SegmentMoEPredictor:
        InferenceRuntime.model_validate(runtime.model_dump())
        configure_torch_threads(runtime.threads)
        bundle = verify_model_bundle(
            root,
            manifest_sha256=manifest_sha256,
            architecture_id=SEGMENT_MOE_ID,
            implementation_version=VERSION,
        )
        if bundle.member_paths != _ROLES or bundle.preprocessing_version not in (
            PREPROCESSING,
            "persistence-block-standardization/1.0",
        ):
            raise ValueError("incompatible Segment MoE bundle codec or feature layout")
        feature_version = SegmentFeatureVersion.from_bundle(bundle.feature_version)
        config = read_bundle_json(root / _ROLES["configuration"], Configuration, limit=128 << 10)
        scale = read_bundle_json(root / _ROLES["preprocessing"], BlockScale, limit=128 << 10)
        validation = read_bundle_json(
            root / _ROLES["validation"], ValidationRecord, limit=128 << 10
        )
        history = read_bundle_json(root / _ROLES["history"], HistoryRecord, limit=16 << 20)
        validate_segment_moe_policy(config.training_policy)
        validate_epoch_selection(
            "Segment MoE",
            config.training_policy,
            validation,
            history,
            bundle.training.repeat_outcomes,
        )
        if (
            not bundle.matches_analysis(config.analysis)
            or content_hash(config.environment) != bundle.environment_sha256
            or bundle.training.seeds != config.training_policy.seeds
            or bundle.training.selected_seed != validation.selected_seed
            or bundle.training.validation_segment_macro_f1 != validation.score
        ):
            raise ValueError("Segment MoE configuration differs from manifest provenance")
        with torch.random.fork_rng(devices=[]):
            model = SegmentMoE(config.parameters.hidden_width)
        _check_cache_budget(model, runtime)
        _load_weights(model, root / _ROLES["weights"])
        model.to(runtime.device)
        return SegmentMoEPredictor(
            model.eval().requires_grad_(False),
            scale,
            config,
            feature_version,
        )


def create_backend() -> SegmentMoEBackend:
    return SegmentMoEBackend()


def probe_runtime(device: str) -> None:
    if device != "cpu":
        raise ValueError("Segment MoE supports CPU execution only")
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        p = SegmentMoE(4)(
            torch.zeros(1, CONTEXT_LENGTH, SEGMENT_FEATURE_COUNT),
            torch.zeros(1, BLOCK_FEATURE_COUNT),
        )
        probabilities_valid(p.double().numpy(), 1)

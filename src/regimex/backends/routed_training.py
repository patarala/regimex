"""Fit neural experts and calibrate mixture utilities on separate training groups."""

import copy
import hashlib
import platform
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from importlib.metadata import version
from itertools import pairwise

import numpy as np
import torch
from pydantic import JsonValue

from regimex.backends.checkpoints import ValidationCheckpoints
from regimex.backends.routed_experts import (
    ExpertPreprocessing,
    InstrumentFeatures,
    RoutedFitResult,
    RoutedPredictor,
    SegmentExperts,
    WorkspaceSettings,
    temporal_network,
)
from regimex.backends.routed_forest import (
    CURRENT_ROUTED_FEATURES,
    UtilityForest,
    action_utilities,
    router_features,
)
from regimex.backends.segment_moe import BlockScale, SegmentTable, TrainingSegments, _train_epoch
from regimex.backends.tcn import _activation_bytes, fit_preprocessing
from regimex.contracts import StrictModel
from regimex.directions import DIRECTION_NAMES, AnalysisConfig, Direction, DirectionSpan
from regimex.features import IntArray
from regimex.model_bundles import RepeatOutcome
from regimex.model_contracts import (
    FitResult,
    ObservationInputs,
    SelectionEvaluator,
    TrainingInputs,
    require_observation_inputs,
    score_checkpoint,
)
from regimex.model_registry import (
    RoutedExpertsParameters,
    TCNParameters,
    TrainingPolicy,
    TrainingPolicySpec,
    TrainingRuntime,
    routed_experts_descriptor,
)
from regimex.resource_limits import ResourceBudgetExceeded
from regimex.segmentation import DecoderGrid
from regimex.temporal import TCNClassifier, temporal_loss_weights, train_tcn_epoch
from regimex.torch_runtime import configure_torch_threads


def _sequences(training: TrainingInputs, indices: list[int]) -> TrainingInputs:
    inputs = training.observations
    offsets = np.r_[0, np.cumsum([info.step_count for info in inputs.info])]
    return TrainingInputs(
        ObservationInputs(
            tuple(inputs.info[i] for i in indices),
            tuple(inputs.observations[i] for i in indices),
            tuple(inputs.time_grids[i] for i in indices),
            tuple(inputs.instruments[i] for i in indices),
        ),
        np.concatenate([training.targets[offsets[i] : offsets[i + 1]] for i in indices]),
        group_ids=tuple(training.group_ids[i] for i in indices)
        if training.group_ids is not None
        else None,
    )


def calibration_split(training: TrainingInputs) -> tuple[TrainingInputs, TrainingInputs]:
    groups = training.group_ids or tuple(i.experiment_id for i in training.observations.info)
    support: dict[str, IntArray] = {}
    offset = 0
    for group, info in zip(groups, training.observations.info, strict=True):
        labels = training.targets[offset : offset + info.step_count]
        support.setdefault(group, np.zeros(3, dtype=np.int64))[:] += np.bincount(
            labels[labels >= 0], minlength=3
        )
        offset += info.step_count
    # Reserve one fifth of labeled groups, independent of upload order or repeat seed.
    # A rare direction confined to a single group must remain available to both neural experts.
    remaining = np.sum(list(support.values()), axis=0)
    labeled = [group for group, counts in support.items() if counts.any()]
    calibration_groups = (len(labeled) + 4) // 5
    held_out = set()
    for group in sorted(labeled, key=lambda key: hashlib.sha256(key.encode()).digest()):
        counts = support[group]
        if (remaining - counts > 0).all():
            held_out.add(group)
            remaining -= counts
            if len(held_out) >= calibration_groups:
                break
    if not held_out:
        raise ValueError(
            "Routed experts need a labeled calibration group separate from expert groups "
            "covering all three directions"
        )
    return (
        _sequences(training, [i for i, g in enumerate(groups) if g not in held_out]),
        _sequences(training, [i for i, g in enumerate(groups) if g in held_out]),
    )


def _references(labels: IntArray, instrument_id: str) -> tuple[DirectionSpan, ...]:
    edges = [0, *(np.flatnonzero(np.diff(labels)) + 1), len(labels)]
    return tuple(
        DirectionSpan(
            instrument_id=instrument_id,
            start=int(a),
            stop=int(b),
            direction=Direction(DIRECTION_NAMES[labels[a]]),
            status="observed",
        )
        for a, b in pairwise(edges)
        if labels[a] >= 0
    )


@dataclass(frozen=True)
class CalibrationSeries:
    instrument: InstrumentFeatures
    reference: tuple[DirectionSpan, ...]
    grid: DecoderGrid
    group: str


def _calibration_series(
    calibration: TrainingInputs,
    transform: ExpertPreprocessing,
    analysis: AnalysisConfig,
    check_budget: Callable[[], None],
) -> list[CalibrationSeries]:
    result = []
    offset = 0
    observations = calibration.observations
    groups = calibration.group_ids or tuple(i.experiment_id for i in observations.info)
    for instrument, group in zip(
        transform.instruments(observations, analysis, check_budget), groups, strict=True
    ):
        rows = instrument.rows
        labels = calibration.targets[offset : offset + len(rows)]
        reference = _references(labels, rows[0].instrument_id)
        if reference:
            result.append(
                CalibrationSeries(instrument, reference, DecoderGrid(rows, analysis), group)
            )
        offset += len(rows)
    return result


def _router(
    calibration: list[CalibrationSeries],
    segment_model: SegmentExperts,
    temporal_model: TCNClassifier,
    parameters: RoutedExpertsParameters,
    seed: int,
    check_budget: Callable[[], None],
) -> UtilityForest:
    x, y, weights = [], [], []
    group_counts = Counter(item.group for item in calibration)
    can_split = UtilityForest.can_split(len(calibration), parameters)
    for item in calibration:
        check_budget()
        segment = item.instrument.segment_probabilities(segment_model, 128)
        temporal = item.instrument.temporal_probabilities(temporal_model)
        if can_split:
            x.append(
                router_features(
                    item.instrument.rows,
                    segment,
                    temporal,
                    version=item.instrument.preprocessing.feature_version,
                )
            )
        y.append(action_utilities(item.reference, item.grid, segment, temporal))
        weights.append(1 / group_counts[item.group])
    check_budget()
    features = np.stack(x) if can_split else None
    return UtilityForest.fit(features, np.stack(y), np.array(weights), parameters, seed)


@torch.random.fork_rng(devices=[])
def fit(
    training: TrainingInputs,
    validation: ObservationInputs,
    *,
    parameters: StrictModel,
    policy: TrainingPolicySpec,
    analysis: AnalysisConfig,
    runtime: TrainingRuntime,
    evaluator: SelectionEvaluator,
) -> FitResult:
    if type(training) is not TrainingInputs or not isinstance(parameters, RoutedExpertsParameters):
        raise TypeError("Routed experts require supervised inputs and routed expert parameters")
    require_observation_inputs(validation)
    routed_experts_descriptor().validate_training_policy(policy)
    assert isinstance(policy, TrainingPolicy)
    policy = TrainingPolicy.model_validate(policy.model_dump())
    parameters = RoutedExpertsParameters.model_validate(parameters.model_dump())
    analysis = AnalysisConfig.model_validate(analysis.model_dump())
    runtime = TrainingRuntime.model_validate(runtime.model_dump())
    configure_torch_threads(runtime.threads)
    if {r.experiment_id for r in training.observations.info} & {
        r.experiment_id for r in validation.info
    }:
        raise ValueError("Training and validation experiments must be disjoint")
    deadline = time.monotonic() + runtime.time_budget_seconds

    def check_budget() -> None:
        if time.monotonic() >= deadline:
            raise ResourceBudgetExceeded("Routed experts exceeded the training time budget")

    rows = training.observations.row_count + validation.row_count
    tcn_parameters = TCNParameters()
    # Training pads batches of shuffled sequences. Validation predicts one instrument at a time.
    peak_activation = max(
        _activation_bytes(
            tcn_parameters,
            min(policy.batch_size, len(training.observations.info)),
            max(r.step_count for r in training.observations.info),
        ),
        _activation_bytes(tcn_parameters, 1, max(r.step_count for r in validation.info)),
    )
    if (
        2304 * rows
        + peak_activation
        + (8 << 20)
        + parameters.trees * (2 ** (parameters.max_depth + 1)) * 192
        > runtime.memory_budget_bytes
    ):
        raise ResourceBudgetExceeded(
            "Routed expert inputs and activations exceed the training memory budget"
        )
    torch.use_deterministic_algorithms(True)
    expert, calibration = calibration_split(training)
    feature_version = CURRENT_ROUTED_FEATURES
    segments = SegmentTable.prepare(
        expert.observations, analysis, check_budget, feature_version=feature_version.segment_version
    )
    if not len(segments.spans):
        raise ValueError("Routed experts require observable training segments")
    scale = BlockScale.fit(segments.blocks)
    examples = TrainingSegments.from_table(segments.standardized(scale), expert.targets)
    temporal, prepared = fit_preprocessing(expert.observations, check_budget=check_budget)
    transform = ExpertPreprocessing(scale, temporal, feature_version)
    class_weights, weights = temporal_loss_weights(
        expert.targets, prepared.offsets, tcn_parameters.interval_weight_power
    )
    sources = _calibration_series(calibration, transform, analysis, check_budget)
    valid = list(transform.instruments(validation, analysis, check_budget))
    environment: dict[str, JsonValue] = {
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("regimex", "torch", "numpy", "scikit-learn")},
    }
    config = WorkspaceSettings(
        parameters=parameters,
        training_policy=policy,
        training_runtime=runtime,
        analysis=analysis,
        environment=environment,
    )
    best: RoutedPredictor | None = None
    best_seed = best_epoch = 0
    best_score = -1.0
    outcomes: list[RepeatOutcome] = []
    history: list[dict[str, JsonValue]] = []
    for seed in policy.seeds:
        torch.default_generator.manual_seed(seed)
        rng = np.random.default_rng(seed)
        segment_model, temporal_model = SegmentExperts(), temporal_network()
        segment_optimizer, temporal_optimizer = (
            torch.optim.AdamW(
                m.parameters(), lr=policy.learning_rate, weight_decay=policy.weight_decay
            )
            for m in (segment_model, temporal_model)
        )
        checks = ValidationCheckpoints()
        for epoch in range(1, policy.epochs + 1):
            segment_model.train()
            segment_loss = _train_epoch(
                segment_model, segment_optimizer, examples, rng, policy.batch_size, check_budget
            )
            temporal_loss = train_tcn_epoch(
                temporal_model,
                temporal_optimizer,
                prepared,
                expert.targets,
                class_weights,
                weights,
                rng=rng,
                batch_size=policy.batch_size,
                smoothing=tcn_parameters.smoothing,
                check_budget=check_budget,
            )
            row: dict[str, JsonValue] = {
                "seed": seed,
                "epoch": epoch,
                "training_loss": (segment_loss + temporal_loss) / 2,
            }
            if epoch in (1, policy.epochs) or epoch % policy.validation_interval == 0:
                segment_model.eval()
                temporal_model.eval()
                forest = _router(
                    sources,
                    segment_model,
                    temporal_model,
                    parameters,
                    seed,
                    check_budget,
                )
                predictor = RoutedPredictor(
                    segment_model,
                    temporal_model,
                    transform,
                    forest,
                    analysis,
                    config,
                )

                scores = score_checkpoint(
                    evaluator, predictor.predictions(valid, 128, validation.row_count, check_budget)
                )
                row.update(scores.model_dump())
                score = scores.validation_segment_macro_f1
                checks.observe(epoch, score)
                if score > best_score:
                    best_score, best_epoch, best_seed = score, epoch, seed
                    best = replace(
                        predictor,
                        segment=copy.deepcopy(segment_model).requires_grad_(False),
                        temporal=copy.deepcopy(temporal_model).requires_grad_(False),
                    )
            history.append(row)
            reason = checks.epoch_stop_reason(epoch, policy)
            checks.report(
                seed,
                epoch,
                row,
                reason,
                on_history=training.on_history,
                on_repeat_end=outcomes.append,
            )
            if reason:
                break
    check_budget()
    assert best is not None
    return RoutedFitResult(
        best,
        tuple(history),
        best_seed,
        best_score,
        {"epoch": best_epoch},
        environment,
        tuple(outcomes),
        selected_router=best.forest.calibration_summary(len(sources), parameters),
    )

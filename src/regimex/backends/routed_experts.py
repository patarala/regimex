"""Combine temporal and segment neural predictions using per-instrument utilities."""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Final

import numpy as np
import torch
from pydantic import JsonValue
from torch import Tensor, nn

from regimex.backends import ROUTED_EXPERTS_VERSION
from regimex.backends.price_layout import PriceTransform
from regimex.backends.price_segments import PriceBlock, observed_prices
from regimex.backends.routed_forest import (
    CURRENT_ROUTED_FEATURES,
    RoutedFeatureVersion,
    RouterCalibration,
    UtilityForest,
    router_features,
)
from regimex.backends.routed_residual import ResidualCorrection
from regimex.backends.segment_moe import BlockScale, SegmentTable
from regimex.backends.segment_moe_features import segment_features_from_blocks
from regimex.backends.segment_moe_layout import (
    BLOCK_FEATURE_COUNT,
    CONTEXT_LENGTH,
    GATE_WIDTH,
    NEIGHBOR_RADIUS,
    SEGMENT_FEATURE_COUNT,
)
from regimex.backends.segment_moe_network import AccumulationExpert, ContextExpert
from regimex.backends.tcn import prepare_observations
from regimex.backends.tcn_layout import DEFAULT_DILATIONS, TEMPORAL_NAMES, TemporalLayout
from regimex.contracts import StrictModel
from regimex.directions import DIRECTION_NAMES, AnalysisConfig
from regimex.exports import ExportObservation
from regimex.features import DoubleArray
from regimex.model_contracts import (
    BundleProvenance,
    FitResult,
    ObservationInputs,
    SelectionEvaluator,
    TrainingInputs,
    require_observation_inputs,
)
from regimex.model_registry import (
    InferenceRuntime,
    RoutedExpertsParameters,
    TrainingPolicy,
    TrainingPolicySpec,
    TrainingRuntime,
)
from regimex.prediction_inputs import PreparedPredictionInputs
from regimex.probabilities import probabilities_valid
from regimex.resource_limits import ResourceBudgetExceeded
from regimex.temporal import (
    TCNClassifier,
    TemporalPreprocessor,
    predict_tcn,
    temporal_price_features,
)
from regimex.torch_runtime import configure_torch_threads

ARCHITECTURE_ID: Final = "routed-experts"
VERSION: Final = ROUTED_EXPERTS_VERSION


class SegmentExperts(nn.Module):
    """Mix accumulation, neighboring-piece context and current-piece context."""

    def __init__(self) -> None:
        super().__init__()
        self.accumulation = AccumulationExpert()
        self.context = nn.ModuleList([ContextExpert(16), ContextExpert(16, context_length=1)])
        self.router = nn.Sequential(
            nn.Linear(BLOCK_FEATURE_COUNT, GATE_WIDTH), nn.Tanh(), nn.Linear(GATE_WIDTH, 2)
        )

    def forward(self, segments: Tensor, block: Tensor) -> Tensor:
        current = segments[:, NEIGHBOR_RADIUS : NEIGHBOR_RADIUS + 1]
        components = torch.stack(
            (self.accumulation(segments), self.context[0](segments), self.context[1](current)),
            dim=1,
        )
        odds = self.router(block)
        gates = torch.cat((odds[:, :1], torch.zeros_like(odds[:, :1]), odds[:, 1:]), dim=1).softmax(
            dim=1
        )
        # Each component is normalized. A float32 weighted sum at one may round up.
        return (components * gates[:, :, None]).sum(dim=1).clamp_max(1.0)


def temporal_network() -> TCNClassifier:
    return TCNClassifier(len(TEMPORAL_NAMES), 32, 0.15, DEFAULT_DILATIONS)


@dataclass(frozen=True)
class InstrumentFeatures:
    inputs: ObservationInputs
    index: int
    preprocessing: ExpertPreprocessing
    analysis: AnalysisConfig
    price_series: tuple[PriceBlock, ...] | None = None

    @property
    def rows(self) -> tuple[ExportObservation, ...]:
        return self.inputs.observations[self.index]

    # Validation reuses these features across checkpoints. A single-expert route needs only one.
    @cached_property
    def segments(self) -> SegmentTable:
        prices = (
            self.price_series
            if self.price_series is not None
            else observed_prices(self.rows, self.analysis)
        )
        spans, contexts, blocks = segment_features_from_blocks(
            prices, self.analysis, version=self.preprocessing.feature_version.segment_version
        )
        table = SegmentTable(
            spans, torch.from_numpy(contexts), torch.from_numpy(blocks), len(self.rows)
        )
        return table.standardized(self.preprocessing.segment)

    @cached_property
    def temporal(self) -> PreparedPredictionInputs:
        preprocessing = self.preprocessing.temporal
        # A full block shares the TCN's price origin and adjacent-return grid.
        # A gap starts a new block origin, while the TCN keeps the instrument origin.
        if (
            preprocessing.layout is TemporalLayout.STABLE_LOG_RATIOS
            and self.price_series
            and len(self.price_series) == 1
        ):
            (block,) = self.price_series
            if (
                block.price_transform is PriceTransform.STABLE_RATIOS
                and block.start == 0
                and len(block.prices) == len(self.rows)
            ):
                channels = np.empty((len(self.rows), 2), dtype=np.float32)
                channels[:, 0] = block.prices
                channels[0, 1] = np.nan
                channels[1:, 1] = block.changes
                values = temporal_price_features(channels, side_slopes=False)
                return PreparedPredictionInputs(
                    preprocessing.transform(values),
                    np.array([0, len(values)], dtype=np.int64),
                    (self.inputs.info[self.index],),
                )
        return prepare_observations(
            self.inputs, preprocessing, selection=slice(self.index, self.index + 1)
        )

    def segment_probabilities(self, model: SegmentExperts, batch_size: int) -> DoubleArray:
        return self.segments.predict(model, min(batch_size, 128))

    def temporal_probabilities(self, model: TCNClassifier) -> DoubleArray:
        return predict_tcn(model, self.temporal, batch_size=1)


@dataclass(frozen=True)
class ExpertPreprocessing:
    segment: BlockScale
    temporal: TemporalPreprocessor
    feature_version: RoutedFeatureVersion = CURRENT_ROUTED_FEATURES

    def instruments(
        self,
        inputs: ObservationInputs,
        analysis: AnalysisConfig,
        check_budget: Callable[[], None] | None = None,
        *,
        share_price_series: bool = False,
    ) -> Iterator[InstrumentFeatures]:
        require_observation_inputs(inputs)
        for index in range(len(inputs.observations)):
            if check_budget is not None:
                check_budget()
            prices = (
                tuple(observed_prices(inputs.observations[index], analysis))
                if share_price_series
                else None
            )
            yield InstrumentFeatures(inputs, index, self, analysis, prices)


class WorkspaceSettings(StrictModel):
    parameters: RoutedExpertsParameters
    training_policy: TrainingPolicy
    training_runtime: TrainingRuntime
    analysis: AnalysisConfig
    environment: dict[str, JsonValue]


@dataclass(frozen=True, slots=True, kw_only=True)
class RoutedFitResult(FitResult):
    selected_router: RouterCalibration


@dataclass(frozen=True)
class RoutedPredictor:
    segment: SegmentExperts
    temporal: TCNClassifier
    preprocessing: ExpertPreprocessing
    forest: UtilityForest
    analysis: AnalysisConfig
    workspace: WorkspaceSettings | None = None
    correction: ResidualCorrection | None = field(default=None, kw_only=True)
    architecture_id = ARCHITECTURE_ID
    implementation_version = VERSION
    class_names = DIRECTION_NAMES

    @property
    def feature_version(self) -> RoutedFeatureVersion:
        return self.preprocessing.feature_version

    def check_cache(self, runtime: InferenceRuntime) -> None:
        tensors = (*self.segment.state_dict().values(), *self.temporal.state_dict().values())
        used = sum(t.numel() * t.element_size() for t in tensors)
        used += sum(a.nbytes for a in self.forest.arrays().values())
        used += 8 * (3 * len(TEMPORAL_NAMES) + 2 * BLOCK_FEATURE_COUNT)
        if self.correction is not None:
            used += self.correction.size_bytes
        if used > runtime.model_cache_budget_bytes:
            raise ResourceBudgetExceeded("Routed experts exceed the inference model cache budget")

    def predictions(
        self,
        features: Iterable[InstrumentFeatures],
        batch_size: int,
        row_count: int,
        check_budget: Callable[[], None] | None = None,
    ) -> DoubleArray:
        fixed_weight = self.forest.constant_weight()
        probabilities = np.empty((row_count, len(DIRECTION_NAMES)), dtype=np.float64)
        offset = 0
        for instrument in features:
            if check_budget is not None:
                check_budget()
            if fixed_weight == 0:
                observed = instrument.segment_probabilities(self.segment, batch_size)
            elif fixed_weight == 1:
                observed = instrument.temporal_probabilities(self.temporal)
            else:
                segment = instrument.segment_probabilities(self.segment, batch_size)
                temporal = instrument.temporal_probabilities(self.temporal)
                weight = fixed_weight
                if weight is None:
                    weight = self.forest.weight(
                        router_features(
                            instrument.rows, segment, temporal, version=self.feature_version
                        )
                    )
                observed = (1 - weight) * segment + weight * temporal
            if self.correction is not None:
                observed = self.correction.predict(
                    instrument.rows, observed, self.analysis, price_series=instrument.price_series
                )
            stop = offset + len(instrument.rows)
            if observed.shape != (stop - offset, len(DIRECTION_NAMES)) or stop > row_count:
                raise ValueError("Routed expert probabilities differ from the instrument grid")
            probabilities[offset:stop] = observed
            offset = stop
        if offset != row_count:
            raise ValueError("Missing instruments in routed expert predictions")
        probabilities_valid(probabilities, row_count)
        return probabilities

    def predict(self, inputs: ObservationInputs, *, runtime: InferenceRuntime) -> DoubleArray:
        require_observation_inputs(inputs)
        runtime = InferenceRuntime.model_validate(runtime.model_dump())
        self.check_cache(runtime)
        configure_torch_threads(runtime.threads)
        return self.predictions(
            self.preprocessing.instruments(
                inputs, self.analysis, share_price_series=self.correction is not None
            ),
            runtime.max_batch_size,
            inputs.row_count,
        )


class RoutedExpertsBackend:
    architecture_id = ARCHITECTURE_ID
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
        from regimex.backends.routed_training import fit

        return fit(
            training,
            validation,
            parameters=parameters,
            policy=policy,
            analysis=analysis,
            runtime=runtime,
            evaluator=evaluator,
        )

    def write_bundle(
        self,
        result: FitResult,
        root: Path,
        *,
        provenance: BundleProvenance,
        analysis: AnalysisConfig,
    ) -> str:
        from regimex.backends.routed_codec import write_fit

        return write_fit(result, root, provenance, analysis)

    def load_bundle(
        self, root: Path, *, manifest_sha256: str, runtime: InferenceRuntime
    ) -> RoutedPredictor:
        from regimex.backends.routed_codec import load

        return load(root, manifest_sha256, runtime)


def create_backend() -> RoutedExpertsBackend:
    return RoutedExpertsBackend()


def probe_inference(device: str) -> None:
    from regimex.backends.tcn import probe_runtime as probe_tcn

    probe_tcn(device)
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        probabilities = SegmentExperts().eval()(
            torch.zeros(1, CONTEXT_LENGTH, SEGMENT_FEATURE_COUNT),
            torch.zeros(1, BLOCK_FEATURE_COUNT),
        )
        probabilities_valid(probabilities.double().numpy(), 1)


def probe_runtime(device: str) -> None:
    from sklearn.ensemble import ExtraTreesRegressor  # type: ignore[import-untyped]

    probe_inference(device)
    ExtraTreesRegressor(n_estimators=1, n_jobs=1)

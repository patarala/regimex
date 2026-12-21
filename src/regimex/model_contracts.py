"""Worker contracts shared by installed scientific backends and application code."""

from collections.abc import Callable, Iterable
from dataclasses import InitVar, dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from pydantic import JsonValue

from regimex.contracts import Identifier, StrictModel
from regimex.directions import AnalysisConfig
from regimex.exports import (
    ExportInstrument,
    ExportObservation,
    ExportV2,
    InstrumentUnits,
    ModelTimeGrid,
    SnapshotValidation,
    _reopen_verified_snapshot,
)
from regimex.features import DoubleArray, IntArray
from regimex.model_bundles import CheckpointScores, RepeatOutcome, TrainingEvidence
from regimex.model_registry import InferenceRuntime, TrainingPolicySpec, TrainingRuntime
from regimex.operations import Sha256
from regimex.prediction_inputs import PredictionSequenceInfo
from regimex.training_recovery import TrainingRecovery

HistoryCallback = Callable[[dict[str, JsonValue]], None]


class SelectionEvaluator(Protocol):
    def __call__(self, probabilities: DoubleArray, /) -> float: ...


@runtime_checkable
class _CheckpointEvaluator(SelectionEvaluator, Protocol):
    def checkpoint_scores(self, probabilities: DoubleArray) -> CheckpointScores: ...


def score_checkpoint(evaluator: SelectionEvaluator, probabilities: DoubleArray) -> CheckpointScores:
    """Use richer checkpoint measurements when the validation evaluator provides them."""
    if isinstance(evaluator, _CheckpointEvaluator):
        return evaluator.checkpoint_scores(probabilities)
    score = evaluator(probabilities)
    if not 0 <= score <= 1:
        raise ValueError("validation score must be interval macro-F1 in [0, 1]")
    return CheckpointScores(validation_segment_macro_f1=score)


_VALIDATED_ROWS = object()


@dataclass(frozen=True, slots=True)
class ObservationInputs:
    """Complete raw observation series; feature preparation belongs to each backend.

    Missing values and observed zero counts remain distinct in these immutable
    rows. Times, units, and sequence IDs describe observations, never generation.
    """

    info: tuple[PredictionSequenceInfo, ...]
    observations: tuple[tuple[ExportObservation, ...], ...]
    time_grids: tuple[ModelTimeGrid, ...]
    instruments: tuple[ExportInstrument, ...]
    _row_origin: InitVar[object | None] = field(default=None, kw_only=True)

    @classmethod
    def _from_worker_snapshot(
        cls, data: bytes, *, size_bytes: int, object_sha256: str
    ) -> tuple[ExportV2, ObservationInputs]:
        """Group the exact bytes that the analysis supervisor already verified."""
        export = _reopen_verified_snapshot(data, size_bytes=size_bytes, object_sha256=object_sha256)
        inputs = cls._group_exports(((export.content_sha256, export),), _VALIDATED_ROWS)
        return export, inputs

    @classmethod
    def from_exports(
        cls,
        exports: Iterable[tuple[str, ExportV2]],
        *,
        validation: SnapshotValidation | None = None,
    ) -> ObservationInputs:
        """Build the same instrument-major input grid for training and serving."""
        if validation is not None:
            exports = tuple(exports)
            if all(validation.contains(export) for _, export in exports):
                return cls._group_exports(exports, _VALIDATED_ROWS)
        return cls._group_exports(exports, None)

    @classmethod
    def _group_exports(
        cls, exports: Iterable[tuple[str, ExportV2]], row_origin: object | None
    ) -> ObservationInputs:
        info = []
        observations = []
        grids = []
        instruments = []
        for experiment_id, export in exports:
            by_instrument: dict[str, list[ExportObservation]] = {
                instrument.instrument_id: [] for instrument in export.instruments
            }
            try:
                for row in export.observations:
                    by_instrument[row.instrument_id].append(row)
            except KeyError as exc:
                raise ValueError("An observation names an undeclared instrument") from exc
            for instrument in export.instruments:
                info.append(
                    PredictionSequenceInfo(
                        experiment_id=experiment_id,
                        instrument_id=instrument.instrument_id,
                        step_count=export.time_grid.step_count,
                    )
                )
                observations.append(tuple(by_instrument[instrument.instrument_id]))
                grids.append(export.time_grid)
                instruments.append(instrument)
        return cls(
            tuple(info),
            tuple(observations),
            tuple(grids),
            tuple(instruments),
            _row_origin=row_origin,
        )

    def select_sequences(self, indices: Iterable[int]) -> ObservationInputs:
        """Select whole immutable sequences in the requested order."""
        order = tuple(indices)
        if any(type(i) is not int or not 0 <= i < len(self.info) for i in order):
            raise ValueError("Sequence indices must belong to the observation inputs")
        return ObservationInputs(
            tuple(self.info[i] for i in order),
            tuple(self.observations[i] for i in order),
            tuple(self.time_grids[i] for i in order),
            tuple(self.instruments[i] for i in order),
            _row_origin=_VALIDATED_ROWS,
        )

    def __post_init__(self, _row_origin: object | None) -> None:
        if (
            type(self.info) is not tuple
            or not self.info
            or any(
                type(items) is not tuple or len(items) != len(self.info)
                for items in (self.observations, self.time_grids, self.instruments)
            )
        ):
            raise ValueError(
                "observation inputs require aligned nonempty immutable sequence tuples"
            )
        identities = set()
        experiment_grids: dict[str, ModelTimeGrid] = {}
        observation_fields = ExportObservation.model_fields.keys()
        for info, rows, grid, instrument in zip(
            self.info, self.observations, self.time_grids, self.instruments, strict=True
        ):
            for value, model in (
                (info, PredictionSequenceInfo),
                (grid, ModelTimeGrid),
                (instrument, ExportInstrument),
            ):
                if type(value) is not model or set(value.__dict__) != set(model.model_fields):
                    raise ValueError(
                        "observation metadata contains incompatible or undeclared fields"
                    )
                model.model_validate(value.__dict__)
            # Validating an instrument does not revalidate an existing nested
            # Pydantic instance, including fields added by model_copy().
            units = instrument.units
            if type(units) is not InstrumentUnits or set(units.__dict__) != set(
                InstrumentUnits.model_fields
            ):
                raise ValueError("observation units contain incompatible or undeclared fields")
            InstrumentUnits.model_validate(units.__dict__)
            identity = (info.experiment_id, info.instrument_id)
            if (
                identity in identities
                or type(rows) is not tuple
                or len(rows) != info.step_count
                or grid.step_count != info.step_count
                or instrument.instrument_id != info.instrument_id
            ):
                raise ValueError(
                    "observation identities, instruments, and original time grids disagree"
                )
            identities.add(identity)
            if experiment_grids.setdefault(info.experiment_id, grid) != grid:
                raise ValueError(
                    "instruments from one experiment must share the original time grid"
                )
            for step, row in enumerate(rows):
                if (
                    type(row) is not ExportObservation
                    or row.__dict__.keys() != observation_fields
                    or row.step != step
                    or row.instrument_id != info.instrument_id
                ):
                    raise ValueError(
                        "observations must preserve every original contiguous timestamp"
                    )
                # Direct callers and dataclasses.replace can supply unchecked model copies.
                if _row_origin is not _VALIDATED_ROWS:
                    ExportObservation.model_validate(row.__dict__)

    @property
    def row_count(self) -> int:
        return sum(item.step_count for item in self.info)


def require_observation_inputs(inputs: ObservationInputs) -> None:
    if type(inputs) is not ObservationInputs:
        raise TypeError("backend prediction requires observation-only ObservationInputs")


@dataclass(frozen=True, slots=True)
class TrainingInputs:
    """Observation features and aligned targets, separate from inference inputs.

    The application establishes seed-group isolation before constructing these
    values. A backend cannot read reference intervals or a final partition here.
    """

    observations: ObservationInputs
    targets: IntArray
    on_history: HistoryCallback | None = field(default=None, repr=False, compare=False)
    group_ids: tuple[str, ...] | None = None
    label_weights: DoubleArray | None = field(default=None, repr=False, compare=False)
    recovery: TrainingRecovery | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        require_observation_inputs(self.observations)
        if self.group_ids is not None:
            if (
                type(self.group_ids) is not tuple
                or len(self.group_ids) != len(self.observations.info)
                or any(type(group) is not str or not group for group in self.group_ids)
            ):
                raise ValueError("training groups must align with the observed sequences")
            assigned: dict[str, str] = {}
            for info, group in zip(self.observations.info, self.group_ids, strict=True):
                if assigned.setdefault(info.experiment_id, group) != group:
                    raise ValueError("instruments from one experiment must share a training group")
        if (
            not isinstance(self.targets, np.ndarray)
            or self.targets.dtype != np.int64
            or self.targets.shape != (self.observations.row_count,)
            or not np.isin(self.targets, [-1, 0, 1, 2]).all()
        ):
            raise ValueError("training targets must be aligned int64 labels -1, 0, 1, or 2")
        targets = self.targets.copy()
        targets.flags.writeable = False
        object.__setattr__(self, "targets", targets)
        if self.label_weights is not None:
            weights = self.label_weights
            if (
                not isinstance(weights, np.ndarray)
                or weights.dtype != np.float64
                or weights.shape != targets.shape
                or not ((weights > 0) & (weights <= 1)).all()
            ):
                raise ValueError("Label weights must be aligned float64 values in (0, 1]")
            weights = weights.copy()
            weights.flags.writeable = False
            object.__setattr__(self, "label_weights", weights)


class LoadedPredictor(Protocol):
    @property
    def architecture_id(self) -> str: ...

    @property
    def implementation_version(self) -> str: ...

    @property
    def class_names(self) -> tuple[str, ...]: ...

    @property
    def analysis(self) -> AnalysisConfig: ...

    def predict(self, inputs: ObservationInputs, *, runtime: InferenceRuntime) -> DoubleArray:
        """Return finite normalized probabilities on the exact original grid."""
        ...


@dataclass(frozen=True, slots=True)
class FitResult:
    predictor: LoadedPredictor
    history: tuple[dict[str, JsonValue], ...]
    selected_seed: int
    validation_score: float
    selected_settings: dict[str, JsonValue]
    environment: dict[str, JsonValue]
    repeat_outcomes: tuple[RepeatOutcome, ...] = ()


class BundleProvenance(StrictModel):
    model_version_id: Identifier
    analysis_profile: Identifier
    analysis_profile_sha256: Sha256
    training: TrainingEvidence
    build_id: Identifier
    environment_sha256: Sha256


@runtime_checkable
class ModelBackend(Protocol):
    @property
    def architecture_id(self) -> str: ...

    @property
    def implementation_version(self) -> str: ...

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
    ) -> FitResult: ...

    def write_bundle(
        self,
        result: FitResult,
        root: Path,
        *,
        provenance: BundleProvenance,
        analysis: AnalysisConfig,
    ) -> str:
        """Write a complete candidate bundle and return its manifest SHA-256."""
        ...

    def load_bundle(
        self, root: Path, *, manifest_sha256: str, runtime: InferenceRuntime
    ) -> LoadedPredictor: ...

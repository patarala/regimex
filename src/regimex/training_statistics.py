"""Timing and workload measured for an administrative training run."""

from datetime import datetime
from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, Field, JsonValue, model_validator

from regimex.contracts import MAX_STEPS, Nonnegative, StrictModel
from regimex.operations import TERMINAL_STATES, Operation

WARM_TIMED_PASSES = 20
WARM_BUDGET_SECONDS = 5


class WarmInferenceTiming(StrictModel):
    status: Literal["measured"]
    sample_rows: int = Field(ge=1, le=MAX_STEPS)
    warmup_passes: int = Field(ge=1, le=1)
    timed_passes: int = Field(ge=WARM_TIMED_PASSES, le=WARM_TIMED_PASSES)
    median_ms: Nonnegative
    p95_ms: Nonnegative = Field(lt=WARM_BUDGET_SECONDS * 1000)

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.p95_ms < self.median_ms:
            raise ValueError("Warm inference p95 must be at least the median.")
        return self


class WarmInferenceUnavailable(StrictModel):
    status: Literal["time_budget", "failed"]


type WarmInferenceResult = WarmInferenceTiming | WarmInferenceUnavailable


class _AttemptMeasurements(StrictModel):
    restored_steps: int = Field(default=0, ge=0, le=32_000, exclude_if=lambda value: value == 0)
    verification_predict_seconds: Nonnegative | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    warm_inference: WarmInferenceResult | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    peak_rss_bytes: int | None = Field(default=None, gt=0, exclude_if=lambda value: value is None)


class TrainingFitStatistics(_AttemptMeasurements):
    fit_seconds: Nonnegative
    train_rows: Annotated[int, Field(gt=0)]
    validation_rows: Annotated[int, Field(gt=0)]


class TrainingRunStatistics(_AttemptMeasurements):
    as_of: AwareDatetime
    elapsed_seconds: Nonnegative
    queued_seconds: Nonnegative | None
    running_seconds: Nonnegative | None
    fit_seconds: Nonnegative | None
    train_rows: Annotated[int, Field(gt=0)] | None
    validation_rows: Annotated[int, Field(gt=0)] | None

    @classmethod
    def from_operation(
        cls, job: Operation, output: dict[str, JsonValue] | None, *, now: datetime
    ) -> Self:
        as_of = job.updated_at if job.state in TERMINAL_STATES else max(now, job.updated_at)
        elapsed = as_of - job.created_at
        queued = job.training_queue_time(as_of)
        saved = (output or {}).get("fit_statistics")
        fit = TrainingFitStatistics.model_validate(saved) if saved is not None else None
        return cls(
            as_of=as_of,
            elapsed_seconds=elapsed.total_seconds(),
            queued_seconds=queued.total_seconds() if queued is not None else None,
            running_seconds=(elapsed - queued).total_seconds() if queued is not None else None,
            fit_seconds=fit.fit_seconds if fit is not None else None,
            restored_steps=fit.restored_steps if fit is not None else 0,
            verification_predict_seconds=fit.verification_predict_seconds if fit else None,
            warm_inference=fit.warm_inference if fit else None,
            peak_rss_bytes=fit.peak_rss_bytes if fit else None,
            train_rows=fit.train_rows if fit is not None else None,
            validation_rows=fit.validation_rows if fit is not None else None,
        )

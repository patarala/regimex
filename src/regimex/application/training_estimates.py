"""Fit time estimates from comparable, uninterrupted worker runs."""

from collections.abc import Iterable
from statistics import median
from typing import Self

from pydantic import Field

from regimex.admin_contracts import AdminRunRecord, TrainingSpec, TrainingVersions
from regimex.canonical_json import content_hash
from regimex.contracts import Nonnegative, StrictModel
from regimex.model_registry import canonical_architecture_id
from regimex.training_statistics import TrainingFitStatistics


class FitEstimate(StrictModel):
    matching_runs: int = Field(ge=0)
    median_seconds: Nonnegative | None
    minimum_seconds: Nonnegative | None
    maximum_seconds: Nonnegative | None

    @classmethod
    def from_samples(cls, times: list[float]) -> Self:
        return cls(
            matching_runs=len(times),
            median_seconds=median(times) if times else None,
            minimum_seconds=min(times, default=None),
            maximum_seconds=max(times, default=None),
        )


def _workload(spec: TrainingSpec, build_id: str) -> str:
    # Vary seed values, but never extrapolate from a different repeat count or
    # substitute another dataset, parameter set, budget or worker thread count.
    return content_hash(
        {
            "worker_build": build_id,
            "training": spec.model_dump(
                mode="json",
                exclude={
                    "build_id",
                    "group",
                    "model_version_id",
                    "benchmark_selection_id",
                    "selection_protocol",
                    "architecture_id",
                    "policy",
                    "measure_warm_inference",
                },
            ),
            "architecture": canonical_architecture_id(spec.architecture_id),
            "policy": spec.policy.model_dump(mode="json", exclude={"seeds"}),
            "repeats": len(spec.policy.seeds),
        }
    )


def estimate_fits(
    requests: tuple[TrainingSpec, ...], history: Iterable[AdminRunRecord]
) -> tuple[FitEstimate, ...]:
    keys = [_workload(spec, spec.build_id) for spec in requests]
    samples: dict[str, list[float]] = {key: [] for key in keys}
    for run in history:
        if (
            not isinstance(run.spec, TrainingSpec)
            or run.operation.state != "succeeded"
            or run.operation.attempt != 1
            or not run.output
            or not (saved := run.output.get("fit_statistics"))
            or not (versions := run.output.get("versions"))
        ):
            continue
        # A queued job may outlive the API build that accepted it.
        worker = TrainingVersions.model_validate(versions)
        times = samples.get(_workload(run.spec, worker.build_id))
        if times is not None:
            stats = TrainingFitStatistics.model_validate(saved)
            if not stats.restored_steps and stats.fit_seconds > 0:
                times.append(stats.fit_seconds)
    return tuple(FitEstimate.from_samples(samples[key]) for key in keys)

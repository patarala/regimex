"""Fit time estimates from comparable, uninterrupted worker runs."""

from collections.abc import Iterable
from statistics import median
from typing import Self

from pydantic import Field

from regimex.admin_contracts import AdminRunRecord, TrainingSpec, TrainingVersions
from regimex.canonical_json import content_hash
from regimex.contracts import Identifier, Nonnegative, StrictModel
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


class TrainingEstimates(StrictModel):
    """Historical fit times in request order, grouped by worker build."""

    api_build_id: Identifier
    items: tuple[FitEstimate, ...] = Field(description="Workers matching the API build.")
    other_worker_builds: dict[Identifier, tuple[FitEstimate, ...]] = Field(
        description="Separate estimates for each other worker build with matching fits."
    )


def _workload(spec: TrainingSpec) -> str:
    # Vary seed values, but never extrapolate from a different repeat count or
    # substitute another dataset, parameter set, budget or worker thread count.
    return content_hash(
        {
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
) -> TrainingEstimates:
    (api_build_id,) = {spec.build_id for spec in requests}
    keys = [_workload(spec) for spec in requests]
    samples: dict[str, dict[str, list[float]]] = {api_build_id: {}}
    for run in history:
        if (
            not isinstance(run.spec, TrainingSpec)
            or run.operation.state != "succeeded"
            or run.operation.attempt != 1
            or not run.output
            or not (saved := run.output.get("fit_statistics"))
            or not (versions := run.output.get("versions"))
            or (key := _workload(run.spec)) not in keys
        ):
            continue
        stats = TrainingFitStatistics.model_validate(saved)
        if stats.restored_steps or stats.fit_seconds <= 0:
            continue
        # A worker can upgrade independently of the API that accepted the run.
        worker = TrainingVersions.model_validate(versions)
        by_workload = samples.setdefault(worker.build_id, {})
        by_workload.setdefault(key, []).append(stats.fit_seconds)

    estimates = {
        build: tuple(FitEstimate.from_samples(times.get(key, [])) for key in keys)
        for build, times in samples.items()
    }
    return TrainingEstimates(
        api_build_id=api_build_id,
        items=estimates.pop(api_build_id),
        other_worker_builds=estimates,
    )

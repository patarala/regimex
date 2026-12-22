"""Fit times belong to the worker that trained each candidate."""

from uuid import uuid4

from test_admin_repository import TRAINING_VERSIONS
from test_operations import NOW, queued
from test_training_metrics import spec as spec

from regimex.admin_contracts import AdminRunRecord, TrainingSpec
from regimex.application.training_estimates import FitEstimate, estimate_fits
from regimex.operations import recover_stale, start_attempt, succeed
from regimex.training_statistics import TrainingFitStatistics


def completed(
    request: TrainingSpec, build: str, seconds: float, *, retried: bool = False, restored: int = 0
) -> AdminRunRecord:
    job = queued(kind="training", model=None)
    if retried:
        job = recover_stale(start_attempt(job, uuid4(), NOW), NOW, NOW)
    token = uuid4()
    versions = TRAINING_VERSIONS.model_copy(update={"build_id": build})
    stats = TrainingFitStatistics(
        fit_seconds=seconds, train_rows=100, validation_rows=20, restored_steps=restored
    )
    return AdminRunRecord(
        run_id=job.operation_id,
        operation=succeed(start_attempt(job, token, NOW), token, "a" * 64, NOW),
        spec=request,
        output={"versions": versions.model_dump(mode="json"), "fit_statistics": stats.model_dump()},
    )


def test_workers_can_upgrade_without_the_api(spec: TrainingSpec) -> None:
    request = spec.model_copy(update={"build_id": "0.10.0"})
    first = completed(request, "0.10.1", 8)
    second = completed(request.model_copy(update={"build_id": "earlier"}), "0.10.1", 6)
    estimate = estimate_fits((request,), (first, second))
    assert estimate.api_build_id == "0.10.0"
    assert estimate.items == (FitEstimate.from_samples([]),)
    assert estimate.other_worker_builds == {"0.10.1": (FitEstimate.from_samples([8, 6]),)}

    both = estimate_fits((request,), (first, second, completed(request, "0.10.0", 120)))
    assert both.items == (FitEstimate.from_samples([120]),)
    assert both.other_worker_builds == estimate.other_worker_builds


def test_post_fit_timing_does_not_change_the_fit_estimate(spec: TrainingSpec) -> None:
    timed = spec.model_copy(update={"measure_warm_inference": True})
    history = [completed(spec, spec.build_id, 6), completed(timed, spec.build_id, 8)]
    estimate = estimate_fits((spec, timed), history)
    assert estimate.items == (FitEstimate.from_samples([6, 8]),) * 2


def test_other_builds_need_comparable_uninterrupted_fits(spec: TrainingSpec) -> None:
    repeat = spec.model_copy(update={"policy": spec.policy.model_copy(update={"seeds": (1, 2)})})
    shorter = spec.model_copy(update={"policy": spec.policy.model_copy(update={"seeds": (1,)})})
    history = [
        completed(spec, "upgraded", 9),
        completed(spec, "partial", 1, retried=True),
        completed(spec, "partial", 1, restored=3),
        completed(spec, "unmeasured", 0),
        completed(spec.model_copy(update={"dataset_id": "other"}), "unrelated", 2),
    ]
    estimate = estimate_fits((shorter, repeat, spec), history)
    match, empty = FitEstimate.from_samples([9]), FitEstimate.from_samples([])
    assert estimate.other_worker_builds == {"upgraded": (empty, match, match)}

"""Build a run's metrics from its verified training evidence and history."""

from collections.abc import Callable
from statistics import median

from pydantic import Field, JsonValue, ValidationError

from regimex.admin_contracts import (
    AdminRunRecord,
    ImportedTrainingSpec,
    TrainingMetrics,
    TrainingSpec,
    legacy_repeat_outcomes,
)
from regimex.backends.checkpoints import ValidationCheckpoints
from regimex.contracts import MAX_INPUT_BYTES, StrictModel
from regimex.infrastructure.object_store import ObjectIntegrityError
from regimex.json_input import decode_json
from regimex.model_bundles import BundleMember, ModelBundle, RepeatStopReason
from regimex.model_registry import (
    SEGMENT_MOE_ID,
    FixedUpdatePolicy,
    TrainingPolicy,
    canonical_architecture_id,
)
from regimex.service_contracts import Conflict


def build_training_metrics(
    spec: TrainingSpec | ImportedTrainingSpec,
    manifest: ModelBundle,
    *,
    read_history: Callable[[BundleMember], bytes],
) -> TrainingMetrics:
    member = next(item for item in manifest.members if item.role == "history")
    history: JsonValue = None
    note = None
    if member.path.endswith(".json") and member.size_bytes <= MAX_INPUT_BYTES:
        data = read_history(member)
        try:
            history = decode_json(data)
        except ValueError as exc:
            raise ObjectIntegrityError("model training history is invalid JSON") from exc
    else:
        note = "The model's history format or size is outside the browser preview limits."
    return TrainingMetrics(
        model_version_id=manifest.model_version_id,
        selected_seed=manifest.training.selected_seed,
        validation_segment_macro_f1=manifest.training.validation_segment_macro_f1,
        history=history,
        mixed_validation=manifest.training.mixed_validation,
        history_note=note,
        repeat_outcomes=manifest.training.repeat_outcomes or legacy_repeat_outcomes(spec, history),
    )


class RepeatSummary(StrictModel):
    """Best validation checkpoint per completed training seed."""

    count: int = Field(ge=2)
    minimum: float = Field(ge=0, le=1)
    median: float = Field(ge=0, le=1)
    maximum: float = Field(ge=0, le=1)


def _repeat_policy(
    run: AdminRunRecord, metrics: TrainingMetrics
) -> TrainingPolicy | FixedUpdatePolicy | None:
    spec = run.spec
    score = metrics.validation_segment_macro_f1
    if (
        run.operation.state != "succeeded"
        or not isinstance(spec, (TrainingSpec, ImportedTrainingSpec))
        or spec.model_version_id != metrics.model_version_id
        or run.output is None
        or run.output.get("model_version_id", spec.model_version_id) != spec.model_version_id
        or isinstance(run.output.get("validation_segment_macro_f1"), bool)
        or run.output.get("validation_segment_macro_f1", score) != score
        or (metrics.mixed_validation and metrics.mixed_validation.equal_source_macro_f1 != score)
    ):
        return None
    if isinstance(spec, ImportedTrainingSpec):
        evidence = spec.evidence
        if (
            evidence.selected_seed != metrics.selected_seed
            or evidence.validation_segment_macro_f1 != score
            or evidence.mixed_validation != metrics.mixed_validation
            or (evidence.repeat_outcomes and evidence.repeat_outcomes != metrics.repeat_outcomes)
        ):
            return None
        policy = spec.recorded_policy
    else:
        if spec.selection_protocol != metrics.selection_protocol:
            return None
        policy = spec.policy
    architecture = canonical_architecture_id(spec.architecture_id)
    if isinstance(policy, FixedUpdatePolicy) and architecture == "tcn":
        return policy
    if isinstance(policy, TrainingPolicy) and architecture in (
        "tcn",
        SEGMENT_MOE_ID,
        "routed-experts",
    ):
        return policy
    return None


def repeat_summary(
    metrics: TrainingMetrics, *, read_run: Callable[[], AdminRunRecord]
) -> RepeatSummary | None:
    """Replay selection on the verified history without retaining a second copy."""
    history = metrics.history
    if not isinstance(history, dict) or len(metrics.repeat_outcomes) == 1:
        return None
    # Single fits, forests and unavailable histories need no second lookup.
    rows = history.get("epochs", history.get("updates"))
    if (
        not isinstance(rows, list)
        or len(rows) < 2
        or not isinstance(rows[0], dict)
        or not isinstance(rows[-1], dict)
        or rows[0].get("seed") == rows[-1].get("seed")
        or ("epochs" in history and "updates" in history)
    ):
        return None
    try:
        run = read_run()
    except ValidationError, Conflict:
        # A legacy request may lack a readable schedule. Keep the verified score.
        return None
    policy = _repeat_policy(run, metrics)
    outcomes = metrics.repeat_outcomes
    if policy is None or len(policy.seeds) < 2 or (outcomes and len(outcomes) != len(policy.seeds)):
        return None
    if isinstance(policy, FixedUpdatePolicy):
        unit, budget = "update", policy.updates
        checks = set(policy.validation_updates)
    else:
        unit, budget = "epoch", policy.epochs
        checks = set()
    if unit + "s" not in history:
        return None

    scores = []
    position = 0
    for index, seed in enumerate(policy.seeds):
        checkpoints = ValidationCheckpoints()
        for step in range(1, budget + 1):
            if position == len(rows):
                return None
            row = rows[position]
            position += 1
            if (
                not isinstance(row, dict)
                or type(row.get("seed")) is not int
                or type(row.get(unit)) is not int
                or row["seed"] != seed
                or row[unit] != step
            ):
                return None
            value = row.get("validation_segment_macro_f1")
            scheduled = (
                policy.validates(step) if isinstance(policy, TrainingPolicy) else step in checks
            )
            if scheduled:
                if (
                    not isinstance(value, (float, int))
                    or isinstance(value, bool)
                    or not 0 <= value <= 1
                ):
                    return None
                checkpoints.observe(step, value)
            elif value is not None:
                return None
            reason: RepeatStopReason | None
            if isinstance(policy, TrainingPolicy):
                reason = checkpoints.epoch_stop_reason(step, policy)
            else:
                reason = "update_limit" if step == budget else None
            if reason is None:
                continue
            if outcomes:
                outcome = outcomes[index]
                if (outcome.seed, outcome.step, outcome.reason) != (seed, step, reason) or (
                    outcome.best_step is not None and outcome.best_step != checkpoints.best_step
                ):
                    return None
            scores.append(checkpoints.best_score)
            break
    maximum = max(scores)
    if (
        position != len(rows)
        or maximum != metrics.validation_segment_macro_f1
        or policy.seeds[scores.index(maximum)] != metrics.selected_seed
    ):
        return None
    return RepeatSummary(
        count=len(scores), minimum=min(scores), median=median(scores), maximum=maximum
    )

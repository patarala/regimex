"""Build a run's metrics from its verified training evidence and history."""

from collections.abc import Callable

from pydantic import JsonValue

from regimex.admin_contracts import (
    ImportedTrainingSpec,
    TrainingMetrics,
    TrainingSpec,
    legacy_repeat_outcomes,
)
from regimex.contracts import MAX_INPUT_BYTES
from regimex.infrastructure.object_store import ObjectIntegrityError
from regimex.json_input import decode_json
from regimex.model_bundles import BundleMember, ModelBundle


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

"""Validated update histories for the native fixed-update TCN artifact codec."""

from collections import Counter
from itertools import groupby
from typing import Annotated, Literal

from pydantic import Field, model_validator

from regimex.backends.checkpoints import ValidationCheckpoints
from regimex.contracts import MAX_STEPS, Seed, StrictModel
from regimex.directions import DIRECTION_NAMES
from regimex.model_bundles import CheckpointMetrics, RepeatOutcome
from regimex.model_registry import FixedUpdatePolicy


class UpdateRecord(CheckpointMetrics):
    seed: Seed
    update: Annotated[int, Field(ge=1, le=32_000)]
    pass_index: Annotated[int, Field(ge=1)]
    batch_in_pass: Annotated[int, Field(ge=1)]
    training_loss: Annotated[float, Field(ge=0)]
    trained_sequences: Annotated[int, Field(ge=1, le=128)]
    real_rows: Annotated[int, Field(ge=1)]
    padding_rows: Annotated[int, Field(ge=0)]
    eligible_rows: Annotated[int, Field(ge=1)]

    @model_validator(mode="after")
    def coherent_rows(self) -> UpdateRecord:
        if self.eligible_rows > self.real_rows or self.real_rows < self.trained_sequences:
            raise ValueError("TCN update rows disagree with complete training sequences")
        width, remainder = divmod(self.real_rows + self.padding_rows, self.trained_sequences)
        if remainder:
            raise ValueError("TCN padded rows must form a rectangular sequence batch")
        # The longest sequence fills one row. Every other sequence has at least one step.
        if width > MAX_STEPS or width + self.trained_sequences - 1 > self.real_rows:
            raise ValueError("TCN padding exceeds the longest possible training sequence")
        return self


class UpdateHistoryRecord(StrictModel):
    updates: Annotated[tuple[UpdateRecord, ...], Field(min_length=1, max_length=32_000)]


class UpdateValidationRecord(StrictModel):
    metric: Literal["decoded_segment_macro_f1/iou-0.50"] = "decoded_segment_macro_f1/iou-0.50"
    score: Annotated[float, Field(ge=0, le=1)]
    selected_seed: Seed
    selected_update: Annotated[int, Field(ge=1, le=32_000)]


def _validate_training_population(
    policy: FixedUpdatePolicy, sequence_count: int, history: UpdateHistoryRecord
) -> None:
    """Every shuffled pass and seed draws from the same labeled and unlabeled steps."""
    min_rows, max_rows = sequence_count, sequence_count * MAX_STEPS
    min_labeled, max_labeled = len(DIRECTION_NAMES), max_rows
    min_unlabeled = 0
    min_active, max_active = 1, sequence_count
    min_longest, max_longest = 1, MAX_STEPS
    known_sequences: Counter[tuple[int, int]] = Counter()
    for _, updates in groupby(history.updates, key=lambda row: (row.seed, row.pass_index)):
        entries = list(updates)
        last = entries[-1]
        singletons: Counter[tuple[int, int]] = Counter()
        rows = labeled = longest = 0
        required_active = possible_active = 0
        missing = sequence_count
        for row in entries:
            rows += row.real_rows
            labeled += row.eligible_rows
            missing -= row.trained_sequences
            width = (row.real_rows + row.padding_rows) // row.trained_sequences
            longest = max(longest, width)
            if row.trained_sequences == 1:
                singletons[row.real_rows, row.eligible_rows] += 1
            # Each active sequence has between one and width labels. Every
            # inactive sequence accounts for at least one real unlabeled step.
            required_active += max(
                (row.eligible_rows + width - 1) // width,
                row.trained_sequences - (row.real_rows - row.eligible_rows),
            )
            possible_active += min(row.trained_sequences, row.eligible_rows)
        # A singleton reveals both the length and label count of one active sequence.
        # Shuffling visits each sequence at most once per pass, including partial passes.
        for pair, count in singletons.items():
            known_sequences[pair] = max(known_sequences[pair], count)
        # Skipped batches contain no labels. Only the unseen tail after the
        # final update of a seed can still contribute labeled steps.
        unseen = (
            max(0, sequence_count - last.batch_in_pass * policy.batch_size)
            if last.update == policy.updates
            else 0
        )
        skipped = missing - unseen
        min_rows = max(min_rows, rows + missing)
        max_rows = min(max_rows, rows + missing * MAX_STEPS)
        min_labeled = max(min_labeled, labeled)
        max_labeled = min(max_labeled, labeled + unseen * MAX_STEPS)
        min_unlabeled = max(min_unlabeled, rows - labeled + skipped)
        min_active = max(min_active, required_active)
        max_active = min(max_active, possible_active + unseen)
        min_longest = max(min_longest, longest)
        if not missing:
            max_longest = min(max_longest, longest)
    min_active = max(min_active, known_sequences.total())
    if (
        min_active > max_active
        or min_longest > max_longest
        or min_labeled > max_labeled
        or max(min_rows, min_labeled + min_unlabeled) > max_rows
    ):
        raise ValueError("TCN update passes disagree on the training population")


def validate_update_selection(
    policy: FixedUpdatePolicy,
    sequence_count: int,
    validation: UpdateValidationRecord,
    history: UpdateHistoryRecord,
    repeat_outcomes: tuple[RepeatOutcome, ...],
) -> None:
    """Require complete budgets, the declared schedule and first-win selection."""
    FixedUpdatePolicy.model_validate(policy.model_dump())
    if repeat_outcomes and tuple(row.seed for row in repeat_outcomes) != policy.seeds:
        raise ValueError("TCN repeat outcomes differ from the configured search")
    if len(history.updates) != len(policy.seeds) * policy.updates:
        raise ValueError("TCN update history does not complete every seed's budget")
    batches = (sequence_count + policy.batch_size - 1) // policy.batch_size
    validation_updates = set(policy.validation_updates)
    selected: UpdateRecord | None = None
    best_score = -1.0
    for seed_index, seed in enumerate(policy.seeds):
        entries = history.updates[seed_index * policy.updates : (seed_index + 1) * policy.updates]
        checkpoints = ValidationCheckpoints()
        previous_pass, previous_batch = 0, 0
        for update, entry in enumerate(entries, 1):
            expected_batch_size = min(
                policy.batch_size, sequence_count - (entry.batch_in_pass - 1) * policy.batch_size
            )
            if (
                entry.seed != seed
                or entry.update != update
                or entry.batch_in_pass > batches
                or entry.trained_sequences != expected_batch_size
                or (entry.pass_index, entry.batch_in_pass) <= (previous_pass, previous_batch)
                or entry.pass_index > previous_pass + 1
            ):
                raise ValueError("TCN update history has invalid seed, pass or batch accounting")
            previous_pass, previous_batch = entry.pass_index, entry.batch_in_pass
            scored = entry.validation_segment_macro_f1 is not None
            if scored != (update in validation_updates):
                raise ValueError("TCN update validation differs from its configured schedule")
            score = entry.validation_segment_macro_f1
            if score is not None:
                checkpoints.observe(update, score)
                if score > best_score:
                    selected, best_score = entry, score
        if repeat_outcomes and repeat_outcomes[seed_index] != RepeatOutcome(
            seed=seed, step=policy.updates, best_step=checkpoints.best_step, reason="update_limit"
        ):
            raise ValueError("TCN repeat outcomes disagree with the validation history")
    _validate_training_population(policy, sequence_count, history)
    if selected is None or (
        validation.selected_seed,
        validation.selected_update,
        validation.score,
    ) != (selected.seed, selected.update, selected.validation_segment_macro_f1):
        raise ValueError("TCN selected update disagrees with its validation history")

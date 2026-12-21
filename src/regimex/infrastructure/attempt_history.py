"""Retire live measurements in the same transaction that fences the attempt."""

import psycopg
from psycopg.types.json import Jsonb

from regimex.operations import TERMINAL_STATES, Operation, OperationFailure

# The live cursor can cover 64,000 points. Diagnostics keep a sample across the
# whole attempt, including the first and last observations, for each retry.
MAX_DIAGNOSTIC_POINTS = 256


def retire_progress(
    connection: psycopg.Connection[tuple[object, ...]],
    operation: Operation,
    failure: OperationFailure | None,
) -> None:
    if operation.kind != "training" or not operation.attempt:
        return
    if operation.state in TERMINAL_STATES:
        # A queued retry can also be cancelled while no worker owns the run.
        connection.execute(
            "DELETE FROM regimex_training_checkpoints WHERE operation_id=%s",
            (operation.operation_id,),
        )
    attempt = (operation.operation_id, operation.attempt)
    if operation.state == "succeeded":
        # The verified metrics document contains the full history for this fit.
        connection.execute(
            "DELETE FROM regimex_training_progress WHERE operation_id=%s AND attempt=%s", attempt
        )
        return
    if operation.state == "queued" and operation.stage in {"retry_pending", "recovery_pending"}:
        outcome = "retry"
    elif operation.state in {"failed", "cancelled"} and operation.attempt_token is not None:
        outcome = operation.state
    else:
        return
    failure = None if outcome == "cancelled" else operation.failure or failure
    connection.execute(
        """WITH retired AS (
               DELETE FROM regimex_training_progress WHERE operation_id=%s AND attempt=%s
               RETURNING position, measurement
           ), bounds AS (
               SELECT min(position) AS first, max(position) AS last FROM retired
           ), buckets AS (
               SELECT position, measurement, ntile(%s) OVER (ORDER BY position) AS bucket
               FROM retired, bounds WHERE position > first AND position < last
           ), interior AS (
               SELECT DISTINCT ON (bucket) position, measurement FROM buckets
               ORDER BY bucket, (measurement->>'validation_segment_macro_f1' IS NULL), position
           ), sampled AS (
               SELECT position, measurement FROM retired, bounds WHERE position IN (first,last)
               UNION ALL SELECT position, measurement FROM interior
           )
           INSERT INTO regimex_training_attempts
               (operation_id,attempt,outcome,ended_at,failure,recorded_points,measurements)
           SELECT %s,%s,%s,%s,%s,(SELECT count(*) FROM retired),
                  coalesce(jsonb_agg(measurement ORDER BY position), '[]'::jsonb) FROM sampled
           ON CONFLICT (operation_id,attempt) DO NOTHING""",
        (
            *attempt,
            MAX_DIAGNOSTIC_POINTS - 2,
            *attempt,
            outcome,
            operation.updated_at,
            Jsonb(failure.model_dump(mode="json")) if failure else None,
        ),
    )

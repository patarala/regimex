"""Submit a training request to the same queue used by the web workspace."""

from collections.abc import Callable
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel

from regimex.contracts import MAX_INPUT_BYTES
from regimex.json_input import decode_json
from regimex.service_client import connect, request
from regimex.storage import read_file


class _TrainingJob(BaseModel):
    kind: Literal["training"]
    operation_id: UUID
    resource_id: UUID


class _AcceptedRun(BaseModel):
    run_id: UUID
    job: _TrainingJob


async def submit_training(
    input_path: Path,
    *,
    origin: str,
    token_file: Path,
    idempotency_key: UUID | None,
    progress: Callable[[str], None],
    timeout: int = 30,
    ca_file: Path | None = None,
) -> None:
    payload = read_file(input_path, MAX_INPUT_BYTES)
    if not isinstance(decode_json(payload), dict):
        raise ValueError("The training request must be a JSON object.")
    async with connect(origin, token_file, timeout=timeout, ca_file=ca_file) as client:
        key = idempotency_key or uuid4()
        progress(f"Idempotency key: {key}")
        response = await request(
            client,
            "training-runs",
            content=payload,
            key=key,
            command="submit-training",
            expected_status=202,
            limit=MAX_INPUT_BYTES + 64 * 1024,
        )
        run = _AcceptedRun.model_validate_json(response)
        if run.job.operation_id != run.run_id or run.job.resource_id != run.run_id:
            raise ValueError("The service returned a job for a different training run.")
        progress(f"Open in browser: {client.base_url.join(f'/training/{run.run_id}')}")

"""Submit a training request to the same queue used by the web workspace."""

from collections.abc import Callable
from pathlib import Path
from typing import Literal, Self
from uuid import UUID, uuid4

from pydantic import BaseModel, model_validator

from regimex.contracts import MAX_INPUT_BYTES
from regimex.json_input import decode_json
from regimex.service_client import connect, request
from regimex.storage import read_file
from regimex.training_groups import MAX_TRAINING_GROUP_SIZE, TrainingGroupMember


class _TrainingJob(BaseModel):
    kind: Literal["training"]
    operation_id: UUID
    resource_id: UUID


class _AcceptedRun(BaseModel):
    run_id: UUID
    job: _TrainingJob

    @model_validator(mode="after")
    def matching_job(self) -> Self:
        if self.job.operation_id != self.run_id or self.job.resource_id != self.run_id:
            raise ValueError("The service returned a job for a different training run.")
        return self


class _GroupSettings(BaseModel):
    group: TrainingGroupMember


class _GroupedRun(_AcceptedRun):
    training: _GroupSettings


class _AcceptedGroup(BaseModel):
    group_id: UUID
    items: tuple[_GroupedRun, ...]

    def check_receipt(self, key: UUID, size: int) -> None:
        if (
            self.group_id != key
            or len(self.items) != size
            or len({run.run_id for run in self.items}) != size
            or any(
                item.training.group != TrainingGroupMember(group_id=key, size=size, position=index)
                for index, item in enumerate(self.items, 1)
            )
        ):
            raise ValueError("The service did not confirm the requested training group.")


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
    body = decode_json(payload)
    if not isinstance(body, dict):
        raise ValueError("The training request must be a JSON object.")
    runs = body.get("runs")
    if "runs" in body and (
        not isinstance(runs, list) or not 2 <= len(runs) <= MAX_TRAINING_GROUP_SIZE
    ):
        raise ValueError(f"A training group must contain 2 to {MAX_TRAINING_GROUP_SIZE} runs.")
    async with connect(origin, token_file, timeout=timeout, ca_file=ca_file) as client:
        key = idempotency_key or uuid4()
        progress(f"Idempotency key: {key}")
        response = await request(
            client,
            f"training-groups/{key}" if runs else "training-runs",
            content=payload,
            write_method="PUT" if runs else "POST",
            key=None if runs else key,
            command="submit-training",
            expected_status=202,
            limit=MAX_INPUT_BYTES + 64 * 1024,
        )
        if isinstance(runs, list):
            group = _AcceptedGroup.model_validate_json(response)
            group.check_receipt(key, len(runs))
            destination = f"/training/groups/{key}"
        else:
            run = _AcceptedRun.model_validate_json(response)
            destination = f"/training/{run.run_id}"
        progress(f"Open in browser: {client.base_url.join(destination)}")

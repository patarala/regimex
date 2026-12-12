"""Submit an export and retrieve the saved HTML report or JSON predictions."""

import asyncio
import json
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal, Self
from uuid import UUID, uuid4

import httpx2
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from regimex.contracts import MAX_INPUT_BYTES, MAX_STEPS, Identifier
from regimex.exports import ExportInstrument, ExportV2, SourceIdentity, parse_export_v2
from regimex.operations import OperationFailure, OperationState, ResolvedModel, Sha256
from regimex.report_contracts import MAX_REPORT_BYTES
from regimex.service_client import connect, display_text, request
from regimex.storage import new_binary_output, read_file, write_new_file


class _Snapshot(BaseModel):
    snapshot_id: UUID
    content_sha256: Sha256


class _Job(BaseModel):
    kind: Literal["analysis"]
    operation_id: UUID
    resource_id: UUID
    state: OperationState
    failure: OperationFailure | None
    model: ResolvedModel


class _Analysis(BaseModel):
    model_config = ConfigDict(strict=True)

    analysis_id: UUID
    snapshot_id: UUID
    snapshot_sha256: Sha256
    source_id: Identifier
    run_id: Identifier
    source_snapshot_id: Identifier
    instrument_ids: Annotated[tuple[Identifier, ...], Field(max_length=2)] = ()
    step_count: Annotated[int, Field(ge=1, le=MAX_STEPS)] | None = None
    job: _Job
    result_available: bool
    report_available: bool

    @model_validator(mode="after")
    def same_resource(self) -> Self:
        if self.job.resource_id != self.analysis_id:
            raise ValueError("The operation must belong to the analysis.")
        if self.job.state != "succeeded" and (self.report_available or self.result_available):
            raise ValueError("The service advertised output before the analysis succeeded.")
        if bool(self.instrument_ids) != (self.step_count is not None) or len(
            set(self.instrument_ids)
        ) != len(self.instrument_ids):
            raise ValueError("Snapshot grid metadata must describe distinct instruments and steps.")
        return self

    @property
    def source_identity(self) -> tuple[str, str, str]:
        return self.source_id, self.run_id, self.source_snapshot_id

    def check_snapshot_metadata(
        self, source: SourceIdentity, instruments: tuple[ExportInstrument, ...], step_count: int
    ) -> None:
        if (
            self.source_identity != (source.source_id, source.run_id, source.snapshot_id)
            or (
                self.instrument_ids
                and self.instrument_ids != tuple(item.instrument_id for item in instruments)
            )
            or (self.step_count is not None and self.step_count != step_count)
        ):
            raise ValueError("The analysis snapshot metadata differs from the supplied data.")


async def _submit(
    client: httpx2.AsyncClient, input_path: Path, model_version: str, key: UUID
) -> tuple[_Analysis, ExportV2]:
    payload = read_file(input_path, MAX_INPUT_BYTES)
    try:
        export = parse_export_v2(payload)
    except ValidationError as error:
        detail = error.errors(include_context=False, include_input=False)[0]
        raise ValueError(f"Invalid export: {display_text(detail['msg'])}") from None
    saved = _Snapshot.model_validate_json(
        await request(client, "snapshots", content=payload, expected_status=201)
    )
    if saved.content_sha256 != export.content_sha256:
        raise ValueError("The saved snapshot does not match the input export.")
    body = {"snapshot_id": str(saved.snapshot_id), "model_version_id": model_version}
    analysis = _Analysis.model_validate_json(
        await request(
            client,
            "analyses",
            content=json.dumps(body).encode(),
            key=key,
            expected_status=202,
            command="analyze",
        )
    )
    if (
        analysis.snapshot_id != saved.snapshot_id
        or analysis.snapshot_sha256 != saved.content_sha256
    ):
        raise ValueError("The service returned an analysis for a different snapshot.")
    if model_version != "active" and analysis.job.model.model_version_id != model_version:
        raise ValueError("The service accepted a different model version.")
    analysis.check_snapshot_metadata(export.source, export.instruments, export.time_grid.step_count)
    if not analysis.instrument_ids:
        analysis = analysis.model_copy(
            update={
                "instrument_ids": tuple(item.instrument_id for item in export.instruments),
                "step_count": export.time_grid.step_count,
            }
        )
    return analysis, export


async def _wait_for_success(
    client: httpx2.AsyncClient, analysis_id: UUID, status: _Analysis | None
) -> _Analysis:
    path = f"analyses/{analysis_id}"
    receipt = status
    known_grid = None
    while True:
        if status is None:
            status = _Analysis.model_validate_json(await request(client, path))
        if status.analysis_id != analysis_id:
            raise ValueError("The service returned a different analysis ID.")
        if receipt is None:
            receipt = status
        elif (
            status.snapshot_id != receipt.snapshot_id
            or status.snapshot_sha256 != receipt.snapshot_sha256
            or status.source_identity != receipt.source_identity
            or status.job.model != receipt.job.model
            or status.job.operation_id != receipt.job.operation_id
        ):
            raise ValueError("The analysis job, snapshot or model changed while waiting.")
        # Older API replicas can omit the grid. Pin the first grid supplied by
        # any replica and carry it into the download if the last receipt omits it.
        if status.instrument_ids:
            grid = (status.instrument_ids, status.step_count)
            if known_grid is not None and grid != known_grid:
                raise ValueError("The analysis snapshot grid changed while waiting.")
            known_grid = grid
        if status.job.state == "succeeded":
            if known_grid is not None and not status.instrument_ids:
                status = status.model_copy(
                    update={"instrument_ids": known_grid[0], "step_count": known_grid[1]}
                )
            return status
        if status.job.state == "failed":
            failure = status.job.failure
            detail = f" ({failure.code}): {display_text(failure.message)}" if failure else "."
            raise ValueError(f"Analysis failed{detail}")
        if status.job.state == "cancelled":
            raise ValueError("The analysis was cancelled.")
        await asyncio.sleep(1.5)
        status = None


async def _save_download(
    client: httpx2.AsyncClient,
    analysis: _Analysis,
    output_format: Literal["html", "json"],
    submitted: ExportV2 | None,
    output: Path,
) -> None:
    path = f"analyses/{analysis.analysis_id}"
    if output_format == "html":
        if not analysis.report_available:
            raise ValueError("The analysis succeeded without a saved HTML report.")
        with new_binary_output(output) as stream:
            await request(
                client,
                path + "/report",
                media_type="text/html",
                limit=MAX_REPORT_BYTES,
                attachment=f"regimex-analysis-{analysis.analysis_id}.html",
                output=stream,
            )
            size = stream.tell()
            if size == 0:
                raise ValueError("The service returned an empty report.")
            stream.seek(0)
            if not stream.read(128).lstrip().lower().startswith(b"<!doctype html>"):
                raise ValueError("The downloaded file is not a Regimex HTML report.")
            stream.seek(max(0, size - 128))
            if not stream.read().rstrip().lower().endswith(b"</html>"):
                raise ValueError("The downloaded HTML report is incomplete.")
        return

    from regimex.analysis_result import AnalysisResult

    if not analysis.result_available:
        raise ValueError("The analysis succeeded without a saved JSON result.")
    data = await request(client, path + "/result", limit=MAX_INPUT_BYTES)
    try:
        result = AnalysisResult.model_validate_json(data)
    except ValidationError as error:
        if error.error_count() == 1:
            detail = error.errors(include_context=False, include_input=False)[0]
            if detail["loc"] == ("result_version",) and detail["type"] == "missing":
                raise ValueError("The saved result is missing its result_version.") from None
        raise
    if (result.analysis_id, result.snapshot_id) != (analysis.analysis_id, analysis.snapshot_id):
        raise ValueError("The saved result belongs to a different analysis or snapshot.")
    if result.snapshot_sha256 != analysis.snapshot_sha256 or result.model != analysis.job.model:
        raise ValueError("The saved result differs from the snapshot or model pinned at intake.")
    if not result.matches_inference_policy():
        raise ValueError("The saved inference settings differ from the policy pinned at intake.")
    analysis.check_snapshot_metadata(result.source, result.instruments, result.time_grid.step_count)
    if submitted is not None:
        from regimex.application.report import verify_result_observations

        try:
            verify_result_observations(submitted, result)
        except ValueError as error:
            raise ValueError(
                "The saved result conflicts with the metadata or observations of the export."
            ) from error
    write_new_file(output, data)


async def analyze(
    *,
    input_path: Path | None,
    analysis_id: UUID | None,
    model_version: str | None,
    idempotency_key: UUID | None,
    origin: str,
    token_file: Path,
    output: Path,
    timeout: int,
    progress: Callable[[str], None],
    output_format: Literal["html", "json"] = "html",
    ca_file: Path | None = None,
) -> None:
    if (input_path is None) == (analysis_id is None):
        raise ValueError("Supply exactly one of --input and --analysis-id.")
    if analysis_id is not None and (model_version is not None or idempotency_key is not None):
        raise ValueError("--model and --idempotency-key apply only to a new submission.")
    if output.exists() or output.is_symlink():
        raise ValueError(f"Output already exists: {output}. Choose a new filename.")
    if model_version is not None and not 1 <= len(model_version) <= 128:
        raise ValueError("The model version must contain between 1 and 128 characters.")
    if model_version is not None and "\x00" in model_version:
        raise ValueError("The model version cannot contain a null character.")
    async with connect(origin, token_file, timeout=timeout, ca_file=ca_file) as client:
        output.parent.mkdir(parents=True, exist_ok=True)
        status = None
        submitted = None
        if input_path is not None:
            key = idempotency_key or uuid4()
            progress(f"Idempotency key: {key}")
            status, submitted = await _submit(client, input_path, model_version or "active", key)
            # Only JSON verification needs the original observations after submission.
            if output_format == "html":
                submitted = None
            analysis_id = status.analysis_id
        progress(f"Analysis ID: {analysis_id}")
        assert analysis_id is not None
        progress(f"Open in browser: {client.base_url.join(f'/?analysis={analysis_id}')}")
        completed = await _wait_for_success(client, analysis_id, status)
        await _save_download(client, completed, output_format, submitted, output)

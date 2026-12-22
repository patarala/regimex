"""Old snapshots gain display metadata only on authorized, successful details."""

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock, call
from uuid import uuid4

import pytest
from support.report_fixtures import prediction_for

from regimex.application.service import AnalysisService
from regimex.exports import load_export_v2
from regimex.infrastructure.object_store import ObjectIntegrityError
from regimex.operations import Operation, start_attempt, succeed
from regimex.service_contracts import AnalysisSummary, NotFound, Principal, UnsupportedContract
from regimex.storage import json_bytes

PREDICTION = prediction_for(
    load_export_v2(Path(__file__).parent / "fixtures" / "experiment-v2.json")
)
OWNER = Principal(owner_id="alice", role="user", token_id=uuid4())
ANALYSIS_ID = PREDICTION.analysis_id
SNAPSHOT_ID = PREDICTION.snapshot_id
RESULT = PREDICTION.model_dump(mode="json")


def saved_analysis(
    tmp_path: Path, payload: bytes = json_bytes(RESULT)
) -> tuple[AnalysisService, Mock, AnalysisSummary]:
    now = datetime.now(UTC)
    token = uuid4()
    operation = Operation(
        operation_id=ANALYSIS_ID,
        owner_id=OWNER.owner_id,
        kind="analysis",
        resource_id=str(ANALYSIS_ID),
        request_sha256="a" * 64,
        idempotency_key="saved",
        model=PREDICTION.model,
        created_at=now,
        updated_at=now,
    )
    summary = AnalysisSummary(
        analysis_id=ANALYSIS_ID,
        snapshot_id=SNAPSHOT_ID,
        snapshot_sha256=PREDICTION.snapshot_sha256,
        source_id=PREDICTION.source.source_id,
        run_id=PREDICTION.source.run_id,
        source_snapshot_id=PREDICTION.source.snapshot_id,
        operation=succeed(
            start_attempt(operation, token, now), token, hashlib.sha256(payload).hexdigest(), now
        ),
        result_available=True,
    )
    repository = Mock()
    repository.get_analysis_summary.return_value = summary
    repository.accept_analysis.return_value = summary
    repository.list_analysis_summaries.return_value = (summary,)
    repository.result_document.return_value = (summary, payload)
    return AnalysisService(repository, Mock(), Mock(), tmp_path), repository, summary


def test_current_status_and_full_record_replay_do_not_fetch_extra_results(tmp_path: Path) -> None:
    service, repository, original = saved_analysis(tmp_path)
    current = original.model_copy(
        update={
            "instrument_ids": tuple(item.instrument_id for item in PREDICTION.instruments),
            "step_count": PREDICTION.time_grid.step_count,
        }
    )
    repository.get_analysis_summary.return_value = current
    assert service.get_analysis_summary(OWNER, ANALYSIS_ID) == current
    service.submit_analysis(OWNER, SNAPSHOT_ID, idempotency_key="saved")
    repository.record_for_receipt.assert_called_once_with(OWNER, original)
    repository.result_document.assert_not_called()


def test_individual_status_and_replay_reuse_verified_grid_without_mutating_history(
    tmp_path: Path,
) -> None:
    service, repository, original = saved_analysis(tmp_path)
    assert service.list_analysis_summaries(OWNER) == (original,)
    repository.result_document.assert_not_called()
    accepted = service.accept_analysis(OWNER, SNAPSHOT_ID, idempotency_key="saved")
    assert accepted.instrument_ids == tuple(item.instrument_id for item in PREDICTION.instruments)
    assert accepted.step_count == PREDICTION.time_grid.step_count
    assert service.get_analysis_summary(OWNER, ANALYSIS_ID) == accepted
    assert original.step_count is None and not original.instrument_ids
    assert accepted.operation == original.operation
    repository.result_document.assert_called_once_with(OWNER, ANALYSIS_ID)

    repository.get_analysis_summary.return_value = original.model_copy(update={"run_id": "other"})
    with pytest.raises(ObjectIntegrityError):
        service.get_analysis_summary(OWNER, ANALYSIS_ID)
    repository.get_analysis_summary.side_effect = NotFound()
    with pytest.raises(NotFound):
        service.get_analysis_summary(OWNER, ANALYSIS_ID)
    repository.result_document.assert_called_once_with(OWNER, ANALYSIS_ID)


def test_comparison_authorizes_both_before_loading_an_old_grid(tmp_path: Path) -> None:
    service, repository, summary = saved_analysis(tmp_path)
    other = uuid4()
    repository.get_analysis_summary.side_effect = [summary, NotFound()]
    with pytest.raises(NotFound):
        service.compare_analyses(OWNER, ANALYSIS_ID, other)
    assert repository.get_analysis_summary.call_args_list == [
        call(OWNER, ANALYSIS_ID),
        call(OWNER, other),
    ]
    repository.result_document.assert_not_called()


def test_delivery_uses_one_result_read_and_download_rechecks_storage(tmp_path: Path) -> None:
    service, repository, summary = saved_analysis(tmp_path)
    detail, documents = service.delivery_documents(OWNER, ANALYSIS_ID, include_report=False)
    assert detail.step_count == PREDICTION.time_grid.step_count
    assert detail.operation == summary.operation
    assert list(documents) == [("result.json", json_bytes(RESULT))]
    repository.result_document.assert_called_once_with(OWNER, ANALYSIS_ID)
    assert service.read_result(OWNER, ANALYSIS_ID) == json_bytes(RESULT)
    assert repository.result_document.call_count == 2


def test_recovery_rejects_a_different_committed_digest(tmp_path: Path) -> None:
    service, repository, summary = saved_analysis(tmp_path)
    changed = summary.operation.model_copy(update={"result_sha256": "f" * 64})
    repository.get_analysis_summary.return_value = summary.model_copy(update={"operation": changed})
    with pytest.raises(ObjectIntegrityError, match="changed"):
        service.get_analysis_summary(OWNER, ANALYSIS_ID)


@pytest.mark.parametrize(
    "change",
    [
        {"analysis_id": str(uuid4())},
        {"snapshot_id": str(uuid4())},
        {"snapshot_sha256": "f" * 64},
        {"source": {**RESULT["source"], "run_id": "other"}},
        {"model": {**RESULT["model"], "bundle_sha256": "b" * 64}},
        {"model": {**RESULT["model"], "inference_policy_sha256": "b" * 64}},
        {"time_grid": {**RESULT["time_grid"], "step_count": PREDICTION.time_grid.step_count + 1}},
        {"instruments": []},
        {"decoder_version": "duration-viterbi/1.1"},
        {"analysis": {**RESULT["analysis"], "version": "2.3"}},
        {"analysis": {**RESULT["analysis"], "version": "2.4"}},
    ],
)
def test_recovery_rejects_invalid_results(tmp_path: Path, change: dict[str, object]) -> None:
    service, _, _ = saved_analysis(tmp_path, json_bytes({**RESULT, **change}))
    with pytest.raises(ObjectIntegrityError):
        service.get_analysis_summary(OWNER, ANALYSIS_ID)


def test_recovery_rejects_unknown_result_versions(tmp_path: Path) -> None:
    service, _, _ = saved_analysis(tmp_path, json_bytes({**RESULT, "result_version": "1.0"}))
    with pytest.raises(UnsupportedContract):
        service.get_analysis_summary(OWNER, ANALYSIS_ID)


@pytest.mark.parametrize("version", ["2.0", "2.1", "2.2", "2.3"])
def test_recovery_accepts_the_decoder_for_each_supported_profile(
    tmp_path: Path, version: str
) -> None:
    payload = json_bytes(
        {
            **RESULT,
            "analysis": {**RESULT["analysis"], "version": version},
            "decoder_version": "duration-viterbi/1.1"
            if version == "2.3"
            else "duration-viterbi/1.0",
        }
    )
    service, _, _ = saved_analysis(tmp_path, payload)
    assert (
        service.get_analysis_summary(OWNER, ANALYSIS_ID).step_count
        == PREDICTION.time_grid.step_count
    )

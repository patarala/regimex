"""Keep offline training imports opt-in and tie external scores to the frozen model."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from regimex.external_evaluations import read_external_evaluations
from regimex.storage import digest, write_json
from regimex.terminal_training import register_completed_bundle, register_frozen_selection


def test_offline_registration_uses_only_the_committed_bundle_and_token_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("REGIMEX_TRAINING_TOKEN_FILE", raising=False)
    run = Mock()
    monkeypatch.setattr("regimex.terminal_training.subprocess.run", run)
    register_completed_bundle(tmp_path / "bundle", "0" * 64)
    register_frozen_selection(tmp_path)
    run.assert_not_called()
    token = tmp_path / "admin.token"
    token.write_text("private example")
    monkeypatch.setenv("REGIMEX_TRAINING_TOKEN_FILE", str(token))
    selection = tmp_path / "selection"
    selection.mkdir()
    frozen = selection / "freeze.json"
    write_json(frozen, {"challenger": None})
    register_frozen_selection(tmp_path)
    run.assert_not_called()
    manifest = "1" * 64
    write_json(frozen, {"challenger": "blend", "bundle_sha256": manifest})
    final = tmp_path / "native.json"
    register_frozen_selection(tmp_path, native_final=final)
    run.assert_called_once_with(
        [
            sys.executable,
            "-m",
            "regimex",
            "service",
            "register-model",
            "--bundle",
            str(selection / "bundle"),
            "--manifest-sha256",
            manifest,
            "--token-file",
            str(token),
            "--selection-file",
            str(frozen),
            "--native-final",
            str(final),
        ],
        check=True,
    )


def test_unavailable_service_keeps_offline_results_and_prints_a_retry_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    token = tmp_path / "admin token"
    token.write_text("private example")
    monkeypatch.setenv("REGIMEX_TRAINING_TOKEN_FILE", str(token))
    run = Mock(side_effect=subprocess.CalledProcessError(1, ["registration"]))
    monkeypatch.setattr("regimex.terminal_training.subprocess.run", run)
    bundle = tmp_path / "local bundle"
    bundle.mkdir()
    quality = tmp_path / "direction scores.json"
    register_completed_bundle(bundle, "1" * 64, direction_quality=quality)
    error = capsys.readouterr().err
    assert f"--direction-quality '{quality}'" in error
    assert bundle.is_dir() and str(bundle) in error
    assert "Retry" in error and f"--token-file '{token}'" in error
    assert "private example" not in error


def test_native_qualification_agrees_with_its_recorded_gates(tmp_path: Path) -> None:
    manifest = "1" * 64
    freeze, result = tmp_path / "freeze.json", tmp_path / "native.json"
    write_json(
        freeze, {"challenger": "forest", "bundle_sha256": manifest, "protocol_sha256": "2" * 64}
    )
    record = {
        "challenger": "forest",
        "freeze_sha256": digest(freeze),
        "scores": {"forest": {"interval_macro_f1": 0.8, "point_macro_f1": 0.9}},
        "experiments": 32,
        "checks": {"validation_winner": True, "per_length_interval_f1": False},
    }
    options = dict(selection_file=freeze, native_final=result, controlled_final=None)
    write_json(result, {**record, "native_qualified": False})
    (evidence,) = read_external_evaluations(manifest, **options)
    assert not evidence.passed
    write_json(result, {**record, "native_qualified": True})
    with pytest.raises(ValueError, match="Invalid native_final"):
        read_external_evaluations(manifest, **options)


@pytest.mark.parametrize("nested", [False, True])
def test_controlled_reports_preserve_the_failed_gate_and_original_bytes(
    tmp_path: Path, nested: bool
) -> None:
    manifest, protocol = "1" * 64, "3" * 64
    freeze = tmp_path / "freeze.json"
    report = tmp_path / "transfer.json"
    write_json(
        freeze,
        {"challenger": "forest", "bundle_sha256": manifest, "controlled_plan_sha256": protocol},
    )
    gates = {
        "pooled": False,
        "stability": True,
        "per_class": {
            "sideways": False,
            "growth": True,
            "decline": False,
        },
    }
    data: dict[str, Any] = {
        "challenger": "forest",
        "freeze_sha256": digest(freeze),
        "plan_sha256": protocol,
        "paired_paths": 384,
        "checks": {"forest": gates} if nested else gates,
        "results": {"forest": {"interval": {"pooled": {"macro_f1": 0.85}}}},
    }
    write_json(report, data)
    options = dict(selection_file=freeze, native_final=None, controlled_final=report)
    (evidence,) = read_external_evaluations(manifest, **options)
    assert evidence.kind == "controlled_transfer" and not evidence.passed
    assert evidence.bundle_sha256 == manifest and evidence.protocol_sha256 == protocol
    assert evidence.freeze_sha256 == digest(freeze) and evidence.report_sha256 == digest(report)
    assert evidence.interval_macro_f1 == 0.85 and evidence.point_macro_f1 is None
    with pytest.raises(ValueError, match="another bundle"):
        read_external_evaluations("0" * 64, **options)
    with pytest.raises(ValueError, match="require --selection-file"):
        read_external_evaluations(
            manifest, selection_file=None, native_final=None, controlled_final=report
        )
    pooled = data["results"]["forest"]["interval"]["pooled"]
    pooled.update(class_names=["sideways", "growth", "decline"], per_class={})
    write_json(report, data)
    with pytest.raises(ValueError, match="Invalid controlled_transfer"):
        read_external_evaluations(manifest, **options)
    write_json(report, {**data, "plan_sha256": "4" * 64})
    with pytest.raises(ValueError, match="Invalid controlled_transfer"):
        read_external_evaluations(manifest, **options)


@pytest.mark.parametrize(
    "change",
    ["score", "population", "short", "unmatched_short", "steps", "protocol", "lengths", "ok"],
)
def test_native_import_reconciles_the_original_experiment_counts(
    tmp_path: Path, change: str
) -> None:
    manifest = "1" * 64
    freeze, result = tmp_path / "freeze.json", tmp_path / "native.json"
    write_json(
        freeze, {"challenger": "forest", "bundle_sha256": manifest, "protocol_sha256": "2" * 64}
    )
    write_json(
        result,
        {
            "challenger": "forest",
            "freeze_sha256": digest(freeze),
            "native_qualified": True,
            "experiments": 2 if change == "population" else 1,
            "scores": {
                "forest": {
                    "interval_macro_f1": 0.9 if change == "score" else 1.0,
                    "point_macro_f1": None,
                }
            },
            "experiment_counts": {"forest": {"group-1": [1, 0, 0] * 3 + [0] * 11}},
        },
    )
    data = json.loads(result.read_bytes())
    counts = data["experiment_counts"]["forest"]["group-1"]
    if change == "short":
        counts[9:11] = [3, 2]
    elif change == "unmatched_short":
        counts[9:11] = [0, 1]
    elif change == "steps":
        counts[12] = 4
    elif change == "protocol":
        data["protocol_sha256"] = "9" * 64
    elif change == "lengths":
        data["lengths"] = {"256": 3}
    write_json(result, data)
    if change == "ok":
        (evidence,) = read_external_evaluations(
            manifest, selection_file=freeze, native_final=result, controlled_final=None
        )
        assert evidence.interval_macro_f1 == 1 and evidence.point_macro_f1 is None
    else:
        with pytest.raises(ValueError, match="Invalid native_final"):
            read_external_evaluations(
                manifest, selection_file=freeze, native_final=result, controlled_final=None
            )


@pytest.mark.parametrize("data", [b'{"challenger":"a","challenger":"b"}', b'{"value":NaN}'])
def test_external_evidence_rejects_ambiguous_json(tmp_path: Path, data: bytes) -> None:
    from regimex.external_evaluations import read_evidence_file

    path = tmp_path / "report.json"
    path.write_bytes(data)
    with pytest.raises(ValueError, match="JSON"):
        read_evidence_file(path)


@pytest.mark.parametrize(
    "detail", ["class_counts", "short_rate", "probabilities", "stratum", "integer_score"]
)
def test_full_native_report_cannot_hide_conflicting_diagnostics(
    tmp_path: Path, detail: str
) -> None:
    bundle = "7" * 64
    selection, final = tmp_path / "freeze.json", tmp_path / "scores.json"
    write_json(
        selection, {"challenger": "model", "bundle_sha256": bundle, "protocol_sha256": "b" * 64}
    )
    perfect = dict(f1=1.0, precision=1.0, recall=1.0, matched=2, support=2, predicted=2)
    per_class = dict.fromkeys(("sideways", "growth", "decline"), perfect)
    bad: dict[str, dict[str, object]] = {
        "class_counts": {"interval_per_class": per_class},
        "short_rate": {"short_sideways_recall": 0.0},
        "integer_score": {"sideways_precision": 10**500},
        "probabilities": {"probabilities": {"rows": 1, "brier": 0.0, "log_loss": 0.0}},
        "stratum": {
            "by_length": {"256": {"interval_macro_f1": 1.0, "interval_per_class": per_class}}
        },
    }
    write_json(
        final,
        {
            "challenger": "model",
            "freeze_sha256": digest(selection),
            "experiments": 1,
            "lengths": {"256": 1},
            "native_qualified": True,
            "scores": {"model": {"interval_macro_f1": 1.0, "point_macro_f1": None, **bad[detail]}},
            "experiment_counts": {"model": {"run": [1, 0, 0] * 3 + [0] * 11}},
        },
    )
    with pytest.raises(ValueError, match="Invalid native_final"):
        read_external_evaluations(
            bundle, selection_file=selection, native_final=final, controlled_final=None
        )


@pytest.mark.parametrize("detail", ["views", "rates", "bands", "short", "groups"])
def test_full_controlled_report_reconciles_views_and_rates(tmp_path: Path, detail: str) -> None:
    bundle = "7" * 64
    selection, final = tmp_path / "freeze.json", tmp_path / "scores.json"
    write_json(selection, {"challenger": "model", "bundle_sha256": bundle})
    names = ["sideways", "growth", "decline"]
    correct = dict(f1=1.0, precision=1.0, recall=1.0, matched=1, support=1, predicted=1)
    pooled = {"macro_f1": 1.0, "class_names": names, "per_class": dict.fromkeys(names, correct)}
    result = {"interval": {"pooled": pooled}}
    if detail == "views":
        result["interval"].update(complete=pooled, masked=pooled)
    if detail in ("rates", "bands"):
        result["changed"] = {
            "pooled": {"changed": 0, "common": 3, "fraction": 0.75 if detail == "rates" else 0.0},
            "1-32": {"changed": 0, "common": 2, "fraction": 0.0},
        }
    if detail == "short":
        result["designed_short_pauses"] = {
            "complete": {"matched": 1, "references": 1, "fraction": 1.0},
            "masked": {"matched": 2, "references": 2, "fraction": 1.0},
        }
    write_json(
        final,
        {
            "challenger": "model",
            "freeze_sha256": digest(selection),
            "plan_sha256": "b" * 64,
            "paired_paths": 6,
            "groups": 4 if detail == "groups" else 2,
            "results": {"model": result},
            "checks": {"pooled": True, "stability": True, "per_class": dict.fromkeys(names, True)},
        },
    )
    with pytest.raises(ValueError, match="Invalid controlled_transfer"):
        read_external_evaluations(
            bundle, selection_file=selection, native_final=None, controlled_final=final
        )

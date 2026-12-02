"""The process benchmark measures the worker's predictor and checks each original grid."""

import hashlib
import importlib
import json
import sys
import weakref
from io import StringIO
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from regimex.features import DoubleArray
    from regimex.model_contracts import ObservationInputs
    from regimex.model_registry import InferenceRuntime


@pytest.fixture
def benchmark(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    return importlib.import_module("benchmark_inference_process")


def test_fingerprints_require_service_dtype_and_preserve_noncontiguous_rows(
    benchmark: ModuleType,
) -> None:
    np = pytest.importorskip("numpy")
    row = np.array([[0.25, 0.5, 0.25]], dtype=np.float64)
    values = np.broadcast_to(row, (5, 3))
    assert (
        benchmark.probability_digest(values, 5)
        == hashlib.sha256(values.astype("<f8").tobytes()).hexdigest()
    )
    with pytest.raises(ValueError, match="float64"):
        benchmark.probability_digest(values.astype(np.float32), 5)


def test_reuse_releases_each_prediction_and_rechecks_the_bundle(
    benchmark: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    np = pytest.importorskip("numpy")
    from regimex import model_bundles
    from regimex.application import analysis_computation
    from regimex.market_export import sample_snapshot

    export = sample_snapshot(seed=44, steps=8, instruments=1)
    source = tmp_path / "snapshot.json"
    source.write_text(export.model_dump_json())
    manifest = SimpleNamespace(
        model_version_id="benchmark", architecture_id="tcn", implementation_version="1"
    )
    last: weakref.ReferenceType[DoubleArray] | None = None
    calls: list[str] = []

    def predict(inputs: ObservationInputs, *, runtime: InferenceRuntime) -> DoubleArray:
        nonlocal last
        assert runtime.threads == 1
        assert last is None or last() is None
        result: DoubleArray = np.zeros((inputs.row_count, 3), dtype=np.float64)
        result[:, 0] = 1
        last = weakref.ref(result)
        calls.append("predict")
        return result

    def verify(path: Path, **options: str) -> None:
        assert path == tmp_path
        assert options == {
            "manifest_sha256": "a" * 64,
            "architecture_id": "tcn",
            "implementation_version": "1",
        }
        calls.append("verify")

    monkeypatch.setattr(benchmark, "read_manifest", lambda *_: manifest)
    monkeypatch.setattr(
        analysis_computation,
        "restore_bundle",
        lambda *a, **k: (SimpleNamespace(predict=predict), manifest),
    )
    monkeypatch.setattr(model_bundles, "verify_model_bundle", verify)
    benchmark.predict(tmp_path, "a" * 64, [source] * 3)
    assert calls == ["predict", "verify", "predict", "verify", "predict"]
    jobs = json.loads(capsys.readouterr().out)["jobs"]
    assert jobs[0]["reverify_ms"] is None and all(row["reverify_ms"] >= 0 for row in jobs[1:])
    assert all(row["rows"] == 8 and row["snapshot_sha256"] == export.content_sha256 for row in jobs)


def test_peak_memory_uses_the_current_program_and_omits_unavailable_metrics(
    benchmark: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    status = "Name:\tpython\nVmHWM:\t  27 kB\nVmRSS:\t 14 kB\n"
    monkeypatch.setattr(Path, "open", lambda path: StringIO(status))
    assert benchmark.process_peak_rss() == 27 * 1024
    status = "Name:\tpython\n"
    assert benchmark.process_peak_rss() is None


@pytest.mark.parametrize("corrupt", [False, True])
def test_parent_checks_actual_grid_and_supports_reversed_order(
    benchmark: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    corrupt: bool,
) -> None:
    pytest.importorskip("numpy")
    from regimex import market_export
    from regimex.market_export import sample_snapshot

    monkeypatch.setattr(sys, "argv", ["benchmark", "--bundle", str(tmp_path), "--first", "reused"])
    monkeypatch.setattr(
        benchmark, "read_manifest", lambda *_: SimpleNamespace(model_version_id="v1")
    )
    monkeypatch.setattr(benchmark, "SEEDS", (1, 2))
    monkeypatch.setattr(
        market_export,
        "sample_snapshot",
        lambda seed, **kw: sample_snapshot(seed=seed, steps=8, instruments=1),
    )
    batches: list[int] = []

    def timed(bundle: Path, digest: str, paths: list[Path]) -> dict[str, Any]:
        batches.append(len(paths))
        return {
            "wall_ms": 1,
            "jobs": [
                {
                    "snapshot_sha256": json.loads(path.read_text())["content_sha256"],
                    "rows": 7 if corrupt else 8,
                    "probabilities_sha256": "a" * 64,
                }
                for path in paths
            ],
        }

    monkeypatch.setattr(benchmark, "measure", timed)
    if corrupt:
        with pytest.raises(ValueError, match="expected snapshot"):
            benchmark.main()
        assert capsys.readouterr().out == ""
    else:
        benchmark.main()
        result = json.loads(capsys.readouterr().out)
        assert result["first_mode"] == "reused" and result["probabilities_bitwise_equal"]
    assert batches == [2, 1, 1]


def test_missing_or_oversized_manifest_exits_before_generating_snapshots(
    benchmark: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from regimex.model_bundles import MAX_BUNDLE_MANIFEST_BYTES

    monkeypatch.setattr(sys, "argv", ["benchmark", "--bundle", str(tmp_path)])
    with pytest.raises(SystemExit) as missing:
        benchmark.main()
    assert missing.value.code == 2 and "Cannot read the model bundle" in capsys.readouterr().err
    (tmp_path / "manifest.json").write_bytes(b" " * (1 + MAX_BUNDLE_MANIFEST_BYTES))
    with pytest.raises(SystemExit) as oversized:
        benchmark.main()
    assert oversized.value.code == 2 and "byte limit" in capsys.readouterr().err

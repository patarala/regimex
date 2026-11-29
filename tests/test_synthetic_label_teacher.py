"""Exercise the frozen label teacher's grid, class order and numeric weight envelope."""

import hashlib
import json
from importlib import import_module
from pathlib import Path
from types import ModuleType
from zipfile import ZipFile

import pytest

from regimex.exports import ExportPayloadV2, ExportV2, load_export_v2, seal_export
from regimex.storage import digest


@pytest.fixture
def teacher(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return import_module("synthetic_label_teacher")


@pytest.fixture
def stump(teacher: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    import numpy as np

    path = tmp_path / "stump.npz"
    np.savez_compressed(
        path,
        offsets=[0, 3],
        feature=np.array([0, -2, -2], dtype=np.int16),
        threshold=[0.0, -2.0, -2.0],
        left=[1, -1, -1],
        right=[2, -1, -1],
        probability=[[0.0, 0.5, 0.5], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
    )
    with ZipFile(path) as archive:
        members = [hashlib.sha256(archive.read(n)).digest() for n in archive.namelist()]
    monkeypatch.setattr(teacher, "ARRAYS_SHA256", hashlib.sha256(b"".join(members)).hexdigest())
    return path


def snapshot() -> ExportV2:
    fixture = Path(__file__).with_name("fixtures") / "experiment-v2.json"
    payload = load_export_v2(fixture).model_dump(mode="json", exclude={"content_sha256"})
    payload["instruments"].append(
        {**payload["instruments"][0], "base_asset": "B", "instrument_id": "B/Q"}
    )
    template = payload["observations"][1]
    payload["time_grid"].update(step_count=144, completed_horizon=172.0)
    rows: list[dict[str, object]] = []
    for step in range(144):
        row = {**template, "step": step, "price_state": "observed", "last_price": 100 + step}
        if step == 12 or 72 <= step < 104:
            row.update(price_state="unknown", last_price=None)
        elif 40 <= step < 72:
            # With both execution totals missing, the carried-price state establishes inactivity.
            row.update(price_state="carried", last_price=139)
        elif step >= 104:
            row["last_price"] = 300 - step
        rows.extend(
            (
                row,
                {
                    **template,
                    "instrument_id": "B/Q",
                    "step": step,
                    "price_state": "observed",
                    "last_price": 300 - step,
                },
            )
        )
    payload["observations"] = rows
    return seal_export(ExportPayloadV2.model_validate_json(json.dumps(payload)))


def test_apply_preserves_each_original_grid_and_provenance(
    teacher: ModuleType, stump: Path, tmp_path: Path
) -> None:
    export = snapshot()
    source, destination = tmp_path / "export.json", tmp_path / "labels.json"
    source.write_text(export.model_dump_json())
    teacher.apply(stump, source, destination)
    report = json.loads(destination.read_bytes())
    assert report["export_sha256"] == export.content_sha256
    assert report["time_grid"] == export.time_grid.model_dump(mode="json")
    assert report["weights_sha256"] == digest(stump)
    assert report["arrays_sha256"] == teacher.ARRAYS_SHA256
    assert report["policy"] == "synthetic-drift-teacher/1.0"
    assert report["reference_kind"] == "experimental_automatic"
    assert report["class_names"] == ["sideways", "growth", "decline"]
    assert [
        (s["instrument_id"], s["start"], s["stop"], s["direction"], s["status"])
        for s in report["intervals"]
    ] == [
        ("A/Q", 0, 40, "growth", "observed"),
        ("A/Q", 40, 72, None, "no_trades"),
        ("A/Q", 72, 104, None, "insufficient_data"),
        ("A/Q", 104, 144, "decline", "observed"),
        ("B/Q", 0, 144, "decline", "observed"),
    ]
    assert report["intervals"][0]["statistics"]["price_coverage"] == 39 / 40
    weights, _ = teacher.load_weights(stump)
    rows = tuple(r for r in export.observations if r.instrument_id == "A/Q")
    _, eligible = teacher.probabilities(rows, weights)
    assert eligible.tolist() == [True] * 40 + [False] * 64 + [True] * 40


def test_repacking_preserves_identity_but_changing_an_array_fails(
    teacher: ModuleType, stump: Path, tmp_path: Path
) -> None:
    repacked = tmp_path / "repacked.npz"
    altered = tmp_path / "different.npz"
    with ZipFile(stump) as original, ZipFile(repacked, "w") as packed, ZipFile(altered, "w") as bad:
        for name in reversed(original.namelist()):
            data = original.read(name)
            packed.writestr(name, data)
            bad.writestr(name, data + b"x" if name == "threshold.npy" else data)
    _, archive_digest = teacher.load_weights(repacked)
    assert digest(stump) != archive_digest == digest(repacked)
    with pytest.raises(ValueError, match="frozen numeric arrays"):
        teacher.load_weights(altered)


def test_features_use_elapsed_execution_time_and_the_frozen_column_order(
    teacher: ModuleType,
) -> None:
    import numpy as np

    steps = np.arange(129)
    executed = (steps % 4 == 0).astype(np.int64)
    rows = teacher.latent.observations(np.exp(0.0005 * (steps - steps % 4)), executed)
    features = teacher.block_features(rows)
    assert features.shape == (129, 27)
    expected: list[float] = []
    for clipped in (False, True):
        for radius in (4, 8, 16, 32, 64):
            expected.extend((0.5, 0.0005 * (2 * radius + 1) / 0.00004))
            if clipped:
                expected.append(0.0)
    expected.extend((9 / 33, 0.1))
    np.testing.assert_allclose(features[64], expected, rtol=1e-6, atol=1e-6)

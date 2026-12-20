"""Reproduce changes between reserving, freezing and opening offline evaluations."""

import json
import shutil
from importlib import import_module
from pathlib import Path

import pytest

from regimex.storage import digest, json_bytes

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def script_path(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("numpy")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))


def test_native_pause_schedule_binds_the_source_used_to_generate_prices(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    comparison = import_module("compare_trend_pauses")
    checkout = tmp_path / "source"
    for relative in ("src/regimex", "scripts"):
        for path in (ROOT / relative).rglob("*.py"):
            copy = checkout / path.relative_to(ROOT)
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, copy)
    for name in (".python-version", "uv.lock", "pyproject.toml"):
        shutil.copyfile(ROOT / name, checkout / name)
    monkeypatch.setattr(comparison, "ROOT", checkout)
    comparison.reserve(tmp_path, [])
    before = comparison.checked_plan(tmp_path)
    sources = comparison.protocol()["source_sha256"]
    for source in (
        "scripts/trend_pause_cases.py",
        "scripts/evaluation_receipts.py",
        "src/regimex/order_book.py",
        "src/regimex/market_sampling.py",
    ):
        assert sources[source] == digest(checkout / source)
    # Detector selection is deliberately deferred until calibration.
    (checkout / "src/regimex/trend_pauses.py").write_text("# candidate\n")
    assert comparison.checked_plan(tmp_path) == before
    (checkout / "src/regimex/market_sampling.py").write_text("# changed sampling\n")
    with pytest.raises(ValueError, match="protocol"):
        comparison.checked_plan(tmp_path)


def test_offline_protocol_tracks_deferred_helpers_and_ignores_unrelated_commands(
    tmp_path: Path,
) -> None:
    receipts = import_module("evaluation_receipts")
    scripts = tmp_path / "scripts"
    package = tmp_path / "src/regimex"
    scripts.mkdir()
    package.mkdir(parents=True)
    for file in ("pyproject.toml", ".python-version", "uv.lock", "src/regimex/__init__.py"):
        (tmp_path / file).touch()
    (scripts / "select_model.py").write_text("def score():\n    import helper\n")
    helper = scripts / "helper.py"
    helper.write_text("from features import sequence\n")
    (scripts / "features.py").write_text("import helper\n")
    (scripts / "unrelated.py").touch()
    original = receipts.experiment_sources(tmp_path, "select_model")
    assert "scripts/features.py" in original
    assert "scripts/unrelated.py" not in original
    helper.write_text("from replacement import sequence\n")
    (scripts / "replacement.py").touch()
    updated = receipts.experiment_sources(tmp_path, "select_model")
    assert "scripts/replacement.py" in updated
    assert "scripts/features.py" not in updated


@pytest.mark.parametrize(
    ("program", "environment"),
    [
        ("compare_training_populations", "scientific_environment"),
        ("compare_temporal_architectures", "scientific_digests"),
        ("confirm_training_populations", "environment"),
        ("compare_selection_panels", "software"),
        ("compare_direction_context", "software_fingerprint"),
        ("compare_adaptive_intervals", "fingerprint"),
        ("compare_forest_training_mix", "fingerprint"),
        ("evaluate_large_direction", "implementation"),
    ],
)
def test_frozen_training_identity_includes_the_snapshot_reader_and_model_code(
    program: str,
    environment: str,
) -> None:
    pytest.importorskip("torch")
    module = import_module(program)
    software = getattr(module, environment)()
    helpers = software.get("scripts", software.get("scoring_helpers"))
    scripts = {Path(key).stem: value for key, value in helpers.items()}
    for name in (program, "snapshot_locations", *getattr(module, "MODULES", {}).values()):
        assert scripts.get(name) == digest(ROOT / f"scripts/{name}.py"), name


@pytest.mark.parametrize(
    "command",
    ["compare_direction_context", "compare_adaptive_intervals", "compare_forest_training_mix"],
)
@pytest.mark.parametrize("reason", ["changed", "completed"])
def test_closed_or_mismatched_selection_cannot_start_a_new_holdout_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, reason: str
) -> None:
    pytest.importorskip("torch")
    trial = import_module(command)
    original = {"winner": trial.CANDIDATES[-1]}
    selected = {"winner": trial.CONTROL} if reason == "changed" else original
    (tmp_path / "freeze.json").write_bytes(json_bytes(selected))
    if reason == "completed":
        (tmp_path / "results.json").write_bytes(b"{}")
    monkeypatch.setattr(trial, "read_freeze", lambda _: original)
    monkeypatch.setattr(trial, "checked_reservation", lambda _: {})

    def accessed(*args: object) -> None:
        pytest.fail("Opened held-out data before verifying the recorded selection")

    monkeypatch.setattr(trial, "open_pool", accessed, raising=False)
    monkeypatch.setattr(trial, "measure", accessed)
    with pytest.raises(ValueError, match=r"changed|already been scored"):
        trial.score(tmp_path, tmp_path)
    assert not (tmp_path / "opened.json").exists()


@pytest.mark.parametrize(
    ("name", "verify"),
    [("confirm_pause_precision", "plan_hash"), ("compare_pause_recovery", "fingerprint")],
)
def test_schedule_offsets_cannot_change_from_integer_to_boolean(
    tmp_path: Path, name: str, verify: str
) -> None:
    program = import_module(name)
    program.reserve(tmp_path, [])
    path = tmp_path / "plan.json"
    plan = json.loads(path.read_bytes())
    offsets = plan["protocol"]["schedule_offsets"]
    offsets["sparse"] = True
    path.write_bytes(json_bytes(plan))
    with pytest.raises(ValueError, match="protocol"):
        getattr(program, verify)(tmp_path)


def test_confirmation_discards_results_if_the_candidate_changes_during_scoring(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    program = import_module("confirm_trend_pauses")
    candidate = tmp_path / "candidate.py"
    candidate.write_bytes(program.CANDIDATE.read_bytes())
    monkeypatch.setattr(program, "CANDIDATE", candidate)
    monkeypatch.setattr(program, "REPEATS", 1)
    monkeypatch.setattr(program, "DRAWS", 10)
    monkeypatch.setattr(program, "FAMILIES", ("flat", "plateau-32"))
    monkeypatch.setattr(program, "STRESS", ("flat", "plateau-48"))
    protocol = program.protocol()
    (tmp_path / "plan.json").write_bytes(json_bytes(protocol))
    frozen = {"protocol": protocol, "candidate_sha256": digest(candidate)}
    (tmp_path / "freeze.json").write_bytes(json_bytes(frozen))
    groups = program.groups

    def replace_before_calculation() -> object:
        candidate.write_text("# revised\n")
        return groups()

    monkeypatch.setattr(program, "groups", replace_before_calculation)
    with pytest.raises(ValueError, match="changed"):
        program.score(tmp_path)
    assert (tmp_path / "opened.json").is_file()
    assert not (tmp_path / "results.json").exists()

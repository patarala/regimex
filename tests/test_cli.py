"""The CLI exposes only current contracts and persistent service operations."""

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path
from textwrap import dedent
from uuid import NAMESPACE_URL, uuid5

import pytest
from support.report_fixtures import prediction_for
from typer.testing import CliRunner

from regimex.cli import app
from regimex.data_catalog import SourceSnapshot, content_hash, create_snapshot_member
from regimex.exports import ExportPayloadV2, ExportV2, seal_export
from regimex.market_identity import (
    SplitGroup,
    drift_seed_group,
    imported_seed_group,
    market_seed_group,
)

runner = CliRunner()


@pytest.mark.parametrize("args", [[], ["--help"]])
def test_usage(args: list[str]) -> None:
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "Usage:" in result.output
    assert "service" in result.output and "report" in result.output


@pytest.mark.parametrize("command", ["validate", "report"])
def test_snapshot_files_do_not_wait_for_a_pipe_writer(tmp_path: Path, command: str) -> None:
    if command == "report":
        pytest.importorskip("plotly")
    pipe = tmp_path / "input.json"
    os.mkfifo(pipe)
    args = [sys.executable, "-m", "regimex", command, "--input", str(pipe)]
    if command == "report":
        args.extend(("--blind", "--output", str(tmp_path / "report")))
    result = subprocess.run(args, timeout=10, capture_output=True, text=True)
    assert result.returncode == 1 and "regular file" in result.stderr


def test_version_and_module_entry_point() -> None:
    project = Path(__file__).resolve().parents[1] / "pyproject.toml"
    expected = "regimex " + tomllib.loads(project.read_text())["project"]["version"]
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0 and result.output.strip() == expected
    completed = subprocess.run(
        [sys.executable, "-m", "regimex", "--version"],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "NO_COLOR": "1"},
    )
    assert completed.stdout.strip() == expected


@pytest.mark.parametrize(("layout", "expected"), [("src", "1.2.3"), ("site-packages", "0.8.0")])
def test_version_follows_imported_code_after_switching_branches(
    tmp_path: Path, layout: str, expected: str
) -> None:
    project = tmp_path / "pyproject.toml"
    project.write_text('[project]\nname = "regimex"\nversion = "1.2.3"\n')
    packages = tmp_path / layout
    package = packages / "regimex"
    package.mkdir(parents=True)
    original = Path(__file__).parents[1] / "src/regimex/__init__.py"
    (package / "__init__.py").write_bytes(original.read_bytes())
    installed = packages / "regimex-0.8.0.dist-info"
    installed.mkdir()
    (installed / "METADATA").write_text("Name: regimex\nVersion: 0.8.0\n")
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            dedent(
                """
                import sys
                sys.path.insert(0, sys.argv[1])
                import regimex
                print(regimex.__version__)
                """
            ),
            str(packages),
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert completed.stdout.strip() == expected


@pytest.mark.parametrize(
    "command",
    [
        "prepare",
        "train",
        "predict",
        "evaluate",
        "evaluate-external",
        "reference",
        "review",
        "segment",
    ],
)
def test_removed_workflow_commands_are_rejected(command: str) -> None:
    result = runner.invoke(app, [command])
    assert result.exit_code == 2
    assert "No such command" in result.output


def test_offline_cli_and_saved_results_do_not_import_optional_dependencies() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            dedent("""
                import sys
                from regimex.analysis_result import AnalysisResult, PredictionSequence

                layers = {'regimex.application', 'regimex.infrastructure', 'regimex.storage'}
                assert layers.isdisjoint(sys.modules)
                import regimex.cli
                import regimex.application.service as service

                assert service.AnalysisResult is AnalysisResult
                assert service.PredictionSequence is PredictionSequence
                extras = {'numpy', 'sklearn', 'torch', 'matplotlib', 'plotly', 'psycopg', 'fastapi'}
                assert extras.isdisjoint(sys.modules)
            """),
        ],
        check=True,
    )


@pytest.mark.parametrize("instruments", [1, 2])
def test_generate_writes_a_reproducible_complete_export(tmp_path: Path, instruments: int) -> None:
    pytest.importorskip("numpy")
    args = ["generate", "--seed", "42", "--steps", "32", "--instruments", str(instruments)]
    first = tmp_path / "exports" / "first.json"
    second = tmp_path / "second.json"
    for path in (first, second):
        result = runner.invoke(app, [*args, "--output", str(path)])
        assert result.exit_code == 0, result.output
        assert runner.invoke(app, ["validate", "--input", str(path)]).exit_code == 0
    assert first.read_bytes() == second.read_bytes()
    export = ExportV2.model_validate_json(first.read_bytes())
    assert len(export.instruments) == instruments
    assert export.time_grid.step_count == 32
    assert len(export.observations) == instruments * 32
    assert export.content_sha256 in result.output


def test_generated_run_id_tracks_all_simulation_inputs(tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    ids = set()
    for seed, steps, instruments in ((0, 1, 1), (1, 1, 1), (0, 2, 1), (0, 1, 2)):
        path = tmp_path / f"{seed}-{steps}-{instruments}.json"
        args = ["--seed", str(seed), "--steps", str(steps), "--instruments", str(instruments)]
        result = runner.invoke(app, ["generate", *args, "--output", str(path)])
        assert result.exit_code == 0, result.output
        ids.add(ExportV2.model_validate_json(path.read_bytes()).source.run_id)
    assert len(ids) == 4


def test_native_snapshot_with_an_opaque_run_id_needs_its_matching_seed() -> None:
    pytest.importorskip("numpy")
    from regimex.market_export import sample_snapshot

    snapshot = sample_snapshot(seed=17, steps=64, instruments=1)
    value = snapshot.model_dump(mode="json", exclude={"content_sha256"})
    old_id = str(uuid5(NAMESPACE_URL, f"regimex:single-market:{snapshot.source.configuration_id}"))
    value["source"].update(run_id=old_id, snapshot_id=old_id)
    old = seal_export(ExportPayloadV2.model_validate_json(json.dumps(value)))
    group = market_seed_group(17)
    assert old.source.run_id != snapshot.source.run_id
    assert imported_seed_group(snapshot, None) == imported_seed_group(old, group) == group
    with pytest.raises(ValueError, match="requires its original seed"):
        imported_seed_group(old, None)
    with pytest.raises(ValueError, match="sampled market configuration"):
        imported_seed_group(old, market_seed_group(18))
    with pytest.raises(ValueError, match="declared split group"):
        imported_seed_group(snapshot, market_seed_group(18))


def test_generate_leaves_existing_file_in_place(tmp_path: Path) -> None:
    path = tmp_path / "snapshot.json"
    path.write_bytes(b"already here")
    result = runner.invoke(app, ["generate", "--seed", "42", "--output", str(path)])
    assert result.exit_code == 1 and "already exists" in result.output
    assert path.read_bytes() == b"already here"


def test_current_export_validation_and_checksum_failure(tmp_path: Path) -> None:
    source = Path(__file__).parent / "fixtures" / "experiment-v2.json"
    result = runner.invoke(app, ["validate", "--input", str(source)])
    assert result.exit_code == 0 and "Valid snapshot:" in result.output
    data = json.loads(source.read_text())
    data["source"]["run_id"] = "changed-run"
    tampered = tmp_path / "changed.json"
    tampered.write_text(json.dumps(data))
    result = runner.invoke(app, ["validate", "--input", str(tampered)])
    assert result.exit_code == 1
    assert "SHA-256 mismatch" in result.output


def test_previous_format_is_not_implicitly_imported(tmp_path: Path) -> None:
    source = tmp_path / "previous.json"
    source.write_text(json.dumps({"schema_version": "1.0", "experiment_id": "retired", "seed": 1}))
    result = runner.invoke(app, ["validate", "--input", str(source)])
    assert result.exit_code == 1


def test_schema_export_stays_lightweight_and_excludes_previous_format(tmp_path: Path) -> None:
    output = tmp_path / "schemas"
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from typer.testing import CliRunner; from regimex.cli import app; "
            "result = CliRunner().invoke(app, ['schema', '--output', sys.argv[1]]); "
            "assert result.exit_code == 0, result.output; "
            "assert not {'numpy', 'sklearn', 'torch', 'matplotlib', 'plotly'} & sys.modules.keys()",
            str(output),
        ],
        check=True,
    )
    published = Path(__file__).resolve().parents[1] / "schemas"
    exported_names = {path.name for path in output.iterdir()}
    assert exported_names == {path.name for path in published.iterdir()}
    assert exported_names == {
        "analysis-result.schema.json",
        "annotations.schema.json",
        "experiment-v2.schema.json",
        "architecture.schema.json",
        "model-bundle.schema.json",
        "operation.schema.json",
        "raw-snapshot.schema.json",
        "raw-dataset.schema.json",
        "reference-set.schema.json",
    }
    for path in output.iterdir():
        expected = json.loads((published / path.name).read_bytes())
        assert json.loads(path.read_bytes()) == expected, path.name
    result = json.loads((output / "analysis-result.schema.json").read_text())
    assert "result_version" in result["required"]
    assert result["properties"]["result_version"]["const"] == "2.0"
    assert "statistics_version" not in result["required"]
    assert result["properties"]["statistics_version"]["const"] == "1.0"
    observation = json.loads((output / "experiment-v2.schema.json").read_text())
    assert observation["properties"]["schema_version"]["const"] == "2.1"
    assert "v1_import" not in observation["properties"]


def test_report_renders_current_exports_and_blind_review(tmp_path: Path) -> None:
    pytest.importorskip("plotly")
    source = Path(__file__).parent / "fixtures" / "experiment-v2.json"
    saved = tmp_path / "result.json"
    saved.write_text(
        prediction_for(ExportV2.model_validate_json(source.read_bytes())).model_dump_json()
    )
    for blind in (False, True):
        output = tmp_path / str(blind)
        arguments = ["report", "--input", str(source), "--output", str(output)]
        if blind:
            arguments.append("--blind")
        else:
            arguments.extend(("--result", str(saved)))
        result = runner.invoke(app, arguments)
        assert result.exit_code == 0, result.output
        assert (output / "index.html").is_file()
        assert (output / "report-manifest.json").is_file()
        if not blind:
            (snapshot,) = json.loads((output / "snapshots.json").read_bytes())
            assert snapshot["split_group"] == {
                "namespace": "test-simulator",
                "group_id": "run-1",
                "seed": None,
            }


@pytest.mark.parametrize("old_report", [False, True], ids=["export", "old-report"])
def test_report_saves_native_seed_groups_and_preserves_opaque_runs(
    tmp_path: Path, old_report: bool
) -> None:
    pytest.importorskip("plotly")
    pytest.importorskip("numpy")
    from regimex.controlled_drift import drift_export

    generated = tmp_path / "market.json"
    result = runner.invoke(
        app, ["generate", "--seed", "42", "--steps", "8", "--output", str(generated)]
    )
    assert result.exit_code == 0, result.output
    market = ExportV2.model_validate_json(generated.read_bytes())
    old_id = str(uuid5(NAMESPACE_URL, f"regimex:single-market:{market.source.configuration_id}"))
    old_source = market.source.model_copy(update={"run_id": old_id, "snapshot_id": old_id})
    old = seal_export(market.model_copy(update={"source": old_source}))
    cases = (
        (market, market_seed_group(42)),
        (drift_export(42, 64), drift_seed_group(42)),
        (old, SplitGroup(namespace=old.source.source_id, group_id=old_id)),
    )
    output = tmp_path / "report"
    arguments = ["report", "--output", str(output)]
    for i, (export, expected) in enumerate(cases):
        source, saved = tmp_path / f"source-{i}.json", tmp_path / f"result-{i}.json"
        document: ExportV2 | SourceSnapshot = export
        if old_report:
            group = SplitGroup(namespace=export.source.source_id, group_id=export.source.run_id)
            document = SourceSnapshot(
                source_namespace=export.source.source_id, split_group=group, export=export
            )
            if expected.seed is not None:
                with pytest.raises(ValueError):
                    create_snapshot_member(document, "validation")
        source.write_text(document.model_dump_json())
        saved.write_text(prediction_for(export).model_dump_json())
        arguments.extend(["--input", str(source), "--result", str(saved)])
    result = runner.invoke(app, arguments)
    assert result.exit_code == 0, result.output
    documents = json.loads((output / "snapshots.json").read_bytes())
    for saved_document, (_, group) in zip(documents, cases, strict=True):
        snapshot = SourceSnapshot.model_validate_json(json.dumps(saved_document))
        assert create_snapshot_member(snapshot, "validation").split_group == group


def test_report_rejects_inconsistent_native_identity(tmp_path: Path) -> None:
    pytest.importorskip("plotly")
    pytest.importorskip("numpy")
    from regimex.market_export import sample_snapshot

    export = sample_snapshot(seed=42, steps=8, instruments=1)
    inconsistent_source = export.source.model_copy(update={"configuration_id": "different-recipe"})
    invalid = seal_export(export.model_copy(update={"source": inconsistent_source}))
    wrong_group = SourceSnapshot(
        source_namespace="test", split_group=market_seed_group(43), export=export
    )
    run_group = SplitGroup(namespace=export.source.source_id, group_id=export.source.run_id)
    other_namespace = SourceSnapshot(source_namespace="test", split_group=run_group, export=export)
    source, output = tmp_path / "source.json", tmp_path / "report"
    for document, message in (
        (invalid.model_dump_json(), "sampled market configuration"),
        (wrong_group.model_dump_json(), "declared split group"),
        (other_namespace.model_dump_json(), "declared split group"),
    ):
        source.write_text(document)
        result = runner.invoke(
            app, ["report", "--blind", "--input", str(source), "--output", str(output)]
        )
        assert result.exit_code == 1 and message in result.output
        assert not output.exists()


def test_report_requires_saved_predictions_and_blind_review_rejects_them(tmp_path: Path) -> None:
    source = Path(__file__).parent / "fixtures" / "experiment-v2.json"
    output = tmp_path / "report"
    arguments = ["report", "--input", str(source), "--output", str(output)]
    missing = runner.invoke(app, arguments)
    assert missing.exit_code == 1 and "require --result" in missing.output
    assert not output.exists()
    saved = tmp_path / "result.json"
    saved.write_text(
        prediction_for(ExportV2.model_validate_json(source.read_bytes())).model_dump_json()
    )
    rejected = runner.invoke(app, [*arguments, "--blind", "--result", str(saved)])
    assert rejected.exit_code == 1 and "does not accept model results" in rejected.output
    assert not output.exists()


def test_offline_report_preserves_the_saved_result_digest(tmp_path: Path) -> None:
    pytest.importorskip("plotly")
    source = Path(__file__).parent / "fixtures" / "experiment-v2.json"
    document = prediction_for(ExportV2.model_validate_json(source.read_bytes())).model_dump(
        mode="json"
    )
    for sequence in document["sequences"]:
        sequence["probabilities"] = [[0, 1, 0] for _ in sequence["probabilities"]]
    saved = tmp_path / "result.json"
    saved.write_text(json.dumps(document, indent=2))
    output = tmp_path / "report"
    result = runner.invoke(
        app, ["report", "--input", str(source), "--result", str(saved), "--output", str(output)]
    )
    assert result.exit_code == 0, result.output
    digest = content_hash(document)
    summary = json.loads((output / "summary.json").read_bytes())
    assert summary["results"][0]["result_sha256"] == digest
    assert content_hash(json.loads((output / "results.json").read_bytes())[0]) == digest
    examples = json.loads((output / "examples.json").read_bytes())
    assert examples[0]["prediction"]["result_sha256"] == digest


def test_rendering_saved_results_does_not_import_training_or_image_libraries(
    tmp_path: Path,
) -> None:
    pytest.importorskip("plotly")
    source = Path(__file__).parent / "fixtures" / "experiment-v2.json"
    saved = tmp_path / "result.json"
    saved.write_text(
        prediction_for(ExportV2.model_validate_json(source.read_bytes())).model_dump_json()
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from typer.testing import CliRunner; from regimex.cli import app; "
            "result = CliRunner().invoke(app, ['report', '--input', sys.argv[1], "
            "'--result', sys.argv[2], '--output', sys.argv[3]]); "
            "assert result.exit_code == 0, result.output; "
            "assert not {'torch', 'sklearn', 'matplotlib', 'regimex.segmentation'} "
            "& sys.modules.keys()",
            str(source),
            str(saved),
            str(tmp_path / "report"),
        ],
        check=True,
    )

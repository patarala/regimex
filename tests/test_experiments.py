"""An offline comparison can stop between runs without changing its evidence."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

pytest.importorskip("numpy")
pytest.importorskip("sklearn")

from regimex.application.experiment_data import EXPERIMENT_OWNER, ExperimentData
from regimex.application.experiments import ExperimentSummary, run_experiment
from regimex.application.generation import generated_snapshot_id
from regimex.application.training import CandidateTrainingResult, TrainingRequest, TrainingSession
from regimex.cli import app
from regimex.model_bundles import BundleIntegrityError, ModelBundle
from regimex.storage import content_hash, json_bytes

GENERATION = {
    "seed": 41,
    "experiment_count": 16,
    "step_count": 128,
    "population": "exchange_and_drift",
}
TRIALS = [
    {
        "name": name,
        "architecture_id": "baseline",
        "parameters": {"context_sizes": [size], "regularization": [1.0]},
    }
    for name, size in (("short", 4), ("long", 32))
]
PLAN = {
    "generation": GENERATION,
    "training_runtime": {"threads": 1},
    "inference_runtime": {"threads": 1},
    "runs": TRIALS,
}


def test_resume_verifies_finished_runs_and_does_not_read_test_inputs(tmp_path: Path) -> None:
    plan = tmp_path / "input.json"
    plan.write_bytes(json_bytes(PLAN))
    output = tmp_path / "experiment"
    args = ["experiment", "--input", str(plan), "--output", str(output)]
    fit = TrainingSession.fit
    seen: list[str] = []

    def interrupted(
        session: TrainingSession, request: TrainingRequest, root: Path, *, worker_id: str
    ) -> CandidateTrainingResult:
        seen.append(request.model_version_id)
        if len(seen) == 2:
            root.mkdir()
            (root / "partial").touch()
            raise RuntimeError("Training interrupted")
        return fit(session, request, root, worker_id=worker_id)

    runner = CliRunner()
    with (
        patch("regimex.application.experiments.register_completed_bundle") as register,
        patch.object(TrainingSession, "fit", interrupted),
    ):
        result = runner.invoke(app, args)
        assert result.exit_code == 1 and "Training interrupted" in result.output
        short = output / "runs" / "short"
        assert not (output / "runs" / "long").exists()
        assert not (output / "summary.json").exists()
        saved = (short / "result.json").read_bytes()
        register.assert_called_once_with(short / "bundle", json.loads(saved)["manifest_sha256"])
        register.reset_mock()
        data = ExperimentData.model_validate_json((output / "data.json").read_bytes())
        assert {data.labels.partition, data.validation.partition} == {"train", "validation"}
        assert not (output / "test").exists()
        for member in data.dataset.members:
            if member.partition == "test":
                identity = generated_snapshot_id(EXPERIMENT_OWNER, member.run_id)
                (output / "output" / f"snapshot-{identity}.json").unlink()

        # The first result must remain available, even if a different plan is submitted.
        assert runner.invoke(app, args).exit_code == 1
        plan.write_bytes(json_bytes({**PLAN, "runs": list(reversed(TRIALS))}))
        rejected = runner.invoke(app, [*args, "--resume"])
        assert rejected.exit_code == 1 and "plan differs" in rejected.output
        plan.write_bytes((output / "plan.json").read_bytes())
        resumed = runner.invoke(app, [*args, "--resume"])
        assert resumed.exit_code == 0, resumed.output
        assert seen == [seen[0], seen[1], seen[1]]
        assert register.call_count == 1
        assert (short / "result.json").read_bytes() == saved

    report = ExperimentSummary.model_validate_json((output / "summary.json").read_bytes())
    assert set(report.runs) == {"short", "long"}
    assert report.selected == max(
        ("short", "long"), key=lambda name: report.runs[name].validation_segment_macro_f1
    )
    assert f"Selected: {report.selected}" in resumed.output
    for name, run in report.runs.items():
        bundle = output / "runs" / name / "bundle"
        model = ModelBundle.from_manifest_bytes((bundle / "manifest.json").read_bytes())
        assert run.quality_status == "validation_only"
        assert model.training.mixed_validation is not None
        assert model.training.labels == data.labels.identity()
        assert model.training.validation_references == data.validation.identity()
        assert model.training.seeds == (11,)

    with patch.object(TrainingSession, "fit", side_effect=AssertionError("unexpected restart")):
        assert run_experiment(plan, output, resume=True) == report
        (output / "summary.json").unlink()
        short.rename(output / "missing")
        with pytest.raises(ValueError, match="earlier run"):
            run_experiment(plan, output, resume=True)
        (output / "missing").rename(short)
        inputs = output / "inputs.json"
        original = inputs.read_bytes()
        inputs.write_bytes(b"{}")
        with pytest.raises(ValueError, match="environment or input data"):
            run_experiment(plan, output, resume=True)
        inputs.write_bytes(original)
        _check_completed_evidence(plan, output, short)
        _check_completed_settings(plan, output, short)
        assert run_experiment(plan, output, resume=True) == report
        (short / "result.json").write_bytes((output / "runs" / "long" / "result.json").read_bytes())
        with pytest.raises(BundleIntegrityError, match="manifest differs"):
            run_experiment(plan, output, resume=True)
        (short / "result.json").write_bytes(saved)
        (short / "bundle" / "weights.npz").write_bytes(b"partial")
        with pytest.raises(BundleIntegrityError, match="size differs"):
            run_experiment(plan, output, resume=True)
        (output / "train" / "output" / "annotation-0.json").write_bytes(b"{}")
        with pytest.raises(ValueError, match="DirectionAnnotations"):
            run_experiment(plan, output, resume=True)


def _check_completed_evidence(plan: Path, output: Path, run: Path) -> None:
    # After an interruption there is no summary to detect a mismatched but
    # internally consistent pair of result and bundle files.
    result = run / "result.json"
    manifest = run / "bundle" / "manifest.json"
    original_result, original_manifest = result.read_bytes(), manifest.read_bytes()
    for field in (
        "split_manifest_sha256",
        "validation_dataset_sha256",
        "analysis_profile_sha256",
        "decoder_version",
        "mixed_validation",
        "train_rows",
        "restored_steps",
    ):
        bundle = json.loads(original_manifest)
        saved = json.loads(original_result)
        if field in ("train_rows", "restored_steps"):
            saved["fit_statistics"][field] = 1
        elif field == "mixed_validation":
            del bundle["training"][field]
        elif field in ("decoder_version", "analysis_profile_sha256"):
            bundle[field] = "a" * 64
        else:
            bundle["training"][field] = "a" * 64
        manifest.write_bytes(json_bytes(bundle))
        saved["manifest_sha256"] = content_hash(bundle)
        result.write_bytes(json_bytes(saved))
        with pytest.raises(ValueError, match=r"Completed run|Candidate row counts"):
            run_experiment(plan, output, resume=True)
    result.write_bytes(original_result)
    manifest.write_bytes(original_manifest)


def _check_completed_settings(plan: Path, output: Path, run: Path) -> None:
    # A worker can produce valid checksums for a different configuration.
    # The independent plan must catch this before its score enters the summary.
    config = run / "bundle" / "configuration.json"
    manifest = run / "bundle" / "manifest.json"
    result = run / "result.json"
    originals = {path: path.read_bytes() for path in (config, manifest, result)}
    for section, key, wrong in (
        ("parameters", "context_sizes", [32]),
        ("training_policy", "epochs", 1),
        ("training_runtime", "threads", 2),
        ("analysis", "min_duration", 16),
        ("environment", "python", "other-build"),
    ):
        settings = json.loads(originals[config])
        assert settings[section].get(key) != wrong
        settings[section][key] = wrong
        config.write_bytes(json_bytes(settings))
        bundle = json.loads(originals[manifest])
        member = next(m for m in bundle["members"] if m["role"] == "configuration")
        member.update(size_bytes=config.stat().st_size, sha256=content_hash(settings))
        manifest.write_bytes(json_bytes(bundle))
        saved = json.loads(originals[result])
        saved["manifest_sha256"] = content_hash(bundle)
        result.write_bytes(json_bytes(saved))
        with pytest.raises(ValueError, match="training settings"):
            run_experiment(plan, output, resume=True)
        assert not (output / "summary.json").exists()
    for path, data in originals.items():
        path.write_bytes(data)


@pytest.mark.parametrize(
    ("trial", "problem"),
    [
        ({"name": "short"}, "must be unique"),
        ({"name": "../escape"}, "pattern"),
        ({"architecture_id": "unknown"}, "unknown installed architecture"),
        ({"architecture_id": "persistence"}, "Use 'segment-moe'"),
        ({"parameters": {"context_sizes": [True]}}, "valid integer"),
        ({"policy": {"optimizer": "adamw"}}, "does not support optimizer"),
    ],
)
def test_invalid_last_trial_fails_before_generation(
    tmp_path: Path,
    trial: dict[str, object],
    problem: str,
) -> None:
    plan = tmp_path / "input.json"
    plan.write_bytes(json_bytes({**PLAN, "runs": [TRIALS[0], {**TRIALS[1], **trial}]}))
    output = tmp_path / "experiment"
    with pytest.raises(ValueError, match=problem):
        run_experiment(plan, output, resume=False)
    assert not output.exists()


def test_refuse_duplicate_keys_and_incomplete_mixed_split(tmp_path: Path) -> None:
    plan = tmp_path / "input.json"
    output = tmp_path / "experiment"
    plan.write_bytes(b'{"runs":[],"runs":[]}')
    with pytest.raises(ValueError, match="Duplicate JSON field"):
        run_experiment(plan, output, resume=False)
    plan.write_bytes(json_bytes({**PLAN, "generation": {**GENERATION, "experiment_count": 6}}))
    with pytest.raises(ValueError, match="Mixed validation"):
        run_experiment(plan, output, resume=False)
    assert not output.exists()

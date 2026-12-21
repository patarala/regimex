"""Current observation tools and persistent service operations."""

import asyncio
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

import typer

from regimex import __version__
from regimex.contracts import MAX_STEPS, StrictModel
from regimex.service_cli import app as service_app
from regimex.storage import json_bytes, output_directory, read_file, write_new_file

app = typer.Typer(
    help="Inspect market snapshots, compare models and administer the analysis service.",
    add_completion=False,
    pretty_exceptions_show_locals=False,
)
app.add_typer(service_app, name="service")


def _show_version(value: bool) -> None:
    if value:
        typer.echo(f"regimex {__version__}")
        raise typer.Exit()


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: Annotated[
        bool,
        typer.Option("--version", callback=_show_version, is_eager=True),
    ] = False,
) -> None:
    """Show help when no command is given."""
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())


OutputPath = Annotated[Path, typer.Option("--output")]
InputPath = Annotated[Path, typer.Option("--input", exists=True, dir_okay=False, readable=True)]


def _execute(action: Callable[[], None]) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        action()
    except ModuleNotFoundError as exc:
        if exc.name != "plotly":
            raise
        typer.echo("Install report dependencies with uv sync --locked --extra viz", err=True)
        raise typer.Exit(1) from exc
    except (OSError, ValueError, RuntimeError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc


@app.command("schema")
def schema_command(output: OutputPath) -> None:
    """Write the supported observation and service JSON Schemas."""

    def action() -> None:
        from regimex.analysis_result import AnalysisResult
        from regimex.data_catalog import DatasetManifest, ReferenceSet, SourceSnapshot
        from regimex.directions import DirectionAnnotations
        from regimex.exports import ExportV2
        from regimex.model_bundles import ModelBundle
        from regimex.model_registry import ArchitectureInfo
        from regimex.operations import Operation

        models: tuple[tuple[str, type[StrictModel]], ...] = (
            ("analysis-result", AnalysisResult),
            ("annotations", DirectionAnnotations),
            ("experiment-v2", ExportV2),
            ("architecture", ArchitectureInfo),
            ("model-bundle", ModelBundle),
            ("operation", Operation),
            ("raw-snapshot", SourceSnapshot),
            ("raw-dataset", DatasetManifest),
            ("reference-set", ReferenceSet),
        )
        with output_directory(output) as root:
            for name, model in models:
                (root / f"{name}.schema.json").write_text(
                    json.dumps(model.model_json_schema(), indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )

    _execute(action)


@app.command("validate")
def validate_command(input_path: InputPath) -> None:
    """Validate a current observation export, including its content digest."""

    def action() -> None:
        from regimex.exports import load_export_v2
        from regimex.service_client import display_text

        export = load_export_v2(input_path)
        typer.echo(f"Valid snapshot: {display_text(export.source.snapshot_id)}")

    _execute(action)


@app.command("generate")
def generate_command(
    output: OutputPath,
    seed: Annotated[int, typer.Option(min=0, max=2**32 - 1, help="Market random seed.")],
    steps: Annotated[int, typer.Option(min=1, max=MAX_STEPS)] = 512,
    instruments: Annotated[int, typer.Option(min=1, max=2)] = 1,
) -> None:
    """Simulate one completed market experiment and save its observation export."""

    def action() -> None:
        if output.exists() or output.is_symlink():
            raise ValueError(f"Output already exists: {output}. Choose a new filename.")
        try:
            from regimex.market_export import sample_snapshot
        except ModuleNotFoundError as exc:
            if exc.name != "numpy":
                raise
            raise RuntimeError(
                "Run generation with uv run --locked --extra ml regimex generate."
            ) from None

        export = sample_snapshot(seed=seed, steps=steps, instruments=instruments)
        write_new_file(output, json_bytes(export.model_dump(mode="json")))
        typer.echo(f"Snapshot: {export.source.snapshot_id} ({export.content_sha256})")

    _execute(action)


@app.command("experiment")
def experiment_command(
    input_path: InputPath,
    output: OutputPath,
    resume: Annotated[
        bool, typer.Option("--resume", help="Verify completed runs and fit the remaining models.")
    ] = False,
) -> None:
    """Compare local models on a shared validation split from a JSON plan."""

    def action() -> None:
        try:
            from regimex.application.experiments import run_experiment
        except ModuleNotFoundError as exc:
            if exc.name not in {"numpy", "torch", "scipy", "sklearn"}:
                raise
            raise RuntimeError(
                "Run experiments with uv run --locked --extra ml regimex experiment."
            ) from None

        report = run_experiment(input_path, output, resume=resume)
        for name, result in report.runs.items():
            typer.echo(
                f"{name}: validation interval macro-F1 {result.validation_segment_macro_f1:.6f}"
            )
        typer.echo(f"Selected: {report.selected}")

    _execute(action)


@app.command("analyze")
def analyze_command(
    output: OutputPath,
    output_format: Annotated[
        Literal["html", "json"],
        typer.Option("--format", help="Download the HTML report or JSON predictions."),
    ] = "html",
    input_path: Annotated[
        Path | None, typer.Option("--input", exists=True, dir_okay=False, readable=True)
    ] = None,
    analysis_id: Annotated[UUID | None, typer.Option(help="Resume an existing analysis.")] = None,
    model: Annotated[
        str | None, typer.Option(help="Published model version (default: active).")
    ] = None,
    idempotency_key: Annotated[
        UUID | None, typer.Option(help="Reuse the printed key when retrying a submission.")
    ] = None,
    origin: Annotated[
        str, typer.Option(envvar="REGIMEX_CLI_ORIGIN", help="Regimex service origin.")
    ] = "http://127.0.0.1:8000",
    token_file: Annotated[
        Path,
        typer.Option(
            envvar="REGIMEX_CLI_TOKEN_FILE", help="File containing your user access token."
        ),
    ] = Path("var/credentials/user.token"),
    timeout: Annotated[int, typer.Option(min=1, help="Total wait in seconds.")] = 300,
    ca_file: Annotated[
        Path | None,
        typer.Option(
            envvar="REGIMEX_CLI_CA_FILE",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Trusted CA bundle for the HTTPS service.",
        ),
    ] = None,
) -> None:
    """Analyze an export using a running service and save its report or predictions."""
    from regimex.analysis_client import analyze

    def action() -> None:
        logging.getLogger("httpx2").setLevel(logging.WARNING)
        asyncio.run(
            analyze(
                input_path=input_path,
                analysis_id=analysis_id,
                model_version=model,
                idempotency_key=idempotency_key,
                origin=origin,
                token_file=token_file,
                output=output,
                output_format=output_format,
                timeout=timeout,
                ca_file=ca_file,
                progress=typer.echo,
            )
        )
        label = "Report" if output_format == "html" else "Result"
        typer.echo(f"{label}: {output}")

    _execute(action)


@app.command("submit-training")
def submit_training_command(
    input_path: InputPath,
    origin: Annotated[
        str, typer.Option(envvar="REGIMEX_CLI_ORIGIN", help="Regimex service origin.")
    ] = "http://127.0.0.1:8000",
    token_file: Annotated[
        Path, typer.Option(envvar="REGIMEX_CLI_TOKEN_FILE", help="Administrator token file.")
    ] = Path("var/credentials/admin.token"),
    idempotency_key: Annotated[
        UUID | None, typer.Option(help="Reuse the printed key to retry the same submission.")
    ] = None,
    timeout: Annotated[int, typer.Option(min=1, help="Total submission timeout in seconds.")] = 30,
    ca_file: Annotated[
        Path | None,
        typer.Option(
            envvar="REGIMEX_CLI_CA_FILE",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Trusted CA bundle for the HTTPS service.",
        ),
    ] = None,
) -> None:
    """Submit a JSON training request or group and print its browser link."""
    from regimex.training_client import submit_training

    def action() -> None:
        logging.getLogger("httpx2").setLevel(logging.WARNING)
        asyncio.run(
            submit_training(
                input_path,
                origin=origin,
                token_file=token_file,
                idempotency_key=idempotency_key,
                timeout=timeout,
                ca_file=ca_file,
                progress=typer.echo,
            )
        )

    _execute(action)


@app.command("report")
def report_command(
    inputs: Annotated[
        list[Path], typer.Option("--input", exists=True, dir_okay=False, readable=True)
    ],
    output: OutputPath,
    result_paths: Annotated[
        list[Path] | None,
        typer.Option(
            "--result",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Saved model result JSON; provide one per input snapshot.",
        ),
    ] = None,
    samples: Annotated[int, typer.Option(min=1, max=100)] = 12,
    experiment: Annotated[
        str | None, typer.Option(help="Show a particular snapshot ID or export SHA-256.")
    ] = None,
    blind: Annotated[
        bool, typer.Option(help="Show only observations for independent human review.")
    ] = False,
) -> None:
    """Render current snapshots with saved model predictions, or blind observations.

    Repeat --input and --result for multiple experiments; results match by input hash.
    Blind review accepts one experiment and no results.
    Dataset generation, fitting, evaluation and publication use the administrative API.
    """

    def action() -> None:
        if blind and result_paths:
            raise ValueError("Blind review does not accept model results")
        if not blind and not result_paths:
            raise ValueError("Prediction reports require --result for every input snapshot")
        if not blind and len(result_paths or ()) != len(inputs):
            raise ValueError("Provide one --result for each --input")
        if blind and (len(inputs) != 1 or experiment is not None):
            raise ValueError(
                "Blind review requires exactly one input snapshot and no sample selection"
            )
        from regimex.contracts import MAX_INPUT_BYTES
        from regimex.inspection import parse_report_snapshot
        from regimex.visualization import render_snapshot_report, review_reference

        snapshots = tuple(
            parse_report_snapshot(read_file(path, MAX_INPUT_BYTES)) for path in inputs
        )
        if blind:
            review_reference(snapshots[0].export, output)
        else:
            results = tuple(read_file(path, MAX_INPUT_BYTES) for path in result_paths or ())
            render_snapshot_report(
                snapshots, output, results=results, sample_count=samples, experiment_id=experiment
            )
        typer.echo(f"Report: {output / 'index.html'}")

    _execute(action)

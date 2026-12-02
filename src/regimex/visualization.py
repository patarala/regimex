"""Portable offline reports for current source exports and independent human review."""

import json
import shutil
from collections.abc import Iterable, Mapping
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING

from regimex.application.report import report_trend_pauses
from regimex.data_catalog import DatasetManifest, SourceSnapshot
from regimex.directions import AnalysisConfig, summarize_interval
from regimex.exports import ExportV2
from regimex.inspection import (
    OBSERVABLE_FIELDS,
    REPORT_VERSION,
    Inspection,
    inspect_snapshots,
    result_document,
)
from regimex.report_assets import report_assets
from regimex.report_licenses import license_notices
from regimex.storage import digest, json_bytes, output_directory, write_json

if TYPE_CHECKING:
    from regimex.analysis_result import AnalysisResult

REGIME_COLORS = {
    "growth": "#059669",
    "decline": "#e11d48",
    "sideways": "#64748b",
    "unclassified": "#cbd5e1",
}


def _script_json(value: object) -> str:
    # JSON is embedded in an HTML script element, whose parser recognizes </script>.
    return (
        json.dumps(value, allow_nan=False, ensure_ascii=True, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def _write_direction_assets(target: Path, payload: Mapping[str, object]) -> None:
    with (
        files("plotly").joinpath("package_data", "plotly.min.js").open("rb") as plotly_js,
        (target / "plotly.min.js").open("wb") as output,
    ):
        shutil.copyfileobj(plotly_js, output)
    (target / "LICENSES.md").write_bytes(license_notices(include_plotly=True).encode("utf-8"))
    downloads = (
        (
            ("Raw snapshots", "snapshots.json"),
            ("Model results", "results.json"),
            ("Summary JSON", "summary.json"),
            ("Example data", "examples.json"),
        )
        if payload["kind"] == "prediction"
        else (("Observations", "observations.json"), ("Annotation draft", "annotation-draft.json"))
    )
    links = " ".join(
        f'<a class="download" href="{path}" target="_blank" rel="noopener">{name}</a>'
        for name, path in downloads
    )
    (target / "index.html").write_text(
        report_assets("direction-report.html")
        .replace("__DOWNLOADS__", links)
        .replace("__REPORT_JSON__", _script_json(payload)),
        encoding="utf-8",
    )
    script = report_assets(
        "report-theme.js",
        "plot-colors.js",
        "instrument-timeline.js",
        "trend-pauses.js",
        "direction-report.js",
    )
    (target / "report.js").write_text(script, encoding="utf-8")
    css = report_assets("report-theme.css", "direction-report.css")
    (target / "report.css").write_text(css, encoding="utf-8")


def _write_manifest(target: Path, *, kind: str, source_sha256: str) -> None:
    write_json(
        target / "report-manifest.json",
        {
            "version": "report-manifest/1.0",
            "report_version": REPORT_VERSION,
            "kind": kind,
            "source_sha256": source_sha256,
            "plotly_version": version("plotly"),
            "files": {
                path.name: digest(path) for path in sorted(target.iterdir()) if path.is_file()
            },
        },
    )


def _write_documents(path: Path, documents: Iterable[object]) -> None:
    with path.open("wb") as stream:
        stream.write(b"[")
        for index, document in enumerate(documents):
            if index:
                stream.write(b",")
            stream.write(json_bytes(document).removesuffix(b"\n"))
        stream.write(b"]\n")


def render_snapshot_report(
    snapshots: tuple[SourceSnapshot, ...],
    output: Path,
    *,
    results: tuple[AnalysisResult | bytes, ...],
    dataset: DatasetManifest | None = None,
    sample_count: int = 12,
    experiment_id: str | None = None,
) -> Inspection:
    """Render saved model predictions after validating their original observations."""
    inspection = inspect_snapshots(
        snapshots,
        results=results,
        dataset=dataset,
        sample_count=sample_count,
        experiment_id=experiment_id,
    )
    payload = {
        "kind": "prediction",
        "summary": inspection.summary,
        "samples": [
            {
                **series.payload(),
                "trend_pauses": report_trend_pauses(
                    series.rows, series.direction_intervals, series.analysis_config
                ),
            }
            for series in inspection.samples
        ],
        "colors": REGIME_COLORS,
    }
    with output_directory(output) as target:
        _write_direction_assets(target, payload)
        write_json(target / "summary.json", inspection.summary)
        write_json(target / "examples.json", payload["samples"])
        _write_documents(
            target / "snapshots.json", (item.model_dump(mode="json") for item in snapshots)
        )
        _write_documents(
            target / "results.json",
            (result_document(results[index]) for index in inspection.result_order),
        )
        _write_manifest(
            target,
            kind="snapshot-predictions",
            source_sha256=str(inspection.summary["source_content_sha256"]),
        )
    return inspection


def _reference_samples(export: ExportV2) -> list[dict[str, object]]:
    samples = []
    for instrument in export.instruments:
        rows = tuple(
            row for row in export.observations if row.instrument_id == instrument.instrument_id
        )
        samples.append(
            {
                "experiment_id": export.content_sha256,
                "instrument_id": instrument.instrument_id,
                "base_asset": instrument.base_asset,
                "quote_asset": instrument.quote_asset,
                "initial_price": instrument.initial_price,
                "time_grid": export.time_grid.model_dump(mode="json"),
                "steps": [row.step for row in rows],
                "observations": {
                    field: [getattr(row, field) for row in rows] for field in OBSERVABLE_FIELDS
                },
                "availability": {
                    field: [getattr(row, field) for row in rows]
                    for field in ("price_state", "bid_state", "ask_state")
                },
                "intervals": [],
                "statistics": summarize_interval(rows, 0, len(rows)).model_dump(mode="json"),
            }
        )
    return samples


def review_reference(export: ExportV2, output: Path, config: AnalysisConfig | None = None) -> None:
    """Render original observations without model output, seeds, or automatic labels."""
    export = ExportV2.model_validate_json(export.model_dump_json())
    config = AnalysisConfig.model_validate_json((config or AnalysisConfig()).model_dump_json())
    payload: dict[str, object] = {
        "kind": "reference",
        "samples": _reference_samples(export),
        "experiment_hash": export.content_sha256,
        "analysis_config": config.model_dump(mode="json"),
        "colors": REGIME_COLORS,
    }
    with output_directory(output) as target:
        _write_direction_assets(target, payload)
        write_json(
            target / "observations.json",
            {
                "experiment_id": export.content_sha256,
                **export.model_dump(
                    mode="json", include={"instruments", "time_grid", "observations"}
                ),
            },
        )
        # Deliberately incomplete: a reviewer must supply decisions and interval statistics.
        write_json(
            target / "annotation-draft.json",
            {
                "schema_version": "3.0",
                "experiment_id": export.content_sha256,
                "policy": "human-directions/1.0",
                "policy_config": config.model_dump(mode="json"),
                "reference_kind": "human",
                "reviewer": None,
                "intervals": [],
            },
        )
        _write_manifest(target, kind="reference-review", source_sha256=export.content_sha256)

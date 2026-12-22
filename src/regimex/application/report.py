"""Shared result validation and worker-side self-contained analysis rendering."""

import hashlib
import html
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from operator import attrgetter
from typing import Any

from regimex.analysis_result import AnalysisResult
from regimex.application.report_html import plotly_runtime, render_document
from regimex.canonical_json import json_bytes, json_fragment, object_chunks
from regimex.contracts import MAX_INPUT_BYTES, Observation
from regimex.directions import (
    DIRECTION_POLICY,
    AnalysisConfig,
    DirectionInterval,
    validate_interval_evidence,
)
from regimex.exports import ExportObservation, ExportV2, SnapshotEncoding, SnapshotGrid
from regimex.infrastructure.object_store import ObjectCapacityError, ObjectIntegrityError
from regimex.json_input import decode_json
from regimex.report_assets import report_assets
from regimex.report_contracts import REPORT_RENDERER_VERSION


@dataclass(frozen=True, slots=True)
class RenderedReport:
    html: bytes
    renderer_version: str
    plotly_version: str


def _object_with_array(
    fields: Mapping[str, object], name: str, array: bytes | Iterable[bytes]
) -> Iterator[bytes]:
    members: dict[str, bytes | Iterable[bytes]] = {
        key: json_fragment(value) for key, value in fields.items()
    }
    members[name] = array
    return object_chunks(members)


def _compact_intervals(sequence: dict[str, Any]) -> None:
    # The chart groups intervals by instrument and stores its identifier once.
    for interval in sequence["intervals"]:
        del interval["instrument_id"]


class EncodedAnalysisResult:
    """Share the exact probability arrays between the saved prediction and the HTML chart."""

    def __init__(self, result: AnalysisResult) -> None:
        self.result = result
        self._probabilities = tuple(json_fragment(item.probabilities) for item in result.sequences)

    def _sequences(self, *, for_chart: bool) -> Iterator[bytes]:
        yield b"["
        pairs = zip(self.result.sequences, self._probabilities, strict=True)
        for index, (sequence, probabilities) in enumerate(pairs):
            if index:
                yield b","
            fields = sequence.model_dump(mode="json", exclude={"probabilities"})
            if for_chart:
                _compact_intervals(fields)
            yield from _object_with_array(fields, "probabilities", probabilities)
        yield b"]"

    def sequences_json(self, *, for_chart: bool) -> bytes:
        return b"".join(self._sequences(for_chart=for_chart))

    def as_bytes(self) -> bytes:
        header = self.result.model_dump(mode="json", exclude={"sequences"})
        parts = _object_with_array(header, "sequences", self._sequences(for_chart=False))
        return b"".join((*parts, b"\n"))


def report_trend_pauses(
    rows: Sequence[Observation], intervals: Sequence[DirectionInterval], analysis: AnalysisConfig
) -> list[dict[str, object]]:
    # Report generation can load NumPy. Validating or downloading a saved result cannot require it.
    from regimex.pause_shape_confirmation import confirm_pauses
    from regimex.trend_pauses import scan_trend_pauses

    scan = scan_trend_pauses(rows, intervals, analysis)
    # Compare the flat center with continued movement at one sixth of the outer slope.
    pauses = confirm_pauses(scan, "shape-6")
    return [
        {
            "start": pause.start,
            "stop": pause.stop,
            "direction": pause.direction.value,
            "price_change_percent": pause.price_change_percent,
        }
        for pause in pauses
    ]


def _number(value: float | int | None, *, percent: bool = False, out_of_range: bool = False) -> str:
    if value is None:
        return "out of range" if out_of_range else "unknown"
    if isinstance(value, int) and not percent:
        return str(value)
    return f"{value * 100 if percent else value:.6g}"


def _interval_table(result: AnalysisResult) -> str:
    rows = []
    for instrument, sequence in enumerate(result.sequences):
        for interval in sequence.intervals:
            stats = interval.statistics
            values = (
                sequence.instrument_id,
                f"[{interval.start}, {interval.stop})",
                interval.direction or interval.status,
                _number(
                    stats.price_change_percent,
                    out_of_range=stats.first_price_step != stats.last_price_step,
                ),
                _number(stats.return_std, percent=True),
                _number(stats.trade_count),
                _number(stats.trade_volume, out_of_range=stats.trade_volume_coverage > 0),
                _number(stats.trade_active_fraction, percent=True),
                _number(stats.price_coverage, percent=True),
                _number(stats.trade_count_coverage, percent=True),
                _number(stats.trade_volume_coverage, percent=True),
                str(stats.longest_no_trade_run),
            )
            rows.append(
                f'<tr data-instrument="{instrument}" data-start="{interval.start}" '
                f'data-stop="{interval.stop}">'
                + "".join(f"<td>{html.escape(str(value))}</td>" for value in values)
                + "</tr>"
            )
    return "".join(rows)


def _provenance(export: ExportV2, result: AnalysisResult, result_sha256: str) -> str:
    values = [
        ("Source", f"{export.source.source_id} · {export.source.source_version}"),
        ("Snapshot", export.source.snapshot_id),
        ("Model", result.model.model_version_id),
        ("Analysis", str(result.analysis_id)),
        ("Input SHA-256", export.content_sha256),
        ("Result SHA-256", result_sha256),
    ]
    if export.source.run_id != export.source.snapshot_id:
        values.insert(2, ("Run", export.source.run_id))
    return "".join(
        f"<dt>{html.escape(name)}</dt><dd>{html.escape(value)}</dd>" for name, value in values
    )


def validate_analysis_result(
    export: ExportV2, result: AnalysisResult | bytes, *, result_sha256: str
) -> tuple[ExportV2, AnalysisResult]:
    """Validate a saved prediction against its exact original observations.

    Both report formats use this boundary before displaying any selected example.
    No labels, reference set, generator configuration or model fitting is read.
    """
    # Revalidation prevents a mutated nested dict or model_copy bypass from
    # converting an invalid provenance object into a trusted report.
    export = checked_report_export(export)
    return export, result_for_verified_export(export, result, result_sha256=result_sha256)


def checked_report_export(export: ExportV2) -> ExportV2:
    encoding = SnapshotEncoding()
    checked = ExportV2.checked_copy(export, context=encoding)
    if encoding.sealed_size(checked.content_sha256) > MAX_INPUT_BYTES:
        raise ObjectCapacityError("analysis report inputs exceed their accepted size limits")
    return checked


def result_for_verified_export(
    export: ExportV2, result: AnalysisResult | bytes, *, result_sha256: str
) -> AnalysisResult:
    """Check result bytes, model identity, intervals and statistics against a verified snapshot."""
    verified, _ = _verified_result_document(export, result, result_sha256)
    return verified


def _verified_result_document(
    export: ExportV2, result: AnalysisResult | bytes, result_sha256: str
) -> tuple[AnalysisResult, dict[str, Any] | None]:
    # A committed digest covers the stored numeric spelling, including integer probabilities.
    if isinstance(result, bytes):
        result_bytes = result
    else:
        result = AnalysisResult.checked_copy(result)
        result_bytes = json_bytes(result.model_dump(mode="json"))
    if len(result_bytes) > MAX_INPUT_BYTES:
        raise ObjectCapacityError("analysis report inputs exceed their accepted size limits")
    if hashlib.sha256(result_bytes).hexdigest() != result_sha256:
        raise ObjectIntegrityError("report data, result and provenance identities differ")
    document = None
    if isinstance(result, bytes):
        document = decode_json(result_bytes)
        result = AnalysisResult.model_validate_json(result_bytes)
    verify_result_observations(export, result)
    return result, document


def verify_result_observations(export: ExportV2, result: AnalysisResult) -> None:
    """Verify provenance and interval evidence against the supervisor's input."""
    if (
        export.content_sha256 != result.snapshot_sha256
        or result.source != export.source
        or json_bytes(result.time_grid.model_dump(mode="json"))
        != json_bytes(export.time_grid.model_dump(mode="json"))
        or result.instruments != export.instruments
        or not result.matches_inference_policy()
    ):
        raise ObjectIntegrityError("report data, result and provenance identities differ")
    validate_interval_evidence(
        SnapshotGrid.from_export(export),
        tuple(interval for sequence in result.sequences for interval in sequence.intervals),
        result.analysis,
        statistics_policy=DIRECTION_POLICY if result.statistics_version else None,
    )


def render_analysis_report(
    export: ExportV2, result: AnalysisResult | bytes, *, result_sha256: str
) -> RenderedReport:
    """Render the whole requested snapshot with its verified saved predictions."""
    return render_snapshot_report(
        checked_report_export(export), result, result_sha256=result_sha256
    )


def render_snapshot_report(
    export: ExportV2, result: AnalysisResult | bytes, *, result_sha256: str
) -> RenderedReport:
    """Render a verified input snapshot with its digest-bound prediction."""
    verified, document = _verified_result_document(export, result, result_sha256)
    if document is None:
        return render_computed_report(export, verified, result_sha256=result_sha256)
    # Validation converts integer inputs for float fields. Keep the saved JSON
    # for the download so its canonical digest still matches the provenance.
    sequences = document.pop("sequences")
    for sequence in sequences:
        _compact_intervals(sequence)
    return _render_report(export, verified, result_sha256, document, json_fragment(sequences))


def render_computed_report(
    export: ExportV2, result: AnalysisResult | EncodedAnalysisResult, *, result_sha256: str
) -> RenderedReport:
    """Render the result just computed on this snapshot, or a verified saved result."""
    encoded = result if isinstance(result, EncodedAnalysisResult) else EncodedAnalysisResult(result)
    header = encoded.result.model_dump(mode="json", exclude={"sequences"})
    return _render_report(
        export, encoded.result, result_sha256, header, encoded.sequences_json(for_chart=True)
    )


def _report_payload(
    export: ExportV2,
    result: AnalysisResult,
    result_sha256: str,
    header: Mapping[str, object],
    sequences: bytes,
    plotly_version: str,
) -> bytes:
    # Row order is part of the export digest. Use instrument indexes so long
    # identifiers are not repeated in every observation of a multi-instrument run.
    fields = tuple(name for name in ExportObservation.model_fields if name != "instrument_id")
    observation_values = attrgetter(*fields)
    instrument_indexes = {
        instrument.instrument_id: index for index, instrument in enumerate(export.instruments)
    }
    observations = []
    instrument_rows: list[list[ExportObservation]] = [[] for _ in export.instruments]
    for row in export.observations:
        index = instrument_indexes[row.instrument_id]
        observations.append((index, *observation_values(row)))
        instrument_rows[index].append(row)
    trend_pauses = [
        report_trend_pauses(rows, sequence.intervals, result.analysis)
        for rows, sequence in zip(instrument_rows, result.sequences, strict=True)
    ]
    parts = _object_with_array(
        {
            "export": export.model_dump(mode="json", exclude={"observations"}),
            "result": header,
            "last_bin_fraction": float(export.time_grid.last_bin_fraction),
            "observation_fields": fields,
            "observations": observations,
            "report": {
                "renderer_version": REPORT_RENDERER_VERSION,
                "plotly_version": plotly_version,
                "result_sha256": result_sha256,
                "trend_pauses": trend_pauses,
                "selection": "whole requested completed snapshot",
            },
        },
        "sequences",
        sequences,
    )
    return b"".join((*parts, b"\n"))


def _render_report(
    export: ExportV2,
    result: AnalysisResult,
    result_sha256: str,
    header: Mapping[str, object],
    sequences: bytes,
) -> RenderedReport:
    runtime = plotly_runtime()
    css = report_assets("report-theme.css", "analysis-report.css")
    script = report_assets(
        "report-theme.js",
        "plot-colors.js",
        "instrument-timeline.js",
        "report-time.js",
        "trend-pauses.js",
        "preview-plots.js",
        "analysis-report.js",
    )
    rendered = render_document(
        "analysis-report.html",
        payload=_report_payload(export, result, result_sha256, header, sequences, runtime.version),
        script=script,
        css=css,
        sections={
            "@@TITLE@@": html.escape(str(result.analysis_id)),
            "@@INTERVALS@@": _interval_table(result),
            "@@PROVENANCE@@": _provenance(export, result, result_sha256),
        },
        plotly=runtime,
    )
    return RenderedReport(rendered, REPORT_RENDERER_VERSION, runtime.version)

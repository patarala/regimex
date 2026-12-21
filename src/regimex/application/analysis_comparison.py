"""Offline comparison of two committed predictions on one original snapshot."""

import html
from dataclasses import dataclass
from typing import TYPE_CHECKING

from regimex.application.report import (
    checked_report_export,
    result_for_verified_export,
)
from regimex.application.report_html import render_document
from regimex.directions import DirectionInterval
from regimex.exports import ExportObservation, ExportV2
from regimex.infrastructure.object_store import ObjectIntegrityError
from regimex.model_registry import canonical_architecture_id
from regimex.report_assets import report_assets
from regimex.storage import json_bytes

if TYPE_CHECKING:
    from regimex.analysis_result import AnalysisResult

COMPARISON_RENDERER_VERSION = "analysis-comparison/1.12"


@dataclass(frozen=True, slots=True)
class RenderedComparison:
    html: bytes
    renderer_version: str


def _state(interval: DirectionInterval) -> str:
    return interval.direction.value if interval.direction is not None else interval.status


def _differences(
    first: tuple[DirectionInterval, ...], second: tuple[DirectionInterval, ...]
) -> list[dict[str, object]]:
    """Intersect complete interval partitions without treating gaps as directions."""
    differences: list[dict[str, object]] = []
    left = right = 0
    while left < len(first) and right < len(second):
        a, b = first[left], second[right]
        stop = min(a.stop, b.stop)
        if a.direction != b.direction or a.status != b.status:
            start = max(a.start, b.start)
            state_a, state_b = _state(a), _state(b)
            kind = (
                "direction"
                if a.direction is not None and b.direction is not None
                else "availability"
            )
            if (
                differences
                and differences[-1]["stop"] == start
                and differences[-1]["first"] == state_a
                and differences[-1]["second"] == state_b
            ):
                differences[-1]["stop"] = stop
            else:
                differences.append(
                    {
                        "start": start,
                        "stop": stop,
                        "first": state_a,
                        "second": state_b,
                        "kind": kind,
                    }
                )
        if a.stop == stop:
            left += 1
        if b.stop == stop:
            right += 1
    return differences


def _metadata(result: AnalysisResult, result_sha256: str) -> dict[str, object]:
    return {
        "analysis_id": str(result.analysis_id),
        "model": result.model.model_dump(mode="json"),
        "architecture_id": canonical_architecture_id(result.architecture_id),
        "implementation_version": result.implementation_version,
        "decoder_version": result.decoder_version,
        "analysis_profile_id": result.analysis_profile_id,
        "analysis": result.analysis.model_dump(mode="json"),
        "result_sha256": result_sha256,
    }


def render_analysis_comparison(
    export: ExportV2,
    first: AnalysisResult | bytes,
    second: AnalysisResult | bytes,
    *,
    first_sha256: str,
    second_sha256: str,
) -> RenderedComparison:
    """Compare saved predictions without fitting or loading a model backend.

    The application authorizes both analysis resources before calling this pure
    rendering boundary. SVG rendering needs no scientific or plotting packages.
    """
    return render_snapshot_comparison(
        checked_report_export(export),
        first,
        second,
        first_sha256=first_sha256,
        second_sha256=second_sha256,
    )


def render_snapshot_comparison(
    export: ExportV2,
    first: AnalysisResult | bytes,
    second: AnalysisResult | bytes,
    *,
    first_sha256: str,
    second_sha256: str,
) -> RenderedComparison:
    """Compare two digest-bound results against a freshly verified stored snapshot."""
    first = result_for_verified_export(export, first, result_sha256=first_sha256)
    second = result_for_verified_export(export, second, result_sha256=second_sha256)
    if first.snapshot_id != second.snapshot_id:
        raise ObjectIntegrityError("comparison analyses must belong to the same saved snapshot")
    if first.analysis_id == second.analysis_id:
        raise ValueError("choose two different analyses to compare")

    series: list[dict[str, object]] = []
    observations_by_instrument: dict[str, list[ExportObservation]] = {
        instrument.instrument_id: [] for instrument in export.instruments
    }
    for row in export.observations:
        observations_by_instrument[row.instrument_id].append(row)
    for instrument, a, b in zip(export.instruments, first.sequences, second.sequences, strict=True):
        observations = observations_by_instrument[instrument.instrument_id]
        series.append(
            {
                "instrument": instrument.model_dump(mode="json"),
                "prices": [row.last_price for row in observations],
                "price_states": [row.price_state for row in observations],
                "intervals": [
                    [
                        {"start": item.start, "stop": item.stop, "state": _state(item)}
                        for item in sequence.intervals
                    ]
                    for sequence in (a, b)
                ],
                "differences": _differences(a.intervals, b.intervals),
            }
        )
    grid = export.time_grid
    payload = json_bytes(
        {
            "renderer_version": COMPARISON_RENDERER_VERSION,
            "source": export.source.model_dump(mode="json"),
            "snapshot_id": str(first.snapshot_id),
            "snapshot_sha256": export.content_sha256,
            "time_grid": grid.model_dump(mode="json"),
            "last_bin_fraction": float(grid.last_bin_fraction),
            "analyses": [_metadata(first, first_sha256), _metadata(second, second_sha256)],
            "series": series,
        }
    )
    css = report_assets("report-theme.css", "analysis-comparison.css")
    script = report_assets("report-theme.js", "report-time.js", "analysis-comparison.js")
    document = render_document(
        "analysis-comparison.html",
        payload=payload,
        script=script,
        css=css,
        sections={
            "@@RUN@@": html.escape(export.source.run_id),
            "@@FIRST@@": html.escape(first.model.model_version_id),
            "@@SECOND@@": html.escape(second.model.model_version_id),
        },
    )
    return RenderedComparison(document, COMPARISON_RENDERER_VERSION)

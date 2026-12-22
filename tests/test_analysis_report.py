"""Offline full-grid observations, escaped provenance and strict saved identities."""

import hashlib
import json
import re
from importlib.metadata import distribution
from pathlib import Path
from uuid import uuid4

import pytest
from support.experiments import with_boolean_step
from support.report_fixtures import prediction_for

pytest.importorskip("plotly")

from regimex.application.report import EncodedAnalysisResult, render_analysis_report
from regimex.application.service import AnalysisResult, PredictionSequence
from regimex.directions import (
    AnalysisConfig,
    Direction,
    DirectionInterval,
    observation_blocks,
    summarize_interval,
)
from regimex.exports import ExportPayloadV2, ExportV2, seal_export
from regimex.infrastructure.computed_result import ComputedResultDocument
from regimex.infrastructure.object_store import ObjectIntegrityError
from regimex.model_registry import InferenceRuntime
from regimex.operations import ResolvedModel
from regimex.report_contracts import MAX_REPORT_BYTES
from regimex.storage import json_bytes


def report_inputs(
    *, steps: int = 32, long_ids: bool = False, missing: bool = False, interleaved: bool = False
) -> tuple[ExportV2, AnalysisResult]:
    value = json.loads((Path(__file__).parent / "fixtures" / "experiment-v2.json").read_text())
    value.pop("content_sha256")
    value["time_grid"].update(step_count=steps, completed_horizon=100.0 + steps * 0.5)
    value["source"]["run_id"] = "</script><script>window.untrusted=true</script>"
    first = value["instruments"][0]
    first["instrument_id"] = "🚀" * 128 if long_ids else "A/Q"
    second = dict(first, instrument_id="🌙" * 128 if long_ids else "B/Q", base_asset="B")
    value["instruments"] = [first, second]
    template = value["observations"][0]
    value["observations"] = [
        dict(
            template,
            instrument_id=instrument["instrument_id"],
            step=step,
            last_price=100.0,
            price_state="observed",
            trade_count=1,
            trade_volume=1.0,
        )
        for instrument in value["instruments"]
        for step in range(steps)
    ]
    if missing:
        value["capabilities"]["historical_quotes"].update(
            mode="retained_snapshots",
            coverage="partial",
            provenance=(
                "Artificial report fixture with unknown, observed-empty and observed quote sides."
            ),
        )
        for row in value["observations"]:
            if row["step"] == 8:
                row.update(bid_state="empty", ask_state="empty")
            elif row["step"] == 9:
                row.update(
                    best_bid=99.0, best_ask=101.0, bid_state="observed", ask_state="observed"
                )
            if row["step"] in (5, 6):
                row.update(price_state="carried", trade_count=0, trade_volume=-0.0)
            elif row["step"] in (20, 21):
                row.update(
                    last_price=None, price_state="unknown", trade_count=None, trade_volume=None
                )
    if interleaved:
        value["observations"].sort(key=lambda row: row["step"])
    export = seal_export(ExportPayloadV2.model_validate_json(json.dumps(value)))
    runtime = InferenceRuntime()
    policy_sha = hashlib.sha256(json_bytes(runtime.model_dump(mode="json"))).hexdigest()
    sequences = []
    for instrument in export.instruments:
        rows = tuple(
            row for row in export.observations if row.instrument_id == instrument.instrument_id
        )
        config = AnalysisConfig(min_duration=2, minimum_observations=2)
        blocks = (
            observation_blocks(rows, config)
            if missing
            else tuple((step, step + 2, "observed") for step in range(0, steps, 2))
        )
        # Adjacent labels differ so the largest report still has valid minimum-duration
        # intervals, rather than fragments that the interval contract must merge.
        intervals = tuple(
            DirectionInterval(
                instrument_id=instrument.instrument_id,
                start=start,
                stop=stop,
                direction=(Direction.SIDEWAYS, Direction.GROWTH)[index % 2]
                if status == "observed"
                else None,
                status=status,
                statistics=summarize_interval(rows, start, stop),
            )
            for index, (start, stop, status) in enumerate(blocks)
        )
        sequences.append(
            PredictionSequence(
                instrument_id=instrument.instrument_id,
                probabilities=tuple(
                    (0.01, 0.98, 0.01)
                    if interval.direction == Direction.GROWTH
                    else (0.98, 0.01, 0.01)
                    for interval in intervals
                    for _ in range(interval.start, interval.stop)
                ),
                intervals=intervals,
            )
        )
    result = AnalysisResult(
        result_version="2.0",
        statistics_version="1.0",
        analysis_id=uuid4(),
        snapshot_id=uuid4(),
        snapshot_sha256=export.content_sha256,
        source=export.source,
        model=ResolvedModel(
            model_version_id="report-fixture",
            bundle_sha256="a" * 64,
            inference_policy_sha256=policy_sha,
        ),
        architecture_id="report-fixture",
        implementation_version="1.0",
        decoder_version="duration-viterbi/1.0",
        analysis_profile_id="report-fixture",
        analysis=AnalysisConfig(min_duration=2, minimum_observations=2),
        inference_runtime=runtime,
        class_names=("sideways", "growth", "decline"),
        time_grid=export.time_grid,
        instruments=export.instruments,
        sequences=tuple(sequences),
    )
    return export, result


def digest(result: AnalysisResult) -> str:
    return hashlib.sha256(json_bytes(result.model_dump(mode="json"))).hexdigest()


@pytest.mark.parametrize("source", ["observations", "intervals"])
def test_typed_reports_reject_boolean_indices_even_when_digests_match(source: str) -> None:
    export, result = report_inputs()
    checksum = digest(result)
    if source == "observations":
        export = with_boolean_step(export)
    else:
        first, *others = result.sequences
        interval, *more = first.intervals
        span = interval.model_copy(update={"start": False})
        sequence = first.model_copy(update={"intervals": (span, *more)})
        result = result.model_copy(update={"sequences": (sequence, *others)})
    with pytest.raises(ValueError, match=source):
        render_analysis_report(export, result, result_sha256=checksum)


def test_shared_probabilities_preserve_canonical_result_and_chart_bytes() -> None:
    _, result = report_inputs(steps=2, long_ids=True, interleaved=True)
    first, second = result.sequences
    numeric_edges = ((-0.0, 1e-100, 1.0), (1e-7, 0.9999999, 0.0))
    result = result.model_copy(
        update={"sequences": (first.model_copy(update={"probabilities": numeric_edges}), second)}
    )
    document = result.model_dump(mode="json")
    encoded = EncodedAnalysisResult(result)
    assert encoded.as_bytes() == json_bytes(document)
    chart = document["sequences"]
    for sequence in chart:
        for interval in sequence["intervals"]:
            del interval["instrument_id"]
    assert encoded.sequences_json(for_chart=True) + b"\n" == json_bytes(chart)


def test_only_canonical_worker_bytes_are_admitted_for_publication() -> None:
    _, result = report_inputs()
    raw = json_bytes(result.model_dump(mode="json"))
    document = ComputedResultDocument(raw)
    assert document.payload == raw and document.result == result
    document.result.__dict__["analysis_id"] = uuid4()
    assert json.loads(document.resource_identity)["analysis_id"] == str(result.analysis_id)
    with pytest.raises(ValueError, match="result_version"):
        ComputedResultDocument(raw.replace(b'"result_version":"2.0",', b""))
    old = raw.replace(b'"statistics_version":"1.0",', b"")
    restored = AnalysisResult.model_validate_json(old)
    assert json_bytes(restored.model_dump(mode="json")) == old
    assert AnalysisResult.model_validate(restored) == restored
    with pytest.raises(ValueError, match="statistics_version"):
        ComputedResultDocument(old)
    for unsupported in (b"null", b'"2.0"'):
        with pytest.raises(ValueError, match="statistics_version"):
            AnalysisResult.model_validate_json(
                raw.replace(b'"statistics_version":"1.0"', b'"statistics_version":' + unsupported)
            )
    for invalid in (b'{"result_version":"2.0",' + raw[1:], raw.rstrip()):
        assert invalid != raw
        with pytest.raises(ValueError, match="canonical representation"):
            ComputedResultDocument(invalid)


@pytest.mark.parametrize("damage", ["missing_version", "decoder", "profile"])
def test_offline_results_must_bind_the_decoder_and_explicit_format(damage: str) -> None:
    from regimex.application.report import result_for_verified_export

    export, result = report_inputs()
    document = result.model_dump(mode="json")
    if damage == "missing_version":
        del document["result_version"]
    elif damage == "decoder":
        document["decoder_version"] = AnalysisConfig(version="2.3").decoder_version
    else:
        document["analysis"]["version"] = "2.3"
    payload = json_bytes(document)
    with pytest.raises(ValueError, match=r"result_version|decoder"):
        result_for_verified_export(
            export, payload, result_sha256=hashlib.sha256(payload).hexdigest()
        )


def pause_report_inputs() -> tuple[ExportV2, AnalysisResult]:
    """Two interleaved rising instruments. Only the first one has a plateau."""
    export, _ = report_inputs(steps=192, interleaved=True)
    payload = export.model_dump(mode="json", exclude={"content_sha256"})
    for row in payload["observations"]:
        step = row["step"]
        if row["instrument_id"] == "A/Q":
            step -= max(0, min(step - 80, 32))
        row["last_price"] = round(100 + step * 0.1, 2)
    export = seal_export(ExportPayloadV2.model_validate_json(json.dumps(payload)))
    return export, prediction_for(export, analysis=AnalysisConfig())


def embedded_data(report: bytes) -> dict[str, object]:
    match = re.search(
        rb'<script id="analysis-data" type="application/json">(.*?)</script>', report, re.S
    )
    assert match is not None
    return json.loads(match[1])  # type: ignore[no-any-return]


@pytest.mark.parametrize(
    "analysis,status",
    [
        (AnalysisConfig(version="2.0"), "observed"),
        (AnalysisConfig(), "no_trades"),
        (AnalysisConfig(version="2.3"), "no_trades"),
    ],
)
def test_saved_results_render_using_their_recorded_availability_profile(
    analysis: AnalysisConfig, status: str
) -> None:
    np = pytest.importorskip("numpy")
    from regimex import segmentation

    export, result = report_inputs()
    payload = export.model_dump(mode="json", exclude={"content_sha256"})
    for row in payload["observations"]:
        row.update(trade_count=None, trade_volume=0.0, price_state="carried")
    export = seal_export(ExportPayloadV2.model_validate_json(json.dumps(payload)))
    probabilities = np.tile([0.0, 1.0, 0.0], (32, 1))
    sequences = tuple(
        PredictionSequence(
            instrument_id=instrument.instrument_id,
            probabilities=tuple((0.0, 1.0, 0.0) for _ in range(32)),
            intervals=segmentation.decode(
                probabilities,
                tuple(
                    row
                    for row in export.observations
                    if row.instrument_id == instrument.instrument_id
                ),
                analysis,
            ),
        )
        for instrument in export.instruments
    )
    result = result.model_copy(
        update={
            "snapshot_sha256": export.content_sha256,
            "analysis": analysis,
            "analysis_profile_id": f"direction-32/{analysis.version}",
            "decoder_version": analysis.decoder_version,
            "sequences": sequences,
        }
    )
    saved = result.model_dump_json()
    restored = AnalysisResult.model_validate_json(saved)
    assert restored.model_dump_json() == saved
    rendered = render_analysis_report(export, restored, result_sha256=digest(restored))
    report_result = embedded_data(rendered.html)["result"]
    assert isinstance(report_result, dict)
    assert report_result["analysis"] == analysis.model_dump(mode="json")
    for sequence in restored.sequences:
        assert sequence.intervals[0].status == status
        assert sequence.intervals[0].statistics.trade_count is None


def test_container_report_keeps_its_script_version_and_exact_license(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from regimex import plotly_assets

    runtime = plotly_assets.PlotRuntime(
        b"/* compact runtime */", "plotly.js-basic/4.2.0", "Plotly Basic license fixture"
    )
    monkeypatch.setattr(plotly_assets, "plot_runtime", lambda: runtime)
    export, result = report_inputs()
    report = render_analysis_report(export, result, result_sha256=digest(result))
    assert report.plotly_version == runtime.version
    assert b'"plotly_version":"plotly.js-basic/4.2.0"' in report.html
    assert b'<script id="plotly-runtime">/* compact runtime */</script>' in report.html
    assert runtime.integrity.encode("ascii") in report.html
    assert b"Plotly Basic license fixture" in report.html


def test_report_is_offline_escaped_and_preserves_original_zero_and_missing_values() -> None:
    export, result = report_inputs(missing=True, interleaved=True)
    rendered = render_analysis_report(export, result, result_sha256=digest(result))
    document = rendered.html.decode()
    assert len(rendered.html) <= MAX_REPORT_BYTES
    assert rendered.renderer_version == "analysis-html/3.15"
    assert '<footer class="provenance"' in document
    assert "Reading the plots" not in document and '<pre id="provenance"' not in document
    assert "whole requested completed snapshot" in document
    assert "window.untrusted=true</script>" not in document
    assert "default-src &#x27;none&#x27;" in document and "connect-src &#x27;none&#x27;" in document
    assert not re.search(r'<(?:script|link)[^>]+(?:src|href)=["\']https?://', document)
    notices = re.search(r"<!-- Software licenses\n(.*?)\n  -->", document, re.S)
    assert notices is not None
    for package, filename in (("regimex", "licenses/LICENSE"), ("plotly", "licenses/LICENSE.txt")):
        license_text = distribution(package).read_text(filename)
        assert license_text and license_text in notices[1]
    plotly_js = Path(str(distribution("plotly").locate_file("plotly/package_data/plotly.min.js")))
    assert b'<script id="plotly-runtime">' + plotly_js.read_bytes() + b"</script>" in rendered.html
    payload = embedded_data(rendered.html)
    sequences = payload["sequences"]
    assert isinstance(sequences, list)
    assert all("events" not in sequence for sequence in sequences)
    fields = payload["observation_fields"]
    rows = payload["observations"]
    snapshot = payload["export"]
    assert isinstance(fields, list) and isinstance(rows, list) and isinstance(snapshot, dict)
    snapshot["observations"] = [
        dict(
            zip(fields, values, strict=True),
            instrument_id=snapshot["instruments"][i]["instrument_id"],
        )
        for i, *values in rows
    ]
    assert ExportV2.model_validate_json(json.dumps(snapshot)) == export
    provenance = payload["report"]
    assert isinstance(provenance, dict)
    assert provenance["result_sha256"] == digest(result)


def test_maximum_grid_with_long_unicode_identities_fits_without_browser_decompression() -> None:
    export, result = report_inputs(steps=4096, long_ids=True)
    rendered = render_analysis_report(export, result, result_sha256=digest(result))
    assert len(json_bytes(export.model_dump(mode="json"))) <= MAX_REPORT_BYTES
    assert len(rendered.html) <= MAX_REPORT_BYTES
    payload = embedded_data(rendered.html)
    rows = payload["observations"]
    assert isinstance(rows, list) and len(rows) == len(export.observations)
    assert (
        "DecompressionStream"
        not in (Path(__file__).parents[1] / "src/regimex/templates/analysis-report.js").read_text()
    )


def test_pause_overlay_matches_cli_and_keeps_the_saved_result(tmp_path: Path) -> None:
    from regimex.data_catalog import SourceSnapshot, SplitGroup
    from regimex.visualization import render_snapshot_report

    export, result = pause_report_inputs()
    original = result.model_dump(mode="json")
    saved = embedded_data(render_analysis_report(export, result, result_sha256=digest(result)).html)
    report = saved["report"]
    assert isinstance(report, dict) and report["result_sha256"] == digest(result)
    first, second = report["trend_pauses"]
    assert not second
    (pause,) = first
    assert pause["direction"] == "growth" and pause["price_change_percent"] == 0
    assert abs(pause["start"] - 80) <= 1 and abs(pause["stop"] - 112) <= 1
    assert all(len(sequence.intervals) == 1 for sequence in result.sequences)

    source = SourceSnapshot(
        source_namespace="report",
        split_group=SplitGroup(namespace="report", group_id="one"),
        export=export,
    )
    folder = tmp_path / "cli"
    render_snapshot_report((source,), folder, results=(result,))
    samples = json.loads((folder / "examples.json").read_bytes())
    assert [sample["trend_pauses"] for sample in samples] == [first, second]
    assert json.loads((folder / "results.json").read_bytes()) == [original]


def test_overlay_rejects_a_continuing_slope_with_a_flat_looking_center() -> None:
    np = pytest.importorskip("numpy")
    from test_segmentation import experiment

    from regimex.application.report import report_trend_pauses
    from regimex.segmentation import _interval
    from regimex.trend_pauses import scan_trend_pauses

    steps = np.arange(256)
    # Price keeps rising at 8.5% of the outer slope for steps [96, 128).
    progress = steps - (1 - 0.085) * np.clip(steps - 96, 0, 31)
    rows = experiment((100 * np.exp(0.00018 * progress)).tolist()).observations
    intervals = (_interval(rows, 0, len(rows), Direction.GROWTH, "observed"),)
    profile = AnalysisConfig()
    previous = scan_trend_pauses(rows, intervals, profile).select(absolute_multiplier=0.5)
    assert [(pause.start, pause.stop) for pause in previous] == [(96, 128)]
    assert report_trend_pauses(rows, intervals, profile) == []


@pytest.mark.parametrize("change", ["digest", "snapshot", "runtime", "statistics"])
def test_report_rejects_mismatched_saved_provenance_or_observed_statistics(change: str) -> None:
    export, result = report_inputs()
    value = result.model_dump(mode="json")
    if change == "snapshot":
        value["snapshot_sha256"] = "f" * 64
    elif change == "runtime":
        value["inference_runtime"]["threads"] = 3
    elif change == "statistics":
        value["sequences"][0]["intervals"][0]["statistics"]["trade_count"] = 200
    result = AnalysisResult.model_validate_json(json.dumps(value))
    with pytest.raises((ObjectIntegrityError, ValueError)):
        render_analysis_report(
            export, result, result_sha256="f" * 64 if change == "digest" else digest(result)
        )

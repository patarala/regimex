"""Exercise the saved HTML controls when Playwright and Chromium are installed."""

import json
import math
import os
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from support.browser import browser as browser
from support.report_fixtures import prediction_for
from test_analysis_comparison import _export, _render, _with_intervals

from regimex.directions import Direction
from regimex.exports import ExportPayloadV2, ExportV2, seal_export


def click_visible_lane(page: Any, selector: str, lane: int) -> None:
    """Click a real bar at the center of the visible x range."""
    plot = page.locator(selector)
    position = plot.evaluate(
        """(node, lane) => {
      const trace = node.data.find(item =>
        item.meta === "instrument-lane" && item.y.includes(lane));
      const layout = node._fullLayout;
      const x = layout.xaxis;
      const y = layout["yaxis" + (trace.yaxis || "y").slice(1)];
      return {x: x._offset + x._length / 2, y: y._offset + y.l2p(lane)};
    }""",
        lane,
    )
    plot.click(position=position)


def test_two_sandboxed_previews_share_one_plotting_runtime(
    browser: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    from fastapi import FastAPI, Request, Response
    from fastapi.responses import HTMLResponse
    from support.tcp_server import tcp_server
    from test_analysis_report import digest, report_inputs

    from regimex import plotly_assets
    from regimex.api import _html_report
    from regimex.application.report import render_analysis_report
    from regimex.web import install_web_routes
    from regimex.web.report_runtime import preview_html

    if bundle := os.getenv("REGIMEX_TEST_WEB_BUNDLE"):
        basic = plotly_assets.basic_runtime(Path(bundle) / "vendor/basic")
        monkeypatch.setattr(plotly_assets, "plot_runtime", lambda: basic)
    export, result = report_inputs()
    saved = render_analysis_report(export, result, result_sha256=digest(result)).html
    preview = preview_html(saved)
    runtime = plotly_assets.plot_runtime()
    assert runtime is not None and len(saved) - len(preview) > 0.99 * len(runtime.script)
    app = FastAPI()
    install_web_routes(app)
    transfers: list[tuple[str, str | None, str | None]] = []

    @app.middleware("http")
    async def count_assets(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if request.url.path.startswith("/assets/plotly/"):
            transfers.append(
                (
                    request.url.path,
                    request.headers.get("cookie"),
                    request.headers.get("sec-fetch-dest"),
                )
            )
        return await call_next(request)

    @app.get("/preview/{analysis}")
    def serve_preview() -> Response:
        return _html_report(preview)

    @app.get("/history")
    def history() -> HTMLResponse:
        return HTMLResponse(
            '<script type="module" src="/assets/plotly-cache.js"></script>'
            '<iframe id="report-preview" sandbox="allow-scripts allow-downloads"></iframe>'
        )

    with tcp_server(lambda origin: app) as server:
        page = browser.new_page()
        try:
            page.context.add_cookies(
                [{"name": "session", "value": "private", "url": server.origin}]
            )
            page.goto(server.origin + "/history")
            for report in ("first", "second"):
                url = server.origin + "/preview/" + report
                with page.expect_event(
                    "framenavigated", predicate=lambda frame, expected=url: frame.url == expected
                ):
                    page.locator("iframe").evaluate("(frame, url) => frame.src = url", url)
                frame = page.frame(url=url)
                assert frame is not None
                frame.locator("#probability .main-svg").first.wait_for()
                frame.get_by_role("button", name="Inspect B/Q steps [2, 4)", exact=True).click()
                frame.wait_for_function(
                    """() => {
                        const node = document.getElementById("price");
                        return node.layout.xaxis.range[0] === 101
                            && node.layout.xaxis.range[1] === 102
                            && node.layout.yaxis.title.text.endsWith(' / B');
                    }"""
                )
                assert frame.evaluate("window.origin") == "null"
                frame.evaluate(
                    """() => new Promise(resolve => {
                      window.addEventListener('message', () => resolve(), {once: true});
                      window.postMessage({type: 'regimex-theme', theme: 'dark'}, '*');
                    })"""
                )
                assert frame.locator("html").get_attribute("data-theme") is None
                page.locator("iframe").evaluate(
                    """iframe => iframe.contentWindow.postMessage(
                      {type: 'regimex-theme', theme: 'dark'}, '*'
                    )"""
                )
                frame.wait_for_function(
                    """() => document.documentElement.dataset.theme === 'dark' &&
                        document.getElementById('price').layout.paper_bgcolor === '#1a1a1c'"""
                )
                assert frame.locator("#price").evaluate("plot => plot.layout.xaxis.range") == [
                    101,
                    102,
                ]
            assert transfers == [(f"/assets/plotly/{runtime.digest}.js", None, "empty")]
        finally:
            page.close()


@pytest.mark.parametrize("host", ["direct", "older-workspace", "damaged-cache"])
def test_preview_can_load_verified_plots_without_a_working_parent_cache(
    browser: Any, host: str
) -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    from fastapi import FastAPI, Response
    from fastapi.responses import HTMLResponse
    from support.tcp_server import tcp_server
    from test_analysis_report import digest, report_inputs

    from regimex.api import _html_report
    from regimex.application.report import render_analysis_report
    from regimex.web import install_web_routes
    from regimex.web.report_runtime import preview_html

    export, result = report_inputs()
    report = render_analysis_report(export, result, result_sha256=digest(result))
    app = FastAPI()
    install_web_routes(app)

    @app.get("/preview")
    def serve() -> Response:
        return _html_report(preview_html(report.html))

    @app.get("/container")
    def container() -> HTMLResponse:
        script = ""
        if host == "damaged-cache":
            script = """<script>
              window.addEventListener("message", event => {
                if (event.data?.type !== "regimex-plotly") return;
                document.body.dataset.answered = "true";
                event.ports[0].postMessage(new Blob(
                  ["window.unverified = true"], {type: "text/javascript"}
                ));
              });
            </script>"""
        return HTMLResponse(script + '<iframe src="/preview" sandbox="allow-scripts"></iframe>')

    with tcp_server(lambda _: app) as server:
        page = browser.new_page()
        try:
            page.goto(server.origin + ("/preview" if host == "direct" else "/container"))
            frame = page.frame(url=server.origin + "/preview")
            assert frame is not None
            frame.locator("#price .main-svg").first.wait_for()
            if host == "damaged-cache":
                assert page.locator("body").get_attribute("data-answered") == "true"
            assert frame.evaluate("window.unverified") is None
            assert frame.evaluate("window.origin") == "null"
        finally:
            page.close()


def test_model_comparison_tables_follow_system_theme_offline(browser: Any, tmp_path: Path) -> None:
    from support.evaluation import evaluation

    from regimex.comparison import render_model_comparison

    target = tmp_path / "models"
    first, second = evaluation("baseline"), evaluation("tcn")
    first["model_version_id"] = "baseline" + "x" * 100
    second.pop("strict_segment_metrics")
    identifier = "exchange-run-with-shared-prefix-2026-26"
    for record in (first, second):
        details: Any = record["experiment_statistics"]
        details[0]["experiment_id"] = identifier
        record["reference_policy"] = "policy" + "x" * 100
    render_model_comparison((first, second), target)
    page = browser.new_page(
        offline=True, color_scheme="dark", viewport={"width": 390, "height": 800}
    )
    try:
        page.goto((target / "index.html").as_uri())
        page.locator("tbody").first.wait_for()
        assert page.locator("#experiment option:checked").inner_text() == identifier
        header = page.get_by_role("columnheader", name="Interval macro-F1 · IoU ≥ 0.75 ↑")
        column = header.evaluate("th => th.cellIndex + 1")
        assert page.locator(f"#overview tbody tr td:nth-child({column})").all_inner_texts() == [
            "1.000",
            "—",
        ]
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        # Narrow screens scroll the metrics while keeping the model identifier in view.
        table = page.locator("#overview")
        assert table.evaluate("""el => {
            el.scrollLeft = el.scrollWidth;
            const label = el.querySelector("tbody th").getBoundingClientRect();
            const bounds = el.getBoundingClientRect();
            return el.scrollLeft > 0 && Math.abs(label.left - bounds.left) <= 1
                && label.width < bounds.width / 2;
        }""")
        surface = page.locator("section").first
        dark = surface.evaluate("el => getComputedStyle(el).backgroundColor")
        page.emulate_media(color_scheme="light")
        page.wait_for_function(
            """dark => {
                const section = document.querySelector("section");
                return getComputedStyle(section).backgroundColor !== dark;
            }""",
            arg=dark,
        )
    finally:
        page.close()


def test_offline_mixed_overview_distinguishes_stratified_and_pooled_ranges(
    browser: Any, tmp_path: Path
) -> None:
    pytest.importorskip("numpy")
    from support.evaluation import evaluation, intervals, rows, sequences

    from regimex.comparison import render_model_comparison
    from regimex.directions import Direction
    from regimex.evaluation import MixedIntervalEvaluator, report

    prices = rows(96)
    reference = intervals(
        prices,
        [(0, 32, Direction.SIDEWAYS), (32, 64, Direction.GROWTH), (64, 96, Direction.DECLINE)],
    )
    wrong = intervals(prices, [(0, 96, Direction.SIDEWAYS)])
    data = sequences((reference,) * 4)
    mixed = MixedIntervalEvaluator(
        ("simulator", "simulator", "known_direction", "known_direction"),
        tuple(i.experiment_id for i in data.info),
    )
    first, second = evaluation("baseline"), evaluation("tcn")
    first.update(report(data, (reference, reference, wrong, wrong), mixed=mixed))
    second.update(report(data, data.references, mixed=mixed))
    target = tmp_path / "models"
    render_model_comparison((first, second), target)
    page = browser.new_page(offline=True)
    try:
        page.goto((target / "index.html").as_uri())
        overview = page.locator("#overview tbody tr").first
        ranges = overview.locator(".range")
        assert ranges.first.inner_text() == "[0.500, 0.500]"
        assert ranges.nth(1).inner_text() != ranges.first.inner_text()
    finally:
        page.close()


def test_analysis_keeps_long_units_exact_counts_and_instrument_links(
    browser: Any, tmp_path: Path
) -> None:
    from test_analysis_report import digest

    from regimex.application.report import render_analysis_report

    raw = _export(steps=8).model_dump(mode="json", exclude={"content_sha256"})
    raw["instruments"][0]["base_asset"] = "&" * 60
    raw["instruments"][1]["instrument_id"] = "B\rQ"
    for row in raw["observations"]:
        row["trade_count"] = 1_000_001
        if row["instrument_id"] == "B/Q":
            row["instrument_id"] = "B\rQ"
    export = seal_export(ExportPayloadV2.model_validate_json(json.dumps(raw)))
    result = prediction_for(export)
    path = tmp_path / "long-units.html"
    path.write_bytes(render_analysis_report(export, result, result_sha256=digest(result)).html)
    page = browser.new_page(viewport={"width": 390, "height": 800}, offline=True)
    try:
        page.goto(path.as_uri())
        assert page.locator("#price .ytitle").text_content() == "Q / " + "&" * 32 + "…"
        assert page.evaluate("document.documentElement.scrollWidth") == 390
        assert page.locator("#intervals tr").first.locator("td").nth(5).inner_text() == "8000008"
        page.locator("#intervals tr").last.get_by_role("button").click()
        assert page.locator("#instrument").input_value() == "B\rQ"
        assert page.locator("#plot-error").is_hidden()
    finally:
        page.close()


@pytest.mark.parametrize("width", [1280, 390])
def test_offline_download_preserves_original_export(
    browser: Any, tmp_path: Path, width: int
) -> None:
    from test_analysis_report import digest, report_inputs

    from regimex.application.report import render_analysis_report, validate_analysis_result
    from regimex.storage import json_bytes

    export, result = report_inputs(missing=True, interleaved=True)
    report = tmp_path / "analysis.html"
    report.write_bytes(render_analysis_report(export, result, result_sha256=digest(result)).html)
    page = browser.new_page(viewport={"width": width, "height": 860}, offline=True)
    try:
        page.goto(report.as_uri())
        with page.expect_download() as download:
            page.get_by_role("button", name="Download report data").click()
        assert download.value.suggested_filename == f"regimex-report-data-{result.analysis_id}.json"
        saved = json.loads(download.value.path().read_bytes())
        assert saved.keys() == {"export", "result", "report"}
        assert ExportV2.model_validate_json(json.dumps(saved["export"])) == export
        validate_analysis_result(
            export, json_bytes(saved["result"]), result_sha256=saved["report"]["result_sha256"]
        )
        assert json_bytes(saved["export"]) == json_bytes(export.model_dump(mode="json"))
        page.locator("#coverage .main-svg").first.wait_for()
        assert page.evaluate("""() => {
            const plots = [...document.querySelectorAll(".plot")];
            const axes = plots.map(node => node._fullLayout.xaxis);
            return axes.every(axis => axis._offset === axes[0]._offset &&
                axis._length === axes[0]._length);
        }""")
        page.evaluate("() => Plotly.relayout('price', {'xaxis.range': [103, 108]})")
        page.wait_for_function(
            "document.getElementById('probability').layout.xaxis.range[0] === 103"
        )
        assert page.locator("#timeline .ytick text").all_text_contents() == ["A/Q", "B/Q"]
        click_visible_lane(page, "#timeline", 1)
        page.wait_for_function("document.getElementById('instrument').value === 'B/Q'")
        page.wait_for_function(
            "document.getElementById('price').layout.yaxis.title.text.endsWith(' / B')"
        )
        selected = next(i for i in result.sequences[1].intervals if i.start <= 11 < i.stop)
        bounds = [100 + 0.5 * edge for edge in (selected.start, selected.stop)]
        assert page.locator("#timeline").evaluate("(node) => node.layout.xaxis.range") == bounds
        assert page.locator("#price").evaluate("(node) => node.layout.xaxis.range") == bounds
        row = page.get_by_role("button", name="Inspect A/Q steps [20, 22)", exact=True)
        row.focus()
        row.press("Enter")
        page.wait_for_function(
            "document.getElementById('price').layout.yaxis.title.text.endsWith(' / A')"
        )
        for panel in ("price", "timeline", "probability", "volume", "activity", "coverage"):
            assert page.locator(f"#{panel}").evaluate("(node) => node.layout.xaxis.range") == [
                110,
                111,
            ]
        price = page.locator("#price")
        light_price = price.evaluate("plot => plot.data[0].line.color")
        page.emulate_media(color_scheme="dark")
        page.wait_for_function(
            "light => document.getElementById('price').data[0].line.color !== light",
            arg=light_price,
        )
        assert price.evaluate("plot => plot.layout.xaxis.range") == [110, 111]
        assert page.locator("#instrument").input_value() == "A/Q"
        page.emulate_media(color_scheme="light")
        page.wait_for_function(
            "light => document.getElementById('price').data[0].line.color === light",
            arg=light_price,
        )
        assert page.get_by_role("combobox").evaluate("(node) => document.activeElement === node")
        page.evaluate("() => Plotly.relayout('price', {'yaxis.range': [0, 5]})")
        page.evaluate("() => Plotly.relayout('probability', {'yaxis.range': [0.6, 0.8]})")
        page.get_by_role("button", name="Reset zoom").click()
        page.wait_for_function("document.getElementById('coverage').layout.xaxis.range[0] === 100")
        assert price.evaluate("plot => plot.layout.yaxis.autorange")
        assert page.locator("#probability").evaluate("plot => plot.layout.yaxis.range") == [0, 1]
        assert page.locator("#plot-error").is_hidden()
    finally:
        page.close()


@pytest.mark.parametrize("width", [1280, 390])
def test_trend_pauses_on_the_price_chart(browser: Any, tmp_path: Path, width: int) -> None:
    from playwright.sync_api import expect
    from test_analysis_report import digest, pause_report_inputs

    from regimex.application.report import render_analysis_report

    export, result = pause_report_inputs()
    report = tmp_path / "analysis.html"
    report.write_bytes(render_analysis_report(export, result, result_sha256=digest(result)).html)
    touch = width < 600
    page = browser.new_page(viewport={"width": width, "height": 860}, has_touch=touch, offline=True)
    try:
        page.goto(report.as_uri())
        price = page.locator("#price")
        price.locator(".main-svg").first.wait_for()
        toggle = page.get_by_role("checkbox", name="Pauses within trends")
        assert not toggle.is_checked()
        assert price.evaluate("p => p.layout.shapes.length") == 0
        if touch:
            toggle.tap()
        else:
            toggle.focus()
            toggle.press("Space")
        band = price.locator(".shapelayer path")
        band.wait_for()
        assert price.evaluate("p => [p.layout.shapes[0].x0, p.layout.shapes[0].x1]") == [140, 156]
        page.evaluate("Plotly.Fx.hover('price', [{curveNumber: 0, pointNumber: 90}])")
        assert "32 steps · price change 0%" in price.locator(".hoverlayer").text_content()
        page.locator("#pause-count").click()
        zoom = page.get_by_role("button", name="Inspect A/Q pause at steps [80, 112)")
        if touch:
            zoom.tap()
        else:
            zoom.focus()
            page.emulate_media(color_scheme="dark")
            expect(price.locator(".main-svg").first).to_have_css(
                "background-color", "rgb(26, 26, 28)"
            )
            assert zoom.evaluate("node => node === document.activeElement")
            zoom.press("Enter")
        for panel in ("price", "timeline", "probability"):
            assert page.locator(f"#{panel}").evaluate("p => p.layout.xaxis.range") == [140, 156]
        page.get_by_label("Instrument").select_option("B/Q")
        page.locator("#pause-empty").wait_for()
        band.wait_for(state="detached")
        assert page.locator("#pause-list button").count() == 0
        price.evaluate("p => { p.on('plotly_afterplot', () => p.dataset.redrawn = 'true'); }")
        toggle.uncheck()
        assert page.locator("#pause-empty").is_hidden()
        assert price.get_attribute("data-redrawn") is None
        assert page.locator("#plot-error").is_hidden()
    finally:
        page.close()


def test_saved_report_download_preserves_digest_bound_json_numbers(
    browser: Any, tmp_path: Path
) -> None:
    from test_analysis_report import report_inputs

    from regimex.application.report import render_analysis_report
    from regimex.storage import content_hash, json_bytes

    export, result = report_inputs(steps=2)
    original = result.model_dump(mode="json")
    original["time_grid"]["origin"] = 100
    original["sequences"][0]["probabilities"][0] = [0, 1, -0.0]
    original["sequences"][1]["intervals"][0]["statistics"]["price_change_percent"] = 0
    digest = content_hash(original)
    report = render_analysis_report(export, json_bytes(original), result_sha256=digest)
    path = tmp_path / "saved.html"
    path.write_bytes(report.html)
    page = browser.new_page(offline=True)
    try:
        page.goto(path.as_uri())
        with page.expect_download() as downloaded:
            page.get_by_role("button", name="Download report data").click()
        saved = json.loads(downloaded.value.path().read_bytes())
        assert saved["report"]["result_sha256"] == digest
        assert json_bytes(saved["result"]) == json_bytes(original)
    finally:
        page.close()


def test_long_report_renders_runs_and_keeps_sparse_values_on_the_grid(
    browser: Any, tmp_path: Path
) -> None:
    from playwright.sync_api import expect
    from test_analysis_report import digest

    from regimex.application.report import render_analysis_report

    steps = 1024
    raw = _export(steps=steps).model_dump(mode="json", exclude={"content_sha256"})
    raw["capabilities"]["accepted_order_aggregates"] = "partial"
    raw["capabilities"]["historical_quotes"].update(mode="retained_snapshots", coverage="partial")
    raw["time_grid"].update(completed_horizon=611.75, terminal_bin="include_partial_bin")
    for row in raw["observations"]:
        if row["instrument_id"] == "B/Q":
            row.update(
                last_price=None,
                price_state="unknown",
                trade_count=None,
                trade_volume=None,
                buy_order_count=None,
                buy_order_volume=None,
                sell_order_count=None,
                sell_order_volume=None,
            )
            if row["step"] == 2:
                row.update(best_bid=99.0, bid_state="observed")
            elif 3 <= row["step"] < 20:
                row["bid_state"] = "empty"
    export = seal_export(ExportPayloadV2.model_validate_json(json.dumps(raw)))
    result = prediction_for(export)
    report = tmp_path / "long.html"
    report.write_bytes(render_analysis_report(export, result, result_sha256=digest(result)).html)
    page = browser.new_page(viewport={"width": 390, "height": 860}, offline=True)
    try:
        page.goto(report.as_uri())
        page.locator("#probability .main-svg").first.wait_for()
        assert page.locator("#price").evaluate("plot => plot.data[0].y.length") == steps
        assert page.locator("#price .point, #activity .point, #volume .point").count() == 0
        assert page.locator("#coverage .barlayer .point").count() == 2
        page.get_by_role("combobox", name="Instrument").select_option("B/Q")
        price = page.locator("#price")
        point = price.locator(".scatterlayer .point")
        point.wait_for()
        assert point.evaluate("node => [node.__data__.x, node.__data__.y]") == [101.25, 99]
        page.evaluate("() => Plotly.relayout('price', {'xaxis.range': [100, 104]})")
        point.hover(force=True)
        expect(price.locator(".hoverlayer")).to_contain_text("observed")
        for panel in ("activity", "volume"):
            assert page.locator(f"#{panel}").get_by_text("No observed values").is_visible()
        price_empty = price.get_by_text("No observed values")
        quotes = page.get_by_role("checkbox", name="Historical quotes")
        quotes.uncheck()
        assert price_empty.is_visible()
        quotes.check()
        assert price_empty.count() == 0
        bid = page.locator("#coverage").evaluate(
            "plot => plot.data.find(trace => trace.name === 'best bid')"
        )
        assert bid["base"] == [100, 101.5, 110]
        assert bid["x"] == [1, 8.5, 501.75]
        assert bid["marker"]["pattern"]["shape"] == ["", "/", ""]
        assert bid["hovertext"][1].endswith("Steps [3, 20)<br>Empty book side")
        table = page.get_by_role("region", name="Interval statistics")
        table.focus()
        table.press("ArrowRight")
        expect(table).not_to_have_js_property("scrollLeft", 0)
    finally:
        page.close()


@pytest.mark.parametrize(
    ("width", "origin", "bin_width", "horizon"),
    [
        (1280, 1.7e18, 10.0, 1.700000000000001e18),
        (390, 1.7e18, 10.0, 1.700000000000001e18),
        (1280, 1.7e9, 5e-7, 1700000000.00005),
        (1280, 1e308, 1e305, 1.1e308),
    ],
)
def test_high_resolution_report_preserves_each_bin(
    browser: Any, tmp_path: Path, width: int, origin: float, bin_width: float, horizon: float
) -> None:
    from test_analysis_report import digest, report_inputs

    from regimex.application.report import render_analysis_report

    export, result = report_inputs(steps=100)
    grid = export.time_grid.model_copy(
        update={
            "origin": origin,
            "bin_width": bin_width,
            "completed_horizon": horizon,
            "unit": "time units",
        }
    )
    payload = export.model_dump(exclude={"content_sha256"})
    export = seal_export(ExportPayloadV2(**{**payload, "time_grid": grid}))
    result = result.model_copy(update={"time_grid": grid, "snapshot_sha256": export.content_sha256})
    path = tmp_path / "high-resolution.html"
    path.write_bytes(render_analysis_report(export, result, result_sha256=digest(result)).html)
    page = browser.new_page(viewport={"width": width, "height": 860}, offline=True)
    try:
        page.goto(path.as_uri())
        page.locator("#price .main-svg").first.wait_for()
        price = page.locator("#price")
        # A distinct coordinate per point is insufficient when Plotly loses
        # precision or clamps the actual displayed range.
        assert price.evaluate("""node => {
            const axis = node._fullLayout.xaxis;
            return node.data[0].x.every((x, i, xs) =>
                Math.abs(axis.l2p(x) - (i + 0.5) * axis._length / xs.length) < 0.1);
        }""")
        assert price.evaluate("(node) => node.data[0].x") == [i + 0.5 for i in range(100)]
        assert price.evaluate("(node) => node.layout.xaxis.title.text") == "Bins from start"
        assert page.locator("#timeline").evaluate(
            "(node) => node.data.every(t => t.x.every(w => w > 0))"
        )
        page.evaluate("() => Plotly.relayout('price', {'xaxis.range': [71, 76]})")
        page.wait_for_function(
            "document.getElementById('probability').layout.xaxis.range[0] === 71"
        )
        page.get_by_role("button", name="Reset zoom").click()
        page.wait_for_function("document.getElementById('price').layout.xaxis.range[1] === 100")
    finally:
        page.close()


@pytest.mark.parametrize("width", [1280, 390])
def test_blind_review_shares_observations_under_an_opaque_id(
    browser: Any, tmp_path: Path, width: int
) -> None:
    pytest.importorskip("plotly")
    from regimex.market_export import sample_snapshot
    from regimex.visualization import review_reference

    export = sample_snapshot(seed=1729, steps=64, instruments=2)
    sensitive_id = export.source.run_id
    output = tmp_path / "blind"
    review_reference(export, output)
    for artifact in output.iterdir():
        assert sensitive_id.encode() not in artifact.read_bytes()
    draft = json.loads((output / "annotation-draft.json").read_bytes())
    assert draft["experiment_id"] == export.content_sha256
    page = browser.new_page(viewport={"width": width, "height": 860}, offline=True)
    try:
        page.goto((output / "index.html").as_uri())
        page.locator("#explorer .main-svg").first.wait_for()
        assert page.get_by_label("Pauses within trends").is_hidden()
        page.get_by_label("Instrument", exact=True).select_option(index=1)
        assert export.content_sha256 in page.locator("#provenance").inner_text()
        selected_url = page.url
        with page.expect_popup() as opened:
            page.get_by_role("link", name="Observations", exact=True).click()
        observations = json.loads(opened.value.locator("body").inner_text())
        opened.value.close()
        assert page.url == selected_url
        assert observations["experiment_id"] == draft["experiment_id"]
        assert observations["observations"] == export.model_dump(mode="json")["observations"]
    finally:
        page.close()


def test_report_files_are_accessible_before_javascript_runs(browser: Any, tmp_path: Path) -> None:
    pytest.importorskip("plotly")
    from test_inspection import predictions, source

    from regimex.visualization import render_snapshot_report

    sources = (source(0),)
    output = tmp_path / "report"
    render_snapshot_report(sources, output, results=predictions(sources))
    page = browser.new_page(java_script_enabled=False, offline=True)
    try:
        page.goto((output / "index.html").as_uri())
        files = page.get_by_role("navigation", name="Report files")
        with page.expect_popup() as opened:
            files.get_by_role("link", name="Model results").click()
        saved = json.loads(opened.value.locator("body").inner_text())
        assert saved[0]["snapshot_sha256"] == sources[0].export.content_sha256
        opened.value.close()
        assert page.url == (output / "index.html").as_uri()
    finally:
        page.close()


def test_single_bin_probabilities_and_submicrosecond_grid(browser: Any, tmp_path: Path) -> None:
    pytest.importorskip("plotly")
    from test_analysis_report import digest
    from test_inspection import source

    from regimex.application.report import render_analysis_report
    from regimex.visualization import render_snapshot_report

    raw = _export(steps=1).model_dump(mode="json", exclude={"content_sha256"})
    raw["time_grid"].update(origin=0.0, bin_width=1e-9, completed_horizon=1e-9)
    raw["observations"][1]["trade_count"] = None
    export = seal_export(ExportPayloadV2.model_validate_json(json.dumps(raw)))
    result = prediction_for(export)
    single = tmp_path / "analysis.html"
    single.write_bytes(render_analysis_report(export, result, result_sha256=digest(result)).html)
    folder = tmp_path / "cli"
    render_snapshot_report(
        (source(0).model_copy(update={"export": export}),), folder, results=(result,)
    )
    page = browser.new_page(offline=True)
    try:
        page.goto(single.as_uri())
        points = page.locator("#probability .scatterlayer .point")
        points.first.wait_for(state="visible")
        assert points.count() == 3
        page.goto((folder / "index.html").as_uri())
        assert (
            page.locator("#time-guide").text_content()
            == "Step width: 1e-9 model_second · history [0, 1e-9)"
        )
        zoom = page.locator("#intervals button").first
        zoom.focus()
        zoom.press("Enter")
        assert page.locator("#chart-region").evaluate("node => node === document.activeElement")
        summary = page.locator("#focus-summary")
        assert "1 step ·" in summary.inner_text()
        assert "100% of steps with known counts had trades" in summary.inner_text()
        page.get_by_role("checkbox", name="Best quotes").uncheck()
        assert summary.is_visible()
        page.get_by_label("Instrument", exact=True).select_option(index=1)
        zoom.click()
        assert "Trade counts unavailable" in summary.inner_text()
    finally:
        page.close()


def test_comparison_retains_small_price_differences(browser: Any, tmp_path: Path) -> None:
    raw = _export(steps=4).model_dump(mode="json", exclude={"content_sha256"})
    for row in raw["observations"]:
        row["last_price"] = (10_000_001 + row["step"]) / 100
    export = seal_export(ExportPayloadV2.model_validate_json(json.dumps(raw)))
    first = prediction_for(export)
    second = prediction_for(export, direction=Direction.DECLINE)
    report = tmp_path / "comparison.html"
    report.write_bytes(_render(export, first, second))
    page = browser.new_page(offline=True)
    try:
        page.goto(report.as_uri())
        ticks = page.locator("#chart .price-tick")
        assert len(set(ticks.all_text_contents())) == 5
        assert ticks.evaluate_all("nodes => nodes.every(node => node.getBBox().x >= 0)")
        assert "Price 100000.01" in page.locator("#inspection").inner_text()
        page.locator("#inspect-step").fill("3")
        assert "Price 100000.04" in page.locator("#inspection").inner_text()
    finally:
        page.close()


def test_saved_chart_hovers_retain_small_ticks_counts_and_probabilities(
    browser: Any, tmp_path: Path
) -> None:
    from test_analysis_report import digest

    from regimex.application.report import render_analysis_report

    raw = _export(steps=8).model_dump(mode="json", exclude={"content_sha256"})
    for row in raw["observations"]:
        row.update(last_price=(10_000_000 + row["step"]) / 100, trade_count=1_000_001)
    export = seal_export(ExportPayloadV2.model_validate_json(json.dumps(raw)))
    result = prediction_for(export)
    first, second = result.sequences
    first = first.model_copy(update={"probabilities": ((1e-8, 0.99999998, 1e-8),) * 8})
    result = result.model_copy(update={"sequences": (first, second)})
    target = tmp_path / "report.html"
    target.write_bytes(render_analysis_report(export, result, result_sha256=digest(result)).html)
    page = browser.new_page(offline=True)
    try:
        page.goto(target.as_uri())
        for panel, expected in (
            ("price", "100000.01"),
            ("activity", "1000001"),
            ("probability", "1e-8"),
        ):
            page.evaluate("id => Plotly.Fx.hover(id, [{curveNumber: 0, pointNumber: 1}])", panel)
            assert expected in page.locator(f"#{panel} .hoverlayer").text_content()
    finally:
        page.close()


def test_extreme_observations_stay_inside_plot_scales(browser: Any, tmp_path: Path) -> None:
    pytest.importorskip("plotly")
    from test_analysis_report import digest
    from test_inspection import source

    from regimex.application.report import render_analysis_report
    from regimex.visualization import render_snapshot_report

    raw = _export(steps=8).model_dump(mode="json", exclude={"content_sha256"})
    raw["capabilities"]["historical_quotes"].update(mode="retained_snapshots", coverage="partial")
    for row in raw["observations"]:
        if row["instrument_id"] == "A/Q":
            row.update(last_price=1.0 if row["step"] == 0 else 1e308, trade_volume=1e308)
        else:
            row.update(best_ask=1e308, ask_state="observed")
    export = seal_export(ExportPayloadV2.model_validate_json(json.dumps(raw)))
    result = prediction_for(export)
    target = tmp_path / "report.html"
    target.write_bytes(render_analysis_report(export, result, result_sha256=digest(result)).html)
    directory = tmp_path / "cli"
    render_snapshot_report(
        (source(0).model_copy(update={"export": export}),), directory, results=(result,)
    )
    page = browser.new_page(offline=True)
    try:
        for path, price, volume, volume_axis in (
            (target, "price", "volume", "yaxis"),
            (directory / "index.html", "explorer", "explorer", "yaxis4"),
        ):
            page.goto(path.as_uri())
            for name, axis in ((price, "yaxis"), (volume, volume_axis)):
                plot = page.locator(f"#{name}")
                assert plot.evaluate(
                    """(node, key) => {
                        const axis = node._fullLayout[key];
                        const id = key.replace("axis", "");
                        const trace = node.data.find(t => (t.yaxis || "y") === id);
                        const scale = Number(axis.title.text.split(" \N{MULTIPLICATION SIGN} ")[0]);
                        return Math.abs(scale * trace.y[1] / 1e308 - 1) < 1e-12 &&
                            trace.y.every(y => axis.l2p(y) >= 0 && axis.l2p(y) <= axis._length);
                    }""",
                    axis,
                )
            page.evaluate("id => Plotly.Fx.hover(id, [{curveNumber: 0, pointNumber: 1}])", price)
            assert "1e+308" in page.locator(f"#{price} .hoverlayer").text_content()
            page.get_by_role("combobox", name="Instrument").select_option(label="B/Q")
            page.evaluate("id => Plotly.relayout(id, {'yaxis.range': [1e27, 1.1e28]})", price)
            page.locator("#quotes").uncheck()
            assert page.locator(f"#{price}").evaluate("""node => {
                const axis = node._fullLayout.yaxis;
                return node.data[0].y[0] === 100 &&
                    !axis.title.text.includes(" \N{MULTIPLICATION SIGN} ") &&
                    axis.range[0] < 100 && axis.range[1] > 100;
            }""")
    finally:
        page.close()


def test_comparison_distinguishes_no_execution_from_unknown_prices(
    browser: Any, tmp_path: Path
) -> None:
    raw = _export(steps=16).model_dump(mode="json", exclude={"content_sha256"})
    raw["capabilities"]["price_policy"] = "execution_in_bin_only"
    for step, state in enumerate(("unknown", "no_execution")):
        raw["observations"][step].update(
            last_price=None, price_state=state, trade_count=None, trade_volume=None
        )
    export = seal_export(ExportPayloadV2.model_validate_json(json.dumps(raw)))
    report = tmp_path / "comparison.html"
    report.write_bytes(
        _render(export, prediction_for(export), prediction_for(export, direction=Direction.DECLINE))
    )
    page = browser.new_page(offline=True)
    try:
        page.goto(report.as_uri())
        text = page.locator("#inspection")
        assert "Price unavailable (unknown)" in text.inner_text()
        page.get_by_label("Inspect step").fill("1")
        assert "Price unavailable (no execution)" in text.inner_text()
        page.get_by_label("Instrument", exact=True).select_option("1")
        assert "Price 100.1 (observed)" in text.inner_text()
    finally:
        page.close()


def test_cli_pause_selection_keeps_zoom_on_instrument_change(browser: Any, tmp_path: Path) -> None:
    pytest.importorskip("plotly")
    from test_analysis_report import pause_report_inputs
    from test_inspection import source

    from regimex.visualization import render_snapshot_report

    export, result = pause_report_inputs()
    output = tmp_path / "report"
    render_snapshot_report(
        (source(0).model_copy(update={"export": export}),), output, results=(result,)
    )
    page = browser.new_page(offline=True)
    try:
        page.goto((output / "index.html").as_uri())
        page.locator("#explorer .main-svg").first.wait_for()
        toggle = page.get_by_label("Pauses within trends")
        assert not toggle.is_checked()
        toggle.check()
        graph = page.locator("#explorer")
        page.evaluate("Plotly.Fx.hover('explorer', [{curveNumber: 0, pointNumber: 90}])")
        assert "32 steps" in graph.locator(".hoverlayer").text_content()
        direction_shapes = graph.evaluate("p => p.layout.shapes.filter(s => !s.name).length")
        toggle.uncheck()
        assert graph.evaluate("p => p.layout.shapes.length") == direction_shapes
        page.evaluate("Plotly.Fx.hover('explorer', [{curveNumber: 0, pointNumber: 90}])")
        assert "32 steps" not in graph.locator(".hoverlayer").text_content()
        toggle.check()
        page.locator("#pause-count").click()
        page.locator("#pause-list button").click()
        axis_range = page.locator("#explorer").evaluate("plot => plot.layout.xaxis.range")
        assert abs(axis_range[0] - 79.5) <= 1 and abs(axis_range[1] - 111.5) <= 1
        page.get_by_label("Instrument", exact=True).select_option(label="B/Q")
        page.locator("#pause-empty").wait_for()
        assert page.locator("#explorer").evaluate("plot => plot.layout.xaxis.range") == axis_range
        assert page.locator("#pause-details").is_hidden()
        graph.evaluate("p => { p.on('plotly_afterplot', () => p.dataset.redrawn = 'true'); }")
        toggle.uncheck()
        assert page.locator("#pause-empty").is_hidden()
        assert graph.get_attribute("data-redrawn") is None
    finally:
        page.close()


def test_single_instrument_timeline_tracks_plot_after_zoom_pan_and_resize(
    browser: Any, tmp_path: Path
) -> None:
    pytest.importorskip("plotly")
    from test_inspection import source

    from regimex.visualization import render_snapshot_report

    snapshot = source(1, active=True)
    raw = snapshot.export.model_dump(mode="json", exclude={"content_sha256"})
    raw["observations"][1].update(trade_count=0, trade_volume=0.0, price_state="carried")
    export = seal_export(ExportPayloadV2.model_validate_json(json.dumps(raw)))
    snapshot = snapshot.model_copy(update={"export": export})
    result = _with_intervals(
        prediction_for(export), export, ((0, 4, Direction.GROWTH), (4, 8, Direction.DECLINE))
    )
    target = tmp_path / "single"
    render_snapshot_report((snapshot,), target, results=(result,))
    page = browser.new_page(viewport={"width": 1200, "height": 800}, offline=True)
    try:
        page.goto((target / "index.html").as_uri())
        page.locator("#explorer .main-svg").first.wait_for()
        page.evaluate("Plotly.Fx.hover('explorer', [{curveNumber: 0, pointNumber: 1}])")
        assert "carried" in page.locator("#explorer .hoverlayer").text_content()
        page.set_viewport_size({"width": 390, "height": 800})
        page.wait_for_function(
            "document.querySelector('#explorer').layout.annotations[0].text"
            ".includes('last, bid, ask')"
        )
        buttons = page.locator("#timeline button")
        buttons.first.click()
        assert page.locator("#focus-summary").is_visible()
        assert buttons.last.is_hidden()
        assert page.locator("#timeline").evaluate("""node => {
            const axis = document.querySelector('#explorer')._fullLayout.xaxis;
            return Math.abs(node.offsetWidth - axis._length) < 1 &&
                Math.abs(node.firstElementChild.offsetWidth - axis._length) < 1 &&
                Math.abs(parseFloat(node.style.marginLeft) - axis._offset) < 1;
        }""")
        page.evaluate("Plotly.relayout('explorer', {'xaxis.range': [3.5, 7.5]})")
        assert page.locator("#focus-summary").is_hidden()
        assert buttons.first.is_hidden()
        assert buttons.last.is_visible()
        interval = page.locator("#intervals tr").first.element_handle()
        page.get_by_role("button", name="Reset zoom").click()
        assert buttons.first.is_visible() and buttons.last.is_visible()
        assert interval is not None and interval.evaluate("row => row.isConnected")
    finally:
        page.close()


@pytest.mark.parametrize("width", [1280, 390])
def test_cli_report_switches_lanes_within_the_zoomed_experiment(
    browser: Any, tmp_path: Path, width: int
) -> None:
    pytest.importorskip("plotly")
    from test_inspection import predictions, source

    from regimex.visualization import render_snapshot_report

    sources = (source(1, instrument_count=2, active=True), source(2, active=True))
    output = tmp_path / "report"
    render_snapshot_report(sources, output, results=predictions(sources))
    page = browser.new_page(viewport={"width": width, "height": 860}, offline=True)
    try:
        page.goto((output / "index.html").as_uri() + "#experiment=snapshot-1")
        page.locator("#explorer .barlayer path").first.wait_for()
        assert page.locator(".chart-scroll").evaluate(
            "(node) => node.scrollWidth <= node.clientWidth + 1"
        )
        page.evaluate("() => Plotly.relayout('explorer', {'xaxis.range': [1, 5]})")
        click_visible_lane(page, "#explorer", 1)
        page.wait_for_function(
            "document.getElementById('sample').selectedOptions[0].text === 'ETH/USD'"
        )
        assert "ETH" in page.locator("#sample-meta").inner_text()
        assert page.locator("#explorer").evaluate("(node) => node.layout.xaxis.range") == [1, 5]
        page.evaluate("() => Plotly.relayout('explorer', {'yaxis.range': [10, 30]})")
        page.emulate_media(color_scheme="dark")
        page.wait_for_function(
            "document.getElementById('explorer').layout.paper_bgcolor === '#1a1a1c'"
        )
        assert page.locator("#explorer").evaluate("plot => plot.layout.xaxis.range") == [1, 5]
        assert page.locator("#explorer").evaluate("plot => plot.layout.yaxis.range") == [10, 30]
        page.get_by_label("Instrument").select_option(label="BTC/USD")
        assert page.locator("#explorer").evaluate("(node) => node.layout.xaxis.range") == [1, 5]
        page.get_by_label("Experiment", exact=True).select_option("snapshot-2")
        page.wait_for_function("document.getElementById('timeline').hidden === false")
        assert page.locator("#explorer").evaluate("(node) => node.layout.xaxis.range") == [
            -0.5,
            7.5,
        ]
        assert page.locator("#explorer").evaluate(
            "plot => plot.data.every(trace => trace.meta !== 'instrument-lane')"
        )
        assert page.locator("#render-error").is_hidden()
    finally:
        page.close()


@pytest.mark.parametrize("width", [1280, 390])
def test_cli_report_draws_isolated_observations_without_connecting_gaps(
    browser: Any, tmp_path: Path, width: int
) -> None:
    pytest.importorskip("plotly")
    from test_inspection import predictions, source

    from regimex.visualization import render_snapshot_report

    item = source(2, active=True)
    payload = item.export.model_dump(mode="json", exclude={"content_sha256"})
    payload["capabilities"]["price_policy"] = "execution_in_bin_only"
    payload["capabilities"]["historical_quotes"].update(
        mode="retained_snapshots", coverage="partial", provenance="Recorded quote at step 3."
    )
    for row in payload["observations"]:
        if row["step"] in (0, 2, 3, 5, 7):
            row.update(last_price=1e15 + row["step"] / 8)
        else:
            row.update(last_price=None, price_state="no_execution", trade_count=0, trade_volume=0.0)
        if row["step"] == 3:
            row.update(best_bid=104.0, bid_state="observed")
    item = item.model_copy(
        update={"export": seal_export(ExportPayloadV2.model_validate_json(json.dumps(payload)))}
    )
    quote_only = source(3, missing=True)
    quotes = quote_only.export.model_dump(mode="json", exclude={"content_sha256"})
    quotes["capabilities"]["historical_quotes"] = payload["capabilities"]["historical_quotes"]
    quotes["observations"][3].update(best_bid=104.0, bid_state="observed")
    quote_only = quote_only.model_copy(
        update={"export": seal_export(ExportPayloadV2.model_validate_json(json.dumps(quotes)))}
    )
    sources = (item, quote_only)
    output = tmp_path / "report"
    render_snapshot_report(sources, output, results=predictions(sources))
    page = browser.new_page(viewport={"width": width, "height": 860}, offline=True)
    try:
        page.goto((output / "index.html").as_uri())
        price = page.locator("#explorer .scatterlayer").first.locator(".trace").first
        price.wait_for(state="attached")
        assert page.locator(".chart-scroll").evaluate(
            "(node) => node.scrollWidth <= node.clientWidth + 1"
        )
        page.evaluate("Plotly.Fx.hover('explorer', [{curveNumber: 0, pointNumber: 3}])")
        assert "1000000000000000.4" in page.locator("#explorer .hoverlayer").text_content()
        markers = (
            page.locator("#explorer .scatterlayer")
            .first.locator(".trace")
            .nth(1)
            .locator(".point")
            .evaluate_all("(nodes) => nodes.map(node => node.__data__.x)")
        )
        assert markers == [0, 5, 7]
        returns = page.locator("#explorer").evaluate(
            "plot => plot.data.find(trace => trace.name === 'Adjacent log return (%)').y"
        )
        expected = 100 * math.log1p(0.125 / (1e15 + 0.25))
        assert returns == [None] * 3 + [pytest.approx(expected, abs=0)] + [None] * 4
        assert (
            price.locator(".js-line").evaluate_all(
                "(paths) => paths.filter(path => path.getTotalLength() > 0).length"
            )
            == 1
        )

        page.get_by_label("Experiment", exact=True).select_option("snapshot-3")
        bid_point = page.locator("#explorer .scatterlayer").first.locator(".point")
        bid_point.wait_for()
        assert bid_point.evaluate("(node) => node.getBBox().width > 0")
        empty_panels = page.locator("#explorer").get_by_text("No observed values", exact=True)
        initially_empty = empty_panels.count()
        toggle = page.get_by_label("Best quotes")
        toggle.uncheck()
        bid_point.wait_for(state="hidden")
        assert empty_panels.count() == initially_empty + 1
        toggle.check()
        bid_point.wait_for()
        assert empty_panels.count() == initially_empty
    finally:
        page.close()


def test_report_switches_between_sources_with_the_same_snapshot_id(
    browser: Any, tmp_path: Path
) -> None:
    pytest.importorskip("plotly")
    from test_inspection import predictions, source

    from regimex.visualization import render_snapshot_report

    first, second = source(0), source(1)
    payload = second.export.model_dump(mode="json", exclude={"content_sha256"})
    payload["source"]["snapshot_id"] = first.export.source.snapshot_id
    second = second.model_copy(
        update={
            "source_namespace": "second-installation",
            "export": seal_export(ExportPayloadV2.model_validate_json(json.dumps(payload))),
        }
    )
    output = tmp_path / "report"
    sources = (first, second)
    render_snapshot_report(sources, output, results=predictions(sources))
    page = browser.new_page(viewport={"width": 390, "height": 860}, offline=True)
    try:
        page.goto((output / "index.html").as_uri())
        selector = page.get_by_label("Experiment", exact=True)
        for item in (second, first):
            selector.select_option(item.export.content_sha256)
            page.locator("#provenance").get_by_text(
                item.export.content_sha256, exact=True
            ).wait_for()
            assert item.source_namespace in selector.locator("option:checked").inner_text()
        page.go_back()
        page.wait_for_function(
            "id => document.querySelector('#experiment').value === id",
            arg=second.export.content_sha256,
        )
        page.go_forward()
        page.wait_for_function(
            "id => document.querySelector('#experiment').value === id",
            arg=first.export.content_sha256,
        )
    finally:
        page.close()


@pytest.mark.parametrize("width", [1280, 390])
def test_comparison_keeps_nanosecond_bins_distinct_when_zoomed(
    browser: Any, tmp_path: Path, width: int
) -> None:
    raw = _export(steps=100).model_dump(mode="json", exclude={"content_sha256"})
    raw["time_grid"].update(
        origin=1.7e18, bin_width=10.0, completed_horizon=1.700000000000001e18, unit="ns"
    )
    export = seal_export(ExportPayloadV2.model_validate_json(json.dumps(raw)))
    report = tmp_path / "comparison.html"
    report.write_bytes(
        _render(export, prediction_for(export), prediction_for(export, direction=Direction.DECLINE))
    )
    page = browser.new_page(viewport={"width": width, "height": 860}, offline=True)
    try:
        page.goto(report.as_uri())
        page.get_by_label("Start step").fill("10")
        page.get_by_label("Stop step").fill("14")
        page.get_by_role("button", name="Apply range").click()
        band = page.locator('#chart rect[y="232"]').first
        light_fill = band.evaluate("el => getComputedStyle(el).fill")
        page.emulate_media(color_scheme="dark")
        page.wait_for_function(
            """light => {
                const band = document.querySelector('#chart rect[y="232"]');
                return getComputedStyle(band).fill !== light;
            }""",
            arg=light_fill,
        )
        assert page.locator('#chart text[y="377"]').all_text_contents() == [
            "10",
            "11",
            "12",
            "13",
            "14",
        ]
        assert page.locator('#chart text[y="399"]').text_content() == "Bins from start"
        assert "Bin width: 10" in page.locator("#units").inner_text()
        for step in (10, 11, 12, 13):
            page.get_by_label("Inspect step").fill(str(step))
            assert (
                f"Bins from start [{step}, {step + 1})" in page.locator("#inspection").inner_text()
            )
        page.get_by_role("button", name="Reset zoom").click()
        assert page.get_by_label("Stop step").input_value() == "100"
    finally:
        page.close()


@pytest.mark.parametrize(
    ("origin", "bin_width", "horizon", "step", "inspection", "ticks"),
    [
        (
            1.7e9,
            1e-6,
            1700000000.0000155,
            15,
            "Bins from start [15, 15.5)",
            ["0", "3.875", "7.75", "11.625", "15.5"],
        ),
        (0.1, 0.1, 1.7, 1, "Time [0.2, 0.3)", ["0.1", "0.5", "0.9", "1.3", "1.7"]),
    ],
)
def test_comparison_preserves_fractional_boundaries(
    browser: Any,
    tmp_path: Path,
    origin: float,
    bin_width: float,
    horizon: float,
    step: int,
    inspection: str,
    ticks: list[str],
) -> None:
    raw = _export(steps=16).model_dump(mode="json", exclude={"content_sha256"})
    raw["time_grid"].update(
        origin=origin,
        bin_width=bin_width,
        completed_horizon=horizon,
        terminal_bin="include_partial_bin",
    )
    export = seal_export(ExportPayloadV2.model_validate_json(json.dumps(raw)))
    report = tmp_path / "comparison.html"
    report.write_bytes(
        _render(export, prediction_for(export), prediction_for(export, direction=Direction.DECLINE))
    )
    page = browser.new_page(offline=True)
    try:
        page.goto(report.as_uri())
        page.get_by_label("Inspect step").fill(str(step))
        assert inspection in page.locator("#inspection").inner_text()
        assert page.locator('#chart text[y="377"]').all_text_contents() == ticks
    finally:
        page.close()


@pytest.mark.parametrize("width", [1280, 390])
def test_difference_zoom_and_partial_terminal_bin(browser: Any, tmp_path: Path, width: int) -> None:
    raw = _export(steps=8).model_dump(mode="json", exclude={"content_sha256"})
    raw["time_grid"].update(
        origin=1700000000.0,
        bin_width=10.0,
        completed_horizon=1700000073.0,
        terminal_bin="include_partial_bin",
    )
    export = seal_export(ExportPayloadV2.model_validate_json(json.dumps(raw)))
    first = prediction_for(export).model_copy(update={"architecture_id": "persistence"})
    second = _with_intervals(
        prediction_for(export, direction=Direction.DECLINE),
        export,
        ((0, 4, Direction.GROWTH), (4, 8, Direction.DECLINE)),
    )
    report = tmp_path / "comparison.html"
    report.write_bytes(_render(export, first, second))
    page = browser.new_page(viewport={"width": width, "height": 860}, offline=True)
    try:
        page.goto(report.as_uri())
        model_label = first.model.model_version_id + " · Segment MoE"
        assert page.locator("#provenance").get_by_text(model_label, exact=True).count() == 1

        def tick_offsets() -> list[float]:
            ticks = page.locator('#chart text[y="377"]').all_text_contents()
            return [float(tick) - export.time_grid.origin for tick in ticks]

        assert tick_offsets() == [0, 18.25, 36.5, 54.75, 73]
        center = 82 + (976 - 82) * 5 / 73
        assert float(page.locator("#chart circle").first.get_attribute("cx")) == pytest.approx(
            center
        )
        assert float(page.locator("#chart .cursor").get_attribute("x1")) == pytest.approx(center)
        page.get_by_label("Inspect step").fill("7")
        assert float(page.locator("#chart .cursor").get_attribute("x1")) == pytest.approx(
            82 + (976 - 82) * 71.5 / 73
        )
        band = page.locator('#chart rect:has(title:text("direction difference"))')
        # Four changed bins occupy 33 of the 73 time units on the original grid.
        assert float(band.get_attribute("width")) == pytest.approx((976 - 82) * 33 / 73)
        zoom = page.get_by_role("button", name="Zoom to steps 4 through 7")
        zoom.focus()
        zoom.press("Enter")
        assert page.locator("#range-start").input_value() == "4"
        assert tick_offsets() == [40, 48.25, 56.5, 64.75, 73]
        assert page.locator("#chart-container").evaluate(
            "(node) => node === document.activeElement"
        )
        page.get_by_label("Start step").fill("")
        page.get_by_role("button", name="Apply range").click()
        assert page.get_by_role("alert").is_visible()
        assert page.get_by_label("Start step").get_attribute("aria-invalid") == "true"
        assert page.locator(":focus").get_attribute("id") == "range-start"
        assert tick_offsets() == [40, 48.25, 56.5, 64.75, 73]
        # Inspect a point 31 time units into the zoomed 33-unit range.
        position = page.locator("#chart").evaluate("""(svg) => {
          const position = new DOMPoint(82 + (976 - 82) * 31 / 33, 135);
          const point = position.matrixTransform(svg.getScreenCTM());
          svg.dispatchEvent(new PointerEvent("pointermove", {clientX: point.x}));
          return document.getElementById("inspect-step").value;
        }""")
        assert position == "7"
        page.get_by_label("Start step").fill("7")
        page.get_by_label("Start step").press("Enter")
        assert tick_offsets() == [70, 70.75, 71.5, 72.25, 73]
        page.get_by_role("button", name="Reset zoom").click()
        assert page.locator("#range-start").input_value() == "0"
    finally:
        page.close()


def test_comparison_drag_ignores_other_pointers(browser: Any, tmp_path: Path) -> None:
    export = _export(steps=8)
    report = tmp_path / "comparison.html"
    report.write_bytes(
        _render(export, prediction_for(export), prediction_for(export, direction=Direction.DECLINE))
    )
    page = browser.new_page(offline=True)
    try:
        page.goto(report.as_uri())
        chart = page.locator("#chart")
        chart.scroll_into_view_if_needed()
        box = chart.bounding_box()
        y = box["y"] + box["height"] / 2
        page.mouse.move(box["x"] + box["width"] / 4, y)
        page.mouse.down()
        page.mouse.move(box["x"] + box["width"] / 2, y)
        brush = chart.locator(".brush")
        width = brush.get_attribute("width")
        chart.dispatch_event("pointermove", {"pointerId": 99, "pointerType": "touch"})
        assert brush.get_attribute("width") == width
        chart.dispatch_event("pointercancel", {"pointerId": 99, "pointerType": "touch"})
        assert brush.is_visible()
        page.mouse.up()
        assert brush.count() == 0
        assert int(page.get_by_label("Start step").input_value()) > 0
        assert int(page.get_by_label("Stop step").input_value()) < 8
    finally:
        page.close()


def test_touch_can_scroll_and_inspect_the_full_comparison_chart(
    browser: Any, tmp_path: Path
) -> None:
    export = _export(steps=64)
    report = tmp_path / "comparison.html"
    report.write_bytes(
        _render(export, prediction_for(export), prediction_for(export, direction=Direction.DECLINE))
    )
    page = browser.new_page(viewport={"width": 360, "height": 740}, has_touch=True, offline=True)
    try:
        page.goto(report.as_uri())
        container = page.locator("#chart-container")
        container.scroll_into_view_if_needed()
        box = container.bounding_box()
        x = box["x"] + box["width"] - 30
        y = box["y"] + box["height"] / 2
        device = page.context.new_cdp_session(page)
        device.send(
            "Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x, "y": y}]}
        )
        for offset in (15, 45, 80, 120, 160, 210):
            device.send(
                "Input.dispatchTouchEvent",
                {"type": "touchMove", "touchPoints": [{"x": x - offset, "y": y}]},
            )
        device.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
        page.wait_for_function("document.getElementById('chart-container').scrollLeft > 100")
        assert page.get_by_label("Start step").input_value() == "0"
        assert page.get_by_label("Stop step").input_value() == "64"
        container.evaluate("node => { node.scrollLeft = node.scrollWidth; }")
        page.touchscreen.tap(x, y)
        assert int(page.get_by_label("Inspect step").input_value()) > 48
    finally:
        page.close()


def test_comparison_keeps_the_inspected_step_when_switching_instruments(
    browser: Any, tmp_path: Path
) -> None:
    raw = _export(steps=16).model_dump(mode="json", exclude={"content_sha256"})
    for instrument in raw["instruments"]:
        instrument["quote_asset"] = "unit" * 32
    export = seal_export(ExportPayloadV2.model_validate_json(json.dumps(raw)))
    report = tmp_path / "comparison.html"
    report.write_bytes(
        _render(export, prediction_for(export), prediction_for(export, direction=Direction.DECLINE))
    )
    page = browser.new_page(offline=True, viewport={"width": 390, "height": 820})
    try:
        page.goto(report.as_uri())
        slider = page.get_by_label("Inspect step")
        slider.focus()
        slider.press("End")
        assert slider.input_value() == "15"
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.get_by_label("Instrument", exact=True).select_option("1")
        assert slider.input_value() == "15"
        assert "Step 15" in page.locator("#inspection").inner_text()
        assert page.locator("#inspection").evaluate("""node => {
          const content = node.firstChild;
          document.querySelector("#inspect-step").dispatchEvent(new Event("input"));
          return node.firstChild === content;
        }""")
    finally:
        page.close()


def test_long_difference_list_keeps_page_size_and_inspection_in_sync(
    browser: Any, tmp_path: Path
) -> None:
    export = _export(steps=480)
    first = prediction_for(export, direction=Direction.GROWTH)
    second = _with_intervals(
        prediction_for(export, direction=Direction.DECLINE),
        export,
        tuple(
            (4 * step, 4 * (step + 1), Direction.DECLINE if step % 2 else Direction.SIDEWAYS)
            for step in range(120)
        ),
    )
    target = tmp_path / "comparison.html"
    target.write_bytes(_render(export, first, second))
    page = browser.new_page(offline=True)
    try:
        page.goto(target.as_uri())
        assert page.locator("#differences tr").count() == 50
        table = page.locator("#differences-table")
        table.evaluate("node => { node.scrollTop = node.scrollHeight; }")
        assert table.evaluate("node => node.scrollTop") > 0
        page.get_by_role("button", name="Next", exact=True).click()
        assert table.evaluate("node => node.scrollTop") == 0
        table.evaluate("node => { node.scrollTop = node.scrollHeight; }")
        page.get_by_label("Instrument", exact=True).select_option("1")
        assert table.evaluate("node => node.scrollTop") == 0
        assert page.locator("#difference-page").inner_text() == "1\N{EN DASH}50 of 120"
        page.get_by_role("button", name="Next", exact=True).click()
        page.get_by_role("button", name="Next", exact=True).click()
        assert page.locator("#difference-page").inner_text() == "101\N{EN DASH}120 of 120"
        assert page.locator("#differences tr").count() == 20
        page.get_by_role("button", name="Zoom to steps 476 through 479").click()
        slider = page.get_by_label("Inspect step")
        assert slider.input_value() == "476"
        assert "B: ↓ Decline" in str(slider.get_attribute("aria-valuetext"))
        assert not page.locator("#difference-pages").is_visible()
    finally:
        page.close()


@pytest.mark.parametrize("failure", ["missing", "rejected"])
def test_cli_report_without_plotly_retains_tables_and_provenance(
    browser: Any, tmp_path: Path, failure: str
) -> None:
    pytest.importorskip("plotly")
    from playwright.sync_api import expect
    from test_inspection import predictions, source

    from regimex.visualization import render_snapshot_report

    sources = (source(0), source(1))
    output = tmp_path / "report"
    render_snapshot_report(sources, output, results=predictions(sources))
    runtime = output / "plotly.min.js"
    if failure == "missing":
        runtime.unlink()
    else:
        runtime.write_text("window.Plotly = {react: async () => { throw Error('Cannot draw'); }};")
    page = browser.new_page(offline=True)
    try:
        page.goto((output / "index.html").as_uri())
        expect(page.locator("#render-error")).to_be_visible()
        expect(page.locator("#intervals tr").first).to_be_visible()
        if failure == "missing":
            assert not page.get_by_role("button", name="Reset zoom").is_visible()
        page.locator("#intervals button").first.click()
        expect(page.get_by_text("Observed prices by step")).to_be_focused()
        selector = page.get_by_label("Experiment", exact=True)
        for sample in sources:
            selector.select_option(sample.export.source.snapshot_id)
            expect(page.locator("#provenance")).to_contain_text(sample.export.content_sha256)
            expect(page.locator("#price-rows tr")).to_have_count(sample.export.time_grid.step_count)
    finally:
        page.close()


def test_blind_report_pages_original_observations_without_plotly(
    browser: Any, tmp_path: Path
) -> None:
    pytest.importorskip("plotly")
    from playwright.sync_api import expect

    from regimex.market_export import sample_snapshot
    from regimex.visualization import review_reference

    export = sample_snapshot(seed=11, steps=128, instruments=1)
    review_reference(export, tmp_path / "blind")
    (tmp_path / "blind" / "plotly.min.js").unlink()
    page = browser.new_page(offline=True)
    try:
        page.goto((tmp_path / "blind" / "index.html").as_uri())
        page.get_by_text("Observed prices by step").click()
        rows = page.locator("#price-rows tr")
        expect(rows).to_have_count(100)
        page.get_by_role("button", name="Next steps").click()
        expect(rows).to_have_count(28)
        expect(rows.first.locator("td").first).to_have_text("100")
        expect(rows.last.locator("td").first).to_have_text("127")
        expect(page.get_by_role("button", name="Previous steps")).to_be_focused()
        assert page.locator("#intervals tr").count() == 0
    finally:
        page.close()


def test_offline_price_table_distinguishes_empty_and_unknown_quotes(
    browser: Any, tmp_path: Path
) -> None:
    pytest.importorskip("plotly")
    from playwright.sync_api import expect

    from regimex.visualization import review_reference

    raw = _export(steps=4).model_dump(mode="json", exclude={"content_sha256"})
    raw["capabilities"]["historical_quotes"].update(mode="retained_snapshots", coverage="partial")
    raw["observations"][0]["bid_state"] = "empty"
    raw["observations"][1]["ask_state"] = "empty"
    raw["observations"][2].update(
        best_bid=99.0, bid_state="observed", best_ask=101.0, ask_state="observed"
    )
    export = seal_export(ExportPayloadV2.model_validate_json(json.dumps(raw)))
    output = tmp_path / "blind"
    review_reference(export, output)
    (output / "plotly.min.js").unlink()
    page = browser.new_page(offline=True)
    try:
        page.goto((output / "index.html").as_uri())
        page.get_by_text("Observed prices by step").click()
        rows = page.locator("#price-rows tr")
        expect(rows.locator("td:nth-last-child(2)")).to_have_text(
            ["empty", "unknown", "99", "unknown"]
        )
        expect(rows.locator("td:last-child")).to_have_text(["unknown", "empty", "101", "unknown"])
    finally:
        page.close()


def test_analysis_preview_keeps_units_intervals_and_download_without_runtime(
    browser: Any, tmp_path: Path
) -> None:
    from playwright.sync_api import expect
    from test_analysis_report import digest, report_inputs

    from regimex.application.report import render_analysis_report
    from regimex.web.report_runtime import preview_html

    export, result = report_inputs()
    target = tmp_path / "preview.html"
    target.write_bytes(
        preview_html(render_analysis_report(export, result, result_sha256=digest(result)).html)
    )
    page = browser.new_page(offline=True)
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    try:
        page.goto(target.as_uri())
        expect(page.locator("#plot-error")).to_be_visible()
        page.get_by_role("button", name="Inspect B/Q steps [2, 4)", exact=True).click()
        rows = page.locator("#values-body tr")
        expect(rows).to_have_count(export.time_grid.step_count)
        assert rows.nth(2).locator("th").inner_text() == "2"
        assert rows.nth(2).get_by_role("cell").last.inner_text() == str(
            result.sequences[1].probabilities[2][-1]
        ).removesuffix(".0")
        assert page.locator("#values-caption").inner_text().startswith("B/Q")
        assert page.locator("#quotes").is_disabled()
        assert page.locator("#reset").is_disabled()
        page.locator("#instrument").select_option(index=1)
        assert "volume: B" in page.locator("#units").inner_text()
        assert page.locator("tr[data-start]").count() > 0
        page.locator("#trend-pauses").click()
        with page.expect_download() as downloaded:
            page.locator("#download").click()
        assert (
            downloaded.value.suggested_filename == f"regimex-report-data-{result.analysis_id}.json"
        )
        assert not errors
    finally:
        page.close()


def test_saved_analysis_values_are_paged_and_follow_interval_selection(
    browser: Any, tmp_path: Path
) -> None:
    from playwright.sync_api import expect
    from test_analysis_report import digest, report_inputs

    from regimex.application.report import render_analysis_report
    from regimex.web.report_runtime import preview_html

    export, result = report_inputs(steps=108)
    report = render_analysis_report(export, result, result_sha256=digest(result))
    target = tmp_path / "offline-preview.html"
    target.write_bytes(preview_html(report.html))
    page = browser.new_page(offline=True)
    try:
        page.goto(target.as_uri())
        details = page.locator("#observation-values")
        rows = details.locator("tbody tr")
        expect(rows).to_have_count(0)
        details.locator("summary").click()
        expect(rows).to_have_count(50)
        details.get_by_role("button", name="Next steps").click()
        expect(rows.first.locator("th")).to_have_text("50")
        details.get_by_role("button", name="Next steps").click()
        expect(rows).to_have_count(8)
        expect(rows.last.locator("th")).to_have_text("107")
        expect(details.get_by_role("button", name="Previous steps")).to_be_focused()
        page.get_by_role("button", name="Inspect B/Q steps [2, 4)", exact=True).click()
        expect(rows.first.locator("th")).to_have_text("0")
        assert page.locator("#values-caption").inner_text().startswith("B/Q")
        details.locator("summary").click()
        expect(rows).to_have_count(0)
    finally:
        page.close()


def test_observation_page_tracks_chart_intervals_and_instrument_changes(
    browser: Any, tmp_path: Path
) -> None:
    from playwright.sync_api import expect
    from test_analysis_report import digest, report_inputs

    from regimex.application.report import render_analysis_report

    export, result = report_inputs(steps=108)
    target = tmp_path / "analysis.html"
    target.write_bytes(render_analysis_report(export, result, result_sha256=digest(result)).html)
    page = browser.new_page(offline=True)
    try:
        page.goto(target.as_uri())
        page.locator("#probability .main-svg").first.wait_for()
        details = page.locator("#observation-values")
        first_step = details.locator("tbody th").first
        page.get_by_role("button", name="Inspect A/Q steps [102, 104)").click()
        assert not details.evaluate("node => node.open")
        details.locator("summary").click()
        expect(first_step).to_have_text("100")
        page.get_by_role("combobox", name="Instrument").select_option("B/Q")
        expect(details.locator("caption")).to_contain_text("B/Q")
        expect(first_step).to_have_text("100")
        page.get_by_role("button", name="Inspect A/Q steps [74, 76)").click()
        expect(details.locator("caption")).to_contain_text("A/Q")
        expect(first_step).to_have_text("50")
        assert page.locator("#price").evaluate("node => node.layout.xaxis.range") == [137, 138]
        page.get_by_role("button", name="Inspect A/Q steps [0, 2)").click()
        expect(first_step).to_have_text("0")
    finally:
        page.close()

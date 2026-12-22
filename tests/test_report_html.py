"""The offline document must contain the same bytes covered by its script policy."""

import base64
import hashlib
import html
import json
import re
from pathlib import Path

import pytest

from regimex import plotly_assets
from regimex.application import report_html
from regimex.canonical_json import json_bytes, json_fragment, object_chunks
from regimex.infrastructure.object_store import ObjectCapacityError, ObjectIntegrityError
from regimex.model_registry import RegistryError
from regimex.report_licenses import license_notices


def test_nested_chunks_preserve_canonical_key_order_and_scalar_spelling() -> None:
    rows = [[-0.0, 1e-100, None], [True, 123, "東京"]]
    key = 'key "☼"'
    expected = {"z": rows, key: {"data": rows, "a": []}, "a": True}
    encoded_rows = json_fragment(rows)
    nested = object_chunks({"data": encoded_rows, "a": b"[]"})
    pieces = tuple(object_chunks({"z": encoded_rows, key: nested, "a": b"true"}))
    assert b"".join(pieces) == json_fragment(expected)
    assert sum(piece is encoded_rows for piece in pieces) == 2
    assert b"".join(object_chunks({})) == b"{}"


def test_basic_runtime_binds_the_package_and_rejects_unsafe_inline_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    metadata = tmp_path / "package.json"
    metadata.write_text('{"name":"plotly.js-basic-dist-min","version":"4.2.0"}')
    (tmp_path / "LICENSE").write_text("The chart library notice")
    script = tmp_path / "plotly-basic.min.js"
    script.write_bytes(b"/* sample */")
    basic = plotly_assets.basic_runtime(tmp_path)
    assert basic.version == "plotly.js-basic/4.2.0"
    assert basic.license_text == "The chart library notice"
    assert basic.digest == hashlib.sha256(script.read_bytes()).hexdigest()
    assert (
        basic.integrity
        == "sha256-" + base64.b64encode(hashlib.sha256(script.read_bytes()).digest()).decode()
    )
    metadata.write_text('{"name":"another-library","version":"4.2.0"}')
    with pytest.raises(ValueError, match="distribution metadata"):
        plotly_assets.basic_runtime(tmp_path)

    unsafe = plotly_assets.PlotRuntime(b"</sCript>", "example")
    monkeypatch.setattr(plotly_assets, "plot_runtime", lambda: unsafe)
    with pytest.raises(ObjectIntegrityError, match="HTML delimiter"):
        report_html.plotly_runtime()
    with pytest.raises(RegistryError, match="HTML comment"):
        license_notices(include_plotly=True, plotly_license="unsafe -->")


def comparison() -> bytes:
    return report_html.render_document(
        "analysis-comparison.html",
        payload=json_bytes({"name": "</script> & @@SCRIPT@@"}),
        script="const title = '東京';",
        css="body {}",
        sections={"@@FIRST@@": "A", "@@SECOND@@": "B", "@@RUN@@": "Run @@PAYLOAD@@"},
    )


def test_report_substitutes_once_and_hashes_the_final_escaped_script_bytes() -> None:
    document = comparison()
    assert b"Run @@PAYLOAD@@" in document
    data, script = re.findall(rb"<script[^>]*>(.*?)</script>", document, re.S)
    assert json.loads(data) == {"name": "</script> & @@SCRIPT@@"}
    assert not any(token in data for token in (b"<", b">", b"&"))
    assert script.decode() == "const title = '東京';"
    policy = re.search(rb'http-equiv="Content-Security-Policy" content="([^"]+)"', document)
    assert policy
    hashes = re.findall(r"'sha256-([^']+)'", html.unescape(policy[1].decode()))
    assert [base64.b64decode(value) for value in hashes] == [
        hashlib.sha256(block).digest() for block in (data, script)
    ]


def test_report_limit_counts_utf8_bytes_and_template_text(monkeypatch: pytest.MonkeyPatch) -> None:
    expected = comparison()
    monkeypatch.setattr(report_html, "MAX_REPORT_BYTES", len(expected))
    assert comparison() == expected
    monkeypatch.setattr(report_html, "MAX_REPORT_BYTES", len(expected) - 1)
    with pytest.raises(ObjectCapacityError):
        comparison()

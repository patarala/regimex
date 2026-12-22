"""Assemble the two self-contained service reports from their exact script bytes."""

import base64
import hashlib
import html
import re
from collections.abc import Mapping
from functools import cache

from regimex import plotly_assets
from regimex.infrastructure.object_store import ObjectCapacityError, ObjectIntegrityError
from regimex.model_registry import RegistryError
from regimex.report_assets import report_assets
from regimex.report_contracts import MAX_REPORT_BYTES
from regimex.report_licenses import license_notices


def _hash_source(script: bytes) -> str:
    digest = hashlib.sha256(script).digest()
    return "'sha256-" + base64.b64encode(digest).decode("ascii") + "'"


@cache
def _check_script(script: bytes) -> None:
    if b"</script" in script.lower():
        raise ObjectIntegrityError("embedded plotting runtime contains an unsafe HTML delimiter")


def plotly_runtime() -> plotly_assets.PlotRuntime:
    runtime = plotly_assets.plot_runtime()
    if runtime is None or not runtime.version:
        raise RegistryError("The analysis worker requires the visualization extra.")
    _check_script(runtime.script)
    return runtime


def _assemble(template: bytes, assets: Mapping[bytes, bytes]) -> bytes:
    # Scan only the template. User identifiers can contain template tokens.
    parts = []
    start = 0
    for match in re.finditer(rb"@@[A-Z_]+@@", template):
        parts.append(template[start : match.start()])
        parts.append(assets[match[0]])
        start = match.end()
    parts.append(template[start:])
    if sum(map(len, parts)) > MAX_REPORT_BYTES:
        raise ObjectCapacityError("the complete offline report exceeds its 16 MiB object limit")
    return b"".join(parts)


def render_document(
    template: str,
    *,
    payload: bytes,
    script: str,
    css: str,
    sections: Mapping[str, str],
    plotly: plotly_assets.PlotRuntime | None = None,
) -> bytes:
    """Insert escaped HTML sections and canonical JSON under a hash-bound script policy."""
    # The HTML parser recognizes a closing script tag even in inert JSON.
    payload = payload.replace(b"<", rb"\u003c").replace(b">", rb"\u003e").replace(b"&", rb"\u0026")
    javascript = script.encode("utf-8")
    sources = [_hash_source(payload), _hash_source(javascript)]
    images = "data:"
    assets = {name.encode("ascii"): value.encode("utf-8") for name, value in sections.items()}
    if plotly is not None:
        sources.insert(0, f"'{plotly.integrity}'")
        assets[b"@@PLOTLY@@"] = plotly.script
        images += " blob:"
    csp = (
        "default-src 'none'; base-uri 'none'; form-action 'none'; connect-src 'none'; "
        f"img-src {images}; style-src 'unsafe-inline'; script-src " + " ".join(sources)
    )
    assets[b"@@CSP@@"] = html.escape(csp, quote=True).encode("ascii")
    assets[b"@@CSS@@"] = css.encode("utf-8")
    assets[b"@@PAYLOAD@@"] = payload
    assets[b"@@SCRIPT@@"] = javascript
    assets[b"@@LICENSES@@"] = license_notices(
        include_plotly=plotly is not None,
        plotly_license=plotly.license_text if plotly else None,
    ).encode("utf-8")
    return _assemble(report_assets(template).encode("utf-8"), assets)

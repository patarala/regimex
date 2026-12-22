"""Share the installed plotting runtime across sandboxed analysis previews."""

from collections.abc import Iterator

from regimex import plotly_assets


def available_runtimes() -> Iterator[plotly_assets.PlotRuntime]:
    """Try the current writer first and read the earlier full bundle only on a miss."""
    current = None
    for load in (plotly_assets.plot_runtime, plotly_assets.full_runtime):
        try:
            runtime = load()
        except OSError, ValueError:
            # Sharing is optional. A damaged installation can still serve the
            # other library or leave the original script inside the document.
            continue
        if runtime is not None and runtime is not current:
            yield runtime
            current = runtime


def preview_html(document: bytes) -> bytes:
    opening = b'\n<script id="plotly-runtime">'
    start = document.find(opening)
    shared = start >= 0
    if not shared:
        # Older reports expect Plotly to be available synchronously.
        opening = b"\n<script>"
        start = document.find(opening)
    if start < 0:
        return document
    body = start + len(opening)
    for runtime in available_runtimes():
        end = body + len(runtime.script)
        if document.startswith(runtime.script, body) and document.startswith(b"</script>", end):
            break
    else:
        # Keep a report with a different renderer/runtime entirely self-contained.
        return document
    tag = (
        f'<script src="/assets/plotly/{runtime.digest}.js" '
        f'integrity="{runtime.integrity}" crossorigin="anonymous"></script>'
    ).encode("ascii")
    if shared:
        tag = b'<template id="plotly-runtime">' + tag + b"</template>"
    source = memoryview(document)
    return b"".join((source[:start], b"\n", tag, source[end + len(b"</script>") :]))

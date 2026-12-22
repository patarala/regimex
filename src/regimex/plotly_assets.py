"""Plotting code shared by the report writer and the sandboxed preview."""

import base64
import hashlib
import json
import re
from dataclasses import dataclass, field
from functools import cache
from importlib.metadata import PackageNotFoundError, distribution
from importlib.resources import files
from importlib.resources.abc import Traversable


@dataclass(frozen=True, slots=True)
class PlotRuntime:
    script: bytes = field(repr=False)
    version: str
    license_text: str | None = field(default=None, repr=False)
    digest: str = field(init=False)
    integrity: str = field(init=False)

    def __post_init__(self) -> None:
        digest = hashlib.sha256(self.script)
        integrity = "sha256-" + base64.b64encode(digest.digest()).decode("ascii")
        object.__setattr__(self, "digest", digest.hexdigest())
        object.__setattr__(self, "integrity", integrity)


def basic_runtime(directory: Traversable) -> PlotRuntime:
    """Read the three assets copied together from the locked browser build."""
    package = json.loads(directory.joinpath("package.json").read_bytes())
    if not isinstance(package, dict):
        raise ValueError("Invalid Plotly Basic distribution metadata")
    version = package.get("version")
    if (
        package.get("name") != "plotly.js-basic-dist-min"
        or not isinstance(version, str)
        or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version)
    ):
        raise ValueError("Invalid Plotly Basic distribution metadata")
    script = directory.joinpath("plotly-basic.min.js").read_bytes()
    notice = directory.joinpath("LICENSE").read_text(encoding="utf-8")
    if not script or not notice.strip():
        raise ValueError("Incomplete Plotly Basic distribution")
    return PlotRuntime(script, f"plotly.js-basic/{version}", notice)


@cache
def full_runtime() -> PlotRuntime | None:
    """The API also serves the full library used by source builds and older reports."""
    bundled = files("regimex").joinpath("web", "vendor", "plotly.min.js")
    if bundled.is_file():
        # The static compatibility copy only serves existing previews.
        return PlotRuntime(bundled.read_bytes(), "")
    try:
        installed = distribution("plotly")
        script = installed.locate_file("plotly/package_data/plotly.min.js").read_bytes()
    except PackageNotFoundError, FileNotFoundError:
        return None
    return PlotRuntime(script, installed.version)


@cache
def plot_runtime() -> PlotRuntime | None:
    vendor = files("regimex").joinpath("web", "vendor", "basic")
    return basic_runtime(vendor) if vendor.is_dir() else full_runtime()

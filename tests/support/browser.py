"""Run each browser test module with isolated Playwright contexts."""

import importlib
import json
import os
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture(scope="module")
def browser() -> Iterator[Any]:
    required = os.environ.get("REGIMEX_REQUIRE_BROWSER_TESTS") == "1"
    playwright = (
        importlib.import_module("playwright.sync_api")
        if required
        else pytest.importorskip("playwright.sync_api")
    )
    with playwright.sync_playwright() as driver:
        executable = os.environ.get("REGIMEX_TEST_CHROMIUM")
        if not required and executable is None:
            executable = shutil.which("chromium") or driver.chromium.executable_path
        if not required and executable is not None and not Path(executable).is_file():
            pytest.skip("Install Chromium to run browser tests")
        # Headless Shell can crash a renderer when a native link opens a second tab.
        instance = driver.chromium.launch(
            executable_path=executable, channel="chromium" if executable is None else None
        )
        try:
            yield instance
        finally:
            instance.close()


def allow_late_response(page: Any, url_fragment: str) -> None:
    """Let the first matching fetch deliver its response despite cancellation."""
    page.add_init_script(
        """(() => {
            const original = window.fetch;
            let first = true;
            window.fetch = (url, options) => {
                if (first && String(url).includes(MATCH)) {
                    first = false;
                    window.lateRequestSignal = options.signal;
                    return original(url, {...options, signal: undefined});
                }
                return original(url, options);
            };
        })();""".replace("MATCH", json.dumps(url_fragment))
    )

"""Shared API responses for workspace browser tests."""

import mimetypes
import os
from collections.abc import Iterator, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from email.utils import formatdate
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit
from uuid import UUID

import pytest

import regimex
from regimex.model_registry import (
    baseline_descriptor,
    segment_moe_descriptor,
    tcn_descriptor,
)
from support.tcp_server import tcp_server

ASSETS = Path(regimex.__file__).parent / "web"
BUNDLE = (
    Path(os.environ["REGIMEX_TEST_WEB_BUNDLE"]) if "REGIMEX_TEST_WEB_BUNDLE" in os.environ else None
)
ORIGIN = "https://regimex.test"
RUN_ID = str(UUID(int=1))
EVALUATION_ID = str(UUID(int=2))
PUBLICATION_ID = str(UUID(int=3))
CANDIDATE = "desk/../tcn+v1"
PREVIOUS = "model-already-active"
TRAINING_POLL_MS = 2500
TCN = tcn_descriptor().describe().model_dump(mode="json")
BASELINE = baseline_descriptor().describe().model_dump(mode="json")
POLICY = {**TCN["default_training_policy"], "epochs": 2, "seeds": [11, 23]}
SPEC = {
    "dataset_id": "development",
    "architecture_id": "tcn",
    "labels_reference_set_id": "training-labels",
    "validation_reference_set_id": "validation-labels",
    "benchmark_selection_id": "selection-v1",
    "parameters": {},
    "policy": POLICY,
}


def browser_session(
    owner_id: str = "operator", role: str = "admin", *, csrf_token: str = "test"
) -> dict[str, object]:
    return {
        "principal": {"owner_id": owner_id, "role": role},
        "csrf_token": csrf_token,
        "expires_at": (datetime.now(UTC) + timedelta(hours=1)).isoformat(),
    }


def pause_workspace_clock(page: Any) -> None:
    """Freeze browser timers before navigation so HTTP and assertions can finish between polls."""
    page.clock.install()
    page.clock.pause_at(datetime.now(UTC) + timedelta(minutes=1))


def copy_run(original: dict[str, Any], run_id: str, **fields: Any) -> dict[str, Any]:
    """Give a second run and its underlying operation the same new identity."""
    record = deepcopy(original)
    record.update(run_id=run_id, **fields)
    record["job"].update(operation_id=run_id, resource_id=run_id)
    return record


def completed_run(run_id: str, kind: str) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "display_name": None,
        "name_revision": 0,
        "job": {
            "operation_id": run_id,
            "resource_id": run_id,
            "created_at": "2026-01-01T12:00:00Z",
            "kind": kind,
            "state": "succeeded",
        },
        "training": {**SPEC, "model_version_id": CANDIDATE} if kind == "training" else None,
    }


def evaluation_report() -> dict[str, Any]:
    return {
        "evaluation_version": "2.4",
        "scope": "fixed_model_validation",
        "segment_macro_f1": 0.6,
        "point_macro_f1": 0.8,
        "experiment_count": 3,
        "instrument_sequence_count": 5,
        "reference_kind": "automatic",
        "point_metrics": {"defined": True},
        "segment_metrics": {
            "iou_threshold": 0.5,
            "class_names": ["sideways", "growth", "decline"],
            "per_class": {
                "sideways": {"support": 3, "predicted": 2, "matched": 2, "f1": 0.8},
                "growth": {"support": 1, "predicted": 1, "matched": 1, "f1": 1.0},
                "decline": {"support": 1, "predicted": 0, "matched": 0, "f1": 0.0},
            },
        },
    }


class TrainingAPI:
    def __init__(
        self,
        role: str = "admin",
        *,
        experiments: Sequence[dict[str, Any]] = (),
        models: dict[str, Any] | None = None,
    ) -> None:
        self.experiments = list(experiments)
        self.models = models
        self.deletions: list[dict[str, Any]] = []
        self.run = completed_run(RUN_ID, "training")
        self.runs: list[dict[str, Any]] = []
        self.actions: list[dict[str, Any]] = []
        self.posts: list[tuple[str, dict[str, Any], str]] = []
        self.archive_requests: list[dict[str, Any]] = []
        self.drop_first_training_response = False
        self.cancellations: list[str] = []
        self.publications = [PREVIOUS]
        self.pages: list[str] = []
        self.attempts: list[dict[str, Any]] = []
        self.progress_rows: list[dict[str, Any]] = []
        self.progress_kind = "epochs"
        self.progress_page_size = 512
        self.role = role
        self.benchmarks = {"development": ["selection-v1"]}
        self.metrics: dict[str, Any] = {
            "model_version_id": CANDIDATE,
            "selected_seed": 23,
            "validation_segment_macro_f1": 0.72,
            "history": {
                "epochs": [
                    {
                        "seed": 11,
                        "epoch": 1,
                        "training_loss": 0.91,
                        "validation_segment_macro_f1": 0.65,
                    },
                    {
                        "seed": 23,
                        "epoch": 1,
                        "training_loss": 0.56,
                        "validation_segment_macro_f1": 0.72,
                    },
                ]
            },
        }

    @property
    def active_model(self) -> str:
        return self.publications[-1]

    @active_model.setter
    def active_model(self, version: str) -> None:
        self.publications.append(version)

    def dispatch(self, route: Any) -> None:
        url = urlsplit(route.request.url)
        if url.path.split("/", 2)[1] in {"", "training", "connections"}:
            route.fulfill(path=ASSETS / "index.html", content_type="text/html")
            return
        if url.path.startswith("/assets/"):
            asset = ASSETS / Path(url.path).name
            if BUNDLE is not None and (BUNDLE / asset.name).is_file():
                asset = BUNDLE / asset.name
            route.fulfill(path=asset, content_type=mimetypes.guess_type(asset)[0])
            return
        path = url.path.removeprefix("/api/v1/")
        self.pages.append(path)
        if route.request.method == "POST":
            self.post(route, path)
            return
        if path == "training-runs/archive" and route.request.method == "PATCH":
            assert route.request.headers["x-csrf-token"] == "test"
            body = route.request.post_data_json
            self.archive_requests.append(body)
            for row in self.runs:
                if row["run_id"] in body["run_ids"]:
                    assert row["job"]["state"] in {"succeeded", "failed", "cancelled"}
                    row["archived_at"] = "2026-02-01T12:00:00Z" if body["archived"] else None
            route.fulfill(status=204)
            return
        # A browser with a simulated clock still receives the server's time.
        route.fulfill(json=self.read(path, url.query), headers={"Date": formatdate(usegmt=True)})

    def read(self, path: str, query: str) -> object:
        if path == "session":
            session = browser_session(role=self.role)
            if parse_qs(query).get("include") == ["workspace"]:
                session["workspace"] = self.read("workspace", "")
            return session
        if path == "workspace":
            return {
                "experiments": self.read("experiments", "limit=21&offset=0"),
                "models": self.read("models", "published_only=true&limit=51&offset=0"),
                "storage": self.read("storage", ""),
                "deletions": self.read("deletions", "limit=21&offset=0"),
            }
        if path in {"experiments", "models", "deletions"}:
            params = parse_qs(query)
            offset = int(params.get("offset", ["0"])[0])
            limit = int(params.get("limit", ["100"])[0])
            if path == "models":
                data = self.models or {
                    "active_model_version_id": self.active_model,
                    "items": [
                        {"model_version_id": version} for version in sorted(set(self.publications))
                    ],
                }
            else:
                data = {"items": self.experiments if path == "experiments" else self.deletions}
            return {
                **data,
                "items": data["items"][offset : offset + limit],
                "offset": offset,
                "limit": limit,
            }
        if path == "training-runs":
            params = parse_qs(query)
            start = int(params["offset"][0])
            limit = int(params["limit"][0])
            view = params["archive"][0]
            query = params.get("q", [""])[0].casefold()
            rows = [
                row
                for row in self.runs
                if view == "all" or bool(row.get("archived_at")) == (view == "archived")
                if not query or query in (row.get("display_name") or "").casefold()
            ]
            return {"items": rows[start : start + limit]}
        if path.startswith("training-runs/") and path.count("/") == 1:
            run_id = path.split("/")[1]
            row = (
                self.run
                if run_id == RUN_ID
                else next(r for r in self.runs if r["run_id"] == run_id)
            )
            return row
        if path == f"training-runs/{RUN_ID}/attempts":
            return self.attempts
        if path == f"training-runs/{RUN_ID}/progress":
            params = parse_qs(query)
            attempt = self.run["job"]["attempt"]
            start = int(params["after"][0]) if int(params["attempt"][0]) == attempt else 0
            end = min(start + self.progress_page_size, len(self.progress_rows))
            rows = self.progress_rows[start:end]
            return {
                "attempt": attempt,
                "cursor": end,
                "has_more": end < len(self.progress_rows),
                "history": {self.progress_kind: rows} if rows else {},
            }
        if path.endswith("/validation-comparison"):
            return {"status": "missing_evaluation"}
        if path.endswith("/validation-score"):
            run = next(
                row
                for row in self.runs
                if path == f"training-runs/{row['run_id']}/validation-score"
            )
            return {
                "model_version_id": run["training"]["model_version_id"],
                "validation_segment_macro_f1": run.get("output", {}).get(
                    "validation_segment_macro_f1", 0.72
                ),
            }
        if path.endswith("/metrics") and path != f"training-runs/{RUN_ID}/metrics":
            for row in self.runs:
                if path == f"training-runs/{row['run_id']}/metrics":
                    return {
                        "model_version_id": row["training"]["model_version_id"],
                        "history": None,
                    }
        if path.endswith("/actions") and any(
            path == f"training-runs/{row['run_id']}/actions" and row["run_id"] != RUN_ID
            for row in self.runs
        ):
            return {"items": []}
        if path == "training-options/benchmarks":
            dataset = parse_qs(query)["dataset_id"][0]
            return {"benchmark_ids": self.benchmarks[dataset]}
        if path == "reference-sets":
            dataset = parse_qs(query)["dataset_id"][0]
            assert dataset in self.benchmarks
            if dataset == "development":
                train_ref, validation_ref = "training-labels", "validation-labels"
            else:
                train_ref, validation_ref = f"{dataset}-train", f"{dataset}-validation"
            return {
                "items": [
                    {
                        "reference_set_id": name,
                        "dataset_id": dataset,
                        "partition": partition,
                        "kind": "automatic",
                        "current_training_profile": compatible,
                    }
                    for name, partition, compatible in (
                        ("other-profile", "train", False),
                        (train_ref, "train", True),
                        (validation_ref, "validation", True),
                        ("final-labels", "test", True),
                    )
                ]
            }
        if path == "datasets":
            assert parse_qs(query)["development_only"] == ["true"]
        resources = {
            "benchmarks": {
                "binding": {
                    "benchmark_id": parse_qs(query).get("benchmark_id", ["selection-v1"])[0],
                    "owner_id": "operator",
                    "partition": "test",
                },
                "reservation": {
                    "benchmark_id": parse_qs(query).get("benchmark_id", ["selection-v1"])[0],
                    "selection_started_at": "2026-01-01",
                    "opened_at": None,
                },
                "frozen_choice": None,
            },
            "storage": {
                "used_bytes": 0,
                "reserved_bytes": 0,
                "available_bytes": 1024,
                "limit_bytes": 1024,
            },
            "datasets": {
                "items": [
                    {"dataset_id": dataset, "partitions": {"train": 4, "validation": 2}}
                    for dataset in self.benchmarks
                ]
            },
            "architectures": {
                "max_training_group_size": 4,
                "warm_inference_architectures": ["tcn", "baseline", "segment-moe"],
                "items": [
                    {**TCN, "architecture_id": "metadata-only", "executable": False},
                    {**TCN, "default_training_policy": POLICY},
                    BASELINE,
                    segment_moe_descriptor().describe().model_dump(mode="json"),
                    {**TCN, "architecture_id": "worker-verified", "executable": True},
                ],
            },
            f"training-runs/{RUN_ID}/actions": {"items": self.actions},
            f"training-runs/{RUN_ID}/metrics": self.metrics,
            f"evaluations/{EVALUATION_ID}/result": evaluation_report(),
        }
        return resources[path]

    def post(self, route: Any, path: str) -> None:
        request = route.request
        assert request.headers["x-csrf-token"] == "test"
        if path == f"jobs/{RUN_ID}/cancel":
            self.cancellations.append(path)
            self.run["job"]["state"] = "cancelled"
            route.fulfill(json=self.run["job"])
            return
        key = request.headers["idempotency-key"]
        assert UUID(key).version == 4
        self.posts.append((path, request.post_data_json, key))
        if path == "training-runs":
            if len(self.posts) == 1:
                training = request.post_data_json.copy()
                self.run["job"]["launch_source"] = {"channel": "web"}
                self.run["display_name"] = training.pop("display_name", None)
                self.run["training"].update(training)
                self.runs.append(self.run)
                if self.drop_first_training_response:
                    # The server accepted the run, but the response never reached the browser.
                    route.abort("connectionreset")
                    return
            result = self.run
        elif path == "evaluations":
            result = completed_run(EVALUATION_ID, "evaluation")
            self.actions.append(result)
        else:
            assert path == "models/publish"
            assert parse_qs(urlsplit(request.url).query) == {"model_version_id": [CANDIDATE]}
            result = completed_run(PUBLICATION_ID, "publication")
            self.actions.append(result)
            self.active_model = CANDIDATE
        route.fulfill(status=202, json=result)


@dataclass
class LiveWorkspace:
    origin: str
    api: TrainingAPI = field(default_factory=TrainingAPI)
    responses: dict[str, object] = field(default_factory=dict)


@pytest.fixture
def live_workspace() -> Iterator[LiveWorkspace]:
    """New tabs can request the document and session before Playwright attaches."""
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse

    from regimex.web import install_web_routes

    app = FastAPI()
    install_web_routes(app, session_cookie="test_session")

    @app.get("/api/v1/{path:path}")
    async def read(request: Request, path: str) -> JSONResponse:
        if request.url.path in workspace.responses:
            return JSONResponse(workspace.responses[request.url.path])
        return JSONResponse(workspace.api.read(path, request.url.query))

    with tcp_server(lambda _: app) as server:
        workspace = LiveWorkspace(server.origin)
        yield workspace

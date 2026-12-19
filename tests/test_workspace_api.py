"""The first Analyses visit shares one owner-scoped database snapshot."""

from collections.abc import Iterator
from unittest.mock import patch

import pytest

pytest.importorskip("fastapi", reason="install the service extra")
pytest.importorskip("httpx2", reason="install the service-test group")
pytest.importorskip("psycopg", reason="install the service extra")

from fastapi.testclient import TestClient
from test_api import PersistentAPI, register_metadata, upload
from test_api import persistent_api as persistent_api

from regimex.api import create_app
from regimex.application.deletion import DeletionService
from regimex.history_contracts import WorkspaceLimits
from regimex.infrastructure.deletion_repository import DeletionRepository
from regimex.infrastructure.read_sessions import Connection
from regimex.service_contracts import Forbidden, ModelRecord, Principal


@pytest.fixture
def client(persistent_api: PersistentAPI) -> Iterator[TestClient]:
    api = persistent_api
    deletion = DeletionService(DeletionRepository(api.repository), api.service.store)
    with (
        api.repository.serve_reads(max_size=1),
        TestClient(create_app(api.service, deletion_service=deletion)) as value,
    ):
        yield value


def test_workspace_matches_ordinary_scoped_pages(
    persistent_api: PersistentAPI, client: TestClient
) -> None:
    api = persistent_api
    db = api.repository
    admin = db.authenticate(api.tokens["admin"])
    db.activate_model(admin, register_metadata(api).model_version_id, expected_previous=None)
    register_metadata(api, "not-published")
    snapshot = upload(api)
    upload(api, owner="bob", suffix="-other-owner")
    job = api.client.post(
        "/api/v1/analyses",
        headers={**api.headers(), "Idempotency-Key": "prior"},
        json={"snapshot_id": str(snapshot)},
    )
    assert job.status_code == 202
    assert client.get("/api/v1/workspace").status_code == 401
    assert client.get("/api/v1/workspace", headers=api.headers("integration")).status_code == 403
    with pytest.raises(Forbidden):
        api.service.workspace(db.authenticate(api.tokens["integration"]), WorkspaceLimits())
    for owner in ("alice", "bob", "admin"):
        headers = api.headers(owner)
        response = client.get("/api/v1/workspace", headers=headers)
        assert (
            response.status_code == 200 and response.headers["cache-control"] == "private, no-store"
        )
        assert "not-published" not in response.text
        assert response.json() == {
            panel: client.get("/api/v1/" + path, headers=headers).json()
            for panel, path in {
                "experiments": "experiments?limit=21&offset=0",
                "models": "models?published_only=true&limit=51&offset=0",
                "storage": "storage",
                "deletions": "deletions?limit=21&offset=0",
            }.items()
        }
        assert (str(snapshot) in response.text) == (owner == "alice")
    db.revoke_token(db.authenticate(api.tokens["alice"]).token_id)
    assert client.get("/api/v1/workspace", headers=api.headers()).status_code == 401


def test_workspace_does_not_mix_panels_across_a_publication(
    persistent_api: PersistentAPI, client: TestClient
) -> None:
    api = persistent_api
    db = api.repository
    admin = db.authenticate(api.tokens["admin"])
    previous = register_metadata(api, "previous")
    current = register_metadata(api, "current")
    db.activate_model(admin, previous.model_version_id, expected_previous=None)
    catalog = db.model_catalog_page

    def publish_after_experiments(
        connection: Connection,
        principal: Principal,
        *,
        limit: int,
        offset: int,
        published_only: bool,
    ) -> tuple[tuple[ModelRecord, ...], str | None]:
        db.activate_model(
            admin, current.model_version_id, expected_previous=previous.model_version_id
        )
        return catalog(
            connection, principal, limit=limit, offset=offset, published_only=published_only
        )

    with patch.object(db, "model_catalog_page", side_effect=publish_after_experiments):
        earlier = client.get("/api/v1/workspace", headers=api.headers())
    later = client.get("/api/v1/workspace", headers=api.headers())
    assert earlier.json()["models"]["active_model_version_id"] == previous.model_version_id
    assert later.json()["models"]["active_model_version_id"] == current.model_version_id

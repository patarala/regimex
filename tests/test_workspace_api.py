"""The first Analyses visit shares one owner-scoped database snapshot."""

from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import patch

import pytest

pytest.importorskip("fastapi", reason="install the service extra")
pytest.importorskip("psycopg", reason="install the service extra")

from fastapi.testclient import TestClient
from test_api import PersistentAPI, register_metadata, upload
from test_api import persistent_api as persistent_api

from regimex.api import create_app
from regimex.application.auth import AuthService
from regimex.application.deletion import DeletionService
from regimex.auth_contracts import AuthPolicy
from regimex.history_contracts import WorkspaceLimits
from regimex.infrastructure import read_sessions
from regimex.infrastructure.auth_repository import AuthRepository
from regimex.infrastructure.deletion_repository import DeletionRepository
from regimex.service_contracts import Forbidden, ServiceError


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


def test_workspace_without_deletion_routes_keeps_receipts_private(
    persistent_api: PersistentAPI, client: TestClient
) -> None:
    api = persistent_api
    snapshot = upload(api)
    headers = api.headers()
    plan = client.post(f"/api/v1/experiments/{snapshot}/deletion-preview", headers=headers).json()
    with patch.object(api.service.store, "delete_version", side_effect=OSError):
        pending = client.post(
            f"/api/v1/deletions/{plan['plan_id']}", headers=headers, json={"sha256": plan["sha256"]}
        )
    assert pending.status_code == 202
    visible = client.get("/api/v1/workspace", headers=headers).json()
    assert visible["deletions"]["items"] == [pending.json()]
    partial = {**visible, "deletions": {"items": [], "limit": 21, "offset": 0}}
    assert api.client.get("/api/v1/deletions", headers=headers).status_code == 404
    assert api.client.get("/api/v1/workspace", headers=headers).json() == partial
    assert api.client.get("/api/v1/workspace").status_code == 401
    assert (
        api.client.get("/api/v1/workspace", headers=api.headers("integration")).status_code == 403
    )

    origin = "https://regimex.example"
    auth = AuthService(AuthRepository(api.repository), AuthPolicy(public_origin=origin))
    with TestClient(create_app(api.service, auth_service=auth), base_url=origin) as browser:
        login = browser.post(
            "/api/v1/session", headers={"Origin": origin}, json={"token": api.tokens["alice"]}
        )
        assert login.status_code == 200
        assert (
            browser.get("/").headers["link"] == "</assets/analysis-workspace.js>; rel=modulepreload"
        )
        assert browser.get("/api/v1/session?include=workspace").json() == {
            **login.json(),
            "workspace": partial,
        }


def test_workspace_does_not_mix_panels_across_a_publication(
    persistent_api: PersistentAPI, client: TestClient
) -> None:
    api = persistent_api
    db = api.repository
    admin = db.authenticate(api.tokens["admin"])
    previous = register_metadata(api, "previous")
    current = register_metadata(api, "current")
    db.activate_model(admin, previous.model_version_id, expected_previous=None)
    read_snapshot = read_sessions.read_snapshot

    @contextmanager
    def publish_before_followup(
        connection: read_sessions.Connection,
        *queries: read_sessions.Statement,
    ) -> Iterator[tuple[list[read_sessions.Row], ...]]:
        with read_snapshot(connection, *queries) as rows:
            db.activate_model(
                admin, current.model_version_id, expected_previous=previous.model_version_id
            )
            assert connection.execute("SHOW transaction_read_only").fetchone() == ("on",)
            _, active = db.model_catalog_query(admin, limit=1, offset=0, published_only=True).fetch(
                connection
            )
            assert active == previous.model_version_id
            yield rows

    with patch.object(read_sessions, "read_snapshot", side_effect=publish_before_followup):
        earlier = client.get("/api/v1/workspace", headers=api.headers())
    later = client.get("/api/v1/workspace", headers=api.headers())
    assert earlier.json()["models"]["active_model_version_id"] == previous.model_version_id
    assert later.json()["models"]["active_model_version_id"] == current.model_version_id


def test_workspace_binds_owner_as_data_across_panels(
    persistent_api: PersistentAPI, client: TestClient
) -> None:
    api = persistent_api
    owner = "D'Arcy · 100% (東京)"
    api.tokens[owner] = api.repository.create_token(owner, "user")
    upload(api, owner="alice")
    own = upload(api, owner=owner, suffix="-personal")
    response = client.get("/api/v1/workspace", headers=api.headers(owner))
    assert response.status_code == 200
    panels = response.json()
    assert [row["snapshot_id"] for row in panels["experiments"]["items"]] == [str(own)]
    assert panels["storage"] == client.get("/api/v1/storage", headers=api.headers(owner)).json()


def test_restoring_a_session_checks_the_cookie_once_for_all_panels(
    persistent_api: PersistentAPI,
) -> None:
    api = persistent_api
    own = upload(api)
    other = upload(api, owner="bob", suffix="-other-owner")
    origin = "https://regimex.example"
    auth = AuthService(AuthRepository(api.repository), AuthPolicy(public_origin=origin))
    deletion = DeletionService(DeletionRepository(api.repository), api.service.store)
    app = create_app(api.service, auth_service=auth, deletion_service=deletion)
    session = "/api/v1/session"
    combined = session + "?include=workspace"
    with api.repository.serve_reads(max_size=1), TestClient(app, base_url=origin) as browser:
        with patch.object(api.service, "workspace") as read:
            anonymous = browser.get(combined)
            assert anonymous.status_code == 401 and "set-cookie" not in anonymous.headers
            assert browser.get(combined, headers=api.headers()).status_code == 401
            login = browser.post(
                session, headers={"Origin": origin}, json={"token": api.tokens["alice"]}
            )
            assert login.status_code == 200 and "workspace" not in login.json()
            assert browser.get(session).json() == login.json()
            assert browser.get(combined, headers=api.headers()).status_code == 400
            assert (
                browser.get(combined, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
            )
            assert browser.get(session + "?include=unknown").status_code == 422
            read.assert_not_called()
        with (
            patch.object(
                auth.repository, "open_session", wraps=auth.repository.open_session
            ) as authenticate,
            patch.object(
                read_sessions, "require_ready", wraps=read_sessions.require_ready
            ) as borrow,
        ):
            response = browser.get(combined)
            authenticate.assert_called_once()
            borrow.assert_called_once()
        assert response.status_code == 200
        assert response.headers["cache-control"] == "private, no-store"
        assert "set-cookie" not in response.headers
        restored = response.json()
        assert restored.pop("workspace") == browser.get("/api/v1/workspace").json()
        assert restored == login.json()
        assert str(own) in response.text and str(other) not in response.text
        api.repository.revoke_token(api.repository.authenticate(api.tokens["alice"]).token_id)
        with patch.object(api.service, "workspace") as read:
            revoked = browser.get(combined)
            assert revoked.status_code == 401 and "workspace" not in revoked.json()
            assert "set-cookie" not in revoked.headers
            assert browser.get(combined).status_code == 401
            read.assert_not_called()


def test_restore_starting_after_login_withholds_panels_on_the_same_connection(
    persistent_api: PersistentAPI,
) -> None:
    api = persistent_api
    origin = "https://regimex.example"
    db = api.repository
    auth = AuthService(AuthRepository(db), AuthPolicy(public_origin=origin))
    app = create_app(api.service, auth_service=auth)
    session = "/api/v1/session"
    read_snapshot = read_sessions.read_snapshot

    with (
        db.connection() as operator,
        db.serve_reads(max_size=1),
        TestClient(app, base_url=origin) as browser,
    ):
        operator.autocommit = True
        login = browser.post(
            session, headers={"Origin": origin}, json={"token": api.tokens["alice"]}
        )
        assert login.status_code == 200

        @contextmanager
        def start_restore(
            connection: read_sessions.Connection,
            *queries: read_sessions.Statement,
        ) -> Iterator[tuple[list[read_sessions.Row], ...]]:
            operator.execute("DELETE FROM regimex_restore_state")
            with read_snapshot(connection, *queries) as rows:
                yield rows

        with patch.object(read_sessions, "read_snapshot", side_effect=start_restore):
            response = browser.get(session + "?include=workspace")
        assert response.status_code == 200
        assert response.json() == {**login.json(), "workspace": None}
        assert browser.get(session).status_code == 503
        operator.execute("INSERT INTO regimex_restore_state(singleton,ready) VALUES(true,true)")
        assert browser.get(session + "?include=workspace").json()["workspace"] is not None


def test_panel_failures_leave_the_verified_browser_session_available(
    persistent_api: PersistentAPI, caplog: pytest.LogCaptureFixture
) -> None:
    api = persistent_api
    origin = "https://regimex.example"
    auth = AuthService(AuthRepository(api.repository), AuthPolicy(public_origin=origin))
    deletion = DeletionService(DeletionRepository(api.repository), api.service.store)
    app = create_app(api.service, auth_service=auth, deletion_service=deletion)
    session = "/api/v1/session"

    class Busy(ServiceError):
        retry_after_seconds = 7

    with TestClient(app, base_url=origin) as browser:
        expected = browser.post(
            session, headers={"Origin": origin}, json={"token": api.tokens["alice"]}
        ).json()
        for failure, extra in (
            (OSError("private diagnostic"), {}),
            (
                Busy("capacity_limit", "private diagnostic", 503),
                {"workspace_retry_after_seconds": 7},
            ),
        ):
            with patch.object(api.service, "workspace", side_effect=failure) as read:
                response = browser.get(session + "?include=workspace")
                assert response.status_code == 200 and "set-cookie" not in response.headers
                assert response.headers["cache-control"] == "private, no-store"
                assert response.json() == {**expected, "workspace": None, **extra}
                assert browser.get(session).json() == expected
                read.assert_called_once()
        assert "private diagnostic" not in caplog.text

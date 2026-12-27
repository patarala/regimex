"""Real PostgreSQL sessions and browser-visible cookie/CSRF behavior."""

import hashlib
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import pytest
from support.postgres import Postgres

pytest.importorskip("psycopg", reason="install the service extra")
pytest.importorskip("alembic", reason="install the service extra")
pytest.importorskip("procrastinate", reason="install the service extra")

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from pydantic import ValidationError

from regimex.application.auth import AuthService
from regimex.auth_api import install_session_routes, request_auth
from regimex.auth_contracts import AuthPolicy, RequestAuth
from regimex.infrastructure.auth_repository import AuthRepository
from regimex.infrastructure.database import DatabaseRepository
from regimex.service_contracts import (
    CapacityExceeded,
    Forbidden,
    Principal,
    ServiceError,
    Unauthorized,
)

ORIGIN = "https://regimex.example"


@dataclass
class AuthContext:
    database: DatabaseRepository
    repository: AuthRepository
    service: AuthService
    principal: Principal
    token: str


@pytest.fixture
def context(postgres: Postgres) -> Iterator[AuthContext]:
    with postgres.database("regimex_auth_") as database:
        principal, token = database.issue_token("browser-owner", "user")
        repository = AuthRepository(database)
        yield AuthContext(
            database,
            repository,
            AuthService(repository, AuthPolicy(public_origin=ORIGIN)),
            principal,
            token,
        )


def request(method: str = "POST", **headers: str) -> RequestAuth:
    return RequestAuth(
        method=method,
        scheme="https",
        authority="regimex.example",
        headers=tuple(
            (key.replace("_", "-").encode(), value.encode("latin-1"))
            for key, value in headers.items()
        ),
    )


def app(context: AuthContext, service: AuthService | None = None) -> FastAPI:
    authentication = service or context.service
    application = FastAPI()
    install_session_routes(application, authentication)

    @application.exception_handler(ServiceError)
    def error(_request: Request, failure: ServiceError) -> JSONResponse:
        return JSONResponse(
            {"error": {"code": failure.code, "message": failure.message}},
            status_code=failure.status_code,
            headers={"Cache-Control": "private, no-store"},
        )

    @application.api_route("/protected", methods=["GET", "POST"])
    def protected(incoming: Request) -> dict[str, str]:
        principal = authentication.resolve(request_auth(incoming))
        return {"owner_id": principal.owner_id, "role": principal.role}

    return application


def test_session_limits_reject_a_boolean_in_a_copied_policy(context: AuthContext) -> None:
    policy = context.service.policy.model_copy(update={"max_sessions_per_token": True})
    with pytest.raises(ValueError, match="max_sessions_per_token"):
        AuthService(context.repository, policy)


def test_anonymous_responses_cannot_clear_a_concurrent_login(context: AuthContext) -> None:
    with TestClient(app(context), base_url=ORIGIN) as client:
        # A session check started before another tab signed in may finish last.
        for method in ("GET", "DELETE"):
            result = client.request(
                method, "/api/v1/session", headers={"Origin": ORIGIN, "Cookie": "theme=dark"}
            )
            assert result.status_code == 401
            assert "set-cookie" not in result.headers


@pytest.mark.parametrize("method", ["GET", "DELETE"])
def test_failed_old_session_request_does_not_remove_a_new_login(
    context: AuthContext, method: str
) -> None:
    _, replacement = context.database.issue_token("replacement-owner", "user")
    origin = {"Origin": ORIGIN}
    path = "/api/v1/session"
    with TestClient(app(context), base_url=ORIGIN) as client:
        login = client.post(path, json={"token": context.token}, headers=origin)
        name = context.service.cookie_name
        stale = {
            **origin,
            "Cookie": f"{name}={client.cookies[name]}",
            "X-CSRF-Token": login.json()["csrf_token"],
        }
        context.database.revoke_token(context.principal.token_id)
        assert client.post(path, json={"token": replacement}, headers=origin).status_code == 200
        current = client.cookies[name]

        # A request from a different tab carries the old cookie but completes last.
        response = client.request(method, path, headers=stale)
        assert response.status_code == 401
        assert "set-cookie" not in response.headers
        assert client.cookies[name] == current
        assert client.get("/protected").json()["owner_id"] == "replacement-owner"


def test_only_one_simultaneous_logout_can_end_a_session(
    context: AuthContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    from threading import Barrier

    login = context.service.login(context.token, request(origin=ORIGIN))
    logout = request(
        "DELETE",
        origin=ORIGIN,
        cookie=f"{context.service.cookie_name}={login.cookie_value.get_secret_value()}",
        x_csrf_token=login.view.csrf_token,
    )
    revoke = context.repository.revoke_session
    barrier = Barrier(2, timeout=15)

    def synchronized_revoke(raw_session: str) -> None:
        barrier.wait()
        revoke(raw_session)

    def attempt() -> int:
        try:
            context.service.logout(logout)
        except Unauthorized:
            return 401
        return 204

    monkeypatch.setattr(context.repository, "revoke_session", synchronized_revoke)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(attempt) for _ in range(2)]
        assert sorted(result.result() for result in results) == [204, 401]


def test_replacing_a_damaged_session_requires_an_explicit_valid_login(
    context: AuthContext,
) -> None:
    from regimex.access_contracts import new_access_token

    path = "/api/v1/session"
    name = context.service.cookie_name
    stale = {"Origin": ORIGIN, "Cookie": f"{name}=damaged"}
    with TestClient(app(context), base_url=ORIGIN) as client:
        response = client.get(path, headers=stale)
        assert response.status_code == 401
        assert "set-cookie" not in response.headers
        failed = client.post(path, json={"token": new_access_token()}, headers=stale)
        assert failed.status_code == 401 and "set-cookie" not in failed.headers
        for cookie in (f"{name}=damaged; {name}=other", "regimex_session=unexpected"):
            result = client.post(
                path, json={"token": context.token}, headers={**stale, "Cookie": cookie}
            )
            assert result.status_code == 400 and "set-cookie" not in result.headers

        assert client.post(path, json={"token": context.token}, headers=stale).status_code == 200
        assert client.get("/protected").json()["owner_id"] == context.principal.owner_id


def test_secure_cookie_exchange_reload_csrf_logout_and_parent_revocation(
    context: AuthContext,
) -> None:
    with TestClient(app(context), base_url=ORIGIN) as client:
        login = client.post(
            "/api/v1/session", json={"token": context.token}, headers={"Origin": ORIGIN}
        )
        assert login.status_code == 200
        assert login.headers["cache-control"] == "private, no-store"
        cookie_header = login.headers["set-cookie"]
        assert cookie_header.startswith("__Host-regimex_session=")
        assert all(
            item in cookie_header.lower()
            for item in ("httponly", "secure", "samesite=strict", "path=/")
        )
        assert "domain=" not in cookie_header.lower()
        view = login.json()
        assert set(view) == {"principal", "csrf_token", "expires_at"}
        assert view["principal"] == {"owner_id": context.principal.owner_id, "role": "user"}
        raw_session = client.cookies.get(context.service.cookie_name)
        assert raw_session and raw_session not in login.text and context.token not in login.text
        with context.database.connection() as connection:
            row = connection.execute(
                "SELECT row_to_json(s)::text FROM regimex_sessions s"
            ).fetchone()
            assert (
                row is not None
                and raw_session not in str(row[0])
                and context.token not in str(row[0])
            )
            assert hashlib.sha256(raw_session.encode()).hexdigest() in str(row[0])
        assert client.get("/api/v1/session").json() == view
        assert client.get("/protected").status_code == 200
        assert client.post("/protected", headers={"Origin": ORIGIN}).status_code == 403
        assert (
            client.post(
                "/protected",
                headers={"Origin": "https://evil.example", "X-CSRF-Token": view["csrf_token"]},
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/protected", headers={"Origin": ORIGIN, "X-CSRF-Token": view["csrf_token"]}
            ).status_code
            == 200
        )
        assert client.delete("/api/v1/session", headers={"Origin": ORIGIN}).status_code == 403
        logout = client.delete(
            "/api/v1/session", headers={"Origin": ORIGIN, "X-CSRF-Token": view["csrf_token"]}
        )
        assert logout.status_code == 204 and "Max-Age=0" in logout.headers["set-cookie"]
        assert client.get("/protected").status_code == 401
        with context.database.connection() as connection:
            assert connection.execute("SELECT count(*) FROM regimex_sessions").fetchone() == (0,)
        assert (
            client.post(
                "/api/v1/session", json={"token": context.token}, headers={"Origin": ORIGIN}
            ).status_code
            == 200
        )
        context.database.revoke_token(context.principal.token_id)
        assert client.get("/protected").status_code == 401
        invalid = client.get("/api/v1/session")
        assert invalid.status_code == 401 and "set-cookie" not in invalid.headers
        assert client.get("/protected").status_code == 401


@pytest.mark.parametrize(
    "origin", [None, "null", "https://regimex.example.evil", "http://regimex.example"]
)
def test_exchange_requires_exact_origin_before_issuing_any_session(
    context: AuthContext, origin: str | None
) -> None:
    with TestClient(app(context), base_url=ORIGIN) as client:
        response = client.post(
            "/api/v1/session",
            json={"token": context.token},
            headers={} if origin is None else {"Origin": origin},
        )
        assert response.status_code == 403
    with context.database.connection() as connection:
        assert connection.execute("SELECT count(*) FROM regimex_sessions").fetchone() == (0,)


def test_sign_in_with_a_replacement_token_after_parent_revocation(context: AuthContext) -> None:
    _, replacement = context.database.issue_token("replacement-owner", "user")
    headers = {"Origin": ORIGIN}
    with TestClient(app(context), base_url=ORIGIN) as client:
        login = client.post("/api/v1/session", json={"token": context.token}, headers=headers)
        assert login.status_code == 200
        cookie = client.cookies.get(context.service.cookie_name)
        assert cookie
        assert (
            client.post("/api/v1/session", json={"token": replacement}, headers=headers).status_code
            == 400
        )
        assert client.get("/protected").json()["owner_id"] == context.principal.owner_id

        context.database.revoke_token(context.principal.token_id)
        assert client.get("/protected").status_code == 401
        assert client.cookies.get(context.service.cookie_name) == cookie
        replaced = client.post("/api/v1/session", json={"token": replacement}, headers=headers)
        assert replaced.status_code == 200
        assert client.cookies.get(context.service.cookie_name) != cookie
        assert replaced.json()["csrf_token"] != login.json()["csrf_token"]
        assert client.get("/protected").json()["owner_id"] == "replacement-owner"


def test_session_absolute_expiry_is_enforced_and_expired_rows_are_reclaimed(
    context: AuthContext,
) -> None:
    issued = context.repository.issue_session(context.token, maximum_sessions=1)
    with context.database.connection() as connection:
        connection.execute(
            "UPDATE regimex_sessions SET created_at=clock_timestamp()-interval '2 minutes', "
            "expires_at=clock_timestamp()-interval '1 minute' WHERE session_id=%s",
            (issued.record.session_id,),
        )
    with pytest.raises(Unauthorized):
        context.repository.authenticate_session(issued.cookie_value.get_secret_value())
    replacement = context.repository.issue_session(context.token, maximum_sessions=1)
    assert replacement.record.session_id != issued.record.session_id
    with context.database.connection() as connection:
        assert connection.execute("SELECT count(*) FROM regimex_sessions").fetchone() == (1,)


def test_concurrent_session_issue_cannot_exceed_parent_bound(context: AuthContext) -> None:
    def issue(_index: int) -> bool:
        try:
            context.repository.issue_session(context.token, maximum_sessions=1)
        except CapacityExceeded:
            return False
        return True

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(issue, range(4))) == 1
    with context.database.connection() as connection:
        assert connection.execute("SELECT count(*) FROM regimex_sessions").fetchone() == (1,)


def test_bearer_cookie_duplicate_credentials_and_exchange_ambiguity_are_rejected(
    context: AuthContext,
) -> None:
    issued = context.service.login(context.token, request(origin=ORIGIN))
    raw_session = issued.cookie_value.get_secret_value()
    with TestClient(app(context), base_url=ORIGIN) as client:
        both = {
            "Authorization": "Bearer " + context.token,
            "Cookie": context.service.cookie_name + "=" + raw_session,
        }
        assert client.get("/protected", headers=both).status_code == 400
        duplicated = [
            ("Authorization", "Bearer " + context.token),
            ("Authorization", "Bearer " + context.token),
        ]
        assert client.get("/protected", headers=duplicated).status_code == 400
        for header, value in (("Origin", ORIGIN), ("X-CSRF-Token", "a" * 64)):
            repeated = [
                ("Authorization", "Bearer " + context.token),
                (header, value),
                (header, value),
            ]
            assert client.get("/protected", headers=repeated).status_code == 400
        cookies = f"__Host-regimex_session={raw_session}; regimex_session={raw_session}"
        assert client.get("/protected", headers={"Cookie": cookies}).status_code == 400
        assert (
            client.post(
                "/api/v1/session", json={"token": context.token}, headers={"Origin": ORIGIN, **both}
            ).status_code
            == 400
        )
        body = ('{"token":"' + context.token + '","token":"' + context.token + '"}').encode()
        assert (
            client.post(
                "/api/v1/session",
                content=body,
                headers={"Origin": ORIGIN, "Content-Type": "application/json"},
            ).status_code
            == 400
        )
        assert (
            client.get(
                "/protected", headers={"Authorization": "Bearer " + context.token}
            ).status_code
            == 200
        )


def test_cookie_reads_recheck_the_host_and_the_live_session(context: AuthContext) -> None:
    service = context.service
    issued = service.login(context.token, request(origin=ORIGIN))
    raw = issued.cookie_value.get_secret_value()
    inquiry = request("GET", cookie=f"{service.cookie_name}={raw}", host="regimex.example")
    assert service.resolve(inquiry) == context.principal
    with pytest.raises(Forbidden):
        service.resolve(replace(inquiry, authority="elsewhere.example"))
    with pytest.raises(ServiceError) as oversized:
        service.resolve(replace(inquiry, headers=(*inquiry.headers, (b"Extra", b"a" * 8192))))
    assert oversized.value.status_code == 431

    duplicate = replace(inquiry, headers=(*inquiry.headers, (b"HoSt", b"elsewhere.example")))
    with pytest.raises(ServiceError) as error:
        service.resolve(duplicate)
    assert error.value.status_code == 400
    context.repository.revoke_session(raw)
    with pytest.raises(Unauthorized):
        service.resolve(inquiry)


def test_csrf_cannot_be_reused_across_sessions_and_unicode_header_fails_cleanly(
    context: AuthContext,
) -> None:
    first = context.service.login(context.token, request(origin=ORIGIN))
    second = context.service.login(context.token, request(origin=ORIGIN))
    assert first.view.csrf_token != second.view.csrf_token
    for csrf in (first.view.csrf_token, "é" * 64):
        with pytest.raises(Forbidden):
            context.service.resolve(
                request(
                    cookie=context.service.cookie_name
                    + "="
                    + second.cookie_value.get_secret_value(),
                    origin=ORIGIN,
                    x_csrf_token=csrf,
                )
            )


def test_integration_token_cannot_be_exchanged_for_browser_session(context: AuthContext) -> None:
    _principal, token = context.database.issue_token(
        "gateway", "integration", source_namespace="simulator"
    )
    with TestClient(app(context), base_url=ORIGIN) as client:
        assert (
            client.post(
                "/api/v1/session", json={"token": token}, headers={"Origin": ORIGIN}
            ).status_code
            == 403
        )


@pytest.mark.parametrize(
    ("configured", "wire"),
    [
        ("https://faß.example", "https://xn--fa-hia.example"),
        ("https://例.example:8443", "https://xn--fsq.example:8443"),
        ("https://[0:0:0:0:0:0:0:1]", "https://[::1]"),
    ],
)
def test_browser_can_sign_in_at_the_serialized_public_origin(
    context: AuthContext, configured: str, wire: str
) -> None:
    service = AuthService(context.repository, AuthPolicy(public_origin=configured))
    with TestClient(app(context, service), base_url=wire) as client:
        response = client.post(
            "/api/v1/session", json={"token": context.token}, headers={"Origin": wire}
        )
        assert response.status_code == 200
        assert client.get("/api/v1/session").status_code == 200


def test_https_is_default_and_loopback_http_requires_explicit_allowance(
    context: AuthContext,
) -> None:
    for origin in ("http://regimex.example", "http://127.0.0.1:8000", "http://localhost:8000"):
        with pytest.raises(ValidationError):
            AuthPolicy(public_origin=origin)
    with pytest.raises(ValidationError):
        AuthPolicy(public_origin="http://localhost:8000", allow_loopback_http=True)
    local_origin = "http://127.0.0.1:8000"
    policy = AuthPolicy(public_origin=local_origin, allow_loopback_http=True)
    local = AuthService(context.repository, policy)
    with TestClient(app(context, local), base_url=local_origin) as client:
        response = client.post(
            "/api/v1/session", json={"token": context.token}, headers={"Origin": local_origin}
        )
        assert response.status_code == 200
        assert response.headers["set-cookie"].startswith("regimex_session=")
        assert "; secure" not in response.headers["set-cookie"].lower()
    with TestClient(app(context), base_url="http://regimex.example") as client:
        assert (
            client.post(
                "/api/v1/session", json={"token": context.token}, headers={"Origin": ORIGIN}
            ).status_code
            == 403
        )


def test_login_accepts_parameter_whitespace_in_json_media_type(context: AuthContext) -> None:
    with TestClient(app(context), base_url=ORIGIN) as client:
        response = client.post(
            "/api/v1/session",
            json={"token": context.token},
            headers={"Origin": ORIGIN, "Content-Type": "application/json ; charset=utf-8"},
        )
    assert response.status_code == 200


def test_session_and_cookie_stop_at_parent_expiration(context: AuthContext) -> None:
    with context.database.connection() as connection:
        (expires,) = connection.execute(
            "UPDATE regimex_tokens SET expires_at=clock_timestamp()+interval '20 seconds' "
            "WHERE token_id=%s RETURNING expires_at",
            (context.principal.token_id,),
        ).fetchone() or (None,)
    issued = context.service.login(context.token, request(origin=ORIGIN))
    assert issued.view.expires_at == expires
    assert 0 < issued.max_age <= 20


def test_bearer_authentication_accepts_multiple_ascii_separator_spaces(
    context: AuthContext,
) -> None:
    with TestClient(app(context), base_url=ORIGIN) as client:
        response = client.get("/protected", headers={"Authorization": "Bearer   " + context.token})
        assert (
            response.status_code == 200
            and response.json()["owner_id"] == context.principal.owner_id
        )
        for invalid in ("Bearer " + context.token + " fragment", "Bearer\t" + context.token):
            assert client.get("/protected", headers={"Authorization": invalid}).status_code == 401


@pytest.mark.parametrize(
    "origin",
    [
        "https://service.example:",
        "https://service.example?",
        "https://service.example#",
        "https://[::1]extra",
    ],
)
def test_origin_rejects_discarded_components(origin: str) -> None:
    with pytest.raises(ValidationError, match="origin"):
        AuthPolicy(public_origin=origin)


def test_login_refuses_conflicting_media_types(context: AuthContext) -> None:
    with TestClient(app(context), base_url=ORIGIN) as client:
        response = client.post(
            "/api/v1/session",
            json={"token": context.token},
            headers=[
                ("Origin", ORIGIN),
                ("Content-Type", "application/json"),
                ("Content-Type", "text/plain"),
            ],
        )
    assert response.status_code == 415


def test_revoking_the_parent_removes_its_persisted_browser_sessions(context: AuthContext) -> None:
    context.service.login(context.token, request(origin=ORIGIN))
    context.database.revoke_token(context.principal.token_id)
    with context.database.connection() as connection:
        assert connection.execute(
            "SELECT count(*) FROM regimex_sessions WHERE token_id=%s", (context.principal.token_id,)
        ).fetchone() == (0,)

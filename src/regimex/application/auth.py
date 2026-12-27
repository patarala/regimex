"""HTTP-independent session and delegated-credential decisions."""

import hashlib
import hmac
import math
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal, cast

from pydantic import ValidationError

from regimex.access_contracts import IntegrationScope
from regimex.auth_contracts import (
    AuthPolicy,
    BrowserPrincipal,
    BrowserSession,
    RequestAuth,
    SessionRecord,
    SessionView,
    canonical_origin,
)
from regimex.infrastructure.auth_repository import (
    SESSION,
    AuthRepository,
    SessionRead,
    session_hash,
)
from regimex.infrastructure.integration_limits import IntegrationLimitsRepository
from regimex.service_contracts import Forbidden, Principal, ServiceError, Unauthorized

_SESSION_NAMES = {"__Host-regimex_session", "regimex_session"}
_SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
_ASSERTION_HEADERS = ("x-regimex-subject", "x-regimex-run-id")
_UNTRUSTED_OWNER_HEADERS = (
    "x-external-user-id",
    "x-external-owner-id",
    "x-owner-id",
    "x-source-namespace",
)


def csrf_token(raw_session: str) -> str:
    session_hash(raw_session)
    return hmac.new(
        raw_session.encode("ascii"), b"regimex-session-csrf/1.0", hashlib.sha256
    ).hexdigest()


class AuthService:
    def __init__(self, repository: AuthRepository, policy: AuthPolicy) -> None:
        self.repository = repository
        self.policy = AuthPolicy.checked_copy(policy)
        self._public_origin = self.policy.origin
        self.cookie_name = self.policy.cookie_name
        self.cookie_secure = self.policy.secure
        self.integration_limits = IntegrationLimitsRepository(
            repository.database,
            requests_per_minute=self.policy.integration_requests_per_minute,
            subject_requests_per_minute=self.policy.integration_subject_requests_per_minute,
        )

    def _transport(self, request: RequestAuth) -> str:
        if len(request.headers) > 100 or sum(len(k) + len(v) for k, v in request.headers) > 8192:
            raise ServiceError(
                "capacity_limit", "Authentication headers exceed their size bound.", 431
            )
        for header in (
            "host",
            "authorization",
            "origin",
            "x-csrf-token",
            "sec-fetch-site",
            *_ASSERTION_HEADERS,
        ):
            request.one(header)
        origin = request.scheme + "://" + request.authority
        if origin != self._public_origin:
            try:
                origin = canonical_origin(origin)
            except ValueError as exc:
                raise Forbidden("Authentication requires an approved HTTPS origin.") from exc
        if request.scheme != "https" and not (
            self.policy.allow_loopback_http and origin == self._public_origin
        ):
            raise Forbidden("HTTPS is required outside explicitly enabled loopback development.")
        for header in _UNTRUSTED_OWNER_HEADERS:
            if request.values(header):
                raise Forbidden(
                    "External ownership assertions require the dedicated integration API."
                )
        return origin

    def _require_public_origin(self, origin: str) -> None:
        if origin != self._public_origin:
            raise Forbidden("Browser sessions are bound to the configured public origin.")

    def _origin(self, request: RequestAuth, *, required: bool) -> None:
        supplied = request.one("origin")
        if supplied is None:
            if required:
                raise Forbidden("Cookie mutations require the configured Origin header.")
        elif supplied != self._public_origin:
            try:
                actual = canonical_origin(supplied)
            except ValueError as exc:
                raise Forbidden("The request origin is not allowed.") from exc
            if actual != self._public_origin:
                raise Forbidden("The request origin is not allowed.")
        fetch_site = request.one("sec-fetch-site")
        if fetch_site is not None and fetch_site not in {"same-origin", "none"}:
            raise Forbidden("Cross-origin browser authentication is unsupported.")

    @staticmethod
    def _cookie(request: RequestAuth) -> tuple[str, str] | None:
        credentials: list[tuple[str, str]] = []
        for header in request.values("cookie"):
            for item in header.split(";"):
                name, delimiter, value = item.strip().partition("=")
                if name in _SESSION_NAMES:
                    credentials.append((name, value if delimiter else ""))
        if len(credentials) > 1:
            raise ServiceError("invalid_request", "Ambiguous session cookies are unsupported.", 400)
        return credentials[0] if credentials else None

    @staticmethod
    def _bearer(value: str) -> str:
        scheme, _, credentials = value.partition(" ")
        token = credentials.lstrip(" ")
        if (
            scheme.lower() != "bearer"
            or not token
            or len(token) > 1024
            or any(c.isspace() for c in token)
        ):
            raise Unauthorized()
        return token

    def _credentials(self, request: RequestAuth) -> tuple[str | None, str | None]:
        authorization = request.one("authorization")
        cookie = self._cookie(request)
        if authorization is not None and cookie is not None:
            raise ServiceError("invalid_request", "Use exactly one authentication credential.", 400)
        if cookie is not None:
            name, value = cookie
            if name != self.cookie_name or SESSION.fullmatch(value) is None:
                raise Unauthorized()
            return None, value
        if authorization is not None:
            return self._bearer(authorization), None
        raise Unauthorized()

    @staticmethod
    def _assertion_free(request: RequestAuth) -> None:
        if any(request.values(header) for header in _ASSERTION_HEADERS):
            raise Forbidden("Subject and run assertions require the dedicated integration API.")

    def _require_cookie(self, request: RequestAuth) -> str:
        self._require_public_origin(self._transport(request))
        self._assertion_free(request)
        raw_token, raw_session = self._credentials(request)
        if raw_token is not None or raw_session is None:
            raise Unauthorized()
        self._check_cookie(request, raw_session)
        return raw_session

    def _check_cookie(self, request: RequestAuth, raw_session: str) -> None:
        mutation = request.method.upper() not in _SAFE_METHODS
        self._origin(request, required=mutation)
        if mutation:
            supplied = request.one("x-csrf-token")
            expected = csrf_token(raw_session)
            if (
                supplied is None
                or not supplied.isascii()
                or len(supplied) != 64
                or not hmac.compare_digest(supplied, expected)
            ):
                raise Forbidden("A matching session CSRF token is required.")

    @staticmethod
    def _view(raw_session: str, record: SessionRecord) -> SessionView:
        if record.principal.role not in {"user", "admin"}:
            raise Unauthorized()
        return SessionView(
            principal=BrowserPrincipal(
                owner_id=record.principal.owner_id,
                role=cast(Literal["user", "admin"], record.principal.role),
            ),
            csrf_token=csrf_token(raw_session),
            expires_at=record.expires_at,
        )

    def login(self, raw_token: str, request: RequestAuth) -> BrowserSession:
        if request.method.upper() != "POST":
            raise ServiceError("invalid_request", "Session exchange requires POST.", 405)
        self._require_public_origin(self._transport(request))
        self._origin(request, required=True)
        self._assertion_free(request)
        cookie = self._cookie(request)
        if request.values("authorization") or (
            cookie is not None
            and (cookie[0] != self.cookie_name or not SESSION.fullmatch(cookie[1]))
        ):
            raise ServiceError(
                "invalid_request", "Login accepts exactly one token from its JSON body.", 400
            )
        if cookie is not None:
            # Revoking a parent token ends its sessions before their browser cookies expire.
            try:
                self.repository.authenticate_session(cookie[1])
            except Unauthorized:
                pass
            else:
                raise ServiceError(
                    "invalid_request", "Sign out before starting another browser session.", 400
                )
        issued = self.repository.issue_session(
            raw_token,
            ttl_seconds=self.policy.session_ttl_seconds,
            maximum_sessions=self.policy.max_sessions_per_token,
        )
        return BrowserSession(
            issued.cookie_value,
            self._view(issued.cookie_value.get_secret_value(), issued.record),
            math.ceil((issued.record.expires_at - issued.record.created_at).total_seconds()),
        )

    def session(self, request: RequestAuth) -> SessionView:
        with self.open_session(request) as (view, _):
            return view

    @contextmanager
    def open_session(self, request: RequestAuth) -> Iterator[tuple[SessionView, SessionRead]]:
        """Bind the public view and optional first page to one verified session."""
        if request.method.upper() not in {"GET", "HEAD"}:
            raise ServiceError("invalid_request", "Session inspection requires GET.", 405)
        raw_session = self._require_cookie(request)
        with self.repository.open_session(raw_session) as session:
            yield self._view(raw_session, session.record), session

    def logout(self, request: RequestAuth) -> None:
        if request.method.upper() != "DELETE":
            raise ServiceError("invalid_request", "Session logout requires DELETE.", 405)
        raw_session = self._require_cookie(request)
        self.repository.authenticate_session(raw_session)
        self.repository.revoke_session(raw_session)

    def resolve(
        self,
        request: RequestAuth,
        *,
        delegated: bool = False,
        integration_scopes: tuple[IntegrationScope, ...] = (),
    ) -> Principal:
        origin = self._transport(request)
        raw_token, raw_session = self._credentials(request)
        if delegated:
            if raw_session is not None or raw_token is None:
                raise Forbidden("Delegation requires the integration backend's bearer credential.")
            if request.one("origin") is not None or request.one("sec-fetch-site") is not None:
                raise Forbidden("The delegated integration API accepts backend requests only.")
            subject = request.one("x-regimex-subject")
            run_id = request.one("x-regimex-run-id")
            if subject is None or run_id is None:
                raise Forbidden(
                    "Delegation requires the verified external subject and run identity."
                )
            try:
                return self.repository.bind_subject(
                    raw_token,
                    subject,
                    run_id,
                    maximum_subjects=self.policy.max_subjects_per_integration,
                    required_scopes=integration_scopes,
                    limits=self.integration_limits,
                )
            except ValidationError as exc:
                raise ServiceError(
                    "invalid_request", "The asserted subject/run format is invalid.", 422
                ) from exc
        self._assertion_free(request)
        if raw_session is not None:
            self._require_public_origin(origin)
            self._check_cookie(request, raw_session)
            return self.repository.authenticate_session(raw_session).principal
        assert raw_token is not None
        self._origin(request, required=False)
        return self.repository.database.authenticate(raw_token)

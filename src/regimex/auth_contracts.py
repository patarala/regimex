"""Session policy and trusted, run-scoped integration identities."""

import ipaddress
from dataclasses import dataclass
from functools import cached_property
from typing import Annotated, Literal, Self
from urllib.parse import urlsplit
from uuid import UUID

from pydantic import AnyHttpUrl, AwareDatetime, ConfigDict, Field, SecretStr, model_validator

from regimex.contracts import Identifier, StrictModel
from regimex.http_origin import parse_http_origin
from regimex.service_contracts import Principal

ExternalIdentifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9._:@-]{1,128}$")]
MAX_LOGIN_BYTES = 1024


def canonical_origin(value: str) -> str:
    parsed = parse_http_origin(value)
    port = parsed.port
    assert parsed.hostname is not None
    host = parsed.hostname.lower()
    if ":" in host:
        host = f"[{ipaddress.IPv6Address(host).compressed}]"
    elif not host.isascii():
        # Browsers send the ASCII (IDNA) spelling in Host and Origin.
        host = AnyHttpUrl(value).host or ""
    default = 443 if parsed.scheme == "https" else 80
    suffix = f":{port}" if port is not None and port != default else ""
    return parsed.scheme + "://" + host + suffix


class AuthPolicy(StrictModel):
    model_config = ConfigDict(hide_input_in_errors=True)
    public_origin: Annotated[str, Field(min_length=1, max_length=2048)]
    allow_loopback_http: bool = False
    session_ttl_seconds: Annotated[int, Field(ge=60, le=8 * 3600)] = 1800
    max_sessions_per_token: Annotated[int, Field(ge=1, le=32)] = 8
    max_subjects_per_integration: Annotated[int, Field(ge=1, le=1_000_000)] = 100_000
    integration_requests_per_minute: Annotated[int, Field(ge=1, le=1_000_000)] = 600
    integration_subject_requests_per_minute: Annotated[int, Field(ge=1, le=1_000_000)] = 120

    @model_validator(mode="after")
    def transport(self) -> Self:
        if self.integration_subject_requests_per_minute > self.integration_requests_per_minute:
            raise ValueError("The subject request limit cannot exceed the integration limit.")
        origin = canonical_origin(self.public_origin)
        parsed = urlsplit(origin)
        if parsed.scheme == "http":
            try:
                loopback = ipaddress.ip_address(parsed.hostname or "").is_loopback
            except ValueError:
                loopback = False
            if not self.allow_loopback_http or not loopback:
                raise ValueError("HTTP sessions require explicitly enabled literal loopback.")
        elif self.allow_loopback_http:
            raise ValueError("The loopback HTTP allowance must affect the configured origin.")
        return self

    @property
    def origin(self) -> str:
        return canonical_origin(self.public_origin)

    @property
    def secure(self) -> bool:
        return self.origin.startswith("https://")

    @property
    def cookie_name(self) -> str:
        return "__Host-regimex_session" if self.secure else "regimex_session"


class BrowserPrincipal(StrictModel):
    owner_id: Identifier
    role: Literal["user", "admin"]


class SessionRecord(StrictModel):
    session_id: UUID
    principal: Principal
    created_at: AwareDatetime
    expires_at: AwareDatetime


class SessionView(StrictModel):
    principal: BrowserPrincipal
    csrf_token: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$", repr=False)]
    expires_at: AwareDatetime


@dataclass(frozen=True, slots=True, repr=False)
class IssuedSession:
    cookie_value: SecretStr
    record: SessionRecord


@dataclass(frozen=True, slots=True, repr=False)
class BrowserSession:
    cookie_value: SecretStr
    view: SessionView
    max_age: int


@dataclass(frozen=True, repr=False)
class RequestAuth:
    method: str
    scheme: str
    authority: str
    headers: tuple[tuple[bytes, bytes], ...] = ()

    @cached_property
    def _by_name(self) -> dict[bytes, tuple[str, ...]]:
        # Group only after the size check. Keep duplicates visible to one() and
        # preserve the order of cookies split across several header lines.
        result: dict[bytes, list[str]] = {}
        for name, value in self.headers:
            result.setdefault(name.lower(), []).append(value.decode("latin-1"))
        return {key: tuple(values) for key, values in result.items()}

    def values(self, name: str) -> tuple[str, ...]:
        return self._by_name.get(name.lower().encode("ascii"), ())

    def one(self, name: str) -> str | None:
        from regimex.service_contracts import ServiceError

        values = self.values(name)
        if len(values) > 1:
            raise ServiceError(
                "invalid_request", "Duplicate authentication headers are unsupported.", 400
            )
        return values[0] if values else None

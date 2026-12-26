"""Public records for server integrations and their revocable credentials."""

import re
import secrets
import unicodedata
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import (
    AwareDatetime,
    BeforeValidator,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)

from regimex.contracts import Identifier, StrictModel

# 32 random bytes encode to 43 unpadded URL-safe characters.
_TOKEN_PREFIX = "rgx_"
ACCESS_TOKEN_LENGTH = len(_TOKEN_PREFIX) + 43


def new_access_token() -> str:
    return _TOKEN_PREFIX + secrets.token_urlsafe(32)


def valid_access_token_format(token: str) -> bool:
    return (
        len(token) == ACCESS_TOKEN_LENGTH
        and token.startswith(_TOKEN_PREFIX)
        and re.fullmatch(r"[A-Za-z0-9_-]+", token) is not None
    )


IntegrationScope = Literal["read", "upload", "analyze", "delete"]
INTEGRATION_SCOPES: tuple[IntegrationScope, ...] = ("read", "upload", "analyze", "delete")
DEFAULT_INTEGRATION_SCOPES: tuple[IntegrationScope, ...] = ("read", "upload", "analyze")
AccessAction = Literal["integration.created", "integration.updated", "key.created", "key.revoked"]


def _name(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("A name must be text.")
    result = unicodedata.normalize("NFC", value).strip()
    if not 1 <= len(result) <= 120 or any(not character.isprintable() for character in result):
        raise ValueError("Names must contain visible characters without control characters.")
    return result


AccessName = Annotated[str, Field(min_length=1, max_length=120)]
InputName = Annotated[AccessName, BeforeValidator(_name)]


class IntegrationCreate(StrictModel):
    owner_id: Identifier
    source_namespace: Identifier
    display_name: InputName

    @field_validator("owner_id", "source_namespace")
    @classmethod
    def visible_identity(cls, value: str) -> str:
        if value != value.strip() or any(not character.isprintable() for character in value):
            raise ValueError("Integration identities cannot contain controls or outer whitespace.")
        return value


class IntegrationUpdate(StrictModel):
    expected_revision: Annotated[int, Field(ge=0)]
    display_name: InputName | None = None
    enabled: bool | None = None

    @model_validator(mode="after")
    def has_change(self) -> Self:
        if self.display_name is None and self.enabled is None:
            raise ValueError("Supply a name or enabled state to update an integration.")
        return self


class IntegrationView(StrictModel):
    integration_id: UUID
    owner_id: Identifier
    source_namespace: Identifier
    display_name: AccessName
    enabled: bool
    revision: Annotated[int, Field(ge=0)]
    created_at: AwareDatetime
    updated_at: AwareDatetime


class IntegrationConnectionView(StrictModel):
    """Integration protocol and permissions available to the backend."""

    analysis_protocol: Literal["regimex-analysis/1"] = "regimex-analysis/1"
    source_namespace: Identifier
    scopes: tuple[IntegrationScope, ...]


class IntegrationKeyCreate(StrictModel):
    name: InputName
    lifetime_days: Annotated[int, Field(ge=1, le=365)] = 30
    scopes: Annotated[tuple[IntegrationScope, ...], Field(min_length=1, max_length=4)] = (
        DEFAULT_INTEGRATION_SCOPES
    )

    @field_validator("scopes")
    @classmethod
    def distinct_scopes(cls, value: tuple[IntegrationScope, ...]) -> tuple[IntegrationScope, ...]:
        if len(set(value)) != len(value):
            raise ValueError("Integration scopes must not be repeated.")
        return tuple(scope for scope in INTEGRATION_SCOPES if scope in value)


class IntegrationKeyView(StrictModel):
    token_id: UUID
    integration_id: UUID
    name: AccessName
    scopes: tuple[IntegrationScope, ...]
    created_at: AwareDatetime
    expires_at: AwareDatetime | None
    last_used_at: AwareDatetime | None
    revoked_at: AwareDatetime | None


class IssuedIntegrationKey(StrictModel):
    key: IntegrationKeyView
    token: SecretStr = Field(repr=False)


class AccessEventView(StrictModel):
    event_id: UUID
    integration_id: UUID
    created_at: AwareDatetime
    actor_owner_id: Identifier | None
    actor_token_id: UUID | None
    action: AccessAction
    target_token_id: UUID | None
    enabled: bool
    display_name: AccessName

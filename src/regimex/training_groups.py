"""Ordered training group identifiers shared by the client and service."""

from typing import Self
from uuid import UUID

from pydantic import Field, model_validator

from regimex.contracts import StrictModel

MAX_TRAINING_GROUP_SIZE = 8


class TrainingGroupMember(StrictModel):
    group_id: UUID
    position: int = Field(ge=1, le=MAX_TRAINING_GROUP_SIZE)
    size: int = Field(ge=2, le=MAX_TRAINING_GROUP_SIZE)

    @model_validator(mode="after")
    def valid_position(self) -> Self:
        if self.position > self.size:
            raise ValueError("A training run must have a position within its group.")
        return self

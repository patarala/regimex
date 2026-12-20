"""Query parameters shared by paged HTTP endpoints."""

from typing import Annotated

from fastapi import Query

from regimex.service_contracts import HistorySearch

Limit = Annotated[int, Query(ge=1, le=100)]
Offset = Annotated[int, Query(ge=0, le=1_000_000)]
Search = Annotated[HistorySearch, Query()]

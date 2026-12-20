"""Unicode search keys independent of the database host's locale."""

import unicodedata

from pydantic import TypeAdapter

from regimex.model_registry import canonical_architecture_id
from regimex.service_contracts import HistorySearch

_QUERY = TypeAdapter(HistorySearch)


def search_text(*parts: str) -> str:
    return unicodedata.normalize("NFC", " ".join(parts)).casefold()


def search_query(value: str) -> str:
    return search_text(_QUERY.validate_python(value, strict=True).strip())


def training_identifiers(architecture_id: str, model_id: str, dataset_id: str | None) -> str:
    architecture = canonical_architecture_id(architecture_id)
    if "-" in architecture:
        architecture += " " + architecture.replace("-", " ")
    return search_text(architecture, model_id, dataset_id or "")

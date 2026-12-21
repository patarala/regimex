"""Unicode search keys independent of the database host's locale."""

import unicodedata

from pydantic import TypeAdapter

from regimex.model_registry import canonical_architecture_id
from regimex.service_contracts import HistorySearch

_QUERY = TypeAdapter(HistorySearch)

# Resolve names from the picker and run list at query time so a wording
# change also applies to existing runs. Spaced IDs already cover Segment MoE.
_TRAINING_NAMES = {
    "adaptive": ("Adaptive forest", "Adaptive direction forest"),
    "baseline": ("Logistic baseline",),
    "routed-experts": ("Routed TCN + Segment MoE",),
    "tcn": ("Temporal convolutional network (TCN)",),
}


def search_text(*parts: str) -> str:
    return unicodedata.normalize("NFC", " ".join(parts)).casefold()


def search_query(value: str) -> str:
    return search_text(_QUERY.validate_python(value, strict=True).strip())


def training_identifiers(architecture_id: str, model_id: str, dataset_id: str | None) -> str:
    architecture = canonical_architecture_id(architecture_id)
    if "-" in architecture:
        architecture += " " + architecture.replace("-", " ")
    return search_text(architecture, model_id, dataset_id or "")


def matching_architectures(query: str) -> list[str]:
    """Find additional architecture IDs for a normalized, nonempty query."""
    return [
        architecture
        for architecture, names in _TRAINING_NAMES.items()
        if query not in architecture and any(query in search_text(name) for name in names)
    ]

"""Locate offline dataset exports using their complete snapshot identity."""

from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from regimex.data_catalog import SnapshotMember


def snapshot_locations(
    locations: object,
    members: Sequence[SnapshotMember],
) -> dict[tuple[str, str], Path]:
    """Resolve the flat native layout or an explicit namespace/snapshot map."""
    if not isinstance(locations, dict):
        raise ValueError("Snapshot locations must be a JSON object keyed by source namespace.")
    per_source = Counter(member.source_namespace for member in members)
    paths = {}
    for member in members:
        namespace, snapshot = member.source_namespace, member.snapshot_id
        entry = locations.get(namespace)
        if isinstance(entry, dict):
            entry = entry.get(snapshot)
        elif isinstance(entry, str) and per_source[namespace] > 1:
            raise ValueError(
                f"Source {namespace!r} has multiple snapshots. Supply a path for each snapshot ID."
            )
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError(f"Missing export path for {namespace!r}, snapshot {snapshot!r}.")
        paths[namespace, snapshot] = Path(entry)
    return paths

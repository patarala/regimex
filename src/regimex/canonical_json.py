"""Canonical JSON bytes shared by contracts and persistence."""

import hashlib
import json
from collections.abc import Iterable, Iterator, Mapping


def _encode(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def json_fragment(value: object) -> bytes:
    """Encode an export field or digest payload without a trailing newline."""
    return _encode(value).encode("ascii")


def object_chunks(members: Mapping[str, bytes | Iterable[bytes]]) -> Iterator[bytes]:
    """Join canonical JSON fragments in key order without copying large arrays."""
    yield b"{"
    for index, key in enumerate(sorted(members)):
        if index:
            yield b","
        yield json_fragment(key)
        yield b":"
        value = members[key]
        if isinstance(value, bytes):
            yield value
        else:
            yield from value
    yield b"}"


def json_bytes(value: object) -> bytes:
    """Encode a complete document, including its terminating newline."""
    return (_encode(value) + "\n").encode("ascii")


def content_hash(value: object) -> str:
    return hashlib.sha256(json_bytes(value)).hexdigest()

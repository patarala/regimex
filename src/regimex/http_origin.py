"""Parse a configured HTTP origin without accepting discarded URL components."""

import re
from urllib.parse import SplitResult, urlsplit

_AUTHORITY = re.compile(r"(?:\[[^\]]+\]|[^:\[\]]+)(?::[0-9]+)?")


def parse_http_origin(value: str) -> SplitResult:
    try:
        parts = urlsplit(value)
        port = parts.port
    except ValueError:
        raise ValueError("The origin requires a valid HTTP(S) host and port.") from None
    if (
        parts.scheme not in {"http", "https"}
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or not _AUTHORITY.fullmatch(parts.netloc)
        or "\\" in parts.netloc
        or parts.path not in {"", "/"}
        or "?" in value
        or "#" in value
        or port == 0
        or any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in value)
    ):
        raise ValueError("Use a plain HTTP(S) origin without credentials, paths or controls.")
    return parts

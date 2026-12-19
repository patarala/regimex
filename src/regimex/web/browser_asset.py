"""Content negotiation for public, immutable file bytes only."""

import gzip
import hashlib
import re
from dataclasses import dataclass
from typing import Literal

from fastapi import Request, Response

_QUALITY = re.compile(r"q=(0(?:\.[0-9]{0,3})?|1(?:\.0{0,3})?)")


def _coding(fields: list[str], smaller: bool) -> Literal["gzip", "identity"] | None:
    """Choose one installed representation using the Accept-Encoding weights."""
    weights: dict[str, float] = {}
    for field in fields:
        for item in field.lower().split(","):
            token, separator, parameter = item.partition(";")
            name = token.strip()
            if name == "x-gzip":
                name = "gzip"
            if name not in ("gzip", "identity", "*"):
                continue
            quality = 1.0
            if separator:
                match = _QUALITY.fullmatch(parameter.strip())
                quality = float(match[1]) if match else 0.0
            weights[name] = min(quality, weights.get(name, 1.0))

    compressed = weights.get("gzip", weights.get("*", 0.0))
    # Identity remains available unless explicitly excluded, including by *;q=0.
    plain = weights.get("identity", 0.0 if weights.get("*") == 0 else 1.0)
    if compressed > plain or (compressed == plain > 0 and smaller):
        return "gzip"
    return "identity" if plain else None


@dataclass(frozen=True, slots=True)
class BrowserAsset:
    body: bytes
    etag: str
    compressed: bytes
    compressed_etag: str

    @classmethod
    def prepare(cls, body: bytes) -> BrowserAsset:
        compressed = gzip.compress(body, compresslevel=5, mtime=0)
        return cls(
            body,
            f'"{hashlib.sha256(body).hexdigest()}"',
            compressed,
            f'"{hashlib.sha256(compressed).hexdigest()}"',
        )

    def response(self, request: Request, media_type: str, headers: dict[str, str]) -> Response:
        coding = _coding(
            request.headers.getlist("accept-encoding"), len(self.compressed) < len(self.body)
        )
        headers = {**headers, "Vary": "Accept-Encoding"}
        if coding is None:
            return Response(status_code=406, headers={**headers, "Cache-Control": "no-store"})
        if coding == "gzip":
            body, etag = self.compressed, self.compressed_etag
            headers["Content-Encoding"] = "gzip"
        else:
            body, etag = self.body, self.etag
        headers["ETag"] = etag
        for field in request.headers.getlist("if-none-match"):
            if field.strip() == "*" or any(
                tag.strip() in {etag, f"W/{etag}"} for tag in field.split(",")
            ):
                return Response(status_code=304, headers=headers)
        if request.method == "HEAD":
            headers["Content-Length"] = str(len(body))
            return Response(media_type=media_type, headers=headers)
        return Response(body, media_type=media_type, headers=headers)

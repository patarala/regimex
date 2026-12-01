"""Bounds for the ZIP directory that zipfile reads before opening individual tensors."""

from struct import Struct
from typing import BinaryIO

_END = Struct("<4s4H2IH")


def check_zip_directory(stream: BinaryIO, member_count: int, max_directory_bytes: int) -> None:
    size = stream.seek(0, 2)
    if size < _END.size:
        raise ValueError("Incomplete weight archive")
    stream.seek(size - _END.size)
    signature, disk, directory_disk, entries, total, length, offset, comment = _END.unpack(
        stream.read(_END.size)
    )
    if (
        signature != b"PK\x05\x06"
        or disk
        or directory_disk
        or comment
        or total != member_count
        or entries != total
        or length > max_directory_bytes
        or offset + length + _END.size != size
    ):
        raise ValueError("Invalid weight archive directory")
    # These formats have small fixed member sets. A ZIP64 trailer could override the limits.
    if size >= _END.size + 20:
        stream.seek(size - _END.size - 20)
        if stream.read(4) == b"PK\x06\x07":
            raise ValueError("Weight archives do not use ZIP64 trailers")
    stream.seek(0)

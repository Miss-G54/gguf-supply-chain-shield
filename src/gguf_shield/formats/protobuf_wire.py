"""Zero-copy streaming Protobuf v2/v3 wire-framing primitives for ONNX inspection."""
from __future__ import annotations

import os
from typing import BinaryIO

MAX_VARINT_BYTES = 10
MAX_TEXT_BYTES = 256 * 1024


class ProtobufWireError(ValueError):
    """Raised on truncated, malformed, or out-of-bounds protobuf wire framing."""


def read_varint(fh: BinaryIO, end_offset: int) -> int:
    """Decode an unsigned base-128 protobuf varint within `end_offset`."""
    result = 0
    shift = 0
    for _ in range(MAX_VARINT_BYTES):
        if fh.tell() >= end_offset:
            raise ProtobufWireError("Unexpected EOF while reading protobuf varint.")
        raw = fh.read(1)
        if not raw:
            raise ProtobufWireError("Truncated protobuf varint at end of stream.")
        byte = raw[0]
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result
        shift += 7
    raise ProtobufWireError("Protobuf varint exceeds 64-bit wire bound.")


def read_length(fh: BinaryIO, end_offset: int) -> tuple[int, int]:
    """Read a length-delimited prefix and return `(byte_len, absolute_end_offset)`."""
    length = read_varint(fh, end_offset)
    pos = fh.tell()
    if length < 0 or pos + length > end_offset:
        raise ProtobufWireError(f"Length-delimited field ({length} B at 0x{pos:x}) exceeds bound 0x{end_offset:x}.")
    return length, pos + length


def read_bounded_str(fh: BinaryIO, end_offset: int, max_bytes: int = MAX_TEXT_BYTES) -> str:
    """Read up to `max_bytes` UTF-8 text and seek past any remainder in O(1)."""
    length, field_end = read_length(fh, end_offset)
    take = min(length, max_bytes)
    raw = fh.read(take)
    if len(raw) < take:
        raise ProtobufWireError("Truncated length-delimited string field.")
    if field_end > fh.tell():
        fh.seek(field_end - fh.tell(), os.SEEK_CUR)
    return raw.decode("utf-8", errors="replace")


def skip_field(fh: BinaryIO, wire_type: int, end_offset: int) -> None:
    """Advance stream past an unhandled wire field using constant-time seeks."""
    if wire_type == 0:
        read_varint(fh, end_offset)
    elif wire_type == 1:
        if fh.tell() + 8 > end_offset:
            raise ProtobufWireError("Truncated 64-bit protobuf fixed field.")
        fh.seek(8, os.SEEK_CUR)
    elif wire_type == 2:
        _, field_end = read_length(fh, end_offset)
        fh.seek(field_end - fh.tell(), os.SEEK_CUR)
    elif wire_type == 5:
        if fh.tell() + 4 > end_offset:
            raise ProtobufWireError("Truncated 32-bit protobuf fixed field.")
        fh.seek(4, os.SEEK_CUR)
    else:
        raise ProtobufWireError(f"Unsupported protobuf wire type {wire_type}.")


def parse_kv(fh: BinaryIO, end_offset: int) -> tuple[str, str]:
    """Decode an ONNX `StringStringEntryProto` `(key, value)` message."""
    key, value = "", ""
    while fh.tell() < end_offset:
        tag = read_varint(fh, end_offset)
        fn, wt = tag >> 3, tag & 7
        if fn == 1 and wt == 2:
            key = read_bounded_str(fh, end_offset)
        elif fn == 2 and wt == 2:
            value = read_bounded_str(fh, end_offset)
        else:
            skip_field(fh, wt, end_offset)
    return key, value

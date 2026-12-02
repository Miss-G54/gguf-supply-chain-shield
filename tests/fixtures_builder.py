"""Pure-Python synthetic GGUF v2/v3 and Safetensors test fixture builders (100% benign bytes)."""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

from gguf_shield.formats.binary_utils import align_up
from gguf_shield.formats.gguf_parser import (
    GGUF_TYPE_ARRAY,
    GGUF_TYPE_BOOL,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
)


def _pack_gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_kv(key: str, vtype: int, value: Any) -> bytes:
    out = _pack_gguf_str(key) + struct.pack("<I", vtype)
    if vtype == GGUF_TYPE_UINT32:
        return out + struct.pack("<I", int(value))
    if vtype == GGUF_TYPE_BOOL:
        return out + struct.pack("<?", bool(value))
    if vtype == GGUF_TYPE_STRING:
        return out + _pack_gguf_str(str(value))
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, items = value
        out += struct.pack("<IQ", elem_type, len(items))
        if elem_type == GGUF_TYPE_STRING:
            for item in items:
                out += _pack_gguf_str(str(item))
        elif elem_type == GGUF_TYPE_UINT32:
            for item in items:
                out += struct.pack("<I", int(item))
        return out
    raise ValueError(f"Unsupported test KV type: {vtype}")


def build_synthetic_gguf(
    dest: Path,
    *,
    version: int = 3,
    metadata: list[tuple[str, int, Any]] | None = None,
    tensors: list[tuple[str, tuple[int, ...], int, int]] | None = None,
    data_bytes: bytes | None = None,
    trailing_payload: bytes = b"",
    alignment: int = 32,
) -> Path:
    """Write a minimal valid or intentionally mutated GGUF binary to `dest`.

    Each tensor tuple is `(name, dims, ggml_type, rel_offset)`.
    """
    kv_list = list(metadata) if metadata is not None else [
        ("general.architecture", GGUF_TYPE_STRING, "qwen2"),
        ("general.name", GGUF_TYPE_STRING, "Synthetic-Test-Model"),
        ("general.author", GGUF_TYPE_STRING, "Qwen"),
        ("general.license", GGUF_TYPE_STRING, "apache-2.0"),
    ]
    tensor_list = (
        list(tensors)
        if tensors is not None
        else [
            ("blk.0.attn_q.weight", (8, 4), 0, 0),  # 32 * F32(4) = 128 bytes
            ("blk.0.attn_k.weight", (8, 4), 0, 128),  # 128 bytes -> ends at 256
        ]
    )

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", version, len(tensor_list), len(kv_list))
    for k, vt, val in kv_list:
        buf += _pack_kv(k, vt, val)

    for name, dims, ggml_type, offset in tensor_list:
        buf += _pack_gguf_str(name)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", ggml_type, offset)

    if tensor_list:
        aligned_start = align_up(len(buf), alignment)
        buf += b"\x00" * (aligned_start - len(buf))
        if data_bytes is None:
            buf += b"\x00" * 256
        else:
            buf += data_bytes

    buf += trailing_payload
    dest.write_bytes(bytes(buf))
    return dest


def build_synthetic_safetensors(
    dest: Path,
    *,
    header: dict[str, Any] | None = None,
    data_bytes: bytes | None = None,
    trailing_payload: bytes = b"",
) -> Path:
    """Write a minimal valid or intentionally mutated .safetensors binary to `dest`."""
    hdr = header if header is not None else {
        "__metadata__": {"format": "pt", "architecture": "llama"},
        "weight.a": {"dtype": "F32", "shape": [4, 4], "data_offsets": [0, 64]},
        "weight.b": {"dtype": "F16", "shape": [4, 4], "data_offsets": [64, 96]},
    }
    raw_hdr = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    payload = data_bytes if data_bytes is not None else (b"\x00" * 96)
    dest.write_bytes(struct.pack("<Q", len(raw_hdr)) + raw_hdr + payload + trailing_payload)
    return dest

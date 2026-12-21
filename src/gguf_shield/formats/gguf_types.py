"""GGUF v2/v3 wire-format constants, GGML quantization table, and bounded binary reader."""
from __future__ import annotations

import os
import struct
from typing import Any

from gguf_shield.formats.binary_utils import SeekableBinaryStream

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)

MAX_KV_COUNT = 500_000
MAX_TENSOR_COUNT = 500_000
MAX_KEY_LEN = 65_536
MAX_STRING_STORE_BYTES = 2 * 1024 * 1024  # 2 MiB
MAX_ARRAY_DEPTH = 4
MAX_ARRAY_ELEMENTS = 1_500_000
MAX_TOTAL_ARRAY_WORK = 2_000_000
MAX_TENSOR_DIMS = 16
MAX_TENSOR_ELEMENTS = 1 << 44  # >17 trillion elements (~35+ TB at FP16)
MAX_ALIGNMENT = 1 << 20  # 1 MiB power-of-two ceiling

GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

SCALAR_FORMATS: dict[int, tuple[str, int]] = {
    GGUF_TYPE_UINT8: ("<B", 1),
    GGUF_TYPE_INT8: ("<b", 1),
    GGUF_TYPE_UINT16: ("<H", 2),
    GGUF_TYPE_INT16: ("<h", 2),
    GGUF_TYPE_UINT32: ("<I", 4),
    GGUF_TYPE_INT32: ("<i", 4),
    GGUF_TYPE_FLOAT32: ("<f", 4),
    GGUF_TYPE_BOOL: ("<?", 1),
    GGUF_TYPE_UINT64: ("<Q", 8),
    GGUF_TYPE_INT64: ("<q", 8),
    GGUF_TYPE_FLOAT64: ("<d", 8),
}

# GGML quantization type id -> (name, block_size, type_size_bytes)
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
}


class GGUFFormatError(ValueError):
    """Raised when a GGUF file violates structural wire format bounds."""


class BoundedGGUFReader:
    """Zero-copy GGUF reader enforcing strict remaining-byte and DoS invariants."""

    def __init__(self, fh: SeekableBinaryStream, file_size: int) -> None:
        self.fh = fh
        self.file_size = file_size
        self._array_work_items = 0
        self.last_truncated_len: int = 0
        self.last_array_heads: list[bytes] = []

    def _consume_array_work(self, count: int) -> None:
        self._array_work_items += count
        if self._array_work_items > MAX_TOTAL_ARRAY_WORK:
            raise GGUFFormatError(
                f"Cumulative GGUF array work ({self._array_work_items}) exceeded safety cap "
                f"({MAX_TOTAL_ARRAY_WORK})"
            )

    @property
    def pos(self) -> int:
        return self.fh.tell()

    @property
    def remaining(self) -> int:
        return max(0, self.file_size - self.pos)

    def read_exact(self, n: int) -> bytes:
        if n < 0 or n > self.remaining:
            raise GGUFFormatError(
                f"Unexpected EOF: requested {n} bytes at offset 0x{self.pos:x} "
                f"(remaining={self.remaining})"
            )
        data = self.fh.read(n)
        if len(data) != n:
            raise GGUFFormatError(f"Short read: expected {n} bytes, got {len(data)}")
        return data

    def skip_exact(self, n: int) -> None:
        if n < 0 or n > self.remaining:
            raise GGUFFormatError(
                f"Seek past EOF: attempted skip of {n} bytes at offset 0x{self.pos:x} "
                f"(remaining={self.remaining})"
            )
        expected = self.pos + n
        try:
            self.fh.seek(n, os.SEEK_CUR)
            actual = self.fh.tell()
        except OSError as exc:
            raise GGUFFormatError(f"Stream seek failed at offset 0x{self.pos:x}: {exc}") from exc
        if actual != expected:
            raise GGUFFormatError(
                f"Inconsistent stream seek: expected offset 0x{expected:x}, got 0x{actual:x}"
            )

    def read_u32(self) -> int:
        return int(struct.unpack("<I", self.read_exact(4))[0])

    def read_u64(self) -> int:
        return int(struct.unpack("<Q", self.read_exact(8))[0])

    def read_string(self, max_store: int = MAX_STRING_STORE_BYTES) -> tuple[str, int, bytes]:
        slen = self.read_u64()
        if slen > self.remaining:
            raise GGUFFormatError(
                f"String length {slen} exceeds remaining file bytes ({self.remaining})"
            )
        if slen <= max_store:
            raw = self.read_exact(slen)
            return raw.decode("utf-8", errors="replace"), slen, raw[:64]

        head = self.read_exact(min(slen, 4096))
        self.skip_exact(slen - len(head))
        return head.decode("utf-8", errors="replace"), slen, head[:64]

    def read_value(self, vtype: int, depth: int = 0) -> tuple[Any, bytes | None]:
        """Read a typed GGUF KV value; skips huge numeric/string arrays without allocating."""
        if depth == 0:
            self.last_truncated_len = 0
            self.last_array_heads = []
        if vtype in SCALAR_FORMATS:
            fmt, size = SCALAR_FORMATS[vtype]
            return struct.unpack(fmt, self.read_exact(size))[0], None

        if vtype == GGUF_TYPE_STRING:
            text, slen, head = self.read_string()
            if slen > MAX_STRING_STORE_BYTES:
                if depth == 0:
                    self.last_truncated_len = slen
                return f"<truncated-string:{slen}-bytes>", head
            return text, head

        if vtype == GGUF_TYPE_ARRAY:
            if depth >= MAX_ARRAY_DEPTH:
                raise GGUFFormatError(f"GGUF array nesting exceeded safety depth {MAX_ARRAY_DEPTH}")
            elem_type = self.read_u32()
            arr_len = self.read_u64()
            if arr_len > MAX_ARRAY_ELEMENTS:
                raise GGUFFormatError(f"GGUF array length {arr_len} exceeds cap {MAX_ARRAY_ELEMENTS}")

            if elem_type in SCALAR_FORMATS:
                fmt, esize = SCALAR_FORMATS[elem_type]
                total_bytes = arr_len * esize
                if total_bytes > self.remaining:
                    raise GGUFFormatError(
                        f"Array payload ({total_bytes} bytes) exceeds remaining file ({self.remaining})"
                    )
                if arr_len <= 32:
                    raw = self.read_exact(total_bytes)
                    return [struct.unpack_from(fmt, raw, i * esize)[0] for i in range(arr_len)], None
                self.skip_exact(total_bytes)
                return {"_type": "array", "elem_type": elem_type, "length": arr_len}, None

            if elem_type == GGUF_TYPE_STRING:
                if arr_len * 8 > self.remaining:
                    raise GGUFFormatError(
                        f"String array header ({arr_len} items) exceeds remaining file bytes"
                    )
                self._consume_array_work(arr_len)
                if arr_len <= 64:
                    items = []
                    for _ in range(arr_len):
                        txt, _slen, elem_head = self.read_string(max_store=65_536)
                        if elem_head:
                            self.last_array_heads.append(elem_head)
                        items.append(txt)
                    return items, None
                for _ in range(arr_len):
                    slen = self.read_u64()
                    self.skip_exact(slen)
                return {"_type": "string_array", "length": arr_len}, None

            if elem_type == GGUF_TYPE_ARRAY:
                if arr_len * 12 > self.remaining:
                    raise GGUFFormatError("Nested array length exceeds remaining file bytes")
                self._consume_array_work(arr_len)
                for _ in range(arr_len):
                    self.read_value(GGUF_TYPE_ARRAY, depth=depth + 1)
                return {"_type": "nested_array", "length": arr_len}, None

            raise GGUFFormatError(f"Unknown GGUF array element type: {elem_type}")

        raise GGUFFormatError(f"Unknown GGUF metadata value type: {vtype}")


def compute_ggml_nbytes(dims: tuple[int, ...], ggml_type: int) -> tuple[str, int | None, bool, str]:
    """Return (dtype_name, byte_size_or_none, known_dtype, error_reason)."""
    info = GGML_TYPES.get(ggml_type)
    if info is None:
        return f"UNKNOWN_{ggml_type}", None, False, ""
    name, block_size, type_size = info
    if not dims or any(d == 0 for d in dims):
        return name, 0, True, ""
    if block_size > 1 and dims[0] % block_size != 0:
        return (
            name,
            None,
            True,
            f"Leading dimension {dims[0]} is not divisible by {name} block_size={block_size}",
        )
    nelements = 1
    for dim in dims:
        nelements *= dim
        if nelements > MAX_TENSOR_ELEMENTS:
            return (
                name,
                None,
                True,
                f"Tensor element count exceeds safety ceiling ({MAX_TENSOR_ELEMENTS})",
            )
    return name, (nelements // block_size) * type_size, True, ""

"""Zero-copy streaming GGUF v2/v3 binary header, tensor-bounds, and EOF inspector."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from gguf_shield.analyzers.template_rules import scan_unicode_stego
from gguf_shield.formats.binary_utils import EXECUTABLE_MAGICS, SeekableBinaryStream
from gguf_shield.formats.gguf_bounds import (
    analyze_tensor_layout,
    validate_alignment,
    validate_split_metadata,
)
from gguf_shield.formats.gguf_cve_guards import (
    is_jinja_template_metadata_key,
    validate_tensor_integer_bounds,
    validate_vision_projector_metadata,
)
from gguf_shield.formats.gguf_types import (
    GGUF_MAGIC,
    GGUF_TYPE_ARRAY,
    GGUF_TYPE_BOOL,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
    MAX_KEY_LEN,
    MAX_KV_COUNT,
    MAX_STRING_STORE_BYTES,
    MAX_TENSOR_COUNT,
    MAX_TENSOR_DIMS,
    SUPPORTED_VERSIONS,
    BoundedGGUFReader,
    GGUFFormatError,
    compute_ggml_nbytes,
)
from gguf_shield.models import Finding, FormatReport, Severity, TensorInfo

__all__ = [
    "GGUF_MAGIC",
    "GGUF_TYPE_ARRAY",
    "GGUF_TYPE_BOOL",
    "GGUF_TYPE_STRING",
    "GGUF_TYPE_UINT32",
    "GGUFFormatError",
    "inspect_gguf",
    "inspect_gguf_stream",
]

_MAX_META_STEGO_LEN = 65_536
_MAX_TENSOR_DUP_FINDINGS = 20
_MAX_TENSOR_SHAPE_FINDINGS = 20


def _check_metadata_value(key: str, raw_head: bytes | None, findings: list[Finding]) -> bool:
    """Flag embedded executable magic bytes inside GGUF string metadata values."""
    if not raw_head or len(raw_head) < 4:
        return False
    stripped = raw_head.lstrip(b"\x00\r\n\t ")
    for magic, label, severity in EXECUTABLE_MAGICS:
        if magic == b"MZ":
            if not (stripped.startswith(b"MZ") and any(b < 0x20 or b >= 0x7F for b in stripped[2:16])):
                continue
        elif len(magic) >= 3:
            if not stripped.startswith(magic):
                continue
        else:
            continue
        findings.append(
            Finding(
                rule_id="GGUF-META-EXEC",
                severity=severity,
                category="binary_metadata",
                title=f"Executable/archive header embedded in GGUF metadata ({label})",
                message=f"Metadata key {key!r} starts with {label} magic bytes.",
                location=f"metadata:{key}",
                evidence=f"head={raw_head[:16]!r}",
                remediation="Reject this model; metadata strings must not embed executables.",
            )
        )
        return True
    return False


def inspect_gguf(path: str | Path) -> FormatReport:
    """Inspect GGUF v2/v3 file headers, tensor offsets, split metadata, and EOF bounds."""
    file_path = Path(path)
    file_size = file_path.stat().st_size
    with file_path.open("rb") as fh:
        return inspect_gguf_stream(fh, file_size, label=str(file_path))


def inspect_gguf_stream(
    fh: SeekableBinaryStream, file_size: int, *, label: str = "<stream>"
) -> FormatReport:
    """Inspect a GGUF v2/v3 seekable binary stream (local file or HTTP Range reader)."""
    findings: list[Finding] = []
    reader = BoundedGGUFReader(fh, file_size)
    if file_size < 24:
        raise GGUFFormatError(f"File too small ({file_size} bytes) to be a valid GGUF header")

    magic = reader.read_exact(4)
    if magic != GGUF_MAGIC:
        raise GGUFFormatError(f"Invalid GGUF magic {magic!r}; expected b'GGUF'")

    version = reader.read_u32()
    if version not in SUPPORTED_VERSIONS:
        raise GGUFFormatError(f"Unsupported GGUF version {version}; supported: {SUPPORTED_VERSIONS}")

    tensor_count = reader.read_u64()
    kv_count = reader.read_u64()

    if kv_count > MAX_KV_COUNT:
        raise GGUFFormatError(f"metadata_kv_count={kv_count} exceeds safety cap {MAX_KV_COUNT}")
    if tensor_count > MAX_TENSOR_COUNT:
        raise GGUFFormatError(f"tensor_count={tensor_count} exceeds safety cap {MAX_TENSOR_COUNT}")
    if kv_count * 12 > reader.remaining:
        raise GGUFFormatError(
            f"metadata_kv_count={kv_count} cannot fit in remaining {reader.remaining} bytes"
        )
    if tensor_count * 24 > reader.remaining:
        raise GGUFFormatError(
            f"tensor_count={tensor_count} cannot fit in remaining {reader.remaining} bytes"
        )

    metadata: dict[str, Any] = {}
    chat_templates: dict[str, str] = {}
    dup_keys: set[str] = set()
    dup_tpl_counter = 0
    for _ in range(kv_count):
        key, klen, _ = reader.read_string(max_store=MAX_KEY_LEN)
        if klen == 0 or klen > MAX_KEY_LEN:
            raise GGUFFormatError(f"Invalid GGUF metadata key length: {klen}")
        vtype = reader.read_u32()
        val, raw_head = reader.read_value(vtype)
        _check_metadata_value(key, raw_head, findings)
        for elem_idx, elem_head in enumerate(reader.last_array_heads):
            if _check_metadata_value(f"{key}[{elem_idx}]", elem_head, findings):
                break

        if key in metadata and key not in dup_keys:
            dup_keys.add(key)
            findings.append(
                Finding(
                    rule_id="GGUF-META-DUPKEY",
                    severity=Severity.HIGH,
                    category="binary_metadata",
                    title=f"Duplicate GGUF metadata key detected: {key}",
                    message=(
                        f"Metadata key {key!r} appears multiple times; first-wins vs last-wins "
                        "parsers can disagree on security-sensitive fields like chat_template."
                    ),
                    location=f"metadata:{key}",
                    evidence=key,
                    remediation="Reject or rebuild the GGUF file with unique metadata keys.",
                )
            )
        metadata[key] = val

        is_tpl_key = is_jinja_template_metadata_key(key)
        if is_tpl_key and reader.last_truncated_len > MAX_STRING_STORE_BYTES:
            findings.append(
                Finding(
                    rule_id="GGUF-META-OVERSIZE",
                    severity=Severity.HIGH,
                    category="binary_metadata",
                    title=f"Oversized chat_template metadata exceeds analysis cap ({key})",
                    message=(
                        f"Metadata key {key!r} is {reader.last_truncated_len} bytes (> {MAX_STRING_STORE_BYTES}), "
                        "which can hide SSTI/prompt-injection payloads past static inspection bounds."
                    ),
                    location=f"metadata:{key}",
                    evidence=f"bytes={reader.last_truncated_len}",
                    remediation="Reject models with abnormally huge chat_template metadata strings.",
                )
            )
        elif is_tpl_key and isinstance(val, str):
            if key in chat_templates:
                dup_tpl_counter += 1
                chat_templates[f"{key}#dup{dup_tpl_counter}"] = val
            else:
                chat_templates[key] = val
        elif isinstance(val, str) and val and len(val) <= _MAX_META_STEGO_LEN:
            scan_unicode_stego(val, f"metadata:{key}", findings)

    alignment = validate_alignment(metadata, findings)
    is_sharded, split_no, split_count = validate_split_metadata(metadata, findings)
    validate_vision_projector_metadata(metadata, findings)

    tensors: list[TensorInfo] = []
    seen_names: set[str] = set()
    unknown_types: set[int] = set()
    dup_reported = 0
    shape_reported = 0
    for idx in range(tensor_count):
        tname, tlen, _ = reader.read_string(max_store=MAX_KEY_LEN)
        if tlen == 0 or tlen > MAX_KEY_LEN:
            raise GGUFFormatError(f"Invalid tensor name length {tlen} at index {idx}")
        if tname in seen_names:
            dup_reported += 1
            if dup_reported <= _MAX_TENSOR_DUP_FINDINGS:
                findings.append(
                    Finding(
                        rule_id="GGUF-TENSOR-DUP",
                        severity=Severity.HIGH,
                        category="binary_structure",
                        title="Duplicate tensor name in GGUF header",
                        message=f"Tensor {tname!r} appears more than once in the tensor table.",
                        location=f"tensor:{tname}",
                    )
                )
        seen_names.add(tname)

        n_dims = reader.read_u32()
        if n_dims > MAX_TENSOR_DIMS:
            raise GGUFFormatError(f"Tensor {tname!r} has {n_dims} dimensions (cap={MAX_TENSOR_DIMS})")
        dims = tuple(reader.read_u64() for _ in range(n_dims))
        ggml_type = reader.read_u32()
        offset = reader.read_u64()

        dtype_name, nbytes, known, err_msg = compute_ggml_nbytes(dims, ggml_type)
        validate_tensor_integer_bounds(tname, dims, offset, nbytes, findings)
        if not known:
            unknown_types.add(ggml_type)
        elif err_msg:
            shape_reported += 1
            if shape_reported <= _MAX_TENSOR_SHAPE_FINDINGS:
                findings.append(
                    Finding(
                        rule_id="GGUF-TENSOR-SHAPE",
                        severity=Severity.HIGH,
                        category="binary_structure",
                        title="Invalid quantized tensor dimensions",
                        message=f"Tensor {tname!r}: {err_msg}.",
                        location=f"tensor:{tname}",
                    )
                )

        tensors.append(
            TensorInfo(
                name=tname,
                dimensions=dims,
                dtype=dtype_name,
                offset=offset,
                nbytes=nbytes,
                known_dtype=known,
            )
        )

    if unknown_types:
        findings.append(
            Finding(
                rule_id="GGUF-FMT-UNKNOWN-TYPE",
                severity=Severity.INFO,
                category="binary_structure",
                title="Unrecognized GGML quantization type ID(s)",
                message=(
                    f"Encountered unrecognized GGML type IDs {sorted(unknown_types)}; "
                    "exact byte-end bounds may be partial for those tensors."
                ),
                location="tensor_table",
                evidence=str(sorted(unknown_types)),
            )
        )

    header_end = reader.pos
    tensor_data_start, declared_data_end, trailing_bytes = analyze_tensor_layout(
        fh,
        tensors=tensors,
        header_end=header_end,
        file_size=file_size,
        alignment=alignment,
        findings=findings,
    )

    return FormatReport(
        path=label,
        file_format="gguf",
        format_version=f"v{version}",
        file_size=file_size,
        header_end=header_end,
        tensor_data_start=tensor_data_start,
        declared_data_end=declared_data_end,
        trailing_bytes=trailing_bytes,
        alignment=alignment,
        tensor_count=tensor_count,
        metadata_count=kv_count,
        metadata=metadata,
        tensors=tensors,
        chat_templates=chat_templates,
        findings=findings,
        is_sharded=is_sharded,
        split_no=split_no,
        split_count=split_count,
    )

"""Zero-copy Safetensors binary header, tensor-bounds, and EOF inspector."""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

from gguf_shield.analyzers.template_rules import scan_text_payloads, scan_unicode_stego
from gguf_shield.formats.binary_utils import (
    SeekableBinaryStream,
    inspect_slack_gap,
    inspect_trailing_eof,
)
from gguf_shield.formats.hf_supply_chain_audit import (
    audit_safetensors_header_hygiene,
    scan_metadata_ssrf,
)
from gguf_shield.models import Finding, FormatReport, Severity, TensorInfo

MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024  # 100 MiB per Hugging Face spec
MAX_SAFETENSORS_DIMS = 32
MAX_SAFETENSORS_EXPECTED_BYTES = 1 << 64
MAX_GAP_INSPECTIONS = 16

SAFETENSORS_DTYPE_BITS: dict[str, int] = {
    "BOOL": 8,
    "U8": 8,
    "I8": 8,
    "F8_E5M2": 8,
    "F8_E4M3": 8,
    "F8_E8M0": 8,
    "F6_E3M2": 6,
    "F6_E2M3": 6,
    "I16": 16,
    "U16": 16,
    "F16": 16,
    "BF16": 16,
    "I32": 32,
    "U32": 32,
    "F32": 32,
    "I64": 64,
    "U64": 64,
    "F64": 64,
    "C64": 64,
    "F4": 4,
}


class SafetensorsFormatError(ValueError):
    """Raised when a safetensors header violates wire-format invariants."""


def _expected_nbytes(dtype: str, shape: tuple[int, ...]) -> tuple[int | None, bool]:
    bits = SAFETENSORS_DTYPE_BITS.get(dtype)
    if bits is None:
        return None, False
    if any(d == 0 for d in shape):
        return 0, True
    nelements = 1
    for dim in shape:
        nelements *= dim
        if nelements * bits > MAX_SAFETENSORS_EXPECTED_BYTES * 8:
            return -1, True
    total_bits = nelements * bits
    if total_bits % 8 != 0:
        return (total_bits + 7) // 8, True
    return total_bits // 8, True


def _is_nonneg_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _format_shape_summary(shape: tuple[int, ...]) -> str:
    parts = [f">2^64({d.bit_length()}b)" if d > (1 << 64) else str(d) for d in shape]
    return "[" + ", ".join(parts) + "]"


def _reject_json_constant(token: str) -> Any:
    raise SafetensorsFormatError(f"Non-standard JSON constant {token!r} in safetensors header")


def _parse_header_detecting_duplicates(
    header_text: str,
) -> tuple[Any, list[str], list[tuple[str, Any]]]:
    """Parse safetensors JSON header while preserving duplicate keys and shadowed values."""
    duplicates: list[str] = []
    seen_dups: set[str] = set()
    shadowed: list[tuple[str, Any]] = []

    def _hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                if k not in seen_dups:
                    seen_dups.add(k)
                    duplicates.append(k)
                shadowed.append((k, obj[k]))
            obj[k] = v
        return obj

    parsed = json.loads(header_text, object_pairs_hook=_hook, parse_constant=_reject_json_constant)
    return parsed, duplicates, shadowed


def _audit_metadata_str(
    key: str,
    val: str,
    chat_templates: dict[str, str],
    findings: list[Finding],
    seen_payloads: set[tuple[str, str]],
) -> None:
    loc = f"metadata:{key}"
    scan_unicode_stego(val, loc, findings)
    scan_text_payloads(val, loc, findings, False, seen_payloads)
    k_low = key.lower()
    if "template" in k_low or "jinja" in k_low or "{{" in val or "{%" in val:
        chat_templates[key] = val


def inspect_safetensors(path: str | Path) -> FormatReport:
    """Inspect a .safetensors header, tensor data_offsets, __metadata__, and EOF bounds."""
    file_path = Path(path)
    file_size = file_path.stat().st_size
    with file_path.open("rb") as fh:
        return inspect_safetensors_stream(fh, file_size, label=str(file_path))


def inspect_safetensors_stream(
    fh: SeekableBinaryStream, file_size: int, *, label: str = "<stream>"
) -> FormatReport:
    """Inspect a .safetensors seekable binary stream (local file or HTTP Range reader)."""
    findings: list[Finding] = []

    if file_size < 8:
        raise SafetensorsFormatError(f"File too small ({file_size} bytes) for safetensors header")

    header_len = int(struct.unpack("<Q", fh.read(8))[0])
    if header_len == 0:
        raise SafetensorsFormatError("Safetensors header length is 0")
    if header_len > MAX_SAFETENSORS_HEADER_BYTES:
        raise SafetensorsFormatError(
            f"Safetensors header length {header_len} exceeds 100 MiB safety cap"
        )
    if 8 + header_len > file_size:
        raise SafetensorsFormatError(
            f"Safetensors header length {header_len} exceeds file size {file_size}"
        )

    raw_header = fh.read(header_len)
    if len(raw_header) != header_len:
        raise SafetensorsFormatError(
            f"Truncated safetensors header: expected {header_len} bytes, got {len(raw_header)}"
        )
    try:
        clean_header = raw_header[3:] if raw_header.startswith(b"\xef\xbb\xbf") else raw_header
        clean_header = clean_header.rstrip(b"\x00")
        header_text = clean_header.decode("utf-8")
        parsed, duplicate_keys, shadowed_entries = _parse_header_detecting_duplicates(header_text)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise SafetensorsFormatError(f"Malformed safetensors JSON header: {exc}") from exc

    if not isinstance(parsed, dict):
        raise SafetensorsFormatError("Safetensors JSON header root must be an object")

    findings.extend(audit_safetensors_header_hygiene(raw_header, parsed))

    if duplicate_keys:
        findings.append(
            Finding(
                rule_id="ST-HEADER-DUPKEY",
                severity=Severity.HIGH,
                category="binary_structure",
                title="Duplicate JSON keys in safetensors header",
                message=(
                    "Safetensors JSON header contains duplicate keys, which can trigger "
                    "parser-differential smuggling between Python and Rust loaders."
                ),
                location="header:json",
                evidence=", ".join(duplicate_keys[:8]),
            )
        )

    tensor_data_start = 8 + header_len
    metadata: dict[str, Any] = {}
    chat_templates: dict[str, str] = {}
    seen_meta_payloads: set[tuple[str, str]] = set()

    raw_meta = parsed.get("__metadata__")
    if raw_meta is not None:
        if not isinstance(raw_meta, dict):
            findings.append(
                Finding(
                    rule_id="ST-META-INVALID",
                    severity=Severity.MEDIUM,
                    category="binary_structure",
                    title="Invalid __metadata__ block in safetensors header",
                    message="__metadata__ must be a JSON object mapping strings to strings.",
                    location="metadata:__metadata__",
                )
            )
        else:
            non_str_keys: list[str] = []
            for k, v in raw_meta.items():
                k_str = str(k)
                metadata[k_str] = v
                if not isinstance(v, str):
                    non_str_keys.append(k_str)
                else:
                    _audit_metadata_str(k_str, v, chat_templates, findings, seen_meta_payloads)
            findings.extend(scan_metadata_ssrf(raw_meta, location_prefix="metadata"))
            if non_str_keys:
                findings.append(
                    Finding(
                        rule_id="ST-META-INVALID",
                        severity=Severity.MEDIUM,
                        category="binary_structure",
                        title="Non-string values in safetensors __metadata__ block",
                        message=(
                            "Safetensors spec requires __metadata__ values to be strings; "
                            f"found non-string entries for keys: {', '.join(non_str_keys[:8])}."
                        ),
                        location="metadata:__metadata__",
                        evidence=", ".join(non_str_keys[:8]),
                    )
                )

    # Audit shadowed duplicate __metadata__ blocks or string entries so first-key-wins payloads are caught.
    for dup_idx, (sk, sv) in enumerate(shadowed_entries, start=1):
        if sk == "__metadata__" and isinstance(sv, dict):
            findings.extend(scan_metadata_ssrf(sv, location_prefix=f"metadata#dup{dup_idx}"))
            for mk, mv in sv.items():
                if isinstance(mv, str):
                    _audit_metadata_str(f"{mk}#dup{dup_idx}", mv, chat_templates, findings, seen_meta_payloads)
        elif isinstance(sv, str):
            _audit_metadata_str(f"{sk}#dup{dup_idx}", sv, chat_templates, findings, seen_meta_payloads)

    tensors: list[TensorInfo] = []
    intervals: list[tuple[int, int, str]] = []
    max_rel_end = 0

    for name, entry in parsed.items():
        if name == "__metadata__":
            continue
        if not isinstance(entry, dict):
            raise SafetensorsFormatError(f"Tensor entry {name!r} must be a JSON object")

        dtype = str(entry.get("dtype", ""))
        raw_shape = entry.get("shape")
        raw_offsets = entry.get("data_offsets")
        if (
            not isinstance(raw_shape, list)
            or len(raw_shape) > MAX_SAFETENSORS_DIMS
            or not all(_is_nonneg_int(d) for d in raw_shape)
            or not isinstance(raw_offsets, list)
            or len(raw_offsets) != 2
            or not all(_is_nonneg_int(o) for o in raw_offsets)
        ):
            raise SafetensorsFormatError(
                f"Tensor {name!r} has malformed shape or data_offsets"
            )

        shape = tuple(raw_shape)
        start, end = raw_offsets[0], raw_offsets[1]
        if end < start:
            findings.append(
                Finding(
                    rule_id="ST-TENSOR-OFFSETS",
                    severity=Severity.HIGH,
                    category="binary_structure",
                    title="Inverted tensor data_offsets in safetensors header",
                    message=f"Tensor {name!r} has data_offsets=[{start}, {end}] with end < start.",
                    location=f"tensor:{name}",
                )
            )
            continue

        span = end - start
        expected, known = _expected_nbytes(dtype, shape)
        if not known:
            findings.append(
                Finding(
                    rule_id="ST-FMT-UNKNOWN-DTYPE",
                    severity=Severity.INFO,
                    category="binary_structure",
                    title="Unrecognized safetensors dtype",
                    message=f"Tensor {name!r} uses unrecognized dtype {dtype!r}.",
                    location=f"tensor:{name}",
                )
            )
        elif expected is not None and (expected == -1 or span != expected):
            req_desc = (
                "more than 2^64 bytes (overflows 64-bit bounds)"
                if expected == -1
                else f"{expected} bytes"
            )
            findings.append(
                Finding(
                    rule_id="ST-TENSOR-SIZE",
                    severity=Severity.HIGH,
                    category="binary_structure",
                    title="Tensor data_offsets byte span disagrees with dtype * shape",
                    message=(
                        f"Tensor {name!r} ({dtype}, shape={_format_shape_summary(shape)}) "
                        f"declares {span} bytes but dtype*shape requires {req_desc}."
                    ),
                    location=f"tensor:{name}",
                )
            )

        if tensor_data_start + end > file_size:
            findings.append(
                Finding(
                    rule_id="ST-TENSOR-OOB",
                    severity=Severity.HIGH,
                    category="binary_structure",
                    title="Safetensors tensor extends past end of file",
                    message=(
                        f"Tensor {name!r} ends at 0x{tensor_data_start + end:x} "
                        f"> file_size 0x{file_size:x}."
                    ),
                    location=f"tensor:{name}",
                )
            )

        if end > max_rel_end:
            max_rel_end = end
        if span > 0:
            intervals.append((start, end, name))

        tensors.append(
            TensorInfo(
                name=name,
                dimensions=shape,
                dtype=dtype,
                offset=start,
                nbytes=span,
                known_dtype=known,
            )
        )

    intervals.sort(key=lambda item: (item[0], item[1]))
    overlaps = 0
    gaps_checked = 0
    if intervals:
        if intervals[0][0] > 0 and tensor_data_start < file_size:
            front_len = min(intervals[0][0], file_size - tensor_data_start)
            gaps_checked += 1
            findings.extend(
                inspect_slack_gap(
                    fh,
                    tensor_data_start,
                    front_len,
                    region=f"front_gap_before:{intervals[0][2]}",
                    rule_prefix="ST",
                )
            )
        max_start, max_end, max_name = intervals[0]
        for c_start, c_end, c_name in intervals[1:]:
            if c_start < max_end:
                overlaps += 1
                if overlaps <= 5:
                    findings.append(
                        Finding(
                            rule_id="ST-TENSOR-OVERLAP",
                            severity=Severity.HIGH,
                            category="binary_structure",
                            title="Overlapping tensor byte ranges in safetensors",
                            message=(
                                f"Tensor {c_name!r} (start=0x{c_start:x}) overlaps "
                                f"{max_name!r} ([0x{max_start:x}, 0x{max_end:x}))."
                            ),
                            location=f"tensor:{c_name}",
                        )
                    )
            elif c_start > max_end and gaps_checked < MAX_GAP_INSPECTIONS:
                gap_abs = tensor_data_start + max_end
                if gap_abs < file_size:
                    gap_len = min(c_start - max_end, file_size - gap_abs)
                    gaps_checked += 1
                    findings.extend(
                        inspect_slack_gap(
                            fh,
                            gap_abs,
                            gap_len,
                            region=f"gap_{max_name}_to_{c_name}",
                            rule_prefix="ST",
                        )
                    )
            if c_end > max_end:
                max_start, max_end, max_name = c_start, c_end, c_name

    declared_data_end = tensor_data_start + max_rel_end
    trailing_bytes = max(0, file_size - declared_data_end)
    if declared_data_end <= file_size:
        findings.extend(
            inspect_trailing_eof(
                fh=fh,
                declared_eof=declared_data_end,
                file_size=file_size,
                alignment_slack=16,
                rule_prefix="ST",
            )
        )

    return FormatReport(
        path=label,
        file_format="safetensors",
        format_version="1",
        file_size=file_size,
        header_end=tensor_data_start,
        tensor_data_start=tensor_data_start,
        declared_data_end=declared_data_end,
        trailing_bytes=trailing_bytes,
        alignment=1,
        tensor_count=len(tensors),
        metadata_count=len(metadata),
        metadata=metadata,
        tensors=tensors,
        chat_templates=chat_templates,
        findings=findings,
    )

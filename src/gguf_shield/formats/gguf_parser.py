"""Zero-copy streaming GGUF v2/v3 binary header, tensor-bounds, and EOF inspector."""
from __future__ import annotations

from pathlib import Path
from typing import Any, BinaryIO

from gguf_shield.formats.binary_utils import (
    EXECUTABLE_MAGICS,
    align_up,
    inspect_slack_gap,
    inspect_trailing_eof,
)
from gguf_shield.formats.gguf_types import (
    GGUF_MAGIC,
    GGUF_TYPE_ARRAY,
    GGUF_TYPE_BOOL,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
    MAX_ALIGNMENT,
    MAX_KEY_LEN,
    MAX_KV_COUNT,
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


def _check_metadata_value(key: str, raw_head: bytes | None, findings: list[Finding]) -> None:
    """Flag embedded executable magic bytes inside GGUF string metadata values."""
    if not raw_head or len(raw_head) < 4:
        return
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
        return


def inspect_gguf(path: str | Path) -> FormatReport:
    """Inspect GGUF v2/v3 file headers, tensor offsets, split metadata, and EOF bounds."""
    file_path = Path(path)
    file_size = file_path.stat().st_size
    with file_path.open("rb") as fh:
        return inspect_gguf_stream(fh, file_size, label=str(file_path))


def inspect_gguf_stream(fh: BinaryIO, file_size: int, *, label: str = "<stream>") -> FormatReport:
    """Inspect a GGUF v2/v3 seekable binary stream (local file or HTTP Range reader)."""
    findings: list[Finding] = []

    if True:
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
            if "chat_template" in key.lower() and isinstance(val, str):
                if key in chat_templates:
                    dup_tpl_counter += 1
                    chat_templates[f"{key}#dup{dup_tpl_counter}"] = val
                else:
                    chat_templates[key] = val

        raw_align = metadata.get("general.alignment", 32)
        alignment = 32
        if (
            isinstance(raw_align, int)
            and raw_align > 0
            and (raw_align & (raw_align - 1)) == 0
            and raw_align <= MAX_ALIGNMENT
        ):
            alignment = raw_align
        else:
            findings.append(
                Finding(
                    rule_id="GGUF-FMT-ALIGN",
                    severity=Severity.HIGH,
                    category="binary_structure",
                    title="Invalid general.alignment metadata value",
                    message=(
                        f"general.alignment={raw_align!r} is not a valid power of two <= {MAX_ALIGNMENT}; "
                        "falling back to 32."
                    ),
                    location="metadata:general.alignment",
                    evidence=str(raw_align),
                )
            )

        split_no = metadata.get("split.no")
        split_count = metadata.get("split.count")
        is_sharded = split_no is not None or split_count is not None
        if is_sharded:
            valid_split = (
                isinstance(split_no, int)
                and isinstance(split_count, int)
                and split_count > 1
                and 0 <= split_no < split_count
            )
            if not valid_split:
                findings.append(
                    Finding(
                        rule_id="GGUF-FMT-SPLIT",
                        severity=Severity.MEDIUM,
                        category="binary_structure",
                        title="Inconsistent GGUF split-shard metadata",
                        message=(
                            f"Expected 0 <= split.no < split.count and split.count > 1; "
                            f"got split.no={split_no!r}, split.count={split_count!r}."
                        ),
                        location="metadata:split",
                    )
                )

        tensors: list[TensorInfo] = []
        seen_names: set[str] = set()
        unknown_types: set[int] = set()
        for idx in range(tensor_count):
            tname, tlen, _ = reader.read_string(max_store=MAX_KEY_LEN)
            if tlen == 0 or tlen > MAX_KEY_LEN:
                raise GGUFFormatError(f"Invalid tensor name length {tlen} at index {idx}")
            if tname in seen_names:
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
            if not known:
                unknown_types.add(ggml_type)
            elif err_msg:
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
        tensor_data_start = align_up(header_end, alignment) if tensor_count > 0 else header_end
        if tensor_count > 0 and header_end < tensor_data_start <= file_size:
            findings.extend(
                inspect_slack_gap(
                    fh,
                    header_end,
                    tensor_data_start - header_end,
                    region="pre_tensor_alignment",
                    rule_prefix="GGUF",
                )
            )
        if tensor_count > 0 and tensor_data_start > file_size:
            findings.append(
                Finding(
                    rule_id="GGUF-FMT-TRUNCATED",
                    severity=Severity.HIGH,
                    category="binary_structure",
                    title="Truncated GGUF alignment padding before tensor section",
                    message=(
                        f"Aligned tensor_data_start (0x{tensor_data_start:x}) exceeds "
                        f"file_size (0x{file_size:x})."
                    ),
                    location=f"offset:0x{header_end:x}",
                )
            )

        intervals: list[tuple[int, int, str]] = []
        max_rel_end = 0
        all_sizes_known = True
        for t in tensors:
            if t.offset % alignment != 0:
                findings.append(
                    Finding(
                        rule_id="GGUF-TENSOR-UNALIGNED",
                        severity=Severity.LOW,
                        category="binary_structure",
                        title="Unaligned tensor offset",
                        message=f"Tensor {t.name!r} offset 0x{t.offset:x} is not a multiple of alignment={alignment}.",
                        location=f"tensor:{t.name}",
                    )
                )
            if t.nbytes is None:
                all_sizes_known = False
                if tensor_data_start + t.offset > file_size:
                    findings.append(
                        Finding(
                            rule_id="GGUF-TENSOR-OOB",
                            severity=Severity.HIGH,
                            category="binary_structure",
                            title="Tensor offset points past end of file",
                            message=(
                                f"Tensor {t.name!r} starts at 0x{tensor_data_start + t.offset:x} "
                                f"> file_size 0x{file_size:x}."
                            ),
                            location=f"tensor:{t.name}",
                        )
                    )
                continue

            rel_end = t.offset + t.nbytes
            abs_end = tensor_data_start + rel_end
            if abs_end > file_size:
                findings.append(
                    Finding(
                        rule_id="GGUF-TENSOR-OOB",
                        severity=Severity.HIGH,
                        category="binary_structure",
                        title="Tensor data extends past end of file",
                        message=(
                            f"Tensor {t.name!r} spans [0x{tensor_data_start + t.offset:x}, 0x{abs_end:x}), "
                            f"exceeding file size 0x{file_size:x}."
                        ),
                        location=f"tensor:{t.name}",
                    )
                )
            if rel_end > max_rel_end:
                max_rel_end = rel_end
            if t.nbytes > 0:
                intervals.append((t.offset, rel_end, t.name))

        intervals.sort(key=lambda item: (item[0], item[1]))
        unknown_offsets = [t.offset for t in tensors if t.nbytes is None]
        gap_floor = min(alignment, 32)
        overlap_reported = 0
        slack_gaps: list[tuple[int, int]] = []

        def _has_unknown_in_range(rel_start: int, rel_end: int) -> bool:
            return any(rel_start <= uo < rel_end for uo in unknown_offsets)

        if intervals:
            if (
                intervals[0][0] >= gap_floor
                and tensor_data_start + intervals[0][0] <= file_size
                and not _has_unknown_in_range(0, intervals[0][0])
            ):
                slack_gaps.append((tensor_data_start, intervals[0][0]))
            max_start, max_end, max_name = intervals[0]
            for cur_start, cur_end, cur_name in intervals[1:]:
                if cur_start < max_end:
                    overlap_reported += 1
                    if overlap_reported <= 5:
                        findings.append(
                            Finding(
                                rule_id="GGUF-TENSOR-OVERLAP",
                                severity=Severity.HIGH,
                                category="binary_structure",
                                title="Overlapping tensor byte ranges detected",
                                message=(
                                    f"Tensor {cur_name!r} (offset 0x{cur_start:x}) overlaps "
                                    f"{max_name!r} ([0x{max_start:x}, 0x{max_end:x}))."
                                ),
                                location=f"tensor:{cur_name}",
                            )
                        )
                elif (
                    cur_start - max_end >= gap_floor
                    and tensor_data_start + cur_start <= file_size
                    and not _has_unknown_in_range(max_end, cur_start)
                ):
                    slack_gaps.append((tensor_data_start + max_end, cur_start - max_end))
                if cur_end > max_end:
                    max_start, max_end, max_name = cur_start, cur_end, cur_name

        if slack_gaps:
            for gap_off, gap_len in sorted(slack_gaps, key=lambda g: g[1], reverse=True)[:16]:
                findings.extend(
                    inspect_slack_gap(
                        fh,
                        gap_off,
                        gap_len,
                        region="inter_tensor_gap",
                        rule_prefix="GGUF",
                    )
                )

        declared_data_end = tensor_data_start + max_rel_end
        trailing_bytes = max(0, file_size - declared_data_end)
        if all_sizes_known and declared_data_end <= file_size:
            findings.extend(
                inspect_trailing_eof(
                    fh=fh,
                    declared_eof=declared_data_end,
                    file_size=file_size,
                    alignment_slack=max(alignment, 64),
                    rule_prefix="GGUF",
                )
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
        split_no=split_no if isinstance(split_no, int) else None,
        split_count=split_count if isinstance(split_count, int) else None,
    )

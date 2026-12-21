"""GGUF alignment, split-shard, tensor interval, slack-gap, and EOF bounds validation."""
from __future__ import annotations

from typing import Any

from gguf_shield.formats.binary_utils import (
    SeekableBinaryStream,
    align_up,
    inspect_slack_gap,
    inspect_trailing_eof,
    inspect_trailing_exec_only,
)
from gguf_shield.formats.gguf_types import MAX_ALIGNMENT
from gguf_shield.models import Finding, Severity, TensorInfo

_MAX_PER_RULE_TENSOR_FINDINGS = 20


def validate_alignment(metadata: dict[str, Any], findings: list[Finding]) -> int:
    """Validate `general.alignment` strictly as non-bool power-of-two int <= MAX_ALIGNMENT."""
    raw_align = metadata.get("general.alignment", 32)
    if (
        not isinstance(raw_align, bool)
        and isinstance(raw_align, int)
        and raw_align > 0
        and (raw_align & (raw_align - 1)) == 0
        and raw_align <= MAX_ALIGNMENT
    ):
        return raw_align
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
    return 32


def validate_split_metadata(
    metadata: dict[str, Any],
    findings: list[Finding],
) -> tuple[bool, int | None, int | None]:
    """Validate `split.no` and `split.count` strictly rejecting booleans."""
    split_no = metadata.get("split.no")
    split_count = metadata.get("split.count")
    is_sharded = split_no is not None or split_count is not None
    if is_sharded:
        valid_split = (
            not isinstance(split_no, bool)
            and not isinstance(split_count, bool)
            and isinstance(split_no, int)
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
    clean_no = split_no if isinstance(split_no, int) and not isinstance(split_no, bool) else None
    clean_cnt = split_count if isinstance(split_count, int) and not isinstance(split_count, bool) else None
    return is_sharded, clean_no, clean_cnt


def analyze_tensor_layout(
    fh: SeekableBinaryStream,
    *,
    tensors: list[TensorInfo],
    header_end: int,
    file_size: int,
    alignment: int,
    findings: list[Finding],
) -> tuple[int, int, int]:
    """Validate tensor bounds, alignment, overlaps, slack gaps, and trailing EOF bytes."""
    tensor_count = len(tensors)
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
    unaligned_reported = 0
    oob_reported = 0

    for t in tensors:
        if t.offset % alignment != 0:
            unaligned_reported += 1
            if unaligned_reported <= _MAX_PER_RULE_TENSOR_FINDINGS:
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
                oob_reported += 1
                if oob_reported <= _MAX_PER_RULE_TENSOR_FINDINGS:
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
            oob_reported += 1
            if oob_reported <= _MAX_PER_RULE_TENSOR_FINDINGS:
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
    if declared_data_end <= file_size:
        if all_sizes_known:
            findings.extend(
                inspect_trailing_eof(
                    fh=fh,
                    declared_eof=declared_data_end,
                    file_size=file_size,
                    alignment_slack=max(alignment, 64),
                    rule_prefix="GGUF",
                )
            )
        else:
            findings.extend(
                inspect_trailing_exec_only(
                    fh=fh,
                    declared_eof=declared_data_end,
                    file_size=file_size,
                    rule_prefix="GGUF",
                )
            )

    return tensor_data_start, declared_data_end, trailing_bytes

"""Constants, finding factories, and external-data validation helpers for static ONNX scanning."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from gguf_shield.models import Finding, FormatReport, Severity, TensorInfo

MAX_TENSORS_RECORDED = 2048
MAX_SUBGRAPH_DEPTH = 16
MAX_CUSTOM_OP_FINDINGS = 32
MAX_WIRE_FIELDS = 250_000

SAFE_ONNX_DOMAINS: frozenset[str] = frozenset({
    "",
    "ai.onnx",
    "ai.onnx.ml",
    "ai.onnx.preview.training",
    "com.microsoft",
    "com.microsoft.mlfeaturizer",
    "com.microsoft.dml",
    "org.pytorch.aten",
})
DANGEROUS_OP_NAMES: frozenset[str] = frozenset({
    "pyop",
    "pythonop",
    "pythonfunction",
    "pyfunc",
    "shellop",
    "execop",
})
ONNX_DTYPES: dict[int, str] = {
    1: "FLOAT", 2: "UINT8", 3: "INT8", 4: "UINT16", 5: "INT16",
    6: "INT32", 7: "INT64", 8: "STRING", 9: "BOOL", 10: "FLOAT16",
    11: "DOUBLE", 12: "UINT32", 13: "UINT64", 16: "BFLOAT16",
}

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]{1,15}:")


def is_unsafe_external_location(loc: str) -> str | None:
    """Return a rejection reason if an ONNX external_data location escapes or uses URIs/control chars."""
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in (loc or "")):
        return "control character or NUL byte in external_data path"
    val = (loc or "").strip()
    if not val:
        return "empty external_data location"
    if _URI_SCHEME_RE.match(val):
        return f"external URI scheme ({val.split(':', 1)[0]}:)"
    norm = val.replace("\\", "/")
    if norm in (".", "./") or norm.startswith(("/", "//", "~")):
        return "absolute, home-relative, or UNC filesystem path"
    if _WINDOWS_DRIVE_RE.match(val):
        return "Windows drive-prefixed filesystem path"
    if any(part == ".." for part in norm.split("/")):
        return "parent-directory '..' path traversal"
    return None


def check_local_external_symlink(base_dir: Path | None, loc: str) -> str | None:
    """If scanning an on-disk ONNX file, verify relative external_data does not symlink out of base_dir."""
    if base_dir is None:
        return None
    norm = loc.strip().replace("\\", "/")
    candidate = base_dir / norm
    if not candidate.is_symlink() and not candidate.exists():
        return None
    try:
        root_resolved = base_dir.resolve()
        resolved = candidate.resolve()
    except (OSError, RuntimeError):
        return "symlink loop or unresolvable external_data target"
    if root_resolved not in resolved.parents:
        return "local symlink escapes model directory"
    return None


def make_extdata_finding(display_path: str, graph_name: str, tensor_name: str, loc: str, reason: str) -> Finding:
    """Build a CRITICAL finding for unsafe TensorProto.external_data location."""
    return Finding(
        rule_id="ONNX-EXTDATA-001",
        severity=Severity.CRITICAL,
        category="onnx_external_data",
        title=f"Unsafe ONNX external_data location on tensor {tensor_name!r}",
        message=(
            f"Initializer `{tensor_name}` in graph `{graph_name}` specifies external_data "
            f"location `{loc}` ({reason}), risking arbitrary file read or remote fetch."
        ),
        location=f"{display_path}:tensor:{tensor_name}",
        evidence=loc[:140],
        remediation="Allow only relative sibling weight filenames without '..' traversal or URIs.",
    )


def make_custom_op_finding(
    domain: str,
    op_type: str,
    location: str,
    context_label: str,
    *,
    is_danger_op: bool,
) -> Finding:
    """Build a finding for dangerous Python/code ops or untrusted custom ONNX domains."""
    sev = Severity.CRITICAL if is_danger_op else Severity.HIGH
    title = (
        f"Arbitrary Python/code execution ONNX operator {op_type!r}"
        if is_danger_op
        else f"Custom external ONNX operator domain {domain!r} ({op_type})"
    )
    return Finding(
        rule_id="ONNX-OP-001",
        severity=sev,
        category="onnx_custom_op",
        title=title,
        message=(
            f"{context_label} uses operator `{op_type}` in domain `{domain or 'ai.onnx'}`"
            " which requires custom runtime plugins or Python code execution."
        ),
        location=location,
        evidence=f"{domain}:{op_type}"[:140],
        remediation="Accept only standard ONNX / ONNX Runtime ops; reject PyOp and untrusted custom domains.",
    )


def make_depth_finding(location: str) -> Finding:
    """Build a HIGH finding when ONNX subgraph nesting exceeds MAX_SUBGRAPH_DEPTH."""
    return Finding(
        rule_id="ONNX-DEPTH-001",
        severity=Severity.HIGH,
        category="binary_structure",
        title="ONNX subgraph nesting depth exceeded safety cap",
        message=(
            f"Subgraph nesting exceeded max depth ({MAX_SUBGRAPH_DEPTH}); "
            "deep nesting can conceal malicious operators or external_data payloads."
        ),
        location=location,
        evidence=f"depth>{MAX_SUBGRAPH_DEPTH}",
    )


def make_malformed_finding(label: str, title: str, message: str, evidence: str = "") -> Finding:
    """Build a HIGH finding for empty, malformed, or invalid ONNX ModelProto files."""
    return Finding(
        rule_id="ONNX-MALFORMED-001",
        severity=Severity.HIGH,
        category="binary_structure",
        title=title,
        message=message,
        location=label,
        evidence=evidence[:140],
    )


def build_onnx_report(
    *,
    label: str,
    file_size: int,
    ir_version: int | None,
    producer_name: str,
    producer_version: str,
    opsets: list[tuple[str, int]],
    metadata_props: dict[str, str],
    custom_domains: set[str],
    tensor_count: int,
    tensors: list[TensorInfo],
    chat_templates: dict[str, str],
    findings: list[Finding],
) -> FormatReport:
    """Assemble final FormatReport for an inspected ONNX ModelProto."""
    meta: dict[str, Any] = {
        "ir_version": ir_version,
        "producer_name": producer_name,
        "producer_version": producer_version,
        "opsets": [{"domain": d, "version": v} for d, v in opsets],
        "metadata_props": metadata_props,
        "custom_domains": sorted(custom_domains),
    }
    return FormatReport(
        path=label,
        file_format="onnx",
        format_version=f"ir{ir_version or 0}",
        file_size=file_size,
        header_end=file_size,
        tensor_data_start=file_size,
        declared_data_end=file_size,
        trailing_bytes=0,
        alignment=1,
        tensor_count=tensor_count,
        metadata_count=len(metadata_props),
        metadata=meta,
        tensors=tensors,
        chat_templates=chat_templates,
        findings=findings,
    )

"""Human-readable CLI formatters for scan, inspect, and provenance verification reports."""
from __future__ import annotations

from gguf_shield.models import FormatReport, ProvenanceResult, ScanReport


def format_scan_text(report: ScanReport) -> str:
    """Format a ScanReport into a concise, terminal-friendly security summary."""
    verdict = "PASS" if report.passed else "FAIL"
    lines = [
        f"[{verdict}] {report.target}",
    ]
    if report.format_report is not None:
        fmt = report.format_report
        arch = fmt.metadata.get("general.architecture", fmt.metadata.get("architecture", "unknown"))
        lines.append(
            f"Format: {fmt.file_format.upper()} {fmt.format_version} | arch={arch} | "
            f"size={fmt.file_size:,} B | tensors={fmt.tensor_count} | "
            f"trailing_bytes={fmt.trailing_bytes} | templates={len(fmt.chat_templates)}"
        )
    if report.provenance is not None:
        prov = report.provenance
        lines.append(
            f"Provenance: {prov.verdict} (repo={prov.normalized_repo}, publisher={prov.publisher})"
        )

    lines.append(
        f"Findings: {len(report.findings)} (max_severity={report.max_severity.value}, strict={report.strict})"
    )
    for finding in report.findings:
        loc = f" @ {finding.location}" if finding.location else ""
        lines.append(f"  - [{finding.severity.value}] {finding.rule_id}{loc}: {finding.title}")
        lines.append(f"      {finding.message}")
        if finding.evidence:
            lines.append(f"      evidence: {finding.evidence}")
    return "\n".join(lines)


def format_inspect_text(fmt: FormatReport) -> str:
    """Format zero-copy structural inspection details."""
    lines = [
        f"File: {fmt.path}",
        f"Format: {fmt.file_format.upper()} ({fmt.format_version})",
        f"File size: {fmt.file_size:,} bytes",
        f"Header end: 0x{fmt.header_end:x} ({fmt.header_end:,} bytes)",
        f"Tensor data start: 0x{fmt.tensor_data_start:x} (alignment={fmt.alignment})",
        f"Declared data end: 0x{fmt.declared_data_end:x} ({fmt.declared_data_end:,} bytes)",
        f"Trailing bytes past EOF: {fmt.trailing_bytes:,}",
        f"Metadata entries: {fmt.metadata_count} | Tensors: {fmt.tensor_count}",
    ]
    if fmt.is_sharded:
        lines.append(f"Split shard: {fmt.split_no}/{fmt.split_count}")

    interesting_keys = (
        "general.architecture",
        "general.name",
        "general.author",
        "general.organization",
        "general.quantized_by",
        "general.license",
        "general.repo_url",
        "general.file_type",
    )
    shown = [(k, fmt.metadata[k]) for k in interesting_keys if k in fmt.metadata]
    if shown:
        lines.append("Key metadata:")
        for k, v in shown:
            lines.append(f"  {k}: {v}")
    if fmt.chat_templates:
        lines.append("Chat templates:")
        for k, v in sorted(fmt.chat_templates.items()):
            lines.append(f"  {k}: {len(v)} chars")
    return "\n".join(lines)


def format_provenance_text(res: ProvenanceResult) -> str:
    """Format publisher/repository provenance check."""
    lines = [
        f"[{res.verdict}] {res.normalized_repo or res.input_ref}",
        f"Publisher: {res.publisher or '<unknown>'} | trusted={res.trusted} | blocked={res.blocked}",
    ]
    if res.matched_trusted_target:
        lines.append(
            f"Matched trusted publisher: {res.matched_trusted_target} (edit_distance={res.edit_distance})"
        )
    for finding in res.findings:
        lines.append(f"  - [{finding.severity.value}] {finding.rule_id}: {finding.title}")
        lines.append(f"      {finding.message}")
    return "\n".join(lines)

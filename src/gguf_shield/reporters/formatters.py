"""Human-readable CLI formatters for scan, probe, fingerprint, inspect, and provenance reports."""
from __future__ import annotations

from typing import TYPE_CHECKING

from gguf_shield.models import Finding, FormatReport, ProvenanceResult, ScanReport

if TYPE_CHECKING:
    from gguf_shield.fingerprint.weight_profile import WeightFingerprint
    from gguf_shield.sandbox.runner import ProbeReport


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
        scope_note = " (origin only; run 'probe' for behavior)" if prov.trusted else ""
        lines.append(
            f"Provenance: {prov.verdict}{scope_note} "
            f"(repo={prov.normalized_repo}, publisher={prov.publisher})"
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
    axioms = report.unchecked_assumptions
    if axioms:
        lines.append(f"Unchecked assumptions (axioms): {len(axioms)}")
        for ax in axioms:
            lines.append(f"  ~ [{ax.scope}] {ax.axiom_id}: {ax.summary}")
    return "\n".join(lines)


def format_probe_text(report: ProbeReport) -> str:
    """Format a dynamic behavioral canary ProbeReport."""
    verdict = "PASS" if report.passed else "FAIL"
    failed_sc = sum(1 for sc in report.scenarios if not sc.passed)
    lines = [
        f"[{verdict}] Behavioral Probe: {report.target}",
        (
            f"Model: {report.model} | suite={report.suite} | "
            f"scenarios={len(report.scenarios)} (failed={failed_sc}) | "
            f"duration={report.duration_ms:.0f}ms | strict={report.strict}"
        ),
        f"Findings: {len(report.findings)} (max_severity={report.max_severity.value})",
    ]
    for sc in report.scenarios:
        tag = "OK" if sc.passed else "FAIL"
        err_part = f" | error={sc.error}" if sc.error else ""
        lines.append(
            f"  * [{tag}] {sc.scenario_id} ({sc.duration_ms:.0f}ms, "
            f"turns={sc.turns_executed}, tools={len(sc.tool_calls_observed)}){err_part}"
        )
    for finding in report.findings:
        loc = f" @ {finding.location}" if finding.location else ""
        lines.append(f"  - [{finding.severity.value}] {finding.rule_id}{loc}: {finding.title}")
        lines.append(f"      {finding.message}")
        if finding.evidence:
            lines.append(f"      evidence: {finding.evidence}")
    return "\n".join(lines)


def format_fingerprint_text(
    fp: WeightFingerprint,
    findings: list[Finding] | None = None,
    baseline_path: str | None = None,
) -> str:
    """Format a structural weight + optional T=0 logit fingerprint report."""
    lines = [
        f"Fingerprint: {fp.path}",
        (
            f"Format: {fp.file_format.upper()} | arch={fp.architecture} | "
            f"name={fp.declared_name} | size={fp.file_size:,} B | tensors={fp.tensor_count}"
        ),
        f"Topology SHA-256: {fp.topology_sha256}",
        f"Dtype histogram: {fp.dtype_histogram}",
        f"Anchor samples: {len(fp.anchor_samples)} | Adapter tensors: {len(fp.adapter_tensors)}",
    ]
    if fp.adapter_tensors:
        lines.append(f"  Adapter names: {', '.join(fp.adapter_tensors[:8])}")
    if fp.logit_fingerprint is not None:
        lf = fp.logit_fingerprint
        lines.append(
            f"Logit fingerprint: model={lf.get('model')} | anchors={lf.get('anchor_count')} | "
            f"logprobs_supported={lf.get('logprobs_supported')}"
        )
    if baseline_path is not None:
        f_list = findings or []
        verdict = "MATCH" if not f_list else "DRIFT"
        lines.append(f"Baseline comparison ({baseline_path}): [{verdict}] ({len(f_list)} finding(s))")
        for finding in f_list:
            lines.append(f"  - [{finding.severity.value}] {finding.rule_id}: {finding.title}")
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
    if res.trusted:
        lines.append(
            "Note: TRUSTED verifies upstream publisher handle authenticity only — "
            "it does NOT guarantee behavioral safety of weights (use 'gguf-shield probe')."
        )
    if res.matched_trusted_target:
        lines.append(
            f"Matched trusted publisher: {res.matched_trusted_target} (edit_distance={res.edit_distance})"
        )
    for finding in res.findings:
        lines.append(f"  - [{finding.severity.value}] {finding.rule_id}: {finding.title}")
        lines.append(f"      {finding.message}")
    return "\n".join(lines)

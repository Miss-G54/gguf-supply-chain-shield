"""SPDX 3.0.1 AI Profile and canonical JSON model SBOM drift detector."""
from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gguf_shield.models import Finding, ScanReport, Severity

_SUMMARY_RE = re.compile(r"\[arch=([^,\]]+),\s*tensors=(\d+)\]")
_MAX_SBOM_BYTES = 32 * 1024 * 1024  # 32 MiB cap for SBOM JSON files


def _require_dict(val: Any, field_name: str) -> dict[str, Any]:
    if val is None:
        return {}
    if not isinstance(val, dict):
        raise ValueError(f"SBOM field {field_name!r} must be a JSON object/mapping")
    return val


def _parse_kv_comment(comment: str) -> dict[str, str]:
    """Parse semicolon-delimited `key=value` metadata comments emitted by spdx3.py."""
    out: dict[str, str] = {}
    if not comment:
        return out
    for part in comment.split(";"):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _safe_int(val: Any) -> int | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, str) and val.strip().lstrip("-").isdigit():
        return int(val.strip())
    return None


def _extract_hash(verified: Any) -> tuple[str, str]:
    if not isinstance(verified, list):
        return "", ""
    for item in verified:
        if isinstance(item, dict) and item.get("hashValue"):
            return str(item.get("algorithm", "")), str(item.get("hashValue", ""))
    return "", ""


def _parse_template_map(raw: str) -> dict[str, str]:
    if not raw or not raw.startswith("{"):
        return {}
    try:
        parsed = ast.literal_eval(raw)
    except (SyntaxError, ValueError):
        return {}
    if isinstance(parsed, dict):
        return {str(k): str(v) for k, v in sorted(parsed.items())}
    return {}


def normalize_sbom(doc: dict[str, Any]) -> dict[str, Any]:
    """Normalize either an SPDX 3.0.1 JSON-LD or canonical v1 SBOM to one comparison dict."""
    if not isinstance(doc, dict):
        raise ValueError("SBOM JSON root must be an object")

    if doc.get("schema") == "gguf-supply-chain-shield/model-sbom/v1":
        art = _require_dict(doc.get("artifact"), "artifact")
        dig = _require_dict(art.get("digest"), "artifact.digest")
        bounds = _require_dict(art.get("bounds"), "artifact.bounds")
        model = _require_dict(doc.get("model"), "model")
        sec = _require_dict(doc.get("security"), "security")
        dtype_dist = _require_dict(model.get("dtype_distribution"), "model.dtype_distribution")
        tpl_map = _require_dict(model.get("chat_template_sha256"), "model.chat_template_sha256")
        f_list = sec.get("findings") or []
        if not isinstance(f_list, list):
            raise ValueError("SBOM field 'security.findings' must be a list")
        return {
            "sbom_format": "canonical",
            "name": str(model.get("name", "")),
            "filename": str(art.get("filename", "")),
            "digest_alg": str(dig.get("algorithm", "")),
            "digest": str(dig.get("value", "")),
            "size_bytes": _safe_int(art.get("size_bytes")),
            "header_end": _safe_int(bounds.get("header_end")),
            "declared_data_end": _safe_int(bounds.get("declared_data_end")),
            "trailing_bytes": _safe_int(bounds.get("trailing_bytes")),
            "architecture": str(model.get("architecture", "")),
            "tensor_count": _safe_int(model.get("tensor_count")),
            "dtype_distribution": dict(sorted(dtype_dist.items())),
            "author": str(model.get("author", "")),
            "quantized_by": str(model.get("quantized_by", "")),
            "license": str(model.get("license", "")),
            "download_location": str(model.get("repo_url", "")),
            "chat_template_sha256": dict(sorted(tpl_map.items())),
            "scan_passed": sec.get("passed") if isinstance(sec.get("passed"), bool) else None,
            "max_severity": str(sec.get("max_severity", "")),
            "finding_count": _safe_int(sec.get("finding_count")),
            "finding_ids": sorted({str(f.get("rule_id", "")) for f in f_list if isinstance(f, dict) and f.get("rule_id")}),
        }

    graph = doc.get("@graph")
    if isinstance(graph, list):
        ai_pkg = next((e for e in graph if isinstance(e, dict) and e.get("type") == "ai_AIPackage"), None)
        sw_file = next((e for e in graph if isinstance(e, dict) and e.get("type") == "software_File"), None)
        if ai_pkg is None and sw_file is None:
            raise ValueError("SPDX 3.0.1 SBOM @graph lacks both ai_AIPackage and software_File elements")
        ai_pkg = ai_pkg or {}
        sw_file = sw_file or {}
        alg, val = _extract_hash(sw_file.get("verifiedUsing") or ai_pkg.get("verifiedUsing"))
        pkg_kv = _parse_kv_comment(str(ai_pkg.get("comment", "")))
        file_kv = _parse_kv_comment(str(sw_file.get("comment", "")))
        expl_kv: dict[str, str] = {}
        for entry in ai_pkg.get("ai_modelExplainability") or []:
            if isinstance(entry, str) and "=" in entry:
                ek, ev = entry.split("=", 1)
                expl_kv[ek.strip()] = ev.strip()
        summary = str(ai_pkg.get("summary", ""))
        sm = _SUMMARY_RE.search(summary)
        arch_list = ai_pkg.get("ai_typeOfModel")
        arch = str(arch_list[0]) if isinstance(arch_list, list) and arch_list else (sm.group(1) if sm else "")
        tensor_cnt = int(sm.group(2)) if sm else None
        passed_raw = expl_kv.get("static_scan_passed", "").lower()
        passed = True if passed_raw == "true" else (False if passed_raw == "false" else None)
        qby = pkg_kv.get("quantized_by", "")
        return {
            "sbom_format": "spdx3",
            "name": str(ai_pkg.get("name", "")),
            "filename": str(sw_file.get("name", "")),
            "digest_alg": alg,
            "digest": val,
            "size_bytes": _safe_int(file_kv.get("size")),
            "header_end": _safe_int(file_kv.get("header_end")),
            "declared_data_end": _safe_int(file_kv.get("declared_data_end")),
            "trailing_bytes": _safe_int(file_kv.get("trailing_bytes") or expl_kv.get("trailing_bytes")),
            "architecture": arch,
            "tensor_count": tensor_cnt,
            "dtype_distribution": None,
            "author": pkg_kv.get("author", ""),
            "quantized_by": "" if qby == "unknown" else qby,
            "license": pkg_kv.get("declared_license", ""),
            "download_location": str(ai_pkg.get("software_downloadLocation", "")),
            "chat_template_sha256": _parse_template_map(file_kv.get("chat_template_sha256", "")),
            "scan_passed": passed,
            "max_severity": expl_kv.get("max_severity", ""),
            "finding_count": _safe_int(expl_kv.get("finding_count")),
            "finding_ids": None,
        }

    if doc.get("bomFormat") == "CycloneDX":
        from gguf_shield.sbom.cyclonedx import normalize_cyclonedx_sbom

        return normalize_cyclonedx_sbom(doc)

    raise ValueError(
        "Unrecognized SBOM JSON format; expected SPDX 3.0.1 (@graph), CycloneDX 1.6, or canonical model-sbom/v1"
    )


def load_sbom_file(path: str | Path) -> dict[str, Any]:
    """Read and parse a JSON SBOM file from disk."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"SBOM file not found: {p}")
    if p.stat().st_size > _MAX_SBOM_BYTES:
        raise ValueError(f"SBOM file exceeds {_MAX_SBOM_BYTES} bytes cap: {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in SBOM {p.name!r}: {exc}") from exc
    return normalize_sbom(data)


def _sev_rank(label: str) -> int:
    try:
        return Severity(label.upper()).rank
    except ValueError:
        return -1


@dataclass
class SBOMDiffReport:
    """Structured provenance & structural drift report between two AI model SBOMs."""

    old_source: str
    new_source: str
    old_format: str
    new_format: str
    changes: list[dict[str, Any]] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    strict: bool = False
    fail_on_drift: bool = False

    @property
    def drifted(self) -> bool:
        return bool(self.changes)

    @property
    def max_severity(self) -> Severity:
        if not self.findings:
            return Severity.INFO
        return max((f.severity for f in self.findings), key=lambda s: s.rank)

    @property
    def passed(self) -> bool:
        if self.fail_on_drift and self.drifted:
            return False
        threshold = Severity.MEDIUM if self.strict else Severity.HIGH
        return all(f.severity.rank < threshold.rank for f in self.findings)

    def to_scan_report(self) -> ScanReport:
        return ScanReport(
            target=f"{self.old_source} -> {self.new_source}",
            findings=list(self.findings),
            strict=self.strict,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "old": self.old_source,
            "new": self.new_source,
            "old_format": self.old_format,
            "new_format": self.new_format,
            "drifted": self.drifted,
            "passed": self.passed,
            "strict": self.strict,
            "fail_on_drift": self.fail_on_drift,
            "max_severity": self.max_severity.value,
            "change_count": len(self.changes),
            "changes": list(self.changes),
            "finding_count": len(self.findings),
            "findings": [f.to_dict() for f in self.findings],
        }


def diff_sboms(
    old_doc: dict[str, Any],
    new_doc: dict[str, Any],
    *,
    old_source: str = "old",
    new_source: str = "new",
    strict: bool = False,
    fail_on_drift: bool = False,
) -> SBOMDiffReport:
    """Compare two normalized or raw SBOM dicts and classify provenance/integrity drift."""
    old = old_doc if "sbom_format" in old_doc else normalize_sbom(old_doc)
    new = new_doc if "sbom_format" in new_doc else normalize_sbom(new_doc)
    changes: list[dict[str, Any]] = []
    findings: list[Finding] = []

    def _add(field_name: str, old_v: Any, new_v: Any, rule: str, sev: Severity, title: str, msg: str) -> None:
        changes.append({"field": field_name, "old": old_v, "new": new_v, "severity": sev.value, "rule_id": rule})
        findings.append(
            Finding(
                rule_id=rule,
                severity=sev,
                category="sbom_drift",
                title=title,
                message=msg,
                location=field_name,
                evidence=f"{old_v!r} -> {new_v!r}"[:160],
                remediation="Verify whether this artifact/metadata drift corresponds to an approved upstream release.",
            )
        )

    # 1. Architecture substitution or removal
    if old["architecture"] and new["architecture"] and old["architecture"] != new["architecture"]:
        _add("model.architecture", old["architecture"], new["architecture"], "SBOM-DIFF-ARCH", Severity.CRITICAL,
             "Model architecture changed between SBOMs",
             f"Declared architecture drifted from {old['architecture']!r} to {new['architecture']!r}.")
    elif old["architecture"] and not new["architecture"]:
        _add("model.architecture", old["architecture"], "", "SBOM-DIFF-ARCH", Severity.HIGH,
             "Model architecture removed from candidate SBOM",
             f"Baseline declared architecture {old['architecture']!r} but candidate omitted it.")

    # 2. Artifact digest & hash algorithm
    old_alg = "sha256" if old["digest_alg"] == "sha256" else ("partial" if old["digest_alg"] else "")
    new_alg = "sha256" if new["digest_alg"] == "sha256" else ("partial" if new["digest_alg"] else "")
    if old_alg and new_alg and old_alg != new_alg:
        _add("artifact.digest.algorithm", old["digest_alg"], new["digest_alg"], "SBOM-DIFF-DIGEST", Severity.MEDIUM,
             "SBOM hash algorithm changed (cannot verify byte identity directly)",
             f"Old SBOM used {old['digest_alg']!r} while new SBOM used {new['digest_alg']!r}.")
    elif old["digest"] and not new["digest"]:
        _add("artifact.digest", old["digest"], "", "SBOM-DIFF-DIGEST", Severity.HIGH,
             "Artifact cryptographic digest removed from candidate SBOM",
             f"Baseline pinned digest {old['digest'][:16]}... but candidate omitted it.")
    elif old["digest"] and new["digest"] and old["digest"] != new["digest"]:
        _add("artifact.digest", old["digest"], new["digest"], "SBOM-DIFF-DIGEST", Severity.HIGH,
             "Artifact cryptographic digest drifted",
             f"Digest changed from {old['digest'][:16]}... to {new['digest'][:16]}....")

    # 3. Trailing EOF bytes
    ot, nt = old["trailing_bytes"], new["trailing_bytes"]
    if ot is not None and nt is not None and ot != nt:
        sev = Severity.CRITICAL if nt > ot else Severity.MEDIUM
        _add("artifact.trailing_bytes", ot, nt, "SBOM-DIFF-TRAILING", sev,
             "Trailing EOF byte count changed",
             f"Trailing bytes past tensor bounds changed from {ot} to {nt}.")

    # 4. Chat template SHA-256 drift (silent Jinja2 tampering)
    old_tpl = old["chat_template_sha256"] or {}
    new_tpl = new["chat_template_sha256"] or {}
    for k in sorted(set(old_tpl) | set(new_tpl)):
        ov, nv = old_tpl.get(k), new_tpl.get(k)
        if ov != nv:
            action = "added" if ov is None else ("removed" if nv is None else "modified")
            _add(f"model.chat_template_sha256.{k}", ov, nv, "SBOM-DIFF-TEMPLATE", Severity.HIGH,
                 f"Chat template {action} ({k})",
                 f"Template digest for `{k}` was {action}: {(ov or 'none')[:16]} -> {(nv or 'none')[:16]}.")

    # 5. Tensor count & dtype distribution
    if old["tensor_count"] is not None and new["tensor_count"] is not None and old["tensor_count"] != new["tensor_count"]:
        _add("model.tensor_count", old["tensor_count"], new["tensor_count"], "SBOM-DIFF-TENSORS", Severity.HIGH,
             "Tensor count changed between builds",
             f"Tensor count shifted from {old['tensor_count']} to {new['tensor_count']} (possible injected/pruned/unmerged layers).")
    elif old["tensor_count"] is not None and new["tensor_count"] is None:
        _add("model.tensor_count", old["tensor_count"], None, "SBOM-DIFF-TENSORS", Severity.MEDIUM,
             "Tensor count removed from candidate SBOM",
             f"Baseline recorded {old['tensor_count']} tensors but candidate omitted tensor_count.")
    if (
        old["dtype_distribution"] is not None
        and new["dtype_distribution"] is not None
        and old["dtype_distribution"] != new["dtype_distribution"]
    ):
        _add("model.dtype_distribution", old["dtype_distribution"], new["dtype_distribution"],
             "SBOM-DIFF-DTYPE", Severity.MEDIUM,
             "Tensor quantization dtype distribution changed",
             "Quantization dtype counts differ between baseline and candidate SBOM.")

    # 6. Bounds / size changes
    for bfield in ("size_bytes", "header_end", "declared_data_end"):
        ov, nv = old[bfield], new[bfield]
        if ov is not None and nv is not None and ov != nv:
            sev = Severity.INFO if old["digest"] != new["digest"] else Severity.MEDIUM
            _add(f"artifact.{bfield}", ov, nv, "SBOM-DIFF-SIZE", sev,
                 f"Artifact {bfield} changed",
                 f"{bfield} changed from {ov} to {nv} bytes.")

    # 7. Provenance metadata
    for pfield, sev in (
        ("download_location", Severity.HIGH),
        ("author", Severity.MEDIUM),
        ("quantized_by", Severity.LOW),
        ("license", Severity.MEDIUM),
        ("name", Severity.LOW),
        ("filename", Severity.LOW),
    ):
        ov, nv = old[pfield], new[pfield]
        if (ov or nv) and ov != nv and not (pfield in ("author", "quantized_by", "license") and (not ov or not nv) and old["sbom_format"] != new["sbom_format"]):
            _add(f"provenance.{pfield}", ov, nv, "SBOM-DIFF-PROVENANCE", sev,
                 f"Provenance metadata changed ({pfield})",
                 f"Field `{pfield}` drifted from {ov!r} to {nv!r}.")

    # 8. Security posture
    if old["scan_passed"] is True and new["scan_passed"] is False:
        _add("security.passed", True, False, "SBOM-DIFF-SECURITY", Severity.HIGH,
             "Static security gate regressed (PASS -> FAIL)",
             f"Candidate SBOM failed static scan (max_severity={new['max_severity']}).")
    elif old["scan_passed"] is False and new["scan_passed"] is True:
        _add("security.passed", False, True, "SBOM-DIFF-SECURITY", Severity.INFO,
             "Static security gate improved (FAIL -> PASS)",
             "Candidate SBOM passed static scan where baseline failed.")
    if old["max_severity"] and new["max_severity"] and old["max_severity"] != new["max_severity"]:
        sev = Severity.HIGH if _sev_rank(new["max_severity"]) > _sev_rank(old["max_severity"]) else Severity.INFO
        _add("security.max_severity", old["max_severity"], new["max_severity"], "SBOM-DIFF-SECURITY", sev,
             "Maximum finding severity changed",
             f"max_severity moved from {old['max_severity']} to {new['max_severity']}.")
    if old["finding_ids"] is not None and new["finding_ids"] is not None:
        added_ids = sorted(set(new["finding_ids"]) - set(old["finding_ids"]))
        if added_ids:
            _add("security.new_rules", [], added_ids, "SBOM-DIFF-SECURITY", Severity.MEDIUM,
                 "New security finding rule IDs introduced",
                 f"Added rules: {', '.join(added_ids)}.")

    findings.sort(key=lambda f: (-f.severity.rank, f.rule_id, f.location))
    return SBOMDiffReport(
        old_source=old_source,
        new_source=new_source,
        old_format=old["sbom_format"],
        new_format=new["sbom_format"],
        changes=changes,
        findings=findings,
        strict=strict,
        fail_on_drift=fail_on_drift,
    )


def format_sbom_diff_text(report: SBOMDiffReport) -> str:
    """Render human-readable SBOM provenance diff report."""
    status = "PASS (no drift)" if not report.drifted else ("PASS (drift below threshold)" if report.passed else "FAIL (drift detected)")
    lines = [
        f"SBOM Diff: {status}",
        f"  Old ({report.old_format}): {report.old_source}",
        f"  New ({report.new_format}): {report.new_source}",
        f"  Changes: {len(report.changes)} | Max severity: {report.max_severity.value}",
    ]
    for f in report.findings:
        lines.append(f"  [{f.severity.value}] {f.rule_id} ({f.location}): {f.title} — {f.message}")
    return "\n".join(lines)

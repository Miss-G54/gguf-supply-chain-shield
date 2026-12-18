"""Machine-readable CycloneDX 1.6 ML-BOM (AI Model Card + VEX) generator and normalizer."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from gguf_shield import __version__
from gguf_shield.formats.binary_utils import compute_file_sha256
from gguf_shield.models import ScanReport
from gguf_shield.sbom.spdx3 import _extract_model_metadata

CYCLONEDX_SCHEMA_URL = "http://cyclonedx.org/schema/bom-1.6.schema.json"
CYCLONEDX_SPEC_VERSION = "1.6"

_SEV_TO_CDX: dict[str, str] = {
    "CRITICAL": "critical",
    "HIGH": "high",
    "MEDIUM": "medium",
    "LOW": "low",
    "INFO": "info",
}


def _safe_int(val: Any) -> int | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, str) and val.strip().lstrip("-").isdigit():
        return int(val.strip())
    return None


def _build_properties(report: ScanReport, model_info: dict[str, Any], hash_alg: str) -> list[dict[str, str]]:
    fmt = report.format_report
    assert fmt is not None
    props: list[dict[str, str]] = [
        {"name": "gguf:format", "value": f"{fmt.file_format}:{fmt.format_version}"},
        {"name": "gguf:filename", "value": Path(fmt.path).name},
        {"name": "gguf:architecture", "value": str(model_info["architecture"])},
        {"name": "gguf:tensor_count", "value": str(fmt.tensor_count)},
        {"name": "gguf:size_bytes", "value": str(fmt.file_size)},
        {"name": "gguf:header_end", "value": str(fmt.header_end)},
        {"name": "gguf:declared_data_end", "value": str(fmt.declared_data_end)},
        {"name": "gguf:trailing_bytes", "value": str(fmt.trailing_bytes)},
        {"name": "gguf:hash_algorithm", "value": hash_alg},
        {"name": "gguf:static_scan_passed", "value": str(report.passed).lower()},
        {"name": "gguf:max_severity", "value": report.max_severity.value},
        {"name": "gguf:finding_count", "value": str(len(report.findings))},
        {"name": "eu_ai_act:article_50_transparent_bom", "value": "true"},
    ]
    if model_info["quantized_by"]:
        props.append({"name": "gguf:quantized_by", "value": str(model_info["quantized_by"])})
    if model_info["file_type"] is not None:
        props.append({"name": "gguf:file_type", "value": str(model_info["file_type"])})
    if model_info["dtype_distribution"]:
        props.append(
            {
                "name": "gguf:dtype_distribution",
                "value": json.dumps(model_info["dtype_distribution"], sort_keys=True),
            }
        )
    if model_info["chat_template_sha256"]:
        props.append(
            {
                "name": "gguf:chat_template_sha256",
                "value": json.dumps(model_info["chat_template_sha256"], sort_keys=True),
            }
        )
    return props


def generate_cyclonedx_sbom(
    report: ScanReport,
    fast_hash: bool = False,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Generate a CycloneDX 1.6 JSON ML-BOM (`machine-learning-model` + `modelCard` + VEX)."""
    if report.format_report is None:
        raise ValueError("ScanReport has no FormatReport; cannot build CycloneDX 1.6 ML-BOM")
    fmt = report.format_report
    file_path = Path(fmt.path)
    digest, hash_alg = compute_file_sha256(file_path, fast_hash=fast_hash)
    timestamp = created_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    model_info = _extract_model_metadata(fmt)

    serial = f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, f'gguf-shield:{file_path.name}:{digest}:{timestamp}')}"
    primary_ref = f"model:{file_path.name}:{digest[:16]}"

    primary_component: dict[str, Any] = {
        "type": "machine-learning-model",
        "bom-ref": primary_ref,
        "name": model_info["name"] or file_path.stem,
        "version": str(fmt.format_version),
        "description": (
            f"{fmt.file_format.upper()} ({fmt.format_version}) model weights "
            f"[arch={model_info['architecture']}, tensors={fmt.tensor_count}]"
        ),
        "hashes": [{"alg": "SHA-256", "content": digest}],
        "modelCard": {
            "bom-ref": f"modelcard:{digest[:16]}",
            "modelParameters": {
                "architectureFamily": model_info["architecture"],
                "modelArchitecture": f"{fmt.file_format}:{model_info['architecture']}",
                "task": "text-generation",
            },
            "properties": [
                {"name": "gguf:tensor_count", "value": str(fmt.tensor_count)},
                {"name": "gguf:is_sharded", "value": str(bool(fmt.is_sharded)).lower()},
            ],
        },
        "properties": _build_properties(report, model_info, hash_alg),
    }
    if model_info["author"]:
        primary_component["publisher"] = model_info["author"]
    lic = model_info["license"]
    if lic and lic != "NOASSERTION":
        primary_component["licenses"] = [{"license": {"id": lic}}]
    repo_url = model_info["repo_url"]
    if repo_url.startswith(("https://", "http://")) and " " not in repo_url:
        primary_component["externalReferences"] = [{"type": "distribution", "url": repo_url}]

    base_components: list[dict[str, Any]] = []
    dep_refs: list[str] = []
    for idx, bm in enumerate(model_info["base_models"]):
        bm_name = bm.get("name") or f"base-model-{idx}"
        bm_ref = f"base-model:{idx}:{bm_name}"
        dep_refs.append(bm_ref)
        entry: dict[str, Any] = {
            "type": "machine-learning-model",
            "bom-ref": bm_ref,
            "name": bm_name,
        }
        if bm.get("organization"):
            entry["publisher"] = bm["organization"]
        if bm.get("repo_url", "").startswith(("https://", "http://")):
            entry["externalReferences"] = [{"type": "distribution", "url": bm["repo_url"]}]
        base_components.append(entry)

    vulnerabilities: list[dict[str, Any]] = []
    for f in report.findings:
        sev_label = _SEV_TO_CDX.get(f.severity.value, "medium")
        vulnerabilities.append(
            {
                "id": f.rule_id,
                "source": {
                    "name": "gguf-supply-chain-shield",
                    "url": "https://github.com/Miss-G54/gguf-supply-chain-shield",
                },
                "ratings": [{"severity": sev_label, "method": "other"}],
                "description": f"{f.title}: {f.message}",
                "recommendation": f.remediation or "Inspect model artifact and metadata before loading.",
                "affects": [{"ref": primary_ref}],
            }
        )

    return {
        "$schema": CYCLONEDX_SCHEMA_URL,
        "bomFormat": "CycloneDX",
        "specVersion": CYCLONEDX_SPEC_VERSION,
        "serialNumber": serial,
        "version": 1,
        "metadata": {
            "timestamp": timestamp,
            "tools": {
                "components": [
                    {
                        "type": "application",
                        "name": "gguf-supply-chain-shield",
                        "version": __version__,
                    }
                ]
            },
            "component": primary_component,
        },
        "components": base_components,
        "dependencies": [{"ref": primary_ref, "dependsOn": dep_refs}],
        "vulnerabilities": vulnerabilities,
    }


def normalize_cyclonedx_sbom(doc: dict[str, Any]) -> dict[str, Any]:
    """Normalize a CycloneDX 1.6 ML-BOM into the canonical comparison dict used by `diff_sboms()`."""
    meta = doc.get("metadata")
    if not isinstance(meta, dict):
        raise ValueError("CycloneDX SBOM missing 'metadata' object")
    comp = meta.get("component")
    if not isinstance(comp, dict):
        raise ValueError("CycloneDX SBOM missing 'metadata.component' object")

    props: dict[str, str] = {}
    for entry in comp.get("properties") or []:
        if isinstance(entry, dict) and entry.get("name"):
            props[str(entry["name"])] = str(entry.get("value", ""))

    digest = ""
    for h in comp.get("hashes") or []:
        if isinstance(h, dict) and h.get("content"):
            digest = str(h["content"])
            break
    digest_alg = props.get("gguf:hash_algorithm") or ("sha256" if digest else "")

    arch = props.get("gguf:architecture", "")
    if not arch:
        mc = comp.get("modelCard") or {}
        if isinstance(mc, dict):
            mp = mc.get("modelParameters") or {}
            if isinstance(mp, dict):
                arch = str(mp.get("architectureFamily", ""))

    lic = ""
    for item in comp.get("licenses") or []:
        if isinstance(item, dict):
            lobj = item.get("license")
            if isinstance(lobj, dict):
                lic = str(lobj.get("id") or lobj.get("name") or "")
                if lic:
                    break

    download_loc = ""
    for ref in comp.get("externalReferences") or []:
        if isinstance(ref, dict) and ref.get("url"):
            download_loc = str(ref["url"])
            break

    dtype_dist: dict[str, int] | None = None
    if props.get("gguf:dtype_distribution"):
        try:
            parsed = json.loads(props["gguf:dtype_distribution"])
            if isinstance(parsed, dict):
                dtype_dist = dict(sorted(parsed.items()))
        except json.JSONDecodeError:
            dtype_dist = None

    tpl_map: dict[str, str] = {}
    if props.get("gguf:chat_template_sha256"):
        try:
            parsed_tpl = json.loads(props["gguf:chat_template_sha256"])
            if isinstance(parsed_tpl, dict):
                tpl_map = {str(k): str(v) for k, v in sorted(parsed_tpl.items())}
        except json.JSONDecodeError:
            tpl_map = {}

    passed_raw = props.get("gguf:static_scan_passed", "").lower()
    scan_passed = True if passed_raw == "true" else (False if passed_raw == "false" else None)

    vulns = doc.get("vulnerabilities")
    finding_ids: list[str] | None = None
    if isinstance(vulns, list):
        finding_ids = sorted({str(v.get("id", "")) for v in vulns if isinstance(v, dict) and v.get("id")})

    return {
        "sbom_format": "cyclonedx",
        "name": str(comp.get("name", "")),
        "filename": props.get("gguf:filename", ""),
        "digest_alg": digest_alg,
        "digest": digest,
        "size_bytes": _safe_int(props.get("gguf:size_bytes")),
        "header_end": _safe_int(props.get("gguf:header_end")),
        "declared_data_end": _safe_int(props.get("gguf:declared_data_end")),
        "trailing_bytes": _safe_int(props.get("gguf:trailing_bytes")),
        "architecture": arch,
        "tensor_count": _safe_int(props.get("gguf:tensor_count")),
        "dtype_distribution": dtype_dist,
        "author": str(comp.get("publisher", "")),
        "quantized_by": props.get("gguf:quantized_by", ""),
        "license": lic,
        "download_location": download_loc,
        "chat_template_sha256": tpl_map,
        "scan_passed": scan_passed,
        "max_severity": props.get("gguf:max_severity", ""),
        "finding_count": _safe_int(props.get("gguf:finding_count")),
        "finding_ids": finding_ids,
    }

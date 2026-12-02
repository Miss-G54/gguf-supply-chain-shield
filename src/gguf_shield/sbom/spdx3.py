"""Machine-readable SPDX 3.0.1 AI Profile (JSON-LD) and canonical JSON SBOM generator."""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from gguf_shield import __version__
from gguf_shield.formats.binary_utils import compute_file_sha256
from gguf_shield.models import FormatReport, ScanReport

SPDX3_CONTEXT_URL = "https://spdx.org/rdf/3.0.1/terms/spdx-context.jsonld"
SPDX3_SPEC_VERSION = "3.0.1"


def _extract_model_metadata(fmt: FormatReport) -> dict[str, Any]:
    """Extract normalized provenance & architecture metadata from GGUF or Safetensors."""
    md = fmt.metadata
    arch = str(md.get("general.architecture", md.get("architecture", "unknown")))
    name = str(md.get("general.name", Path(fmt.path).stem))
    author = str(md.get("general.author", md.get("general.organization", "")))
    quantized_by = str(md.get("general.quantized_by", ""))
    license_id = str(md.get("general.license", md.get("license", "NOASSERTION")))
    repo_url = str(md.get("general.repo_url", md.get("general.url", "")))
    file_type = md.get("general.file_type")

    base_models: list[dict[str, str]] = []
    base_count = md.get("general.base_model.count")
    if isinstance(base_count, int) and 0 < base_count <= 16:
        for i in range(base_count):
            entry = {
                "name": str(md.get(f"general.base_model.{i}.name", "")),
                "organization": str(md.get(f"general.base_model.{i}.organization", "")),
                "repo_url": str(md.get(f"general.base_model.{i}.repo_url", "")),
            }
            if any(entry.values()):
                base_models.append(entry)

    template_digests = {
        k: hashlib.sha256(v.encode("utf-8")).hexdigest()
        for k, v in sorted(fmt.chat_templates.items())
    }

    dtype_counts: dict[str, int] = {}
    for t in fmt.tensors:
        dtype_counts[t.dtype] = dtype_counts.get(t.dtype, 0) + 1

    return {
        "name": name,
        "architecture": arch,
        "author": author,
        "quantized_by": quantized_by,
        "license": license_id or "NOASSERTION",
        "repo_url": repo_url,
        "file_type": file_type,
        "base_models": base_models,
        "tensor_count": fmt.tensor_count,
        "dtype_distribution": dict(sorted(dtype_counts.items())),
        "chat_template_sha256": template_digests,
        "is_sharded": fmt.is_sharded,
        "split_no": fmt.split_no,
        "split_count": fmt.split_count,
    }


def generate_canonical_sbom(
    report: ScanReport,
    fast_hash: bool = False,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Generate a compact canonical JSON model SBOM with security verification results."""
    if report.format_report is None:
        raise ValueError("ScanReport has no FormatReport; cannot build model SBOM")
    fmt = report.format_report
    file_path = Path(fmt.path)
    digest, hash_alg = compute_file_sha256(file_path, fast_hash=fast_hash)
    timestamp = created_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    model_info = _extract_model_metadata(fmt)

    return {
        "schema": "gguf-supply-chain-shield/model-sbom/v1",
        "generated_at": timestamp,
        "tool": {"name": "gguf-supply-chain-shield", "version": __version__},
        "artifact": {
            "filename": file_path.name,
            "format": fmt.file_format,
            "format_version": fmt.format_version,
            "size_bytes": fmt.file_size,
            "digest": {"algorithm": hash_alg, "value": digest},
            "bounds": {
                "header_end": fmt.header_end,
                "tensor_data_start": fmt.tensor_data_start,
                "declared_data_end": fmt.declared_data_end,
                "trailing_bytes": fmt.trailing_bytes,
                "alignment": fmt.alignment,
            },
        },
        "model": model_info,
        "security": {
            "passed": report.passed,
            "max_severity": report.max_severity.value,
            "finding_count": len(report.findings),
            "findings": [f.to_dict() for f in report.findings],
            "provenance": report.provenance.to_dict() if report.provenance else None,
        },
    }


def generate_spdx3_sbom(
    report: ScanReport,
    fast_hash: bool = False,
    created_at: str | None = None,
    namespace_prefix: str = "urn:spdx:gguf-shield",
) -> dict[str, Any]:
    """Generate an SPDX 3.0.1 JSON-LD AI Profile SBOM (`ai_AIPackage` + `software_File`)."""
    if report.format_report is None:
        raise ValueError("ScanReport has no FormatReport; cannot build SPDX 3.0.1 SBOM")
    fmt = report.format_report
    file_path = Path(fmt.path)
    digest, hash_alg = compute_file_sha256(file_path, fast_hash=fast_hash)
    timestamp = created_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    model_info = _extract_model_metadata(fmt)

    short_id = digest[:16]
    creation_info_id = f"_:creationinfo_{short_id}"
    agent_id = f"{namespace_prefix}:agent:gguf-shield"
    tool_id = f"{namespace_prefix}:tool:gguf-shield:{__version__}"
    doc_id = f"{namespace_prefix}:document:{short_id}"
    pkg_id = f"{namespace_prefix}:ai-package:{short_id}"
    file_id = f"{namespace_prefix}:file:{short_id}"
    rel_contains_id = f"{namespace_prefix}:rel:contains:{short_id}"

    # SPDX 3.0.1 HashAlgorithm uses standard names like "sha256" for full file hashes
    spdx_hash_alg = "sha256" if hash_alg == "sha256" else "other"
    verified_using = [
        {
            "type": "Hash",
            "algorithm": spdx_hash_alg,
            "hashValue": digest,
            **(
                {"comment": "Partial bounded SHA-256 (size + first 1 MiB + last 1 MiB)"}
                if spdx_hash_alg == "other"
                else {}
            ),
        }
    ]

    ai_package: dict[str, Any] = {
        "type": "ai_AIPackage",
        "spdxId": pkg_id,
        "creationInfo": creation_info_id,
        "name": model_info["name"],
        "summary": (
            f"{fmt.file_format.upper()} ({fmt.format_version}) model weights "
            f"[arch={model_info['architecture']}, tensors={fmt.tensor_count}]"
        ),
        "verifiedUsing": verified_using,
        "ai_typeOfModel": [model_info["architecture"]],
        "ai_modelExplainability": [
            f"static_scan_passed={str(report.passed).lower()}",
            f"max_severity={report.max_severity.value}",
            f"finding_count={len(report.findings)}",
            f"trailing_bytes={fmt.trailing_bytes}",
        ],
        "ai_standardCompliance": ["SPDX-3.0.1-AI"],
    }
    repo_url = model_info["repo_url"]
    if repo_url.startswith(("https://", "http://")) and " " not in repo_url:
        ai_package["software_downloadLocation"] = repo_url
    if model_info["author"]:
        ai_package["comment"] = (
            f"author={model_info['author']}; quantized_by={model_info['quantized_by'] or 'unknown'}; "
            f"declared_license={model_info['license']}"
        )

    software_file: dict[str, Any] = {
        "type": "software_File",
        "spdxId": file_id,
        "creationInfo": creation_info_id,
        "name": file_path.name,
        "software_primaryPurpose": "model",
        "verifiedUsing": verified_using,
        "comment": (
            f"format={fmt.file_format}:{fmt.format_version}; size={fmt.file_size}; "
            f"header_end={fmt.header_end}; declared_data_end={fmt.declared_data_end}; "
            f"trailing_bytes={fmt.trailing_bytes}; "
            f"chat_template_sha256={model_info['chat_template_sha256']}"
        ),
    }

    graph: list[dict[str, Any]] = [
        {
            "type": "CreationInfo",
            "@id": creation_info_id,
            "specVersion": SPDX3_SPEC_VERSION,
            "created": timestamp,
            "createdBy": [agent_id],
            "createdUsing": [tool_id],
        },
        {
            "type": "SoftwareAgent",
            "spdxId": agent_id,
            "creationInfo": creation_info_id,
            "name": "gguf-supply-chain-shield",
        },
        {
            "type": "Tool",
            "spdxId": tool_id,
            "creationInfo": creation_info_id,
            "name": "gguf-supply-chain-shield",
            "comment": f"version {__version__}",
        },
        {
            "type": "SpdxDocument",
            "spdxId": doc_id,
            "creationInfo": creation_info_id,
            "name": f"AI Model SBOM for {file_path.name}",
            "profileConformance": ["core", "software", "ai"],
            "rootElement": [pkg_id],
            "element": [pkg_id, file_id, rel_contains_id],
        },
        ai_package,
        software_file,
        {
            "type": "Relationship",
            "spdxId": rel_contains_id,
            "creationInfo": creation_info_id,
            "relationshipType": "contains",
            "from": pkg_id,
            "to": [file_id],
        },
    ]

    return {
        "@context": SPDX3_CONTEXT_URL,
        "@graph": graph,
    }

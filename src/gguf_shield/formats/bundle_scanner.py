"""Hugging Face model directory, standalone template/config, and Ollama Modelfile scanner."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from gguf_shield.analyzers.lora_audit import audit_gguf_adapter
from gguf_shield.analyzers.remote_code_ast import analyze_python_file
from gguf_shield.analyzers.template_ast import analyze_chat_template
from gguf_shield.formats.bundle_deps_audit import audit_bundle_deps_file, is_deps_manifest
from gguf_shield.formats.bundle_helpers import (
    MAX_CONFIG_BYTES,
    OversizeBundleFileError,
    is_bundle_file,
    read_bounded_text,
    scan_automap,
    scan_modelfile,
    scan_safetensors_index,
    scan_single_companion,
)
from gguf_shield.formats.gguf_parser import inspect_gguf
from gguf_shield.formats.keras_scanner import inspect_keras, is_keras_artifact
from gguf_shield.formats.numpy_scanner import inspect_numpy, is_numpy_artifact
from gguf_shield.formats.onnx_scanner import inspect_onnx
from gguf_shield.formats.pickle_scanner import inspect_pickle, is_pickle_artifact
from gguf_shield.formats.safetensors_parser import SafetensorsFormatError, inspect_safetensors
from gguf_shield.formats.skops_scanner import inspect_skops, is_skops_artifact
from gguf_shield.formats.tf_savedmodel_scanner import inspect_tf_savedmodel, is_tf_savedmodel_artifact
from gguf_shield.formats.tokenizer_scanner import audit_tokenizer_consistency
from gguf_shield.models import Finding, FormatReport, ScanReport, Severity
from gguf_shield.provenance.registry import verify_repository

DEFAULT_MAX_BUNDLE_FILES = 10_000
_BUNDLE_SECRET_KEY_RE = re.compile(
    r"(?:^|/)(?:id_(?:rsa|dsa|ecdsa|ed25519)(?:[-_]sk)?)$|\.(?:pem|key|ppk|p12|pfx|kdbx)$",
    re.IGNORECASE,
)
_BUNDLE_PARTIAL_RE = re.compile(r"\.(?:incomplete|part)$", re.IGNORECASE)

__all__ = [
    "DEFAULT_MAX_BUNDLE_FILES",
    "MAX_CONFIG_BYTES",
    "OversizeBundleFileError",
    "is_bundle_file",
    "read_bounded_text",
    "scan_automap",
    "scan_bundle",
    "scan_modelfile",
    "scan_safetensors_index",
    "scan_single_companion",
]


def _resolve_confined_child(
    child: Path,
    rel: str,
    target_name: str,
    root_resolved: Path,
    findings: list[Finding],
) -> Path | None:
    """Resolve child path and reject escaping or cyclic symlinks."""
    try:
        resolved = child.resolve()
    except (OSError, RuntimeError):
        resolved = None
    if child.is_symlink() and (
        resolved is None or (root_resolved not in resolved.parents and resolved != root_resolved)
    ):
        findings.append(
            Finding(
                rule_id="BUNDLE-SYMLINK-001",
                severity=Severity.CRITICAL,
                category="binary_structure",
                title=f"Bundle symlink escapes model directory ({rel})",
                message=f"Symlink `{rel}` resolves outside `{target_name}` or forms a loop.",
                location=rel,
                evidence=str(resolved)[:120] if resolved else rel,
                remediation="Remove out-of-tree symlinks from model bundles before scanning or loading.",
            )
        )
        return None
    return resolved


def _scan_directory_bundle(
    target: Path,
    findings: list[Finding],
    templates: dict[str, str],
    scanned_files: list[str],
    *,
    custom_registry: str | Path | None = None,
    max_files: int = DEFAULT_MAX_BUNDLE_FILES,
) -> tuple[int, int]:
    """Walk a model directory safely, confining symlinks and deduplicating in-tree aliases."""
    total_size = 0
    tensor_count = 0
    root_resolved = target.resolve()
    seen_realpaths: set[Path] = set()
    tokenizer_summaries: dict[Path, dict[str, dict[str, Any]]] = {}
    has_safetensors = False
    pickle_weight_files: list[str] = []
    entries_seen = 0

    for child in sorted(target.rglob("*")):
        if any(part == ".git" for part in child.relative_to(target).parts):
            continue
        entries_seen += 1
        if entries_seen > max_files:
            findings.append(
                Finding(
                    rule_id="BUNDLE-LIMIT-001",
                    severity=Severity.MEDIUM,
                    category="binary_structure",
                    title="Bundle directory entry cap reached",
                    message=f"Bundle `{target.name}` exceeded {max_files} entries; remaining files skipped.",
                    location=target.name,
                )
            )
            break
        rel = child.relative_to(target).as_posix()
        resolved = _resolve_confined_child(child, rel, target.name, root_resolved, findings)
        if resolved is None or not child.is_file():
            continue
        if resolved in seen_realpaths:
            continue
        seen_realpaths.add(resolved)

        low = child.name.lower()
        if _BUNDLE_SECRET_KEY_RE.search(rel):
            scanned_files.append(rel)
            findings.append(
                Finding(
                    rule_id="BUNDLE-SECRET-001",
                    severity=Severity.HIGH,
                    category="supply_chain_hygiene",
                    title=f"Private key or credential vault bundled in model directory ({rel})",
                    message=f"Model directory contains sensitive key/credential artifact `{rel}`.",
                    location=rel,
                    evidence=rel,
                    remediation="Remove leaked private keys/keystores and rotate compromised credentials.",
                )
            )
            continue
        if _BUNDLE_PARTIAL_RE.search(rel):
            scanned_files.append(rel)
            findings.append(
                Finding(
                    rule_id="BUNDLE-SECRET-001",
                    severity=Severity.MEDIUM,
                    category="supply_chain_hygiene",
                    title=f"Incomplete or partial download artifact in model directory ({rel})",
                    message=f"Model directory contains unfinished transfer artifact `{rel}`.",
                    location=rel,
                    evidence=rel,
                    remediation="Re-download or verify model bundle integrity before loading.",
                )
            )
            continue
        if low.endswith(".gguf"):
            fr = inspect_gguf(child)
            total_size += fr.file_size
            tensor_count += fr.tensor_count
            scanned_files.append(rel)
            findings.extend(fr.findings)
            findings.extend(audit_gguf_adapter(fr, custom_registry=custom_registry))
            for tk, tb in sorted(fr.chat_templates.items()):
                key = f"{rel}:{tk}"
                templates[key] = tb
                findings.extend(analyze_chat_template(tb, template_key=key))
        elif low.endswith(".safetensors"):
            has_safetensors = True
            scanned_files.append(rel)
            try:
                fr = inspect_safetensors(child)
            except SafetensorsFormatError as exc:
                total_size += child.stat().st_size
                findings.append(
                    Finding(
                        rule_id="ST-HEADER-MALFORMED",
                        severity=Severity.CRITICAL,
                        category="binary_structure",
                        title=f"Malformed safetensors header ({rel})",
                        message=str(exc),
                        location=rel,
                        evidence=rel,
                        remediation="Reject malformed or truncated safetensors files; do not fall back to unsafe pickle weights.",
                    )
                )
                continue
            total_size += fr.file_size
            tensor_count += fr.tensor_count
            findings.extend(fr.findings)
            for tk, tb in sorted(fr.chat_templates.items()):
                key = f"{rel}:{tk}"
                templates[key] = tb
                findings.extend(analyze_chat_template(tb, template_key=key))
        elif is_keras_artifact(child):
            fr = inspect_keras(child)
            total_size += fr.file_size
            scanned_files.append(rel)
            findings.extend(fr.findings)
        elif is_numpy_artifact(child):
            fr = inspect_numpy(child, display_location=rel)
            total_size += fr.file_size
            tensor_count += fr.tensor_count
            scanned_files.append(rel)
            findings.extend(fr.findings)
        elif is_skops_artifact(child):
            fr = inspect_skops(child, display_location=rel)
            total_size += fr.file_size
            scanned_files.append(rel)
            findings.extend(fr.findings)
        elif is_tf_savedmodel_artifact(child):
            fr = inspect_tf_savedmodel(child, display_location=rel)
            total_size += fr.file_size
            scanned_files.append(rel)
            findings.extend(fr.findings)
        elif is_pickle_artifact(child):
            fr = inspect_pickle(child, display_location=rel)
            if not low.endswith((".pt2", ".mar")) or fr.metadata.get("pickle_members"):
                pickle_weight_files.append(rel)
            total_size += fr.file_size
            scanned_files.append(rel)
            findings.extend(fr.findings)
        elif low.endswith(".onnx"):
            fr = inspect_onnx(child, display_location=rel)
            total_size += fr.file_size
            tensor_count += fr.tensor_count
            scanned_files.append(rel)
            findings.extend(fr.findings)
            for tk, tb in sorted(fr.chat_templates.items()):
                templates[tk] = tb
                findings.extend(analyze_chat_template(tb, template_key=tk))
        elif child.suffix.lower() == ".py":
            scanned_files.append(rel)
            findings.append(
                Finding(
                    rule_id="HF-CUSTOM-PY",
                    severity=Severity.MEDIUM,
                    category="supply_chain_code",
                    title=f"Executable Python file bundled in model directory ({rel})",
                    message=(
                        f"Model directory contains Python code file `{rel}` which may execute "
                        "if loaded with `trust_remote_code=True`."
                    ),
                    location=rel,
                    evidence=rel,
                    remediation="Inspect bundled Python code manually before loading.",
                )
            )
            findings.extend(analyze_python_file(child, location=rel))
        elif is_bundle_file(child):
            total_size += child.stat().st_size
            scanned_files.append(rel)
            summary = scan_single_companion(child, rel, findings, templates, custom_registry=custom_registry)
            if isinstance(summary, dict) and "kind" in summary:
                tokenizer_summaries.setdefault(child.parent.resolve(), {})[str(summary["kind"])] = summary
        elif is_deps_manifest(child):
            total_size += child.stat().st_size
            scanned_files.append(rel)
            findings.extend(audit_bundle_deps_file(child, rel))
    for dir_sum in tokenizer_summaries.values():
        audit_tokenizer_consistency(dir_sum, findings)
    if has_safetensors and pickle_weight_files:
        findings.append(
            Finding(
                rule_id="HF-PICKLE-UNSAFE",
                severity=Severity.MEDIUM,
                category="supply_chain_hygiene",
                title="Unsafe legacy pickle weights bundled alongside safetensors",
                message=(
                    f"Model directory ships unsafe pickle weight file(s) ({', '.join(pickle_weight_files[:4])}) "
                    "alongside .safetensors weights, risking fallback deserialization if loaders are not pinned to safetensors."
                ),
                location=pickle_weight_files[0],
                evidence=", ".join(pickle_weight_files[:4]),
                remediation="Remove legacy .bin/.pt/.pkl weights and enforce use_safetensors=True / weights_only=True.",
            )
        )
    return total_size, tensor_count


def scan_bundle(
    path: str | Path,
    *,
    verify_repo: str | None = None,
    custom_registry: str | Path | None = None,
    strict: bool = False,
    max_files: int = DEFAULT_MAX_BUNDLE_FILES,
) -> ScanReport:
    """Scan a model directory or standalone HF config / Jinja template / Ollama Modelfile."""
    target = Path(path)
    findings: list[Finding] = []
    templates: dict[str, str] = {}
    scanned_files: list[str] = []
    total_size = 0
    tensor_count = 0

    if target.is_file():
        total_size = target.stat().st_size
        scanned_files.append(target.name)
        scan_single_companion(target, target.name, findings, templates, custom_registry=custom_registry)
        fmt_label = "bundle-file"
    elif target.is_dir():
        fmt_label = "model-bundle"
        total_size, tensor_count = _scan_directory_bundle(
            target,
            findings,
            templates,
            scanned_files,
            custom_registry=custom_registry,
            max_files=max_files,
        )
    else:
        raise FileNotFoundError(f"Model path not found: {target}")

    provenance = None
    if verify_repo:
        provenance = verify_repository(verify_repo, custom_registry_path=custom_registry)
        findings.extend(provenance.findings)

    findings.sort(key=lambda f: (-f.severity.rank, f.rule_id, f.location))
    fmt_report = FormatReport(
        path=str(target),
        file_format=fmt_label,
        format_version="1",
        file_size=total_size,
        header_end=0,
        tensor_data_start=0,
        declared_data_end=total_size,
        trailing_bytes=0,
        alignment=1,
        tensor_count=tensor_count,
        metadata_count=len(scanned_files),
        metadata={"scanned_files": scanned_files},
        chat_templates=templates,
        findings=findings,
    )
    return ScanReport(
        target=str(target),
        format_report=fmt_report,
        provenance=provenance,
        findings=findings,
        strict=strict,
    )

"""High-level orchestration uniting format inspection, Jinja2 AST audit, and provenance checks."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from gguf_shield.analyzers.lora_audit import audit_gguf_adapter
from gguf_shield.analyzers.template_ast import analyze_chat_template
from gguf_shield.formats.bundle_scanner import is_bundle_file, scan_bundle
from gguf_shield.formats.gguf_parser import GGUF_MAGIC, inspect_gguf
from gguf_shield.formats.keras_scanner import inspect_keras, is_keras_artifact
from gguf_shield.formats.numpy_scanner import inspect_numpy, is_numpy_artifact
from gguf_shield.formats.onnx_scanner import inspect_onnx, is_onnx_artifact
from gguf_shield.formats.pickle_scanner import inspect_pickle, is_pickle_artifact
from gguf_shield.formats.safetensors_parser import inspect_safetensors
from gguf_shield.formats.skops_scanner import inspect_skops, is_skops_artifact
from gguf_shield.formats.tf_savedmodel_scanner import inspect_tf_savedmodel, is_tf_savedmodel_artifact
from gguf_shield.formats.tokenizer_scanner import inspect_tokenizer, is_standalone_tokenizer_file
from gguf_shield.models import FormatReport, ScanReport, Severity
from gguf_shield.provenance.bep52_merkle import verify_bep52_root
from gguf_shield.provenance.hf_hub import fetch_hf_model_hashes, resolve_hf_file_sha256
from gguf_shield.provenance.integrity import normalize_sha256_digest, verify_model_sha256
from gguf_shield.provenance.registry import verify_repository


def detect_format(path: Path) -> str:
    """Detect whether a file is GGUF, Safetensors, or Pickle/PyTorch using magic bytes & extension."""
    with path.open("rb") as fh:
        head = fh.read(4)
    if head == GGUF_MAGIC:
        return "gguf"
    suffix = path.suffix.lower()
    if suffix == ".gguf":
        return "gguf"
    if suffix == ".safetensors":
        return "safetensors"
    if is_keras_artifact(path):
        return "keras"
    if is_onnx_artifact(path):
        return "onnx"
    if is_numpy_artifact(path):
        return "numpy"
    if is_skops_artifact(path):
        return "skops"
    if is_tf_savedmodel_artifact(path):
        return "tensorflow"
    if is_standalone_tokenizer_file(path):
        return "hf-tokenizer"
    if is_pickle_artifact(path):
        return "pickle"
    # Probe safetensors 8-byte header length + opening '{'
    with path.open("rb") as fh:
        raw = fh.read(9)
    if len(raw) == 9 and raw[8:9] == b"{":
        return "safetensors"
    raise ValueError(
        f"Unrecognized model format for {path.name!r}; expected GGUF (.gguf), Safetensors (.safetensors), or Pickle/PyTorch (.pt/.pth/.bin/.pkl)"
    )


def inspect_model_file(path: str | Path) -> FormatReport:
    """Zero-copy format inspection dispatching automatically to GGUF, Safetensors, or Pickle/PyTorch."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Model file not found: {file_path}")
    fmt = detect_format(file_path)
    if fmt == "gguf":
        return inspect_gguf(file_path)
    if fmt == "pickle":
        return inspect_pickle(file_path)
    if fmt == "keras":
        return inspect_keras(file_path)
    if fmt == "onnx":
        return inspect_onnx(file_path)
    if fmt == "numpy":
        return inspect_numpy(file_path)
    if fmt == "skops":
        return inspect_skops(file_path)
    if fmt == "tensorflow":
        return inspect_tf_savedmodel(file_path)
    if fmt == "hf-tokenizer":
        return inspect_tokenizer(file_path)
    return inspect_safetensors(file_path)


_PRIMARY_REPO_KEYS = ("general.repo_url", "general.url", "general.source.url")
_LINEAGE_REF_KEYS = (
    "general.repo_url",
    "general.url",
    "general.source.url",
    "general.organization",
    "general.author",
)


def _is_usable_repo_ref(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    val = value.strip()
    if not val or any(ch.isspace() for ch in val):
        return False
    low = val.lower()
    return "huggingface.co/" in low or "hf.co/" in low or "/" in val


def _extract_provenance_refs(metadata: dict[str, Any]) -> tuple[str | None, list[str]]:
    primary: str | None = None
    for key in _PRIMARY_REPO_KEYS:
        val = metadata.get(key)
        if _is_usable_repo_ref(val):
            primary = str(val).strip()
            break

    secondary: list[str] = []
    seen: set[str] = set([primary] if primary else [])
    for key in _LINEAGE_REF_KEYS:
        val = metadata.get(key)
        if isinstance(val, str):
            s = val.strip()
            if s and not any(ch.isspace() for ch in s) and s not in seen:
                seen.add(s)
                secondary.append(s)

    for key, val in sorted(metadata.items()):
        if (
            key.startswith("general.base_model.")
            and (key.endswith(".repo_url") or key.endswith(".organization"))
            and isinstance(val, str)
        ):
            s = val.strip()
            if s and not any(ch.isspace() for ch in s) and s not in seen:
                seen.add(s)
                secondary.append(s)

    return primary, secondary


def scan_model(
    path: str | Path,
    verify_repo: str | None = None,
    custom_registry: str | Path | None = None,
    strict: bool = False,
    expected_sha256: str | None = None,
    expected_bep52_root: str | None = None,
    hash_manifest: str | Path | None = None,
    fetch_hf_sha256: bool = False,
    hf_revision: str = "main",
    hf_filename: str | None = None,
    hf_api_base: str = "https://huggingface.co",
) -> ScanReport:
    """Run full static supply-chain security scan (weights, model directories, configs, templates, provenance)."""
    file_path = Path(path)
    if file_path.is_dir() or (
        file_path.is_file() and is_bundle_file(file_path) and not is_standalone_tokenizer_file(file_path)
    ):
        return scan_bundle(
            file_path,
            verify_repo=verify_repo,
            custom_registry=custom_registry,
            strict=strict,
        )
    fmt_report = inspect_model_file(file_path)
    findings = list(fmt_report.findings)
    findings.extend(audit_gguf_adapter(fmt_report, custom_registry=custom_registry))

    for tpl_key, tpl_body in sorted(fmt_report.chat_templates.items()):
        findings.extend(analyze_chat_template(tpl_body, template_key=tpl_key))

    primary_meta, secondary_refs = _extract_provenance_refs(fmt_report.metadata)
    repo_ref = verify_repo or primary_meta

    if fetch_hf_sha256 and not repo_ref:
        raise ValueError("--fetch-hf-sha256 requires --verify-repo or repository metadata.")

    provenance = None
    if repo_ref:
        provenance = verify_repository(repo_ref, custom_registry_path=custom_registry)
        findings.extend(provenance.findings)

    hf_sha256: str | None = None
    if fetch_hf_sha256 and repo_ref and (provenance is None or not provenance.blocked):
        hf_hashes = fetch_hf_model_hashes(
            repo_ref,
            revision=hf_revision,
            api_base=hf_api_base,
        )
        hf_sha256 = resolve_hf_file_sha256(
            hf_hashes,
            file_path,
            hf_filename=hf_filename,
        ).sha256

    hash_checks_run = False
    hash_findings_all: list[Any] = []
    if expected_sha256 is not None or hash_manifest is not None or hf_sha256 is not None:
        hash_checks_run = True
        _, hash_findings = verify_model_sha256(
            file_path,
            expected_sha256=expected_sha256,
            hash_manifest=hash_manifest,
            hf_sha256=hf_sha256,
        )
        hash_findings_all.extend(hash_findings)
    if expected_bep52_root is not None:
        hash_checks_run = True
        norm_bep52 = normalize_sha256_digest(expected_bep52_root)
        bep_finding = verify_bep52_root(file_path, norm_bep52)
        if bep_finding is not None:
            hash_findings_all.append(bep_finding)
    findings.extend(hash_findings_all)
    hash_verified = hash_checks_run and not any(
        f.severity.rank >= Severity.HIGH.rank for f in hash_findings_all
    )

    seen_findings = {(f.rule_id, f.location, f.evidence) for f in findings}
    for sec_ref in secondary_refs:
        if sec_ref == repo_ref:
            continue
        sec_res = verify_repository(sec_ref, custom_registry_path=custom_registry)
        for f in sec_res.findings:
            if f.rule_id.startswith("PROV-IOC-") and (f.rule_id, f.location, f.evidence) not in seen_findings:
                seen_findings.add((f.rule_id, f.location, f.evidence))
                findings.append(f)

    # Sort deterministically: highest severity first, then rule_id, then location
    findings.sort(key=lambda f: (-f.severity.rank, f.rule_id, f.location))

    return ScanReport(
        target=str(file_path),
        format_report=fmt_report,
        provenance=provenance,
        findings=findings,
        strict=strict,
        hash_verified=hash_verified,
    )

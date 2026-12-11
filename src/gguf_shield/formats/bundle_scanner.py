"""Hugging Face model directory, standalone template/config, and Ollama Modelfile scanner."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from gguf_shield.analyzers.lora_audit import (
    audit_gguf_adapter,
    audit_peft_adapter_config,
    is_adapter_config_name,
)
from gguf_shield.analyzers.remote_code_ast import analyze_python_file
from gguf_shield.analyzers.template_ast import analyze_chat_template
from gguf_shield.analyzers.template_rules import scan_text_payloads, scan_unicode_stego
from gguf_shield.formats.gguf_parser import inspect_gguf
from gguf_shield.formats.keras_scanner import inspect_keras, is_keras_artifact
from gguf_shield.formats.numpy_scanner import inspect_numpy, is_numpy_artifact
from gguf_shield.formats.onnx_scanner import inspect_onnx
from gguf_shield.formats.pickle_scanner import inspect_pickle, is_pickle_artifact
from gguf_shield.formats.safetensors_parser import inspect_safetensors
from gguf_shield.models import Finding, FormatReport, ScanReport, Severity
from gguf_shield.provenance.registry import verify_repository

_MAX_CONFIG_BYTES = 8 * 1024 * 1024
_TEMPLATE_JSON_NAMES = frozenset({"tokenizer_config.json", "chat_template.json", "processor_config.json"})
_CONFIG_JSON_NAMES = frozenset(
    {
        "config.json",
        "generation_config.json",
        "processor_config.json",
        "feature_extractor_config.json",
        "preprocessor_config.json",
    }
)
_TEMPLATE_EXTS = frozenset({".jinja", ".j2", ".jinja2"})
_SENSITIVE_ABS_PREFIXES = ("/etc/", "/root/", "/proc/", "/sys/", "/var/run/", "/dev/", "/private/etc/")
_SENSITIVE_SUBDIR_MARKERS = (".ssh/", ".aws/", ".kube/", ".gnupg/", ".docker/")
_DIRECTIVE_RE = re.compile(r"^\s*(FROM|TEMPLATE|SYSTEM|ADAPTER)\s+(.*)$", re.IGNORECASE)
_GO_TPL_DANGEROUS_RE = re.compile(r"\{\{.*?\b(?:call|js)\b.*?\}\}", re.DOTALL)


def is_bundle_file(path: Path) -> bool:
    """Return True if path is a standalone model template, HF/PEFT config, index, or Ollama Modelfile."""
    name = path.name
    low = name.lower()
    if low in _TEMPLATE_JSON_NAMES or low in _CONFIG_JSON_NAMES or is_adapter_config_name(low):
        return True
    if low == "modelfile" or low.endswith(".modelfile"):
        return True
    if low.endswith(".index.json"):
        return True
    if path.suffix.lower() == ".py":
        return True
    return path.suffix.lower() in _TEMPLATE_EXTS


def _read_bounded_text(path: Path) -> str:
    size = path.stat().st_size
    if size > _MAX_CONFIG_BYTES:
        raise ValueError(f"Config/template file {path.name!r} exceeds 8 MiB safety cap ({size} bytes).")
    return path.read_text(encoding="utf-8", errors="replace")


def _extract_json_templates(data: dict[str, Any], prefix: str) -> dict[str, str]:
    out: dict[str, str] = {}
    raw = data.get("chat_template")
    if isinstance(raw, str) and raw.strip():
        out[f"{prefix}:chat_template"] = raw
    elif isinstance(raw, list):
        for idx, item in enumerate(raw):
            if isinstance(item, dict) and isinstance(item.get("template"), str):
                tname = str(item.get("name") or f"item{idx}")
                out[f"{prefix}:chat_template[{tname}]"] = item["template"]
    elif isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, str):
                out[f"{prefix}:chat_template[{k}]"] = v
    return out


def _scan_automap(data: dict[str, Any], rel: str, findings: list[Finding]) -> None:
    custom_gen = data.get("custom_generate")
    if isinstance(custom_gen, str) and custom_gen.strip():
        cval = custom_gen.strip()
        is_remote = "/" in cval or "--" in cval
        findings.append(
            Finding(
                rule_id="HF-AUTOMAP-002" if is_remote else "HF-AUTOMAP-001",
                severity=Severity.CRITICAL if is_remote else Severity.HIGH,
                category="supply_chain_code",
                title="Executable trust_remote_code custom_generate hook",
                message=(
                    f"{rel} specifies `custom_generate = {cval!r}`, loading untrusted Python generation "
                    "logic when `trust_remote_code=True`."
                ),
                location=f"{rel}:custom_generate",
                evidence=cval[:140],
                remediation="Remove `custom_generate` or audit the pinned module before enabling `trust_remote_code`.",
            )
        )
    auto_map = data.get("auto_map")
    if not isinstance(auto_map, dict) or not auto_map:
        return
    for hook_name, target in sorted(auto_map.items()):
        targets = target if isinstance(target, list) else [target]
        for entry in targets:
            if not isinstance(entry, str) or not entry.strip():
                continue
            val = entry.strip()
            if "--" in val:
                findings.append(
                    Finding(
                        rule_id="HF-AUTOMAP-002",
                        severity=Severity.CRITICAL,
                        category="supply_chain_code",
                        title=f"Cross-repository trust_remote_code auto_map ({hook_name})",
                        message=(
                            f"{rel} maps `{hook_name}` to external repository `{val}`; loading with "
                            "`trust_remote_code=True` fetches and executes remote third-party Python code."
                        ),
                        location=f"{rel}:auto_map.{hook_name}",
                        evidence=val[:140],
                        remediation="Never pass `trust_remote_code=True` without auditing the pinned target repo commit.",
                    )
                )
            else:
                findings.append(
                    Finding(
                        rule_id="HF-AUTOMAP-001",
                        severity=Severity.HIGH,
                        category="supply_chain_code",
                        title=f"Executable trust_remote_code auto_map hook ({hook_name})",
                        message=(
                            f"{rel} declares `auto_map.{hook_name} = {val!r}`, requiring arbitrary Python "
                            "code execution when loaded with `trust_remote_code=True`."
                        ),
                        location=f"{rel}:auto_map.{hook_name}",
                        evidence=val[:140],
                        remediation="Audit the referenced local Python module before enabling `trust_remote_code`.",
                    )
                )


def _scan_safetensors_index(path: Path, rel: str, findings: list[Finding]) -> None:
    try:
        data = json.loads(_read_bounded_text(path))
    except json.JSONDecodeError as exc:
        findings.append(
            Finding(
                rule_id="ST-INDEX-PARSE",
                severity=Severity.MEDIUM,
                category="binary_structure",
                title=f"Malformed safetensors index JSON ({rel})",
                message=str(exc),
                location=rel,
            )
        )
        return
    wmap = data.get("weight_map") if isinstance(data, dict) else None
    if not isinstance(wmap, dict):
        return
    shards = sorted({str(v) for v in wmap.values() if isinstance(v, str)})
    root_resolved = path.parent.resolve()
    for shard in shards:
        norm = shard.replace("\\", "/")
        if norm.startswith("/") or ".." in norm.split("/"):
            findings.append(
                Finding(
                    rule_id="ST-INDEX-TRAVERSAL",
                    severity=Severity.CRITICAL,
                    category="binary_structure",
                    title="Path traversal in safetensors index weight_map",
                    message=f"Index {rel} references shard {shard!r} escaping model directory.",
                    location=f"{rel}:weight_map",
                    evidence=shard[:120],
                    remediation="Reject index files pointing outside the model directory.",
                )
            )
            continue
        candidate = (path.parent / norm).resolve()
        if root_resolved not in candidate.parents and candidate != root_resolved:
            findings.append(
                Finding(
                    rule_id="ST-INDEX-TRAVERSAL",
                    severity=Severity.CRITICAL,
                    category="binary_structure",
                    title="Symlink/path escape in safetensors index weight_map",
                    message=f"Shard {shard!r} resolves outside {rel}'s directory.",
                    location=f"{rel}:weight_map",
                    evidence=shard[:120],
                )
            )
        elif not candidate.is_file():
            findings.append(
                Finding(
                    rule_id="ST-INDEX-MISSING",
                    severity=Severity.MEDIUM,
                    category="binary_structure",
                    title=f"Missing safetensors shard referenced by {rel}",
                    message=f"Shard file {shard!r} listed in `weight_map` was not found on disk.",
                    location=f"{rel}:weight_map",
                    evidence=shard[:120],
                )
            )


def _scan_modelfile(path: Path, rel: str, findings: list[Finding]) -> None:
    text = _read_bounded_text(path)
    lines = text.splitlines()
    seen: set[tuple[str, str]] = set()
    i = 0
    while i < len(lines):
        m = _DIRECTIVE_RE.match(lines[i])
        lineno = i + 1
        i += 1
        if not m:
            continue
        directive = m.group(1).upper()
        val = m.group(2).strip()
        if val.startswith('"""'):
            rest = val[3:]
            if '"""' in rest:
                body = rest.split('"""', 1)[0]
            else:
                buf = [rest]
                while i < len(lines):
                    cur = lines[i]
                    i += 1
                    if '"""' in cur:
                        buf.append(cur.split('"""', 1)[0])
                        break
                    buf.append(cur)
                body = "\n".join(buf)
        else:
            body = val.strip().strip('"').strip("'")

        loc = f"{rel}:line:{lineno}:{directive}"
        if directive in ("FROM", "ADAPTER"):
            norm = body.replace("\\", "/")
            low_norm = norm.lower()
            if (
                ".." in norm.split("/")
                or low_norm.startswith(_SENSITIVE_ABS_PREFIXES)
                or low_norm.startswith(("file://", "~/"))
                or any(tok in low_norm for tok in _SENSITIVE_SUBDIR_MARKERS)
            ):
                findings.append(
                    Finding(
                        rule_id="OLLAMA-PATH-001",
                        severity=Severity.HIGH,
                        category="supply_chain_path",
                        title=f"Suspicious path traversal in Ollama Modelfile {directive}",
                        message=f"Modelfile `{directive}` references sensitive or escaping path {body!r}.",
                        location=loc,
                        evidence=body[:120],
                        remediation="Reference only vetted model names or local relative weight files.",
                    )
                )
        elif directive in ("TEMPLATE", "SYSTEM"):
            scan_unicode_stego(body, loc, findings)
            scan_text_payloads(body, loc, findings, False, seen)
            if _GO_TPL_DANGEROUS_RE.search(body):
                findings.append(
                    Finding(
                        rule_id="OLLAMA-TPL-001",
                        severity=Severity.MEDIUM,
                        category="template_ssti",
                        title="Suspicious Go template action in Ollama Modelfile",
                        message=f"Modelfile `{directive}` invokes dynamic Go template builtin at line {lineno}.",
                        location=loc,
                        evidence=body[:120],
                    )
                )


def _scan_single_companion(
    file_path: Path,
    rel: str,
    findings: list[Finding],
    templates: dict[str, str],
    *,
    custom_registry: str | Path | None = None,
) -> None:
    low = file_path.name.lower()
    if file_path.suffix.lower() in _TEMPLATE_EXTS:
        body = _read_bounded_text(file_path)
        templates[rel] = body
        findings.extend(analyze_chat_template(body, template_key=rel))
        return
    if low == "modelfile" or low.endswith(".modelfile"):
        _scan_modelfile(file_path, rel, findings)
        return
    if low.endswith(".index.json"):
        _scan_safetensors_index(file_path, rel, findings)
        return
    if file_path.suffix.lower() == ".py":
        findings.extend(analyze_python_file(file_path, location=rel))
        return
    is_adapter = is_adapter_config_name(low)
    if low in _TEMPLATE_JSON_NAMES or low in _CONFIG_JSON_NAMES or is_adapter:
        try:
            data = json.loads(_read_bounded_text(file_path))
        except json.JSONDecodeError as exc:
            findings.append(
                Finding(
                    rule_id="HF-JSON-PARSE",
                    severity=Severity.MEDIUM,
                    category="supply_chain_config",
                    title=f"Malformed JSON metadata file ({rel})",
                    message=str(exc),
                    location=rel,
                )
            )
            return
        if isinstance(data, dict):
            if low in _TEMPLATE_JSON_NAMES:
                extracted = _extract_json_templates(data, rel)
                for tkey, tbody in sorted(extracted.items()):
                    templates[tkey] = tbody
                    findings.extend(analyze_chat_template(tbody, template_key=tkey))
            if low in _CONFIG_JSON_NAMES or low in _TEMPLATE_JSON_NAMES:
                _scan_automap(data, rel, findings)
            if is_adapter:
                findings.extend(audit_peft_adapter_config(data, rel, custom_registry=custom_registry))


def scan_bundle(
    path: str | Path,
    *,
    verify_repo: str | None = None,
    custom_registry: str | Path | None = None,
    strict: bool = False,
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
        _scan_single_companion(target, target.name, findings, templates, custom_registry=custom_registry)
        fmt_label = "bundle-file"
    elif target.is_dir():
        fmt_label = "model-bundle"
        root_resolved = target.resolve()
        for child in sorted(target.rglob("*")):
            if any(p.startswith(".git") for p in child.relative_to(target).parts):
                continue
            rel = child.relative_to(target).as_posix()
            if child.is_symlink():
                try:
                    resolved = child.resolve()
                except (OSError, RuntimeError):
                    resolved = None
                if resolved is None or (root_resolved not in resolved.parents and resolved != root_resolved):
                    findings.append(
                        Finding(
                            rule_id="BUNDLE-SYMLINK-001",
                            severity=Severity.CRITICAL,
                            category="binary_structure",
                            title=f"Bundle symlink escapes model directory ({rel})",
                            message=f"Symlink `{rel}` resolves outside `{target.name}` or forms a loop.",
                            location=rel,
                            evidence=str(resolved)[:120] if resolved else rel,
                            remediation="Remove out-of-tree symlinks from model bundles before scanning or loading.",
                        )
                    )
                    continue
            if not child.is_file():
                continue
            low = child.name.lower()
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
                fr = inspect_safetensors(child)
                total_size += fr.file_size
                tensor_count += fr.tensor_count
                scanned_files.append(rel)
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
            elif is_pickle_artifact(child):
                fr = inspect_pickle(child, display_location=rel)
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
                _scan_single_companion(child, rel, findings, templates, custom_registry=custom_registry)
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

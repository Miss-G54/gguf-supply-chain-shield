"""Companion-file parsers & security analyzers for Hugging Face bundles and Ollama Modelfiles."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from gguf_shield.analyzers.lora_audit import audit_peft_adapter_config, is_adapter_config_name
from gguf_shield.analyzers.remote_code_ast import analyze_python_file
from gguf_shield.analyzers.template_ast import analyze_chat_template
from gguf_shield.formats.gguf_cve_guards import scan_hf_attn_config
from gguf_shield.formats.hf_pipeline_audit import (
    audit_diffusers_model_index,
    audit_safetensors_index_shards,
    audit_sentence_transformers_modules,
)
from gguf_shield.formats.hf_supply_chain_audit import scan_metadata_ssrf
from gguf_shield.formats.keras_rules import audit_config_node
from gguf_shield.formats.model_card_audit import audit_model_card_file, is_model_card
from gguf_shield.formats.modelfile_scanner import scan_modelfile_file
from gguf_shield.formats.runtime_cve_guards import (
    audit_ollama_manifest,
    is_ollama_manifest_dict,
    is_ollama_manifest_file,
    is_standalone_keras_config,
    scan_hf_activation_config,
    scan_hf_weights_traversal,
)
from gguf_shield.formats.tokenizer_scanner import (
    is_standalone_tokenizer_file,
    is_tokenizer_artifact,
    scan_tokenizer_config_dict,
    scan_tokenizer_file,
)
from gguf_shield.models import Finding, Severity

MAX_CONFIG_BYTES = 8 * 1024 * 1024
_MAX_AUTOMAP_DEPTH = 6
_TEMPLATE_JSON_NAMES = frozenset({"tokenizer_config.json", "chat_template.json", "processor_config.json"})
_CONFIG_JSON_NAMES = frozenset(
    {
        "config.json",
        "generation_config.json",
        "processor_config.json",
        "feature_extractor_config.json",
        "preprocessor_config.json",
        "model_index.json",
        "model_config.json",
        "modules.json",
    }
)
_TEMPLATE_EXTS = frozenset({".jinja", ".j2", ".jinja2"})
_WIN_DRIVE_RE = re.compile(r"^[a-zA-Z]:")
_SKIP_RECURSE_KEYS = frozenset({"auto_map", "custom_pipelines", "chat_template", "id2label", "label2id"})


class OversizeBundleFileError(ValueError):
    """Raised when a bundle companion config/template exceeds MAX_CONFIG_BYTES."""


def is_bundle_file(path: Path) -> bool:
    """Return True if path is a standalone model template, HF/PEFT config, model card, index, or Modelfile."""
    low = path.name.lower()
    if is_tokenizer_artifact(path) or is_model_card(path):
        return True
    if low in _TEMPLATE_JSON_NAMES or low in _CONFIG_JSON_NAMES or is_adapter_config_name(low):
        return True
    if is_ollama_manifest_file(path):
        return True
    if low == "modelfile" or low.endswith(".modelfile"):
        return True
    if low.endswith(".index.json"):
        return True
    if path.suffix.lower() == ".py":
        return True
    return path.suffix.lower() in _TEMPLATE_EXTS


def read_bounded_text(path: Path, max_bytes: int = MAX_CONFIG_BYTES) -> str:
    """Read a text companion file with a hard streaming byte cap (no stat TOCTOU)."""
    with path.open("rb") as fh:
        raw = fh.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise OversizeBundleFileError(
            f"Config/template file {path.name!r} exceeds {max_bytes // (1024 * 1024)} MiB safety cap."
        )
    return raw.decode("utf-8", errors="replace")


def _oversize_finding(rel: str, exc: OversizeBundleFileError) -> Finding:
    return Finding(
        rule_id="BUNDLE-SIZE-001",
        severity=Severity.HIGH,
        category="supply_chain_config",
        title=f"Oversized bundle metadata/template file ({rel})",
        message=str(exc),
        location=rel,
        remediation="Inspect or truncate unexpectedly huge metadata/template files before loading.",
    )


_JSON_TEMPLATE_KEYS = (
    "chat_template",
    "rerank_template",
    "default_chat_template",
    "prompt_template",
    "tool_template",
    "system_template",
    "additional_chat_templates",
)


def _extract_json_templates(data: dict[str, Any], prefix: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for tkey in _JSON_TEMPLATE_KEYS:
        raw = data.get(tkey)
        if isinstance(raw, str) and raw.strip():
            out[f"{prefix}:{tkey}"] = raw
        elif isinstance(raw, list):
            for idx, item in enumerate(raw):
                if isinstance(item, dict) and isinstance(item.get("template"), str):
                    tname = str(item.get("name") or f"item{idx}")
                    out[f"{prefix}:{tkey}[{tname}]"] = item["template"]
        elif isinstance(raw, dict):
            for k, v in raw.items():
                if isinstance(v, str) and v.strip():
                    out[f"{prefix}:{tkey}[{k}]"] = v
    return out


def _emit_automap_hook(
    findings: list[Finding],
    rel: str,
    loc: str,
    title: str,
    val: str,
    *,
    is_remote: bool,
) -> None:
    findings.append(
        Finding(
            rule_id="HF-AUTOMAP-002" if is_remote else "HF-AUTOMAP-001",
            severity=Severity.CRITICAL if is_remote else Severity.HIGH,
            category="supply_chain_code",
            title=title,
            message=(
                f"{rel} declares `{loc.split(':', 1)[-1]} = {val!r}`, loading untrusted "
                "Python code when `trust_remote_code=True`."
            ),
            location=loc,
            evidence=val[:140],
            remediation="Remove remote code hooks or audit the pinned target module before enabling `trust_remote_code`.",
        )
    )


def scan_automap(
    data: dict[str, Any],
    rel: str,
    findings: list[Finding],
    *,
    _prefix: str = "",
    _depth: int = 0,
) -> None:
    """Recursively scan HF/Diffusers JSON configs for trust_remote_code execution hooks."""
    for single_key in ("custom_generate", "_custom_pipeline", "custom_pipeline"):
        raw = data.get(single_key)
        if isinstance(raw, str) and raw.strip():
            cval = raw.strip()
            is_remote = "/" in cval or "--" in cval
            _emit_automap_hook(
                findings,
                rel,
                f"{rel}:{_prefix}{single_key}",
                f"Executable trust_remote_code {single_key} hook",
                cval,
                is_remote=is_remote,
            )

    auto_map = data.get("auto_map")
    if isinstance(auto_map, dict):
        for hook_name, target in sorted(auto_map.items()):
            targets = target if isinstance(target, list) else [target]
            for entry in targets:
                if not isinstance(entry, str) or not entry.strip():
                    continue
                val = entry.strip()
                is_remote = "--" in val
                title = (
                    f"Cross-repository trust_remote_code auto_map ({hook_name})"
                    if is_remote
                    else f"Executable trust_remote_code auto_map hook ({hook_name})"
                )
                _emit_automap_hook(
                    findings,
                    rel,
                    f"{rel}:{_prefix}auto_map.{hook_name}",
                    title,
                    val,
                    is_remote=is_remote,
                )

    custom_pipes = data.get("custom_pipelines")
    if isinstance(custom_pipes, dict):
        for task_name, spec in sorted(custom_pipes.items()):
            entries: list[str] = []
            if isinstance(spec, str):
                entries.append(spec)
            elif isinstance(spec, dict):
                for v in spec.values():
                    if isinstance(v, str):
                        entries.append(v)
                    elif isinstance(v, list):
                        entries.extend(x for x in v if isinstance(x, str))
            for entry in entries:
                val = entry.strip()
                if not val:
                    continue
                _emit_automap_hook(
                    findings,
                    rel,
                    f"{rel}:{_prefix}custom_pipelines.{task_name}",
                    f"Executable trust_remote_code custom_pipelines hook ({task_name})",
                    val,
                    is_remote=("--" in val or "/" in val),
                )

    if _depth < _MAX_AUTOMAP_DEPTH:
        for key, val in sorted(data.items()):
            if isinstance(val, dict) and key not in _SKIP_RECURSE_KEYS:
                scan_automap(val, rel, findings, _prefix=f"{_prefix}{key}.", _depth=_depth + 1)


def scan_safetensors_index(path: Path, rel: str, findings: list[Finding]) -> None:
    """Validate safetensors sharded index weight_map against path traversal and symlink loops."""
    try:
        data = json.loads(read_bounded_text(path))
    except OversizeBundleFileError as exc:
        findings.append(_oversize_finding(rel, exc))
        return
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
        audit_safetensors_index_shards(data, rel, [], findings)
        return
    shards = sorted({str(v) for v in wmap.values() if isinstance(v, str)})
    audit_safetensors_index_shards(data, rel, shards, findings)
    root_resolved = path.parent.resolve()
    for shard in shards:
        norm = shard.replace("\\", "/")
        if (
            "\x00" in shard
            or not norm.strip()
            or norm in (".", "./")
            or norm.startswith("/")
            or _WIN_DRIVE_RE.match(norm)
            or ".." in norm.split("/")
        ):
            findings.append(
                Finding(
                    rule_id="ST-INDEX-TRAVERSAL",
                    severity=Severity.CRITICAL,
                    category="binary_structure",
                    title="Path traversal in safetensors index weight_map",
                    message=f"Index {rel} references unsafe shard {shard!r} escaping model directory.",
                    location=f"{rel}:weight_map",
                    evidence=shard[:120],
                    remediation="Reject index files pointing outside the model directory.",
                )
            )
            continue
        try:
            candidate = (path.parent / norm).resolve()
        except (OSError, RuntimeError):
            findings.append(
                Finding(
                    rule_id="ST-INDEX-TRAVERSAL",
                    severity=Severity.CRITICAL,
                    category="binary_structure",
                    title="Symlink loop or unresolvable path in safetensors index weight_map",
                    message=f"Shard {shard!r} triggered a symlink loop or OS error during resolution.",
                    location=f"{rel}:weight_map",
                    evidence=shard[:120],
                )
            )
            continue
        if root_resolved not in candidate.parents:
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


def scan_modelfile(path: Path, rel: str, findings: list[Finding]) -> None:
    """Audit Ollama Modelfile FROM/ADAPTER paths and TEMPLATE/SYSTEM/MESSAGE payloads."""
    scan_modelfile_file(
        path,
        rel,
        findings,
        read_fn=read_bounded_text,
        oversize_exc_cls=OversizeBundleFileError,
        oversize_finding_fn=_oversize_finding,
    )


def scan_single_companion(
    file_path: Path,
    rel: str,
    findings: list[Finding],
    templates: dict[str, str],
    *,
    custom_registry: str | Path | None = None,
) -> dict[str, Any] | None:
    """Scan a single HF config, template, tokenizer, index, Python file, or Ollama Modelfile."""
    low = file_path.name.lower()
    if is_model_card(file_path):
        findings.extend(audit_model_card_file(file_path, rel))
        return None
    if is_standalone_tokenizer_file(file_path):
        return scan_tokenizer_file(file_path, rel, findings, templates=templates)
    if file_path.suffix.lower() in _TEMPLATE_EXTS:
        try:
            body = read_bounded_text(file_path)
        except OversizeBundleFileError as exc:
            findings.append(_oversize_finding(rel, exc))
            return
        templates[rel] = body
        findings.extend(analyze_chat_template(body, template_key=rel))
        return
    if low == "modelfile" or low.endswith(".modelfile"):
        scan_modelfile(file_path, rel, findings)
        return
    if low.endswith(".index.json"):
        scan_safetensors_index(file_path, rel, findings)
        return
    if file_path.suffix.lower() == ".py":
        findings.extend(analyze_python_file(file_path, location=rel))
        return
    is_adapter = is_adapter_config_name(low)
    is_manifest = is_ollama_manifest_file(file_path)
    if low in _TEMPLATE_JSON_NAMES or low in _CONFIG_JSON_NAMES or is_adapter or is_manifest:
        try:
            data = json.loads(read_bounded_text(file_path))
        except OversizeBundleFileError as exc:
            findings.append(_oversize_finding(rel, exc))
            return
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
        if low == "modules.json":
            audit_sentence_transformers_modules(data, rel, findings)
            return None
        if isinstance(data, dict):
            tok_summary: dict[str, Any] | None = None
            if is_manifest or is_ollama_manifest_dict(data):
                audit_ollama_manifest(data, rel, findings)
            if low in _TEMPLATE_JSON_NAMES or low in _CONFIG_JSON_NAMES:
                extracted = _extract_json_templates(data, rel)
                for tkey, tbody in sorted(extracted.items()):
                    templates[tkey] = tbody
                    findings.extend(analyze_chat_template(tbody, template_key=tkey))
            if low in _CONFIG_JSON_NAMES or low in _TEMPLATE_JSON_NAMES:
                scan_automap(data, rel, findings)
                scan_hf_attn_config(data, rel, findings)
                scan_hf_activation_config(data, rel, findings)
                scan_hf_weights_traversal(data, rel, findings)
                if is_standalone_keras_config(data):
                    audit_config_node(data, rel, findings)
            if low == "model_index.json":
                audit_diffusers_model_index(data, rel, findings)
            findings.extend(scan_metadata_ssrf(data, location_prefix=rel))
            if low == "tokenizer_config.json":
                tok_summary = scan_tokenizer_config_dict(data, rel, findings, templates=templates)
            if is_adapter:
                findings.extend(audit_peft_adapter_config(data, rel, custom_registry=custom_registry))
            return tok_summary
    return None

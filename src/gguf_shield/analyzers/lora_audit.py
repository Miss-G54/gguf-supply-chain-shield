"""Static security auditing for PEFT (`adapter_config.json`) and GGUF LoRA adapters."""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from gguf_shield.analyzers.template_rules import scan_unicode_stego
from gguf_shield.models import Finding, FormatReport, Severity
from gguf_shield.provenance.registry import verify_repository

_SENSITIVE_ABS_PREFIXES = ("/etc/", "/root/", "/proc/", "/sys/", "/var/run/", "c:/windows", "c:\\windows")
_TRUSTED_HF_HOSTS = frozenset({"huggingface.co", "www.huggingface.co", "hf.co"})
_TRUSTED_PARENT_LIBS = frozenset({
    "transformers",
    "diffusers",
    "peft",
    "timm",
    "sentence_transformers",
    "accelerate",
})
_KNOWN_GGUF_ADAPTER_TYPES = frozenset({"lora", "control_vector", "alora"})
_SHELL_META_RE = re.compile(r"[;&|`$<>]|\$\(|[\r\n]")
_URI_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://|^(?:data|javascript):", re.IGNORECASE)
_LORA_META_SSRF_RE = re.compile(
    r"(?:"
    r"\b169\.254\.169\.254\b|"
    r"\b169\.254\.170\.2\b|"
    r"\b100\.100\.100\.200\b|"
    r"\[?fd00:ec2::254\]?|"
    r"\bmetadata\.google\.internal\b|"
    r"\bmetadata\.azure\.internal\b|"
    r"/latest/meta-data\b|"
    r"/computeMetadata/v1\b|"
    r"\b(?:gopher|dict)://|"
    r"\bfile:///(?:etc|proc|root|var/run)/"
    r")",
    re.IGNORECASE,
)
_LORA_TENSOR_RE = re.compile(r"^(?P<base>.+?)\.(?P<side>lora_[ab])(?:\.weight)?$", re.IGNORECASE)
_MAX_SAFE_RANK = 1024
_MAX_SAFE_SCALE_RATIO = 32.0


def is_adapter_config_name(filename: str) -> bool:
    """Return True for PEFT adapter configuration JSON filenames."""
    low = filename.lower()
    return low == "adapter_config.json" or (low.startswith("adapter_config.") and low.endswith(".json"))


def _check_base_model_ref(
    ref: str,
    location: str,
    findings: list[Finding],
    *,
    custom_registry: str | Path | None = None,
) -> None:
    val = ref.strip()
    if not val:
        return
    norm = val.replace("\\", "/")
    low = val.lower()
    if val.startswith(("\\\\", "//")) or ".." in norm.split("/") or low.startswith(_SENSITIVE_ABS_PREFIXES):
        findings.append(
            Finding(
                rule_id="LORA-BASE-PATH",
                severity=Severity.CRITICAL,
                category="lora_adapter",
                title="Path traversal, UNC share, or sensitive path in LoRA base model reference",
                message=f"`{location}` points to suspicious local/UNC path {val!r}.",
                location=location,
                evidence=val[:140],
                remediation="Pin `base_model_name_or_path` to a verified Hugging Face repository ID or clean relative path.",
            )
        )
        return

    if _URI_SCHEME_RE.match(val):
        parsed = urlparse(val)
        host = (parsed.hostname or "").lower()
        if parsed.scheme.lower() != "https" or host not in _TRUSTED_HF_HOSTS:
            findings.append(
                Finding(
                    rule_id="LORA-BASE-URL",
                    severity=Severity.HIGH,
                    category="lora_adapter",
                    title="Untrusted or non-HTTPS remote base model URL in LoRA adapter",
                    message=f"`{location}` references external URL {val!r} outside trusted HTTPS Hugging Face hosts.",
                    location=location,
                    evidence=val[:140],
                    remediation="Avoid loading adapters referencing arbitrary remote URLs or insecure HTTP endpoints.",
                )
            )
            return

    if "/" in val and not val.startswith(("/", "./", "~")):
        prov = verify_repository(val, custom_registry_path=custom_registry)
        for pf in prov.findings:
            if pf.rule_id.startswith(("PROV-IOC-", "PROV-TYPO-")):
                findings.append(
                    Finding(
                        rule_id=pf.rule_id,
                        severity=pf.severity,
                        category="lora_adapter",
                        title=f"LoRA base model provenance alert: {pf.title}",
                        message=f"In `{location}`: {pf.message}",
                        location=location,
                        evidence=pf.evidence,
                        remediation=pf.remediation,
                    )
                )


def audit_peft_adapter_config(
    data: dict[str, Any],
    rel: str,
    *,
    custom_registry: str | Path | None = None,
) -> list[Finding]:
    """Audit a PEFT `adapter_config.json` dict for supply-chain & Trojan anomalies."""
    findings: list[Finding] = []

    # 1. base_model_name_or_path validation
    base_ref = data.get("base_model_name_or_path")
    if isinstance(base_ref, str) and base_ref.strip():
        _check_base_model_ref(base_ref, f"{rel}:base_model_name_or_path", findings, custom_registry=custom_registry)

    # 2. auto_mapping dynamic class/module resolution
    auto_map = data.get("auto_mapping")
    if isinstance(auto_map, dict) and auto_map:
        parent_lib = auto_map.get("parent_library")
        base_cls = auto_map.get("base_model_class")
        for key, raw_val in (("parent_library", parent_lib), ("base_model_class", base_cls)):
            if not isinstance(raw_val, str) or not raw_val.strip():
                continue
            s = raw_val.strip()
            if "--" in s:
                findings.append(
                    Finding(
                        rule_id="LORA-AUTOMAP-002",
                        severity=Severity.CRITICAL,
                        category="lora_adapter",
                        title=f"Cross-repository code reference in adapter auto_mapping.{key}",
                        message=f"{rel} maps `auto_mapping.{key}` to external repo `{s}`.",
                        location=f"{rel}:auto_mapping.{key}",
                        evidence=s[:140],
                        remediation="Inspect and remove cross-repository `auto_mapping` hooks before loading.",
                    )
                )
            elif key == "parent_library":
                top_pkg = s.split(".", 1)[0].lower()
                if top_pkg not in _TRUSTED_PARENT_LIBS:
                    findings.append(
                        Finding(
                            rule_id="LORA-AUTOMAP-001",
                            severity=Severity.HIGH,
                            category="lora_adapter",
                            title="Non-standard Python library in adapter auto_mapping.parent_library",
                            message=f"{rel} references custom `parent_library={s!r}`, which may import untrusted code.",
                            location=f"{rel}:auto_mapping.parent_library",
                            evidence=s[:140],
                            remediation="Audit the referenced Python module before loading this PEFT adapter.",
                        )
                    )

    # 3. revision string injection / traversal check
    rev = data.get("revision")
    if isinstance(rev, str) and rev.strip():
        if ".." in rev or _SHELL_META_RE.search(rev):
            findings.append(
                Finding(
                    rule_id="LORA-REV-001",
                    severity=Severity.HIGH,
                    category="lora_adapter",
                    title="Suspicious characters in adapter revision pin",
                    message=f"{rel} declares suspicious `revision={rev!r}` containing path traversal or shell metacharacters.",
                    location=f"{rel}:revision",
                    evidence=rev[:120],
                    remediation="Pin `revision` to a clean git branch, tag, or 40-hex commit SHA.",
                )
            )

    # 4. LoRA rank & alpha/rank scale sanity
    rank = data.get("r")
    alpha = data.get("lora_alpha")
    if rank is not None:
        if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0 or rank > _MAX_SAFE_RANK:
            findings.append(
                Finding(
                    rule_id="LORA-RANK-001",
                    severity=Severity.MEDIUM,
                    category="lora_adapter",
                    title="Abnormal LoRA rank (`r`) in adapter_config.json",
                    message=f"{rel} sets `r={rank!r}` outside normal bounds (1..{_MAX_SAFE_RANK}).",
                    location=f"{rel}:r",
                    evidence=repr(rank),
                    remediation="Verify adapter integrity; extreme ranks can cause memory spikes or unexpected full-weight replacement.",
                )
            )
        elif isinstance(alpha, (int, float)) and not isinstance(alpha, bool):
            if not math.isfinite(float(alpha)) or abs(float(alpha) / rank) > _MAX_SAFE_SCALE_RATIO:
                ratio = float(alpha) / rank if math.isfinite(float(alpha)) else float("inf")
                findings.append(
                    Finding(
                        rule_id="LORA-SCALE-001",
                        severity=Severity.MEDIUM,
                        category="lora_adapter",
                        title="Extreme LoRA scaling factor (`lora_alpha / r`)",
                        message=f"{rel} has `lora_alpha={alpha}` / `r={rank}` (ratio={ratio:.2f}x > {_MAX_SAFE_SCALE_RATIO:.0f}x).",
                        location=f"{rel}:lora_alpha",
                        evidence=f"alpha={alpha}, r={rank}",
                        remediation="Inspect adapter weights carefully; extreme scaling factors can hijack base model activations.",
                    )
                )

    # 5. Hidden Unicode steganography / BiDi overrides & cloud IMDS SSRF across all nested string fields
    def _walk_stego(obj: Any, loc: str, depth: int = 0) -> None:
        if depth > 8:
            return
        if isinstance(obj, str) and obj:
            scan_unicode_stego(obj, loc, findings)
            m_ssrf = _LORA_META_SSRF_RE.search(obj)
            if m_ssrf is not None:
                findings.append(
                    Finding(
                        rule_id="LORA-META-SSRF",
                        severity=Severity.CRITICAL,
                        category="lora_adapter",
                        title="Cloud IMDS or dangerous URI SSRF payload in LoRA adapter metadata",
                        message=f"`{loc}` embeds cloud metadata or dangerous URI probe `{m_ssrf.group(0)}`.",
                        location=loc,
                        evidence=obj[:140],
                        remediation="Reject LoRA adapters containing cloud IMDS endpoints or non-HTTP SSRF URIs.",
                    )
                )
        elif isinstance(obj, dict):
            for k, v in sorted(obj.items()):
                _walk_stego(v, f"{loc}:{k}", depth + 1)
        elif isinstance(obj, list):
            for idx, item in enumerate(obj[:256]):
                _walk_stego(item, f"{loc}[{idx}]", depth + 1)

    _walk_stego(data, rel)

    return findings


def audit_gguf_adapter(
    fmt: FormatReport,
    *,
    custom_registry: str | Path | None = None,
) -> list[Finding]:
    """Audit GGUF LoRA/adapter metadata & tensor pairing with zero FP on normal base models."""
    if fmt.file_format != "gguf":
        return []
    md = fmt.metadata
    gen_type = str(md.get("general.type", "")).strip().lower()
    adapter_type = str(md.get("adapter.type", "")).strip().lower()

    lora_a: dict[str, tuple[int, ...]] = {}
    lora_b: dict[str, tuple[int, ...]] = {}
    for t in fmt.tensors:
        m = _LORA_TENSOR_RE.match(t.name)
        if not m:
            continue
        side = m.group("side").lower()
        if side == "lora_a":
            lora_a[m.group("base")] = t.dimensions
        else:
            lora_b[m.group("base")] = t.dimensions

    has_lora_tensors = bool(lora_a or lora_b)
    declared_adapter = gen_type == "adapter" or bool(adapter_type)
    if not declared_adapter and not has_lora_tensors:
        return []

    findings: list[Finding] = []
    if has_lora_tensors and not declared_adapter:
        findings.append(
            Finding(
                rule_id="LORA-GGUF-UNDECLARED",
                severity=Severity.HIGH,
                category="lora_adapter",
                title="Undeclared LoRA adapter tensors embedded inside base GGUF",
                message=(
                    f"File declares general.type={gen_type or 'unset'!r} yet contains "
                    f"{len(lora_a)} lora_a and {len(lora_b)} lora_b tensors."
                ),
                location="tensors",
                evidence=", ".join(sorted(set(lora_a) | set(lora_b))[:4]),
                remediation="Verify whether unmerged adapter weights were intentionally bundled or silently injected.",
            )
        )

    if declared_adapter:
        if adapter_type and adapter_type not in _KNOWN_GGUF_ADAPTER_TYPES:
            findings.append(
                Finding(
                    rule_id="LORA-GGUF-TYPE",
                    severity=Severity.MEDIUM,
                    category="lora_adapter",
                    title=f"Unrecognized GGUF adapter.type ({adapter_type!r})",
                    message=f"Expected one of {sorted(_KNOWN_GGUF_ADAPTER_TYPES)}, got {adapter_type!r}.",
                    location="metadata:adapter.type",
                    evidence=adapter_type[:64],
                )
            )

        if not str(md.get("general.architecture", "")).strip():
            findings.append(
                Finding(
                    rule_id="LORA-GGUF-ARCH",
                    severity=Severity.LOW,
                    category="lora_adapter",
                    title="GGUF adapter missing general.architecture metadata",
                    message="Adapter does not declare a target `general.architecture`.",
                    location="metadata:general.architecture",
                )
            )

        orphans = sorted(set(lora_a) ^ set(lora_b))
        if orphans:
            findings.append(
                Finding(
                    rule_id="LORA-GGUF-PAIR",
                    severity=Severity.MEDIUM,
                    category="lora_adapter",
                    title="Unpaired LoRA A/B tensors in GGUF adapter",
                    message=f"Found {len(orphans)} tensor(s) missing their lora_a/lora_b counterpart.",
                    location="tensors",
                    evidence=", ".join(orphans[:5]),
                    remediation="Reject malformed or truncated LoRA GGUF adapters with unpaired projections.",
                )
            )

    alpha = md.get("adapter.lora.alpha")
    if isinstance(alpha, (int, float)) and not isinstance(alpha, bool):
        f_alpha = float(alpha)
        if not math.isfinite(f_alpha) or f_alpha <= 0 or f_alpha > 4096.0:
            findings.append(
                Finding(
                    rule_id="LORA-GGUF-ALPHA",
                    severity=Severity.MEDIUM,
                    category="lora_adapter",
                    title="Invalid or extreme adapter.lora.alpha in GGUF",
                    message=f"GGUF adapter specifies `adapter.lora.alpha={alpha!r}` outside (0, 4096].",
                    location="metadata:adapter.lora.alpha",
                    evidence=repr(alpha),
                )
            )
        else:
            ranks = {min(dims) for dims in lora_a.values() if len(dims) == 2 and min(dims) > 0}
            if ranks and (f_alpha / min(ranks)) > _MAX_SAFE_SCALE_RATIO:
                r_min = min(ranks)
                findings.append(
                    Finding(
                        rule_id="LORA-SCALE-001",
                        severity=Severity.MEDIUM,
                        category="lora_adapter",
                        title="Extreme GGUF LoRA scaling ratio (`alpha / rank`)",
                        message=f"Effective scale `alpha={f_alpha}` / `min_rank={r_min}` = {f_alpha / r_min:.2f}x > {_MAX_SAFE_SCALE_RATIO:.0f}x.",
                        location="metadata:adapter.lora.alpha",
                        evidence=f"alpha={f_alpha}, min_rank={r_min}",
                    )
                )

    for key in sorted(md):
        if key.startswith("general.base_model.") and key.endswith(".repo_url") and isinstance(md[key], str):
            _check_base_model_ref(md[key], f"metadata:{key}", findings, custom_registry=custom_registry)

    return findings

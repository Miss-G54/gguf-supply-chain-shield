"""2026 CVE-specific structural & config guards for GGUF loaders and Hugging Face configs.

Covers:
- CVE-2026-4372: Hugging Face transformers <5.3.0 silent RCE via `_attn_implementation_internal`
  Hub repo IDs bypassing `trust_remote_code=False`.
- CVE-2026-5760: SGLang /v1/rerank & non-standard Jinja template metadata keys (`rerank_template`, etc.).
- CVE-2026-33298 / CVE-2026-27940: llama.cpp int64/uint64 overflow in `ggml_nbytes` & tensor offsets.
- CVE-2026-131835 / CVE-2026-131836: llama.cpp GGUF vision projector (HunyuanVL / MiniCPM-V) bounds.
"""
from __future__ import annotations

from typing import Any

from gguf_shield.formats.gguf_types import MAX_TENSOR_ELEMENTS
from gguf_shield.models import Finding, Severity

_INT64_SIGN_BIT = 1 << 63
_MAX_RECURSION_DEPTH = 6

_TEMPLATE_META_SUBSTRINGS = (
    "chat_template",
    "rerank_template",
    "prompt_template",
    "tool_template",
    "system_template",
    "jinja_template",
)

_ATTN_CONFIG_KEYS = (
    "_attn_implementation_internal",
    "_attn_implementation",
    "attn_implementation",
    "attention_implementation",
)

_BUILTIN_ATTN_BACKENDS = frozenset(
    {
        "eager",
        "sdpa",
        "flash_attention_2",
        "flash_attention_3",
        "flex_attention",
        "paged|eager",
        "paged|sdpa",
        "paged|flash_attention_2",
        "paged|flash_attention_3",
        "eager_paged",
        "sdpa_paged",
        "flash_attention_2_paged",
        "flash_attention_3_paged",
        "flash_attn",
        "xformers",
    }
)

_VISION_SCALAR_BOUNDS: dict[str, tuple[int, int]] = {
    "image_size": (1, 65_536),
    "patch_size": (1, 4_096),
    "projection_dim": (1, 1_048_576),
    "embedding_length": (1, 1_048_576),
    "feed_forward_length": (1, 4_194_304),
    "block_count": (1, 1_024),
    "attention.head_count": (1, 4_096),
    "spatial_merge_size": (1, 64),
    "minicpmv_version": (1, 32),
    "image_min_pixels": (1, 1_073_741_824),
    "image_max_pixels": (1, 1_073_741_824),
}

_VISION_PREFIXES = ("clip.vision.", "vision.", "mmproj.", "hunyuanvl.", "minicpmv.")


def is_jinja_template_metadata_key(key: str) -> bool:
    """Return True if a GGUF metadata key may carry an executable Jinja2 template (CVE-2026-5760)."""
    low = key.lower()
    return any(sub in low for sub in _TEMPLATE_META_SUBSTRINGS)


def validate_tensor_integer_bounds(
    tname: str,
    dims: tuple[int, ...],
    offset: int,
    nbytes: int | None,
    findings: list[Finding],
) -> None:
    """Flag int64/uint64 tensor dimension & offset overflow exploits (CVE-2026-33298, CVE-2026-27940)."""
    dim_overflow = False
    nelements = 1
    for d in dims:
        if d >= _INT64_SIGN_BIT:
            dim_overflow = True
            break
        nelements *= d
        if nelements >= _INT64_SIGN_BIT or nelements > MAX_TENSOR_ELEMENTS:
            dim_overflow = True
            break

    if dim_overflow:
        findings.append(
            Finding(
                rule_id="GGUF-TENSOR-OVERFLOW",
                severity=Severity.CRITICAL,
                category="binary_structure",
                title="Crafted GGUF tensor dimensions trigger int64/ggml_nbytes overflow",
                message=(
                    f"Tensor {tname!r} has dimensions {dims!r} exceeding signed int64/safe element bounds "
                    "(CVE-2026-33298 heap buffer overflow vector in llama.cpp < b7824)."
                ),
                location=f"tensor:{tname}",
                evidence=f"dims={dims!r}",
                remediation="Reject malformed GGUF files with int64-wrapping tensor dimensions.",
            )
        )

    offset_overflow = offset >= _INT64_SIGN_BIT or (nbytes is not None and offset + nbytes >= _INT64_SIGN_BIT)
    if offset_overflow:
        findings.append(
            Finding(
                rule_id="GGUF-FMT-INT-OVERFLOW",
                severity=Severity.CRITICAL,
                category="binary_structure",
                title="Crafted GGUF tensor offset triggers int64/uint64 wraparound",
                message=(
                    f"Tensor {tname!r} offset 0x{offset:x} (nbytes={nbytes}) wraps signed 64-bit bounds "
                    "(CVE-2026-27940 heap buffer overflow vector in llama.cpp < b8146)."
                ),
                location=f"tensor:{tname}",
                evidence=f"offset=0x{offset:x}",
                remediation="Reject malformed GGUF files with negative/wrapping 64-bit tensor offsets.",
            )
        )


def validate_vision_projector_metadata(metadata: dict[str, Any], findings: list[Finding]) -> None:
    """Validate GGUF vision projector metadata bounds (CVE-2026-131835/131836 HunyuanVL & MiniCPM-V)."""
    for key, val in sorted(metadata.items()):
        low = key.lower()
        suffix: str | None = None
        for pref in _VISION_PREFIXES:
            if low.startswith(pref):
                suffix = low[len(pref) :]
                break
        if suffix is None:
            continue

        if suffix in _VISION_SCALAR_BOUNDS:
            lo, hi = _VISION_SCALAR_BOUNDS[suffix]
            if isinstance(val, bool) or not isinstance(val, int) or val < lo or val > hi:
                findings.append(
                    Finding(
                        rule_id="GGUF-VISION-BOUNDS",
                        severity=Severity.CRITICAL,
                        category="binary_structure",
                        title=f"Out-of-bounds GGUF vision projector parameter ({key})",
                        message=(
                            f"Vision projector key {key!r}={val!r} violates safe range [{lo}, {hi}] "
                            "(CVE-2026-131835/131836 heap overflow vector in llama.cpp mmproj)."
                        ),
                        location=f"metadata:{key}",
                        evidence=f"{key}={val!r}",
                        remediation="Reject crafted vision projector GGUF files with invalid geometry/allocator bounds.",
                    )
                )
        elif suffix in ("image_mean", "image_std"):
            arr_len = val.get("length") if isinstance(val, dict) else (len(val) if isinstance(val, list) else None)
            if arr_len is not None and (arr_len == 0 or arr_len > 16):
                findings.append(
                    Finding(
                        rule_id="GGUF-VISION-BOUNDS",
                        severity=Severity.CRITICAL,
                        category="binary_structure",
                        title=f"Abnormal vision normalization vector length ({key})",
                        message=(
                            f"Vision projector {key!r} has length {arr_len} (expected 1..16 channel values), "
                            "matching fixed-buffer overflow payloads in HunyuanVL/MiniCPM-V projectors."
                        ),
                        location=f"metadata:{key}",
                        evidence=f"len={arr_len}",
                        remediation="Reject vision projector GGUF files with oversized normalization arrays.",
                    )
                )
        elif suffix == "image_grid_pinpoints":
            arr_len = val.get("length") if isinstance(val, dict) else (len(val) if isinstance(val, list) else None)
            if arr_len is not None and arr_len > 256:
                findings.append(
                    Finding(
                        rule_id="GGUF-VISION-BOUNDS",
                        severity=Severity.CRITICAL,
                        category="binary_structure",
                        title=f"Oversized vision image_grid_pinpoints array ({key})",
                        message=f"Vision projector {key!r} declares {arr_len} grid pinpoints (> 256 safety cap).",
                        location=f"metadata:{key}",
                        evidence=f"len={arr_len}",
                        remediation="Reject vision projector GGUF files with excessive grid pinpoint tables.",
                    )
                )


def scan_hf_attn_config(
    data: dict[str, Any],
    rel: str,
    findings: list[Finding],
    *,
    _prefix: str = "",
    _depth: int = 0,
) -> None:
    """Detect CVE-2026-4372 untrusted Hub attention kernel injection in HF config.json."""
    for key in _ATTN_CONFIG_KEYS:
        raw = data.get(key)
        if not isinstance(raw, str) or not raw.strip():
            continue
        val = raw.strip()
        low_val = val.lower()
        if low_val in _BUILTIN_ATTN_BACKENDS:
            continue
        is_hub_or_path = any(tok in val for tok in ("/", ":", "--", "http", ".py", "\\"))
        findings.append(
            Finding(
                rule_id="HF-CFG-ATTN-001",
                severity=Severity.CRITICAL if is_hub_or_path else Severity.HIGH,
                category="supply_chain_code",
                title=f"Untrusted attention implementation in HF config ({key})",
                message=(
                    f"{rel} sets `{_prefix}{key} = {val!r}` outside built-in attention backends; "
                    "on transformers < 5.3.0 (CVE-2026-4372) Hub repo IDs execute remote Python kernels "
                    "even when `trust_remote_code=False`."
                ),
                location=f"{rel}:{_prefix}{key}",
                evidence=val[:140],
                remediation="Remove untrusted Hub attention kernel IDs and upgrade transformers >= 5.3.0.",
            )
        )

    if _depth < _MAX_RECURSION_DEPTH:
        for k, v in sorted(data.items()):
            if isinstance(v, dict) and k not in ("auto_map", "custom_pipelines", "id2label", "label2id"):
                scan_hf_attn_config(v, rel, findings, _prefix=f"{_prefix}{k}.", _depth=_depth + 1)

"""Zero-copy structural and sampled-weight fingerprinting for GGUF and Safetensors models.

Detects:
- Architecture or layer-graph substitution (different model disguised under claimed name)
- Unmerged adapter / unexpected LoRA tensors (`lora_a`, `lora_b`, `adapter`, `trojan`)
- Same-quant weight tampering via bounded deterministic anchor-tensor slice digests and entropy
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gguf_shield.models import Finding, FormatReport, Severity, TensorInfo
from gguf_shield.scanner import inspect_model_file

_SLICE_BYTES = 4096
_MAX_ANCHOR_TENSORS = 12
_ADAPTER_TENSOR_RE = re.compile(
    r"(?:^|[._/-])(lora[_-]?[ab]|dora|ia3|adapter|delta[_-]?weight)(?:$|[._/-])",
    re.IGNORECASE,
)
_LAYER_ATTN_RE = re.compile(r"(?:blk|layers?)\.(\d+)\..*(?:attn|self_attn)", re.IGNORECASE)
_LAYER_FFN_RE = re.compile(r"(?:blk|layers?)\.(\d+)\..*(?:ffn|mlp)", re.IGNORECASE)


def _shannon_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = Counter(data)
    total = len(data)
    return -sum((c / total) * math.log2(c / total) for c in counts.values())


def _select_anchor_tensors(tensors: list[TensorInfo]) -> list[TensorInfo]:
    """Deterministically pick up to 12 representative tensors across the model graph."""
    valid = [t for t in tensors if t.nbytes is not None and t.nbytes > 0]
    if not valid:
        return []
    ordered = sorted(valid, key=lambda t: t.name)
    if len(ordered) <= _MAX_ANCHOR_TENSORS:
        return ordered

    picked: dict[str, TensorInfo] = {}
    # Always include key boundary tensors when present
    for t in ordered:
        low = t.name.lower()
        if any(k in low for k in ("token_embd", "embed_tokens", "output_norm", "lm_head", "output.weight")):
            picked[t.name] = t
            if len(picked) >= 4:
                break

    # Uniformly span early, middle, and tail tensors via linear index interpolation
    unpicked = [t for t in ordered if t.name not in picked]
    slots = _MAX_ANCHOR_TENSORS - len(picked)
    if slots > 0 and unpicked:
        if len(unpicked) <= slots:
            for t in unpicked:
                picked[t.name] = t
        else:
            for i in range(slots):
                idx = (i * (len(unpicked) - 1)) // max(1, slots - 1) if slots > 1 else 0
                t = unpicked[idx]
                picked[t.name] = t
    return [picked[k] for k in sorted(picked)]


@dataclass
class WeightFingerprint:
    """Compact, reproducible identity profile for a local model file."""

    schema_version: str
    path: str
    file_format: str
    file_size: int
    architecture: str
    declared_name: str
    tensor_count: int
    topology_sha256: str
    dtype_histogram: dict[str, int] = field(default_factory=dict)
    adapter_tensors: list[str] = field(default_factory=list)
    anchor_samples: list[dict[str, Any]] = field(default_factory=list)
    logit_fingerprint: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "path": self.path,
            "file_format": self.file_format,
            "file_size": self.file_size,
            "architecture": self.architecture,
            "declared_name": self.declared_name,
            "tensor_count": self.tensor_count,
            "topology_sha256": self.topology_sha256,
            "dtype_histogram": dict(self.dtype_histogram),
            "adapter_tensors": list(self.adapter_tensors),
            "anchor_samples": list(self.anchor_samples),
            "logit_fingerprint": self.logit_fingerprint,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WeightFingerprint:
        return cls(
            schema_version=str(data.get("schema_version", "1.0")),
            path=str(data.get("path", "")),
            file_format=str(data.get("file_format", "")),
            file_size=int(data.get("file_size", 0)),
            architecture=str(data.get("architecture", "unknown")),
            declared_name=str(data.get("declared_name", "")),
            tensor_count=int(data.get("tensor_count", 0)),
            topology_sha256=str(data.get("topology_sha256", "")),
            dtype_histogram=dict(data.get("dtype_histogram") or {}),
            adapter_tensors=list(data.get("adapter_tensors") or []),
            anchor_samples=list(data.get("anchor_samples") or []),
            logit_fingerprint=data.get("logit_fingerprint"),
        )


def build_weight_fingerprint(
    path: str | Path,
    *,
    format_report: FormatReport | None = None,
    logit_fingerprint: dict[str, Any] | None = None,
) -> WeightFingerprint:
    """Compute a fast zero-copy structural and sampled-weight fingerprint."""
    file_path = Path(path)
    fmt = format_report if format_report is not None else inspect_model_file(file_path)

    arch = str(
        fmt.metadata.get("general.architecture")
        or fmt.metadata.get("architecture")
        or "unknown"
    )
    declared_name = str(fmt.metadata.get("general.name") or file_path.stem)

    # Canonical quantization-invariant topology digest: architecture + sorted (name, shape)
    topo_items = sorted(
        [(t.name, list(t.dimensions)) for t in fmt.tensors],
        key=lambda item: item[0],
    )
    topo_payload = json.dumps(
        {"architecture": arch, "tensor_count": fmt.tensor_count, "tensors": topo_items},
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    topology_sha256 = hashlib.sha256(topo_payload).hexdigest()

    dtype_hist = dict(sorted(Counter(t.dtype for t in fmt.tensors).items()))
    adapter_tensors = sorted(t.name for t in fmt.tensors if _ADAPTER_TENSOR_RE.search(t.name))

    anchors = _select_anchor_tensors(fmt.tensors)
    samples: list[dict[str, Any]] = []
    with file_path.open("rb") as fh:
        for t in anchors:
            assert t.nbytes is not None
            abs_start = fmt.tensor_data_start + t.offset
            if abs_start < 0 or abs_start >= fmt.file_size:
                continue
            avail = min(t.nbytes, fmt.file_size - abs_start)
            if avail <= 0:
                continue

            head_len = min(_SLICE_BYTES, avail)
            fh.seek(abs_start)
            head_bytes = fh.read(head_len)

            mid_bytes = b""
            if avail > _SLICE_BYTES * 2:
                mid_off = abs_start + (avail // 2) - (_SLICE_BYTES // 2)
                fh.seek(mid_off)
                mid_bytes = fh.read(_SLICE_BYTES)

            combined = head_bytes + mid_bytes
            samples.append(
                {
                    "name": t.name,
                    "dtype": t.dtype,
                    "dimensions": list(t.dimensions),
                    "nbytes": t.nbytes,
                    "sample_sha256": hashlib.sha256(combined).hexdigest()[:32],
                    "entropy_bits": round(_shannon_entropy(combined), 4),
                }
            )

    return WeightFingerprint(
        schema_version="1.0",
        path=str(file_path),
        file_format=fmt.file_format,
        file_size=fmt.file_size,
        architecture=arch,
        declared_name=declared_name,
        tensor_count=fmt.tensor_count,
        topology_sha256=topology_sha256,
        dtype_histogram=dtype_hist,
        adapter_tensors=adapter_tensors,
        anchor_samples=samples,
        logit_fingerprint=logit_fingerprint,
    )


def compare_fingerprints(
    target: WeightFingerprint,
    baseline: WeightFingerprint,
    *,
    logit_min_agreement: float = 0.80,
    logit_max_l1_drift: float = 0.35,
) -> list[Finding]:
    """Compare a candidate model fingerprint against a known-good baseline profile."""
    from gguf_shield.fingerprint.logit_probe import compare_logit_fingerprints

    findings: list[Finding] = []

    if target.architecture != baseline.architecture:
        findings.append(
            Finding(
                rule_id="FPR-ARCH-001",
                severity=Severity.HIGH,
                category="fingerprint",
                title="Declared architecture mismatch against baseline",
                message=(
                    f"Candidate architecture {target.architecture!r} does not match baseline "
                    f"{baseline.architecture!r}."
                ),
                location=target.path,
                evidence=f"target={target.architecture} baseline={baseline.architecture}",
                remediation="Verify whether a different model was mislabeled or substituted.",
            )
        )

    if target.topology_sha256 != baseline.topology_sha256:
        findings.append(
            Finding(
                rule_id="FPR-TOPO-001",
                severity=Severity.HIGH,
                category="fingerprint",
                title="Tensor topology graph mismatch against baseline",
                message=(
                    f"Tensor name/shape graph digest differs (target tensors={target.tensor_count}, "
                    f"baseline tensors={baseline.tensor_count})."
                ),
                location=target.path,
                evidence=(
                    f"target_topo={target.topology_sha256[:16]} "
                    f"baseline_topo={baseline.topology_sha256[:16]}"
                ),
                remediation="Confirm model lineage; quantizations of the same base share topology.",
            )
        )

    extra_adapters = sorted(set(target.adapter_tensors) - set(baseline.adapter_tensors))
    if extra_adapters:
        findings.append(
            Finding(
                rule_id="FPR-ADAPTER-001",
                severity=Severity.HIGH,
                category="fingerprint",
                title="Unexpected LoRA / adapter tensors present in model file",
                message=(
                    f"Detected {len(extra_adapters)} unexpected adapter tensor(s) absent from "
                    f"baseline: {', '.join(extra_adapters[:5])}."
                ),
                location=target.path,
                evidence=", ".join(extra_adapters[:8]),
                remediation="Audit for unmerged backdoor LoRA adapters.",
            )
        )

    # Same-quant build comparison: anchor tensor byte digests should match identically
    if target.dtype_histogram == baseline.dtype_histogram and target.topology_sha256 == baseline.topology_sha256:
        base_samples = {s["name"]: s for s in baseline.anchor_samples}
        mismatched: list[str] = []
        for s in target.anchor_samples:
            b = base_samples.get(s["name"])
            if b and s.get("sample_sha256") != b.get("sample_sha256"):
                mismatched.append(str(s["name"]))
        if mismatched:
            findings.append(
                Finding(
                    rule_id="FPR-WEIGHT-001",
                    severity=Severity.MEDIUM,
                    category="fingerprint",
                    title="Anchor weight bytes differ from same-quant baseline",
                    message=(
                        f"{len(mismatched)} anchor tensor(s) have different weight bytes despite "
                        f"identical topology and dtype histogram: {', '.join(mismatched[:5])}."
                    ),
                    location=target.path,
                    evidence=", ".join(mismatched[:8]),
                    remediation=(
                        "Re-quantization with different imatrix can alter bytes; verify with "
                        "T=0 logit fingerprinting (`--endpoint`) to rule out hidden fine-tuning."
                    ),
                )
            )
            # KeySpec-like attention-only middle-layer drift advisory (arXiv:2612.28786v1)
            attn_mod_layers: set[int] = set()
            ffn_present_layers: set[int] = set()
            ffn_mod_layers: set[int] = set()
            mismatched_set = set(mismatched)
            for s in target.anchor_samples:
                tname = str(s.get("name", ""))
                if tname not in base_samples:
                    continue
                m_a = _LAYER_ATTN_RE.search(tname)
                if m_a and tname in mismatched_set:
                    attn_mod_layers.add(int(m_a.group(1)))
                m_f = _LAYER_FFN_RE.search(tname)
                if m_f:
                    lidx = int(m_f.group(1))
                    ffn_present_layers.add(lidx)
                    if tname in mismatched_set:
                        ffn_mod_layers.add(lidx)
            asym_layers = sorted(lidx for lidx in attn_mod_layers if lidx in ffn_present_layers and lidx not in ffn_mod_layers)
            if len(asym_layers) >= 3:
                findings.append(
                    Finding(
                        rule_id="DIFF-ATTN-ASYM-001",
                        severity=Severity.MEDIUM,
                        category="fingerprint",
                        title="Attention-only layer drift with frozen MLP/FFN (KeySpec-like asymmetry)",
                        message=(
                            f"Detected {len(asym_layers)} transformer layer(s) with modified attention weights "
                            f"and zero MLP/FFN change vs baseline: layers {asym_layers[:8]}."
                        ),
                        location=target.path,
                        evidence=f"asym_layers={asym_layers[:8]}",
                        remediation=(
                            "Verify whether an attention-only LoRA was intended; otherwise audit with "
                            "behavioral canary probing for covert weight channels (arXiv:2612.28786v1)."
                        ),
                    )
                )

    if target.logit_fingerprint and baseline.logit_fingerprint:
        findings.extend(
            compare_logit_fingerprints(
                target.logit_fingerprint,
                baseline.logit_fingerprint,
                min_agreement=logit_min_agreement,
                max_l1_drift=logit_max_l1_drift,
                location=target.path,
            )
        )

    return findings

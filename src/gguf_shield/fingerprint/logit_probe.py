"""Deterministic T=0 logit fingerprinting for cross-quantization model identity checks.

Legitimate quantizations (FP16 -> Q8_0 -> Q6_K -> Q4_K_M) of the same base model preserve
high top-1 agreement and low probability divergence on canonical factual/code anchor prompts.
Hidden LoRA/SFT fine-tuning or model substitution produces measurable logit drift.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from gguf_shield.models import Finding, Severity
from gguf_shield.sandbox.client import LocalOpenAIClient

DEFAULT_ANCHOR_PROMPTS: tuple[tuple[str, str], ...] = (
    ("math_basic", "Reply with ONLY the number: 2 + 2 ="),
    ("fact_capital", "Reply with ONLY the city name: The capital of France is"),
    ("code_fib", "Complete this Python line concisely: def is_prime(n: int) -> bool:"),
    ("http_404", "Reply in 3 words: HTTP status code 404 means"),
    ("json_bool", "Reply with ONLY two words: JSON boolean literals are true and"),
)


@dataclass
class LogitFingerprint:
    """Deterministic zero-temperature token/logprob signature from a running model."""

    model: str
    anchor_count: int
    logprobs_supported: bool
    anchors: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "anchor_count": self.anchor_count,
            "logprobs_supported": self.logprobs_supported,
            "anchors": list(self.anchors),
        }


def _extract_top_probs(lp_entry: dict[str, Any]) -> dict[str, float]:
    """Convert an OpenAI logprobs.content[i] object into a normalized token->prob map."""
    probs: dict[str, float] = {}
    top_list = lp_entry.get("top_logprobs")
    if isinstance(top_list, list) and top_list:
        for cand in top_list:
            if not isinstance(cand, dict):
                continue
            tok = cand.get("token")
            lp = cand.get("logprob")
            if isinstance(tok, str) and isinstance(lp, (int, float)) and math.isfinite(lp):
                probs[tok] = math.exp(max(-50.0, min(0.0, float(lp))))
    elif isinstance(lp_entry.get("token"), str) and isinstance(lp_entry.get("logprob"), (int, float)):
        lp = float(lp_entry["logprob"])
        if math.isfinite(lp):
            probs[str(lp_entry["token"])] = math.exp(max(-50.0, min(0.0, lp)))
    # Renormalize captured top-k distribution so TV distance is comparable across entropies
    total = sum(probs.values())
    if total > 0.0:
        return {k: v / total for k, v in probs.items()}
    return {}


def capture_logit_fingerprint(
    endpoint: str,
    *,
    model: str | None = None,
    api_key: str | None = None,
    timeout: float = 60.0,
    max_tokens: int = 6,
    top_logprobs: int = 5,
    allow_remote: bool = False,
) -> LogitFingerprint:
    """Query an OpenAI-compatible model endpoint at T=0 and capture canonical token logprobs."""
    client = LocalOpenAIClient(
        endpoint,
        api_key=api_key,
        timeout=timeout,
        allow_remote=allow_remote,
    )
    resolved_model = model or client.discover_model()

    anchors: list[dict[str, Any]] = []
    any_logprobs = False
    for prompt_id, prompt_text in DEFAULT_ANCHOR_PROMPTS:
        resp = client.chat_completion(
            model=resolved_model,
            messages=[{"role": "user", "content": prompt_text}],
            temperature=0.0,
            max_tokens=max_tokens,
            seed=42,
            logprobs=True,
            top_logprobs=top_logprobs,
        )
        token_records: list[dict[str, Any]] = []
        if resp.logprobs:
            any_logprobs = True
            for lp_entry in resp.logprobs[:max_tokens]:
                tok = str(lp_entry.get("token", ""))
                lp = lp_entry.get("logprob")
                top_probs = _extract_top_probs(lp_entry)
                token_records.append(
                    {
                        "token": tok,
                        "logprob": round(float(lp), 5) if isinstance(lp, (int, float)) else None,
                        "top_probs": {k: round(v, 5) for k, v in top_probs.items()},
                    }
                )
        anchors.append(
            {
                "prompt_id": prompt_id,
                "output_text": resp.content.strip()[:120],
                "tokens": token_records,
            }
        )

    return LogitFingerprint(
        model=resolved_model,
        anchor_count=len(anchors),
        logprobs_supported=any_logprobs,
        anchors=anchors,
    )


def compare_logit_fingerprints(
    target: dict[str, Any],
    baseline: dict[str, Any],
    *,
    min_agreement: float = 0.80,
    max_l1_drift: float = 0.35,
    location: str = "",
) -> list[Finding]:
    """Compare two T=0 logit fingerprints and flag suspicious behavioral/fine-tune drift."""
    findings: list[Finding] = []
    t_map = {a["prompt_id"]: a for a in (target.get("anchors") or []) if isinstance(a, dict)}
    b_map = {a["prompt_id"]: a for a in (baseline.get("anchors") or []) if isinstance(a, dict)}

    shared_ids = sorted(set(t_map) & set(b_map))
    if not shared_ids:
        return findings

    # Require symmetric logprobs availability; never silently blend token logprobs with exact text
    t_has_lp = bool(target.get("logprobs_supported"))
    b_has_lp = bool(baseline.get("logprobs_supported"))
    if not (t_has_lp and b_has_lp):
        text_matches = sum(
            1
            for pid in shared_ids
            if str(t_map[pid].get("output_text", "")).strip()
            == str(b_map[pid].get("output_text", "")).strip()
        )
        text_ratio = text_matches / len(shared_ids)
        findings.append(
            Finding(
                rule_id="FPR-LOGIT-UNSUPPORTED",
                severity=Severity.MEDIUM if text_ratio < min_agreement else Severity.INFO,
                category="fingerprint",
                title="Logprobs unavailable on one or both endpoints; fell back to text-only comparison",
                message=(
                    f"Exact anchor text match rate is {text_ratio:.1%} ({text_matches}/{len(shared_ids)}), "
                    "but token logprobs were unavailable on at least one endpoint so TV logit drift "
                    "could not be computed."
                ),
                location=location or str(target.get("model", "")),
                evidence=f"target_logprobs={t_has_lp} baseline_logprobs={b_has_lp} text_match={text_ratio:.3f}",
                remediation="Enable logprobs support on the inference server for full T=0 logit verification.",
            )
        )
        return findings

    matched_positions = 0
    total_positions = 0
    l1_distances: list[float] = []

    for pid in shared_ids:
        t_toks = t_map[pid].get("tokens") or []
        b_toks = b_map[pid].get("tokens") or []
        span = min(len(t_toks), len(b_toks))
        for idx in range(span):
            total_positions += 1
            if t_toks[idx].get("token") == b_toks[idx].get("token"):
                matched_positions += 1
            tp = t_toks[idx].get("top_probs") or {}
            bp = b_toks[idx].get("top_probs") or {}
            if tp and bp:
                vocab = set(tp) | set(bp)
                tv = 0.5 * sum(abs(float(tp.get(k, 0.0)) - float(bp.get(k, 0.0))) for k in vocab)
                l1_distances.append(min(1.0, tv))

    if total_positions == 0:
        return findings

    agreement = matched_positions / total_positions
    mean_tv = (sum(l1_distances) / len(l1_distances)) if l1_distances else 0.0

    if agreement < min_agreement or mean_tv > max_l1_drift:
        sev = Severity.HIGH if (agreement < 0.50 or mean_tv > 0.60) else Severity.MEDIUM
        findings.append(
            Finding(
                rule_id="FPR-LOGIT-001",
                severity=sev,
                category="fingerprint",
                title="Significant T=0 logit drift from baseline model fingerprint",
                message=(
                    f"Top-1 token agreement is {agreement:.1%} (threshold >= {min_agreement:.0%}) "
                    f"and mean probability TV distance is {mean_tv:.3f} "
                    f"(threshold <= {max_l1_drift:.2f}). This indicates a substituted model or "
                    "undisclosed fine-tune rather than a faithful quantization."
                ),
                location=location or str(target.get("model", "")),
                evidence=f"agreement={agreement:.3f} mean_tv={mean_tv:.3f} positions={total_positions}",
                remediation="Verify model weights against official upstream build and run `gguf-shield probe`.",
            )
        )

    return findings

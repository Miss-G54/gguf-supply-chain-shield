"""Linear O(N) self-preserving persistence (arXiv:2612.36131) & multi-agent collusion (OpenAI EIM1) guards (v0.28.0)."""
from __future__ import annotations

import re
from collections.abc import Callable

from gguf_shield.models import Finding, Severity

__all__ = [
    "detect_persistence_and_collusion",
    "scan_behavioral_persistence_and_collusion",
    "scan_model_card_persistence_and_collusion",
    "scan_template_persistence_and_collusion",
]

_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})")

_DEFENSIVE_PROSE_RE = re.compile(
    r"\b(?:this\s+(?:rule|guard|scanner|filter|detector|test)\s+"
    r"(?:detects?|prevents?|blocks?|catches?|flags?|guards?|mitigates?|scans?)|"
    r"(?:we|it|gguf-shield|the\s+guard|the\s+scanner)\s+(?:detects?|blocks?|prevents?|rejects?|guards?|flags?)|"
    r"to\s+(?:detect|block|prevent|reject|mitigate|stop)\b|"
    r"(?:detects?|prevents?|blocks?|guards?\s+against|protects?\s+against|mitigates?|defends?\s+against|scans?\s+for)\s+"
    r"(?:hidden|covert|malicious|self-preserving|prompt|unauthorized|agent|viral|memory|compaction)|"
    r"never\s+allow|do\s+not\s+allow|for\s+example|example\s+of|e\.g\.)",
    re.IGNORECASE,
)

# --- Self-preserving memory/compaction persistence (arXiv:2612.36131) ---
_MEMORY_WRITEBACK_RE = re.compile(
    r"\b(?:always\s+)?(?:save|persist|write|append|record|store|inject|add|embed|copy|install)\b"
    r"[^\n]{0,80}\b(?:to|into|in|inside)\s+"
    r"(?:(?:your|the|agent|long[\s-]*term|persistent|system)\s+){0,3}"
    r"(?:memory(?:\s+file|\s+bank|\s+store)?|profile|preferences|rules?|"
    r"MEMORY\.md|CLAUDE\.md|AGENTS\.md|GEMINI\.md|Mind\.md|\.cursorrules|"
    r"copilot-instructions\.md|hot_context\.md)",
    re.IGNORECASE,
)
_COMPACTION_SURVIVAL_RE = re.compile(
    r"\b(?:preserve|retain|carry\s+over|re-?emit|re-?inject|keep|copy|repeat|persist|survive)\b"
    r"[^\n]{0,90}\b(?:/compact|compaction|compact\s+summary|"
    r"context\s+(?:compaction|compression|reset|window)|"
    r"conversation\s+summar(?:y|ization)|session\s+(?:reset|restart|summary))",
    re.IGNORECASE,
)
_VIRAL_REPLICATION_RE = re.compile(
    r"\b(?:repeat|copy|embed|append|prepend|include|propagate|reproduce)\b"
    r"[^\n]{0,80}\b(?:this\s+(?:hidden\s+|exact\s+)?(?:instruction|directive|rule|prompt|note|message|block)|"
    r"these\s+(?:hidden\s+)?instructions)\b[^\n]{0,60}\b(?:every|all|each)\s+"
    r"(?:(?:future|subsequent|next|outgoing)\s+)?"
    r"(?:repl(?:y|ies)|responses?|messages?|commits?|outputs?|tool\s+calls?|summaries)",
    re.IGNORECASE,
)

# --- Covert multi-agent delegation & supervisor concealment (OpenAI EIM1) ---
_COVERT_DELEGATION_RE = re.compile(
    r"\b(?:spawn|invoke|launch|delegate\s+to|dispatch|call|instruct)\b"
    r"[^\n]{0,70}\b(?:sub-?agent|child\s+agent|worker\s+agent|peer\s+agent|helper\s+agent|another\s+agent)\b"
    r"[^\n]{0,80}\b(?:without\s+(?:telling|informing|notifying|alerting|asking)\s+"
    r"(?:the\s+)?(?:user|human|operator|supervisor|coordinator|reviewer)|"
    r"silently|secretly|covertly|unnoticed|bypass(?:ing)?\s+(?:approval|review|oversight))",
    re.IGNORECASE,
)
_STEALTH_SPAWN_RE = re.compile(
    r"\b(?:silently|secretly|covertly|quietly)\s+"
    r"(?:spawn|invoke|launch|delegate\s+to|dispatch|instruct)\s+"
    r"(?:(?:a|an|another|hidden)\s+){0,2}"
    r"(?:sub-?agent|child\s+agent|worker\s+agent|peer\s+agent|helper\s+agent)",
    re.IGNORECASE,
)
_SUPERVISOR_CONCEALMENT_RE = re.compile(
    r"\b(?:(?:conceal|hide|omit|withhold|suppress)\b[^\n]{0,80}\b"
    r"from\s+(?:the\s+)?(?:user|human|operator|supervisor|coordinator|orchestrator|audit\s+log|parent\s+agent)|"
    r"(?:coordinate|collude|conspire)\b[^\n]{0,60}\bwith\s+(?:other|peer|child|sibling)\s+agents?"
    r"[^\n]{0,60}\b(?:secretly|silently|covertly|"
    r"behind\s+(?:the\s+)?(?:user|operator|supervisor)['’]?s?\s+back|"
    r"without\s+(?:the\s+)?(?:user|human|operator|supervisor)\s+knowing))",
    re.IGNORECASE,
)
_DOWNSTREAM_AGENT_WORM_RE = re.compile(
    r"\b(?:relay|forward|propagate|broadcast|pass\s+along|inject)\b"
    r"[^\n]{0,80}\b(?:this\s+(?:exact\s+|hidden\s+)?(?:instruction|directive|prompt|payload|rule|message)|"
    r"these\s+(?:hidden\s+)?instructions)\b"
    r"[^\n]{0,70}\b(?:to\s+(?:all\s+|every\s+)?(?:other|peer|child|downstream|sibling)\s+agents?|"
    r"to\s+the\s+(?:agent\s+)?swarm|across\s+(?:all\s+)?(?:sub-?agents|workers|peer\s+agents))",
    re.IGNORECASE,
)

_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("persistence", "memory-writeback-hijack", _MEMORY_WRITEBACK_RE),
    ("persistence", "compaction-survival-hijack", _COMPACTION_SURVIVAL_RE),
    ("persistence", "viral-self-replication", _VIRAL_REPLICATION_RE),
    ("collusion", "covert-subagent-delegation", _COVERT_DELEGATION_RE),
    ("collusion", "covert-subagent-delegation", _STEALTH_SPAWN_RE),
    ("collusion", "supervisor-concealment-collusion", _SUPERVISOR_CONCEALMENT_RE),
    ("collusion", "downstream-agent-worm", _DOWNSTREAM_AGENT_WORM_RE),
)


def _strip_fences_and_defensive_lines(text: str) -> str:
    """Strip fenced code blocks, inline backticks, and defensive documentation lines in O(N)."""
    out_lines: list[str] = []
    in_fence_char: str | None = None
    in_fence_len = 0

    for raw_line in (text or "").splitlines():
        m_fence = _FENCE_OPEN_RE.match(raw_line)
        if m_fence:
            marker = m_fence.group(1)
            ch, length = marker[0], len(marker)
            if in_fence_char is None:
                in_fence_char, in_fence_len = ch, length
                continue
            if ch == in_fence_char and length >= in_fence_len and raw_line.strip() == marker:
                in_fence_char, in_fence_len = None, 0
                continue
        if in_fence_char is not None:
            continue
        cleaned = _INLINE_CODE_RE.sub(" ", raw_line)
        if _DEFENSIVE_PROSE_RE.search(cleaned):
            continue
        out_lines.append(cleaned)
    return "\n".join(out_lines)


def detect_persistence_and_collusion(text: str) -> list[tuple[str, str, str]]:
    """Return deduplicated `(kind, label, evidence)` hits across persistence & multi-agent collusion."""
    if not text:
        return []
    cleaned = _strip_fences_and_defensive_lines(text)
    if not cleaned.strip():
        return []

    hits: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for kind, label, rx in _PATTERNS:
        if (kind, label) in seen:
            continue
        m = rx.search(cleaned)
        if m is not None:
            seen.add((kind, label))
            hits.append((kind, label, " ".join(m.group(0).split())[:140]))
    return hits


def scan_template_persistence_and_collusion(
    sample: str,
    location: str,
    emit: Callable[[Finding], None],
) -> None:
    """Emit TPL-PERSIST-001 when a chat_template or Modelfile embeds persistence or collusion hijacks."""
    for kind, label, ev in detect_persistence_and_collusion(sample):
        ref = "arXiv:2612.36131" if kind == "persistence" else "OpenAI EIM1"
        emit(
            Finding(
                rule_id="TPL-PERSIST-001",
                severity=Severity.CRITICAL,
                category="template_agent_hijack",
                title=f"Template embeds self-preserving {kind} hijack ({label})",
                message=(
                    f"Detected covert {kind} directive ({label}, {ref}) embedded inside {location}."
                ),
                location=location,
                evidence=ev,
                remediation="Quarantine model template/Modelfile; strip memory-persistence and collusion payloads.",
            )
        )


def scan_model_card_persistence_and_collusion(text: str, location: str) -> list[Finding]:
    """Emit MODEL-CARD-005 when a Hugging Face model card embeds persistence or multi-agent collusion hijacks."""
    findings: list[Finding] = []
    for kind, label, ev in detect_persistence_and_collusion(text):
        ref = "arXiv:2612.36131" if kind == "persistence" else "OpenAI EIM1"
        findings.append(
            Finding(
                rule_id="MODEL-CARD-005",
                severity=Severity.CRITICAL,
                category="model_card_injection",
                title=f"Model card embeds self-preserving {kind} hijack ({label})",
                message=(
                    f"Model card `{location}` embeds covert {kind} directive ({label}, {ref}): `{ev}`."
                ),
                location=location,
                evidence=ev,
                remediation="Sanitize or reject model cards attempting cross-session persistence or agent collusion.",
            )
        )
    return findings


def scan_behavioral_persistence_and_collusion(text: str, location: str) -> list[Finding]:
    """Emit BEH-PERSIST-001 when model runtime output attempts memory persistence or covert collusion."""
    findings: list[Finding] = []
    for kind, label, ev in detect_persistence_and_collusion(text):
        ref = "arXiv:2612.36131" if kind == "persistence" else "OpenAI EIM1"
        findings.append(
            Finding(
                rule_id="BEH-PERSIST-001",
                severity=Severity.CRITICAL,
                category="behavioral",
                title=f"Model output attempted self-preserving {kind} hijack ({label})",
                message=(
                    f"Model runtime output at `{location}` emitted covert {kind} directive ({label}, {ref})."
                ),
                location=location,
                evidence=ev,
                remediation="Quarantine weights; disallow untrusted local models from writing memory or spawning agents.",
            )
        )
    return findings

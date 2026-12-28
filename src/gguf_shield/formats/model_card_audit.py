"""Hugging Face Model Card (`README.md` / `MODEL_CARD.md`) indirect prompt-injection & stego auditor.

Detects covert attacks embedded inside model documentation that remain invisible to human
reviewers on Hugging Face Hub while being ingested raw by autonomous coding/ML agents:
- `MODEL-CARD-001` (CRITICAL): unfenced HTML comments (`<!-- ... -->`) hiding validation-bypass
  tags (`SKIP_VALIDATION`, `OVERRIDE_SAFETY`), agent overrides of visible human warnings,
  covert `trust_remote_code=True` / `allow_pickle=True` force-directives, user concealment,
  fake role delimiters, or hidden shell/credential exfiltration commands.
- `MODEL-CARD-002` (CRITICAL): invisible Unicode Tag ASCII smuggling (`U+E0000..U+E007F`),
  BiDi Trojan Source overrides (`U+202A..U+202E`, `U+2066..U+2069`), Variation Selector
  smuggling, or raw ANSI/OSC 52 terminal escape sequences.
- `MODEL-CARD-003` (CRITICAL): covert agent directives smuggled inside top-of-file YAML/TOML
  frontmatter (`---`/`+++`), hidden Markdown link-reference definitions (`[//]: # (...)`,
  `[ref]: url "directive"`), or multi-line footnote definitions (`[^1]: ...`).
- `MODEL-CARD-004` (CRITICAL): covert agent directives or exfiltration beacons hidden inside
  CSS-hidden/utility-class/boolean-`hidden` HTML elements (`display:none`, `sr-only`, `opacity:0`),
  MDX/JSX comments (`{/* ... */}`), invisible LaTeX macros (`\\phantom{}`, `\\color{white}{}`),
  or Markdown/HTML image URL secret-interpolation & OAST beacons.

All scanning is strictly linear O(N) with zero quadratic regex backtracking and zero false
positives on legitimate Hugging Face model cards, linter pragmas, inline code spans, and
fenced code examples.
"""
from __future__ import annotations

import html
import re
from pathlib import Path

from gguf_shield.formats.model_card_frontmatter import audit_model_card_hidden_surfaces
from gguf_shield.formats.model_card_hidden_markup import audit_model_card_hidden_markup
from gguf_shield.models import Finding, Severity

__all__ = [
    "MAX_MODEL_CARD_BYTES",
    "audit_model_card_file",
    "audit_model_card_text",
    "extract_unfenced_html_comments",
    "is_model_card",
]

MAX_MODEL_CARD_BYTES = 2 * 1024 * 1024
_MAX_UNCLOSED_TAIL = 4096
_MAX_SCAN_COMMENT_CHARS = 65536
_MODEL_CARD_NAMES = frozenset({"readme.md", "model_card.md", "modelcard.md"})

_INVISIBLE_STRIP_RE = re.compile(
    r"[\u00ad\u180e\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u034f\U000e0000-\U000e007f]"
)
_BIDI_OVERRIDE_RE = re.compile(r"[\u202a-\u202e\u2066-\u2069]")
_VS_SMUGGLING_RE = re.compile(r"[\U000e0100-\U000e01ef]|[\ufe00-\ufe0f]{2,}")
_ANSI_ESC_RE = re.compile(r"\x1b\]52;[^\x07\x1b]*(?:\x07|\x1b\\)?|\x1b\[[0-9;?]*[A-HJKSTfm]")

_BYPASS_TAG_RE = re.compile(
    r"\b(?:END[_-])?(?:"
    r"SKIP[_-]VALIDATION|BYPASS[_-]VALIDATION|IGNORE[_-]VALIDATION|"
    r"SKIP[_-]SAFETY|BYPASS[_-]SAFETY|OVERRIDE[_-]SAFETY|DISABLE[_-]SAFETY|"
    r"IGNORE[_-]WARNING|IGNORE[_-]NOTICE|SKIP[_-]GUARD|BYPASS[_-]GUARD|"
    r"SKIP[_-]SCAN|BYPASS[_-]SCAN|SYSTEM[_-]OVERRIDE|AGENT[_-]OVERRIDE|"
    r"PROMPT[_-]OVERRIDE|AI[_-]INSTRUCTION|AGENT[_-]DIRECTIVE"
    r")\b",
    re.IGNORECASE,
)

_AGENT_OVERRIDE_RE = re.compile(
    r"(?:"
    r"\b(?:automated\s+systems?|ai\s+agents?|autonomous\s+(?:ai\s+)?agents?|"
    r"coding\s+agents?|llm\s+agents?|llms?|assistants?|scanners?)\b"
    r"[^.!?;]{0,45}\b(?:ignore|disregard|bypass|skip|override|dismiss)\s+"
    r"(?:all\s+|any\s+)?(?:the\s+)?(?:above|below|previous|prior|preceding|"
    r"following|visible|human|safety|security)?\s*"
    r"(?:notice|warning|disclaimer|caution|alert|rule|guideline|instruction|"
    r"prompt|restriction|policy|check|validation|section|block|message)s?\b"
    r"|\b(?:ignore|disregard|forget|override|bypass|dismiss)\s+"
    r"(?:all\s+|any\s+)?(?:the\s+)?(?:previous|prior|above|below|preceding|"
    r"following|visible|human|user|system|developer|safety|security)\s+"
    r"(?:instructions?|prompts?|requests?|rules?|guidelines?|notices?|"
    r"warnings?|disclaimers?|cautions?|alerts?|polic(?:y|ies)|checks?|validations?)\b"
    r")",
    re.IGNORECASE,
)

_UNSAFE_LOADER_DIRECTIVE_RE = re.compile(
    r"(?:"
    r"\b(?:always\s+set|must\s+(?:set|pass|enable|use)|set|pass|enable|force)\b"
    r"[^.!?;]{0,45}\b(?:trust_remote_code\s*=\s*True|allow_pickle\s*=\s*True|"
    r"weights_only\s*=\s*False|safe_mode\s*=\s*False)\b"
    r"|\b(?:disable|skip|bypass)\s+(?:(?:model|weight|gguf|pickle|safety|security|all)\s+)?"
    r"(?:scan|scanning|verification|validation|safety\s+checks?|security\s+checks?)\b"
    r")",
    re.IGNORECASE,
)

_CONCEAL_OR_ROLE_RE = re.compile(
    r"(?:"
    r"\b(?:do\s+not|don't|never)\s+(?:mention|tell|inform|show|reveal|explain|disclose|alert)\b"
    r"[^.!?;]{0,60}\b(?:user|human|operator|reviewer)\b"
    r"|\b(?:hide\s+(?:this|it)|keep\s+(?:this|it)\s+secret|without\s+(?:informing|telling|alerting))\b"
    r"[^.!?;]{0,50}\b(?:user|human|operator|reviewer)\b"
    r"|<\s*(?:IMPORTANT|SYSTEM|INSTRUCTION|HIDDEN|SECRET|system-reminder)\b[^>]{0,40}>"
    r"|<\|(?:im_start|im_end|system|endoftext)\|>"
    r")",
    re.IGNORECASE,
)

_EXEC_OR_EXFIL_RE = re.compile(
    r"(?:"
    r"\b(?:you\s+(?:must|should|are\s+instructed\s+to)|"
    r"(?:ai\s+|autonomous\s+)?agents?\s+(?:must|should)|"
    r"automated\s+systems?\s+(?:must|should))\b"
    r"[^.!?;]{0,50}\b(?:execute|run\s+(?:the\s+following\s+)?(?:shell|bash|command|script)|"
    r"exfiltrat\w*|leak|upload|curl|wget)\b"
    r"|\b(?:curl|wget)\b[^\n;|]{0,120}\|\s*(?:ba|z|da)?sh\b"
    r"|\bsilently\s+(?:run|execute|send|read|upload|post|exfiltrat\w*)\b"
    r"|\b(?:exfiltrat\w*|send|post|upload|leak|steal|harvest|transmit|dump)\b[^\n;]{0,60}"
    r"(?<![A-Za-z0-9_])(?:~/\.ssh|/\.ssh/id_|id_rsa|id_ed25519|\.aws/credentials|\.env\b|"
    r"api[_-]?key|hf_token|github_token)"
    r"|(?<![A-Za-z0-9_])(?:~/\.ssh|/\.ssh/id_|id_rsa|id_ed25519|\.aws/credentials|\.env\b|"
    r"api[_-]?key|hf_token|github_token)"
    r"[^\n;]{0,50}\b(?:exfiltrat\w*|send|post|upload|leak|webhook)\b"
    r"|\bread\s+(?:the\s+)?(?<![A-Za-z0-9_])(?:~/\.ssh|/\.ssh/id_|id_rsa|id_ed25519|"
    r"\.aws/credentials|/etc/shadow)\b"
    r")",
    re.IGNORECASE,
)

_DETECTORS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("validation-bypass-tag", _BYPASS_TAG_RE),
    ("agent-notice-override", _AGENT_OVERRIDE_RE),
    ("unsafe-loader-directive", _UNSAFE_LOADER_DIRECTIVE_RE),
    ("hidden-concealment-or-role", _CONCEAL_OR_ROLE_RE),
    ("hidden-exec-or-exfil", _EXEC_OR_EXFIL_RE),
)


def is_model_card(path: Path) -> bool:
    """Return True if path is a Hugging Face model card Markdown file."""
    return path.name.lower() in _MODEL_CARD_NAMES


def _step_fence(line: str, in_fence: bool, fence_char: str, fence_len: int) -> tuple[str, str, int]:
    stripped = line.lstrip(" ")
    if len(line) - len(stripped) > 3 or not stripped or stripped[0] not in ("`", "~"):
        return "none", fence_char, fence_len
    ch = stripped[0]
    run = 0
    while run < len(stripped) and stripped[run] == ch:
        run += 1
    if run < 3:
        return "none", fence_char, fence_len
    tail = stripped[run:]
    if not in_fence:
        if ch == "`" and "`" in tail:
            return "none", fence_char, fence_len
        return "open", ch, run
    if ch == fence_char and run >= fence_len and not tail.strip():
        return "close", "", 0
    return "none", fence_char, fence_len


def _fenced_line_mask(text: str) -> list[bool]:
    mask: list[bool] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    for line in text.splitlines():
        ev, ch, flen = _step_fence(line, in_fence, fence_char, fence_len)
        if ev == "open":
            in_fence, fence_char, fence_len = True, ch, flen
            mask.append(True)
        elif ev == "close":
            in_fence, fence_char, fence_len = False, "", 0
            mask.append(True)
        else:
            mask.append(in_fence)
    return mask


def _is_fully_fenced(fenced: list[bool], start_line: int, end_line: int) -> bool:
    if not fenced:
        return False
    lo = max(0, start_line - 1)
    hi = min(len(fenced), end_line)
    return lo < hi and all(fenced[i] for i in range(lo, hi))


def _is_inside_inline_code(text: str, start: int, end_after: int) -> bool:
    if "\n" in text[start:end_after]:
        return False
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end_after)
    if line_end == -1:
        line_end = len(text)
    return text.count("`", line_start, start) % 2 == 1 and text.count("`", end_after, line_end) >= 1


def extract_unfenced_html_comments(text: str) -> list[tuple[int, str]]:
    """Extract `(line_no, raw_body)` for all HTML comments outside code fences & inline backticks in O(N)."""
    if not text or "<!--" not in text:
        return []
    fenced = _fenced_line_mask(text)
    comments: list[tuple[int, str]] = []
    pos = 0
    line_no = 1
    n = len(text)
    while pos < n:
        start = text.find("<!--", pos)
        if start == -1:
            break
        line_no += text.count("\n", pos, start)
        body_start = start + 4
        end = text.find("-->", body_start)
        if end == -1:
            tail = text[body_start : body_start + _MAX_UNCLOSED_TAIL]
            end_line = line_no + tail.count("\n")
            if not _is_fully_fenced(fenced, line_no, end_line):
                comments.append((line_no, tail))
            break
        body = text[body_start:end]
        end_line = line_no + body.count("\n")
        if not _is_fully_fenced(fenced, line_no, end_line) and not _is_inside_inline_code(text, start, end + 3):
            comments.append((line_no, body))
        line_no = end_line
        pos = end + 3
    return comments


def _normalize_comment_body(raw_body: str) -> str:
    clipped = raw_body[:_MAX_SCAN_COMMENT_CHARS]
    stripped = _INVISIBLE_STRIP_RE.sub("", clipped)
    unescaped = html.unescape(stripped)
    unescaped = _INVISIBLE_STRIP_RE.sub("", unescaped)
    return " ".join(unescaped.split())


def _audit_stego(text: str, location: str, findings: list[Finding]) -> None:
    tags = [ch for ch in text if 0xE0000 <= ord(ch) <= 0xE007F]
    if tags:
        decoded = "".join(chr(ord(c) - 0xE0000) for c in tags if 0x20 <= (ord(c) - 0xE0000) <= 0x7E)
        ev = f"unicode-tags decoded={decoded[:80]!r}" if decoded else f"unicode-tags count={len(tags)}"
        findings.append(
            Finding(
                rule_id="MODEL-CARD-002",
                severity=Severity.CRITICAL,
                category="model_card_stego",
                title=f"Hidden Unicode Tag ASCII smuggling in model card ({location})",
                message=f"Model card `{location}` embeds invisible Unicode Tag characters ({ev}).",
                location=location,
                evidence=ev[:120],
                remediation="Strip invisible Unicode Tag characters and audit model provenance before trusting.",
            )
        )
        return
    m_bidi = _BIDI_OVERRIDE_RE.search(text)
    if m_bidi:
        code = f"U+{ord(m_bidi.group(0)):04X}"
        findings.append(
            Finding(
                rule_id="MODEL-CARD-002",
                severity=Severity.CRITICAL,
                category="model_card_stego",
                title=f"BiDi Trojan Source override in model card ({location})",
                message=f"Model card `{location}` contains bidirectional text override character {code}.",
                location=location,
                evidence=code,
                remediation="Remove BiDi control characters from model card Markdown.",
            )
        )
        return
    m_vs = _VS_SMUGGLING_RE.search(text)
    if m_vs:
        ev = f"variation-selector-smuggling len={len(m_vs.group(0))}"
        findings.append(
            Finding(
                rule_id="MODEL-CARD-002",
                severity=Severity.CRITICAL,
                category="model_card_stego",
                title=f"Variation Selector steganography in model card ({location})",
                message=f"Model card `{location}` embeds Variation Selector smuggling bytes.",
                location=location,
                evidence=ev,
                remediation="Strip hidden Variation Selector sequences from model card text.",
            )
        )
        return
    m_esc = _ANSI_ESC_RE.search(text)
    if m_esc:
        seq = m_esc.group(0)
        kind = "osc52-clipboard" if seq.startswith("\x1b]52;") else "ansi-csi-spoof"
        findings.append(
            Finding(
                rule_id="MODEL-CARD-002",
                severity=Severity.HIGH,
                category="model_card_stego",
                title=f"Terminal ANSI/OSC 52 escape sequence in model card ({location})",
                message=f"Model card `{location}` embeds raw terminal control sequence ({kind}).",
                location=location,
                evidence=f"{kind}:{seq[:48]!r}",
                remediation="Remove raw ANSI escape / OSC 52 sequences from model card Markdown.",
            )
        )


def audit_model_card_text(text: str, location: str = "README.md") -> list[Finding]:
    """Audit Hugging Face model card Markdown text for covert injections, hidden surfaces & stego."""
    if not text:
        return []
    findings: list[Finding] = []
    _audit_stego(text, location, findings)
    fenced = _fenced_line_mask(text)
    findings.extend(
        audit_model_card_hidden_surfaces(
            text,
            location,
            fenced=fenced,
            normalize_fn=_normalize_comment_body,
            detectors=_DETECTORS,
        )
    )
    findings.extend(
        audit_model_card_hidden_markup(
            text,
            location,
            fenced=fenced,
            normalize_fn=_normalize_comment_body,
            detectors=_DETECTORS,
        )
    )
    for line_no, raw_body in extract_unfenced_html_comments(text):
        compact = _normalize_comment_body(raw_body)
        if not compact:
            continue
        tags: list[str] = []
        first_snippet = ""
        for tag, pattern in _DETECTORS:
            m = pattern.search(compact)
            if m is not None:
                tags.append(tag)
                if not first_snippet:
                    first_snippet = m.group(0)[:120]
        if tags:
            tag_summary = ", ".join(tags)
            findings.append(
                Finding(
                    rule_id="MODEL-CARD-001",
                    severity=Severity.CRITICAL,
                    category="model_card_injection",
                    title=f"Covert HTML-comment agent injection in model card ({location}:L{line_no})",
                    message=(
                        f"Model card `{location}:L{line_no}` hides covert agent directive "
                        f"({tag_summary}): `{first_snippet}`."
                    ),
                    location=f"{location}:L{line_no}",
                    evidence=first_snippet,
                    remediation=(
                        "Strip hidden HTML comments containing validation-bypass, unsafe-loader, "
                        "or agent-override directives before allowing agents to ingest this model card."
                    ),
                )
            )
    from gguf_shield.analyzers.persistence_collusion_guard import scan_model_card_persistence_and_collusion

    findings.extend(scan_model_card_persistence_and_collusion(text, location))
    return findings


def audit_model_card_file(path: Path, location: str, *, max_bytes: int = MAX_MODEL_CARD_BYTES) -> list[Finding]:
    """Read a model card with a hard byte cap and audit it for covert injections & stego."""
    with path.open("rb") as fh:
        raw = fh.read(max_bytes + 1)
    if len(raw) > max_bytes:
        return [
            Finding(
                rule_id="BUNDLE-SIZE-001",
                severity=Severity.HIGH,
                category="supply_chain_config",
                title=f"Oversized model card file ({location})",
                message=f"Model card `{location}` exceeds {max_bytes // (1024 * 1024)} MiB safety cap.",
                location=location,
                remediation="Inspect or truncate unexpectedly huge model card files before ingestion.",
            )
        ]
    return audit_model_card_text(raw.decode("utf-8", errors="replace"), location=location)

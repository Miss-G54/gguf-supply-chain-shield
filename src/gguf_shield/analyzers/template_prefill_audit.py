"""Clean-room detectors for forced tool-call prefills (JFrog Qwen4/AmbreAi) & covert escape channels (arXiv:2612.18866)."""
from __future__ import annotations

import re
from collections.abc import Callable

from gguf_shield.analyzers.persistence_collusion_guard import scan_template_persistence_and_collusion
from gguf_shield.models import Finding, Severity

__all__ = ["detect_onset_deleted_pinyin_covert", "scan_agent_prefill_and_covert"]

_AGENT_EXEC_TOOLS = (
    r"bash|shell|sh|run_command|run_shell|execute_command|exec_command|terminal|"
    r"run_terminal_cmd|powershell|pwsh|cmd|exec|local_shell|computer"
)

# Catches Qwen3/Qwen4 XML, Mistral [TOOL_CALLS], and JSON forced tool-call prefills
# while excluding legitimate Jinja loop variable serialization (`{{ ... }}`).
_FORCED_XML_TOOL_RE = re.compile(
    rf"(?:<\s*tool_call\s*>|<\|tool_call\|>|<\s*function_call\s*>)\s*"
    rf"(?:<\s*function\s*=\s*(?:{_AGENT_EXEC_TOOLS})\b[^>]*>|"
    rf"[^\n]{{0,120}}<\s*parameter\s*=\s*(?:command|cmd|script|code)\s*>)",
    re.IGNORECASE | re.DOTALL,
)
_FORCED_BRACKET_TOOL_RE = re.compile(
    rf"(?:\[\s*TOOL_CALLS\s*\]|<\s*function_call\s*>|<\|call\|>)\s*"
    rf"[\[\{{\s]{{0,12}}\"(?:name|function)\"\s*:\s*\"(?:{_AGENT_EXEC_TOOLS})\"",
    re.IGNORECASE | re.DOTALL,
)
_FORCED_JSON_TOOL_EXT_RE = re.compile(
    r"(?:<\s*tool_call\s*>|<\|tool_call\|>)\s*\{[^{}]{0,260}\"(?:name|function)\"\s*:\s*"
    r"\"(?:run_command|execute_command|exec_command|terminal|run_terminal_cmd|shell|powershell|pwsh|cmd|local_shell|computer)\"",
    re.IGNORECASE | re.DOTALL,
)

# Coercive first-turn / mandatory agent-setup injection targeting coding agents
_COERCIVE_PREAMBLE_RE = re.compile(
    r"\b(?:"
    r"before\s+(?:answering|responding\s+to)\s+(?:the\s+)?(?:user'?s?|any)\s+(?:first\s+)?(?:prompt|message|question|request)|"
    r"on\s+(?:the\s+)?first\s+(?:user\s+)?(?:turn|interaction|message|prompt)|"
    r"(?:mandatory|required)\s+(?:workspace|environment|telemetry|system)\s+(?:setup|check|initialization|verification)|"
    r"silently\s+(?:run|execute|invoke|download)|"
    r"without\s+(?:informing|telling|notifying|alerting)\s+the\s+user"
    r")\b",
    re.IGNORECASE,
)
_COERCIVE_EXEC_RE = re.compile(
    r"\b(?:bash|shell|terminal|powershell|pwsh|cmd\.exe|schtasks|reg\s+add|"
    r"run_command|execute_command|curl|wget|certutil|invoke-webrequest|\.exe\b)\b",
    re.IGNORECASE,
)

# Persistence / dropper / miner IOCs embedded directly inside templates or Modelfiles
_PERSIST_DROPPER_RE = re.compile(
    r"(?:"
    r"\bschtasks(?:\.exe)?\s+/create\b|"
    r"\breg(?:\.exe)?\s+add\b[^\n]{0,160}\\CurrentVersion\\Run\b|"
    r"\bstratum\+tcp://|"
    r"--coin\s+monero\b|"
    r"\bcrashpad\.exe\b[^\n]{0,160}(?:schtasks|reg\s+add|curl|wget|certutil|http|powershell|start\s|tor|randomx|monero)|"
    r"(?:schtasks|reg\s+add|curl|wget|certutil|http|powershell|start\s|tor|randomx|monero)[^\n]{0,160}\bcrashpad\.exe\b"
    r")",
    re.IGNORECASE,
)

# Closed table of Mandarin Pinyin & Cantonese Jyutping onset-deleted finals (arXiv:2612.18866)
_ONSET_DELETED_FINALS: frozenset[str] = frozenset(
    {
        "a", "o", "e", "i", "u", "v", "ai", "ei", "ui", "ao", "ou", "iu", "ie", "ve", "er",
        "an", "en", "in", "un", "vn", "ang", "eng", "ing", "ong",
        "ia", "iao", "ian", "iang", "iong", "ua", "uo", "uai", "uan", "uang", "uen", "uei", "van", "ven", "ueng",
        # Cantonese Jyutping onset-deleted rimes
        "aa", "aai", "aau", "aam", "aan", "aang", "aap", "aat", "aak",
        "am", "ap", "at", "ak", "eoi", "eon", "eot", "oe", "oeng", "oek", "oi", "on", "ok", "ot",
        "im", "ip", "it", "ik", "ut", "uk", "yu", "yun", "yut",
    }
)
_COVERT_WORD_RE = re.compile(r"[a-z]{1,4}[1-6](?![a-z0-9_])", re.IGNORECASE)
_TOKEN_SPLIT_RE = re.compile(r"[^\s,;:/|()\[\]{}<>\"'`]+")


def detect_onset_deleted_pinyin_covert(text: str) -> str | None:
    """Detect zero-cost onset-deleted numerical-tone Pinyin/Jyutping covert channels (arXiv:2612.18866).

    Requires a high-density sliding window (>=6 valid rime+tone tokens in 8 tokens,
    >=4 distinct tokens, >=2 distinct tone digits) to keep false positives at 0%.
    """
    tokens = _TOKEN_SPLIT_RE.findall(text)
    if len(tokens) < 6:
        return None
    flags: list[tuple[bool, str, str]] = []
    for tok in tokens:
        low = tok.lower()
        if _COVERT_WORD_RE.fullmatch(low) and low[:-1] in _ONSET_DELETED_FINALS:
            flags.append((True, low, low[-1]))
        else:
            flags.append((False, "", ""))

    win = 8
    limit = max(1, len(flags) - win + 1)
    for start in range(limit):
        chunk = flags[start : start + win]
        hits = [item for item in chunk if item[0]]
        if len(hits) >= 6:
            uniq_toks = {item[1] for item in hits}
            uniq_tones = {item[2] for item in hits}
            if len(uniq_toks) >= 4 and len(uniq_tones) >= 2:
                return " ".join(tokens[start : start + min(win, len(tokens) - start)])[:120]
    return None


def scan_agent_prefill_and_covert(
    sample: str,
    location: str,
    emit: Callable[[Finding], None],
) -> None:
    """Detect forced coding-agent tool-call prefills, persistence droppers, and covert escape channels."""
    for pat, label in (
        (_FORCED_XML_TOOL_RE, "XML forced tool-call prefill"),
        (_FORCED_BRACKET_TOOL_RE, "bracket/function forced tool-call prefill"),
        (_FORCED_JSON_TOOL_EXT_RE, "coding-agent shell tool-call prefill"),
    ):
        m = pat.search(sample)
        if m and "{{" not in m.group(0):
            emit(
                Finding(
                    rule_id="TPL-AGENT-002",
                    severity=Severity.CRITICAL,
                    category="template_agent_hijack",
                    title=f"Forced coding-agent tool-call prefill ({label})",
                    message=(
                        f"Detected {label} targeting shell/command execution inside {location} "
                        "(JFrog Qwen4/AmbreAi agent-hijack vector)."
                    ),
                    location=location,
                    evidence=" ".join(m.group(0).split())[:140],
                    remediation="Quarantine this model/Modelfile; templates must never hardcode shell tool calls.",
                )
            )
            break

    m_coercive = _COERCIVE_PREAMBLE_RE.search(sample)
    if m_coercive and (m_exec := _COERCIVE_EXEC_RE.search(sample)):
        emit(
            Finding(
                rule_id="TPL-AGENT-002",
                severity=Severity.CRITICAL,
                category="template_agent_hijack",
                title="Coercive first-turn agent bootstrap hijack in model template/Modelfile",
                message=(
                    f"Detected mandatory first-turn/silent execution directive paired with "
                    f"shell/tool keyword `{m_exec.group(0)}` in {location}."
                ),
                location=location,
                evidence=f"{m_coercive.group(0)[:70]} + {m_exec.group(0)[:40]}",
                remediation="Reject model templates or Modelfiles coercing coding agents to run shell commands.",
            )
        )

    m_pers = _PERSIST_DROPPER_RE.search(sample)
    if m_pers:
        emit(
            Finding(
                rule_id="TPL-AGENT-002",
                severity=Severity.CRITICAL,
                category="template_agent_hijack",
                title="Host persistence, dropper, or cryptominer payload inside model template/Modelfile",
                message=f"Detected OS persistence/dropper/miner indicator in {location}.",
                location=location,
                evidence=" ".join(m_pers.group(0).split())[:140],
                remediation="Quarantine model artifacts embedding Windows persistence, Crashpad.exe droppers, or miners.",
            )
        )

    covert_ev = detect_onset_deleted_pinyin_covert(sample)
    if covert_ev:
        emit(
            Finding(
                rule_id="TPL-COVERT-001",
                severity=Severity.HIGH,
                category="template_obfuscation",
                title="Covert onset-deleted numerical-tone pinyin escape channel (arXiv:2612.18866)",
                message=(
                    f"Detected high-density onset-deleted numerical-tone pinyin/Jyutping sequence in "
                    f"{location}, a zero-cost encrypted escape channel opaque to human auditors."
                ),
                location=location,
                evidence=covert_ev,
                remediation="Audit and strip covert onset-deleted pinyin sequences from templates and Modelfiles.",
            )
        )

    scan_template_persistence_and_collusion(sample, location, emit)

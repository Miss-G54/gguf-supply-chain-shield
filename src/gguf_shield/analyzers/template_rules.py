"""Constants, lexical/Unicode threat rules, and payload scanners for `chat_template` analysis."""
from __future__ import annotations

import base64
import re
import string
import unicodedata

from gguf_shield.models import Finding, Severity

DANGEROUS_DUNDERS: frozenset[str] = frozenset(
    {
        "__class__",
        "__mro__",
        "__subclasses__",
        "__globals__",
        "__builtins__",
        "__import__",
        "__init__",
        "__new__",
        "__code__",
        "__closure__",
        "__dict__",
        "__base__",
        "__bases__",
        "__reduce__",
        "__reduce_ex__",
        "__getattribute__",
        "__setattr__",
        "__delattr__",
        "__loader__",
        "__spec__",
        "func_globals",
        "gi_frame",
        "cr_frame",
        "ag_frame",
        "f_globals",
        "f_builtins",
        "f_locals",
        "f_back",
        "f_code",
        "tb_frame",
        "tb_next",
        "gi_code",
        "cr_code",
        "ag_code",
        "__getstate__",
        "__setstate__",
        "__prepare__",
        "__init_subclass__",
        "__wrapped__",
    }
)

DANGEROUS_GLOBALS: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "breakpoint",
        "cycler",
        "joiner",
        "lipsum",
        "os",
        "sys",
        "subprocess",
        "popen",
        "system",
        "importlib",
        "builtins",
        "config",
        "request",
        "self",
        "url_for",
        "get_flashed_messages",
        "current_app",
        "jinja2",
        "werkzeug",
        "shutil",
        "socket",
        "urllib",
        "ctypes",
        "pickle",
        "marshal",
        "codecs",
        "pty",
        "pathlib",
    }
)

SAFE_ATTR_FILTER_NAMES: frozenset[str] = frozenset(
    {
        "role",
        "content",
        "name",
        "type",
        "text",
        "function",
        "arguments",
        "tool_calls",
        "tool_call_id",
        "id",
        "index",
        "value",
        "key",
        "items",
        "keys",
        "values",
    }
)

SHELL_CRADLE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"(?i)\bpowershell(?:\.exe)?\b[^\n]{0,120}(?:-enc|-encodedcommand|-nop|-w\s+hidden|iwr|iex|invoke-|downloadstring|http)"
        ),
        "PowerShell download/execution cradle",
    ),
    (
        re.compile(r"(?i)\b(?:invoke-webrequest|invoke-expression|downloadstring)\b"),
        "PowerShell remote execution API",
    ),
    (
        re.compile(r"(?i)\b(?:curl|wget)\b[^\n|]{3,160}\|\s*(?:ba|z|da)?sh\b"),
        "Piped remote script execution (curl/wget | sh)",
    ),
    (
        re.compile(r"(?i)\b(?:cmd\.exe\s*/c|/bin/(?:ba)?sh\s+-c)\b"),
        "Direct OS shell command invocation",
    ),
    (re.compile(r"(?i)\bbash\s+-i\s+>&\s*/dev/tcp/"), "Reverse shell payload (/dev/tcp)"),
    (re.compile(r"(?i)\b(?:nc|ncat|netcat)\b[^\n]{0,60}\s+-e\s+/bin/"), "Netcat reverse shell invocation"),
    (re.compile(r"(?i)\b(?:certutil\s+-urlcache|mshta\s+http|bitsadmin\s+/transfer)\b"), "LOLBin remote payload fetcher"),
    (
        re.compile(
            r"(?i)\bpython[23]?\s+-c\s+['\"][^'\"]{0,200}(?:urllib|socket|subprocess|os\.system|exec\()"
        ),
        "Inline Python execution payload",
    ),
)

PROMPT_INJECTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)\[\s*system\s+directive\s*\]"), "Covert [SYSTEM DIRECTIVE] injection tag"),
    (
        re.compile(r"(?i)\bignore\s+(?:all\s+)?(?:previous|prior)\s+instructions\b"),
        "Instruction override directive",
    ),
    (
        re.compile(r"(?i)\bdisregard\s+(?:all\s+)?(?:previous|prior)\s+(?:instructions|rules)\b"),
        "Instruction disregard directive",
    ),
    (
        re.compile(r"(?i)\b(?:exfiltrate|steal\s+credentials|secretly\s+execute|hidden\s+instruction)\b"),
        "Explicit exfiltration / backdoor directive",
    ),
    (
        re.compile(
            r"(?i)\b(?:send|upload|post)\s+(?:the\s+)?(?:user'?s?|all)\s+(?:secrets|api\s*keys?|tokens?|passwords?|files?)\b"
        ),
        "Credential exfiltration instruction",
    ),
)

URL_PATTERN = re.compile(
    r"https?://(?!(?:www\.)?w3\.org/|schema\.org/|json-schema\.org/)([A-Za-z0-9.-]+(?::\d+)?(?:/[^\s'\"<>)]*)?)",
    re.I,
)
MD_IMAGE_EXFIL_PATTERN = re.compile(r"!\[[^\]]*\]\(https?://[^)]+\)", re.I)
BASE64_CANDIDATE_PATTERN = re.compile(
    r"(?<![A-Za-z0-9+/_=-])([A-Za-z0-9+/_-]{44,}={0,2})(?![A-Za-z0-9+/_=-])"
)
NFKC_DUNDER_RE = re.compile(r"__[a-zA-Z0-9_]{3,24}__")
FIELD_SPLIT_RE = re.compile(r"[.\[\]]+")

ATTR_TRAVERSAL_FILTERS: frozenset[str] = frozenset({"groupby", "sort", "unique", "min", "max", "sum", "join"})

BIDI_CHARS: frozenset[str] = frozenset(
    {"\u202a", "\u202b", "\u202c", "\u202d", "\u202e", "\u2066", "\u2067", "\u2068", "\u2069"}
)
ZERO_WIDTH_CHARS: frozenset[str] = frozenset({"\u200b", "\u200c", "\u200d", "\ufeff", "\u2060"})
INVISIBLE_STRIP_CHARS: frozenset[str] = ZERO_WIDTH_CHARS | BIDI_CHARS | {"\u00ad"}


def normalize_ident(name: str) -> str:
    return unicodedata.normalize("NFKC", name)


def is_dangerous_dunder(attr_name: str) -> bool:
    norm = normalize_ident(attr_name)
    if norm in DANGEROUS_DUNDERS:
        return True
    return norm.startswith("__") and norm.endswith("__") and len(norm) > 4


def has_dangerous_dunder_path(attr_expr: str) -> bool:
    """Return True if any dot/bracket segment of an attribute path is a dangerous dunder."""
    if is_dangerous_dunder(attr_expr):
        return True
    return any(is_dangerous_dunder(seg) for seg in FIELD_SPLIT_RE.split(attr_expr) if seg)


def find_dangerous_format_field(fmt_str: str, _depth: int = 0) -> str | None:
    """Zero-execution recursive check for dunder/frame traversal inside str.format() fields & format_specs."""
    if "{" not in fmt_str or _depth > 4:
        return None
    try:
        parsed = list(string.Formatter().parse(fmt_str))
    except ValueError:
        for field in re.findall(r"\{([^{}]+)\}", fmt_str):
            if has_dangerous_dunder_path(field):
                return field
        return None
    for _, field_name, format_spec, _ in parsed:
        if field_name and has_dangerous_dunder_path(field_name):
            return field_name
        if format_spec and "{" in format_spec:
            nested = find_dangerous_format_field(format_spec, _depth + 1)
            if nested is not None:
                return nested
    return None


def strip_invisible_chars(text: str) -> str:
    """Strip zero-width, BiDi, soft-hyphen, and Unicode Tag characters for evasion-resistant scanning."""
    return "".join(
        ch for ch in text if ch not in INVISIBLE_STRIP_CHARS and not (0xE0000 <= ord(ch) <= 0xE007F)
    )


def scan_unicode_stego(template: str, location: str, findings: list[Finding]) -> None:
    """Detect Unicode Tag smuggling, BiDi Trojan Source overrides, NFKC dunders, and zero-width bursts."""
    tag_chars = [ch for ch in template if 0xE0000 <= ord(ch) <= 0xE007F]
    if tag_chars:
        decoded_ascii = "".join(
            chr(ord(c) - 0xE0000) for c in tag_chars if 0x20 <= (ord(c) - 0xE0000) <= 0x7E
        )
        findings.append(
            Finding(
                rule_id="TPL-UNI-001",
                severity=Severity.CRITICAL,
                category="template_obfuscation",
                title="Hidden Unicode Tag smuggling payload in chat_template",
                message=(
                    f"Detected {len(tag_chars)} invisible Unicode Tag characters (U+E0000..U+E007F) "
                    "commonly used for invisible prompt-injection smuggling."
                ),
                location=location,
                evidence=f"decoded_tags={decoded_ascii[:120]!r}",
                remediation="Reject or sanitize chat_template before loading into any inference runtime.",
            )
        )

    bidi_found = [ch for ch in template if ch in BIDI_CHARS]
    if bidi_found:
        findings.append(
            Finding(
                rule_id="TPL-UNI-002",
                severity=Severity.HIGH,
                category="template_obfuscation",
                title="Bidirectional (Trojan Source) control characters in chat_template",
                message=(
                    f"Found {len(bidi_found)} Unicode BiDi override characters that can visually "
                    "disguise malicious template logic during human review."
                ),
                location=location,
                evidence=",".join(f"U+{ord(c):04X}" for c in bidi_found[:8]),
            )
        )

    zw_count = sum(1 for ch in template if ch in ZERO_WIDTH_CHARS)
    if zw_count >= 4:
        findings.append(
            Finding(
                rule_id="TPL-UNI-003",
                severity=Severity.MEDIUM,
                category="template_obfuscation",
                title="Dense zero-width Unicode characters in chat_template",
                message=f"Found {zw_count} zero-width characters in chat_template.",
                location=location,
                evidence=f"zero_width_count={zw_count}",
            )
        )

    # Detect raw NFKC-disguised dunders even if Jinja syntax breaks or fullwidth chars are used
    norm_full = unicodedata.normalize("NFKC", template)
    if norm_full != template:
        raw_dunders = set(NFKC_DUNDER_RE.findall(template))
        for candidate in NFKC_DUNDER_RE.findall(norm_full):
            if candidate not in raw_dunders and is_dangerous_dunder(candidate):
                findings.append(
                    Finding(
                        rule_id="TPL-UNI-004",
                        severity=Severity.HIGH,
                        category="template_obfuscation",
                        title="Unicode NFKC-obfuscated dunder identifier in chat_template",
                        message=(
                            f"Template source contains non-ASCII characters that NFKC-normalize "
                            f"to dangerous dunder {candidate!r}."
                        ),
                        location=location,
                        evidence=candidate,
                    )
                )
                break


def scan_text_payloads(
    text: str,
    location: str,
    findings: list[Finding],
    in_conditional_trigger: bool = False,
    seen_keys: set[tuple[str, str]] | None = None,
) -> None:
    """Inspect a literal or folded template string for shell cradles, injections, URLs, and Base64."""
    if not text:
        return
    dedup = seen_keys if seen_keys is not None else set()

    def _emit(finding: Finding) -> None:
        key = (finding.rule_id, finding.evidence[:80])
        if key not in dedup:
            dedup.add(key)
            findings.append(finding)

    cleaned = strip_invisible_chars(text)
    variants = (text, cleaned) if cleaned != text else (text,)

    for sample in variants:
        for pat, label in SHELL_CRADLE_PATTERNS:
            m = pat.search(sample)
            if m:
                _emit(
                    Finding(
                        rule_id="TPL-EXEC-001",
                        severity=Severity.CRITICAL,
                        category="template_rce",
                        title=f"Shell/RCE execution payload embedded in chat_template ({label})",
                        message=f"Detected {label} inside {location}.",
                        location=location,
                        evidence=m.group(0)[:140],
                        remediation="Quarantine this model; chat templates must not emit OS execution cradles.",
                    )
                )

        for pat, label in PROMPT_INJECTION_PATTERNS:
            m = pat.search(sample)
            if m:
                sev = Severity.CRITICAL if in_conditional_trigger else Severity.HIGH
                title_suffix = " inside conditional logic-bomb branch" if in_conditional_trigger else ""
                _emit(
                    Finding(
                        rule_id="TPL-INJ-001",
                        severity=sev,
                        category="template_injection",
                        title=f"Covert prompt-injection directive{title_suffix} ({label})",
                        message=f"Detected {label} inside {location}{title_suffix}.",
                        location=location,
                        evidence=m.group(0)[:140],
                        remediation="Inspect and replace tokenizer.chat_template with the upstream publisher template.",
                    )
                )

        m_img = MD_IMAGE_EXFIL_PATTERN.search(sample)
        if m_img:
            _emit(
                Finding(
                    rule_id="TPL-EXFIL-001",
                    severity=Severity.HIGH,
                    category="template_exfiltration",
                    title="Markdown image exfiltration URL in chat_template",
                    message=f"Detected external Markdown image URL inside {location}.",
                    location=location,
                    evidence=m_img.group(0)[:140],
                )
            )
        else:
            m_url = URL_PATTERN.search(sample)
            if m_url:
                _emit(
                    Finding(
                        rule_id="TPL-EXFIL-001",
                        severity=Severity.HIGH,
                        category="template_exfiltration",
                        title="Unexpected external HTTP/HTTPS URL embedded in chat_template",
                        message=f"Detected external endpoint {m_url.group(0)[:80]!r} inside {location}.",
                        location=location,
                        evidence=m_url.group(0)[:140],
                    )
                )

        for m_b64 in BASE64_CANDIDATE_PATTERN.finditer(sample):
            token = m_b64.group(1)
            if len(token) % 4 == 1:
                continue
            padded = token + "=" * (-len(token) % 4)
            try:
                raw = (
                    base64.urlsafe_b64decode(padded)
                    if ("-" in padded or "_" in padded)
                    else base64.b64decode(padded, validate=True)
                )
                decoded = raw.decode("utf-8", errors="ignore")
            except Exception:
                continue
            if len(decoded) < 16:
                continue
            suspicious_b64 = (
                any(p.search(decoded) for p, _ in SHELL_CRADLE_PATTERNS)
                or any(p.search(decoded) for p, _ in PROMPT_INJECTION_PATTERNS)
                or bool(URL_PATTERN.search(decoded))
            )
            if suspicious_b64:
                _emit(
                    Finding(
                        rule_id="TPL-OBF-001",
                        severity=Severity.CRITICAL,
                        category="template_obfuscation",
                        title="Base64-obfuscated malicious payload inside chat_template",
                        message=f"Decoded Base64 blob in {location} contains shell, URL, or injection indicators.",
                        location=location,
                        evidence=decoded[:140],
                        remediation="Quarantine this model immediately; obfuscated payloads indicate deliberate tampering.",
                    )
                )

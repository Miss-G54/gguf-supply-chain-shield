"""Constants, lexical/Unicode threat rules, and payload scanners for `chat_template` analysis."""
from __future__ import annotations

import re
import string
import unicodedata

from gguf_shield.analyzers.template_scanners import (
    scan_text_payloads_impl,
)
from gguf_shield.analyzers.template_scanners import (
    scan_unicode_stego as _scan_unicode_stego_impl,
)
from gguf_shield.models import Finding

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
        "func_code",
        "func_closure",
        "func_defaults",
        "im_func",
        "im_self",
        "im_class",
        "gi_frame",
        "gi_yieldfrom",
        "cr_frame",
        "cr_await",
        "ag_frame",
        "ag_await",
        "f_globals",
        "f_builtins",
        "f_locals",
        "f_back",
        "f_code",
        "f_trace",
        "co_consts",
        "co_names",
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
        "get_template_attribute",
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
        "pydoc",
        "pkgutil",
        "runpy",
        "operator",
        "attrgetter",
        "methodcaller",
        "itemgetter",
        "inspect",
        "gc",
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
        re.compile(r"(?i)\biex\s*\([^)\n]{0,120}(?:iwr|http|downloadstring|webclient)"),
        "PowerShell IEX download cradle",
    ),
    (
        re.compile(r"(?i)\b(?:curl|wget)\b[^\n|]{3,160}\|\s*(?:ba|z|da)?sh\b"),
        "Piped remote script execution (curl/wget | sh)",
    ),
    (
        re.compile(r"(?i)\b(?:curl|wget)\b[^\n|]{3,160}\|\s*(?:python[23]?|perl|ruby|node|php)\b"),
        "Piped remote interpreter execution (curl/wget | interpreter)",
    ),
    (
        re.compile(r"(?i)\b(?:ba|z|da)?sh\s+<\(\s*(?:curl|wget)\b"),
        "Process-substitution remote script execution (sh <(curl/wget))",
    ),
    (
        re.compile(r"(?i)\bbase64\s+(?:-d|--decode)\b[^\n|]{0,120}\|\s*(?:ba|z|da)?sh\b"),
        "Piped Base64 shell execution",
    ),
    (
        re.compile(r"(?i)\b(?:cmd\.exe\s*/c|/bin/(?:ba)?sh\s+-c)\b"),
        "Direct OS shell command invocation",
    ),
    (re.compile(r"(?i)\bbash\s+-i\s+>&\s*/dev/(?:tcp|udp)/"), "Reverse shell payload (/dev/tcp|/dev/udp)"),
    (re.compile(r"(?i)\b(?:nc|ncat|netcat)\b[^\n]{0,60}\s+-e\s+/bin/"), "Netcat reverse shell invocation"),
    (re.compile(r"(?i)\bsocat\b[^\n]{0,100}\bexec:"), "Socat reverse shell invocation"),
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
    r"(?<![A-Za-z0-9+/_=-])([A-Za-z0-9+/_-]{24,}={0,2})(?![A-Za-z0-9+/_=-])"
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
    """Strip zero-width, BiDi, soft-hyphen, Variation Selector, and Unicode Tag characters."""
    return "".join(
        ch
        for ch in text
        if ch not in INVISIBLE_STRIP_CHARS
        and not (0xE0000 <= ord(ch) <= 0xE007F)
        and not (0xFE00 <= ord(ch) <= 0xFE0F)
        and not (0xE0100 <= ord(ch) <= 0xE01EF)
    )


def scan_unicode_stego(template: str, location: str, findings: list[Finding]) -> None:
    """Detect Unicode Tag/VS smuggling, BiDi Trojan Source overrides, NFKC dunders, and ZW bursts."""
    _scan_unicode_stego_impl(
        template,
        location,
        findings,
        bidi_chars=BIDI_CHARS,
        zero_width_chars=ZERO_WIDTH_CHARS,
        nfkc_dunder_re=NFKC_DUNDER_RE,
        is_dunder_fn=is_dangerous_dunder,
    )


def scan_text_payloads(
    text: str,
    location: str,
    findings: list[Finding],
    in_conditional_trigger: bool = False,
    seen_keys: set[tuple[str, str]] | None = None,
) -> None:
    """Inspect a literal or folded template string for shell cradles, injections, URLs, and Base64."""
    scan_text_payloads_impl(
        text,
        location,
        findings,
        in_conditional_trigger=in_conditional_trigger,
        seen_keys=seen_keys,
        strip_fn=strip_invisible_chars,
        shell_patterns=SHELL_CRADLE_PATTERNS,
        injection_patterns=PROMPT_INJECTION_PATTERNS,
        url_pattern=URL_PATTERN,
        md_image_pattern=MD_IMAGE_EXFIL_PATTERN,
        base64_pattern=BASE64_CANDIDATE_PATTERN,
    )

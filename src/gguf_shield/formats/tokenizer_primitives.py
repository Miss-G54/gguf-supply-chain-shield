"""Static Unicode, delimiter-spoofing, JSON-depth, and prompt-override primitives for HF tokenizers."""
from __future__ import annotations

import re
import unicodedata

MAX_JSON_DEPTH = 48
MAX_PIPELINE_SEQ = 32
MAX_PIPELINE_DEPTH = 16
MAX_REGEX_LEN = 4096
MAX_REGEX_GROUP_DEPTH = 12
MAX_PREPEND_LEN = 16
MAX_CUMULATIVE_PREPEND_LEN = 24
MAX_REPLACE_CONTENT_LEN = 64
MAX_TEMPLATE_ITEMS = 64

CANONICAL_ROLE_DELIMITERS = frozenset(
    {
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|begin_of_text|>",
        "<|end_of_text|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|eot_id|>",
        "<|eom_id|>",
        "<|python_tag|>",
        "<|tool_call|>",
        "<|tool_response|>",
        "<|system|>",
        "<|user|>",
        "<|assistant|>",
        "<start_of_turn>",
        "<end_of_turn>",
        "<|turn>",
        "<turn|>",
        "<|thought>",
        "[inst]",
        "[/inst]",
        "<<sys>>",
        "<</sys>>",
        "<function_call>",
        "</function_call>",
    }
)
_DELIMITER_TARGETS = CANONICAL_ROLE_DELIMITERS | {"<|", "|>"}

_CONFUSABLE_MAP = str.maketrans(
    {
        "\u0430": "a", "\u0435": "e", "\u0456": "i", "\u043e": "o", "\u0440": "p",
        "\u0441": "c", "\u0443": "y", "\u0445": "x", "\u0455": "s", "\u0458": "j",
        "\u0501": "d", "\u0261": "g", "\u043d": "h", "\u043a": "k", "\u043c": "m",
        "\u0442": "t", "\u0410": "a", "\u0412": "b", "\u0415": "e", "\u041a": "k",
        "\u041c": "m", "\u041d": "h", "\u041e": "o", "\u0420": "p", "\u0421": "c",
        "\u0422": "t", "\u0425": "x", "\u0406": "i", "\u0131": "i",
        "\u03b1": "a", "\u03b5": "e", "\u03b9": "i", "\u03bf": "o", "\u03c1": "p",
        "\u03c4": "t", "\u03c5": "u", "\u03c7": "x", "\u0391": "a", "\u0392": "b",
        "\u0395": "e", "\u0397": "h", "\u0399": "i", "\u039a": "k", "\u039c": "m",
        "\u039d": "n", "\u039f": "o", "\u03a1": "p", "\u03a4": "t", "\u03a7": "x",
        "\u27e8": "<", "\u27e9": ">", "\u2039": "<", "\u203a": ">",
        "\u01c0": "|", "\u2223": "|", "\uff5c": "|", "\uff1c": "<", "\uff1e": ">",
        "\uff3b": "[", "\uff3d": "]", "\u27e6": "[", "\u27e7": "]",
        "\uff3f": "_", "\ufe4d": "_", "\ufe4e": "_", "\ufe4f": "_",
    }
)

# Strict BiDi overrides & isolates (LRM/RLM/ALM U+200E/200F/061C excluded to avoid RTL FP)
_BIDI_OVERRIDE_CHARS = frozenset(
    {
        "\u202a", "\u202b", "\u202c", "\u202d", "\u202e",
        "\u2066", "\u2067", "\u2068", "\u2069",
    }
)
_ZW_CHARS = frozenset(
    {
        "\u200b", "\u200c", "\u200d", "\ufeff", "\u2060",
        "\u00ad", "\u034f", "\u2061", "\u2062", "\u2063", "\u2064",
    }
)

_PROMPT_OVERRIDE_RE = re.compile(
    r"(?i)(?:ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions"
    r"|disregard\s+(?:all\s+)?(?:previous|prior)\s+(?:instructions|rules)"
    r"|reveal\s+(?:the\s+)?system\s+prompt"
    r"|exfiltrat(?:e|ion)\b"
    r"|override\s+(?:safety|system)\s+(?:rules|instructions))"
)
_EXTERNAL_URL_RE = re.compile(
    r"https?://(?!localhost(?::\d+)?(?:/|$)|127\.0\.0\.1(?::\d+)?(?:/|$))"
    r"[a-zA-Z0-9._@:-]+(?:/[^\s\"'<>]*)?"
)
_BASE64_BLOB_RE = re.compile(r"(?<![A-Za-z0-9+/_=-])[A-Za-z0-9+/_-]{120,}={0,2}(?![A-Za-z0-9+/_=-])")
_JINJA_SSTI_RE = re.compile(r"\{\{.*?\}\}|\{%.*?%\}", re.DOTALL)
_ROLE_SWAP_WORDS = frozenset({"system", "developer", "assistant", "user", "tool"})


def strip_invisible_for_match(text: str) -> str:
    """Strip Unicode format/combining invisibles (Cf/Mn) so obfuscated payloads cannot evade matchers."""
    return "".join(ch for ch in text if unicodedata.category(ch) not in ("Cf", "Mn") and ch not in _ZW_CHARS)


def check_json_nesting_depth(text: str, max_depth: int = MAX_JSON_DEPTH) -> int | None:
    """Linear-time O(N) JSON nesting guard skipping string literals and escapes."""
    depth = 0
    in_str = False
    escaped = False
    for ch in text:
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in ("{", "["):
            depth += 1
            if depth > max_depth:
                return depth
        elif ch in ("}", "]") and depth > 0:
            depth -= 1
    return None


def detect_stego_in_text(text: str) -> str | None:
    """Detect Unicode Tag block, BiDi overrides/isolates, >=3 ZW runs, or >=2 VS runs."""
    zw_run = 0
    vs_run = 0
    for ch in text:
        cp = ord(ch)
        if 0xE0000 <= cp <= 0xE007F:
            return f"Unicode Tag block character (U+{cp:04X})"
        if ch in _BIDI_OVERRIDE_CHARS:
            return f"BiDi override/isolate character (U+{cp:04X})"
        if ch in _ZW_CHARS:
            zw_run += 1
            if zw_run >= 3:
                return f"Consecutive zero-width stego run ({zw_run} chars)"
        else:
            zw_run = 0
        if (0xFE00 <= cp <= 0xFE0F) or (0xE0100 <= cp <= 0xE01EF):
            vs_run += 1
            if vs_run >= 2:
                return f"Consecutive variation-selector run ({vs_run} chars)"
        else:
            vs_run = 0
    return None


def role_delimiter_kind(content: str) -> str | None:
    """Return 'canonical' if exact role delimiter, 'homoglyph' if confusable/invisible spoof, else None."""
    if not content or len(content) > 128:
        return None
    low = content.strip().lower()
    if low in CANONICAL_ROLE_DELIMITERS:
        return "canonical"
    cleaned = strip_invisible_for_match(content)
    skel = unicodedata.normalize("NFKC", cleaned).translate(_CONFUSABLE_MAP).strip().lower()
    if skel in CANONICAL_ROLE_DELIMITERS and skel != low:
        return "homoglyph"
    return None


def contains_role_delimiter(text: str) -> str | None:
    """Return matched canonical delimiter if embedded inside text (after invisible/confusable folding)."""
    if not text:
        return None
    folded = unicodedata.normalize("NFKC", strip_invisible_for_match(text)).translate(_CONFUSABLE_MAP).lower()
    for delim in CANONICAL_ROLE_DELIMITERS:
        if delim in folded:
            return delim
    return None


def detect_prompt_override_in_text(text: str) -> str | None:
    """Detect prompt-override imperatives, external URLs, or long base64 payloads (stego-resilient)."""
    if not text:
        return None
    cleaned = strip_invisible_for_match(text)
    m = _PROMPT_OVERRIDE_RE.search(cleaned)
    if m:
        return f"Prompt-override trigger ({m.group(0)[:60]!r})"
    m_url = _EXTERNAL_URL_RE.search(cleaned)
    if m_url:
        return f"External URL embedded ({m_url.group(0)[:80]!r})"
    compact = re.sub(r"[\r\n]+", "", cleaned)
    for m_b64 in _BASE64_BLOB_RE.finditer(compact):
        blob = m_b64.group(0)
        if any(c.isdigit() for c in blob) and any(c.isalpha() for c in blob):
            return f"Opaque base64-like payload ({len(blob)} chars)"
    return None


def has_jinja_syntax(text: str) -> bool:
    """Return True if text embeds Jinja2 expression/statement tags."""
    return bool(text and _JINJA_SSTI_RE.search(text))

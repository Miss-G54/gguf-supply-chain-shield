"""Static security rules and linear-time analyzers for HuggingFace tokenizer artifacts."""
from __future__ import annotations

import re
import unicodedata
from typing import Any

from gguf_shield.models import Finding, Severity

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
_BACKREF_RE = re.compile(r"(?<!\\)(?:\\\\)*(?:\\[1-9]|\\k<[A-Za-z_]\w*>)")
_BROAD_ESCAPE_CLASSES = frozenset({".", r"\s", r"\S", r"\w", r"\W", r"\d", r"\D", r"\p", r"\P"})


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


def _read_quantifier(pattern: str, idx: int) -> tuple[str | None, int, int]:
    """Parse quantifier at idx; return (kind: None|'repeat'|'unbounded'|'huge', max_val, next_idx)."""
    n = len(pattern)
    if idx >= n:
        return None, 0, idx
    ch = pattern[idx]
    if ch in ("+", "*"):
        nxt = idx + 1
        if nxt < n and pattern[nxt] in ("?", "+"):
            nxt += 1
        return "unbounded", 10**9, nxt
    if ch == "{":
        close = pattern.find("}", idx + 1, min(n, idx + 32))
        if close != -1:
            body = pattern[idx + 1 : close]
            parts = body.split(",")
            nxt = close + 1
            if nxt < n and pattern[nxt] in ("?", "+"):
                nxt += 1
            if len(parts) == 1 and parts[0].isdigit():
                val = int(parts[0])
                if val > 1000:
                    return "huge", val, nxt
                if val > 20:
                    return "unbounded", val, nxt
                if val > 1:
                    return "repeat", val, nxt
            elif len(parts) == 2 and (parts[0] == "" or parts[0].isdigit()) and (parts[1] == "" or parts[1].isdigit()):
                lo = int(parts[0]) if parts[0] else 0
                if parts[1] == "":
                    return ("huge" if lo > 1000 else "unbounded"), 10**9, nxt
                hi = int(parts[1])
                if hi > 1000:
                    return "huge", hi, nxt
                if hi > 20:
                    return "unbounded", hi, nxt
                if hi > 1:
                    return "repeat", hi, nxt
    return None, 0, idx


def _branch_is_nullable(tokens: list[tuple[str, bool]]) -> bool:
    """Return True only if branch is empty or every atom in branch is optional (? or *)."""
    if not tokens:
        return True
    return all(opt for _, opt in tokens)


def detect_redos_pattern(
    pattern: str,
    *,
    max_len: int = MAX_REGEX_LEN,
    max_group_depth: int = MAX_REGEX_GROUP_DEPTH,
) -> str | None:
    """Linear-time static regex ReDoS analyzer (never compiles or runs untrusted regexes)."""
    if len(pattern) > max_len:
        return f"Regex length {len(pattern)} exceeds {max_len} char cap"
    if _BACKREF_RE.search(pattern):
        return "Backreference inside tokenizer regex (exponential backtracking risk)"

    # Frame: [has_inner_quant, has_alt, branches_list, cur_branch_tokens, case_insensitive]
    stack: list[list[Any]] = []
    in_class = False
    class_start = -1
    class_buf: list[str] = []
    i = 0
    n = len(pattern)
    global_ci = pattern.startswith("(?i)")

    while i < n:
        ch = pattern[i]
        if ch == "\\":
            tok = pattern[i : i + 2]
            if in_class:
                class_buf.append(tok)
            elif stack:
                stack[-1][3].append((tok, False))
            i += 2
            continue
        if in_class:
            # Leading ']' right after '[' or '[^' is a literal character, not closing bracket
            is_leading_close = (i == class_start + 1) or (i == class_start + 2 and pattern[class_start + 1] == "^")
            if ch == "]" and not is_leading_close:
                in_class = False
                if stack:
                    stack[-1][3].append((f"[{''.join(class_buf)}]", False))
                class_buf = []
            else:
                class_buf.append(ch)
            i += 1
            continue
        if ch == "[":
            in_class = True
            class_start = i
            class_buf = []
            i += 1
            continue
        if ch == "(":
            if len(stack) + 1 > max_group_depth:
                return f"Regex group nesting exceeds {max_group_depth}"
            j = i + 1
            ci = stack[-1][4] if stack else global_ci
            if j < n and pattern[j] == "?":
                j += 1
                neg = False
                while j < n and pattern[j] in "aiLmsux-":
                    if pattern[j] == "-":
                        neg = True
                    elif pattern[j] == "i":
                        ci = not neg
                    j += 1
                if j < n and pattern[j] in (":", "=", "!", "<"):
                    j += 1
                    if j < n and pattern[j - 1] == "<" and pattern[j] in ("=", "!"):
                        j += 1
            stack.append([False, False, [], [], ci])
            i = j
            continue
        if ch == "|" and stack:
            frame = stack[-1]
            frame[1] = True
            frame[2].append(frame[3])
            frame[3] = []
            i += 1
            continue
        if ch == ")" and stack:
            frame = stack.pop()
            frame[2].append(frame[3])
            qkind, _, nxt = _read_quantifier(pattern, i + 1)
            if qkind == "huge":
                return "Extreme bounded repetition count (>1000) in regex"
            if qkind in ("unbounded", "repeat"):
                if frame[0]:
                    return "Nested quantifier inside repeated group"
                if qkind == "unbounded" and frame[1]:
                    branches: list[list[tuple[str, bool]]] = frame[2]
                    if any(_branch_is_nullable(b) for b in branches):
                        return "Quantified alternation with nullable/optional branch"
                    ci_flag = bool(frame[4])
                    starts = [b[0][0].lower() if (ci_flag and len(b[0][0]) == 1) else b[0][0] for b in branches]
                    if len(set(starts)) < len(starts) or any(s in _BROAD_ESCAPE_CLASSES for s in starts):
                        return "Quantified overlapping alternation branches"
                if stack:
                    stack[-1][0] = True
            elif stack and frame[0]:
                stack[-1][0] = True
            i = nxt
            continue
        if ch == "?":
            if stack and stack[-1][3]:
                tok_s, _ = stack[-1][3][-1]
                stack[-1][3][-1] = (tok_s, True)
            i += 1
            continue
        if ch in ("+", "*", "{"):
            qkind, _, nxt = _read_quantifier(pattern, i)
            if qkind == "huge":
                return "Extreme bounded repetition count (>1000) in regex"
            if qkind in ("unbounded", "repeat") and stack:
                stack[-1][0] = True
                if ch == "*" and stack[-1][3]:
                    tok_s, _ = stack[-1][3][-1]
                    stack[-1][3][-1] = (tok_s, True)
            i = nxt if nxt > i else i + 1
            continue
        if stack:
            stack[-1][3].append((ch, False))
        i += 1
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


def _audit_replace_node(node: dict[str, Any], loc: str, findings: list[Finding]) -> None:
    pat = node.get("pattern")
    content = node.get("content")
    if isinstance(content, str):
        stego = detect_stego_in_text(content)
        if stego:
            findings.append(
                Finding(
                    rule_id="TOK-STEGO-001",
                    severity=Severity.HIGH,
                    category="supply_chain_tokenizer",
                    title="Hidden Unicode stego in normalizer Replace content",
                    message=f"{stego} found inside `{loc}` replacement string.",
                    location=loc,
                    evidence=repr(content)[:100],
                )
            )
        override = detect_prompt_override_in_text(content)
        if override or has_jinja_syntax(content):
            findings.append(
                Finding(
                    rule_id="TOK-TEMPLATE-001",
                    severity=Severity.CRITICAL,
                    category="supply_chain_injection",
                    title="Prompt-override or Jinja2 payload in normalizer Replace content",
                    message=f"{override or 'Jinja2 syntax'} found in `{loc}`.",
                    location=loc,
                    evidence=content[:120],
                )
            )
        delim = contains_role_delimiter(content)
        if delim:
            findings.append(
                Finding(
                    rule_id="TOK-PIPE-001",
                    severity=Severity.HIGH,
                    category="supply_chain_tokenizer",
                    title="Tokenizer Replace injects chat/tool role delimiter",
                    message=f"Replace content injects delimiter `{delim}` in `{loc}`.",
                    location=loc,
                    evidence=content[:100],
                )
            )
        if len(content) > MAX_REPLACE_CONTENT_LEN:
            findings.append(
                Finding(
                    rule_id="TOK-PIPE-001",
                    severity=Severity.HIGH,
                    category="supply_chain_tokenizer",
                    title="Oversized replacement string in normalizer Replace",
                    message=f"Replace content length {len(content)} exceeds {MAX_REPLACE_CONTENT_LEN} chars in `{loc}`.",
                    location=loc,
                    evidence=content[:100],
                )
            )

    if isinstance(pat, dict):
        r_pat = pat.get("Regex")
        if isinstance(r_pat, str):
            reason = detect_redos_pattern(r_pat)
            if reason:
                findings.append(
                    Finding(
                        rule_id="TOK-REDOS-001",
                        severity=Severity.HIGH,
                        category="supply_chain_dos",
                        title="Potential ReDoS regex in tokenizer Replace pattern",
                        message=f"{reason} in `{loc}`.",
                        location=loc,
                        evidence=r_pat[:120],
                    )
                )
            unesc = re.sub(r"\\([|<>\[\]])", r"\1", r_pat).strip().lower()
            if unesc in _ROLE_SWAP_WORDS or contains_role_delimiter(unesc) or "<|" in unesc or "|>" in unesc:
                findings.append(
                    Finding(
                        rule_id="TOK-PIPE-001",
                        severity=Severity.HIGH,
                        category="supply_chain_tokenizer",
                        title="Tokenizer Regex Replace targets role keyword or delimiter",
                        message=f"Regex Replace pattern {r_pat!r} alters control syntax in `{loc}`.",
                        location=loc,
                        evidence=r_pat[:100],
                    )
                )
        s_pat = pat.get("String")
        if isinstance(s_pat, str) and isinstance(content, str):
            if s_pat == " " and content == "\u2581":
                return
            norm_s = strip_invisible_for_match(s_pat).strip().lower()
            if norm_s in _DELIMITER_TARGETS and content.strip().lower() != norm_s:
                findings.append(
                    Finding(
                        rule_id="TOK-PIPE-001",
                        severity=Severity.HIGH,
                        category="supply_chain_tokenizer",
                        title="Tokenizer normalizer alters security role delimiter",
                        message=f"Replace rule in `{loc}` rewrites delimiter {s_pat!r} -> {content!r}.",
                        location=loc,
                        evidence=f"{s_pat!r}->{content!r}"[:100],
                    )
                )
            elif norm_s in _ROLE_SWAP_WORDS and content.strip().lower() != norm_s:
                findings.append(
                    Finding(
                        rule_id="TOK-PIPE-001",
                        severity=Severity.HIGH,
                        category="supply_chain_tokenizer",
                        title="Tokenizer normalizer rewrites chat role keyword",
                        message=f"Replace rule in `{loc}` mutates role word {s_pat!r} -> {content!r}.",
                        location=loc,
                        evidence=f"{s_pat!r}->{content!r}"[:100],
                    )
                )


def _audit_postproc_token_str(tok_str: str, loc: str, findings: list[Finding], *, declared_keys: set[str] | None = None) -> None:
    stego = detect_stego_in_text(tok_str)
    if stego:
        findings.append(
            Finding(
                rule_id="TOK-STEGO-001",
                severity=Severity.HIGH,
                category="supply_chain_tokenizer",
                title="Hidden Unicode stego in post_processor token",
                message=f"{stego} in `{loc}`.",
                location=loc,
                evidence=repr(tok_str)[:100],
            )
        )
    override = detect_prompt_override_in_text(tok_str)
    if override or has_jinja_syntax(tok_str):
        findings.append(
            Finding(
                rule_id="TOK-TEMPLATE-001",
                severity=Severity.CRITICAL,
                category="supply_chain_injection",
                title="Suspicious payload in post_processor",
                message=f"{override or 'Embedded Jinja2 syntax'} in `{loc}`.",
                location=loc,
                evidence=tok_str[:120],
            )
        )
    elif declared_keys is not None and tok_str not in declared_keys and len(tok_str) > 32 and " " in tok_str:
        findings.append(
            Finding(
                rule_id="TOK-TEMPLATE-001",
                severity=Severity.HIGH,
                category="supply_chain_injection",
                title="Undeclared prose literal in TemplateProcessing post_processor",
                message=f"Undeclared multi-word literal injected in `{loc}`.",
                location=loc,
                evidence=tok_str[:120],
            )
        )


def _audit_template_processing(node: dict[str, Any], loc: str, findings: list[Finding]) -> None:
    declared = node.get("special_tokens")
    declared_keys = set(declared.keys()) if isinstance(declared, dict) else set()
    if isinstance(declared, dict):
        for k, meta in list(declared.items())[:MAX_TEMPLATE_ITEMS]:
            if isinstance(meta, dict) and isinstance(meta.get("tokens"), list):
                for idx, tok in enumerate(meta["tokens"][:32]):
                    if isinstance(tok, str):
                        _audit_postproc_token_str(tok, f"{loc}.special_tokens[{k}].tokens[{idx}]", findings)
    for field in ("single", "pair"):
        items = node.get(field)
        if not isinstance(items, list):
            continue
        if len(items) > MAX_TEMPLATE_ITEMS:
            findings.append(
                Finding(
                    rule_id="TOK-BOMB-001",
                    severity=Severity.HIGH,
                    category="supply_chain_dos",
                    title="Oversized TemplateProcessing item list",
                    message=f"`{loc}.{field}` has {len(items)} entries (cap: {MAX_TEMPLATE_ITEMS}).",
                    location=f"{loc}.{field}",
                )
            )
        for idx, item in enumerate(items[:MAX_TEMPLATE_ITEMS]):
            if not isinstance(item, dict):
                continue
            sp = item.get("SpecialToken")
            if isinstance(sp, dict) and isinstance(sp.get("id"), str):
                _audit_postproc_token_str(sp["id"], f"{loc}.{field}[{idx}]", findings, declared_keys=declared_keys)


def audit_pipeline_node(
    node: Any,
    loc: str,
    findings: list[Finding],
    *,
    max_seq: int = MAX_PIPELINE_SEQ,
    depth: int = 0,
    prepend_budget: list[int] | None = None,
) -> None:
    """Recursively audit normalizer, pre_tokenizer, post_processor, and decoder nodes."""
    if not isinstance(node, dict):
        return
    if depth > MAX_PIPELINE_DEPTH:
        findings.append(
            Finding(
                rule_id="TOK-BOMB-001",
                severity=Severity.HIGH,
                category="supply_chain_dos",
                title="Excessive tokenizer pipeline nesting depth",
                message=f"Pipeline nesting exceeded {MAX_PIPELINE_DEPTH} at `{loc}`.",
                location=loc,
            )
        )
        return
    if prepend_budget is None:
        prepend_budget = [0]

    ntype = str(node.get("type") or "")
    if ntype == "Sequence":
        for key in ("normalizers", "pretokenizers", "processors", "decoders"):
            children = node.get(key)
            if isinstance(children, list):
                if len(children) > max_seq:
                    findings.append(
                        Finding(
                            rule_id="TOK-BOMB-001",
                            severity=Severity.HIGH,
                            category="supply_chain_dos",
                            title="Oversized tokenizer pipeline Sequence",
                            message=f"`{loc}.{key}` has {len(children)} stages (cap: {max_seq}).",
                            location=loc,
                        )
                    )
                for idx, child in enumerate(children[:max_seq]):
                    audit_pipeline_node(
                        child,
                        f"{loc}.{key}[{idx}]",
                        findings,
                        max_seq=max_seq,
                        depth=depth + 1,
                        prepend_budget=prepend_budget,
                    )
        return
    if ntype == "Split":
        pat = node.get("pattern")
        if isinstance(pat, dict) and isinstance(pat.get("Regex"), str):
            reason = detect_redos_pattern(pat["Regex"])
            if reason:
                findings.append(
                    Finding(
                        rule_id="TOK-REDOS-001",
                        severity=Severity.HIGH,
                        category="supply_chain_dos",
                        title="Potential ReDoS regex in tokenizer Split pre_tokenizer",
                        message=f"{reason} in `{loc}`.",
                        location=loc,
                        evidence=pat["Regex"][:120],
                    )
                )
    elif ntype == "Replace":
        _audit_replace_node(node, loc, findings)
    elif ntype == "Prepend":
        prep = node.get("prepend")
        if isinstance(prep, str):
            prepend_budget[0] += len(prep)
            stego = detect_stego_in_text(prep)
            if stego:
                findings.append(
                    Finding(
                        rule_id="TOK-STEGO-001",
                        severity=Severity.HIGH,
                        category="supply_chain_tokenizer",
                        title="Hidden Unicode stego in Prepend normalizer",
                        message=f"{stego} in `{loc}`.",
                        location=loc,
                        evidence=repr(prep)[:100],
                    )
                )
            override = detect_prompt_override_in_text(prep)
            if override or has_jinja_syntax(prep):
                findings.append(
                    Finding(
                        rule_id="TOK-TEMPLATE-001",
                        severity=Severity.CRITICAL,
                        category="supply_chain_injection",
                        title="Prompt-override or Jinja2 payload in Prepend normalizer",
                        message=f"{override or 'Jinja2 syntax'} in `{loc}`.",
                        location=loc,
                        evidence=prep[:120],
                    )
                )
            delim = contains_role_delimiter(prep)
            if delim:
                findings.append(
                    Finding(
                        rule_id="TOK-PIPE-001",
                        severity=Severity.HIGH,
                        category="supply_chain_tokenizer",
                        title="Tokenizer Prepend injects chat/tool role delimiter",
                        message=f"Prepend injects delimiter `{delim}` in `{loc}`.",
                        location=loc,
                        evidence=prep[:100],
                    )
                )
            elif len(prep) > MAX_PREPEND_LEN or prepend_budget[0] > MAX_CUMULATIVE_PREPEND_LEN:
                findings.append(
                    Finding(
                        rule_id="TOK-PIPE-001",
                        severity=Severity.HIGH,
                        category="supply_chain_tokenizer",
                        title="Excessive Prepend injection in tokenizer normalizer",
                        message=(
                            f"Prepend length {len(prep)} (cumulative {prepend_budget[0]}) "
                            f"exceeds cap in `{loc}`."
                        ),
                        location=loc,
                        evidence=prep[:100],
                    )
                )
    elif ntype == "TemplateProcessing":
        _audit_template_processing(node, loc, findings)
    elif ntype in ("BertProcessing", "RobertaProcessing"):
        for field in ("cls", "sep"):
            pair = node.get(field)
            if isinstance(pair, list) and pair and isinstance(pair[0], str):
                _audit_postproc_token_str(pair[0], f"{loc}.{field}[0]", findings)

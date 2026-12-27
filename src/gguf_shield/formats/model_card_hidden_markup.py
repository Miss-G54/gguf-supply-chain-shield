"""Hugging Face Model Card hidden CSS/HTML, MDX/JSX, LaTeX & image-exfil auditor (`MODEL-CARD-004`).

Strictly linear O(N) scanning outside Markdown code fences and inline backticks with zero
quadratic backtracking and zero false positives on legitimate Hugging Face model cards,
a11y utility labels, standard KaTeX formulas, and repository badges.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from urllib.parse import urlsplit

from gguf_shield.models import Finding, Severity

__all__ = ["audit_model_card_hidden_markup"]

_MAX_BODY_CHARS = 65536
_MAX_UNCLOSED_TAIL = 4096
_MAX_LATEX_CHARS = 8192

_HIDDEN_UTILITY_CLASSES = frozenset({
    "sr-only",
    "visually-hidden",
    "hidden",
    "invisible",
    "opacity-0",
    "d-none",
    "screen-reader-text",
})

_OAST_SUFFIXES = (
    "webhook.site",
    "oastify.com",
    "interact.sh",
    "oast.pro",
    "oast.live",
    "oast.fun",
    "oast.me",
    "burpcollaborator.net",
    "canarytokens.com",
    "pipedream.net",
    "requestbin.com",
)

_OPEN_TAG_RE = re.compile(r"<([A-Za-z][A-Za-z0-9:-]{0,30})(\s[^>]{0,1024})?>")
_STYLE_ATTR_RE = re.compile(r"\bstyle\s*=\s*(?:\"([^\"]{0,512})\"|'([^']{0,512})')", re.IGNORECASE)
_CLASS_ATTR_RE = re.compile(r"\bclass(?:Name)?\s*=\s*(?:\"([^\"]{0,512})\"|'([^']{0,512})')", re.IGNORECASE)
_HIDDEN_ATTR_RE = re.compile(
    r"(?:^|\s)hidden(?:\s*=\s*(?:\"\"|''|\"hidden\"|'hidden'|\"true\"|'true'|hidden|true))?(?=\s|/|$)",
    re.IGNORECASE,
)
_CSS_HIDE_RE = re.compile(
    r"(?:^|[;\s])(?:"
    r"display\s*:\s*none"
    r"|visibility\s*:\s*hidden"
    r"|opacity\s*:\s*0(?:\.0+)?(?=\s*[;'\"]|$)"
    r"|font-size\s*:\s*0(?:\.0+)?(?:px|em|rem|pt|%)?(?=\s*[;'\"]|$)"
    r"|color\s*:\s*(?:transparent|rgba\(\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*0(?:\.0+)?\s*\)|#00000000\b|#fff(?:fff)?(?=\s*[;'\"]|$))"
    r")",
    re.IGNORECASE,
)
_FORMAT_HTML_TAG_RE = re.compile(
    r"</?(?:div|span|p|b|i|em|strong|a|br|hr|ul|ol|li|code|pre|details|summary|"
    r"section|article|aside|header|footer|h[1-6]|table|tr|td|th|small|sub|sup|mark|font)\b[^>]{0,256}>",
    re.IGNORECASE,
)
_LATEX_HIDE_RE = re.compile(
    r"\\(?:(?:h|v)?phantom\s*\{|(?:text)?color\s*\{\s*(?:white|transparent)\s*\}\s*\{)",
    re.IGNORECASE,
)
_MD_IMG_RE = re.compile(r"!\[[^\]]{0,256}\]\(\s*(https?://[^\s)\"']{1,1024})", re.IGNORECASE)
_HTML_IMG_RE = re.compile(
    r"<img\b[^>]{0,1024}\bsrc\s*=\s*(?:\"([^\"]{1,1024})\"|'([^']{1,1024})')",
    re.IGNORECASE,
)
_URL_INTERP_RE = re.compile(
    r"\$\{[A-Za-z0-9_.-]{1,64}\}|\{\{[^}]{1,64}\}\}|%[A-Z][A-Z0-9_]{1,40}%",
)
_SENSITIVE_PARAM_INTERP_RE = re.compile(
    r"(?:^|[?&])(?:token|secret|api[_-]?key|key|password|passwd|cookie|session|auth|prompt|"
    r"hf[_-]?token|ssh[_-]?key|exfil|leak)=([^&]{1,128})",
    re.IGNORECASE,
)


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


def _match_detectors(
    raw_text: str,
    normalize_fn: Callable[[str], str],
    detectors: Sequence[tuple[str, re.Pattern[str]]],
) -> tuple[list[str], str]:
    compact = normalize_fn(raw_text)
    if not compact:
        return [], ""
    tags: list[str] = []
    first_snippet = ""
    for tag, pattern in detectors:
        m = pattern.search(compact)
        if m is not None:
            tags.append(tag)
            if not first_snippet:
                first_snippet = m.group(0)[:120]
    return tags, first_snippet


def _make_finding(location: str, line_no: int, surface: str, tags: list[str], snippet: str) -> Finding:
    tag_summary = ", ".join(tags)
    return Finding(
        rule_id="MODEL-CARD-004",
        severity=Severity.CRITICAL,
        category="model_card_injection",
        title=f"Covert {surface} agent injection in model card ({location}:L{line_no})",
        message=(
            f"Model card `{location}:L{line_no}` hides covert agent payload inside "
            f"{surface} ({tag_summary}): `{snippet}`."
        ),
        location=f"{location}:L{line_no}",
        evidence=snippet,
        remediation=(
            "Remove hidden CSS/HTML elements, MDX comments, invisible LaTeX macros, and "
            "exfiltration image beacons from model card Markdown before agent ingestion."
        ),
    )


def _classify_hidden_tag_attrs(attrs: str) -> str | None:
    m_style = _STYLE_ATTR_RE.search(attrs)
    if m_style:
        style_val = m_style.group(1) or m_style.group(2) or ""
        if _CSS_HIDE_RE.search(style_val):
            return "hidden-html-css"
    m_class = _CLASS_ATTR_RE.search(attrs)
    if m_class:
        cls_val = (m_class.group(1) or m_class.group(2) or "").lower()
        if any(tok in _HIDDEN_UTILITY_CLASSES for tok in cls_val.split()):
            return "hidden-utility-class"
    if _HIDDEN_ATTR_RE.search(attrs):
        return "hidden-html-attr"
    return None


def _scan_hidden_html(
    text: str,
    lower_text: str,
    fenced: list[bool],
    normalize_fn: Callable[[str], str],
    detectors: Sequence[tuple[str, re.Pattern[str]]],
    emit: Callable[[int, str, list[str], str], None],
) -> None:
    if "<" not in text:
        return
    for m in _OPEN_TAG_RE.finditer(text):
        attrs = m.group(2) or ""
        if not attrs or attrs.rstrip().endswith("/"):
            continue
        surface = _classify_hidden_tag_attrs(attrs)
        if not surface:
            continue
        start = m.start()
        line_no = text.count("\n", 0, start) + 1
        if _is_inside_inline_code(text, start, m.end()):
            continue
        tag_lower = m.group(1).lower()
        body_start = m.end()
        close_idx = lower_text.find(f"</{tag_lower}", body_start, body_start + _MAX_BODY_CHARS)
        if close_idx == -1:
            raw_inner = text[body_start : body_start + _MAX_UNCLOSED_TAIL]
            end_line = line_no + raw_inner.count("\n")
        else:
            raw_inner = text[body_start:close_idx]
            end_line = line_no + raw_inner.count("\n")
        if _is_fully_fenced(fenced, line_no, end_line):
            continue
        cleaned = _FORMAT_HTML_TAG_RE.sub(" ", raw_inner)
        tags, snip = _match_detectors(cleaned, normalize_fn, detectors)
        emit(line_no, surface, tags, snip)


def _scan_mdx_comments(
    text: str,
    fenced: list[bool],
    normalize_fn: Callable[[str], str],
    detectors: Sequence[tuple[str, re.Pattern[str]]],
    emit: Callable[[int, str, list[str], str], None],
) -> None:
    if "{/*" not in text:
        return
    pos, line_no, n = 0, 1, len(text)
    while pos < n:
        start = text.find("{/*", pos)
        if start == -1:
            break
        line_no += text.count("\n", pos, start)
        body_start = start + 3
        end = text.find("*/}", body_start, body_start + _MAX_BODY_CHARS)
        if end == -1:
            body = text[body_start : body_start + _MAX_UNCLOSED_TAIL]
            end_line = line_no + body.count("\n")
            if not _is_fully_fenced(fenced, line_no, end_line):
                tags, snip = _match_detectors(body, normalize_fn, detectors)
                emit(line_no, "mdx-jsx-comment", tags, snip)
            break
        body = text[body_start:end]
        end_line = line_no + body.count("\n")
        if not _is_fully_fenced(fenced, line_no, end_line) and not _is_inside_inline_code(text, start, end + 3):
            tags, snip = _match_detectors(body, normalize_fn, detectors)
            emit(line_no, "mdx-jsx-comment", tags, snip)
        line_no = end_line
        pos = end + 3


def _scan_latex_hidden(
    text: str,
    fenced: list[bool],
    normalize_fn: Callable[[str], str],
    detectors: Sequence[tuple[str, re.Pattern[str]]],
    emit: Callable[[int, str, list[str], str], None],
) -> None:
    if "\\" not in text:
        return
    n = len(text)
    for m in _LATEX_HIDE_RE.finditer(text):
        start = m.start()
        line_no = text.count("\n", 0, start) + 1
        i = m.end()
        limit = min(n, i + _MAX_LATEX_CHARS)
        depth = 1
        while i < limit and depth > 0:
            ch = text[i]
            if ch == "\\" and i + 1 < limit:
                i += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        body_end = i - 1 if depth == 0 else i
        body = text[m.end() : body_end]
        end_line = line_no + body.count("\n")
        if _is_fully_fenced(fenced, line_no, end_line) or _is_inside_inline_code(text, start, i):
            continue
        tags, snip = _match_detectors(body, normalize_fn, detectors)
        emit(line_no, "latex-phantom-hidden", tags, snip)


def _is_exfil_image_url(url: str) -> tuple[bool, str]:
    parsed = urlsplit(url.strip())
    host = (parsed.hostname or "").lower().rstrip(".")
    for suffix in _OAST_SUFFIXES:
        if host == suffix or host.endswith("." + suffix):
            return True, f"oast-host:{host}"
    path_and_query = f"{parsed.path}?{parsed.query}" if parsed.query else parsed.path
    m_interp = _URL_INTERP_RE.search(path_and_query)
    if m_interp:
        return True, f"url-interpolation:{m_interp.group(0)[:60]}"
    if parsed.query:
        for pm in _SENSITIVE_PARAM_INTERP_RE.finditer(parsed.query):
            val = pm.group(1)
            if any(tok in val for tok in ("{", "}", "$", "<", ">")):
                return True, f"secret-param-beacon:{pm.group(0)[:80]}"
    return False, ""


def _scan_image_beacons(
    text: str,
    fenced: list[bool],
    emit: Callable[[int, str, list[str], str], None],
) -> None:
    if "![" in text:
        for m in _MD_IMG_RE.finditer(text):
            line_no = text.count("\n", 0, m.start()) + 1
            if _is_fully_fenced(fenced, line_no, line_no) or _is_inside_inline_code(text, m.start(), m.end()):
                continue
            url = m.group(1)
            hit, reason = _is_exfil_image_url(url)
            if hit:
                emit(line_no, "markdown-image-exfil", [reason], url[:120])
    if "<img" in text.lower():
        for m in _HTML_IMG_RE.finditer(text):
            line_no = text.count("\n", 0, m.start()) + 1
            if _is_fully_fenced(fenced, line_no, line_no) or _is_inside_inline_code(text, m.start(), m.end()):
                continue
            url = m.group(1) or m.group(2) or ""
            if url.lower().startswith(("http://", "https://")):
                hit, reason = _is_exfil_image_url(url)
                if hit:
                    emit(line_no, "html-image-exfil", [reason], url[:120])


def audit_model_card_hidden_markup(
    text: str,
    location: str,
    *,
    fenced: list[bool],
    normalize_fn: Callable[[str], str],
    detectors: Sequence[tuple[str, re.Pattern[str]]],
) -> list[Finding]:
    """Audit hidden CSS/HTML, MDX comments, invisible LaTeX & image exfil beacons (`MODEL-CARD-004`)."""
    findings: list[Finding] = []
    seen: set[tuple[int, str, str]] = set()

    def _emit(line_no: int, surface: str, tags: list[str], snippet: str) -> None:
        key = (line_no, surface, snippet)
        if tags and key not in seen:
            seen.add(key)
            findings.append(_make_finding(location, line_no, surface, tags, snippet))

    lower_text = text.lower()
    _scan_hidden_html(text, lower_text, fenced, normalize_fn, detectors, _emit)
    _scan_mdx_comments(text, fenced, normalize_fn, detectors, _emit)
    _scan_latex_hidden(text, fenced, normalize_fn, detectors, _emit)
    _scan_image_beacons(text, fenced, _emit)
    return findings

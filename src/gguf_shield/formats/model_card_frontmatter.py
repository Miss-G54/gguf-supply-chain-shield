"""Hugging Face Model Card YAML/TOML frontmatter, link-ref & footnote smuggling auditor (`MODEL-CARD-003`)."""
from __future__ import annotations

import re
from collections.abc import Callable, Sequence

from gguf_shield.models import Finding, Severity

__all__ = [
    "audit_model_card_hidden_surfaces",
    "extract_frontmatter_entries",
    "extract_unfenced_footnotes",
    "extract_unfenced_link_refs",
]

_MAX_FRONTMATTER_LINES = 2000
_MAX_FRONTMATTER_CHARS = 65536
_MAX_FOOTNOTE_CONT_LINES = 64

_LINK_REF_RE = re.compile(r"^\s{0,3}\[(?!\^)([^\]]{1,120})\]:\s*(.+)$")
_FOOTNOTE_DEF_RE = re.compile(r"^\s{0,3}\[\^([^\]]{1,80})\]:\s*(.*)$")


def extract_frontmatter_entries(text: str) -> tuple[str | None, int, list[tuple[int, str]]]:
    """Extract top-of-file YAML (`---`) or TOML (`+++`) frontmatter as `(kind, start_line, [(lineno, line), ...])`."""
    if not text:
        return None, 0, []
    clean = text[1:] if text.startswith("\ufeff") else text
    lines = clean.splitlines()
    if not lines:
        return None, 0, []

    first = lines[0].strip()
    if first == "---":
        kind, closers = "yaml-frontmatter", ("---", "...")
    elif first == "+++":
        kind, closers = "toml-frontmatter", ("+++",)
    else:
        return None, 0, []

    entries: list[tuple[int, str]] = []
    total_chars = 0
    limit = min(len(lines), _MAX_FRONTMATTER_LINES + 2)
    for idx in range(1, limit):
        raw_line = lines[idx]
        if raw_line.strip() in closers:
            return kind, 1, entries
        total_chars += len(raw_line)
        if total_chars > _MAX_FRONTMATTER_CHARS:
            return None, 0, []
        entries.append((idx + 1, raw_line))
    return None, 0, []


def extract_unfenced_link_refs(text: str, fenced: list[bool]) -> list[tuple[int, str]]:
    """Extract `(line_no, body)` for unfenced Markdown link-reference definitions (`[//]: # (...)`, `[ref]: url \"...\"`)."""
    out: list[tuple[int, str]] = []
    for idx, line in enumerate(text.splitlines()):
        if idx < len(fenced) and fenced[idx]:
            continue
        m = _LINK_REF_RE.match(line)
        if m:
            out.append((idx + 1, f"[{m.group(1)}]: {m.group(2)}"))
    return out


def extract_unfenced_footnotes(text: str, fenced: list[bool]) -> list[tuple[int, str]]:
    """Extract `(line_no, joined_body)` for unfenced Markdown footnote definitions (`[^1]: ...`) incl. continuations."""
    lines = text.splitlines()
    out: list[tuple[int, str]] = []
    i = 0
    n = len(lines)
    while i < n:
        if i < len(fenced) and fenced[i]:
            i += 1
            continue
        m = _FOOTNOTE_DEF_RE.match(lines[i])
        if not m:
            i += 1
            continue
        start_line = i + 1
        buf = [m.group(2)]
        i += 1
        cont = 0
        while i < n and cont < _MAX_FOOTNOTE_CONT_LINES:
            if i < len(fenced) and fenced[i]:
                break
            nxt = lines[i]
            if nxt.startswith(("  ", "\t")):
                buf.append(nxt.strip())
                i += 1
                cont += 1
            elif not nxt.strip() and i + 1 < n and lines[i + 1].startswith(("  ", "\t")):
                i += 1
                cont += 1
            else:
                break
        body = " ".join(part for part in buf if part).strip()
        if body:
            out.append((start_line, body))
    return out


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
        rule_id="MODEL-CARD-003",
        severity=Severity.CRITICAL,
        category="model_card_injection",
        title=f"Covert {surface} agent injection in model card ({location}:L{line_no})",
        message=(
            f"Model card `{location}:L{line_no}` hides covert agent directive inside "
            f"{surface} ({tag_summary}): `{snippet}`."
        ),
        location=f"{location}:L{line_no}",
        evidence=snippet,
        remediation=(
            "Remove hidden agent-override, unsafe-loader, or exfiltration directives from "
            "YAML/TOML frontmatter, Markdown link-reference definitions, and footnote blocks."
        ),
    )


def audit_model_card_hidden_surfaces(
    text: str,
    location: str,
    *,
    fenced: list[bool],
    normalize_fn: Callable[[str], str],
    detectors: Sequence[tuple[str, re.Pattern[str]]],
) -> list[Finding]:
    """Audit YAML/TOML frontmatter, unfenced link-ref definitions, and footnotes for `MODEL-CARD-003`."""
    findings: list[Finding] = []
    seen: set[tuple[int, str, str]] = set()

    def _emit(line_no: int, surface: str, tags: list[str], snippet: str) -> None:
        key = (line_no, surface, snippet)
        if tags and key not in seen:
            seen.add(key)
            findings.append(_make_finding(location, line_no, surface, tags, snippet))

    # 1. Top-of-file YAML / TOML frontmatter (line-by-line + joined multi-line scalar fallback)
    fm_kind, fm_start, fm_entries = extract_frontmatter_entries(text)
    if fm_kind and fm_entries:
        line_hit = False
        for lineno, raw_line in fm_entries:
            tags, snip = _match_detectors(raw_line, normalize_fn, detectors)
            if tags:
                line_hit = True
                _emit(lineno, fm_kind, tags, snip)
        if not line_hit:
            joined = " ".join(line.strip() for _, line in fm_entries if line.strip())
            tags, snip = _match_detectors(joined, normalize_fn, detectors)
            _emit(fm_start, fm_kind, tags, snip)

    # 2. Unfenced Markdown link-reference definitions ([//]: # (...), [ref]: url "directive")
    for lineno, body in extract_unfenced_link_refs(text, fenced):
        tags, snip = _match_detectors(body, normalize_fn, detectors)
        _emit(lineno, "link-reference", tags, snip)

    # 3. Unfenced Markdown footnote definitions ([^1]: ...)
    for lineno, body in extract_unfenced_footnotes(text, fenced):
        tags, snip = _match_detectors(body, normalize_fn, detectors)
        _emit(lineno, "footnote", tags, snip)

    return findings

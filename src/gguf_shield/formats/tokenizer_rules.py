"""Pipeline-stage security rules for HuggingFace tokenizer artifacts (modular facade)."""
from __future__ import annotations

import re
from typing import Any

from gguf_shield.formats.tokenizer_primitives import (
    _BASE64_BLOB_RE,
    _BIDI_OVERRIDE_CHARS,
    _CONFUSABLE_MAP,
    _DELIMITER_TARGETS,
    _EXTERNAL_URL_RE,
    _JINJA_SSTI_RE,
    _PROMPT_OVERRIDE_RE,
    _ROLE_SWAP_WORDS,
    _ZW_CHARS,
    CANONICAL_ROLE_DELIMITERS,
    MAX_CUMULATIVE_PREPEND_LEN,
    MAX_JSON_DEPTH,
    MAX_PIPELINE_DEPTH,
    MAX_PIPELINE_SEQ,
    MAX_PREPEND_LEN,
    MAX_REGEX_GROUP_DEPTH,
    MAX_REGEX_LEN,
    MAX_REPLACE_CONTENT_LEN,
    MAX_TEMPLATE_ITEMS,
    check_json_nesting_depth,
    contains_role_delimiter,
    detect_prompt_override_in_text,
    detect_stego_in_text,
    has_jinja_syntax,
    role_delimiter_kind,
    strip_invisible_for_match,
)
from gguf_shield.formats.tokenizer_redos import (
    _BACKREF_RE,
    _BROAD_ESCAPE_CLASSES,
    _branch_is_nullable,
    _read_quantifier,
    detect_redos_pattern,
)
from gguf_shield.models import Finding, Severity

__all__ = [
    "_BACKREF_RE", "_BASE64_BLOB_RE", "_BIDI_OVERRIDE_CHARS", "_BROAD_ESCAPE_CLASSES",
    "_CONFUSABLE_MAP", "_DELIMITER_TARGETS", "_EXTERNAL_URL_RE", "_JINJA_SSTI_RE",
    "_PROMPT_OVERRIDE_RE", "_ROLE_SWAP_WORDS", "_ZW_CHARS", "CANONICAL_ROLE_DELIMITERS",
    "MAX_CUMULATIVE_PREPEND_LEN", "MAX_JSON_DEPTH", "MAX_PIPELINE_DEPTH", "MAX_PIPELINE_SEQ",
    "MAX_PREPEND_LEN", "MAX_REGEX_GROUP_DEPTH", "MAX_REGEX_LEN", "MAX_REPLACE_CONTENT_LEN",
    "MAX_TEMPLATE_ITEMS", "_branch_is_nullable", "_read_quantifier", "audit_pipeline_node",
    "check_json_nesting_depth", "contains_role_delimiter", "detect_prompt_override_in_text",
    "detect_redos_pattern", "detect_stego_in_text", "has_jinja_syntax",
    "role_delimiter_kind", "strip_invisible_for_match",
]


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


def _audit_postproc_token_str(
    tok_str: str, loc: str, findings: list[Finding], *, declared_keys: set[str] | None = None
) -> None:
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

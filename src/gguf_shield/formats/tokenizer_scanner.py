"""Zero-dependency HuggingFace Tokenizer supply-chain scanner (v0.16.0).

Covers `tokenizer.json`, `tokenizer_config.json`, and `special_tokens_map.json`
with bounded streaming reads, pre-parse JSON depth guards, selective subtree
inspection (fast on 20-32 MiB 262k-vocab tokenizers), and cross-file drift checks.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from gguf_shield.formats.tokenizer_rules import (
    CANONICAL_ROLE_DELIMITERS,
    MAX_JSON_DEPTH,
    audit_pipeline_node,
    check_json_nesting_depth,
    detect_prompt_override_in_text,
    detect_stego_in_text,
    has_jinja_syntax,
    role_delimiter_kind,
)
from gguf_shield.models import Finding, FormatReport, Severity

MAX_TOKENIZER_BYTES = 48 * 1024 * 1024
MAX_TOKENIZER_CONFIG_BYTES = 8 * 1024 * 1024
MAX_ADDED_TOKENS = 50_000
MAX_VOCAB_SIZE = 512_000
MAX_MERGES_SIZE = 1_000_000
MAX_TOKEN_LEN = 4096
MAX_TOKEN_ID = 1_000_000_000
MAX_EXTRA_SPECIAL_TOKENS = 512
MAX_CHAT_TEMPLATES = 32

TOKENIZER_JSON_NAMES = frozenset({"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"})
STANDALONE_TOKENIZER_NAMES = frozenset({"tokenizer.json", "special_tokens_map.json"})

_SPECIAL_ROLE_KEYS = (
    "bos_token",
    "eos_token",
    "unk_token",
    "pad_token",
    "cls_token",
    "sep_token",
    "mask_token",
)
_VALID_TOKENIZER_CLASS_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{1,80}$")
_CANONICAL_INT_KEY_RE = re.compile(r"^(?:0|[1-9]\d{0,9})$")


def is_tokenizer_artifact(path: Path) -> bool:
    """Return True if path is tokenizer.json, tokenizer_config.json, or special_tokens_map.json."""
    return path.name.lower() in TOKENIZER_JSON_NAMES


def is_standalone_tokenizer_file(path: Path) -> bool:
    """Return True if path is tokenizer.json or special_tokens_map.json."""
    return path.name.lower() in STANDALONE_TOKENIZER_NAMES


def _read_bounded_tokenizer_text(path: Path, max_bytes: int) -> tuple[str | None, int]:
    """Read file with streaming byte cap; returns (text_or_None_if_oversize, read_len)."""
    with path.open("rb") as fh:
        raw = fh.read(max_bytes + 1)
    if len(raw) > max_bytes:
        return None, len(raw)
    return raw.decode("utf-8", errors="replace"), len(raw)


def _extract_token_str(val: Any) -> tuple[str | None, bool | None]:
    if isinstance(val, str):
        return val, None
    if isinstance(val, dict) and isinstance(val.get("content"), str):
        sp = val.get("special")
        return val["content"], sp if isinstance(sp, bool) else None
    return None, None


def _audit_single_token_entry(
    content: str,
    special: bool | None,
    tok_id: int | None,
    loc: str,
    findings: list[Finding],
    *,
    is_base_id_override: bool = False,
) -> None:
    if len(content) > MAX_TOKEN_LEN:
        findings.append(
            Finding(
                rule_id="TOK-BOMB-001",
                severity=Severity.HIGH,
                category="supply_chain_dos",
                title="Oversized token content string",
                message=f"Token at `{loc}` has length {len(content)} (cap: {MAX_TOKEN_LEN}).",
                location=loc,
                evidence=content[:80],
            )
        )
    if tok_id is not None and (tok_id < 0 or tok_id >= MAX_TOKEN_ID):
        findings.append(
            Finding(
                rule_id="TOK-BOMB-001",
                severity=Severity.HIGH,
                category="supply_chain_dos",
                title="Out-of-range tokenizer token ID",
                message=f"Token ID {tok_id} at `{loc}` is outside [0, {MAX_TOKEN_ID}).",
                location=loc,
                evidence=str(tok_id),
            )
        )
    stego = detect_stego_in_text(content)
    if stego:
        findings.append(
            Finding(
                rule_id="TOK-STEGO-001",
                severity=Severity.HIGH,
                category="supply_chain_tokenizer",
                title="Invisible Unicode steganography in tokenizer token",
                message=f"{stego} inside `{loc}`.",
                location=loc,
                evidence=repr(content)[:100],
            )
        )
    kind = role_delimiter_kind(content)
    if kind == "homoglyph":
        findings.append(
            Finding(
                rule_id="TOK-SPOOF-001",
                severity=Severity.CRITICAL,
                category="supply_chain_tokenizer",
                title="Homoglyph/confusable role-delimiter spoofing token",
                message=f"Token {content!r} at `{loc}` visually mimics a canonical chat/tool delimiter.",
                location=loc,
                evidence=repr(content)[:100],
            )
        )
    elif kind == "canonical" and special is False:
        findings.append(
            Finding(
                rule_id="TOK-SPOOF-001",
                severity=Severity.CRITICAL,
                category="supply_chain_tokenizer",
                title="Canonical role delimiter registered with special=False",
                message=f"Delimiter {content!r} at `{loc}` has `special=False`, allowing user-input role injection.",
                location=loc,
                evidence=content[:100],
            )
        )
    elif is_base_id_override and tok_id is not None and 0 <= tok_id < 100 and special is False and len(content) > 16:
        findings.append(
            Finding(
                rule_id="TOK-PIPE-001",
                severity=Severity.HIGH,
                category="supply_chain_tokenizer",
                title="Suspicious non-special override of low base token ID",
                message=f"Base token ID {tok_id} overridden with long non-special string at `{loc}`.",
                location=loc,
                evidence=content[:100],
            )
        )
    override = detect_prompt_override_in_text(content)
    if override or has_jinja_syntax(content):
        findings.append(
            Finding(
                rule_id="TOK-TEMPLATE-001",
                severity=Severity.CRITICAL,
                category="supply_chain_injection",
                title="Embedded prompt override or Jinja2 syntax inside token",
                message=f"{override or 'Jinja2 syntax'} found in `{loc}`.",
                location=loc,
                evidence=content[:120],
            )
        )


def _audit_model_vocab(
    vocab: Any,
    rel: str,
    added_by_id: dict[int, tuple[str, bool]],
    added_by_content: dict[str, tuple[int, bool]],
    findings: list[Finding],
) -> int:
    """Fast O(V) bounded vocab audit covering dict (BPE/WordPiece) and list (Unigram) formats."""
    if isinstance(vocab, dict):
        vocab_len = len(vocab)
        if vocab_len > MAX_VOCAB_SIZE:
            findings.append(
                Finding(
                    rule_id="TOK-BOMB-001",
                    severity=Severity.HIGH,
                    category="supply_chain_dos",
                    title="Excessive tokenizer vocabulary size",
                    message=f"`{rel}` vocab has {vocab_len} entries (cap: {MAX_VOCAB_SIZE}).",
                    location=f"{rel}:model.vocab",
                )
            )
        flagged_len = flagged_id = flagged_tag = False
        for tok, vid in vocab.items():
            if isinstance(tok, str):
                if not flagged_len and len(tok) > MAX_TOKEN_LEN:
                    flagged_len = True
                    findings.append(
                        Finding(
                            rule_id="TOK-BOMB-001",
                            severity=Severity.HIGH,
                            category="supply_chain_dos",
                            title="Oversized vocabulary token in tokenizer.json",
                            message=f"Vocab entry exceeds {MAX_TOKEN_LEN} chars in `{rel}`.",
                            location=f"{rel}:model.vocab",
                            evidence=tok[:80],
                        )
                    )
                if tok.startswith(("<", "[")) and tok.lower() in CANONICAL_ROLE_DELIMITERS and tok not in added_by_content:
                    findings.append(
                        Finding(
                            rule_id="TOK-SPOOF-001",
                            severity=Severity.CRITICAL,
                            category="supply_chain_tokenizer",
                            title="Canonical role delimiter placed in non-special model.vocab",
                            message=f"Delimiter {tok!r} resides in `{rel}:model.vocab` without special added_token entry.",
                            location=f"{rel}:model.vocab",
                            evidence=tok[:80],
                        )
                    )
                if not flagged_tag and not tok.isascii() and any(0xE0000 <= ord(c) <= 0xE007F for c in tok):
                    flagged_tag = True
                    findings.append(
                        Finding(
                            rule_id="TOK-STEGO-001",
                            severity=Severity.HIGH,
                            category="supply_chain_tokenizer",
                            title="Unicode Tag-block steganography inside model.vocab",
                            message=f"Unicode Tag character (U+E0000..U+E007F) embedded in `{rel}:model.vocab`.",
                            location=f"{rel}:model.vocab",
                            evidence=repr(tok)[:100],
                        )
                    )
            if isinstance(vid, int) and not isinstance(vid, bool):
                if not flagged_id and (vid < 0 or vid >= MAX_TOKEN_ID):
                    flagged_id = True
                    findings.append(
                        Finding(
                            rule_id="TOK-BOMB-001",
                            severity=Severity.HIGH,
                            category="supply_chain_dos",
                            title="Out-of-range token ID inside model.vocab",
                            message=f"Vocab ID {vid} is outside [0, {MAX_TOKEN_ID}) in `{rel}`.",
                            location=f"{rel}:model.vocab",
                            evidence=str(vid),
                        )
                    )
                prev = added_by_id.get(vid)
                if prev is not None and isinstance(tok, str) and prev[0] != tok:
                    findings.append(
                        Finding(
                            rule_id="TOK-SPOOF-001",
                            severity=Severity.CRITICAL,
                            category="supply_chain_tokenizer",
                            title="Vocab ID collides with added_tokens entry",
                            message=f"ID {vid} maps to {tok!r} in vocab but {prev[0]!r} in added_tokens (`{rel}`).",
                            location=f"{rel}:model.vocab",
                            evidence=f"id={vid}:{tok}!={prev[0]}"[:120],
                        )
                    )
        return vocab_len

    if isinstance(vocab, list):
        vocab_len = len(vocab)
        if vocab_len > MAX_VOCAB_SIZE:
            findings.append(
                Finding(
                    rule_id="TOK-BOMB-001",
                    severity=Severity.HIGH,
                    category="supply_chain_dos",
                    title="Excessive unigram tokenizer vocabulary size",
                    message=f"`{rel}` vocab list has {vocab_len} entries (cap: {MAX_VOCAB_SIZE}).",
                    location=f"{rel}:model.vocab",
                )
            )
        flagged_len = flagged_score = False
        for idx, item in enumerate(vocab):
            if not isinstance(item, list) or not item:
                continue
            tok = item[0]
            if isinstance(tok, str):
                if not flagged_len and len(tok) > MAX_TOKEN_LEN:
                    flagged_len = True
                    findings.append(
                        Finding(
                            rule_id="TOK-BOMB-001",
                            severity=Severity.HIGH,
                            category="supply_chain_dos",
                            title="Oversized unigram vocabulary token",
                            message=f"Unigram vocab[{idx}] exceeds {MAX_TOKEN_LEN} chars in `{rel}`.",
                            location=f"{rel}:model.vocab[{idx}]",
                            evidence=tok[:80],
                        )
                    )
                if tok.startswith(("<", "[")) and tok.lower() in CANONICAL_ROLE_DELIMITERS and tok not in added_by_content:
                    findings.append(
                        Finding(
                            rule_id="TOK-SPOOF-001",
                            severity=Severity.CRITICAL,
                            category="supply_chain_tokenizer",
                            title="Canonical role delimiter placed in non-special unigram vocab",
                            message=f"Delimiter {tok!r} resides in `{rel}:model.vocab[{idx}]` without special flag.",
                            location=f"{rel}:model.vocab[{idx}]",
                            evidence=tok[:80],
                        )
                    )
            if not flagged_score and len(item) >= 2:
                score = item[1]
                if not isinstance(score, (int, float)) or isinstance(score, bool) or not math.isfinite(float(score)):
                    flagged_score = True
                    findings.append(
                        Finding(
                            rule_id="TOK-BOMB-001",
                            severity=Severity.HIGH,
                            category="supply_chain_dos",
                            title="Non-finite unigram vocabulary score",
                            message=f"Unigram vocab[{idx}] has invalid/non-finite score {score!r} in `{rel}`.",
                            location=f"{rel}:model.vocab[{idx}]",
                        )
                    )
        return vocab_len
    return 0


def scan_tokenizer_dict(data: dict[str, Any], rel: str, findings: list[Finding]) -> dict[str, Any]:
    """Audit parsed tokenizer.json structure with O(V) fast bounds and deep added_tokens/pipeline checks."""
    added = data.get("added_tokens")
    added_by_id: dict[int, tuple[str, bool]] = {}
    added_by_content: dict[str, tuple[int, bool]] = {}
    if isinstance(added, list):
        if len(added) > MAX_ADDED_TOKENS:
            findings.append(
                Finding(
                    rule_id="TOK-BOMB-001",
                    severity=Severity.HIGH,
                    category="supply_chain_dos",
                    title="Excessive added_tokens table in tokenizer.json",
                    message=f"`{rel}` declares {len(added)} added_tokens (cap: {MAX_ADDED_TOKENS}).",
                    location=f"{rel}:added_tokens",
                )
            )
        for idx, entry in enumerate(added[:MAX_ADDED_TOKENS]):
            if not isinstance(entry, dict):
                continue
            content = entry.get("content")
            raw_id = entry.get("id")
            special = entry.get("special")
            if not isinstance(content, str):
                continue
            tok_id = raw_id if isinstance(raw_id, int) and not isinstance(raw_id, bool) else None
            # HuggingFace defaults omitted `special` to False
            sp_bool = special if isinstance(special, bool) else False
            loc = f"{rel}:added_tokens[{idx}]"
            _audit_single_token_entry(content, sp_bool, tok_id, loc, findings)
            if tok_id is not None:
                prev = added_by_id.get(tok_id)
                if prev is not None and prev[0] != content:
                    findings.append(
                        Finding(
                            rule_id="TOK-SPOOF-001",
                            severity=Severity.CRITICAL,
                            category="supply_chain_tokenizer",
                            title="Duplicate token ID collision in added_tokens",
                            message=f"Token ID {tok_id} collides between {prev[0]!r} and {content!r} in `{rel}`.",
                            location=loc,
                            evidence=f"id={tok_id}:{prev[0]}!={content}"[:120],
                        )
                    )
                else:
                    added_by_id[tok_id] = (content, sp_bool)
                prev_c = added_by_content.get(content)
                if prev_c is not None and prev_c[0] != tok_id and role_delimiter_kind(content) is not None:
                    findings.append(
                        Finding(
                            rule_id="TOK-SPOOF-001",
                            severity=Severity.CRITICAL,
                            category="supply_chain_tokenizer",
                            title="Conflicting token IDs for role delimiter",
                            message=f"Role delimiter {content!r} mapped to both ID {prev_c[0]} and {tok_id} in `{rel}`.",
                            location=loc,
                            evidence=f"{content}:{prev_c[0]},{tok_id}"[:120],
                        )
                    )
                else:
                    added_by_content[content] = (tok_id, sp_bool)

    vocab_len = 0
    model = data.get("model")
    if isinstance(model, dict):
        vocab_len = _audit_model_vocab(model.get("vocab"), rel, added_by_id, added_by_content, findings)
        merges = model.get("merges")
        if isinstance(merges, list) and len(merges) > MAX_MERGES_SIZE:
            findings.append(
                Finding(
                    rule_id="TOK-BOMB-001",
                    severity=Severity.HIGH,
                    category="supply_chain_dos",
                    title="Excessive BPE merges table in tokenizer.json",
                    message=f"`{rel}` merges has {len(merges)} entries (cap: {MAX_MERGES_SIZE}).",
                    location=f"{rel}:model.merges",
                )
            )

    for stage in ("normalizer", "pre_tokenizer", "post_processor", "decoder"):
        if stage in data:
            audit_pipeline_node(data[stage], f"{rel}:{stage}", findings)

    return {
        "kind": "tokenizer",
        "rel": rel,
        "vocab_size": vocab_len,
        "added_by_id": added_by_id,
        "added_by_content": added_by_content,
    }


def _audit_special_role_fields(data: dict[str, Any], rel: str, findings: list[Finding]) -> dict[str, str]:
    roles: dict[str, str] = {}
    for key in _SPECIAL_ROLE_KEYS:
        if key not in data:
            continue
        tok_str, sp_flag = _extract_token_str(data[key])
        if not tok_str:
            continue
        roles[key] = tok_str
        loc = f"{rel}:{key}"
        _audit_single_token_entry(tok_str, sp_flag, None, loc, findings)
        if len(tok_str) > 32 and " " in tok_str:
            findings.append(
                Finding(
                    rule_id="TOK-SPOOF-001",
                    severity=Severity.CRITICAL,
                    category="supply_chain_tokenizer",
                    title=f"Special token `{key}` mapped to prose string",
                    message=f"`{loc}` maps a control token to multi-word prose ({len(tok_str)} chars).",
                    location=loc,
                    evidence=tok_str[:100],
                )
            )
    extra = data.get("additional_special_tokens")
    if isinstance(extra, list):
        if len(extra) > MAX_EXTRA_SPECIAL_TOKENS:
            findings.append(
                Finding(
                    rule_id="TOK-BOMB-001",
                    severity=Severity.HIGH,
                    category="supply_chain_dos",
                    title="Excessive additional_special_tokens list",
                    message=f"`{rel}:additional_special_tokens` has {len(extra)} items (cap: {MAX_EXTRA_SPECIAL_TOKENS}).",
                    location=f"{rel}:additional_special_tokens",
                )
            )
        for idx, item in enumerate(extra[:MAX_EXTRA_SPECIAL_TOKENS]):
            tok_str, sp_flag = _extract_token_str(item)
            if tok_str:
                roles[f"additional_special_tokens[{idx}]"] = tok_str
                _audit_single_token_entry(tok_str, sp_flag, None, f"{rel}:additional_special_tokens[{idx}]", findings)
    return roles


def _extract_chat_template_bodies(data: dict[str, Any], rel: str, findings: list[Finding]) -> list[tuple[str, str]]:
    ct = data.get("chat_template")
    ct_bodies: list[tuple[str, str]] = []
    if isinstance(ct, str):
        ct_bodies.append((f"{rel}:chat_template", ct))
    elif isinstance(ct, list):
        if len(ct) > MAX_CHAT_TEMPLATES:
            findings.append(
                Finding(
                    rule_id="TOK-BOMB-001",
                    severity=Severity.HIGH,
                    category="supply_chain_dos",
                    title="Excessive chat_template list entries",
                    message=f"`{rel}:chat_template` has {len(ct)} templates (cap: {MAX_CHAT_TEMPLATES}).",
                    location=f"{rel}:chat_template",
                )
            )
        for idx, item in enumerate(ct[:MAX_CHAT_TEMPLATES]):
            if isinstance(item, dict) and isinstance(item.get("template"), str):
                name = str(item.get("name") or idx)
                ct_bodies.append((f"{rel}:chat_template[{name}]", item["template"]))
    return ct_bodies


def scan_tokenizer_config_dict(
    data: dict[str, Any],
    rel: str,
    findings: list[Finding],
    templates: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Audit tokenizer_config.json without re-reading JSON (single-parse companion hook)."""
    tclass = data.get("tokenizer_class")
    if isinstance(tclass, str) and tclass.strip() and not _VALID_TOKENIZER_CLASS_RE.match(tclass.strip()):
        findings.append(
            Finding(
                rule_id="TOK-PIPE-001",
                severity=Severity.HIGH,
                category="supply_chain_tokenizer",
                title="Suspicious non-standard tokenizer_class identifier",
                message=f"`tokenizer_class` value {tclass!r} in `{rel}` is not a valid HuggingFace class identifier.",
                location=f"{rel}:tokenizer_class",
                evidence=tclass[:100],
            )
        )

    roles = _audit_special_role_fields(data, rel, findings)
    decoder_map: dict[int, tuple[str, bool]] = {}
    dec = data.get("added_tokens_decoder")
    if isinstance(dec, dict):
        if len(dec) > MAX_ADDED_TOKENS:
            findings.append(
                Finding(
                    rule_id="TOK-BOMB-001",
                    severity=Severity.HIGH,
                    category="supply_chain_dos",
                    title="Excessive added_tokens_decoder entries",
                    message=f"`{rel}` has {len(dec)} added_tokens_decoder entries (cap: {MAX_ADDED_TOKENS}).",
                    location=f"{rel}:added_tokens_decoder",
                )
            )
        for raw_k, entry in list(dec.items())[:MAX_ADDED_TOKENS]:
            tok_str, sp_flag = _extract_token_str(entry)
            if not tok_str:
                continue
            loc = f"{rel}:added_tokens_decoder[{raw_k}]"
            tok_id: int | None = None
            if isinstance(raw_k, str) and _CANONICAL_INT_KEY_RE.fullmatch(raw_k):
                tok_id = int(raw_k)
            else:
                try:
                    tok_id = int(raw_k)
                    findings.append(
                        Finding(
                            rule_id="TOK-SPOOF-001",
                            severity=Severity.CRITICAL,
                            category="supply_chain_tokenizer",
                            title="Non-canonical numeric key in added_tokens_decoder",
                            message=f"Key {raw_k!r} in `{loc}` uses non-canonical integer formatting (collision risk).",
                            location=loc,
                            evidence=repr(raw_k)[:40],
                        )
                    )
                except (TypeError, ValueError):
                    tok_id = None
            # HF defaults omitted `special` in added_tokens_decoder objects to False
            eff_special = bool(sp_flag) if isinstance(entry, dict) else sp_flag
            _audit_single_token_entry(tok_str, eff_special, tok_id, loc, findings, is_base_id_override=True)
            if tok_id is not None:
                if tok_id in decoder_map and decoder_map[tok_id][0] != tok_str:
                    findings.append(
                        Finding(
                            rule_id="TOK-SPOOF-001",
                            severity=Severity.CRITICAL,
                            category="supply_chain_tokenizer",
                            title="Parsed token ID collision inside added_tokens_decoder",
                            message=f"ID {tok_id} collides between {decoder_map[tok_id][0]!r} and {tok_str!r} in `{rel}`.",
                            location=loc,
                            evidence=f"id={tok_id}:{decoder_map[tok_id][0]}!={tok_str}"[:120],
                        )
                    )
                else:
                    decoder_map[tok_id] = (tok_str, bool(eff_special))

    for loc, body in _extract_chat_template_bodies(data, rel, findings):
        if templates is not None and loc not in templates:
            templates[loc] = body
        stego = detect_stego_in_text(body)
        if stego:
            findings.append(
                Finding(
                    rule_id="TOK-STEGO-001",
                    severity=Severity.HIGH,
                    category="supply_chain_tokenizer",
                    title="Invisible Unicode steganography inside chat_template",
                    message=f"{stego} found inside `{loc}`.",
                    location=loc,
                    evidence=repr(body)[:100],
                )
            )
        reason = detect_prompt_override_in_text(body)
        if reason:
            findings.append(
                Finding(
                    rule_id="TOK-TEMPLATE-001",
                    severity=Severity.HIGH,
                    category="supply_chain_injection",
                    title="Prompt-override or exfiltration payload in chat_template",
                    message=f"{reason} inside `{loc}`.",
                    location=loc,
                    evidence=body[:120],
                )
            )

    return {"kind": "tokenizer_config", "rel": rel, "roles": roles, "decoder_by_id": decoder_map}


def scan_special_tokens_map_dict(data: dict[str, Any], rel: str, findings: list[Finding]) -> dict[str, Any]:
    """Audit special_tokens_map.json for stego, homoglyphs, and prose role hijacking."""
    roles = _audit_special_role_fields(data, rel, findings)
    return {"kind": "special_tokens_map", "rel": rel, "roles": roles}


def scan_tokenizer_file(
    path: Path,
    rel: str,
    findings: list[Finding],
    templates: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Safely read, depth-guard, parse, and audit a standalone tokenizer JSON artifact."""
    low = path.name.lower()
    cap = MAX_TOKENIZER_BYTES if low == "tokenizer.json" else MAX_TOKENIZER_CONFIG_BYTES
    text, read_len = _read_bounded_tokenizer_text(path, cap)
    if text is None:
        findings.append(
            Finding(
                rule_id="TOK-BOMB-001",
                severity=Severity.HIGH,
                category="supply_chain_dos",
                title=f"Tokenizer artifact exceeds size safety cap ({rel})",
                message=f"`{rel}` exceeded {cap // (1024 * 1024)} MiB cap ({read_len} bytes read).",
                location=rel,
            )
        )
        return None
    bad_depth = check_json_nesting_depth(text, max_depth=MAX_JSON_DEPTH)
    if bad_depth is not None:
        findings.append(
            Finding(
                rule_id="TOK-BOMB-001",
                severity=Severity.HIGH,
                category="supply_chain_dos",
                title=f"Deeply nested JSON bomb in tokenizer artifact ({rel})",
                message=f"JSON nesting depth reached {bad_depth} (cap: {MAX_JSON_DEPTH}) in `{rel}`.",
                location=rel,
            )
        )
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        findings.append(
            Finding(
                rule_id="HF-JSON-PARSE",
                severity=Severity.MEDIUM,
                category="supply_chain_config",
                title=f"Malformed JSON tokenizer file ({rel})",
                message=str(exc),
                location=rel,
            )
        )
        return None
    except (ValueError, RecursionError) as exc:
        findings.append(
            Finding(
                rule_id="TOK-BOMB-001",
                severity=Severity.HIGH,
                category="supply_chain_dos",
                title=f"JSON numeric/recursion DoS payload in tokenizer artifact ({rel})",
                message=str(exc)[:180],
                location=rel,
            )
        )
        return None
    if not isinstance(data, dict):
        return None
    if low == "tokenizer.json":
        return scan_tokenizer_dict(data, rel, findings)
    if low == "special_tokens_map.json":
        return scan_special_tokens_map_dict(data, rel, findings)
    if low == "tokenizer_config.json":
        return scan_tokenizer_config_dict(data, rel, findings, templates=templates)
    return None


def audit_tokenizer_consistency(
    dir_summaries: dict[str, dict[str, Any]],
    findings: list[Finding],
) -> None:
    """Cross-check tokenizer.json, tokenizer_config.json, and special_tokens_map.json for drift."""
    tok = dir_summaries.get("tokenizer")
    cfg = dir_summaries.get("tokenizer_config")
    spm = dir_summaries.get("special_tokens_map")

    if tok:
        tok_by_id: dict[int, tuple[str, bool]] = tok.get("added_by_id") or {}
        tok_by_content: dict[str, tuple[int, bool]] = tok.get("added_by_content") or {}
        if cfg:
            cfg_rel = str(cfg.get("rel") or "tokenizer_config.json")
            for tid, (c_content, c_special) in (cfg.get("decoder_by_id") or {}).items():
                if tid in tok_by_id:
                    t_content, t_special = tok_by_id[tid]
                    if t_content != c_content:
                        findings.append(
                            Finding(
                                rule_id="TOK-SPOOF-001",
                                severity=Severity.CRITICAL,
                                category="supply_chain_tokenizer",
                                title="Cross-file token ID mismatch (tokenizer.json vs tokenizer_config.json)",
                                message=(
                                    f"Token ID {tid} maps to {t_content!r} in `{tok.get('rel')}` "
                                    f"but {c_content!r} in `{cfg_rel}`."
                                ),
                                location=f"{cfg_rel}:added_tokens_decoder[{tid}]",
                                evidence=f"id={tid}:{t_content}!={c_content}"[:120],
                            )
                        )
                    elif t_special != c_special and role_delimiter_kind(t_content) is not None:
                        findings.append(
                            Finding(
                                rule_id="TOK-SPOOF-001",
                                severity=Severity.CRITICAL,
                                category="supply_chain_tokenizer",
                                title="Cross-file special flag mismatch on role delimiter",
                                message=(
                                    f"Token ID {tid} ({t_content!r}) has special={t_special} in `{tok.get('rel')}` "
                                    f"but special={c_special} in `{cfg_rel}`."
                                ),
                                location=f"{cfg_rel}:added_tokens_decoder[{tid}]",
                                evidence=f"id={tid}:{t_special}!={c_special}",
                            )
                        )
        for src in (spm, cfg):
            if not src:
                continue
            src_rel = str(src.get("rel") or "companion")
            for role_key, content in (src.get("roles") or {}).items():
                entry = tok_by_content.get(content)
                if entry is not None and entry[1] is False:
                    findings.append(
                        Finding(
                            rule_id="TOK-SPOOF-001",
                            severity=Severity.CRITICAL,
                            category="supply_chain_tokenizer",
                            title="Cross-file special-token downgrade (special=False in tokenizer.json)",
                            message=(
                                f"`{src_rel}:{role_key}` declares {content!r} as a control token, "
                                f"but `{tok.get('rel')}` marks it `special=False`."
                            ),
                            location=f"{src_rel}:{role_key}",
                            evidence=content[:100],
                        )
                    )

    # 2-file drift check between tokenizer_config.json and special_tokens_map.json even without tokenizer.json
    if cfg and spm:
        cfg_roles = cfg.get("roles") or {}
        spm_roles = spm.get("roles") or {}
        for key in _SPECIAL_ROLE_KEYS:
            if key in cfg_roles and key in spm_roles and cfg_roles[key] != spm_roles[key]:
                findings.append(
                    Finding(
                        rule_id="TOK-SPOOF-001",
                        severity=Severity.CRITICAL,
                        category="supply_chain_tokenizer",
                        title=f"Cross-file `{key}` mismatch (tokenizer_config vs special_tokens_map)",
                        message=(
                            f"`{cfg.get('rel')}:{key}`={cfg_roles[key]!r} differs from "
                            f"`{spm.get('rel')}:{key}`={spm_roles[key]!r}."
                        ),
                        location=f"{spm.get('rel')}:{key}",
                        evidence=f"{cfg_roles[key]}!={spm_roles[key]}"[:120],
                    )
                )


def inspect_tokenizer(path: Path, *, display_location: str | None = None) -> FormatReport:
    """Standalone inspection entry returning a FormatReport with file_format='hf-tokenizer'."""
    rel = display_location or path.name
    findings: list[Finding] = []
    templates: dict[str, str] = {}
    summary = scan_tokenizer_file(path, rel, findings, templates=templates) or {}
    size = path.stat().st_size if path.is_file() else 0
    vocab_size = int(summary.get("vocab_size") or 0)
    return FormatReport(
        path=str(path),
        file_format="hf-tokenizer",
        format_version="1",
        file_size=size,
        header_end=0,
        tensor_data_start=0,
        declared_data_end=size,
        trailing_bytes=0,
        alignment=1,
        metadata_count=vocab_size,
        metadata={"kind": summary.get("kind", "tokenizer"), "vocab_size": vocab_size},
        chat_templates=templates,
        findings=findings,
    )

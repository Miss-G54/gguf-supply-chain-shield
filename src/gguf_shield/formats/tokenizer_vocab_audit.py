"""Token-level, vocab-level, and cross-file drift auditors for HuggingFace tokenizers."""
from __future__ import annotations

import math
from typing import Any

from gguf_shield.formats.tokenizer_rules import (
    CANONICAL_ROLE_DELIMITERS,
    audit_pipeline_node,
    detect_prompt_override_in_text,
    detect_stego_in_text,
    has_jinja_syntax,
    role_delimiter_kind,
)
from gguf_shield.models import Finding, Severity

MAX_ADDED_TOKENS = 50_000
MAX_VOCAB_SIZE = 512_000
MAX_MERGES_SIZE = 1_000_000
MAX_TOKEN_LEN = 4096
MAX_TOKEN_ID = 1_000_000_000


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

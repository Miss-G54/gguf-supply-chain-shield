"""Cross-file drift & consistency auditor for HuggingFace tokenizer bundles."""
from __future__ import annotations

from typing import Any

from gguf_shield.formats.tokenizer_rules import role_delimiter_kind
from gguf_shield.models import Finding, Severity

_SPECIAL_ROLE_KEYS = (
    "bos_token",
    "eos_token",
    "unk_token",
    "pad_token",
    "cls_token",
    "sep_token",
    "mask_token",
)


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

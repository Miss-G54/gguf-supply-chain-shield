"""Unit tests for the CC0 provenance registry and homoglyph/Levenshtein typosquat detector."""
from __future__ import annotations

import json
from pathlib import Path

from gguf_shield.formats.gguf_parser import GGUF_TYPE_STRING
from gguf_shield.provenance.registry import damerau_levenshtein, verify_repository
from gguf_shield.scanner import scan_model
from tests.fixtures_builder import build_synthetic_gguf


def test_trusted_publishers_and_urls_pass() -> None:
    for ref in (
        "Qwen/Qwen3-8B-GGUF",
        "https://huggingface.co/unsloth/gemma-4-26b-GGUF/blob/main/model.gguf",
        "bartowski/Llama-3.3-70B-Instruct-GGUF",
    ):
        res = verify_repository(ref)
        assert res.verdict == "TRUSTED"
        assert res.trusted is True
        assert res.blocked is False
        assert res.findings == []


def test_known_malicious_actors_and_repos_blocked() -> None:
    r1 = verify_repository("Mir2k/Huihui-Qwen3.5-9B-abliterated-GGUF")
    assert r1.blocked is True
    assert r1.verdict == "BLOCKED"
    assert any(f.rule_id == "PROV-IOC-ACTOR" for f in r1.findings)

    r2 = verify_repository("https://huggingface.co/timdedid/qwen3-1.7b-cyber")
    assert r2.blocked is True
    assert any(f.rule_id == "PROV-IOC-ACTOR" for f in r2.findings)


def test_homoglyph_and_leetspeak_impersonation_blocked() -> None:
    for fake in (
        "unsl0th/Llama-3-8B-GGUF",
        "goog1e/gemma-4-GGUF",
        "bart0wski/Qwen3-8B-GGUF",
        "g\u043e\u043egle/gemma-4-GGUF",  # Cyrillic 'о'
    ):
        res = verify_repository(fake)
        assert res.blocked is True, f"Expected block for {fake}"
        assert any(f.rule_id == "PROV-TYPO-HOMOGLYPH" for f in res.findings)


def test_damerau_levenshtein_typosquat_and_patterns_blocked() -> None:
    assert damerau_levenshtein("unsltoh", "unsloth") == 1
    r_typo = verify_repository("unsltoh/Qwen3-8B-GGUF")
    assert r_typo.blocked is True
    assert any(f.rule_id == "PROV-TYPO-DISTANCE" for f in r_typo.findings)

    r_official = verify_repository("qwen-official/Qwen3-8B-GGUF")
    assert r_official.blocked is True
    assert any(f.rule_id == "PROV-TYPO-PATTERN" for f in r_official.findings)

    r_double = verify_repository("google-unsloth/gemma-GGUF")
    assert r_double.blocked is True
    assert any(f.rule_id == "PROV-TYPO-PATTERN" for f in r_double.findings)


def test_unverified_with_risk_keywords_warns_without_blocking() -> None:
    res = verify_repository("indie-dev-99/llama-3-uncensored-abliterated-GGUF")
    assert res.blocked is False
    assert res.verdict == "WARNING"
    assert any(f.rule_id == "PROV-RISK-KEYWORD" for f in res.findings)


def test_custom_registry_overlay(tmp_path: Path) -> None:
    overlay = tmp_path / "custom.json"
    overlay.write_text(json.dumps({"trusted_publishers": ["my-internal-lab"]}), encoding="utf-8")
    res = verify_repository("my-internal-lab/model-GGUF", custom_registry_path=overlay)
    assert res.verdict == "TRUSTED"
    assert res.trusted is True


def test_single_segment_and_hf_short_urls_normalized() -> None:
    unsloth_root = verify_repository("https://huggingface.co/unsloth")
    assert unsloth_root.normalized_repo == "unsloth"
    assert unsloth_root.publisher == "unsloth"
    assert unsloth_root.verdict == "TRUSTED"

    hf_short = verify_repository("https://hf.co/Qwen/Qwen3-8B-GGUF/")
    assert hf_short.normalized_repo == "Qwen/Qwen3-8B-GGUF"
    assert hf_short.publisher == "Qwen"
    assert hf_short.verdict == "TRUSTED"

    ds_url = verify_repository("https://huggingface.co/datasets/unsloth/fineweb-sample")
    assert ds_url.normalized_repo == "unsloth/fineweb-sample"
    assert ds_url.publisher == "unsloth"
    assert ds_url.verdict == "TRUSTED"

    mirror_ioc = verify_repository("https://mirror.example.org/Mir2k/evil.gguf")
    assert mirror_ioc.publisher == "Mir2k"
    assert mirror_ioc.blocked is True


def test_scan_model_extracts_provenance_and_catches_upstream_ioc(tmp_path: Path) -> None:
    unsloth_gguf = build_synthetic_gguf(
        tmp_path / "unsloth.gguf",
        metadata=[("general.repo_url", GGUF_TYPE_STRING, "https://huggingface.co/unsloth")],
    )
    rep_u = scan_model(unsloth_gguf)
    assert rep_u.provenance is not None
    assert rep_u.provenance.publisher == "unsloth"
    assert rep_u.provenance.verdict == "TRUSTED"

    laundered = build_synthetic_gguf(
        tmp_path / "laundered.gguf",
        metadata=[
            ("general.url", GGUF_TYPE_STRING, "https://huggingface.co/mradermacher/Repackaged-GGUF"),
            ("general.source.url", GGUF_TYPE_STRING, "https://huggingface.co/Mir2k/Huihui-Model"),
        ],
    )
    rep_bad = scan_model(laundered)
    assert rep_bad.passed is False
    assert any(f.rule_id == "PROV-IOC-ACTOR" for f in rep_bad.findings)

    source_only = build_synthetic_gguf(
        tmp_path / "source_only.gguf",
        metadata=[("general.source.url", GGUF_TYPE_STRING, "https://hf.co/Qwen/Qwen2.5-3B")],
    )
    rep_src = scan_model(source_only)
    assert rep_src.provenance is not None
    assert rep_src.provenance.publisher == "Qwen"
    assert rep_src.provenance.verdict == "TRUSTED"

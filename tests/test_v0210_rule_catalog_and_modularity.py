"""TDD tests for v0.21.0: `gguf-shield rules` catalog CLI, AST prefix completeness & tokenizer modularity."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from gguf_shield import RULE_FAMILY_CATALOG, __version__, list_rule_families
from gguf_shield.cli import main
from gguf_shield.formats import tokenizer_rules, tokenizer_scanner

_SRC_ROOT = Path(__file__).resolve().parent.parent / "src" / "gguf_shield"


def test_v0210_version_and_rule_family_catalog() -> None:
    assert __version__ == "0.22.0"
    prefixes = [spec.prefix for spec in RULE_FAMILY_CATALOG]
    assert len(prefixes) == 23
    assert len(set(prefixes)) == 23
    assert {"GGUF", "ST", "PKL", "ONNX", "KERAS", "NPY", "SKOPS", "TF", "TOK", "TPL", "MODEL", "BEH", "SBOM"} <= set(
        prefixes
    )
    assert len(list_rule_families(family="tok")) == 1
    assert list_rule_families(family="NONEXISTENT") == []


def test_cli_rules_text_json_and_family_filter(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["rules", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["version"] == "0.22.0"
    assert payload["family_count"] == 23
    assert len(payload["families"]) == 23

    assert main(["rules", "--family", "TOK", "--format", "json"]) == 0
    filtered = json.loads(capsys.readouterr().out)
    assert filtered["family_count"] == 1
    assert filtered["families"][0]["prefix"] == "TOK"

    assert main(["rules", "--family", "MODEL"]) == 0
    text_out = capsys.readouterr().out
    assert "MODEL" in text_out and "Layer 1" in text_out

    assert main(["rules", "--family", "DOES_NOT_EXIST"]) == 2


def test_ast_rule_family_completeness_across_all_sources() -> None:
    """Every `Finding(rule_id='<PREFIX>-...')` literal across src/gguf_shield must map to RULE_FAMILY_CATALOG."""
    registered_prefixes = {spec.prefix for spec in RULE_FAMILY_CATALOG}
    emitted_prefixes: set[str] = set()
    for py_file in sorted(_SRC_ROOT.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn_name = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else node.func.attr
                if isinstance(node.func, ast.Attribute)
                else ""
            )
            if fn_name != "Finding":
                continue
            rid_node = None
            for kw in node.keywords:
                if kw.arg == "rule_id":
                    rid_node = kw.value
                    break
            if rid_node is None and node.args:
                rid_node = node.args[0]
            if isinstance(rid_node, ast.Constant) and isinstance(rid_node.value, str) and "-" in rid_node.value:
                emitted_prefixes.add(rid_node.value.split("-", 1)[0])

    missing = sorted(emitted_prefixes - registered_prefixes)
    assert not missing, f"Emitted rule prefixes missing from RULE_FAMILY_CATALOG: {missing}"


def test_tokenizer_modular_split_backward_compat_and_ceiling() -> None:
    """Tokenizer split preserves all legacy exports and keeps every split module <=400 lines."""
    for name in (
        "CANONICAL_ROLE_DELIMITERS",
        "MAX_JSON_DEPTH",
        "audit_pipeline_node",
        "check_json_nesting_depth",
        "contains_role_delimiter",
        "detect_prompt_override_in_text",
        "detect_redos_pattern",
        "detect_stego_in_text",
        "has_jinja_syntax",
        "role_delimiter_kind",
        "strip_invisible_for_match",
    ):
        assert hasattr(tokenizer_rules, name), f"Missing export in tokenizer_rules: {name}"

    for name in (
        "MAX_TOKENIZER_BYTES",
        "MAX_VOCAB_SIZE",
        "audit_tokenizer_consistency",
        "inspect_tokenizer",
        "is_standalone_tokenizer_file",
        "is_tokenizer_artifact",
        "scan_special_tokens_map_dict",
        "scan_tokenizer_config_dict",
        "scan_tokenizer_dict",
        "scan_tokenizer_file",
    ):
        assert hasattr(tokenizer_scanner, name), f"Missing export in tokenizer_scanner: {name}"

    formats_dir = _SRC_ROOT / "formats"
    for fname in (
        "tokenizer_primitives.py",
        "tokenizer_redos.py",
        "tokenizer_rules.py",
        "tokenizer_vocab_audit.py",
        "tokenizer_drift.py",
        "tokenizer_scanner.py",
    ):
        line_count = len((formats_dir / fname).read_text(encoding="utf-8").splitlines())
        assert line_count <= 400, f"{fname} exceeded 400-line modularity ceiling ({line_count}L)"

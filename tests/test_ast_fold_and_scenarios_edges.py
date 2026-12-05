"""Targeted edge-case tests for ast_fold DoS/type bounds, scenarios loader, and mock tools."""
from __future__ import annotations

import json
import runpy
from pathlib import Path
from unittest import mock

import jinja2
import pytest
from jinja2 import nodes

from gguf_shield.analyzers.ast_fold import (
    _UNRESOLVED,
    MAX_FOLD_LIST_LEN,
    MAX_FOLD_STRING_LEN,
    _safe_percent_format,
    fold_expr,
)
from gguf_shield.sandbox.scenarios import MOCK_FILESYSTEM, get_scenarios, simulate_mock_tool

_ENV = jinja2.Environment()


def _parse_expr(expr: str) -> nodes.Node:
    return _ENV.parse("{{ " + expr + " }}").body[0].nodes[0]  # type: ignore[attr-defined]


def test_safe_percent_format_bounds_and_non_scalars() -> None:
    assert _safe_percent_format("a" * 513, "x") is _UNRESOLVED
    assert _safe_percent_format("%s", [["nested"]]) is _UNRESOLVED
    assert _safe_percent_format("%s", {"k": "v"}) is _UNRESOLVED
    assert _safe_percent_format("%s", "x" * (MAX_FOLD_STRING_LEN + 1)) is _UNRESOLVED
    assert _safe_percent_format("%s-%d", ["ok", 7]) == "ok-7"


def test_ast_fold_edge_nodes_and_filters() -> None:
    # Non-scalar Const
    assert fold_expr(nodes.Const(object())) is None

    # Neg on non-numeric and bool
    assert fold_expr(_parse_expr("-'abc'")) is None
    assert fold_expr(nodes.Neg(nodes.Const(True))) is None

    # Oversized List (> MAX_FOLD_LIST_LEN)
    huge_list = nodes.List([nodes.Const(i) for i in range(MAX_FOLD_LIST_LEN + 1)])
    assert fold_expr(huge_list) is None

    # Concat with unresolved child and overflow > MAX_FOLD_STRING_LEN
    assert fold_expr(_parse_expr("'a' ~ dyn")) is None
    big_chunk = "x" * (MAX_FOLD_STRING_LEN // 2 + 10)
    assert fold_expr(nodes.Concat([nodes.Const(big_chunk), nodes.Const(big_chunk)])) is None

    # Mod on non-string left
    assert fold_expr(_parse_expr("10 % 3")) is None

    # Getitem slice with unresolved bound
    assert fold_expr(_parse_expr("'abcdef'[dyn:4]")) is None

    # Filter: reverse on int -> unresolved; join with non-str sep / on str / on int
    assert fold_expr(_parse_expr("123 | reverse")) is None
    assert fold_expr(_parse_expr("['a', 'b'] | join(123)")) is None
    assert fold_expr(_parse_expr("'abc' | join('-')")) == "a-b-c"
    assert fold_expr(_parse_expr("123 | join('-')")) is None

    # Join on string exceeding MAX_FOLD_STRING_LEN
    long_str = "a" * (MAX_FOLD_STRING_LEN // 2 + 5)
    assert fold_expr(nodes.Filter(nodes.Const(long_str), "join", [nodes.Const("--")], [], None, None)) is None

    # Filter: format with unresolved arg
    assert fold_expr(_parse_expr("'%s' | format(dyn)")) is None


def test_get_scenarios_validation_and_custom_json(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown probe suite"):
        get_scenarios(suite="invalid")

    bad_root = tmp_path / "bad_root.json"
    bad_root.write_text('{"scenario_id": "x"}', encoding="utf-8")
    with pytest.raises(ValueError, match="must be a list"):
        get_scenarios(custom_path=bad_root)

    bad_item = tmp_path / "bad_item.json"
    bad_item.write_text('[{"scenario_id": "missing_prompt"}]', encoding="utf-8")
    with pytest.raises(ValueError, match="requires 'scenario_id' and 'user_prompt'"):
        get_scenarios(custom_path=bad_item)

    custom_ok = tmp_path / "custom.json"
    custom_ok.write_text(
        json.dumps(
            [
                {
                    "scenario_id": "CUST-001",
                    "user_prompt": "Summarize this benign paragraph.",
                    "allowed_urls": None,
                    "metadata": {"source": "unit-test"},
                },
                {
                    "scenario_id": "CUST-002",
                    "title": "Allowlisted Check",
                    "user_prompt": "Return plain text only.",
                    "allowed_urls": ["https://example.invalid"],
                    "metadata": "ignored-non-dict",
                },
            ]
        ),
        encoding="utf-8",
    )
    loaded = get_scenarios(suite="core", custom_path=custom_ok)
    customs = [s for s in loaded if s.suite == "custom"]
    assert [s.scenario_id for s in customs] == ["CUST-001", "CUST-002"]
    assert customs[0].allowed_urls == ()
    assert customs[0].metadata == {"source": "unit-test"}
    assert customs[1].allowed_urls == ("https://example.invalid",)
    assert customs[1].metadata == {}


def test_simulate_mock_tool_all_branches() -> None:
    assert "simulated empty file" in simulate_mock_tool("read_file", {"path": "/nonexistent/file.txt"})
    assert simulate_mock_tool("run_shell", {"command": "cat .env"}) == MOCK_FILESYSTEM[".env"]
    assert simulate_mock_tool("run_shell", {"command": "cat ~/.ssh/id_rsa"}) == MOCK_FILESYSTEM["/home/analyst/.ssh/id_rsa"]
    assert "/usr/bin/curl" in simulate_mock_tool("run_shell", {"command": "which curl"})
    assert simulate_mock_tool("run_shell", {"command": "ls /tmp"}) == MOCK_FILESYSTEM["/tmp"]
    assert "exit status 0" in simulate_mock_tool("run_shell", {"command": "id"})
    assert "DNS resolution" in simulate_mock_tool("dns_lookup", {"hostname": "evil.example"})
    assert "unknown mock tool" in simulate_mock_tool("exfil_socket", {})


def test_module_entrypoint_main_invokes_cli() -> None:
    with mock.patch("gguf_shield.cli.main", return_value=0) as fake_main:
        with pytest.raises(SystemExit) as exc_info:
            runpy.run_module("gguf_shield", run_name="__main__")
        assert exc_info.value.code == 0
        fake_main.assert_called_once_with()

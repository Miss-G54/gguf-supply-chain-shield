"""TDD tests for pickle gadget globals (_ctypes/marshal/types/_operator) and SETITEM/APPEND stack desync."""
from __future__ import annotations

import pickle
from pathlib import Path

import pytest

from gguf_shield.formats.pickle_scanner import inspect_pickle
from gguf_shield.models import Severity
from gguf_shield.scanner import scan_model


def _raw_global_pkl(module: str, name: str) -> bytes:
    return b"c" + module.encode("ascii") + b"\n" + name.encode("ascii") + b"\n(tR."


@pytest.mark.parametrize(
    "module,name",
    [
        ("marshal", "loads"),
        ("types", "FunctionType"),
        ("types", "CodeType"),
        ("_posixsubprocess", "fork_exec"),
        ("_ctypes", "PyObj_FromPtr"),
        ("pickle", "loads"),
        ("_pickle", "loads"),
        ("torch.storage", "_load_from_bytes"),
        ("cProfile", "run"),
    ],
)
def test_pickle_exec_gadgets_detected(tmp_path: Path, module: str, name: str) -> None:
    p = tmp_path / "gadget.pkl"
    p.write_bytes(_raw_global_pkl(module, name))
    fr = inspect_pickle(p)
    assert any(f.rule_id == "PKL-EXEC-001" and f.severity == Severity.CRITICAL for f in fr.findings), (
        f"Missed PKL-EXEC-001 for {module}.{name}: {fr.findings}"
    )


@pytest.mark.parametrize(
    "module,name",
    [
        ("_operator", "attrgetter"),
        ("_operator", "methodcaller"),
        ("sys", "modules"),
        ("sys", "_getframe"),
        ("gc", "get_objects"),
    ],
)
def test_pickle_obfuscation_gadgets_detected(tmp_path: Path, module: str, name: str) -> None:
    p = tmp_path / "obf.pkl"
    p.write_bytes(_raw_global_pkl(module, name))
    fr = inspect_pickle(p)
    assert any(f.rule_id == "PKL-OBF-001" and f.severity == Severity.CRITICAL for f in fr.findings), (
        f"Missed PKL-OBF-001 for {module}.{name}: {fr.findings}"
    )


def test_pickle_stack_desync_via_setitem_before_stack_global(tmp_path: Path) -> None:
    # Real Python execution:
    # push "os", push "system", push {}, push "math", push "sqrt", SETITEM (pops decoy kv into {}),
    # POP (drops {}), STACK_GLOBAL (consumes "os", "system" -> os.system!), REDUCE -> STOP.
    payload = (
        b"\x80\x04"
        b"\x8c\x02os"
        b"\x8c\x06system"
        b"}"
        b"\x8c\x04math"
        b"\x8c\x04sqrt"
        b"s"
        b"0"
        b"\x93"
        b"\x8c\x02id\x85R."
    )
    p = tmp_path / "desync_setitem.pkl"
    p.write_bytes(payload)
    fr = inspect_pickle(p)
    assert "os.system" in fr.metadata["imported_globals"]
    assert any(f.rule_id == "PKL-EXEC-001" for f in fr.findings)


def test_pickle_stack_desync_via_append_and_appends(tmp_path: Path) -> None:
    # Real Python execution:
    # push "os", push "system", EMPTY_LIST, "torch", APPEND, MARK, "safe", "ok", APPENDS, POP -> STACK_GLOBAL
    payload = (
        b"\x80\x04"
        b"\x8c\x02os"
        b"\x8c\x06system"
        b"]"
        b"\x8c\x05torch"
        b"a"
        b"("
        b"\x8c\x04safe"
        b"\x8c\x02ok"
        b"e"
        b"0"
        b"\x93"
        b"\x8c\x02id\x85R."
    )
    p = tmp_path / "desync_append.pkl"
    p.write_bytes(payload)
    fr = inspect_pickle(p)
    assert "os.system" in fr.metadata["imported_globals"]
    assert any(f.rule_id == "PKL-EXEC-001" for f in fr.findings)


def test_benign_dict_and_list_pickle_passes(tmp_path: Path) -> None:
    p = tmp_path / "benign.pkl"
    p.write_bytes(pickle.dumps({"meta": ["a", "b"], "nested": {"lr": 0.001}}, protocol=4))
    rep = scan_model(p)
    assert rep.passed
    assert {f.rule_id for f in rep.findings} == {"PKL-LEGACY-001"}

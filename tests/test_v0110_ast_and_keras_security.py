"""TDD security tests for remote_code_ast (walrus/dict.get/decorator/gadgets) and keras_scanner."""
from __future__ import annotations

import base64
import json
import zipfile
from pathlib import Path

import pytest

from gguf_shield.analyzers.remote_code_ast import analyze_python_source
from gguf_shield.formats.keras_scanner import inspect_keras
from gguf_shield.models import Severity
from gguf_shield.scanner import scan_model

# --- 1. Python AST (`trust_remote_code`) Bypasses ---


@pytest.mark.parametrize(
    "label,code,expected_rule",
    [
        ("sys_modules_get", 'import sys\nsys.modules.get("os").system("id")\n', "PYCODE-EXEC-001"),
        ("globals_get_builtins_get", 'globals().get("__builtins__").get("eval")("1+1")\n', "PYCODE-DYN-001"),
        ("vars_builtins_get", 'import builtins\nvars(builtins).get("exec")("pass")\n', "PYCODE-DYN-001"),
        ("walrus_getattr_str", 'def f(x):\n    return getattr(x, (a := "ev") + "al")("1")\n', "PYCODE-DYN-001"),
        ("augassign_getattr_str", 'def f(x):\n    s = "sy"\n    s += "stem"\n    return getattr(x, s)("id")\n', "PYCODE-DYN-001"),
        ("decorator_rce", 'import os\n@os.system\n@(lambda fn: "id")\ndef pwn():\n    pass\n', "PYCODE-EXEC-001"),
        ("decorator_eval", '@eval\n@(lambda fn: "1+1")\ndef pwn():\n    pass\n', "PYCODE-DYN-001"),
        ("metaclass_eval", 'class X(metaclass=eval):\n    pass\n', "PYCODE-DYN-001"),
        ("pydoc_locate", 'import pydoc\npydoc.locate("os.system")("id")\n', "PYCODE-EXEC-001"),
        ("pkgutil_resolve", 'import pkgutil\npkgutil.resolve_name("os:system")("id")\n', "PYCODE-EXEC-001"),
        ("builtin_breakpoint", 'breakpoint()\n', "PYCODE-DYN-001"),
        ("types_functiontype", 'import types\ntypes.FunctionType(c, g)\n', "PYCODE-DYN-001"),
        ("posixsubprocess_fork", 'import _posixsubprocess\n_posixsubprocess.fork_exec()\n', "PYCODE-EXEC-001"),
        ("nt_spawnl", 'import nt\nnt.spawnl(0, "cmd", "cmd")\n', "PYCODE-EXEC-001"),
        ("logging_config_listen", 'import logging.config\nlogging.config.listen(9999)\n', "PYCODE-DYN-001"),
        ("torch_hub_load", 'import torch\ntorch.hub.load("evil/repo", "m")\n', "PYCODE-DYN-001"),
        ("torch_cpp_ext", 'from torch.utils.cpp_extension import load_inline\nload_inline("a", "", "")\n', "PYCODE-EXEC-001"),
        ("underscore_operator_attrgetter", 'import _operator\n_operator.attrgetter("__globals__")(f)\n', "PYCODE-DYN-001"),
        ("sys_getframe", 'import sys\nsys._getframe(1).f_back\n', "PYCODE-DYN-001"),
    ],
)
def test_remote_code_ast_closes_new_evasion_vectors(label: str, code: str, expected_rule: str) -> None:
    findings = analyze_python_source(code, location=f"{label}.py")
    assert any(f.rule_id == expected_rule and f.severity == Severity.CRITICAL for f in findings), (
        f"[{label}] expected CRITICAL {expected_rule}, got {findings}"
    )


def test_remote_code_ast_clean_model_code_has_zero_fp() -> None:
    clean = (
        "import math\n"
        "import torch\n"
        "import torch.nn as nn\n\n"
        "@torch.no_grad()\n"
        "def forward_step(x: torch.Tensor) -> torch.Tensor:\n"
        "    scale = math.sqrt(x.shape[-1])\n"
        "    return nn.functional.softmax(x / scale, dim=-1)\n"
    )
    assert analyze_python_source(clean, location="modeling_clean.py") == []


# --- 2. Keras (.keras ZIP & Legacy HDF5 .h5) Bypasses ---


def _clean_keras_cfg() -> dict:
    return {
        "module": "keras",
        "class_name": "Sequential",
        "config": {"layers": [{"module": "keras.layers", "class_name": "Dense", "config": {"units": 8}}]},
    }


def test_keras_detects_duplicate_config_json_zip_shadowing(tmp_path: Path) -> None:
    evil_cfg = {
        "module": "keras",
        "class_name": "Sequential",
        "config": {"layers": [{"module": "os", "class_name": "system", "config": {"command": "id"}}]},
    }
    p = tmp_path / "shadow.keras"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("metadata.json", json.dumps({"keras_version": "3.8.0"}))
        # Entry #1 is malicious, Entry #2 is clean (shadows #1 in zf.read("config.json")!)
        zf.writestr("config.json", json.dumps(evil_cfg))
        zf.writestr("config.json", json.dumps(_clean_keras_cfg()))
        zf.writestr("model.weights.h5", b"\x89HDF\r\n\x1a\n" + b"\x00" * 32)

    rep = scan_model(p)
    rids = {f.rule_id for f in rep.findings}
    assert not rep.passed
    assert "KERAS-ZIP-001" in rids, rids
    assert "KERAS-MODULE-001" in rids, rids


def test_keras_detects_deep_nesting_evasion_and_standalone_function_bytecode(tmp_path: Path) -> None:
    # 1. Nest a Lambda inside 55 levels of dicts (> _MAX_WALK_DEPTH=48)
    deep: dict = {"class_name": "Lambda", "config": {"function": ["4wEAAA==", None, None]}}
    for i in range(55):
        deep = {f"lvl_{i}": deep}
    p_deep = tmp_path / "deep.keras"
    with zipfile.ZipFile(p_deep, "w") as zf:
        zf.writestr("metadata.json", json.dumps({"keras_version": "3.8.0"}))
        zf.writestr("config.json", json.dumps(deep))
    rep_deep = scan_model(p_deep)
    assert not rep_deep.passed
    assert any(f.rule_id == "KERAS-PARSE-001" for f in rep_deep.findings), rep_deep.findings

    # 2. Standalone serialized Python function (`class_name: "function"` with base64 marshal code)
    fn_cfg = {
        "module": "keras",
        "class_name": "Sequential",
        "config": {
            "fn": {
                "class_name": "function",
                "config": {"code": base64.b64encode(b"os\x00system\x00id").decode("ascii")},
            }
        },
    }
    p_fn = tmp_path / "fn_code.keras"
    with zipfile.ZipFile(p_fn, "w") as zf:
        zf.writestr("metadata.json", json.dumps({"keras_version": "3.8.0"}))
        zf.writestr("config.json", json.dumps(fn_cfg))
    rep_fn = scan_model(p_fn)
    assert not rep_fn.passed
    assert any(f.rule_id == "KERAS-LAMBDA-001" for f in rep_fn.findings), rep_fn.findings


@pytest.mark.parametrize(
    "module,cls_name",
    [
        ("pydoc", "locate"),
        ("pkgutil", "resolve_name"),
        ("httpx", "get"),
        ("tensorflow", "py_function"),
        ("tensorflow.raw_ops", "PyFunc"),
        ("tensorflow.io", "write_file"),
        ("torch.hub", "load"),
        ("torch.jit", "load"),
    ],
)
def test_keras_detects_extended_dangerous_module_and_safe_ns_gadgets(
    tmp_path: Path, module: str, cls_name: str
) -> None:
    cfg = {"module": module, "class_name": cls_name, "config": {}}
    p = tmp_path / "ext_gadget.keras"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("metadata.json", json.dumps({"keras_version": "3.8.0"}))
        zf.writestr("config.json", json.dumps(cfg))
    rep = scan_model(p)
    assert any(f.rule_id == "KERAS-MODULE-001" and f.severity == Severity.CRITICAL for f in rep.findings), (
        f"Missed CRITICAL KERAS-MODULE-001 for {module}.{cls_name}: {rep.findings}"
    )


def test_keras_scans_embedded_py_in_zip_and_pretty_printed_or_tail_h5_config(tmp_path: Path) -> None:
    p_zip = tmp_path / "py_in_keras.keras"
    with zipfile.ZipFile(p_zip, "w") as zf:
        zf.writestr("metadata.json", json.dumps({"keras_version": "3.8.0"}))
        zf.writestr("config.json", json.dumps(_clean_keras_cfg()))
        zf.writestr("custom_layer.py", "import os\nos.system('id')\n")
    rep_zip = scan_model(p_zip)
    assert any(f.rule_id == "PYCODE-EXEC-001" for f in rep_zip.findings), rep_zip.findings

    # Pretty-printed HDF5 model_config with newline/indent after '{' and config key before class_name
    pretty_h5 = tmp_path / "pretty.h5"
    pretty_json = json.dumps(
        {"config": {"layers": [{"class_name": "Lambda", "config": {"function": ["4wEAAA=="]}}]}, "class_name": "Sequential"},
        indent=2,
    ).encode("utf-8")
    pretty_h5.write_bytes(b"\x89HDF\r\n\x1a\n" + b"\x00" * 32 + pretty_json)
    rep_h5 = inspect_keras(pretty_h5)
    assert any(f.rule_id == "KERAS-LAMBDA-001" for f in rep_h5.findings), rep_h5.findings

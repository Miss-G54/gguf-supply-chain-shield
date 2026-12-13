"""Static Keras config-tree security rules (Lambda/function bytecode, CVE-2025-1550, SSRF)."""
from __future__ import annotations

import base64
import binascii
import re
from typing import Any

from gguf_shield.models import Finding, Severity

MAX_WALK_DEPTH = 48

SAFE_MODULE_PREFIXES: tuple[str, ...] = (
    "keras", "tf_keras", "tensorflow", "numpy", "torch",
    "jax", "flax", "optree", "ml_dtypes", "collections", "typing",
)

DANGEROUS_SAFE_NS_GADGETS: frozenset[tuple[str, str]] = frozenset({
    ("keras", "load_model"), ("tf_keras", "load_model"), ("tensorflow", "load_model"),
    ("keras", "deserialize_keras_object"), ("tf_keras", "deserialize_keras_object"),
    ("torch", "load"), ("torch", "_load"), ("torch", "_legacy_load"),
    ("numpy", "load"), ("numpy", "loadtxt"), ("numpy", "rundocs"),
    ("tensorflow", "gfile"), ("tensorflow", "read_file"), ("tensorflow", "write_file"),
    ("tensorflow", "readfile"), ("tensorflow", "writefile"),
    ("tensorflow", "py_function"), ("tensorflow", "numpy_function"),
    ("tensorflow", "pyfunc"), ("tensorflow", "pyfuncstateless"),
})
GETFILE_ROOTS: frozenset[str] = frozenset({"keras", "tf_keras", "tensorflow"})
URI_CONFIG_KEYS: tuple[str, ...] = ("origin", "url", "uri", "source_url", "weights_url")

DANGEROUS_MODULES: frozenset[str] = frozenset({
    "os", "posix", "nt", "subprocess", "_posixsubprocess", "builtins", "__builtin__", "sys",
    "importlib", "shutil", "socket", "urllib", "http", "requests", "httpx", "aiohttp",
    "ctypes", "_ctypes", "cffi", "marshal", "pickle", "_pickle", "dill", "cloudpickle",
    "joblib", "yaml", "runpy", "pty", "webbrowser", "pathlib", "operator", "_operator",
    "functools", "code", "codeop", "exec", "eval", "tempfile", "glob", "signal", "codecs",
    "pdb", "bdb", "timeit", "shlex", "tarfile", "zipfile", "sqlite3", "asyncio",
    "multiprocessing", "logging", "pip", "ensurepip", "venv", "distutils", "setuptools",
    "types", "xmlrpc", "ftplib", "smtplib", "pydoc", "pkgutil", "pipes", "doctest",
    "profile", "cprofile", "gc",
})

_DANGEROUS_BYTECODE_TOKENS = re.compile(
    rb"(os|posix|subprocess|system|popen|exec|eval|__import__|curl|wget|/bin/sh|bash|powershell|socket|urllib)",
    re.IGNORECASE,
)
_URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")


def _inspect_b64_bytecode_static(b64_str: str) -> str:
    """Decode base64 bytes statically (NEVER calls marshal.loads) and extract suspicious ASCII tokens."""
    try:
        raw = base64.b64decode(b64_str, validate=False)
    except (binascii.Error, ValueError):
        return ""
    hits = sorted({m.group(0).decode("ascii", errors="ignore").lower() for m in _DANGEROUS_BYTECODE_TOKENS.finditer(raw)})
    return ", ".join(hits[:8])


def _extract_lambda_b64(func_obj: Any) -> str:
    if isinstance(func_obj, list) and func_obj and isinstance(func_obj[0], str):
        return func_obj[0]
    if isinstance(func_obj, dict):
        cfg = func_obj.get("config")
        if isinstance(cfg, dict) and isinstance(cfg.get("code"), str):
            return str(cfg["code"])
        if isinstance(func_obj.get("code"), str):
            return str(func_obj["code"])
    return ""


def audit_config_node(
    node: Any,
    path_prefix: str,
    findings: list[Finding],
    depth: int = 0,
    *,
    _depth_warned: list[bool] | None = None,
) -> None:
    """Recursively audit a Keras config JSON node for Lambda bytecode, RCE gadgets, and SSRF."""
    warned = _depth_warned if _depth_warned is not None else [False]
    if depth > MAX_WALK_DEPTH:
        if not warned[0]:
            warned[0] = True
            findings.append(
                Finding(
                    rule_id="KERAS-PARSE-001",
                    severity=Severity.HIGH,
                    category="format_corruption",
                    title="Keras config nesting depth exceeded safety cap",
                    message=(
                        f"Config tree exceeded max walk depth ({MAX_WALK_DEPTH}); "
                        "excessive nesting can hide Lambda or gadget payloads."
                    ),
                    location=path_prefix,
                    evidence=f"depth>{MAX_WALK_DEPTH}",
                )
            )
        return
    if isinstance(node, list):
        for idx, item in enumerate(node):
            audit_config_node(item, f"{path_prefix}[{idx}]", findings, depth + 1, _depth_warned=warned)
        return
    if not isinstance(node, dict):
        return

    cls_name = str(node.get("class_name") or "").strip()
    module = str(node.get("module") or "").strip()
    reg_name = str(node.get("registered_name") or "").strip()
    cfg = node.get("config")

    # 1. Keras Lambda layer or standalone serialized Python function (CVE-2024-3660 / CVE-2025-9905)
    func_obj = cfg.get("function") if isinstance(cfg, dict) else node.get("function")
    b64_code = _extract_lambda_b64(func_obj) or (str(cfg.get("code") or "") if isinstance(cfg, dict) else "")
    if cls_name in ("Lambda", "__lambda__") or (cls_name == "function" and b64_code):
        tokens = _inspect_b64_bytecode_static(b64_code) if b64_code else ""
        ev = f"class_name={cls_name}; b64_len={len(b64_code)}" + (f"; bytecode_tokens=[{tokens}]" if tokens else "")
        findings.append(
            Finding(
                rule_id="KERAS-LAMBDA-001",
                severity=Severity.CRITICAL,
                category="keras_code_exec",
                title="Keras Lambda/function layer embeds executable Python bytecode",
                message="Keras Lambda/function objects deserialize arbitrary Python marshal bytecode on load (CVE-2024-3660 / CVE-2025-9905).",
                location=path_prefix,
                evidence=ev,
                remediation="Reject models containing Lambda/function bytecode or replace with standard Keras ops and safe_mode=True.",
            )
        )

    # 2. Arbitrary module gadget (CVE-2025-1550)
    if module:
        root_mod = module.split(".", 1)[0].lower()
        cls_low = cls_name.lower()
        if root_mod in DANGEROUS_MODULES or (root_mod, cls_low) in DANGEROUS_SAFE_NS_GADGETS:
            findings.append(
                Finding(
                    rule_id="KERAS-MODULE-001",
                    severity=Severity.CRITICAL,
                    category="keras_code_exec",
                    title=f"Dangerous Python module gadget in Keras config: {module}.{cls_name}",
                    message="Arbitrary non-Keras module instantiation inside config.json enables RCE on model load (CVE-2025-1550).",
                    location=path_prefix,
                    evidence=f"module={module!r}, class_name={cls_name!r}, registered_name={reg_name!r}",
                    remediation="Block untrusted .keras models referencing stdlib/system modules outside keras/tensorflow.",
                )
            )
        elif (
            (root_mod in GETFILE_ROOTS and cls_low in ("get_file", "download_file"))
            or module.lower().endswith(".get_file")
        ):
            origin = str(cfg.get("origin") or cfg.get("url") or "") if isinstance(cfg, dict) else ""
            findings.append(
                Finding(
                    rule_id="KERAS-GETFILE-001",
                    severity=Severity.HIGH,
                    category="keras_ssrf",
                    title="Keras config invokes remote file download gadget (get_file)",
                    message="Deserializing keras.utils.get_file triggers arbitrary remote download / SSRF on load (CVE-2025-8747).",
                    location=path_prefix,
                    evidence=f"module={module!r}, class_name={cls_name!r}, origin={origin!r}",
                    remediation="Reject models that invoke keras.utils.get_file or fetch external URLs during load.",
                )
            )
        elif root_mod not in SAFE_MODULE_PREFIXES:
            findings.append(
                Finding(
                    rule_id="KERAS-CUSTOM-001",
                    severity=Severity.MEDIUM,
                    category="keras_custom_object",
                    title=f"Untrusted custom module referenced in Keras config: {module}",
                    message="Model references a third-party module outside standard Keras/TF/NumPy/Torch namespaces.",
                    location=path_prefix,
                    evidence=f"module={module!r}, class_name={cls_name!r}, registered_name={reg_name!r}",
                    remediation="Verify the custom object source code before loading with custom_objects.",
                )
            )

    # 3. External URL / origin URI inside config dict
    if isinstance(cfg, dict):
        for uri_key in URI_CONFIG_KEYS:
            uri_val = cfg.get(uri_key)
            if isinstance(uri_val, str) and _URI_SCHEME_RE.match(uri_val.strip()):
                if not any(f.rule_id == "KERAS-GETFILE-001" and f.location == path_prefix for f in findings):
                    findings.append(
                        Finding(
                            rule_id="KERAS-GETFILE-001",
                            severity=Severity.HIGH,
                            category="keras_ssrf",
                            title="External origin URI embedded in Keras layer config",
                            message="Layer config embeds an external URI that may trigger network egress on model load.",
                            location=path_prefix,
                            evidence=f"{uri_key}={uri_val[:180]!r}",
                            remediation="Inspect and strip external URLs from serialized model configs.",
                        )
                    )
                break

    for key, val in node.items():
        if isinstance(val, (dict, list)):
            audit_config_node(val, f"{path_prefix}.{key}", findings, depth + 1, _depth_warned=warned)

"""Zero-execution static Keras (.keras ZIP & legacy HDF5 .h5) supply-chain scanner (stdlib only).

Detects real-world Keras model-loading RCE & SSRF vectors without importing Keras, h5py, or marshal:
  - KERAS-ZIP-001: ZIP slip path traversal inside .keras archives
  - KERAS-ZIP-002: ZIP bomb / oversized config.json decompression bomb
  - KERAS-LAMBDA-001: Lambda layers with base64 Python bytecode (CVE-2024-3660 / CVE-2025-9905)
  - KERAS-MODULE-001: Arbitrary dangerous module/class gadgets (CVE-2025-1550 safe_mode bypass)
  - KERAS-GETFILE-001: External URL fetch via keras.utils.get_file / origin URI (CVE-2025-8747)
  - KERAS-CUSTOM-001: Untrusted custom module/registered_name requiring custom_objects
  - KERAS-PARSE-001: Corrupt/malformed .keras archive or config.json
"""
from __future__ import annotations

import base64
import binascii
import json
import re
import stat
import zipfile
from pathlib import Path
from typing import Any

from gguf_shield.formats.pickle_scanner import _MAX_PKL_MEMBER_BYTES, _scan_pickle_bytes
from gguf_shield.models import Finding, FormatReport, Severity

HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
ZIP_MAGIC = b"PK\x03\x04"

_MAX_CONFIG_BYTES = 32 * 1024 * 1024  # 32 MiB
_MAX_ARCHIVE_RATIO = 100.0
_MAX_H5_SCAN_BYTES = 4 * 1024 * 1024  # 4 MiB bounded header scan for legacy .h5
_MAX_WALK_DEPTH = 48

_SAFE_MODULE_PREFIXES: tuple[str, ...] = (
    "keras", "tf_keras", "tensorflow", "numpy", "torch",
    "jax", "flax", "optree", "ml_dtypes", "collections", "typing",
)

_DANGEROUS_SAFE_NS_GADGETS: frozenset[tuple[str, str]] = frozenset({
    ("keras", "load_model"), ("tf_keras", "load_model"), ("tensorflow", "load_model"),
    ("torch", "load"), ("numpy", "load"), ("numpy", "loadtxt"),
    ("tensorflow", "gfile"), ("tensorflow", "read_file"),
})
_GETFILE_ROOTS: frozenset[str] = frozenset({"keras", "tf_keras", "tensorflow"})
_URI_CONFIG_KEYS: tuple[str, ...] = ("origin", "url", "uri", "source_url", "weights_url")
_PICKLE_ZIP_EXTS: tuple[str, ...] = (".pkl", ".pickle", ".pt", ".pth")

_DANGEROUS_MODULES: frozenset[str] = frozenset({
    "os", "posix", "nt", "subprocess", "builtins", "__builtin__", "sys", "importlib",
    "shutil", "socket", "urllib", "http", "requests", "ctypes", "marshal", "pickle",
    "_pickle", "runpy", "pty", "webbrowser", "pathlib", "operator", "functools", "code",
    "exec", "eval", "tempfile", "glob", "signal", "codecs", "pdb", "bdb", "timeit",
    "shlex", "tarfile", "zipfile", "sqlite3", "asyncio", "multiprocessing", "logging",
    "pip", "setuptools", "types", "xmlrpc",
})

_DANGEROUS_BYTECODE_TOKENS = re.compile(
    rb"(os|posix|subprocess|system|popen|exec|eval|__import__|curl|wget|/bin/sh|bash|powershell|socket|urllib)",
    re.IGNORECASE,
)
_URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_H5_MODEL_CONFIG_RE = re.compile(rb'\{"class_name"\s*:\s*"[A-Za-z0-9_]+"')


def is_keras_artifact(path: Path) -> bool:
    """Return True if path is a Keras v3 .keras ZIP or legacy Keras .h5/.hdf5 artifact."""
    suffix = path.suffix.lower()
    if suffix == ".keras":
        return True
    try:
        with path.open("rb") as fh:
            head = fh.read(8)
    except OSError:
        return False
    if suffix in (".h5", ".hdf5") and head == HDF5_MAGIC:
        return True
    if head[:4] == ZIP_MAGIC and suffix in (".keras", ".zip"):
        try:
            with zipfile.ZipFile(path, "r") as zf:
                names = set(zf.namelist())
                return "config.json" in names and ("metadata.json" in names or "model.weights.h5" in names)
        except (zipfile.BadZipFile, OSError):
            return False
    return False


def _is_zip_slip(member_name: str) -> bool:
    norm = member_name.replace("\\", "/")
    if norm.startswith("/") or re.match(r"^[A-Za-z]:/", norm):
        return True
    return ".." in norm.split("/")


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


def _audit_config_node(node: Any, path_prefix: str, findings: list[Finding], depth: int = 0) -> None:
    if depth > _MAX_WALK_DEPTH:
        return
    if isinstance(node, list):
        for idx, item in enumerate(node):
            _audit_config_node(item, f"{path_prefix}[{idx}]", findings, depth + 1)
        return
    if not isinstance(node, dict):
        return

    cls_name = str(node.get("class_name") or "").strip()
    module = str(node.get("module") or "").strip()
    reg_name = str(node.get("registered_name") or "").strip()
    cfg = node.get("config")

    # 1. Keras Lambda layer (CVE-2024-3660 / CVE-2025-9905)
    if cls_name == "Lambda" or cls_name == "__lambda__":
        func_obj = cfg.get("function") if isinstance(cfg, dict) else node.get("function")
        b64_code = _extract_lambda_b64(func_obj) or (str(cfg.get("code") or "") if isinstance(cfg, dict) else "")
        tokens = _inspect_b64_bytecode_static(b64_code) if b64_code else ""
        ev = f"class_name={cls_name}; b64_len={len(b64_code)}" + (f"; bytecode_tokens=[{tokens}]" if tokens else "")
        findings.append(
            Finding(
                rule_id="KERAS-LAMBDA-001",
                severity=Severity.CRITICAL,
                category="keras_code_exec",
                title="Keras Lambda layer embeds executable Python bytecode",
                message="Keras Lambda layers deserialize arbitrary Python marshal bytecode on load (CVE-2024-3660 / CVE-2025-9905).",
                location=path_prefix,
                evidence=ev,
                remediation="Reject models containing Lambda layers or replace with standard Keras ops and safe_mode=True.",
            )
        )

    # 2. Arbitrary module gadget (CVE-2025-1550)
    if module:
        root_mod = module.split(".", 1)[0].lower()
        cls_low = cls_name.lower()
        if root_mod in _DANGEROUS_MODULES or (root_mod, cls_low) in _DANGEROUS_SAFE_NS_GADGETS:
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
            (root_mod in _GETFILE_ROOTS and cls_low in ("get_file", "download_file"))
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
        elif root_mod not in _SAFE_MODULE_PREFIXES:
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
        for uri_key in _URI_CONFIG_KEYS:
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
            _audit_config_node(val, f"{path_prefix}.{key}", findings, depth + 1)


def _extract_h5_json_configs(path: Path) -> list[dict[str, Any]]:
    """Bounded zero-dep extraction of Keras model_config JSON objects from legacy HDF5 .h5 files."""
    with path.open("rb") as fh:
        blob = fh.read(_MAX_H5_SCAN_BYTES)
    decoder = json.JSONDecoder()
    configs: list[dict[str, Any]] = []
    pos = 0
    while len(configs) < 8:
        m = _H5_MODEL_CONFIG_RE.search(blob, pos)
        if not m:
            break
        start = m.start()
        try:
            text_slice = blob[start : min(len(blob), start + 512 * 1024)].decode("utf-8", errors="ignore")
            obj, end_rel = decoder.raw_decode(text_slice)
            if isinstance(obj, dict):
                configs.append(obj)
            pos = start + max(1, end_rel)
        except json.JSONDecodeError:
            pos = start + 1
    return configs


def inspect_keras(path: str | Path) -> FormatReport:
    """Zero-execution static security scan of a Keras .keras ZIP or legacy .h5 artifact."""
    file_path = Path(path)
    file_size = file_path.stat().st_size
    findings: list[Finding] = []
    metadata: dict[str, Any] = {}

    with file_path.open("rb") as fh:
        head = fh.read(8)

    if head == HDF5_MAGIC:
        metadata["keras.container"] = "hdf5"
        configs = _extract_h5_json_configs(file_path)
        metadata["keras.configs_found"] = len(configs)
        for idx, cfg in enumerate(configs):
            if idx == 0 and cfg.get("class_name"):
                metadata["keras.root_class"] = str(cfg["class_name"])
            _audit_config_node(cfg, f"h5:model_config[{idx}]", findings)
        return FormatReport(
            path=str(file_path),
            file_format="keras",
            format_version=str(metadata.get("keras.version") or "h5"),
            file_size=file_size,
            header_end=min(file_size, _MAX_H5_SCAN_BYTES),
            tensor_data_start=0,
            declared_data_end=file_size,
            trailing_bytes=0,
            metadata_count=len(metadata),
            metadata=metadata,
            findings=findings,
        )

    metadata["keras.container"] = "zip"
    try:
        with zipfile.ZipFile(file_path, "r") as zf:
            infos = zf.infolist()
            metadata["keras.zip_entries"] = len(infos)
            total_uncomp = 0
            total_comp = 0
            for info in infos:
                total_uncomp += info.file_size
                total_comp += max(1, info.compress_size)
                if _is_zip_slip(info.filename) or stat.S_ISLNK((info.external_attr >> 16) & 0xFFFF):
                    findings.append(
                        Finding(
                            rule_id="KERAS-ZIP-001",
                            severity=Severity.CRITICAL,
                            category="archive_traversal",
                            title="ZIP slip or symlink entry inside .keras archive",
                            message=f"Archive entry {info.filename!r} attempts traversal or symlink escape.",
                            location=f"zip:{info.filename}",
                            evidence=info.filename,
                            remediation="Reject .keras archives with symlinks, absolute, or '..' path entries.",
                        )
                    )
                    continue
                if (
                    not info.is_dir()
                    and info.filename.lower().endswith(_PICKLE_ZIP_EXTS)
                    and info.file_size <= _MAX_PKL_MEMBER_BYTES
                ):
                    pkl_findings, _, _, _ = _scan_pickle_bytes(
                        zf.read(info)[:_MAX_PKL_MEMBER_BYTES],
                        f"zip:{info.filename}",
                    )
                    findings.extend(pkl_findings)
            if total_comp > 0 and (total_uncomp / total_comp) > _MAX_ARCHIVE_RATIO and total_uncomp > _MAX_CONFIG_BYTES:
                findings.append(
                    Finding(
                        rule_id="KERAS-ZIP-002",
                        severity=Severity.HIGH,
                        category="archive_bomb",
                        title="Excessive compression ratio (ZIP bomb) in .keras archive",
                        message=f"Archive expansion ratio {total_uncomp / total_comp:.1f}x exceeds safety limit.",
                        location=file_path.name,
                        evidence=f"uncompressed={total_uncomp}, compressed={total_comp}",
                        remediation="Reject archive before extraction.",
                    )
                )

            if "metadata.json" in zf.namelist():
                mi = zf.getinfo("metadata.json")
                if mi.file_size <= 1024 * 1024:
                    try:
                        mdata = json.loads(zf.read("metadata.json").decode("utf-8", errors="replace"))
                        if isinstance(mdata, dict):
                            if mdata.get("keras_version"):
                                metadata["keras.version"] = str(mdata["keras_version"])
                            if mdata.get("date_saved"):
                                metadata["keras.date_saved"] = str(mdata["date_saved"])
                    except json.JSONDecodeError:
                        pass

            if "config.json" in zf.namelist():
                ci = zf.getinfo("config.json")
                if ci.file_size > _MAX_CONFIG_BYTES:
                    findings.append(
                        Finding(
                            rule_id="KERAS-ZIP-002",
                            severity=Severity.HIGH,
                            category="archive_bomb",
                            title="Oversized config.json inside .keras archive",
                            message=f"config.json uncompressed size ({ci.file_size} bytes) exceeds 32 MiB limit.",
                            location="zip:config.json",
                            evidence=f"size={ci.file_size}",
                            remediation="Reject oversized .keras config files.",
                        )
                    )
                else:
                    try:
                        cfg = json.loads(zf.read("config.json").decode("utf-8", errors="replace"))
                        if isinstance(cfg, dict):
                            if cfg.get("class_name"):
                                metadata["keras.root_class"] = str(cfg["class_name"])
                            _audit_config_node(cfg, "config.json", findings)
                    except json.JSONDecodeError as exc:
                        findings.append(
                            Finding(
                                rule_id="KERAS-PARSE-001",
                                severity=Severity.HIGH,
                                category="format_corruption",
                                title="Malformed config.json inside .keras archive",
                                message=f"Failed to parse config.json: {exc}",
                                location="zip:config.json",
                                evidence=str(exc),
                                remediation="Verify archive integrity before loading.",
                            )
                        )
    except (zipfile.BadZipFile, OSError) as exc:
        findings.append(
            Finding(
                rule_id="KERAS-PARSE-001",
                severity=Severity.HIGH,
                category="format_corruption",
                title="Malformed or unreadable .keras archive",
                message=f"Failed to read .keras ZIP archive: {exc}",
                location=file_path.name,
                evidence=str(exc),
                remediation="Verify archive integrity before loading.",
            )
        )

    return FormatReport(
        path=str(file_path),
        file_format="keras",
        format_version=str(metadata.get("keras.version") or "3"),
        file_size=file_size,
        header_end=file_size,
        tensor_data_start=0,
        declared_data_end=file_size,
        trailing_bytes=0,
        metadata_count=len(metadata),
        metadata=metadata,
        findings=findings,
    )

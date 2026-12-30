"""Zero-execution static Skops (.skops) supply-chain scanner (stdlib only).

Detects real-world Skops model-loading RCE & ZIP-evasion vectors without importing skops:
  - SKOPS-ZIP-001: ZIP slip, symlinks, and duplicate schema.json shadowing inside .skops archives
  - SKOPS-ZIP-002: ZIP bomb / excessive compression ratio or oversized schema.json
  - SKOPS-EMBEDDED-001: Embedded executable/script/pickle artifacts bundled inside .skops ZIP
  - SKOPS-CVE-OPERATOR-FUNC: OperatorFuncNode / operator.attrgetter/methodcaller RCE (CVE-2025-54412)
  - SKOPS-CVE-METHOD-NODE: MethodNode attribute-traversal gadget RCE (CVE-2025-54413)
  - SKOPS-CVE-CARD-OBJ: Card / arbitrary object loader hijack (CVE-2025-54886)
  - SKOPS-DANGEROUS-MODULE: Dangerous execution/network/import module referenced in schema.json
  - SKOPS-UNTRUSTED-TYPE: Non-allowlisted third-party module/class in schema.json
  - SKOPS-PARSE-001: Corrupt, missing, or over-nested schema.json (fail-closed)
"""
from __future__ import annotations

import json
import stat
import zipfile
from pathlib import Path
from typing import Any

from gguf_shield.analyzers.remote_code_ast import analyze_python_source
from gguf_shield.formats.pickle_scanner import _MAX_PKL_MEMBER_BYTES, _scan_pickle_bytes
from gguf_shield.models import Finding, FormatReport, Severity

_ZIP_MAGIC = b"PK\x03\x04"
_MAX_SCHEMA_BYTES = 32 * 1024 * 1024
_MAX_PY_BYTES = 2 * 1024 * 1024
_MAX_ARCHIVE_RATIO = 100.0
_MAX_DEPTH = 64
_MAX_NODES = 100_000

_DANGEROUS_TOP_MODULES = frozenset({
    "os", "posix", "nt", "subprocess", "sys", "importlib", "runpy", "shutil", "socket",
    "http", "urllib", "requests", "httpx", "aiohttp", "ctypes", "cffi", "pickle", "_pickle",
    "marshal", "pty", "code", "codeop", "webbrowser", "pathlib", "tempfile", "gc", "inspect",
    "types", "signal", "threading", "multiprocessing", "asyncio", "ssl", "ftplib", "smtplib",
    "xmlrpc", "pdb", "bdb", "pip", "ensurepip", "distutils", "setuptools", "venv",
})
_SAFE_BUILTIN_TYPES = frozenset({
    "int", "float", "str", "bool", "bytes", "bytearray", "complex", "list", "tuple",
    "dict", "set", "frozenset", "slice", "range", "NoneType", "object",
})
_SAFE_TOP_MODULES = frozenset({
    "sklearn", "numpy", "scipy", "pandas", "lightgbm", "xgboost", "catboost", "collections",
    "builtins", "skops", "numbers", "re", "datetime", "decimal", "fractions", "typing",
    "enum", "dataclasses", "math", "statistics", "itertools", "copyreg", "warnings",
})
_OPERATOR_DANGEROUS_FUNCS = frozenset({"attrgetter", "methodcaller", "itemgetter"})
_PICKLE_EXTS = (".pkl", ".pickle", ".pt", ".pth", ".bin")
_EXEC_EXTS = (".so", ".dll", ".dylib", ".exe", ".sh", ".bat", ".ps1")


_SKOPS_NON_EXTS = frozenset({".keras", ".npz", ".pt2", ".mar", ".whl", ".jar", ".docx", ".xlsx", ".pptx"})
_SKOPS_SCHEMA_MARKERS = (b'"__class__"', b'"__module__"', b'"__loader__"', b'"skops"')


def is_skops_artifact(path: Path) -> bool:
    """Return True if `path` is a `.skops` archive (or ZIP containing a Skops `schema.json`)."""
    suffix = path.suffix.lower()
    if suffix == ".skops":
        return True
    if suffix in _SKOPS_NON_EXTS or not path.is_file():
        return False
    try:
        with path.open("rb") as fh:
            if fh.read(4) != _ZIP_MAGIC:
                return False
        with zipfile.ZipFile(path, "r") as zf:
            for info in zf.infolist():
                norm = info.filename.replace("\\", "/").lstrip("/")
                if norm == "schema.json" or norm.endswith("/schema.json"):
                    with zf.open(info, "r") as sf:
                        sample = sf.read(65_536)
                    if any(marker in sample for marker in _SKOPS_SCHEMA_MARKERS):
                        return True
    except (OSError, zipfile.BadZipFile, zipfile.LargeZipFile, RuntimeError):
        return False
    return False


def _is_unsafe_zip_name(name: str) -> bool:
    norm = name.replace("\\", "/")
    if norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":"):
        return True
    return ".." in norm.split("/")


def _audit_schema_tree(
    node: Any,
    location: str,
    findings: list[Finding],
    seen: set[tuple[str, str]],
) -> int:
    """Iteratively audit a Skops schema.json object tree with strict depth & node caps."""
    stack: list[tuple[Any, int, str]] = [(node, 0, "$")]
    visited = 0
    while stack:
        cur, depth, jpath = stack.pop()
        visited += 1
        if visited > _MAX_NODES or depth > _MAX_DEPTH:
            key = ("SKOPS-PARSE-001", "budget")
            if key not in seen:
                seen.add(key)
                findings.append(
                    Finding(
                        rule_id="SKOPS-PARSE-001",
                        severity=Severity.HIGH,
                        category="binary_structure",
                        title="Skops schema.json exceeds safe nesting or node budget",
                        message=f"Schema traversal in `{location}` exceeded depth {_MAX_DEPTH} or {_MAX_NODES} nodes.",
                        location=location,
                        evidence=jpath[:120],
                        remediation="Reject deeply nested or oversized .skops schemas (fail-closed).",
                    )
                )
            return visited

        if isinstance(cur, list):
            for idx, item in enumerate(cur):
                stack.append((item, depth + 1, f"{jpath}[{idx}]"))
            continue
        if not isinstance(cur, dict):
            continue

        cls_name = str(cur.get("__class__") or "").strip()
        mod_name = str(cur.get("__module__") or "").strip()
        loader_name = str(cur.get("__loader__") or "").strip()
        top_mod = mod_name.split(".", 1)[0] if mod_name else ""
        fq = f"{mod_name}.{cls_name}" if mod_name and cls_name else (cls_name or mod_name)

        # CVE-2025-54412: OperatorFuncNode / operator.attrgetter / methodcaller gadget
        if loader_name == "OperatorFuncNode" or (top_mod == "operator" and cls_name in _OPERATOR_DANGEROUS_FUNCS):
            k = ("SKOPS-CVE-OPERATOR-FUNC", f"{jpath}:{fq}")
            if k not in seen:
                seen.add(k)
                findings.append(
                    Finding(
                        rule_id="SKOPS-CVE-OPERATOR-FUNC",
                        severity=Severity.CRITICAL,
                        category="supply_chain_code",
                        title=f"Skops OperatorFuncNode gadget ({fq or loader_name}) [CVE-2025-54412]",
                        message=f"Node `{jpath}` uses `{loader_name or fq}` which enables arbitrary attribute/callable chaining.",
                        location=f"{location}:{jpath}",
                        evidence=f"loader={loader_name} target={fq}"[:140],
                        remediation="Reject .skops archives containing OperatorFuncNode or operator.attrgetter/methodcaller.",
                    )
                )

        # CVE-2025-54413: MethodNode attribute-traversal gadget
        if loader_name == "MethodNode" or cls_name == "MethodNode":
            k = ("SKOPS-CVE-METHOD-NODE", f"{jpath}:{fq}")
            if k not in seen:
                seen.add(k)
                findings.append(
                    Finding(
                        rule_id="SKOPS-CVE-METHOD-NODE",
                        severity=Severity.CRITICAL,
                        category="supply_chain_code",
                        title="Skops MethodNode attribute-traversal gadget [CVE-2025-54413]",
                        message=f"Node `{jpath}` uses `MethodNode`, enabling arbitrary attribute traversal & RCE on load.",
                        location=f"{location}:{jpath}",
                        evidence=str(cur.get("content", fq))[:140],
                        remediation="Reject .skops archives containing MethodNode loaders or upgrade skops and audit manually.",
                    )
                )

        # CVE-2025-54886: Card / arbitrary object loader hijack
        if mod_name.startswith("skops.card") or (cls_name == "Card" and top_mod == "skops"):
            k = ("SKOPS-CVE-CARD-OBJ", f"{jpath}:{fq}")
            if k not in seen:
                seen.add(k)
                findings.append(
                    Finding(
                        rule_id="SKOPS-CVE-CARD-OBJ",
                        severity=Severity.CRITICAL,
                        category="supply_chain_code",
                        title=f"Skops Card object deserialization gadget ({fq}) [CVE-2025-54886]",
                        message=f"Node `{jpath}` instantiates `{fq}`, abused in CVE-2025-54886 for arbitrary code execution.",
                        location=f"{location}:{jpath}",
                        evidence=fq[:140],
                        remediation="Do not load .skops archives embedding skops.card.Card objects.",
                    )
                )

        # Dangerous execution/network/import modules or unsafe builtins
        is_unsafe_builtin = top_mod == "builtins" and cls_name and cls_name not in _SAFE_BUILTIN_TYPES
        if top_mod in _DANGEROUS_TOP_MODULES or is_unsafe_builtin:
            k = ("SKOPS-DANGEROUS-MODULE", fq)
            if k not in seen:
                seen.add(k)
                findings.append(
                    Finding(
                        rule_id="SKOPS-DANGEROUS-MODULE",
                        severity=Severity.CRITICAL,
                        category="supply_chain_code",
                        title=f"Dangerous module/callable in Skops schema ({fq})",
                        message=f"Schema node `{jpath}` references dangerous execution/IO callable `{fq}`.",
                        location=f"{location}:{jpath}",
                        evidence=fq[:140],
                        remediation="Quarantine this .skops archive; legitimate sklearn models never reference OS/subprocess/eval.",
                    )
                )
        elif top_mod and top_mod not in _SAFE_TOP_MODULES and top_mod != "operator":
            k = ("SKOPS-UNTRUSTED-TYPE", fq)
            if k not in seen:
                seen.add(k)
                findings.append(
                    Finding(
                        rule_id="SKOPS-UNTRUSTED-TYPE",
                        severity=Severity.HIGH,
                        category="supply_chain_code",
                        title=f"Untrusted third-party type in Skops schema ({fq})",
                        message=f"Schema node `{jpath}` loads non-standard module `{mod_name}` (`{cls_name}`).",
                        location=f"{location}:{jpath}",
                        evidence=fq[:140],
                        remediation="Inspect custom module provenance and avoid blind `get_untrusted_types()` approval.",
                    )
                )

        for child_k, child_v in cur.items():
            if isinstance(child_v, (dict, list)):
                stack.append((child_v, depth + 1, f"{jpath}.{child_k}"))
    return visited


def inspect_skops(path: str | Path, *, display_location: str | None = None) -> FormatReport:
    """Inspect a `.skops` ZIP archive statically without executing any loader."""
    file_path = Path(path)
    loc = display_location or file_path.name
    file_size = file_path.stat().st_size
    findings: list[Finding] = []
    seen_rules: set[tuple[str, str]] = set()
    schema_count = 0
    nodes_scanned = 0

    try:
        with zipfile.ZipFile(file_path, "r") as zf:
            infos = zf.infolist()
            name_counts: dict[str, int] = {}
            for info in infos:
                name_counts[info.filename] = name_counts.get(info.filename, 0) + 1
                is_symlink = stat.S_ISLNK((info.external_attr >> 16) & 0xFFFF)
                if _is_unsafe_zip_name(info.filename) or is_symlink:
                    findings.append(
                        Finding(
                            rule_id="SKOPS-ZIP-001",
                            severity=Severity.CRITICAL,
                            category="binary_structure",
                            title=f"Unsafe ZIP member in Skops archive ({info.filename})",
                            message=f"Archive `{loc}` contains path-traversal or symlink entry `{info.filename}`.",
                            location=f"{loc}:{info.filename}",
                            evidence=info.filename[:140],
                            remediation="Reject .skops archives with path traversal or symlink entries.",
                        )
                    )
                if info.compress_size > 0 and (info.file_size / info.compress_size) > _MAX_ARCHIVE_RATIO and info.file_size > 1_000_000:
                    findings.append(
                        Finding(
                            rule_id="SKOPS-ZIP-002",
                            severity=Severity.HIGH,
                            category="binary_structure",
                            title=f"Suspicious ZIP compression ratio ({info.filename})",
                            message=f"Entry `{info.filename}` expands {info.file_size / info.compress_size:.1f}x.",
                            location=f"{loc}:{info.filename}",
                            evidence=f"{info.compress_size} -> {info.file_size} B",
                            remediation="Reject potential ZIP bomb .skops archives.",
                        )
                    )

            for dup_name, cnt in sorted(name_counts.items()):
                if cnt > 1:
                    findings.append(
                        Finding(
                            rule_id="SKOPS-ZIP-001",
                            severity=Severity.CRITICAL,
                            category="binary_structure",
                            title=f"Duplicate ZIP entry shadowing ({dup_name} x{cnt})",
                            message=f"Archive `{loc}` defines `{dup_name}` {cnt} times to evade static inspection.",
                            location=f"{loc}:{dup_name}",
                            evidence=f"{dup_name} count={cnt}",
                            remediation="Reject archives containing duplicate ZIP members.",
                        )
                    )

            for info in infos:
                low = info.filename.lower()
                if info.filename == "schema.json" or low.endswith("/schema.json"):
                    schema_count += 1
                    if info.file_size > _MAX_SCHEMA_BYTES:
                        findings.append(
                            Finding(
                                rule_id="SKOPS-ZIP-002",
                                severity=Severity.HIGH,
                                category="binary_structure",
                                title="Oversized Skops schema.json",
                                message=f"`{info.filename}` exceeds {_MAX_SCHEMA_BYTES} bytes.",
                                location=f"{loc}:{info.filename}",
                                evidence=f"{info.file_size} bytes",
                            )
                        )
                        continue
                    try:
                        raw = zf.read(info)
                        parsed = json.loads(raw.decode("utf-8"))
                        nodes_scanned += _audit_schema_tree(parsed, f"{loc}:{info.filename}", findings, seen_rules)
                    except (OSError, UnicodeDecodeError, json.JSONDecodeError, zipfile.BadZipFile) as exc:
                        findings.append(
                            Finding(
                                rule_id="SKOPS-PARSE-001",
                                severity=Severity.HIGH,
                                category="binary_structure",
                                title="Malformed Skops schema.json (fail-closed)",
                                message=f"Failed to parse `{info.filename}` in `{loc}`: {exc}",
                                location=f"{loc}:{info.filename}",
                                evidence=str(exc)[:140],
                            )
                        )
                elif low.endswith(".py"):
                    findings.append(
                        Finding(
                            rule_id="SKOPS-EMBEDDED-001",
                            severity=Severity.CRITICAL,
                            category="supply_chain_code",
                            title=f"Embedded Python script inside Skops archive ({info.filename})",
                            message=f"Skops archive `{loc}` bundles unexpected Python file `{info.filename}`.",
                            location=f"{loc}:{info.filename}",
                            evidence=info.filename[:140],
                        )
                    )
                    if info.file_size <= _MAX_PY_BYTES:
                        src = zf.read(info).decode("utf-8", errors="replace")
                        findings.extend(analyze_python_source(src, location=f"{loc}:{info.filename}"))
                elif low.endswith(_PICKLE_EXTS):
                    findings.append(
                        Finding(
                            rule_id="SKOPS-EMBEDDED-001",
                            severity=Severity.CRITICAL,
                            category="supply_chain_code",
                            title=f"Embedded pickle/PyTorch payload inside Skops archive ({info.filename})",
                            message=f"Skops archive `{loc}` embeds unsafe pickle artifact `{info.filename}`.",
                            location=f"{loc}:{info.filename}",
                            evidence=info.filename[:140],
                        )
                    )
                    if info.file_size <= _MAX_PKL_MEMBER_BYTES:
                        pkl_findings, _, _, _ = _scan_pickle_bytes(
                            zf.read(info), f"{loc}:{info.filename}"
                        )
                        findings.extend(pkl_findings)
                elif low.endswith(_EXEC_EXTS):
                    findings.append(
                        Finding(
                            rule_id="SKOPS-EMBEDDED-001",
                            severity=Severity.CRITICAL,
                            category="supply_chain_code",
                            title=f"Embedded native/script executable inside Skops archive ({info.filename})",
                            message=f"Skops archive `{loc}` contains executable member `{info.filename}`.",
                            location=f"{loc}:{info.filename}",
                            evidence=info.filename[:140],
                        )
                    )
    except (OSError, zipfile.BadZipFile) as exc:
        findings.append(
            Finding(
                rule_id="SKOPS-PARSE-001",
                severity=Severity.HIGH,
                category="binary_structure",
                title="Invalid or corrupt Skops ZIP archive (fail-closed)",
                message=f"Cannot open `{loc}` as ZIP: {exc}",
                location=loc,
                evidence=str(exc)[:140],
            )
        )

    if schema_count == 0 and not any(f.rule_id == "SKOPS-PARSE-001" for f in findings):
        findings.append(
            Finding(
                rule_id="SKOPS-PARSE-001",
                severity=Severity.HIGH,
                category="binary_structure",
                title="Skops archive missing schema.json (fail-closed)",
                message=f"Archive `{loc}` contains no `schema.json`.",
                location=loc,
                evidence="missing schema.json",
            )
        )

    return FormatReport(
        path=str(file_path),
        file_format="skops",
        format_version="1",
        file_size=file_size,
        header_end=0,
        tensor_data_start=0,
        declared_data_end=file_size,
        trailing_bytes=0,
        alignment=1,
        tensor_count=0,
        metadata_count=nodes_scanned,
        metadata={"schema_entries": schema_count, "nodes_scanned": nodes_scanned},
        chat_templates={},
        findings=findings,
    )

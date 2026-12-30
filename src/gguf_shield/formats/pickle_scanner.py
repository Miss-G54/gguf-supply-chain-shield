"""Zero-execution static Pickle & PyTorch archive bytecode scanner.

Uses Python stdlib `pickletools.genops()` and `zipfile` ONLY — never imports or
unpickles untrusted weights. Supports raw multi-stream pickles (protocols 0..5),
prepended pickle+ZIP polyglots, and ZIP-wrapped PyTorch/TorchScript checkpoints.
"""
from __future__ import annotations

import io
import pickletools
import zipfile
from pathlib import Path
from typing import Any

from gguf_shield.formats.pickle_rules import classify_global
from gguf_shield.formats.pickle_zip import (
    MAX_PKL_MEMBER_BYTES,
    MAX_ZIP_MEMBERS,
    MAX_ZIP_RATIO,
    inspect_zip_archive,
    is_unsafe_zip_member,
    is_zip_with_pickle,
)
from gguf_shield.models import Finding, FormatReport, Severity

_STRICT_PICKLE_EXTS = frozenset({".pkl", ".pickle", ".pt", ".pth", ".pt2", ".ckpt", ".joblib", ".dill", ".cloudpickle", ".mar"})
PICKLE_EXTENSIONS = _STRICT_PICKLE_EXTS | {".bin"}
_NON_PICKLE_EXTS = frozenset({
    ".gguf", ".safetensors", ".onnx", ".keras", ".h5", ".hdf5", ".npy", ".npz", ".skops", ".pb",
    ".json", ".txt", ".md", ".yaml", ".yml", ".toml", ".py", ".jinja", ".jinja2", ".j2",
    ".html", ".css", ".js", ".ts", ".csv", ".tsv", ".xml", ".cfg", ".ini", ".lock",
    ".sh", ".bat", ".ps1", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".pdf",
    ".wav", ".mp3", ".mp4", ".gz", ".tar", ".bz2", ".xz", ".zst", ".7z",
})
_MAX_FINDINGS_PER_FILE = 64
_DEFAULT_MAX_OPCODES = 500_000

_MARK = object()
_UNKNOWN = object()

_STR_OPS = frozenset({
    "SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "STRING",
    "SHORT_BINSTRING", "BINSTRING",
})
_PUSH_UNKNOWN_OPS = frozenset({
    "BINBYTES", "SHORT_BINBYTES", "BINBYTES8", "BYTEARRAY8", "INT", "BININT", "BININT1", "BININT2",
    "LONG", "LONG1", "LONG4", "FLOAT", "BINFLOAT", "NONE", "NEWTRUE", "NEWFALSE",
    "EMPTY_TUPLE", "EMPTY_LIST", "EMPTY_DICT", "EMPTY_SET", "EMPTY_FROZENSET", "PERSID",
})

_MAX_PKL_MEMBER_BYTES = MAX_PKL_MEMBER_BYTES
_MAX_ZIP_MEMBERS = MAX_ZIP_MEMBERS
_MAX_ZIP_RATIO = MAX_ZIP_RATIO
_is_unsafe_zip_member = is_unsafe_zip_member


def _looks_like_raw_pickle_bytes(head: bytes, *, strict_bin: bool) -> bool:
    """Validate whether leading bytes are a raw pickle stream (protocols 2..5, or proto 0 for `.bin`)."""
    if len(head) >= 2 and head[0] == 0x80 and 2 <= head[1] <= 5:
        if strict_bin:
            return True
        if len(head) < 3:
            return False
        op_count = 0
        reached_stop = False
        try:
            for op, _, _ in pickletools.genops(io.BytesIO(head)):
                op_count += 1
                if op.name == "STOP":
                    reached_stop = True
                    break
                if op_count >= 32:
                    break
        except ValueError as exc:
            msg = str(exc).lower()
            return op_count >= 3 and any(w in msg for w in ("exhausted", "expected", "short", "truncated"))
        except Exception:  # noqa: BLE001
            return False
        return reached_stop or op_count >= 3
    if strict_bin and head.startswith((b"c", b"(", b"}", b"]")) and b"." in head:
        try:
            ops = list(pickletools.genops(io.BytesIO(head)))
            return bool(ops) and ops[-1][0].name == "STOP"
        except Exception:  # noqa: BLE001
            return False
    return False


def is_pickle_artifact(path: Path) -> bool:
    """Return True if path is a raw pickle or PyTorch ZIP checkpoint (including spoofed extensions)."""
    suffix = path.suffix.lower()
    if suffix in _STRICT_PICKLE_EXTS:
        return True
    if suffix in _NON_PICKLE_EXTS:
        return False
    if is_zip_with_pickle(path):
        return True
    try:
        with path.open("rb") as fh:
            head = fh.read(4096)
    except OSError:
        return False
    return _looks_like_raw_pickle_bytes(head, strict_bin=(suffix in PICKLE_EXTENSIONS))


def _pop_to_mark(stack: list[Any]) -> None:
    while stack:
        if stack.pop() is _MARK:
            return


def _scan_pickle_bytes(
    data: bytes,
    location_prefix: str,
    *,
    max_opcodes: int = _DEFAULT_MAX_OPCODES,
) -> tuple[list[Finding], list[str], int, int]:
    """Statically emulate pickle stack/memo across all concatenated streams."""
    findings: list[Finding] = []
    seen_keys: set[tuple[str, str]] = set()
    imported: list[str] = []
    imported_seen: set[str] = set()
    fh = io.BytesIO(data)
    total_len = len(data)
    stream_count = 0
    max_proto = 0
    op_count = 0
    cap_hit = False

    def _add(f: Finding) -> None:
        key = (f.rule_id, f.evidence)
        if key not in seen_keys and len(findings) < _MAX_FINDINGS_PER_FILE:
            seen_keys.add(key)
            findings.append(f)

    while fh.tell() < total_len and not cap_hit:
        start_pos = fh.tell()
        stack: list[Any] = []
        memo: dict[int, Any] = {}
        saw_stop = False
        try:
            for op, arg, pos in pickletools.genops(fh):
                op_count += 1
                if op_count > max_opcodes:
                    cap_hit = True
                    _add(
                        Finding(
                            rule_id="PKL-MALFORMED-001",
                            severity=Severity.HIGH,
                            category="binary_structure",
                            title="Pickle opcode count exceeded safety cap",
                            message=(
                                f"Pickle stream exceeded safety opcode budget ({max_opcodes} opcodes); "
                                "possible CPU DoS or obfuscated bytecode flood."
                            ),
                            location=f"{location_prefix}@0x{pos:x}",
                            evidence=f"opcodes>{max_opcodes}",
                        )
                    )
                    break
                name = op.name
                loc = f"{location_prefix}@0x{pos:x}"
                if name == "PROTO" and isinstance(arg, int):
                    max_proto = max(max_proto, arg)
                elif name in _STR_OPS:
                    stack.append(arg if isinstance(arg, str) else _UNKNOWN)
                elif name in _PUSH_UNKNOWN_OPS:
                    stack.append(_UNKNOWN)
                elif name == "MARK":
                    stack.append(_MARK)
                elif name == "POP":
                    if stack:
                        stack.pop()
                elif name == "POP_MARK":
                    _pop_to_mark(stack)
                elif name == "DUP":
                    stack.append(stack[-1] if stack else _UNKNOWN)
                elif name in ("PUT", "BINPUT", "LONG_BINPUT"):
                    if stack and isinstance(arg, int):
                        memo[arg] = stack[-1]
                elif name == "MEMOIZE":
                    if stack:
                        memo[len(memo)] = stack[-1]
                elif name in ("GET", "BINGET", "LONG_BINGET"):
                    stack.append(memo.get(arg, _UNKNOWN) if isinstance(arg, int) else _UNKNOWN)
                elif name in ("GLOBAL", "INST"):
                    if isinstance(arg, str) and " " in arg:
                        mod, sym = arg.split(" ", 1)
                        fqn = f"{mod}.{sym}"
                        if fqn not in imported_seen:
                            imported_seen.add(fqn)
                            imported.append(fqn)
                        hit = classify_global(mod, sym, loc)
                        if hit:
                            _add(hit)
                    if name == "INST":
                        _pop_to_mark(stack)
                    stack.append(_UNKNOWN)
                elif name == "STACK_GLOBAL":
                    sym = stack.pop() if stack else _UNKNOWN
                    mod = stack.pop() if stack else _UNKNOWN
                    if isinstance(mod, str) and isinstance(sym, str):
                        fqn = f"{mod}.{sym}"
                        if fqn not in imported_seen:
                            imported_seen.add(fqn)
                            imported.append(fqn)
                        hit = classify_global(mod, sym, loc)
                        if hit:
                            _add(hit)
                    else:
                        _add(
                            Finding(
                                rule_id="PKL-OBF-001",
                                severity=Severity.CRITICAL,
                                category="pickle_obfuscation",
                                title="Unresolved dynamic STACK_GLOBAL opcode in pickle",
                                message="STACK_GLOBAL consumed non-literal or obfuscated stack operands.",
                                location=loc,
                                evidence="STACK_GLOBAL(<dynamic>, <dynamic>)",
                                remediation="Reject obfuscated pickle bytecode that hides imported callables.",
                            )
                        )
                    stack.append(_UNKNOWN)
                elif name in ("EXT1", "EXT2", "EXT4"):
                    _add(
                        Finding(
                            rule_id="PKL-OBF-001",
                            severity=Severity.CRITICAL,
                            category="pickle_obfuscation",
                            title=f"Extension registry lookup ({name}) in pickle",
                            message=f"Opcode `{name}` resolves globals via `copyreg._extension_registry`.",
                            location=loc,
                            evidence=f"{name}({arg})",
                            remediation="Reject pickle streams using indirect copyreg extension opcodes.",
                        )
                    )
                    stack.append(_UNKNOWN)
                elif name in ("TUPLE", "LIST", "DICT", "OBJ", "FROZENSET"):
                    _pop_to_mark(stack)
                    stack.append(_UNKNOWN)
                elif name in ("APPENDS", "SETITEMS", "ADDITEMS"):
                    _pop_to_mark(stack)
                elif name == "APPEND":
                    if stack:
                        stack.pop()
                elif name == "SETITEM":
                    for _ in range(min(2, len(stack))):
                        stack.pop()
                elif name == "TUPLE1":
                    if stack:
                        stack.pop()
                    stack.append(_UNKNOWN)
                elif name in ("TUPLE2", "REDUCE", "NEWOBJ", "BUILD", "BINPERSID"):
                    for _ in range(min(2, len(stack))):
                        stack.pop()
                    stack.append(_UNKNOWN)
                elif name in ("TUPLE3", "NEWOBJ_EX"):
                    for _ in range(min(3, len(stack))):
                        stack.pop()
                    stack.append(_UNKNOWN)
                elif name == "STOP":
                    saw_stop = True
                    stream_count += 1
                    break
        except Exception as exc:  # noqa: BLE001
            _add(
                Finding(
                    rule_id="PKL-MALFORMED-001",
                    severity=Severity.HIGH,
                    category="binary_structure",
                    title="Malformed or unparseable pickle bytecode stream",
                    message=f"Static pickle disassembly failed at offset 0x{start_pos:x}: {exc}",
                    location=f"{location_prefix}@0x{start_pos:x}",
                    evidence=str(exc)[:120],
                    remediation="Do not unpickle malformed streams; parser differentials can hide executable payloads.",
                )
            )
            break
        if cap_hit:
            break
        if not saw_stop:
            _add(
                Finding(
                    rule_id="PKL-MALFORMED-001",
                    severity=Severity.HIGH,
                    category="binary_structure",
                    title="Truncated pickle stream missing STOP opcode",
                    message=f"Pickle stream starting at 0x{start_pos:x} ended without a STOP opcode.",
                    location=f"{location_prefix}@0x{start_pos:x}",
                    evidence="missing STOP",
                )
            )
            break
        if fh.tell() <= start_pos:
            break

    return findings, imported, stream_count, max_proto


def inspect_pickle(path: str | Path, *, display_location: str | None = None) -> FormatReport:
    """Inspect a raw pickle or ZIP-wrapped PyTorch checkpoint without executing any code."""
    file_path = Path(path)
    loc_label = display_location or file_path.name
    file_size = file_path.stat().st_size
    findings: list[Finding] = []
    imported_all: list[str] = []
    pickle_members: list[str] = []
    fmt = "pickle"

    if zipfile.is_zipfile(file_path):
        fmt = "pytorch-zip"
        stream_count, max_proto = inspect_zip_archive(
            file_path, loc_label, findings, imported_all, pickle_members, _scan_pickle_bytes
        )
    else:
        if file_size > MAX_PKL_MEMBER_BYTES:
            findings.append(
                Finding(
                    rule_id="PKL-OVERSIZE-001",
                    severity=Severity.HIGH,
                    category="binary_structure",
                    title=f"Oversized raw pickle truncated at 32 MiB scan cap ({loc_label})",
                    message=(
                        f"{loc_label} is {file_size} bytes (> {MAX_PKL_MEMBER_BYTES}); trailing "
                        "bytes past the scan cap could hide secondary pickle streams."
                    ),
                    location=loc_label,
                    evidence=f"size={file_size}",
                )
            )
            with file_path.open("rb") as fh:
                raw = fh.read(MAX_PKL_MEMBER_BYTES)
        else:
            raw = file_path.read_bytes()
        sub_f, sub_imp, stream_count, max_proto = _scan_pickle_bytes(raw, loc_label)
        findings.extend(sub_f)
        imported_all.extend(sub_imp)

    is_modern_pkg = file_path.suffix.lower() in (".pt2", ".mar") and fmt == "pytorch-zip"
    if not is_modern_pkg or pickle_members:
        findings.append(
            Finding(
                rule_id="PKL-LEGACY-001",
                severity=Severity.MEDIUM,
                category="supply_chain_format",
                title=f"Unsafe legacy pickle weight format ({loc_label})",
                message=(
                    f"{loc_label} uses Python pickle serialization (`{fmt}`), which executes arbitrary "
                    "object constructors during deserialization."
                ),
                location=loc_label,
                evidence=f"format={fmt},streams={stream_count},globals={len(set(imported_all))}",
                remediation="Migrate weights to zero-execution Safetensors or GGUF format.",
            )
        )

    return FormatReport(
        path=str(file_path),
        file_format=fmt,
        format_version=str(max_proto),
        file_size=file_size,
        header_end=0,
        tensor_data_start=0,
        declared_data_end=file_size,
        trailing_bytes=0,
        alignment=1,
        tensor_count=0,
        metadata_count=len(set(imported_all)),
        metadata={
            "pickle_members": pickle_members,
            "imported_globals": sorted(set(imported_all)),
            "stream_count": stream_count,
        },
        findings=findings,
    )

"""Zero-execution static Pickle & PyTorch archive bytecode scanner.

Uses Python stdlib `pickletools.genops()` and `zipfile` ONLY — never imports or
unpickles untrusted weights. Supports raw multi-stream pickles (protocols 0..5)
and ZIP-wrapped PyTorch checkpoints (`.pt`, `.pth`, `.bin`, `.ckpt`).
"""
from __future__ import annotations

import io
import pickletools
import zipfile
from pathlib import Path
from typing import Any

from gguf_shield.models import Finding, FormatReport, Severity

PICKLE_EXTENSIONS = frozenset({".pkl", ".pickle", ".pt", ".pth", ".bin", ".ckpt", ".joblib", ".dill"})
_STRICT_PICKLE_EXTS = frozenset({".pkl", ".pickle", ".pt", ".pth", ".ckpt", ".joblib", ".dill"})
_MAX_PKL_MEMBER_BYTES = 32 * 1024 * 1024
_MAX_ZIP_MEMBERS = 2048
_MAX_ZIP_RATIO = 100.0
_MAX_FINDINGS_PER_FILE = 64

_MARK = object()
_UNKNOWN = object()

_EXEC_EXACT = frozenset({
    "os.system", "os.popen", "posix.system", "posix.popen", "nt.system", "nt.popen",
    "builtins.eval", "builtins.exec", "builtins.compile", "builtins.__import__",
    "__builtin__.eval", "__builtin__.exec", "__builtin__.compile", "__builtin__.__import__",
    "importlib.import_module", "pty.spawn", "shutil.rmtree", "webbrowser.open", "pip.main",
    "torch.hub.load", "torch.load", "torch.serialization._load", "torch.storage._load_from_bytes",
    "marshal.loads", "types.FunctionType", "types.CodeType",
    "pickle.loads", "pickle.load", "_pickle.loads", "_pickle.load",
    "dill.loads", "dill.load", "cloudpickle.loads", "joblib.load",
    "timeit.timeit", "doctest.debug_script", "pdb.run", "pdb.runctx", "pdb.runcall",
    "profile.run", "profile.runctx", "cProfile.run", "cProfile.runctx",
    "code.InteractiveInterpreter", "code.InteractiveConsole", "code.compile_command",
    "uuid._get_command_stdout",
})
_EXEC_PREFIXES = (
    "subprocess.", "_posixsubprocess.", "runpy.", "commands.", "ctypes.", "_ctypes.", "cffi.",
    "os.exec", "os.spawn", "os.fork", "posix.exec", "posix.spawn", "pip._internal.",
    "asyncio.create_subprocess", "multiprocessing.", "bdb.",
)
_NET_PREFIXES = (
    "socket.", "urllib.", "http.client.", "requests.", "httpx.", "aiohttp.",
    "ftplib.", "smtplib.", "xmlrpc.", "ssl.",
)
_OBF_EXACT = frozenset({
    "builtins.getattr", "__builtin__.getattr",
    "operator.attrgetter", "operator.methodcaller",
    "_operator.attrgetter", "_operator.methodcaller",
    "sys.modules", "sys._getframe", "gc.get_objects",
})
_STR_OPS = frozenset({
    "SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "STRING",
    "SHORT_BINSTRING", "BINSTRING",
})
_PUSH_UNKNOWN_OPS = frozenset({
    "BINBYTES", "SHORT_BINBYTES", "BINBYTES8", "BYTEARRAY8", "INT", "BININT", "BININT1", "BININT2",
    "LONG", "LONG1", "LONG4", "FLOAT", "BINFLOAT", "NONE", "NEWTRUE", "NEWFALSE",
    "EMPTY_TUPLE", "EMPTY_LIST", "EMPTY_DICT", "EMPTY_SET", "EMPTY_FROZENSET", "PERSID",
})


def _is_zip_with_pickle(path: Path) -> bool:
    if not zipfile.is_zipfile(path):
        return False
    try:
        with zipfile.ZipFile(path, "r") as zf:
            return any(n.lower().endswith(".pkl") for n in zf.namelist()[:_MAX_ZIP_MEMBERS])
    except (OSError, zipfile.BadZipFile):
        return False


def is_pickle_artifact(path: Path) -> bool:
    """Return True if path is a raw pickle or PyTorch ZIP checkpoint."""
    suffix = path.suffix.lower()
    if suffix in _STRICT_PICKLE_EXTS:
        return True
    if suffix != ".bin":
        return False
    if _is_zip_with_pickle(path):
        return True
    try:
        with path.open("rb") as fh:
            head = fh.read(4096)
    except OSError:
        return False
    if len(head) >= 2 and head[0] == 0x80 and 2 <= head[1] <= 5:
        return True
    if head.startswith((b"c", b"(", b"}", b"]")) and b"." in head:
        try:
            ops = list(pickletools.genops(io.BytesIO(head)))
            return bool(ops) and ops[-1][0].name == "STOP"
        except Exception:  # noqa: BLE001
            return False
    return False


def _classify_global(module: str, name: str, loc: str) -> Finding | None:
    fqn = f"{module}.{name}"
    if fqn in _EXEC_EXACT or any(fqn.startswith(p) for p in _EXEC_PREFIXES):
        return Finding(
            rule_id="PKL-EXEC-001",
            severity=Severity.CRITICAL,
            category="pickle_rce",
            title=f"Arbitrary code execution global in pickle ({fqn})",
            message=f"Pickle stream imports dangerous callable `{fqn}`, enabling RCE on `pickle.load`/`torch.load`.",
            location=loc,
            evidence=fqn,
            remediation="Do not load this file with pickle/torch.load; convert trusted weights to Safetensors or GGUF.",
        )
    if any(fqn.startswith(p) for p in _NET_PREFIXES):
        return Finding(
            rule_id="PKL-NET-001",
            severity=Severity.CRITICAL,
            category="pickle_network",
            title=f"Network egress global in pickle ({fqn})",
            message=f"Pickle stream imports network primitive `{fqn}`, indicating potential exfiltration or C2 dropper.",
            location=loc,
            evidence=fqn,
            remediation="Quarantine this artifact and reject pickle weights that invoke network modules.",
        )
    if fqn in _OBF_EXACT:
        return Finding(
            rule_id="PKL-OBF-001",
            severity=Severity.CRITICAL,
            category="pickle_obfuscation",
            title=f"Dynamic attribute/gadget resolution in pickle ({fqn})",
            message=f"Pickle stream imports `{fqn}`, commonly used to bypass static global allowlists via gadget chaining.",
            location=loc,
            evidence=fqn,
            remediation="Reject obfuscated pickle streams and prefer Safetensors/GGUF weight formats.",
        )
    return None


def _pop_to_mark(stack: list[Any]) -> None:
    while stack:
        if stack.pop() is _MARK:
            return


def _scan_pickle_bytes(
    data: bytes,
    location_prefix: str,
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

    def _add(f: Finding) -> None:
        key = (f.rule_id, f.evidence)
        if key not in seen_keys and len(findings) < _MAX_FINDINGS_PER_FILE:
            seen_keys.add(key)
            findings.append(f)

    while fh.tell() < total_len:
        start_pos = fh.tell()
        stack: list[Any] = []
        memo: dict[int, Any] = {}
        saw_stop = False
        try:
            for op, arg, pos in pickletools.genops(fh):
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
                        hit = _classify_global(mod, sym, loc)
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
                        hit = _classify_global(mod, sym, loc)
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


def _is_unsafe_zip_member(member: str) -> bool:
    norm = member.replace("\\", "/")
    if norm.startswith("/") or ".." in norm.split("/"):
        return True
    return len(norm) >= 2 and norm[1] == ":"


def inspect_pickle(path: str | Path, *, display_location: str | None = None) -> FormatReport:
    """Inspect a raw pickle or ZIP-wrapped PyTorch checkpoint without executing any code."""
    file_path = Path(path)
    loc_label = display_location or file_path.name
    file_size = file_path.stat().st_size
    findings: list[Finding] = []
    imported_all: list[str] = []
    pickle_members: list[str] = []
    stream_count = 0
    max_proto = 0
    fmt = "pickle"

    if zipfile.is_zipfile(file_path):
        fmt = "pytorch-zip"
        try:
            with zipfile.ZipFile(file_path, "r") as zf:
                infos = zf.infolist()
                if len(infos) > _MAX_ZIP_MEMBERS:
                    findings.append(
                        Finding(
                            rule_id="PKL-ZIP-BOMB",
                            severity=Severity.HIGH,
                            category="binary_structure",
                            title="Excessive member count in PyTorch ZIP archive",
                            message=f"{loc_label} contains {len(infos)} ZIP entries (cap: {_MAX_ZIP_MEMBERS}).",
                            location=loc_label,
                            evidence=f"members={len(infos)}",
                        )
                    )
                    infos = infos[:_MAX_ZIP_MEMBERS]
                for info in infos:
                    if _is_unsafe_zip_member(info.filename):
                        findings.append(
                            Finding(
                                rule_id="PKL-ZIP-SLIP",
                                severity=Severity.CRITICAL,
                                category="binary_structure",
                                title="Path traversal entry inside PyTorch ZIP archive",
                                message=f"ZIP member `{info.filename}` escapes extraction root.",
                                location=f"{loc_label}:{info.filename}",
                                evidence=info.filename[:120],
                                remediation="Reject archives containing `..` or absolute member paths.",
                            )
                        )
                    if not info.filename.lower().endswith(".pkl"):
                        continue
                    pickle_members.append(info.filename)
                    ratio = (info.file_size / info.compress_size) if info.compress_size > 0 else 0.0
                    if info.file_size > _MAX_PKL_MEMBER_BYTES or (
                        info.file_size > 1_048_576 and ratio > _MAX_ZIP_RATIO
                    ):
                        findings.append(
                            Finding(
                                rule_id="PKL-ZIP-BOMB",
                                severity=Severity.HIGH,
                                category="binary_structure",
                                title="Oversized or high-ratio pickle member in ZIP archive",
                                message=(
                                    f"Member `{info.filename}` expands to {info.file_size} bytes "
                                    f"(ratio {ratio:.1f}x), exceeding safety limits."
                                ),
                                location=f"{loc_label}:{info.filename}",
                                evidence=f"size={info.file_size},ratio={ratio:.1f}x",
                            )
                        )
                        continue
                    raw = zf.read(info)
                    sub_f, sub_imp, sub_streams, sub_proto = _scan_pickle_bytes(
                        raw, f"{loc_label}:{info.filename}"
                    )
                    findings.extend(sub_f)
                    imported_all.extend(sub_imp)
                    stream_count += sub_streams
                    max_proto = max(max_proto, sub_proto)
        except zipfile.BadZipFile as exc:
            findings.append(
                Finding(
                    rule_id="PKL-MALFORMED-001",
                    severity=Severity.HIGH,
                    category="binary_structure",
                    title="Corrupted PyTorch ZIP archive",
                    message=str(exc),
                    location=loc_label,
                    evidence=str(exc)[:120],
                )
            )
    else:
        if file_size > _MAX_PKL_MEMBER_BYTES:
            with file_path.open("rb") as fh:
                raw = fh.read(_MAX_PKL_MEMBER_BYTES)
        else:
            raw = file_path.read_bytes()
        sub_f, sub_imp, stream_count, max_proto = _scan_pickle_bytes(raw, loc_label)
        findings.extend(sub_f)
        imported_all.extend(sub_imp)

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

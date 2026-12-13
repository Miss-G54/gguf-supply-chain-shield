"""Zero-execution NumPy .npy / .npz object-pickle, polyglot, and archive scanner."""
from __future__ import annotations

import ast
import re
import stat
import struct
import zipfile
from pathlib import Path
from typing import Any

from gguf_shield.analyzers.remote_code_ast import analyze_python_source
from gguf_shield.formats.pickle_scanner import (
    _MAX_PKL_MEMBER_BYTES,
    _MAX_ZIP_MEMBERS,
    _MAX_ZIP_RATIO,
    _is_unsafe_zip_member,
    _scan_pickle_bytes,
)
from gguf_shield.models import Finding, FormatReport, Severity

_NPY_MAGIC = b"\x93NUMPY"
_MAX_NPY_HEADER_BYTES = 65536
_MAX_TOTAL_NPZ_BYTES = 64 * 1024 * 1024
_MAX_PY_MEMBER_BYTES = 2 * 1024 * 1024
_MAX_DESCR_DEPTH = 32
_OBJ_DESCR_RE = re.compile(r"^(?:[|<>!=]*O\d*|object_?)$")
_PICKLE_PREFIXES = (b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05")
_PICKLE_EXTS = (".pkl", ".pickle", ".pt", ".pth", ".bin")


def _descr_uses_object(descr: Any, _depth: int = 0) -> bool:
    if _depth > _MAX_DESCR_DEPTH:
        return True
    if isinstance(descr, str):
        return bool(_OBJ_DESCR_RE.fullmatch(descr.strip()))
    if isinstance(descr, dict):
        return any(_descr_uses_object(v, _depth + 1) for v in descr.values())
    if isinstance(descr, list):
        return any(
            _descr_uses_object(item[1], _depth + 1)
            if isinstance(item, (list, tuple)) and len(item) >= 2
            else _descr_uses_object(item, _depth + 1)
            for item in descr
        )
    if isinstance(descr, tuple):
        if len(descr) >= 2 and isinstance(descr[0], str):
            second = descr[1]
            if isinstance(second, (list, tuple)) and second and all(isinstance(x, int) for x in second):
                return _descr_uses_object(descr[0], _depth + 1)
            return _descr_uses_object(second, _depth + 1)
        return any(_descr_uses_object(item, _depth + 1) for item in descr)
    return False


def is_numpy_artifact(path: Path) -> bool:
    """Return True if path is a .npy file, .npz archive, or starts with NPY magic bytes."""
    if path.suffix.lower() in {".npy", ".npz"}:
        return True
    try:
        with path.open("rb") as fh:
            return fh.read(6) == _NPY_MAGIC
    except OSError:
        return False


def _looks_like_raw_pickle(raw: bytes) -> bool:
    if raw.startswith(_PICKLE_PREFIXES):
        return True
    return raw.startswith((b"c", b"(", b"}", b"]")) and b"." in raw[:4096]


def _inspect_npy_bytes(
    raw: bytes,
    location: str,
    *,
    truncated: bool = False,
) -> tuple[dict[str, Any], list[Finding], list[str]]:
    findings: list[Finding] = []
    imported: list[str] = []
    if len(raw) < 10 or raw[:6] != _NPY_MAGIC:
        findings.append(
            Finding(
                rule_id="NPY-MALFORMED-001",
                severity=Severity.HIGH,
                category="binary_structure",
                title="Invalid NumPy .npy header magic",
                message=f"{location} does not start with valid `\\x93NUMPY` header.",
                location=location,
                evidence=repr(raw[:8]),
            )
        )
        return {}, findings, imported

    ver = (raw[6], raw[7])
    if ver == (1, 0):
        hdr_len = struct.unpack("<H", raw[8:10])[0]
        hdr_start = 10
    elif ver in ((2, 0), (3, 0)) and len(raw) >= 12:
        hdr_len = struct.unpack("<I", raw[8:12])[0]
        hdr_start = 12
    else:
        findings.append(
            Finding(
                rule_id="NPY-MALFORMED-001",
                severity=Severity.HIGH,
                category="binary_structure",
                title="Unsupported or truncated NumPy .npy header version",
                message=f"{location} declares unsupported NPY header version {ver}.",
                location=location,
                evidence=f"version={ver}",
            )
        )
        return {}, findings, imported

    hdr_end = hdr_start + hdr_len
    if hdr_len > _MAX_NPY_HEADER_BYTES or hdr_end > len(raw):
        findings.append(
            Finding(
                rule_id="NPY-MALFORMED-001",
                severity=Severity.HIGH,
                category="binary_structure",
                title="Truncated or oversized NumPy .npy header",
                message=f"{location} NPY header extends past EOF or safety limit ({hdr_len} bytes).",
                location=location,
                evidence=f"header_len={hdr_len},total={len(raw)}",
            )
        )
        return {}, findings, imported

    hdr_text = raw[hdr_start:hdr_end].decode("utf-8" if ver == (3, 0) else "latin1", errors="replace").strip()
    try:
        meta = ast.literal_eval(hdr_text)
        if not isinstance(meta, dict):
            raise ValueError("NPY header is not a dict literal")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        findings.append(
            Finding(
                rule_id="NPY-MALFORMED-001",
                severity=Severity.HIGH,
                category="binary_structure",
                title="Malformed NumPy .npy header literal",
                message=str(exc),
                location=location,
                evidence=hdr_text[:120],
            )
        )
        return {}, findings, imported

    descr = meta.get("descr")
    if _descr_uses_object(descr):
        findings.append(
            Finding(
                rule_id="NPY-OBJ-001",
                severity=Severity.MEDIUM,
                category="supply_chain_format",
                title=f"Object-dtype NumPy array requires unsafe `allow_pickle=True` ({location})",
                message=(
                    f"{location} has `descr={descr!r}`, embedding Python pickle data that executes "
                    "constructors when loaded with `allow_pickle=True`."
                ),
                location=location,
                evidence=f"descr={descr!r}",
                remediation="Convert arrays to numeric dtypes or Safetensors/GGUF without `|O` objects.",
            )
        )
        if truncated:
            findings.append(
                Finding(
                    rule_id="NPY-OVERSIZE-001",
                    severity=Severity.HIGH,
                    category="binary_structure",
                    title=f"Oversized object-dtype .npy payload truncated at 32 MiB ({location})",
                    message=f"{location} object payload exceeds 32 MiB scan cap; tail bytes were not inspected.",
                    location=location,
                )
            )
        sub_f, sub_imp, _, _ = _scan_pickle_bytes(raw[hdr_end : hdr_end + _MAX_PKL_MEMBER_BYTES], location)
        findings.extend(sub_f)
        imported.extend(sub_imp)
    return meta, findings, imported


def _read_zip_bounded(zf: zipfile.ZipFile, info: zipfile.ZipInfo, cap: int) -> bytes | None:
    with zf.open(info, "r") as zfh:
        raw = zfh.read(cap + 1)
    return None if len(raw) > cap else raw


def _scan_npz_prefix_polyglot(
    file_path: Path,
    loc_label: str,
    findings: list[Finding],
    imported_all: list[str],
) -> None:
    """Detect and scan prepended raw .npy or pickle bytes before the first ZIP PK header."""
    with file_path.open("rb") as fh:
        head = fh.read(min(_MAX_PKL_MEMBER_BYTES, 1_048_576))
    pk_off = head.find(b"PK\x03\x04")
    if pk_off < 0:
        pk_off = head.find(b"PK\x05\x06")
    if pk_off <= 0:
        return
    prefix = head[:pk_off]
    findings.append(
        Finding(
            rule_id="NPY-POLYGLOT-001",
            severity=Severity.HIGH,
            category="binary_structure",
            title=f"Prepended polyglot bytes before .npz ZIP header ({loc_label})",
            message=(
                f"{loc_label} contains {pk_off} prepended bytes before the ZIP signature; "
                "`numpy.load` checks byte 0 (`\\x93NUMPY`/pickle) before inspecting ZIP entries."
            ),
            location=f"{loc_label}@0x0",
            evidence=f"prefix_bytes={pk_off}",
            remediation="Reject polyglot .npz files with non-zero data preceding the ZIP header.",
        )
    )
    if prefix.startswith(_NPY_MAGIC):
        _, sub_f, sub_imp = _inspect_npy_bytes(prefix, f"{loc_label}:prefix")
    else:
        sub_f, sub_imp, _, _ = _scan_pickle_bytes(prefix, f"{loc_label}:prefix")
    findings.extend(sub_f)
    imported_all.extend(sub_imp)


def inspect_numpy(path: str | Path, *, display_location: str | None = None) -> FormatReport:
    """Inspect standalone `.npy` or zipped `.npz` NumPy weight archives without executing code."""
    file_path = Path(path)
    loc_label = display_location or file_path.name
    file_size = file_path.stat().st_size
    findings: list[Finding] = []
    imported_all: list[str] = []
    entries_meta: list[str] = []
    tensor_count = 0

    if zipfile.is_zipfile(file_path):
        fmt = "npz"
        _scan_npz_prefix_polyglot(file_path, loc_label, findings, imported_all)
        seen_names: set[str] = set()
        dup_reported: set[str] = set()
        total_read = 0
        try:
            with zipfile.ZipFile(file_path, "r") as zf:
                infos = zf.infolist()
                if len(infos) > _MAX_ZIP_MEMBERS:
                    findings.append(
                        Finding(
                            rule_id="NPY-ZIP-BOMB",
                            severity=Severity.HIGH,
                            category="binary_structure",
                            title="Excessive entries in .npz archive",
                            message=f"{loc_label} contains {len(infos)} ZIP entries (cap: {_MAX_ZIP_MEMBERS}).",
                            location=loc_label,
                            evidence=f"members={len(infos)}",
                        )
                    )
                    infos = infos[:_MAX_ZIP_MEMBERS]
                for info in infos:
                    norm_name = info.filename.replace("\\", "/")
                    if norm_name in seen_names and norm_name not in dup_reported:
                        dup_reported.add(norm_name)
                        findings.append(
                            Finding(
                                rule_id="NPY-ZIP-DUP",
                                severity=Severity.HIGH,
                                category="binary_structure",
                                title=f"Duplicate member differential inside .npz archive ({info.filename})",
                                message=f"Archive `{loc_label}` declares duplicate entry `{info.filename}`.",
                                location=f"{loc_label}:{info.filename}",
                                evidence=info.filename[:120],
                            )
                        )
                    seen_names.add(norm_name)
                    if _is_unsafe_zip_member(info.filename):
                        findings.append(
                            Finding(
                                rule_id="NPY-ZIP-SLIP",
                                severity=Severity.CRITICAL,
                                category="binary_structure",
                                title="Path traversal entry inside .npz archive",
                                message=f"ZIP member `{info.filename}` escapes extraction root.",
                                location=f"{loc_label}:{info.filename}",
                                evidence=info.filename[:120],
                            )
                        )
                    if stat.S_ISLNK((info.external_attr >> 16) & 0xFFFF):
                        findings.append(
                            Finding(
                                rule_id="NPY-ZIP-SLIP",
                                severity=Severity.CRITICAL,
                                category="binary_structure",
                                title="Symbolic link entry inside .npz archive",
                                message=f"ZIP member `{info.filename}` is a POSIX symlink.",
                                location=f"{loc_label}:{info.filename}",
                                evidence=f"mode={oct(info.external_attr >> 16)}",
                            )
                        )
                        continue
                    ratio = (info.file_size / info.compress_size) if info.compress_size > 0 else 0.0
                    if (
                        info.file_size > _MAX_PKL_MEMBER_BYTES
                        or (info.file_size > 1_048_576 and ratio > _MAX_ZIP_RATIO)
                        or total_read >= _MAX_TOTAL_NPZ_BYTES
                    ):
                        findings.append(
                            Finding(
                                rule_id="NPY-ZIP-BOMB",
                                severity=Severity.HIGH,
                                category="binary_structure",
                                title="Oversized or high-ratio member inside .npz archive",
                                message=f"Member `{info.filename}` expands to {info.file_size} bytes ({ratio:.1f}x).",
                                location=f"{loc_label}:{info.filename}",
                                evidence=f"size={info.file_size},ratio={ratio:.1f}x",
                            )
                        )
                        continue
                    if info.is_dir():
                        continue
                    lower_name = info.filename.lower()
                    cap = min(_MAX_PKL_MEMBER_BYTES, _MAX_TOTAL_NPZ_BYTES - total_read)
                    raw = _read_zip_bounded(zf, info, cap)
                    if raw is None:
                        findings.append(
                            Finding(
                                rule_id="NPY-ZIP-BOMB",
                                severity=Severity.HIGH,
                                category="binary_structure",
                                title="Decompressed .npz member exceeded safety byte cap",
                                message=f"Member `{info.filename}` decompressed past {cap} bytes (spoofed ZIP size).",
                                location=f"{loc_label}:{info.filename}",
                                evidence=f"decompressed>{cap}",
                            )
                        )
                        continue
                    total_read += len(raw)
                    if not lower_name.endswith(".npy"):
                        findings.append(
                            Finding(
                                rule_id="NPY-ZIP-UNEXPECTED-001",
                                severity=Severity.MEDIUM,
                                category="supply_chain_format",
                                title="Unexpected non-.npy member inside .npz archive",
                                message=f"Member `{info.filename}` is not a standard `.npy` array entry.",
                                location=f"{loc_label}:{info.filename}",
                                evidence=info.filename[:120],
                            )
                        )
                        if lower_name.endswith(".py"):
                            findings.extend(
                                analyze_python_source(
                                    raw[:_MAX_PY_MEMBER_BYTES].decode("utf-8", errors="replace"),
                                    location=f"{loc_label}:{info.filename}",
                                )
                            )
                        elif raw.startswith(_NPY_MAGIC):
                            entries_meta.append(info.filename)
                            tensor_count += 1
                            _, sub_f, sub_imp = _inspect_npy_bytes(raw, f"{loc_label}:{info.filename}")
                            findings.extend(sub_f)
                            imported_all.extend(sub_imp)
                        elif lower_name.endswith(_PICKLE_EXTS) or _looks_like_raw_pickle(raw):
                            sub_f, sub_imp, _, _ = _scan_pickle_bytes(raw, f"{loc_label}:{info.filename}")
                            findings.extend(sub_f)
                            imported_all.extend(sub_imp)
                        continue
                    entries_meta.append(info.filename)
                    tensor_count += 1
                    _, sub_f, sub_imp = _inspect_npy_bytes(raw, f"{loc_label}:{info.filename}")
                    findings.extend(sub_f)
                    imported_all.extend(sub_imp)
        except zipfile.BadZipFile as exc:
            findings.append(
                Finding(
                    rule_id="NPY-MALFORMED-001",
                    severity=Severity.HIGH,
                    category="binary_structure",
                    title="Corrupted .npz ZIP archive",
                    message=str(exc),
                    location=loc_label,
                    evidence=str(exc)[:120],
                )
            )
    else:
        fmt = "numpy"
        tensor_count = 1
        entries_meta.append(loc_label)
        with file_path.open("rb") as fh:
            head_probe = fh.read(min(file_size, _MAX_NPY_HEADER_BYTES + 16))
        if len(head_probe) >= 12 and head_probe[:6] == _NPY_MAGIC:
            hdr_len = struct.unpack(
                "<H" if head_probe[6] == 1 else "<I",
                head_probe[8 : (10 if head_probe[6] == 1 else 12)],
            )[0]
            read_cap = min(file_size, 16 + hdr_len + _MAX_PKL_MEMBER_BYTES)
        else:
            read_cap = min(file_size, _MAX_PKL_MEMBER_BYTES)
        with file_path.open("rb") as fh:
            raw = fh.read(read_cap)
        _, sub_f, sub_imp = _inspect_npy_bytes(raw, loc_label, truncated=file_size > read_cap)
        findings.extend(sub_f)
        imported_all.extend(sub_imp)

    return FormatReport(
        path=str(file_path),
        file_format=fmt,
        format_version="1",
        file_size=file_size,
        header_end=0,
        tensor_data_start=0,
        declared_data_end=file_size,
        trailing_bytes=0,
        alignment=1,
        tensor_count=tensor_count,
        metadata_count=len(set(imported_all)),
        metadata={"numpy_entries": entries_meta, "imported_globals": sorted(set(imported_all))},
        findings=findings,
    )

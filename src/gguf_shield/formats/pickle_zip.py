"""PyTorch ZIP archive, TorchScript Python, and prepended pickle+ZIP polyglot inspection."""
from __future__ import annotations

import re
import zipfile
from collections.abc import Callable
from pathlib import Path

from gguf_shield.analyzers.remote_code_ast import analyze_python_source
from gguf_shield.models import Finding, Severity

ZIP_PKL_SUFFIXES = (".pkl", ".pickle")
_NATIVE_BIN_RE = re.compile(r"\.(?:so(?:\.\d+)*|dll|dylib|pyd|exe|node|wasm)$", re.IGNORECASE)
MAX_PKL_MEMBER_BYTES = 32 * 1024 * 1024
MAX_TOTAL_ZIP_BYTES = 64 * 1024 * 1024
MAX_PY_MEMBER_BYTES = 2 * 1024 * 1024
MAX_ZIP_MEMBERS = 2048
MAX_ZIP_RATIO = 100.0


def is_zip_with_pickle(path: Path) -> bool:
    """Return True if path is a ZIP archive containing at least one `.pkl`/`.pickle` entry."""
    if not zipfile.is_zipfile(path):
        return False
    try:
        with zipfile.ZipFile(path, "r") as zf:
            return any(n.lower().endswith(ZIP_PKL_SUFFIXES) for n in zf.namelist()[:MAX_ZIP_MEMBERS])
    except (OSError, zipfile.BadZipFile):
        return False


def is_unsafe_zip_member(member: str) -> bool:
    """Detect Zip-Slip path traversal, absolute paths, Windows drives, or NUL bytes."""
    norm = member.replace("\\", "/")
    if "\x00" in norm or norm.startswith("/") or ".." in norm.split("/"):
        return True
    return len(norm) >= 2 and norm[1] == ":"


def _read_zip_member_bounded(zf: zipfile.ZipFile, info: zipfile.ZipInfo, cap: int) -> bytes | None:
    with zf.open(info, "r") as zfh:
        raw = zfh.read(cap + 1)
    return None if len(raw) > cap else raw


def _scan_zip_prefix_polyglot(
    file_path: Path,
    loc_label: str,
    findings: list[Finding],
    imported_all: list[str],
    scan_bytes_fn: Callable[[bytes, str], tuple[list[Finding], list[str], int, int]],
) -> tuple[int, int]:
    """Detect and scan prepended raw pickle bytes before the first ZIP PK header."""
    with file_path.open("rb") as fh:
        head = fh.read(min(MAX_PKL_MEMBER_BYTES, 1_048_576))
    pk_off = head.find(b"PK\x03\x04")
    if pk_off < 0:
        pk_off = head.find(b"PK\x05\x06")
    if pk_off <= 0:
        return 0, 0
    prefix = head[:pk_off]
    findings.append(
        Finding(
            rule_id="PKL-POLYGLOT-001",
            severity=Severity.HIGH,
            category="binary_structure",
            title=f"Prepended polyglot bytes before ZIP header ({loc_label})",
            message=(
                f"{loc_label} contains {pk_off} prepended bytes before the ZIP archive header; "
                "`pickle.load` executes from byte 0 while ZIP inspectors see only archive entries."
            ),
            location=f"{loc_label}@0x0",
            evidence=f"prefix_bytes={pk_off}",
            remediation="Reject polyglot checkpoints with non-zero bytes preceding the ZIP signature.",
        )
    )
    sub_f, sub_imp, sub_streams, sub_proto = scan_bytes_fn(prefix, f"{loc_label}:prefix")
    findings.extend(sub_f)
    imported_all.extend(sub_imp)
    return sub_streams, sub_proto


def inspect_zip_archive(
    file_path: Path,
    loc_label: str,
    findings: list[Finding],
    imported_all: list[str],
    pickle_members: list[str],
    scan_bytes_fn: Callable[[bytes, str], tuple[list[Finding], list[str], int, int]],
) -> tuple[int, int]:
    """Inspect a PyTorch/TorchScript ZIP archive for Zip-Slip, duplicates, bombs, code, and pickles."""
    stream_count, max_proto = _scan_zip_prefix_polyglot(
        file_path, loc_label, findings, imported_all, scan_bytes_fn
    )
    seen_names: set[str] = set()
    dup_reported: set[str] = set()
    total_read = 0
    try:
        with zipfile.ZipFile(file_path, "r") as zf:
            infos = zf.infolist()
            if len(infos) > MAX_ZIP_MEMBERS:
                findings.append(
                    Finding(
                        rule_id="PKL-ZIP-BOMB",
                        severity=Severity.HIGH,
                        category="binary_structure",
                        title="Excessive member count in PyTorch ZIP archive",
                        message=f"{loc_label} contains {len(infos)} ZIP entries (cap: {MAX_ZIP_MEMBERS}).",
                        location=loc_label,
                        evidence=f"members={len(infos)}",
                    )
                )
                infos = infos[:MAX_ZIP_MEMBERS]
            for info in infos:
                norm_name = info.filename.replace("\\", "/")
                if norm_name in seen_names and norm_name not in dup_reported:
                    dup_reported.add(norm_name)
                    findings.append(
                        Finding(
                            rule_id="PKL-ZIP-DUP",
                            severity=Severity.HIGH,
                            category="binary_structure",
                            title=f"Duplicate ZIP member differential ({info.filename})",
                            message=(
                                f"Archive `{loc_label}` declares duplicate entry `{info.filename}`, "
                                "creating a parser differential between Python `zipfile` and libtorch."
                            ),
                            location=f"{loc_label}:{info.filename}",
                            evidence=info.filename[:120],
                        )
                    )
                seen_names.add(norm_name)
                if is_unsafe_zip_member(info.filename):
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
                low_name = info.filename.lower()
                if _NATIVE_BIN_RE.search(low_name):
                    findings.append(
                        Finding(
                            rule_id="PKL-NATIVE-001",
                            severity=Severity.CRITICAL,
                            category="binary_structure",
                            title=f"Native compiled binary embedded in PyTorch/model archive ({info.filename})",
                            message=(
                                f"Archive `{loc_label}` bundles native binary `{info.filename}` "
                                "(AOTInductor `.pt2` / TorchServe `.mar` `dlopen` native code execution vector)."
                            ),
                            location=f"{loc_label}:{info.filename}",
                            evidence=info.filename[:140],
                            remediation="Do not load untrusted archives containing compiled `.so`/`.dll`/`.dylib` binaries.",
                        )
                    )
                    continue
                if low_name.endswith(".py"):
                    py_raw = _read_zip_member_bounded(zf, info, MAX_PY_MEMBER_BYTES)
                    if py_raw is not None:
                        findings.extend(
                            analyze_python_source(
                                py_raw.decode("utf-8", errors="replace"),
                                location=f"{loc_label}:{info.filename}",
                            )
                        )
                    continue
                if not low_name.endswith(ZIP_PKL_SUFFIXES):
                    continue
                pickle_members.append(info.filename)
                ratio = (info.file_size / info.compress_size) if info.compress_size > 0 else 0.0
                if (
                    info.file_size > MAX_PKL_MEMBER_BYTES
                    or (info.file_size > 1_048_576 and ratio > MAX_ZIP_RATIO)
                    or total_read >= MAX_TOTAL_ZIP_BYTES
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
                cap = min(MAX_PKL_MEMBER_BYTES, MAX_TOTAL_ZIP_BYTES - total_read)
                raw = _read_zip_member_bounded(zf, info, cap)
                if raw is None:
                    findings.append(
                        Finding(
                            rule_id="PKL-ZIP-BOMB",
                            severity=Severity.HIGH,
                            category="binary_structure",
                            title="Decompressed pickle member exceeded safety byte cap",
                            message=f"Member `{info.filename}` decompressed past {cap} bytes (spoofed ZIP size).",
                            location=f"{loc_label}:{info.filename}",
                            evidence=f"decompressed>{cap}",
                        )
                    )
                    continue
                total_read += len(raw)
                sub_f, sub_imp, sub_streams, sub_proto = scan_bytes_fn(raw, f"{loc_label}:{info.filename}")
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
    return stream_count, max_proto

"""Zero-execution static Keras (.keras ZIP & legacy HDF5 .h5) supply-chain scanner (stdlib only).

Detects real-world Keras model-loading RCE & SSRF vectors without importing Keras, h5py, or marshal:
  - KERAS-ZIP-001: ZIP slip, symlinks, and duplicate entry shadowing inside .keras archives
  - KERAS-ZIP-002: ZIP bomb / spoofed-size / oversized member decompression bomb
  - KERAS-LAMBDA-001: Lambda/function layers with base64 Python bytecode (CVE-2024-3660 / CVE-2025-9905)
  - KERAS-MODULE-001: Arbitrary dangerous module/class gadgets (CVE-2025-1550 safe_mode bypass)
  - KERAS-GETFILE-001: External URL fetch via keras.utils.get_file / origin URI (CVE-2025-8747)
  - KERAS-CUSTOM-001: Untrusted custom module/registered_name requiring custom_objects
  - KERAS-PARSE-001: Corrupt/malformed/over-nested .keras archive or config.json
"""
from __future__ import annotations

import json
import re
import stat
import zipfile
from pathlib import Path
from typing import Any

from gguf_shield.analyzers.remote_code_ast import analyze_python_source
from gguf_shield.formats.keras_rules import audit_config_node
from gguf_shield.formats.pickle_scanner import _MAX_PKL_MEMBER_BYTES, _scan_pickle_bytes
from gguf_shield.models import Finding, FormatReport, Severity

HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
ZIP_MAGIC = b"PK\x03\x04"

_MAX_CONFIG_BYTES = 32 * 1024 * 1024  # 32 MiB
_MAX_PY_BYTES = 2 * 1024 * 1024
_MAX_ARCHIVE_RATIO = 100.0
_MAX_H5_SCAN_BYTES = 4 * 1024 * 1024  # 4 MiB head scan (+ 2 MiB tail scan)
_MAX_H5_TAIL_BYTES = 2 * 1024 * 1024
_PICKLE_ZIP_EXTS: tuple[str, ...] = (".pkl", ".pickle", ".pt", ".pth")
_H5_MODEL_CONFIG_RE = re.compile(rb'\{\s*"(?:class_name|config)"\s*:')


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
    if "\x00" in norm or norm.startswith("/") or re.match(r"^[A-Za-z]:", norm):
        return True
    return ".." in norm.split("/")


def _read_zip_bounded(zf: zipfile.ZipFile, info: zipfile.ZipInfo, cap: int) -> bytes | None:
    with zf.open(info, "r") as zfh:
        raw = zfh.read(cap + 1)
    return None if len(raw) > cap else raw


def _extract_json_objects_from_blob(blob: bytes, out: list[dict[str, Any]], cap: int = 8) -> None:
    decoder = json.JSONDecoder()
    pos = 0
    while len(out) < cap:
        m = _H5_MODEL_CONFIG_RE.search(blob, pos)
        if not m:
            break
        start = m.start()
        try:
            text_slice = blob[start : min(len(blob), start + 512 * 1024)].decode("utf-8", errors="ignore")
            obj, end_rel = decoder.raw_decode(text_slice)
            if isinstance(obj, dict) and ("class_name" in obj or "config" in obj):
                out.append(obj)
            pos = start + max(1, end_rel)
        except json.JSONDecodeError:
            pos = start + 1


def _extract_h5_json_configs(path: Path) -> list[dict[str, Any]]:
    """Bounded zero-dep extraction of Keras model_config JSON objects from legacy HDF5 .h5 head & tail."""
    configs: list[dict[str, Any]] = []
    file_size = path.stat().st_size
    with path.open("rb") as fh:
        head_blob = fh.read(_MAX_H5_SCAN_BYTES)
        _extract_json_objects_from_blob(head_blob, configs)
        if file_size > _MAX_H5_SCAN_BYTES and len(configs) < 8:
            fh.seek(max(_MAX_H5_SCAN_BYTES, file_size - _MAX_H5_TAIL_BYTES))
            _extract_json_objects_from_blob(fh.read(_MAX_H5_TAIL_BYTES), configs)
    return configs


def _audit_config_entry(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    label: str,
    metadata: dict[str, Any],
    findings: list[Finding],
) -> None:
    if info.file_size > _MAX_CONFIG_BYTES:
        findings.append(
            Finding(
                rule_id="KERAS-ZIP-002",
                severity=Severity.HIGH,
                category="archive_bomb",
                title=f"Oversized {info.filename} inside .keras archive",
                message=f"{info.filename} uncompressed size ({info.file_size} bytes) exceeds 32 MiB limit.",
                location=f"zip:{label}",
                evidence=f"size={info.file_size}",
                remediation="Reject oversized .keras config files.",
            )
        )
        return
    raw = _read_zip_bounded(zf, info, _MAX_CONFIG_BYTES)
    if raw is None:
        findings.append(
            Finding(
                rule_id="KERAS-ZIP-002",
                severity=Severity.HIGH,
                category="archive_bomb",
                title=f"Decompressed {info.filename} exceeded 32 MiB cap",
                message=f"{info.filename} decompressed past {_MAX_CONFIG_BYTES} bytes (spoofed ZIP size).",
                location=f"zip:{label}",
                evidence=f"decompressed>{_MAX_CONFIG_BYTES}",
            )
        )
        return
    try:
        cfg = json.loads(raw.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        findings.append(
            Finding(
                rule_id="KERAS-PARSE-001",
                severity=Severity.HIGH,
                category="format_corruption",
                title=f"Malformed {info.filename} inside .keras archive",
                message=f"Failed to parse {info.filename}: {exc}",
                location=f"zip:{label}",
                evidence=str(exc),
                remediation="Verify archive integrity before loading.",
            )
        )
        return
    if isinstance(cfg, dict):
        if cfg.get("class_name") and "keras.root_class" not in metadata:
            metadata["keras.root_class"] = str(cfg["class_name"])
        audit_config_node(cfg, label, findings)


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
            audit_config_node(cfg, f"h5:model_config[{idx}]", findings)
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
            seen_names: dict[str, int] = {}
            for info in infos:
                total_uncomp += info.file_size
                total_comp += max(1, info.compress_size)
                norm_name = info.filename.replace("\\", "/")
                occ = seen_names.get(norm_name, 0) + 1
                seen_names[norm_name] = occ
                if occ == 2:
                    findings.append(
                        Finding(
                            rule_id="KERAS-ZIP-001",
                            severity=Severity.CRITICAL,
                            category="archive_traversal",
                            title=f"Duplicate entry inside .keras archive ({info.filename})",
                            message=(
                                f"Archive contains duplicate entry {info.filename!r}, enabling "
                                "ZIP-shadowing parser differentials."
                            ),
                            location=f"zip:{info.filename}",
                            evidence=info.filename,
                            remediation="Reject .keras archives containing duplicate member paths.",
                        )
                    )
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
                if info.is_dir():
                    continue
                low_name = norm_name.lower()
                if low_name == "config.json" or low_name.endswith("/config.json"):
                    lbl = info.filename if occ == 1 else f"{info.filename}#{occ}"
                    _audit_config_entry(zf, info, lbl, metadata, findings)
                elif low_name == "metadata.json" and info.file_size <= 1024 * 1024:
                    raw_m = _read_zip_bounded(zf, info, 1024 * 1024)
                    if raw_m is not None:
                        try:
                            mdata = json.loads(raw_m.decode("utf-8", errors="replace"))
                            if isinstance(mdata, dict):
                                if mdata.get("keras_version"):
                                    metadata["keras.version"] = str(mdata["keras_version"])
                                if mdata.get("date_saved"):
                                    metadata["keras.date_saved"] = str(mdata["date_saved"])
                        except json.JSONDecodeError:
                            pass
                elif low_name.endswith(".py"):
                    py_raw = _read_zip_bounded(zf, info, _MAX_PY_BYTES)
                    if py_raw is not None:
                        findings.extend(
                            analyze_python_source(
                                py_raw.decode("utf-8", errors="replace"),
                                location=f"zip:{info.filename}",
                            )
                        )
                elif low_name.endswith(_PICKLE_ZIP_EXTS):
                    if info.file_size > _MAX_PKL_MEMBER_BYTES:
                        findings.append(
                            Finding(
                                rule_id="KERAS-ZIP-002",
                                severity=Severity.HIGH,
                                category="archive_bomb",
                                title=f"Oversized pickle member in .keras archive ({info.filename})",
                                message=f"Pickle member {info.filename!r} exceeds 32 MiB scan limit.",
                                location=f"zip:{info.filename}",
                                evidence=f"size={info.file_size}",
                            )
                        )
                    else:
                        pkl_raw = _read_zip_bounded(zf, info, _MAX_PKL_MEMBER_BYTES)
                        if pkl_raw is None:
                            findings.append(
                                Finding(
                                    rule_id="KERAS-ZIP-002",
                                    severity=Severity.HIGH,
                                    category="archive_bomb",
                                    title=f"Decompressed pickle member exceeded cap ({info.filename})",
                                    message=f"Member {info.filename!r} decompressed past 32 MiB (spoofed ZIP size).",
                                    location=f"zip:{info.filename}",
                                    evidence=f"decompressed>{_MAX_PKL_MEMBER_BYTES}",
                                )
                            )
                        else:
                            pkl_findings, _, _, _ = _scan_pickle_bytes(pkl_raw, f"zip:{info.filename}")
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

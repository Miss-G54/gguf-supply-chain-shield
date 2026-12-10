"""TDD tests for v0.8.0: zero-execution NumPy .npy/.npz object-pickle & ZIP scanner."""
from __future__ import annotations

import struct
import zipfile
from pathlib import Path

from gguf_shield.formats.numpy_scanner import inspect_numpy, is_numpy_artifact
from gguf_shield.models import Severity
from gguf_shield.scanner import detect_format, scan_model


def _make_npy_bytes(descr: str, payload: bytes, version: tuple[int, int] = (1, 0)) -> bytes:
    header_dict = f"{{'descr': {descr!r}, 'fortran_order': False, 'shape': (1,), }}".encode("latin1")
    prefix_len = 10 if version[0] == 1 else 12
    pad_len = (- (prefix_len + len(header_dict) + 1)) % 64
    padded = header_dict + (b" " * pad_len) + b"\n"
    if version[0] == 1:
        hdr = b"\x93NUMPY" + bytes(version) + struct.pack("<H", len(padded)) + padded
    else:
        hdr = b"\x93NUMPY" + bytes(version) + struct.pack("<I", len(padded)) + padded
    return hdr + payload


def _malicious_pickle_bytes() -> bytes:
    # Protocol 2 pickle calling posix.system('id') without executing anything.
    return b"\x80\x02cposix\nsystem\nX\x02\x00\x00\x00id\x85R."


def test_clean_numeric_npy_has_zero_findings(tmp_path: Path) -> None:
    p = tmp_path / "weights.npy"
    p.write_bytes(_make_npy_bytes("<f4", struct.pack("<f", 1.5)))

    assert is_numpy_artifact(p) is True
    assert detect_format(p) == "numpy"
    report = inspect_numpy(p)
    assert report.file_format == "numpy"
    assert report.findings == []


def test_object_dtype_npy_flags_embedded_pickle_rce(tmp_path: Path) -> None:
    p = tmp_path / "evil.npy"
    p.write_bytes(_make_npy_bytes("|O", _malicious_pickle_bytes(), version=(2, 0)))

    rep = scan_model(p)
    rule_ids = {f.rule_id for f in rep.findings}
    assert "NPY-OBJ-001" in rule_ids
    assert "PKL-EXEC-001" in rule_ids
    assert any(f.severity == Severity.CRITICAL for f in rep.findings)


def test_npz_archive_scans_members_and_catches_zip_slip_and_object_pickle(tmp_path: Path) -> None:
    p = tmp_path / "archive.npz"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("safe_floats.npy", _make_npy_bytes("<f4", b"\x00\x00\x80?"))
        zf.writestr("payload.npy", _make_npy_bytes("|O", _malicious_pickle_bytes()))
        zf.writestr("../../outside.npy", b"x")

    assert detect_format(p) == "numpy"
    report = inspect_numpy(p)
    assert report.file_format == "npz"
    rule_ids = {f.rule_id for f in report.findings}
    assert "NPY-ZIP-SLIP" in rule_ids
    assert "NPY-OBJ-001" in rule_ids
    assert "PKL-EXEC-001" in rule_ids


def test_bundle_directory_scans_npy_and_malformed_npy_fails_closed(tmp_path: Path) -> None:
    model_dir = tmp_path / "hf_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type": "bert"}', encoding="utf-8")
    (model_dir / "broken.npy").write_bytes(b"\x93NUMPY\x01\x00\xff\xffbad")
    (model_dir / "obj.npy").write_bytes(_make_npy_bytes("|O", _malicious_pickle_bytes()))

    rep = scan_model(model_dir)
    rule_ids = {f.rule_id for f in rep.findings}
    assert "NPY-MALFORMED-001" in rule_ids
    assert "NPY-OBJ-001" in rule_ids
    assert "PKL-EXEC-001" in rule_ids

"""TDD hardening tests for NumPy dtype variants, false-positive guard, and .npz smuggling."""
from __future__ import annotations

import stat
import struct
import zipfile
from pathlib import Path

from gguf_shield.formats.numpy_scanner import _descr_uses_object, inspect_numpy
from gguf_shield.models import Severity
from gguf_shield.scanner import scan_model


def _make_npy_raw(descr_literal: str, payload: bytes) -> bytes:
    header_dict = f"{{'descr': {descr_literal}, 'fortran_order': False, 'shape': (1,), }}".encode("latin1")
    pad_len = (-(10 + len(header_dict) + 1)) % 64
    padded = header_dict + (b" " * pad_len) + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(padded)) + padded + payload


def _malicious_pickle_bytes() -> bytes:
    return b"\x80\x02cposix\nsystem\nX\x02\x00\x00\x00id\x85R."


def test_descr_uses_object_handles_O8_structured_and_field_names() -> None:
    assert _descr_uses_object("|O8") is True
    assert _descr_uses_object([("id", "<i4"), ("payload", "|O8")]) is True
    assert _descr_uses_object([("obj", ("|O4", (2, 2)))]) is True
    assert _descr_uses_object([("IO", "<f4"), ("ratioO", "<i8")]) is False


def test_structured_o8_npy_flags_embedded_pickle_while_io_field_passes(tmp_path: Path) -> None:
    evil = tmp_path / "structured_o8.npy"
    evil.write_bytes(_make_npy_raw("[('id', '<i4'), ('payload', '|O8')]", _malicious_pickle_bytes()))
    rep = scan_model(evil)
    ids = {f.rule_id for f in rep.findings}
    assert "NPY-OBJ-001" in ids
    assert "PKL-EXEC-001" in ids

    clean = tmp_path / "structured_io.npy"
    clean.write_bytes(_make_npy_raw("[('IO', '<f4'), ('count', '<i4')]", b"\x00" * 8))
    clean_rep = inspect_numpy(clean)
    assert clean_rep.findings == []


def test_npz_catches_smuggled_pickle_disguised_npy_and_symlink(tmp_path: Path) -> None:
    p = tmp_path / "smuggled.npz"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("weights.bin", _malicious_pickle_bytes())
        zf.writestr("disguised.dat", _make_npy_raw("'|O8'", _malicious_pickle_bytes()))
        sym = zipfile.ZipInfo("link_secret.npy")
        sym.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(sym, "/etc/passwd")

    rep = inspect_numpy(p)
    ids = {f.rule_id for f in rep.findings}
    assert "NPY-ZIP-UNEXPECTED-001" in ids
    assert "NPY-ZIP-SLIP" in ids
    assert "NPY-OBJ-001" in ids
    assert "PKL-EXEC-001" in ids
    assert any(f.severity == Severity.CRITICAL for f in rep.findings)

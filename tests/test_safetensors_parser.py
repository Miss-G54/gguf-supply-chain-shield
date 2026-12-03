"""Unit tests for the zero-copy Safetensors header & EOF bounds inspector."""
from __future__ import annotations

import struct
from pathlib import Path

import pytest

from gguf_shield.formats.safetensors_parser import SafetensorsFormatError, inspect_safetensors
from gguf_shield.models import Severity
from tests.fixtures_builder import build_synthetic_safetensors


def test_clean_safetensors_passes(tmp_path: Path) -> None:
    model = build_synthetic_safetensors(tmp_path / "clean.safetensors")
    rep = inspect_safetensors(model)
    assert rep.file_format == "safetensors"
    assert rep.tensor_count == 2
    assert rep.trailing_bytes == 0
    assert rep.findings == []


def test_safetensors_extracts_chat_template_from_metadata(tmp_path: Path) -> None:
    tpl = "{% for m in messages %}{{ m.content }}{% endfor %}"
    model = build_synthetic_safetensors(
        tmp_path / "with_tpl.safetensors",
        header={
            "__metadata__": {"chat_template": tpl},
            "w": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
        },
        data_bytes=b"\x00" * 16,
    )
    rep = inspect_safetensors(model)
    assert rep.chat_templates == {"chat_template": tpl}
    assert rep.findings == []


def test_safetensors_detects_eof_exec_and_size_mismatch_and_overlap(tmp_path: Path) -> None:
    eof_model = build_synthetic_safetensors(
        tmp_path / "eof_elf.safetensors",
        trailing_payload=b"\x7fELF\x02\x01\x01\x00" + b"X" * 128,
    )
    rep_eof = inspect_safetensors(eof_model)
    assert any(f.rule_id == "ST-EOF-EXEC" and f.severity == Severity.CRITICAL for f in rep_eof.findings)

    bad_size = build_synthetic_safetensors(
        tmp_path / "bad_size.safetensors",
        header={"w": {"dtype": "F32", "shape": [4, 4], "data_offsets": [0, 32]}},
        data_bytes=b"\x00" * 32,
    )
    assert any(f.rule_id == "ST-TENSOR-SIZE" for f in inspect_safetensors(bad_size).findings)

    overlap = build_synthetic_safetensors(
        tmp_path / "overlap.safetensors",
        header={
            "a": {"dtype": "F32", "shape": [4, 4], "data_offsets": [0, 64]},
            "b": {"dtype": "F32", "shape": [4, 4], "data_offsets": [32, 96]},
        },
        data_bytes=b"\x00" * 96,
    )
    assert any(f.rule_id == "ST-TENSOR-OVERLAP" for f in inspect_safetensors(overlap).findings)


def test_safetensors_rejects_huge_header_dos(tmp_path: Path) -> None:
    p = tmp_path / "dos.safetensors"
    p.write_bytes(struct.pack("<Q", 500 * 1024 * 1024) + b"{}")
    with pytest.raises(SafetensorsFormatError):
        inspect_safetensors(p)


def test_safetensors_handles_extreme_dims_and_rejects_bool_fields(tmp_path: Path) -> None:
    giant_dim = 10**3000
    huge_shape = build_synthetic_safetensors(
        tmp_path / "giant_shape.safetensors",
        header={"w": {"dtype": "F32", "shape": [giant_dim, giant_dim], "data_offsets": [0, 16]}},
        data_bytes=b"\x00" * 16,
    )
    rep = inspect_safetensors(huge_shape)
    assert any(f.rule_id == "ST-TENSOR-SIZE" for f in rep.findings)

    too_many_dims = build_synthetic_safetensors(
        tmp_path / "many_dims.safetensors",
        header={"w": {"dtype": "F32", "shape": [1] * 40, "data_offsets": [0, 4]}},
        data_bytes=b"\x00" * 4,
    )
    with pytest.raises(SafetensorsFormatError):
        inspect_safetensors(too_many_dims)

    bool_shape = build_synthetic_safetensors(
        tmp_path / "bool_shape.safetensors",
        header={"w": {"dtype": "F32", "shape": [True, 2], "data_offsets": [0, 8]}},
        data_bytes=b"\x00" * 8,
    )
    with pytest.raises(SafetensorsFormatError):
        inspect_safetensors(bool_shape)

"""TDD hardening tests for safetensors inter-tensor/front-gap payload smuggling, strict JSON, and FP8/C64 dtypes."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from gguf_shield.formats.safetensors_parser import SafetensorsFormatError, inspect_safetensors
from gguf_shield.models import Severity


def _build_safetensors(header: dict[str, object], body: bytes) -> bytes:
    raw_hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(raw_hdr)) + raw_hdr + body


def test_safetensors_detects_front_and_inter_tensor_gap_smuggling(tmp_path: Path) -> None:
    elf_gap = b"\x7fELF" + b"\x00" * 124
    front_path = tmp_path / "front_gap.safetensors"
    front_path.write_bytes(
        _build_safetensors(
            {"w": {"dtype": "F32", "shape": [2], "data_offsets": [128, 136]}},
            elf_gap + (b"\x00" * 8),
        )
    )
    front_report = inspect_safetensors(front_path)
    assert any(f.rule_id == "ST-SLACK-EXEC" and f.severity == Severity.CRITICAL for f in front_report.findings)

    zip_gap = b"PK\x03\x04" + (b"\x01" * 244)
    mid_path = tmp_path / "mid_gap.safetensors"
    mid_path.write_bytes(
        _build_safetensors(
            {
                "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                "b": {"dtype": "F32", "shape": [2], "data_offsets": [256, 264]},
            },
            (b"\x00" * 8) + zip_gap + (b"\x00" * 8),
        )
    )
    mid_report = inspect_safetensors(mid_path)
    assert any(f.rule_id == "ST-SLACK-EXEC" and f.severity == Severity.HIGH for f in mid_report.findings)


def test_safetensors_allows_zero_padded_gap_and_modern_dtypes(tmp_path: Path) -> None:
    clean_path = tmp_path / "padded_mxfp8.safetensors"
    clean_path.write_bytes(
        _build_safetensors(
            {
                "scale": {"dtype": "F8_E8M0", "shape": [8], "data_offsets": [0, 8]},
                "complex": {"dtype": "C64", "shape": [1], "data_offsets": [64, 72]},
            },
            b"\x01" * 8 + (b"\x00" * 56) + (b"\x02" * 8),
        )
    )
    report = inspect_safetensors(clean_path)
    assert report.findings == []


def test_safetensors_rejects_nonstandard_json_constants(tmp_path: Path) -> None:
    bad_hdr = b'{"__metadata__":{"bad":NaN},"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    bad_path = tmp_path / "nan.safetensors"
    bad_path.write_bytes(struct.pack("<Q", len(bad_hdr)) + bad_hdr + b"\x00" * 4)
    with pytest.raises(SafetensorsFormatError):
        inspect_safetensors(bad_path)

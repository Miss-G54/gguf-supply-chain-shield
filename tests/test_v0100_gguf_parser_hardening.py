"""TDD hardening tests for GGUF inflated-alignment slack, unknown-type gap bypass, and MZ metadata."""

from __future__ import annotations

from pathlib import Path

from gguf_shield.formats.gguf_parser import GGUF_TYPE_STRING, GGUF_TYPE_UINT32, inspect_gguf
from gguf_shield.models import Severity
from tests.fixtures_builder import build_synthetic_gguf


def test_inflated_alignment_subalignment_gap_still_detected(tmp_path: Path) -> None:
    # general.alignment=4096, but inter-tensor gap is 2048 (< alignment) holding an ELF binary.
    tensors = [
        ("blk.0.attn_q.weight", (8, 4), 0, 0),
        ("blk.0.attn_k.weight", (8, 4), 0, 2176),
    ]
    data = bytearray(2304)
    data[128:136] = b"\x7fELF\x02\x01\x01\x00"
    p = build_synthetic_gguf(
        tmp_path / "inflated_align.gguf",
        metadata=[("general.alignment", GGUF_TYPE_UINT32, 4096)],
        tensors=tensors,
        data_bytes=bytes(data),
        alignment=4096,
    )
    rep = inspect_gguf(p)
    assert any(
        f.rule_id == "GGUF-SLACK-EXEC" and f.severity == Severity.CRITICAL
        for f in rep.findings
    )


def test_unknown_ggml_type_does_not_blind_unrelated_slack_gaps(tmp_path: Path) -> None:
    # Tensor 1 has unknown type 9999 at offset=128; real gap [2176, 4096) before Tensor 2 holds ELF.
    tensors = [
        ("blk.0.a.weight", (8, 4), 0, 0),
        ("blk.0.unknown", (8, 4), 9999, 128),
        ("blk.0.b.weight", (8, 4), 0, 2176),
        ("blk.0.c.weight", (8, 4), 0, 4096),
    ]
    data = bytearray(4224)
    # Non-zero data in unknown tensor [128, 2176) must NOT trigger FP slack, while [2304, 4096) MUST trigger!
    data[128:256] = bytes(range(128))
    data[2304:2312] = b"\x7fELF\x02\x01\x01\x00"
    p = build_synthetic_gguf(
        tmp_path / "unknown_plus_gap.gguf",
        tensors=tensors,
        data_bytes=bytes(data),
        alignment=32,
    )
    rep = inspect_gguf(p)
    exec_findings = [f for f in rep.findings if f.rule_id == "GGUF-SLACK-EXEC"]
    assert len(exec_findings) == 1
    assert exec_findings[0].severity == Severity.CRITICAL


def test_pe_mz_metadata_and_chat_template_alias_detected(tmp_path: Path) -> None:
    p = build_synthetic_gguf(
        tmp_path / "pe_meta.gguf",
        metadata=[
            ("custom.payload", GGUF_TYPE_STRING, "MZ\x90\x00\x03\x00\x00\x00PE_HEADER"),
            ("tokenizer.ggml.chat_template", GGUF_TYPE_STRING, "{{ cycler.__init__ }}"),
        ],
    )
    rep = inspect_gguf(p)
    assert any(
        f.rule_id == "GGUF-META-EXEC" and f.severity == Severity.CRITICAL
        for f in rep.findings
    )
    assert "tokenizer.ggml.chat_template" in rep.chat_templates

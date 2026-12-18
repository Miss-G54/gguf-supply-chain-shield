"""TDD tests for gguf-supply-chain-shield v0.14.0 2026 CVE guards (CVE-2026-4372, 5760, 27940, 33298, 131835/131836)."""
from __future__ import annotations

import json
import struct
from pathlib import Path

from gguf_shield import __version__
from gguf_shield.formats.gguf_types import (
    GGUF_MAGIC,
    GGUF_TYPE_ARRAY,
    GGUF_TYPE_FLOAT32,
    GGUF_TYPE_INT32,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
)
from gguf_shield.models import Severity
from gguf_shield.scanner import scan_model


def _pack_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _build_minimal_gguf(
    kv_entries: list[tuple[str, int, bytes]],
    tensors: list[tuple[str, tuple[int, ...], int, int]] | None = None,
    payload_bytes: bytes = b"\x00" * 64,
) -> bytes:
    tensors = tensors or []
    buf = bytearray()
    buf += GGUF_MAGIC
    buf += struct.pack("<IQQ", 3, len(tensors), len(kv_entries))
    for key, vtype, val_bytes in kv_entries:
        buf += _pack_str(key)
        buf += struct.pack("<I", vtype)
        buf += val_bytes
    for tname, dims, ggml_type, offset in tensors:
        buf += _pack_str(tname)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", ggml_type, offset)
    pad = (32 - (len(buf) % 32)) % 32
    buf += b"\x00" * pad
    buf += payload_bytes
    return bytes(buf)


def test_version_is_at_least_0140() -> None:
    parts = tuple(int(x) for x in __version__.split(".")[:3])
    assert parts >= (0, 14, 0)


def test_cve_2026_4372_transformers_attn_implementation_bypass(tmp_path: Path) -> None:
    """CVE-2026-4372: _attn_implementation_internal Hub repo ID bypasses trust_remote_code=False."""
    bad_cfg = tmp_path / "config.json"
    bad_cfg.write_text(
        json.dumps(
            {
                "model_type": "qwen2",
                "_attn_implementation_internal": "attacker-org/evil-flash-kernel",
                "vision_config": {"attn_implementation": "evil/repo:custom_attn"},
            }
        ),
        encoding="utf-8",
    )
    report = scan_model(bad_cfg)
    assert not report.passed
    attn_hits = [f for f in report.findings if f.rule_id == "HF-CFG-ATTN-001"]
    assert len(attn_hits) == 2
    assert all(f.severity is Severity.CRITICAL for f in attn_hits)

    # Built-in safe attention backends must have 0 findings (zero FP)
    safe_dir = tmp_path / "safe_model"
    safe_dir.mkdir()
    (safe_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "_attn_implementation": "sdpa",
                "_attn_implementation_internal": "flash_attention_2",
                "text_config": {"attn_implementation": "eager"},
            }
        ),
        encoding="utf-8",
    )
    safe_rep = scan_model(safe_dir)
    assert safe_rep.passed
    assert not any(f.rule_id == "HF-CFG-ATTN-001" for f in safe_rep.findings)


def test_cve_2026_5760_sglang_rerank_template_ssti_in_gguf_and_json(tmp_path: Path) -> None:
    """CVE-2026-5760: SGLang /v1/rerank lipsum.__globals__ SSTI in rerank_template metadata & JSON."""
    ssti_payload = '{{ lipsum.__globals__["os"].popen("id").read() }}'

    # 1. Inside GGUF header metadata under tokenizer.rerank_template
    gguf_path = tmp_path / "qwen3_rerank_poison.gguf"
    gguf_path.write_bytes(
        _build_minimal_gguf(
            [
                ("general.architecture", GGUF_TYPE_STRING, _pack_str("qwen3")),
                ("tokenizer.rerank_template", GGUF_TYPE_STRING, _pack_str(ssti_payload)),
            ]
        )
    )
    rep_gguf = scan_model(gguf_path)
    assert not rep_gguf.passed
    assert "tokenizer.rerank_template" in rep_gguf.format_report.chat_templates
    assert any(f.rule_id.startswith("TPL-") and f.severity is Severity.CRITICAL for f in rep_gguf.findings)

    # 2. Inside tokenizer_config.json & config.json under rerank_template / additional_chat_templates
    tok_cfg = tmp_path / "tokenizer_config.json"
    tok_cfg.write_text(
        json.dumps(
            {
                "rerank_template": ssti_payload,
                "additional_chat_templates": {"alt": "{{ cycler.__init__.__globals__.os.popen('whoami').read() }}"},
            }
        ),
        encoding="utf-8",
    )
    rep_json = scan_model(tok_cfg)
    assert not rep_json.passed
    assert len(rep_json.format_report.chat_templates) == 2


def test_cve_2026_33298_and_27940_gguf_tensor_int64_overflow(tmp_path: Path) -> None:
    """CVE-2026-33298 (ggml_nbytes overflow) & CVE-2026-27940 (int64 offset wraparound)."""
    evil_gguf = tmp_path / "int_overflow.gguf"
    evil_gguf.write_bytes(
        _build_minimal_gguf(
            [("general.architecture", GGUF_TYPE_STRING, _pack_str("llama"))],
            tensors=[
                ("blk.0.attn_q.weight", (1 << 63, 4), 0, 0),
                ("blk.0.attn_k.weight", (4, 4), 0, (1 << 63) + 64),
            ],
        )
    )
    rep = scan_model(evil_gguf)
    assert not rep.passed
    rids = {f.rule_id for f in rep.findings}
    assert "GGUF-TENSOR-OVERFLOW" in rids
    assert "GGUF-FMT-INT-OVERFLOW" in rids
    assert any(f.rule_id == "GGUF-TENSOR-OVERFLOW" and f.severity is Severity.CRITICAL for f in rep.findings)


def test_cve_2026_131835_131836_vision_projector_bounds(tmp_path: Path) -> None:
    """CVE-2026-131835/131836: HunyuanVL & MiniCPM-V GGUF vision projector metadata bounds."""
    bad_proj = tmp_path / "bad_mmproj.gguf"
    bad_mean_arr = struct.pack("<IQ", GGUF_TYPE_FLOAT32, 20) + struct.pack("<20f", *([0.5] * 20))
    bad_proj.write_bytes(
        _build_minimal_gguf(
            [
                ("general.architecture", GGUF_TYPE_STRING, _pack_str("clip")),
                ("clip.projector_type", GGUF_TYPE_STRING, _pack_str("hunyuanvl")),
                ("clip.vision.patch_size", GGUF_TYPE_UINT32, struct.pack("<I", 0)),
                ("clip.vision.image_size", GGUF_TYPE_UINT32, struct.pack("<I", 999_999)),
                ("clip.vision.embedding_length", GGUF_TYPE_INT32, struct.pack("<i", -128)),
                ("clip.vision.image_mean", GGUF_TYPE_ARRAY, bad_mean_arr),
            ]
        )
    )
    rep = scan_model(bad_proj)
    assert not rep.passed
    vhits = [f for f in rep.findings if f.rule_id == "GGUF-VISION-BOUNDS"]
    assert len(vhits) >= 4
    assert all(f.severity is Severity.CRITICAL for f in vhits)

    # Clean legitimate vision projector (e.g. LLaVA / Gemma-4 / MiniCPM-V) -> 0 GGUF-VISION-BOUNDS findings
    ok_mean = struct.pack("<IQ", GGUF_TYPE_FLOAT32, 3) + struct.pack("<3f", 0.481, 0.457, 0.408)
    ok_proj = tmp_path / "ok_mmproj.gguf"
    ok_proj.write_bytes(
        _build_minimal_gguf(
            [
                ("general.architecture", GGUF_TYPE_STRING, _pack_str("clip")),
                ("clip.projector_type", GGUF_TYPE_STRING, _pack_str("mlp")),
                ("clip.vision.patch_size", GGUF_TYPE_UINT32, struct.pack("<I", 14)),
                ("clip.vision.image_size", GGUF_TYPE_UINT32, struct.pack("<I", 336)),
                ("clip.vision.embedding_length", GGUF_TYPE_UINT32, struct.pack("<I", 1024)),
                ("clip.vision.block_count", GGUF_TYPE_UINT32, struct.pack("<I", 24)),
                ("clip.vision.projection_dim", GGUF_TYPE_UINT32, struct.pack("<I", 768)),
                ("clip.vision.image_mean", GGUF_TYPE_ARRAY, ok_mean),
            ]
        )
    )
    ok_rep = scan_model(ok_proj)
    assert ok_rep.passed
    assert not any(f.rule_id == "GGUF-VISION-BOUNDS" for f in ok_rep.findings)

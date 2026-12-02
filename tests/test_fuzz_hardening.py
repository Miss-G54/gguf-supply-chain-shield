"""Deterministic and property-based fuzz hardening tests against malformed/DoS inputs."""
from __future__ import annotations

import random
import struct
from pathlib import Path

from gguf_shield.analyzers.template_ast import analyze_chat_template
from gguf_shield.formats.gguf_parser import GGUFFormatError, inspect_gguf
from gguf_shield.formats.safetensors_parser import SafetensorsFormatError, inspect_safetensors
from gguf_shield.provenance.registry import verify_repository


def test_gguf_parser_survives_arbitrary_corrupted_bytes(tmp_path: Path) -> None:
    rng = random.Random(20261202)
    for i in range(60):
        size = rng.randint(0, 512)
        raw = bytearray(rng.randbytes(size))
        if i % 3 == 0 and len(raw) >= 12:
            raw[:4] = b"GGUF"
            raw[4:8] = struct.pack("<I", 3)
        p = tmp_path / f"fuzz_{i}.gguf"
        p.write_bytes(bytes(raw))
        try:
            inspect_gguf(p)
        except GGUFFormatError:
            pass


def test_safetensors_parser_survives_arbitrary_corrupted_bytes(tmp_path: Path) -> None:
    rng = random.Random(20261203)
    for i in range(60):
        size = rng.randint(0, 512)
        raw = rng.randbytes(size)
        p = tmp_path / f"fuzz_{i}.safetensors"
        p.write_bytes(raw)
        try:
            inspect_safetensors(p)
        except SafetensorsFormatError:
            pass


def test_template_analyzer_survives_deep_nesting_and_random_inputs() -> None:
    # Deeply nested valid Jinja expressions must be capped without RecursionError
    deep = "{% if a %}" * 160 + "hello" + "{% endif %}" * 160
    findings = analyze_chat_template(deep)
    assert any(f.rule_id == "TPL-DOS-001" for f in findings)

    rng = random.Random(20261204)
    alphabet = "abc{}%()[]|'\"_~+0123456789 \n"
    for _ in range(50):
        s = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 300)))
        res = analyze_chat_template(s)
        assert isinstance(res, list)


def test_provenance_engine_handles_edge_inputs() -> None:
    for weird in ("", "/", "///", "https://huggingface.co/", "\x00\uffff", "a" * 500):
        res = verify_repository(weird)
        assert res.verdict in ("TRUSTED", "BLOCKED", "WARNING", "UNVERIFIED")

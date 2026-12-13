"""TDD tests for gguf-supply-chain-shield v0.3.1: HF generation tags & bundle/remote edge hardening."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from gguf_shield import __version__
from gguf_shield.analyzers.template_ast import analyze_chat_template
from gguf_shield.formats.bundle_scanner import scan_bundle
from gguf_shield.formats.gguf_parser import GGUF_TYPE_STRING
from gguf_shield.formats.remote_reader import (
    HTTPRangeReader,
    RemoteRangeError,
    resolve_remote_target,
    scan_remote_model,
    validate_remote_url,
)
from gguf_shield.scanner import scan_model
from tests.fixtures_builder import build_synthetic_gguf, build_synthetic_safetensors

# Realistic Qwen4 / Transformers >=4.46 chat_template snippet with {% generation %}
BENIGN_HF_GENERATION_TEMPLATE = """\
{%- for message in messages -%}
    {%- if message.role == 'assistant' -%}
        {{- '<|im_start|>assistant\\n' -}}
        {%- generation -%}
        {%- if message.reasoning_content -%}
            {{- '<think>\\n' + message.reasoning_content + '\\n</think>\\n' -}}
        {%- endif -%}
        {{- message.content + '<|im_end|>\\n' -}}
        {%- endgeneration -%}
    {%- else -%}
        {{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\\n' -}}
{%- endif -%}
"""


def test_hf_generation_tag_has_zero_findings_and_strict_pass(tmp_path: Path) -> None:
    findings = analyze_chat_template(BENIGN_HF_GENERATION_TEMPLATE)
    assert findings == [], f"Unexpected findings on official HF generation tag: {findings}"

    gguf_path = build_synthetic_gguf(
        tmp_path / "qwen4_gen.gguf",
        metadata=[
            ("general.architecture", GGUF_TYPE_STRING, "qwen4exp"),
            ("tokenizer.chat_template", GGUF_TYPE_STRING, BENIGN_HF_GENERATION_TEMPLATE),
        ],
    )
    rep = scan_model(gguf_path, strict=True)
    assert rep.passed
    assert rep.findings == []


@pytest.mark.parametrize(
    ("name", "tpl", "expected_rule"),
    [
        (
            "ssti_inside_generation",
            "{%- generation -%}{{ ''.__class__.__mro__ }}{%- endgeneration -%}",
            "TPL-SSTI-001",
        ),
        (
            "cross_scope_set_into_generation",
            "{% set a = '__cl' %}{%- generation -%}{% set b = 'ass__' %}{{ ()[a ~ b] }}{%- endgeneration -%}",
            "TPL-SSTI-001",
        ),
        (
            "dead_branch_generation_ssti",
            "{% if false %}{% generation %}{{ lipsum.__globals__ }}{% endgeneration %}{% endif %}",
            "TPL-SSTI-002",
        ),
        (
            "unclosed_generation_block",
            "{% generation %}{{ message.content }}",
            "TPL-PARSE-001",
        ),
    ],
)
def test_hf_generation_tag_still_audits_inner_ast_and_unclosed_syntax(
    name: str, tpl: str, expected_rule: str
) -> None:
    findings = analyze_chat_template(tpl)
    assert any(f.rule_id == expected_rule for f in findings), f"{name}: got {findings}"


def test_bundle_scanner_edge_cases(tmp_path: Path) -> None:
    assert tuple(int(x) for x in __version__.split(".")) >= (0, 3, 1)

    with pytest.raises(FileNotFoundError):
        scan_bundle(tmp_path / "does_not_exist")

    bdir = tmp_path / "edge_bundle"
    bdir.mkdir()
    (bdir / "model.safetensors.index.json").write_text("{not-json", encoding="utf-8")
    (bdir / "tokenizer_config.json").write_text("{broken", encoding="utf-8")
    (bdir / "Modelfile").write_text(
        'TEMPLATE """\n{{ call "evil" }}\n"""\nADAPTER /etc/shadow\n',
        encoding="utf-8",
    )
    rep = scan_bundle(bdir)
    rids = {f.rule_id for f in rep.findings}
    assert {"ST-INDEX-PARSE", "HF-JSON-PARSE", "OLLAMA-TPL-001", "OLLAMA-PATH-001"} <= rids

    gdir = tmp_path / "good_edge"
    gdir.mkdir()
    (gdir / ".git").mkdir()
    (gdir / ".git" / "bad.py").write_text("x=1", encoding="utf-8")
    (gdir / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": {"default": BENIGN_HF_GENERATION_TEMPLATE}}),
        encoding="utf-8",
    )
    build_synthetic_safetensors(
        gdir / "model.safetensors",
        header={
            "__metadata__": {"format": "pt"},
            "w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
        },
        data_bytes=b"\x00" * 16,
    )
    rep_ok = scan_bundle(gdir, strict=True)
    assert rep_ok.passed
    assert "tokenizer_config.json:chat_template[default]" in rep_ok.format_report.chat_templates


def test_remote_reader_ssrf_and_error_edges(tmp_path: Path) -> None:
    with pytest.raises(RemoteRangeError):
        resolve_remote_target("   ")
    with pytest.raises(RemoteRangeError):
        resolve_remote_target("hf://onlyone/two")

    url_blob, repo = resolve_remote_target("https://huggingface.co/unsloth/Qwen4-GGUF/blob/main/a.gguf")
    assert repo == "unsloth/Qwen4-GGUF"
    assert url_blob.endswith("/a.gguf")

    with pytest.raises(RemoteRangeError, match="Unsupported URL scheme"):
        validate_remote_url("ftp://example.com/m.gguf")
    with pytest.raises(RemoteRangeError, match="missing a hostname"):
        validate_remote_url("https:///m.gguf")
    with pytest.raises(RemoteRangeError, match="credentials"):
        validate_remote_url("https://user:pass@example.com/m.gguf", resolve_dns=False)
    with pytest.raises(RemoteRangeError, match="loopback/local"):
        validate_remote_url("https://model.local/m.gguf", resolve_dns=False)
    with pytest.raises(RemoteRangeError, match="private/loopback"):
        validate_remote_url("https://[::ffff:127.0.0.1]/m.gguf", resolve_dns=False)

    small_gguf = build_synthetic_gguf(
        tmp_path / "small.gguf",
        metadata=[("general.architecture", GGUF_TYPE_STRING, "llama")],
    ).read_bytes()

    class EdgeHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/200ok.gguf":
                self.send_response(200)
                self.send_header("Content-Length", str(len(small_gguf)))
                self.end_headers()
                self.wfile.write(small_gguf)
            elif self.path == "/bad_cr.gguf":
                self.send_response(206)
                self.send_header("Content-Range", "bytes 5-10/*")
                self.end_headers()
                self.wfile.write(b"123456")
            elif self.path == "/noloc":
                self.send_response(302)
                self.end_headers()
            elif self.path == "/garbage.bin":
                payload = b"NOTAMODEL" + b"\x00" * 64
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.send_response(404)
                self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), EdgeHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{srv.server_port}"
        rep200 = scan_remote_model(f"{base}/200ok.gguf", allow_private_hosts=True, allow_insecure_http=True)
        assert rep200.passed

        with HTTPRangeReader(f"{base}/200ok.gguf", allow_private_hosts=True, allow_insecure_http=True) as r:
            assert r.readable() and r.seekable() and r.tell() == 0
            assert r.seek(-4, 2) == len(small_gguf) - 4
            assert len(r.read(4)) == 4
            assert r.read(10) == b""
            with pytest.raises(OSError):
                r.seek(-1, 0)
            with pytest.raises(ValueError):
                r.seek(0, 99)

        with pytest.raises(RemoteRangeError):
            scan_remote_model(f"{base}/bad_cr.gguf", allow_private_hosts=True, allow_insecure_http=True)
        with pytest.raises(RemoteRangeError, match="Location"):
            scan_remote_model(f"{base}/noloc", allow_private_hosts=True, allow_insecure_http=True)
        with pytest.raises(RemoteRangeError, match="404"):
            scan_remote_model(f"{base}/missing", allow_private_hosts=True, allow_insecure_http=True)
        with pytest.raises(ValueError, match="Unrecognized"):
            scan_remote_model(f"{base}/garbage.bin", allow_private_hosts=True, allow_insecure_http=True)
    finally:
        srv.shutdown()
        srv.server_close()

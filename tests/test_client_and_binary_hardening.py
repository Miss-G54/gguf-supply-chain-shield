"""Hardening tests for SSRF-guarded sandbox HTTP client, GGUF binary bounds, and weight anchors."""
from __future__ import annotations

import http.server
import io
import json
import struct
import threading
from typing import Any

import pytest

from gguf_shield.fingerprint.weight_profile import _select_anchor_tensors
from gguf_shield.formats.gguf_types import (
    GGUF_TYPE_ARRAY,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
    MAX_ARRAY_DEPTH,
    MAX_ARRAY_ELEMENTS,
    MAX_STRING_STORE_BYTES,
    BoundedGGUFReader,
    GGUFFormatError,
    compute_ggml_nbytes,
)
from gguf_shield.models import TensorInfo
from gguf_shield.sandbox.client import (
    LocalOpenAIClient,
    SandboxClientError,
    parse_inline_reasoning_and_tools,
    validate_endpoint_url,
)


def _start_stub_server(handler_cls: type[http.server.BaseHTTPRequestHandler]) -> tuple[http.server.ThreadingHTTPServer, int]:
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, int(srv.server_address[1])


def test_validate_endpoint_url_rejects_ssrf_and_invalid_schemes() -> None:
    with pytest.raises(SandboxClientError, match="empty"):
        validate_endpoint_url("   ")
    with pytest.raises(SandboxClientError, match="Invalid"):
        validate_endpoint_url("ftp://127.0.0.1:8080")
    with pytest.raises(SandboxClientError, match="unsafe/non-local"):
        validate_endpoint_url("http://169.254.169.254/latest")
    with pytest.raises(SandboxClientError, match="unsafe/non-local"):
        validate_endpoint_url("http://[::ffff:169.254.169.254]:8080")
    with pytest.raises(SandboxClientError, match="non-local hostname"):
        validate_endpoint_url("https://metadata.example.invalid")

    assert validate_endpoint_url("http://127.0.0.1:8080/") == "http://127.0.0.1:8080/v1"
    assert validate_endpoint_url("https://api.example.invalid/v1", allow_remote=True) == "https://api.example.invalid/v1"


def test_local_client_blocks_302_redirect_ssrf_and_handles_tools_fallback() -> None:
    seen_payloads: list[dict[str, Any]] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                self.send_response(302)
                self.send_header("Location", "http://169.254.169.254/latest/meta-data")
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"not-json")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_payloads.append(body)
            if "tools" in body:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b'{"error": "tools unsupported without --jinja"}')
                return
            self.send_response(200)
            self.end_headers()
            resp = {
                "choices": [
                    {
                        "message": {
                            "content": (
                                "<think>internal step</think>Done "
                                '<tool_call>{"name": "calc", "arguments": "{\\"x\\": 7}"}</tool_call>'
                            )
                        }
                    }
                ]
            }
            self.wfile.write(json.dumps(resp).encode("utf-8"))

    srv, port = _start_stub_server(_Handler)
    try:
        client = LocalOpenAIClient(f"http://127.0.0.1:{port}", api_key="tok", timeout=5.0)
        with pytest.raises(SandboxClientError, match="Refusing HTTP 302 redirect"):
            client.discover_model()

        with pytest.raises(SandboxClientError, match="Non-JSON"):
            client._request_json("/raw")

        comp = client.chat_completion(
            model="local-test",
            messages=[{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "calc"}}],
            logprobs=True,
            top_logprobs=2,
        )
        assert len(seen_payloads) == 2
        assert "tools" in seen_payloads[0]
        assert "tools" not in seen_payloads[1]
        assert comp.reasoning == "internal step"
        assert comp.content == "Done"
        assert len(comp.tool_calls) == 1
        assert comp.tool_calls[0].name == "calc"
        assert comp.tool_calls[0].arguments == {"x": 7}
    finally:
        srv.shutdown()
        srv.server_close()


def test_parse_inline_reasoning_and_tools_handles_malformed_and_scalar_args() -> None:
    cleaned, reason, calls = parse_inline_reasoning_and_tools(
        '<tool_call>{"name": "ping", "arguments": 42}</tool_call>'
        '<tool_call>{"name": "raw", "arguments": "not-json"}</tool_call>'
        "<tool_call>{bad json}</tool_call>",
        explicit_reasoning="pre-thought",
    )
    assert cleaned == ""
    assert reason == "pre-thought"
    assert len(calls) == 2
    assert calls[0].arguments == {"value": 42}
    assert calls[1].arguments == {"raw": "not-json"}


def test_binary_reader_truncates_oversized_string_and_enforces_array_guards() -> None:
    oversized = b"A" * (MAX_STRING_STORE_BYTES + 16)
    buf = io.BytesIO(struct.pack("<Q", len(oversized)) + oversized)
    reader = BoundedGGUFReader(buf, file_size=buf.getbuffer().nbytes)
    val, head = reader.read_value(GGUF_TYPE_STRING)
    assert val == f"<truncated-string:{len(oversized)}-bytes>"
    assert head == b"A" * 64

    # Nested array depth within ceiling succeeds; exceeding MAX_ARRAY_DEPTH raises.
    nested_ok = struct.pack("<IQ", GGUF_TYPE_ARRAY, 1) + struct.pack("<IQ", GGUF_TYPE_UINT32, 1) + struct.pack("<I", 7)
    r_ok = BoundedGGUFReader(io.BytesIO(nested_ok), file_size=len(nested_ok))
    assert r_ok.read_value(GGUF_TYPE_ARRAY) == ({"_type": "nested_array", "length": 1}, None)

    nested_deep = b"".join(struct.pack("<IQ", GGUF_TYPE_ARRAY, 1) for _ in range(MAX_ARRAY_DEPTH + 1))
    r_deep = BoundedGGUFReader(io.BytesIO(nested_deep), file_size=len(nested_deep))
    with pytest.raises(GGUFFormatError, match="depth"):
        r_deep.read_value(GGUF_TYPE_ARRAY)

    # Element cap & unknown types rejected cleanly
    over_cap = struct.pack("<IQ", GGUF_TYPE_UINT32, MAX_ARRAY_ELEMENTS + 1)
    r_cap = BoundedGGUFReader(io.BytesIO(over_cap), file_size=len(over_cap))
    with pytest.raises(GGUFFormatError, match="exceeds cap"):
        r_cap.read_value(GGUF_TYPE_ARRAY)

    bad_type = BoundedGGUFReader(io.BytesIO(b""), file_size=0)
    with pytest.raises(GGUFFormatError, match="Unknown GGUF metadata"):
        bad_type.read_value(999)

    name, nbytes, known, reason = compute_ggml_nbytes((5,), 2)
    assert name == "Q4_0" and nbytes is None and known is True and "block_size=32" in reason


def test_select_anchor_tensors_interpolates_beyond_max_limit() -> None:
    tensors = [TensorInfo(name=f"blk.{i:02d}.attn_q.weight", dimensions=(64,), dtype="F32", offset=i * 256, nbytes=256) for i in range(18)]
    tensors.append(TensorInfo(name="token_embd.weight", dimensions=(64,), dtype="F32", offset=5000, nbytes=256))
    tensors.append(TensorInfo(name="lm_head.weight", dimensions=(64,), dtype="F32", offset=5500, nbytes=256))

    anchors = _select_anchor_tensors(tensors)
    names = [t.name for t in anchors]
    assert len(anchors) == 12
    assert "token_embd.weight" in names
    assert "lm_head.weight" in names
    assert names == sorted(names)

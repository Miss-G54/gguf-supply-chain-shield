"""Regression tests for v0.10.0 remote_reader SSRF, Range protocol, and header hardening."""
from __future__ import annotations

import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from gguf_shield.formats.gguf_parser import GGUF_TYPE_STRING
from gguf_shield.formats.remote_reader import (
    RemoteRangeError,
    resolve_remote_target,
    scan_remote_model,
    validate_remote_url,
)
from tests.fixtures_builder import build_synthetic_gguf


class _MockProtoServer:
    """Minimal HTTP/1.1 test server simulating quirky/malicious 200/206 servers."""

    def __init__(self, handler_cls: type[BaseHTTPRequestHandler]) -> None:
        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        self.port = self._srv.server_address[1]
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def __enter__(self) -> _MockProtoServer:
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._srv.shutdown()
        self._srv.server_close()


@pytest.mark.parametrize(
    "spec",
    [
        "hf://owner/repo/../../secret/model.gguf",
        "hf://bad@host/repo/model.gguf",
        "hf://owner/repo/model.gguf?raw=1",
        "hf://owner/repo/model.gguf#frag",
        "hf://../repo/model.gguf",
    ],
)
def test_resolve_remote_target_rejects_hf_traversal_and_uri_injection(spec: str) -> None:
    with pytest.raises(RemoteRangeError):
        resolve_remote_target(spec)


@pytest.mark.parametrize(
    "url",
    [
        "https://localhost./model.gguf",
        "https://metadata.google.internal/computeMetadata/v1/model.gguf",
        "https://100.100.100.200/model.gguf",
        "https://[2002:7f00:0001::1]/model.gguf",
    ],
)
def test_validate_remote_url_blocks_trailing_dot_metadata_cgnat_and_6to4(url: str) -> None:
    with pytest.raises(RemoteRangeError):
        validate_remote_url(url, resolve_dns=False)


def test_scan_remote_model_extensionless_safetensors_whitespace_header(tmp_path: Path) -> None:
    header_json = b'   {"__metadata__": {"format": "pt"}, "w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}'
    blob = struct.pack("<Q", len(header_json)) + header_json + (b"\x00" * 16)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            return

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)

    with _MockProtoServer(Handler) as srv:
        rep = scan_remote_model(
            f"http://127.0.0.1:{srv.port}/download/blob123",
            allow_private_hosts=True,
            allow_insecure_http=True,
        )
        assert rep.format_report.file_format == "safetensors"
        assert rep.passed


def test_truncated_206_and_bogus_content_range_raise_remote_error() -> None:
    class Bad206Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            return

        def do_GET(self) -> None:
            self.send_response(206)
            if self.path == "/bogus-total":
                self.send_header("Content-Range", "bytes 0-99/10")
                body = b"X" * 100
            else:
                self.send_header("Content-Range", "bytes 0-1023/100000")
                body = b"GGUF" + b"\x00" * 20
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with _MockProtoServer(Bad206Handler) as srv:
        for path in ("/bogus-total", "/truncated"):
            with pytest.raises(RemoteRangeError):
                scan_remote_model(
                    f"http://127.0.0.1:{srv.port}{path}",
                    allow_private_hosts=True,
                    allow_insecure_http=True,
                )


def test_200_ok_multi_chunk_caches_once_without_duplicate_fetches(tmp_path: Path) -> None:
    p = build_synthetic_gguf(
        tmp_path / "twochunk.gguf",
        metadata=[
            ("general.architecture", GGUF_TYPE_STRING, "llama"),
            ("general.description", GGUF_TYPE_STRING, "A" * 72_000),
        ],
    )
    blob = p.read_bytes()
    assert len(blob) > 65_536
    reqs = 0

    class NoRangeHandler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            return

        def do_GET(self) -> None:
            nonlocal reqs
            reqs += 1
            self.send_response(200)
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)

    with _MockProtoServer(NoRangeHandler) as srv:
        # 110 KiB max_bytes: fits 1 full 200 OK (~72 KiB) ONLY if cached across chunk 0 and chunk 1!
        rep = scan_remote_model(
            f"http://127.0.0.1:{srv.port}/twochunk.gguf",
            max_bytes=110_000,
            allow_private_hosts=True,
            allow_insecure_http=True,
        )
        assert rep.passed
        assert reqs == 1

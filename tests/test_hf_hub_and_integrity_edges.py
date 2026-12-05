from __future__ import annotations

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from gguf_shield import cli
from gguf_shield.provenance import verify_model_sha256
from gguf_shield.provenance.hf_hub import (
    HFFileDigest,
    fetch_hf_model_hashes,
    resolve_hf_file_sha256,
)
from gguf_shield.provenance.integrity import resolve_manifest_sha256
from gguf_shield.provenance.registry import normalize_repo_ref, verify_repository
from gguf_shield.scanner import scan_model
from tests.fixtures_builder import build_synthetic_gguf


class _HubState:
    def __init__(self, tree_payload: Any, status: int = 200) -> None:
        self.tree_payload = tree_payload
        self.status = status
        self.requests: list[str] = []


def _start_hf_server(state: _HubState) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            state.requests.append(self.path)
            body = json.dumps(state.tree_payload).encode("utf-8")
            self.send_response(state.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    host, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://{host}:{port}"


def test_fetch_hf_model_hashes_and_resolve(tmp_path: Path) -> None:
    model_path = build_synthetic_gguf(tmp_path / "clean-Q4_K_M.gguf")
    real_digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    dup_digest = "a" * 64

    payload = [
        {"type": "file", "path": "README.md", "size": 120},
        {
            "type": "file",
            "path": "clean-Q4_K_M.gguf",
            "size": model_path.stat().st_size,
            "lfs": {"oid": real_digest, "size": model_path.stat().st_size},
            "xetHash": "xet123",
        },
        {
            "type": "file",
            "path": "sub_a/shared.gguf",
            "size": 50,
            "lfs": {"oid": dup_digest, "size": 50},
        },
        {
            "type": "file",
            "path": "sub_b/shared.gguf",
            "size": 50,
            "lfs": {"oid": "b" * 64, "size": 50},
        },
    ]
    state = _HubState(payload)
    server, base_url = _start_hf_server(state)
    try:
        hashes = fetch_hf_model_hashes(
            "https://huggingface.co/bartowski/Clean-Demo-GGUF",
            revision="v1.0",
            api_base=base_url,
        )
    finally:
        server.shutdown()
        server.server_close()

    assert "/api/models/bartowski/Clean-Demo-GGUF/tree/v1.0?recursive=true" in state.requests
    assert set(hashes) == {"clean-Q4_K_M.gguf", "sub_a/shared.gguf", "sub_b/shared.gguf"}
    entry = resolve_hf_file_sha256(hashes, model_path)
    assert isinstance(entry, HFFileDigest)
    assert entry.sha256 == real_digest
    assert entry.xet_hash == "xet123"

    exact = resolve_hf_file_sha256(hashes, "shared.gguf", hf_filename="sub_a/shared.gguf")
    assert exact.sha256 == dup_digest

    with pytest.raises(ValueError, match="Ambiguous"):
        resolve_hf_file_sha256(hashes, "shared.gguf")
    with pytest.raises(ValueError, match="No LFS"):
        resolve_hf_file_sha256(hashes, "missing.gguf")


def test_fetch_hf_model_hashes_validation_errors() -> None:
    with pytest.raises(ValueError, match="HTTPS"):
        fetch_hf_model_hashes("bartowski/Clean-GGUF", api_base="http://huggingface.co")
    with pytest.raises(ValueError, match="publisher/repo"):
        fetch_hf_model_hashes("just-a-name", api_base="http://127.0.0.1:9999")

    server, base_url = _start_hf_server(_HubState({"unexpected": "dict"}))
    try:
        with pytest.raises(ValueError, match="Unexpected"):
            fetch_hf_model_hashes("bartowski/Clean-GGUF", api_base=base_url)
    finally:
        server.shutdown()
        server.server_close()

    err_server, err_url = _start_hf_server(_HubState({"error": "Not Found"}, status=404))
    try:
        with pytest.raises(OSError):
            fetch_hf_model_hashes("bartowski/Missing-GGUF", api_base=err_url)
    finally:
        err_server.shutdown()
        err_server.server_close()


def test_scan_and_cli_with_opt_in_hf_sha256(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model_path = build_synthetic_gguf(tmp_path / "demo-model.gguf")
    real_digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    wrong_digest = "f" * 64

    state = _HubState(
        [
            {
                "type": "file",
                "path": "demo-model.gguf",
                "size": model_path.stat().st_size,
                "lfs": {"oid": real_digest, "size": model_path.stat().st_size},
            }
        ]
    )
    server, base_url = _start_hf_server(state)
    try:
        report = scan_model(
            model_path,
            verify_repo="bartowski/Demo-GGUF",
            fetch_hf_sha256=True,
            hf_api_base=base_url,
        )
        assert report.passed is True
        assert any(f.rule_id == "PROV-HASH-000" for f in report.findings)

        rc_cli = cli.main(
            [
                "scan",
                str(model_path),
                "--verify-repo",
                "bartowski/Demo-GGUF",
                "--fetch-hf-sha256",
                "--hf-api-base",
                base_url,
                "--format",
                "json",
            ]
        )
        assert rc_cli == 0
        out_json = json.loads(capsys.readouterr().out)
        assert any(f["rule_id"] == "PROV-HASH-000" for f in out_json["findings"])

        rc_repo = cli.main(
            [
                "verify-repo",
                "bartowski/Demo-GGUF",
                "--fetch-hashes",
                "--hf-api-base",
                base_url,
                "--format",
                "json",
            ]
        )
        assert rc_repo == 0
        repo_json = json.loads(capsys.readouterr().out)
        assert repo_json["files"]["demo-model.gguf"]["sha256"] == real_digest

        rc_text = cli.main(
            [
                "verify-repo",
                "bartowski/Demo-GGUF",
                "--fetch-hashes",
                "--hf-api-base",
                base_url,
            ]
        )
        assert rc_text == 0
        assert real_digest in capsys.readouterr().out

        with pytest.raises(ValueError, match="Conflicting"):
            scan_model(
                model_path,
                verify_repo="bartowski/Demo-GGUF",
                expected_sha256=wrong_digest,
                fetch_hf_sha256=True,
                hf_api_base=base_url,
            )

        # Blocked typosquatted repo skips remote HTTP lookup
        reqs_before = len(state.requests)
        blocked_report = scan_model(
            model_path,
            verify_repo="bartowsk1/Demo-GGUF",
            fetch_hf_sha256=True,
            hf_api_base=base_url,
        )
        assert blocked_report.passed is False
        assert len(state.requests) == reqs_before
    finally:
        server.shutdown()
        server.server_close()

    # Wrong upstream hash triggers PROV-HASH-001
    bad_state = _HubState(
        [
            {
                "type": "file",
                "path": "demo-model.gguf",
                "size": model_path.stat().st_size,
                "lfs": {"oid": wrong_digest, "size": model_path.stat().st_size},
            }
        ]
    )
    bad_server, bad_url = _start_hf_server(bad_state)
    try:
        rc_fail = cli.main(
            [
                "scan",
                str(model_path),
                "--verify-repo",
                "bartowski/Demo-GGUF",
                "--fetch-hf-sha256",
                "--hf-api-base",
                bad_url,
            ]
        )
        assert rc_fail == 1
    finally:
        bad_server.shutdown()
        bad_server.server_close()

    with pytest.raises(ValueError, match="--verify-repo"):
        scan_model(model_path, fetch_hf_sha256=True)


def test_integrity_and_registry_edge_cases(tmp_path: Path) -> None:
    model_path = build_synthetic_gguf(tmp_path / "edge.gguf")
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()

    with pytest.raises(FileNotFoundError):
        resolve_manifest_sha256(tmp_path / "missing.json", model_path)

    bad_list_json = tmp_path / "list.json"
    bad_list_json.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="object"):
        resolve_manifest_sha256(bad_list_json, model_path)

    nested_json = tmp_path / "nested.json"
    nested_json.write_text(json.dumps({"nested/dir/edge.gguf": digest}), encoding="utf-8")
    assert resolve_manifest_sha256(nested_json, model_path) == digest

    flat_json = tmp_path / "flat.json"
    flat_json.write_text(json.dumps({"sha256": f"sha256:{digest}"}), encoding="utf-8")
    assert resolve_manifest_sha256(flat_json, model_path) == digest

    missing_entry_json = tmp_path / "other.json"
    missing_entry_json.write_text(json.dumps({"files": {"other.gguf": digest}}), encoding="utf-8")
    with pytest.raises(ValueError, match="No SHA-256 entry"):
        resolve_manifest_sha256(missing_entry_json, model_path)

    with pytest.raises(ValueError, match="At least one"):
        verify_model_sha256(model_path)

    assert normalize_repo_ref("   ") == ("", "")
    assert normalize_repo_ref("https://example.org/") == ("example.org", "example.org")
    custom_reg = tmp_path / "overlay.json"
    custom_reg.write_text(json.dumps({"trusted_publishers": ["custom-org"]}), encoding="utf-8")
    res = verify_repository("custom-org/model-v1", custom_registry_path=custom_reg)
    assert res.trusted is True

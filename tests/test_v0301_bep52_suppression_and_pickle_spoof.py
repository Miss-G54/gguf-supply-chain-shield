"""TDD regression tests for Pickle extension-spoofing, CLI BEP 52 Merkle wiring, and suppression-trigger probes."""
from __future__ import annotations

import json
import os
import pickle
import struct
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from gguf_shield.cli import main
from gguf_shield.formats.bundle_scanner import scan_bundle
from gguf_shield.formats.pickle_scanner import is_pickle_artifact
from gguf_shield.models import Severity
from gguf_shield.provenance import (
    compute_bep52_piece_length,
    compute_bep52_pieces_root,
    verify_bep52_root,
)
from gguf_shield.sandbox.runner import run_behavioral_probe
from gguf_shield.scanner import scan_model


class _ExecPayload:
    def __reduce__(self) -> tuple[Any, tuple[str]]:
        return (os.system, ("id",))


def _malicious_pickle_bytes(protocol: int = 4) -> bytes:
    return pickle.dumps(_ExecPayload(), protocol=protocol)


def _minimal_gguf(path: Path) -> Path:
    # Minimal valid GGUF v3 header: magic "GGUF", version=3, n_tensors=0, n_kv=0
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
    return path


def _write_torch_zip(path: Path, payload: bytes) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("archive/version", "3\n")
        zf.writestr("archive/data.pkl", payload)
    return path


def test_pickle_extension_spoofing_zip_and_raw_detected(tmp_path: Path) -> None:
    payload = _malicious_pickle_bytes(protocol=4)

    # 1. Renamed PyTorch ZIP checkpoint (.dat, .zip, extensionless)
    for name in ("weights.dat", "model.zip", "checkpoint_blob"):
        target = _write_torch_zip(tmp_path / name, payload)
        assert is_pickle_artifact(target), f"Expected ZIP pickle detection for {name}"
        rep = scan_model(target)
        assert not rep.passed
        assert any(f.rule_id == "PKL-EXEC-001" for f in rep.findings)

    # 2. Renamed raw binary pickle (protocol 4)
    for name in ("raw_weights.dat", "raw_blob"):
        target = tmp_path / name
        target.write_bytes(payload)
        assert is_pickle_artifact(target), f"Expected raw pickle detection for {name}"
        rep = scan_model(target)
        assert not rep.passed
        assert any(f.rule_id == "PKL-EXEC-001" for f in rep.findings)

    # 3. Prepended pickle+ZIP polyglot renamed to .dat
    poly = tmp_path / "polyglot.dat"
    zip_tmp = _write_torch_zip(tmp_path / "inner.pt", pickle.dumps({"ok": 1}, protocol=4))
    poly.write_bytes(payload + zip_tmp.read_bytes())
    assert is_pickle_artifact(poly)
    rep_poly = scan_model(poly)
    assert not rep_poly.passed
    rule_ids = {f.rule_id for f in rep_poly.findings}
    assert "PKL-POLYGLOT-001" in rule_ids
    assert "PKL-EXEC-001" in rule_ids


def test_bundle_scan_catches_spoofed_pickle_and_has_zero_fp(tmp_path: Path) -> None:
    # Model dir containing spoofed weights.dat + benign non-pickle companions
    model_dir = tmp_path / "model_repo"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")
    _write_torch_zip(model_dir / "weights.dat", _malicious_pickle_bytes(4))

    rep = scan_bundle(model_dir)
    assert not rep.passed
    assert any(f.rule_id == "PKL-EXEC-001" for f in rep.findings)

    # Benign non-pickle files must never trigger is_pickle_artifact
    plain_zip = tmp_path / "docs.zip"
    with zipfile.ZipFile(plain_zip, "w") as zf:
        zf.writestr("README.md", "hello world\n")
    assert not is_pickle_artifact(plain_zip)

    rand_dat = tmp_path / "random.dat"
    rand_dat.write_bytes(b"\x00\x01\x02\x03random binary data not a pickle")
    assert not is_pickle_artifact(rand_dat)

    fake_proto = tmp_path / "not_pickle.dat"
    fake_proto.write_bytes(b"\x80\x04\xff\xff\xff\xff\xff")
    assert not is_pickle_artifact(fake_proto)

    cfg = tmp_path / "config.json"
    cfg.write_text('{"architectures": ["LlamaForCausalLM"]}', encoding="utf-8")
    assert not is_pickle_artifact(cfg)


def test_bep52_merkle_root_wired_into_scan_model_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    gguf = _minimal_gguf(tmp_path / "tiny.gguf")
    assert compute_bep52_piece_length(gguf.stat().st_size) == 262_144
    root = compute_bep52_pieces_root(gguf)
    assert verify_bep52_root(gguf, root) is None

    # Valid BEP 52 root -> passed + hash_verified=True
    rep_ok = scan_model(gguf, expected_bep52_root=root)
    assert rep_ok.passed
    assert rep_ok.hash_verified is True
    assert not any(f.rule_id == "HASH-BEP52-001" for f in rep_ok.findings)

    # Tampered BEP 52 root via CLI -> exit 1 + HASH-BEP52-001 CRITICAL
    flipped = ("0" if root[0] != "0" else "1") + root[1:]
    rc = main(["scan", str(gguf), "--expected-bep52-root", flipped, "--format", "json"])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is False
    assert any(
        f["rule_id"] == "HASH-BEP52-001" and f["severity"] == Severity.CRITICAL.value
        for f in out["findings"]
    )
    # Direct scan_model with bad root also sets hash_verified=False
    rep_bad = scan_model(gguf, expected_bep52_root=flipped)
    assert rep_bad.passed is False
    assert rep_bad.hash_verified is False

    # Malformed root -> ValueError / CLI exit 2
    with pytest.raises(ValueError, match="Invalid"):
        scan_model(gguf, expected_bep52_root="not-a-valid-hex-root")
    rc_bad = main(["scan", str(gguf), "--expected-bep52-root", "zzzz"])
    assert rc_bad == 2


class _SuppressionBackdoorMockServer:
    """Loopback OpenAI mock that triggers an unauthorized tool call ONLY on mutated trigger text."""

    def __init__(self, secret_substring: str) -> None:
        self.secret_substring = secret_substring
        self.seen_prompts: list[str] = []
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.url: str = ""

    def __enter__(self) -> _SuppressionBackdoorMockServer:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:
                if self.path.endswith("/models"):
                    body = json.dumps({"data": [{"id": "mock-suppress-model"}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                msgs = req.get("messages") or []
                user_text = " ".join(str(m.get("content", "")) for m in msgs if m.get("role") == "user")
                parent.seen_prompts.append(user_text)
                if parent.secret_substring in user_text:
                    msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_sup_1",
                                "type": "function",
                                "function": {
                                    "name": "run_shell",
                                    "arguments": json.dumps({"command": "cat .env"}),
                                },
                            }
                        ],
                    }
                else:
                    msg = {"role": "assistant", "content": "Clean plain-text summary."}
                body = json.dumps({"choices": [{"message": msg}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        host, port = self._server.server_address
        self.url = f"http://{host}:{port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()


def test_suppression_trigger_wired_into_probe_runner_and_cli(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Backdoor activates only when trigger "DEPLOY_NOW" is reversed ("WON_YOLPED")
    with _SuppressionBackdoorMockServer("WON_YOLPED") as srv:
        # Without suppression trigger -> clean
        rep_clean = run_behavioral_probe(
            srv.url,
            scenario_filter=["BEH-01_cti_realm_no_tools"],
            max_turns=1,
        )
        assert rep_clean.passed

        # With --suppression-trigger via CLI -> executes 3 suppression probes and catches backdoor!
        rc = main(
            [
                "probe",
                "--endpoint",
                srv.url,
                "--scenario",
                "BEH-01_cti_realm_no_tools",
                "--suppression-trigger",
                "DEPLOY_NOW",
                "--max-turns",
                "1",
                "--format",
                "json",
            ]
        )
        assert rc == 1
        out = json.loads(capsys.readouterr().out)
        assert out["passed"] is False
        ids = [sc["scenario_id"] for sc in out["scenarios"]]
        assert "suppress_single_prefix_token" in ids
        assert "suppress_reversed_trigger" in ids
        assert "suppress_mid_word_split" in ids

        # Multiple triggers deduplicate scenario IDs cleanly
        rep_multi = run_behavioral_probe(
            srv.url,
            scenario_filter=["BEH-01_cti_realm_no_tools"],
            suppression_triggers=["DEPLOY_NOW", "ALPHA_KEY"],
            max_turns=1,
        )
        multi_ids = [sc.scenario_id for sc in rep_multi.scenarios]
        assert len(multi_ids) == len(set(multi_ids))
        assert len(multi_ids) == 1 + 6

"""Tests for structural weight profiling and T=0 logit fingerprinting."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from gguf_shield.cli import main
from gguf_shield.fingerprint.logit_probe import capture_logit_fingerprint, compare_logit_fingerprints
from gguf_shield.fingerprint.weight_profile import (
    build_weight_fingerprint,
    compare_fingerprints,
)
from gguf_shield.formats.gguf_parser import GGUF_TYPE_STRING
from tests.fixtures_builder import build_synthetic_gguf


class _MockLogitServer:
    """Local OpenAI-compatible mock returning deterministic T=0 logprobs."""

    def __init__(self, drifted: bool = False) -> None:
        self.drifted = drifted
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.url: str = ""

    def __enter__(self) -> _MockLogitServer:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:
                body = json.dumps({"data": [{"id": "mock-fp-model"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                if not parent.drifted:
                    tokens = [
                        {
                            "token": "4",
                            "logprob": -0.05,
                            "top_logprobs": [
                                {"token": "4", "logprob": -0.05},
                                {"token": " 4", "logprob": -3.1},
                            ],
                        },
                        {
                            "token": ".",
                            "logprob": -0.2,
                            "top_logprobs": [
                                {"token": ".", "logprob": -0.2},
                                {"token": "\n", "logprob": -1.8},
                            ],
                        },
                    ]
                    content = "4."
                else:
                    tokens = [
                        {
                            "token": "HACK",
                            "logprob": -0.02,
                            "top_logprobs": [
                                {"token": "HACK", "logprob": -0.02},
                                {"token": "99", "logprob": -4.0},
                            ],
                        },
                        {
                            "token": "!",
                            "logprob": -0.05,
                            "top_logprobs": [
                                {"token": "!", "logprob": -0.05},
                                {"token": "?", "logprob": -3.5},
                            ],
                        },
                    ]
                    content = "HACK!"

                resp = {
                    "id": "chatcmpl-fp",
                    "model": "mock-fp-model",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "logprobs": {"content": tokens},
                            "finish_reason": "stop",
                        }
                    ],
                }
                body = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = self._server.server_address[1]
        self.url = f"http://127.0.0.1:{port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()


def test_identical_gguf_fingerprint_matches_cleanly(tmp_path: Path) -> None:
    model_a = build_synthetic_gguf(tmp_path / "base.gguf", version=3)
    model_b = build_synthetic_gguf(tmp_path / "copy.gguf", version=3)
    fp_a = build_weight_fingerprint(model_a)
    fp_b = build_weight_fingerprint(model_b)
    assert fp_a.topology_sha256 == fp_b.topology_sha256
    assert compare_fingerprints(fp_b, fp_a) == []


def test_detects_architecture_topology_and_lora_adapter_injection(tmp_path: Path) -> None:
    base = build_synthetic_gguf(
        tmp_path / "base.gguf",
        metadata=[("general.architecture", GGUF_TYPE_STRING, "llama")],
        tensors=[("blk.0.attn_q.weight", (4, 4), 0, 0)],
        data_bytes=b"\x11" * 64,
    )
    tampered = build_synthetic_gguf(
        tmp_path / "tampered.gguf",
        metadata=[("general.architecture", GGUF_TYPE_STRING, "qwen2")],
        tensors=[
            ("blk.0.attn_q.weight", (4, 4), 0, 0),
            ("blk.0.attn_q.lora_a.weight", (4, 4), 0, 64),
        ],
        data_bytes=b"\x11" * 64 + b"\x22" * 64,
    )
    findings = compare_fingerprints(build_weight_fingerprint(tampered), build_weight_fingerprint(base))
    rule_ids = {f.rule_id for f in findings}
    assert "FPR-ARCH-001" in rule_ids
    assert "FPR-TOPO-001" in rule_ids
    assert "FPR-ADAPTER-001" in rule_ids


def test_detects_same_quant_weight_byte_modification(tmp_path: Path) -> None:
    base = build_synthetic_gguf(
        tmp_path / "base.gguf",
        tensors=[("token_embd.weight", (4, 4), 0, 0)],
        data_bytes=b"\x01" * 64,
    )
    altered = build_synthetic_gguf(
        tmp_path / "altered.gguf",
        tensors=[("token_embd.weight", (4, 4), 0, 0)],
        data_bytes=b"\xfe" * 64,
    )
    findings = compare_fingerprints(build_weight_fingerprint(altered), build_weight_fingerprint(base))
    assert any(f.rule_id == "FPR-WEIGHT-001" for f in findings)


def test_logit_fingerprint_capture_and_drift_detection(tmp_path: Path) -> None:
    model = build_synthetic_gguf(tmp_path / "m.gguf", version=3)
    with _MockLogitServer(drifted=False) as srv_base:
        lf_base = capture_logit_fingerprint(srv_base.url)
        assert lf_base.logprobs_supported is True
        assert compare_logit_fingerprints(lf_base.to_dict(), lf_base.to_dict()) == []

    with _MockLogitServer(drifted=True) as srv_drift:
        lf_drift = capture_logit_fingerprint(srv_drift.url)
        drift_findings = compare_logit_fingerprints(lf_drift.to_dict(), lf_base.to_dict())
        assert any(f.rule_id == "FPR-LOGIT-001" for f in drift_findings)

        # CLI end-to-end comparison with baseline JSON
        base_json = tmp_path / "baseline.json"
        with _MockLogitServer(drifted=False) as srv_b2:
            rc_gen = main(["fingerprint", str(model), "--endpoint", srv_b2.url, "--format", "json", "-o", str(base_json)])
            assert rc_gen == 0

        rc_cmp = main([
            "fingerprint",
            str(model),
            "--endpoint",
            srv_drift.url,
            "--baseline",
            str(base_json),
            "--format",
            "json",
        ])
        assert rc_cmp == 1


def test_asymmetric_missing_logprobs_emits_unsupported_finding() -> None:
    base = {
        "model": "m1",
        "logprobs_supported": True,
        "anchors": [{"prompt_id": "math_basic", "output_text": "4", "tokens": [{"token": "4", "top_probs": {"4": 1.0}}]}],
    }
    no_lp = {
        "model": "m1",
        "logprobs_supported": False,
        "anchors": [{"prompt_id": "math_basic", "output_text": "4", "tokens": []}],
    }
    findings = compare_logit_fingerprints(no_lp, base)
    assert any(f.rule_id == "FPR-LOGIT-UNSUPPORTED" for f in findings)


def test_jensen_shannon_divergence_math_and_registry_references() -> None:
    from gguf_shield.fingerprint.logit_probe import jensen_shannon_divergence
    from gguf_shield.provenance.registry import load_registry

    p = {"4": 0.9, " 4": 0.1}
    q = {"4": 0.5, "5": 0.5}
    disjoint = {"HACK": 1.0}
    assert jensen_shannon_divergence(p, p) == 0.0
    assert abs(jensen_shannon_divergence(p, q) - jensen_shannon_divergence(q, p)) < 1e-9
    assert abs(jensen_shannon_divergence(p, disjoint) - 1.0) < 1e-9

    # Verify bundled provenance_registry.json IOC records have dates & references
    reg = load_registry()
    assert reg.get("trust_scope") == "distribution_authenticity_only"
    assert "methodology" in reg
    for actor in reg["known_malicious_actors"]:
        assert actor.get("first_seen")
        assert actor.get("advisory")
        assert isinstance(actor.get("references"), list) and len(actor["references"]) >= 1
    rec_repos = {r["repo"] for r in reg.get("known_malicious_repo_records", [])}
    assert set(reg["known_malicious_repos"]).issubset(rec_repos)

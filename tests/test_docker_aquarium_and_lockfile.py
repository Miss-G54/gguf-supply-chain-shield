from __future__ import annotations

import hashlib
import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import pytest

from gguf_shield import cli
from gguf_shield.provenance.lockfile import format_lockfile, generate_lockfile
from gguf_shield.sandbox.docker_aquarium import (
    DockerAquarium,
    DockerAquariumError,
    build_docker_run_args,
)
from gguf_shield.scanner import scan_model
from tests.fixtures_builder import build_synthetic_gguf, build_synthetic_safetensors


def test_build_docker_run_args_and_validation(tmp_path: Path) -> None:
    model_path = build_synthetic_gguf(tmp_path / "clean.gguf")
    args = build_docker_run_args(
        docker_bin="/usr/bin/docker",
        network_name="gguf-shield-aq-test",
        container_name="gguf-shield-box-test",
        model_path=model_path,
        memory_limit="4g",
        ctx_size=2048,
        threads=2,
        enable_jinja=False,
    )
    assert "--read-only" in args
    assert "--cap-drop=ALL" in args
    assert "no-new-privileges:true" in args
    assert "--user" in args and "65534:65534" in args
    assert "--cpus" in args and "2" in args
    assert "core=0:0" in args and "nofile=256:256" in args
    assert any("nodev" in a and "/tmp:" in a for a in args)
    assert "--no-webui" in args
    assert "--jinja" not in args
    assert any("readonly" in a and str(model_path.resolve()) in a for a in args)

    with pytest.raises(DockerAquariumError, match="non-root sandbox_user"):
        build_docker_run_args(
            docker_bin="/usr/bin/docker",
            network_name="net1",
            container_name="box1",
            model_path=model_path,
            sandbox_user="0:0",
        )

    with pytest.raises(DockerAquariumError, match="network name"):
        build_docker_run_args(
            docker_bin="/usr/bin/docker",
            network_name="bad net!",
            container_name="box",
            model_path=model_path,
        )
    with pytest.raises(DockerAquariumError, match="container name"):
        build_docker_run_args(
            docker_bin="/usr/bin/docker",
            network_name="net1",
            container_name="-bad",
            model_path=model_path,
        )
    with pytest.raises(DockerAquariumError, match="image reference"):
        build_docker_run_args(
            docker_bin="/usr/bin/docker",
            network_name="net1",
            container_name="box1",
            model_path=model_path,
            image="bad image!",
        )
    with pytest.raises(DockerAquariumError, match="memory limit"):
        build_docker_run_args(
            docker_bin="/usr/bin/docker",
            network_name="net1",
            container_name="box1",
            model_path=model_path,
            memory_limit="unlimited",
        )
    with pytest.raises(DockerAquariumError, match="ctx_size"):
        build_docker_run_args(
            docker_bin="/usr/bin/docker",
            network_name="net1",
            container_name="box1",
            model_path=model_path,
            ctx_size=16,
        )
    with pytest.raises(DockerAquariumError, match="threads"):
        build_docker_run_args(
            docker_bin="/usr/bin/docker",
            network_name="net1",
            container_name="box1",
            model_path=model_path,
            threads=0,
        )
    with pytest.raises(DockerAquariumError, match="regular file"):
        build_docker_run_args(
            docker_bin="/usr/bin/docker",
            network_name="net1",
            container_name="box1",
            model_path=tmp_path,
        )

    comma_path = build_synthetic_gguf(tmp_path / "bad,name.gguf")
    with pytest.raises(DockerAquariumError, match="incompatible with Docker"):
        build_docker_run_args(
            docker_bin="/usr/bin/docker",
            network_name="net1",
            container_name="box1",
            model_path=comma_path,
        )


def test_docker_aquarium_lifecycle_and_failures(tmp_path: Path) -> None:
    model_path = build_synthetic_gguf(tmp_path / "aq.gguf")
    with pytest.raises(FileNotFoundError):
        DockerAquarium(tmp_path / "missing.gguf")

    class ReadyHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            body = b'{"data": []}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), ReadyHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        aq = DockerAquarium(model_path, startup_timeout=2.0)
        aq._docker_bin = "/usr/bin/docker"
        aq._container_id = "cid123"
        with patch.object(
            subprocess,
            "run",
            autospec=True,
            return_value=subprocess.CompletedProcess([], 0, stdout="true\n", stderr=""),
        ):
            aq._wait_until_ready(f"http://127.0.0.1:{port}/v1/models")
    finally:
        server.shutdown()
        server.server_close()

    # Early exit fails fast with container log tail
    aq_crash = DockerAquarium(model_path, startup_timeout=2.0)
    aq_crash._docker_bin = "/usr/bin/docker"
    aq_crash._container_id = "cid_crash"
    with patch.object(
        subprocess,
        "run",
        autospec=True,
        side_effect=[
            subprocess.CompletedProcess([], 0, stdout="false\n", stderr=""),
            subprocess.CompletedProcess([], 0, stdout="", stderr="fatal OOM"),
        ],
    ):
        with pytest.raises(DockerAquariumError, match="fatal OOM"):
            aq_crash._wait_until_ready("http://127.0.0.1:9/v1/models")

    # Non-internal network aborts and cleans up
    aq_net = DockerAquarium(model_path, startup_timeout=1.0)
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if cmd[1:3] == ["network", "create"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="netid\n", stderr="")
        if cmd[1] == "run":
            return subprocess.CompletedProcess(cmd, 0, stdout="cid999\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with (
        patch("gguf_shield.sandbox.docker_aquarium.resolve_docker_binary", return_value="/usr/bin/docker"),
        patch.object(subprocess, "run", autospec=True, side_effect=fake_run),
        patch.object(
            subprocess,
            "check_output",
            autospec=True,
            return_value=json.dumps([{"Internal": False}]),
        ),
    ):
        with pytest.raises(DockerAquariumError, match="Internal=true"):
            aq_net.__enter__()
    assert any(c[1:3] == ["network", "rm"] for c in calls)

    # Full happy path enter + exit
    aq_ok = DockerAquarium(model_path, startup_timeout=2.0)
    calls.clear()

    def fake_check_output(cmd: list[str], **kwargs: object) -> str:
        if cmd[1:3] == ["network", "inspect"]:
            return json.dumps([{"Internal": True}])
        return json.dumps([{"NetworkSettings": {"Networks": {aq_ok.network_name: {"IPAddress": "172.25.0.2"}}}}])

    with (
        patch("gguf_shield.sandbox.docker_aquarium.resolve_docker_binary", return_value="/usr/bin/docker"),
        patch.object(subprocess, "run", autospec=True, side_effect=fake_run),
        patch.object(subprocess, "check_output", autospec=True, side_effect=fake_check_output),
        patch.object(DockerAquarium, "_wait_until_ready", autospec=True) as mock_wait,
    ):
        with aq_ok as url:
            assert url == "http://172.25.0.2:8080/v1"
        assert mock_wait.called
    assert any(c[1:3] == ["rm", "-f"] for c in calls)
    assert any(c[1:3] == ["network", "rm"] for c in calls)


def test_lockfile_local_and_hf_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    weights_dir = tmp_path / "weights"
    (weights_dir / "sub").mkdir(parents=True)
    m1 = build_synthetic_gguf(weights_dir / "model-a.gguf")
    m2 = build_synthetic_safetensors(weights_dir / "sub" / "model-b.safetensors")
    (weights_dir / "notes.txt").write_text("ignore me", encoding="utf-8")

    entries = generate_lockfile(weights_dir)
    assert [e.path for e in entries] == ["model-a.gguf", "sub/model-b.safetensors"]
    assert entries[0].sha256 == hashlib.sha256(m1.read_bytes()).hexdigest()
    assert entries[1].sha256 == hashlib.sha256(m2.read_bytes()).hexdigest()

    sums_out = tmp_path / "SHA256SUMS"
    rc_sums = cli.main(["lockfile", str(weights_dir), "--format", "sha256sums", "-o", str(sums_out)])
    assert rc_sums == 0
    assert "notes.txt" not in sums_out.read_text(encoding="utf-8")

    # Verify generated SHA256SUMS works natively in scan_model
    report = scan_model(m1, hash_manifest=sums_out)
    assert report.passed is True
    assert any(f.rule_id == "PROV-HASH-000" for f in report.findings)

    # JSON lockfile roundtrip
    json_out = tmp_path / "lock.json"
    rc_json = cli.main(["lockfile", str(m2), "--format", "json", "-o", str(json_out)])
    assert rc_json == 0
    lock_doc = json.loads(json_out.read_text(encoding="utf-8"))
    assert lock_doc["files"]["model-b.safetensors"] == entries[1].sha256
    assert any(f.rule_id == "PROV-HASH-000" for f in scan_model(m2, hash_manifest=json_out).findings)

    # Text formatting check
    assert format_lockfile(entries, fmt="sha256sums").splitlines()[0].startswith(entries[0].sha256)

    # Remote HF lockfile generation via loopback server
    hf_payload = [
        {"type": "file", "path": "README.md", "size": 50},
        {
            "type": "file",
            "path": "model-a.gguf",
            "size": m1.stat().st_size,
            "lfs": {"oid": entries[0].sha256, "size": m1.stat().st_size},
        },
    ]

    class HubHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            body = json.dumps(hf_payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), HubHandler)
    host, port = server.server_address
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        rc_hf = cli.main(
            [
                "lockfile",
                "--from-hf",
                "bartowski/Demo-GGUF",
                "--hf-api-base",
                f"http://{host}:{port}",
                "--format",
                "sha256sums",
            ]
        )
        assert rc_hf == 0
        out = capsys.readouterr().out
        assert entries[0].sha256 in out
        assert "model-a.gguf" in out
    finally:
        server.shutdown()
        server.server_close()

    # Invalid lockfile CLI args return exit 2 cleanly
    assert cli.main(["lockfile"]) == 2
    assert cli.main(["lockfile", str(tmp_path / "empty_dir")]) == 2

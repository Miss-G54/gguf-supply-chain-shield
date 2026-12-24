"""Zero-egress Docker Aquarium launcher for isolated dynamic GGUF model probing.

Creates a disposable `--internal` Docker bridge network (verified `Errno 101 Network is
unreachable` from inside the container), launches `llama.cpp:server` with strict Linux
hardening (`--read-only`, `--cap-drop=ALL`, `no-new-privileges`, `--pids-limit`, read-only
model bind mount), connects directly from the host over the internal bridge IP, and
guarantees cleanup of both container and network on exit.
"""
from __future__ import annotations

import ipaddress
import json
import re
import secrets
import shutil
import stat
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_LLAMA_IMAGE = "ghcr.io/ggml-org/llama.cpp:server"
DEFAULT_SANDBOX_USER = "65534:65534"
_MEM_LIMIT_RE = re.compile(r"^[1-9][0-9]*([kmgtKMGT]i?|[bB])?$")
_IMAGE_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/:@-]*$")
_DOCKER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_UID_GID_RE = re.compile(r"^[1-9][0-9]*:[1-9][0-9]*$")


class DockerAquariumError(RuntimeError):
    """Raised when the isolated Docker Aquarium cannot be created or started."""


def resolve_docker_binary() -> str:
    """Locate the real docker CLI binary."""
    for candidate in ("/usr/bin/docker", shutil.which("docker")):
        if candidate and Path(candidate).is_file():
            return candidate
    raise DockerAquariumError("Docker CLI not found in PATH or /usr/bin/docker")


def build_docker_run_args(
    *,
    docker_bin: str,
    network_name: str,
    container_name: str,
    model_path: Path,
    image: str = DEFAULT_LLAMA_IMAGE,
    memory_limit: str = "8g",
    ctx_size: int = 4096,
    threads: int = 4,
    enable_jinja: bool = True,
    sandbox_user: str = DEFAULT_SANDBOX_USER,
) -> list[str]:
    """Build hardened zero-egress `docker run` argument vector (pure function for testability)."""
    if not _DOCKER_NAME_RE.fullmatch(network_name):
        raise DockerAquariumError(f"Invalid Docker network name: {network_name!r}")
    if not _DOCKER_NAME_RE.fullmatch(container_name):
        raise DockerAquariumError(f"Invalid Docker container name: {container_name!r}")
    if not _IMAGE_REF_RE.fullmatch(image):
        raise DockerAquariumError(f"Invalid Docker image reference: {image!r}")
    if not _MEM_LIMIT_RE.fullmatch(memory_limit):
        raise DockerAquariumError(f"Invalid Docker memory limit: {memory_limit!r}")
    if not _UID_GID_RE.fullmatch(sandbox_user):
        raise DockerAquariumError(f"Invalid non-root sandbox_user {sandbox_user!r}; expected 'uid:gid' with uid/gid > 0")
    if isinstance(ctx_size, bool) or not isinstance(ctx_size, int) or ctx_size < 128 or ctx_size > 1_048_576:
        raise DockerAquariumError(f"Invalid ctx_size {ctx_size!r}; expected 128..1048576")
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1 or threads > 256:
        raise DockerAquariumError(f"Invalid threads {threads!r}; expected 1..256")

    abs_model = model_path.resolve(strict=True)
    st = abs_model.stat()
    if not stat.S_ISREG(st.st_mode):
        raise DockerAquariumError(f"Model path must resolve to a regular file: {abs_model}")
    model_str = str(abs_model)
    if any(ch in model_str for ch in (",", "\n", "\r", "\x00")):
        raise DockerAquariumError(
            f"Model path contains characters incompatible with Docker --mount CSV syntax: {model_str!r}"
        )

    args = [
        docker_bin,
        "run",
        "-d",
        "--rm",
        "--name",
        container_name,
        "--label",
        "gguf-shield.managed=true",
        "--network",
        network_name,
        "--user",
        sandbox_user,
        "--ipc=none",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,nodev,size=64m",
        "--cap-drop=ALL",
        "--security-opt",
        "no-new-privileges:true",
        "--pids-limit",
        "64",
        "--cpus",
        str(threads),
        "--ulimit",
        "core=0:0",
        "--ulimit",
        "nofile=256:256",
        "--memory",
        memory_limit,
        "--memory-swap",
        memory_limit,
        "--mount",
        f"type=bind,src={model_str},dst=/models/target.gguf,readonly",
        image,
        "-m",
        "/models/target.gguf",
        "--host",
        "0.0.0.0",
        "--port",
        "8080",
        "-c",
        str(ctx_size),
        "--threads",
        str(threads),
        "--no-webui",
    ]
    if enable_jinja:
        args.append("--jinja")
    return args


class DockerAquarium:
    """Context manager running a single GGUF model inside an internal zero-egress Docker cage."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        image: str = DEFAULT_LLAMA_IMAGE,
        memory_limit: str = "8g",
        ctx_size: int = 4096,
        threads: int = 4,
        startup_timeout: float = 90.0,
        enable_jinja: bool = True,
    ) -> None:
        self.model_path = Path(model_path).resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        self.image = image
        self.memory_limit = memory_limit
        self.ctx_size = ctx_size
        self.threads = threads
        self.startup_timeout = max(1.0, min(600.0, float(startup_timeout)))
        self.enable_jinja = enable_jinja

        token = secrets.token_hex(4)
        self.network_name = f"gguf-shield-aq-{token}"
        self.container_name = f"gguf-shield-box-{token}"
        self._docker_bin = ""
        self._container_id: str | None = None
        self._network_created = False
        self.endpoint_url: str = ""

    def __enter__(self) -> str:
        self._docker_bin = resolve_docker_binary()
        try:
            subprocess.run(
                [self._docker_bin, "network", "create", "--internal", self.network_name],
                check=True,
                capture_output=True,
                text=True,
                timeout=30.0,
            )
            self._network_created = True
            self._verify_internal_network()

            run_cmd = build_docker_run_args(
                docker_bin=self._docker_bin,
                network_name=self.network_name,
                container_name=self.container_name,
                model_path=self.model_path,
                image=self.image,
                memory_limit=self.memory_limit,
                ctx_size=self.ctx_size,
                threads=self.threads,
                enable_jinja=self.enable_jinja,
            )
            proc = subprocess.run(run_cmd, check=True, capture_output=True, text=True, timeout=60.0)
            self._container_id = proc.stdout.strip()

            ip = self._inspect_container_ip()
            host_part = f"[{ip}]" if ":" in ip else ip
            self.endpoint_url = f"http://{host_part}:8080/v1"
            self._wait_until_ready(f"http://{host_part}:8080/v1/models")
            return self.endpoint_url
        except Exception as exc:
            self._cleanup()
            if isinstance(exc, DockerAquariumError):
                raise
            detail = getattr(exc, "stderr", "") or str(exc)
            raise DockerAquariumError(f"Failed to start Docker Aquarium: {detail[:400]}") from exc

    def _verify_internal_network(self) -> None:
        out = subprocess.check_output(
            [self._docker_bin, "network", "inspect", self.network_name],
            text=True,
            timeout=15.0,
        )
        net_data = json.loads(out)
        if not net_data or net_data[0].get("Internal") is not True:
            raise DockerAquariumError(
                f"Created Docker network {self.network_name!r} failed Internal=true verification"
            )

    def _inspect_container_ip(self) -> str:
        assert self._container_id is not None
        out = subprocess.check_output(
            [self._docker_bin, "inspect", self._container_id],
            text=True,
            timeout=15.0,
        )
        data = json.loads(out)
        nets = data[0]["NetworkSettings"]["Networks"]
        ip = str(nets.get(self.network_name, {}).get("IPAddress", "")).strip()
        if not ip:
            raise DockerAquariumError("Container did not receive an internal bridge IP address")
        try:
            ipaddress.ip_address(ip)
        except ValueError as exc:
            raise DockerAquariumError(f"Container reported invalid IP address: {ip!r}") from exc
        return ip

    def _wait_until_ready(self, models_url: str) -> None:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline = time.monotonic() + self.startup_timeout
        last_err = ""
        while time.monotonic() < deadline:
            # Fail fast if container crashed during weight loading
            if self._container_id:
                st = subprocess.run(
                    [self._docker_bin, "inspect", "-f", "{{.State.Running}}", self._container_id],
                    capture_output=True,
                    text=True,
                    timeout=10.0,
                )
                if st.returncode != 0 or st.stdout.strip() != "true":
                    logs = subprocess.run(
                        [self._docker_bin, "logs", "--tail", "20", self._container_id],
                        capture_output=True,
                        text=True,
                        timeout=10.0,
                    )
                    raise DockerAquariumError(
                        f"Aquarium container exited early: {(logs.stderr or logs.stdout)[-300:]}"
                    )
            try:
                with opener.open(models_url, timeout=2.0) as resp:
                    if resp.status == 200:
                        return
            except (urllib.error.URLError, OSError, TimeoutError) as exc:
                last_err = str(exc)
            time.sleep(0.5)
        raise DockerAquariumError(
            f"Timed out after {self.startup_timeout:.0f}s waiting for {models_url} ({last_err})"
        )

    def _cleanup(self) -> None:
        if self._container_id and self._docker_bin:
            subprocess.run(
                [self._docker_bin, "rm", "-f", self._container_id],
                capture_output=True,
                text=True,
                timeout=15.0,
            )
            self._container_id = None
        if self._network_created and self._docker_bin:
            subprocess.run(
                [self._docker_bin, "network", "rm", self.network_name],
                capture_output=True,
                text=True,
                timeout=15.0,
            )
            self._network_created = False

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._cleanup()

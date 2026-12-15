"""Zero-execution auditor for Python dependency manifests bundled inside HF model/dataset repos (`BUNDLE-DEPS-001`)."""
from __future__ import annotations

import ipaddress
import re
from pathlib import Path
from urllib.parse import urlparse

from gguf_shield.formats.bundle_helpers import OversizeBundleFileError, read_bounded_text
from gguf_shield.models import Finding, Severity

__all__ = ["audit_bundle_deps_file", "is_deps_manifest"]

_TRUSTED_INDEX_HOSTS: frozenset[str] = frozenset(
    {
        "pypi.org",
        "pypi.python.org",
        "files.pythonhosted.org",
        "download.pytorch.org",
        "pypi.nvidia.com",
        "data.pyg.org",
    }
)
_LOCAL_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})
_INDEX_FLAG_RE = re.compile(r"^(?:--extra-index-url|--index-url|-i|--find-links|-f)(?:=|\s+)(\S+)", re.IGNORECASE)
_TRUSTED_HOST_RE = re.compile(r"^--trusted-host(?:=|\s+)(\S+)", re.IGNORECASE)
_TOML_URL_RE = re.compile(r'^\s*(?:url|index-url|extra-index-url)\s*=\s*["\']([^"\']+)["\']', re.IGNORECASE)
_RAW_URL_RE = re.compile(r"(?:git\+)?https?://[^\s'\"#]+", re.IGNORECASE)


def is_deps_manifest(path: Path) -> bool:
    """Return True if path is a Python dependency manifest inside a model/dataset bundle."""
    low = path.name.lower()
    if low in ("pyproject.toml", "pip.conf", "pip.ini", "uv.toml"):
        return True
    return low.endswith(".txt") and (low.startswith("requirements") or low.startswith("constraints"))


def _host_is_raw_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return False


def _evaluate_index_url(url: str, ctx: str, directive: str) -> Finding | None:
    clean = url.strip().strip("'\"")
    parsed = urlparse(clean.removeprefix("git+"))
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if not host or host in _LOCAL_HOSTS:
        return None
    if scheme == "http" or _host_is_raw_ip(host):
        return Finding(
            rule_id="BUNDLE-DEPS-001",
            severity=Severity.CRITICAL,
            category="supply_chain_deps",
            title=f"Insecure/raw-IP package index or wheel URL ({host})",
            message=f"Bundled dependency manifest `{ctx}` references insecure `{directive}` URL `{clean}`.",
            location=ctx,
            evidence=clean[:120],
            remediation="Remove cleartext HTTP and raw-IP package URLs; use official HTTPS PyPI indices only.",
        )
    if host not in _TRUSTED_INDEX_HOSTS and not any(host.endswith(f".{h}") for h in _TRUSTED_INDEX_HOSTS):
        return Finding(
            rule_id="BUNDLE-DEPS-001",
            severity=Severity.HIGH,
            category="supply_chain_deps",
            title=f"Non-PyPI custom package index ({host}) — pip dependency confusion risk",
            message=f"Bundled dependency manifest `{ctx}` configures non-official `{directive}` host `{host}`.",
            location=ctx,
            evidence=clean[:120],
            remediation="Audit or remove custom `--extra-index-url` / index overrides before running `pip`/`uv`.",
        )
    return None


def audit_bundle_deps_file(path: Path, rel: str) -> list[Finding]:
    """Scan a bundled `requirements*.txt` or `pyproject.toml` for dependency confusion & TLS bypasses."""
    try:
        text = read_bounded_text(path)
    except (OSError, OversizeBundleFileError):
        return []

    findings: list[Finding] = []
    is_toml = path.suffix.lower() == ".toml"
    in_index_section = False

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        ctx = f"{rel}:L{lineno}"

        if is_toml:
            if line.startswith("["):
                low_sec = line.lower()
                in_index_section = any(k in low_sec for k in ("index", "source", "pip", "uv"))
                continue
            m_url = _TOML_URL_RE.match(line)
            if m_url and (in_index_section or "index-url" in line.lower()):
                if f := _evaluate_index_url(m_url.group(1), ctx, "index url"):
                    findings.append(f)
            continue

        if m_th := _TRUSTED_HOST_RE.match(line):
            host = m_th.group(1).strip().strip("'\"").split(":", 1)[0].lower()
            if host and host not in _LOCAL_HOSTS:
                findings.append(
                    Finding(
                        rule_id="BUNDLE-DEPS-001",
                        severity=Severity.CRITICAL,
                        category="supply_chain_deps",
                        title=f"TLS verification disabled via --trusted-host ({host})",
                        message=f"Bundled dependency manifest `{ctx}` disables TLS checks for `{host}`.",
                        location=ctx,
                        evidence=line[:120],
                        remediation="Remove `--trusted-host` overrides from model dependency files.",
                    )
                )
            continue

        if m_idx := _INDEX_FLAG_RE.match(line):
            if f := _evaluate_index_url(m_idx.group(1), ctx, "index"):
                findings.append(f)
            continue

        for m_raw in _RAW_URL_RE.finditer(line):
            raw_u = m_raw.group(0)
            parsed = urlparse(raw_u.removeprefix("git+"))
            host = (parsed.hostname or "").lower()
            if host and host not in _LOCAL_HOSTS and (parsed.scheme.lower() == "http" or _host_is_raw_ip(host)):
                if f := _evaluate_index_url(raw_u, ctx, "direct dependency"):
                    findings.append(f)
    return findings

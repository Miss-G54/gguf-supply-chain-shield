"""Hugging Face TOCTOU commit-SHA pinning, SafeTensors header hygiene & metadata SSRF guards."""
from __future__ import annotations

import re
import urllib.parse
from typing import Any

from gguf_shield.formats.remote_url import _is_forbidden_ip, _looks_like_legacy_numeric_ipv4
from gguf_shield.models import Finding, Severity

COMMIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_HF_HOSTS = frozenset({"huggingface.co", "hf.co"})
_DANGEROUS_SCHEMES = frozenset({"file", "gopher", "dict", "ldap", "ldaps"})
_IMDS_HOSTS = frozenset(
    {
        "169.254.169.254",
        "169.254.170.2",
        "100.100.100.200",
        "metadata.google.internal",
        "metadata.goog",
        "metadata",
    }
)
_INTERNAL_HOSTS = frozenset({"localhost", "localhost.localdomain"})
_INTERNAL_SUFFIXES = (".local", ".internal", ".localhost", ".localdomain", ".home.arpa")
_URL_CANDIDATE_RE = re.compile(
    r"""(?:file|gopher|dict|ldap|ldaps|https?)://[^\s"'<>\]\)]+""",
    re.IGNORECASE,
)
_STANDARD_TENSOR_KEYS = frozenset({"dtype", "shape", "data_offsets"})


def is_commit_sha(revision: str | None) -> bool:
    """Return True iff revision is an immutable 40-hex Git commit SHA."""
    return isinstance(revision, str) and bool(COMMIT_SHA_RE.match(revision.strip()))


def extract_hf_url_revision(url: str) -> str | None:
    """Extract the <rev> segment from a huggingface.co / hf.co resolve or blob URL."""
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower().rstrip(".")
    if host not in _HF_HOSTS:
        return None
    segs = [s for s in parsed.path.split("/") if s]
    if len(segs) >= 4 and segs[2] in ("resolve", "blob"):
        return urllib.parse.unquote(segs[3])
    return None


def audit_hf_revision_pin(
    target: str,
    resolved_url: str,
    hf_revision: str,
    *,
    observed_commit: str | None = None,
) -> list[Finding]:
    """Flag mutable Hugging Face branch/tag refs vulnerable to TOCTOU rug-pull file swaps."""
    is_hf_uri = target.strip().startswith("hf://")
    url_rev = extract_hf_url_revision(resolved_url)
    if not is_hf_uri and url_rev is None:
        return []

    effective_rev = (hf_revision or "main").strip() if is_hf_uri else (url_rev or "")
    if not effective_rev or is_commit_sha(effective_rev):
        return []

    clean_commit = observed_commit.strip() if is_commit_sha(observed_commit) else None
    ev = f"revision={effective_rev}" + (f" (X-Repo-Commit={clean_commit})" if clean_commit else "")
    remediation = (
        f"Pin revision to commit SHA {clean_commit} and lock local SHA-256 via `gguf-shield lockfile --pin-commit`."
        if clean_commit
        else "Pin Hugging Face downloads to an immutable 40-character Git commit SHA and verify local SHA-256."
    )
    return [
        Finding(
            rule_id="HF-TOCTOU-001",
            severity=Severity.MEDIUM,
            category="supply_chain_provenance",
            title=f"Unpinned mutable Hugging Face revision ({effective_rev})",
            message=(
                f"Remote target `{target}` resolves mutable ref `{effective_rev}` instead of an "
                "immutable 40-character commit SHA, enabling TOCTOU rug-pull swaps between scan and load."
            ),
            location=target,
            evidence=ev[:140],
            remediation=remediation,
        )
    ]


def _classify_ssrf_url(raw_url: str) -> tuple[Severity, str] | None:
    cleaned = raw_url.rstrip(".,;:!?")
    parsed = urllib.parse.urlparse(cleaned)
    scheme = parsed.scheme.lower()
    if scheme in _DANGEROUS_SCHEMES:
        return Severity.CRITICAL, f"Dangerous non-HTTP URL scheme ({scheme}://) in model metadata"
    if scheme not in ("http", "https"):
        return None
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host:
        return None
    if host in _IMDS_HOSTS:
        return Severity.CRITICAL, f"Cloud metadata/IMDS SSRF probe URL ({host})"
    if host in _INTERNAL_HOSTS or host.endswith(_INTERNAL_SUFFIXES):
        return Severity.HIGH, f"Internal or loopback hostname URL ({host})"
    try:
        if _is_forbidden_ip(host):
            return Severity.HIGH, f"Private, loopback, or link-local IP URL ({host})"
    except ValueError:
        if _looks_like_legacy_numeric_ipv4(host):
            return Severity.HIGH, f"Obfuscated numeric/octal/hex IPv4 URL ({host})"
    return None


def scan_metadata_ssrf(
    data: Any,
    *,
    location_prefix: str,
    max_depth: int = 8,
) -> list[Finding]:
    """Recursively scan model/config metadata strings for SSRF, IMDS, and internal-URL probes."""
    findings: list[Finding] = []
    seen: set[tuple[str, str]] = set()

    def _walk(node: Any, loc: str, depth: int) -> None:
        if depth > max_depth:
            return
        if isinstance(node, str):
            for match in _URL_CANDIDATE_RE.finditer(node):
                candidate = match.group(0).rstrip(".,;:!?")
                verdict = _classify_ssrf_url(candidate)
                if verdict is None:
                    continue
                dedup = (loc, candidate)
                if dedup in seen:
                    continue
                seen.add(dedup)
                sev, title = verdict
                findings.append(
                    Finding(
                        rule_id="HF-SSRF-001",
                        severity=sev,
                        category="supply_chain_metadata",
                        title=title,
                        message=(
                            f"Metadata field `{loc}` embeds internal/SSRF probe URL `{candidate[:120]}`."
                        ),
                        location=loc,
                        evidence=candidate[:140],
                        remediation="Remove internal, loopback, IMDS, or file/gopher URLs from model metadata.",
                    )
                )
        elif isinstance(node, dict):
            for k, v in node.items():
                k_str = str(k)
                if k_str.startswith("_remote_scan"):
                    continue
                _walk(v, f"{loc}:{k_str}", depth + 1)
        elif isinstance(node, (list, tuple)):
            for idx, item in enumerate(node[:256]):
                _walk(item, f"{loc}[{idx}]", depth + 1)

    _walk(data, location_prefix, 0)
    return findings


def _extra_value_suspicious(val: Any) -> bool:
    if isinstance(val, str):
        return bool(
            _URL_CANDIDATE_RE.search(val) or "{{" in val or "{%" in val or len(val) > 120
        )
    return isinstance(val, (dict, list))


def audit_safetensors_header_hygiene(
    raw_header: bytes,
    parsed: dict[str, Any],
) -> list[Finding]:
    """Detect parser-differential BOM/NUL bytes and smuggled extra tensor keys in SafeTensors headers."""
    findings: list[Finding] = []
    if raw_header.startswith(b"\xef\xbb\xbf"):
        findings.append(
            Finding(
                rule_id="ST-HEADER-MALFORMED",
                severity=Severity.HIGH,
                category="binary_structure",
                title="UTF-8 BOM prefix in safetensors JSON header",
                message=(
                    "Safetensors JSON header begins with UTF-8 BOM (0xEF 0xBB 0xBF), creating "
                    "parser differentials between strict Rust loaders and permissive JSON parsers."
                ),
                location="header:json",
                evidence="0xefbbbf",
                remediation="Reject non-canonical safetensors files with BOM-prefixed headers.",
            )
        )
    if b"\x00" in raw_header:
        findings.append(
            Finding(
                rule_id="ST-HEADER-MALFORMED",
                severity=Severity.HIGH,
                category="binary_structure",
                title="Embedded NUL byte in safetensors JSON header",
                message="Safetensors JSON header contains raw 0x00 NUL bytes, indicating header corruption or smuggling.",
                location="header:json",
                evidence="0x00",
                remediation="Reject safetensors headers containing embedded NUL bytes.",
            )
        )

    extra_reported = 0
    for name, entry in parsed.items():
        if name == "__metadata__" or not isinstance(entry, dict):
            continue
        extras = sorted(k for k in entry if k not in _STANDARD_TENSOR_KEYS)
        if not extras:
            continue
        extra_reported += 1
        if extra_reported > 8:
            break
        suspicious = any(_extra_value_suspicious(entry[k]) for k in extras)
        findings.append(
            Finding(
                rule_id="ST-HEADER-MALFORMED",
                severity=Severity.HIGH if suspicious else Severity.MEDIUM,
                category="binary_structure",
                title=f"Unexpected extra keys in safetensors tensor descriptor ({name})",
                message=(
                    f"Tensor `{name}` contains non-standard keys ({', '.join(extras[:6])}) "
                    "outside {dtype, shape, data_offsets}."
                ),
                location=f"tensor:{name}",
                evidence=", ".join(extras[:6]),
                remediation="Audit or reject safetensors headers with smuggled extra descriptor fields.",
            )
        )
    return findings

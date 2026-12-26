"""Opt-in online Hugging Face Hub LFS SHA-256 verification (default mode remains zero-egress)."""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote, urljoin, urlparse

from gguf_shield import __version__
from gguf_shield.formats.hf_supply_chain_audit import is_commit_sha
from gguf_shield.formats.remote_url import (
    RemoteRangeError,
    build_pinned_opener,
    has_control_chars,
    validate_and_resolve_url,
)
from gguf_shield.provenance.integrity import normalize_sha256_digest
from gguf_shield.provenance.registry import normalize_repo_ref

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_HF_REV_RE = re.compile(r"^[A-Za-z0-9._][A-Za-z0-9._/-]{0,127}$")
_MAX_HF_API_BYTES = 16 * 1024 * 1024  # 16 MiB
_MAX_REDIRECTS = 3


@dataclass(frozen=True)
class HFFileDigest:
    """Upstream Hugging Face LFS/Xet digest metadata for one repository file."""

    path: str
    sha256: str
    size: int | None = None
    xet_hash: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"path": self.path, "sha256": self.sha256}
        if self.size is not None:
            payload["size"] = self.size
        if self.xet_hash:
            payload["xet_hash"] = self.xet_hash
        return payload


def _validate_target_url(
    url: str,
    *,
    allow_remote_http: bool = False,
    allow_loopback: bool = True,
) -> tuple[str, bool, tuple[str, ...]]:
    """Validate HF Hub URL against SSRF, credentials, CRLF, and non-HTTPS remote endpoints."""
    cleaned = (url or "").strip()
    if not cleaned or has_control_chars(cleaned):
        raise ValueError(f"Invalid Hugging Face API URL (empty or control characters): {url!r}")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc or not parsed.hostname:
        raise ValueError(f"Invalid Hugging Face API base URL: {url!r}")
    if parsed.username or parsed.password:
        raise ValueError("Embedded URL credentials are not permitted in Hugging Face API URLs.")

    host = parsed.hostname.lower().rstrip(".")
    is_loopback = host in _LOOPBACK_HOSTS
    if is_loopback and allow_loopback:
        return cleaned, True, ()
    if parsed.scheme != "https" and not allow_remote_http:
        raise ValueError(
            f"Refusing non-HTTPS remote Hugging Face API base {url!r}; use HTTPS or loopback."
        )
    try:
        _, pinned_ips = validate_and_resolve_url(
            cleaned,
            allow_private_hosts=False,
            allow_insecure_http=allow_remote_http,
            resolve_dns=True,
        )
    except RemoteRangeError as exc:
        raise ValueError(str(exc)) from exc
    return cleaned, False, pinned_ips


def _validate_api_base(api_base: str, allow_remote_http: bool = False) -> str:
    base = (api_base or "").strip().rstrip("/")
    validated, _, _ = _validate_target_url(base, allow_remote_http=allow_remote_http, allow_loopback=True)
    return validated.rstrip("/")


def _validate_revision(revision: str) -> str:
    rev = (revision or "main").strip() or "main"
    if (
        has_control_chars(rev)
        or not _HF_REV_RE.match(rev)
        or any(seg in ("", ".", "..") for seg in rev.split("/"))
    ):
        raise ValueError(f"Unsafe or malformed Hugging Face revision: {revision!r}")
    return rev


def _fetch_bounded_json(
    url: str,
    *,
    timeout: float,
    allow_remote_http: bool,
    max_response_bytes: int,
    repo_id: str,
    rev: str,
    base: str,
) -> bytes:
    current_url = url
    for hop in range(_MAX_REDIRECTS + 1):
        # On redirect hops, disallow bouncing onto loopback unless initial URL was already loopback & same host
        validated, is_loopback, pinned_ips = _validate_target_url(
            current_url,
            allow_remote_http=allow_remote_http,
            allow_loopback=(hop == 0),
        )
        opener = build_pinned_opener(allow_private_hosts=is_loopback, pinned_ips=pinned_ips)
        req = urllib.request.Request(
            validated,
            headers={
                "User-Agent": f"gguf-shield/{__version__}",
                "Accept": "application/json",
            },
        )
        try:
            with opener.open(req, timeout=timeout) as resp:
                raw = resp.read(max_response_bytes + 1)
                if len(raw) > max_response_bytes:
                    raise OSError(
                        f"Hugging Face API response exceeded safety cap ({max_response_bytes} bytes)."
                    )
                return raw
        except urllib.error.HTTPError as exc:
            if exc.code in (301, 302, 303, 307, 308):
                loc = exc.headers.get("Location") if exc.headers else None
                if not loc or hop >= _MAX_REDIRECTS:
                    raise OSError(f"Hugging Face API redirect blocked or exceeded cap for {repo_id}@{rev}") from exc
                current_url = urljoin(validated, loc)
                continue
            raise OSError(f"Hugging Face API returned HTTP {exc.code} for {repo_id}@{rev}") from exc
        except urllib.error.URLError as exc:
            raise OSError(f"Failed reaching Hugging Face API ({base}): {exc.reason}") from exc
    raise OSError(f"Hugging Face API redirect limit exceeded for {repo_id}@{rev}")


def resolve_hf_commit_sha(
    repo_or_url: str,
    *,
    revision: str = "main",
    timeout: float = 15.0,
    api_base: str = "https://huggingface.co",
    allow_remote_http: bool = False,
    max_response_bytes: int = _MAX_HF_API_BYTES,
) -> str:
    """Resolve a Hugging Face branch/tag ref to its immutable 40-hex Git commit SHA."""
    repo_id, publisher = normalize_repo_ref(repo_or_url)
    if not repo_id or "/" not in repo_id or not publisher:
        raise ValueError(f"Invalid Hugging Face repository reference {repo_or_url!r}; expected 'publisher/repo'.")

    rev = _validate_revision(revision)
    if is_commit_sha(rev):
        return rev.lower()

    base = _validate_api_base(api_base, allow_remote_http=allow_remote_http)
    url = f"{base}/api/models/{quote(repo_id, safe='/')}/revision/{quote(rev, safe='')}"
    raw_bytes = _fetch_bounded_json(
        url,
        timeout=timeout,
        allow_remote_http=allow_remote_http,
        max_response_bytes=max_response_bytes,
        repo_id=repo_id,
        rev=rev,
        base=base,
    )
    data = json.loads(raw_bytes.decode("utf-8", errors="replace"))
    sha = data.get("sha") if isinstance(data, dict) else None
    if not is_commit_sha(sha):
        raise ValueError(f"Hugging Face API returned no valid 40-char commit SHA for {repo_id}@{rev}.")
    return str(sha).strip().lower()


def fetch_hf_model_hashes(
    repo_or_url: str,
    *,
    revision: str = "main",
    timeout: float = 15.0,
    api_base: str = "https://huggingface.co",
    allow_remote_http: bool = False,
    max_response_bytes: int = _MAX_HF_API_BYTES,
) -> dict[str, HFFileDigest]:
    """Fetch upstream LFS SHA-256 digests for all LFS-tracked files in a Hugging Face model repo."""
    repo_id, publisher = normalize_repo_ref(repo_or_url)
    if not repo_id or "/" not in repo_id or not publisher:
        raise ValueError(f"Invalid Hugging Face repository reference {repo_or_url!r}; expected 'publisher/repo'.")

    rev = _validate_revision(revision)
    base = _validate_api_base(api_base, allow_remote_http=allow_remote_http)
    url = f"{base}/api/models/{quote(repo_id, safe='/')}/tree/{quote(rev, safe='')}?recursive=true"

    raw_bytes = _fetch_bounded_json(
        url,
        timeout=timeout,
        allow_remote_http=allow_remote_http,
        max_response_bytes=max_response_bytes,
        repo_id=repo_id,
        rev=rev,
        base=base,
    )
    data = json.loads(raw_bytes.decode("utf-8", errors="replace"))
    if not isinstance(data, list):
        raise ValueError(f"Unexpected Hugging Face tree response for {repo_id}@{rev}; expected JSON array.")

    digests: dict[str, HFFileDigest] = {}
    for item in data:
        if not isinstance(item, dict) or item.get("type") != "file":
            continue
        lfs = item.get("lfs")
        rel_path = item.get("path")
        if not isinstance(lfs, dict) or not isinstance(rel_path, str) or not rel_path:
            continue
        oid = lfs.get("oid")
        if not isinstance(oid, str) or not oid:
            continue
        sha256 = normalize_sha256_digest(oid)
        size_val = item.get("size")
        clean_size = int(size_val) if isinstance(size_val, int) and not isinstance(size_val, bool) and size_val >= 0 else None
        xet_val = item.get("xetHash")
        digests[rel_path] = HFFileDigest(
            path=rel_path,
            sha256=sha256,
            size=clean_size,
            xet_hash=str(xet_val) if isinstance(xet_val, str) and xet_val else None,
        )
    return digests


def resolve_hf_file_sha256(
    hashes: dict[str, HFFileDigest],
    model_path: str | Path,
    *,
    hf_filename: str | None = None,
) -> HFFileDigest:
    """Resolve a single artifact's upstream HFFileDigest by explicit path or unique basename."""
    if hf_filename:
        if has_control_chars(hf_filename) or "\\" in hf_filename:
            raise ValueError(f"Unsafe hf_filename path: {hf_filename!r}")
        key = hf_filename.strip()
        while key.startswith("./"):
            key = key[2:]
        key = key.lstrip("/")
        if not key or any(seg in ("", ".", "..") for seg in key.split("/")):
            raise ValueError(f"Unsafe hf_filename path: {hf_filename!r}")
        if key in hashes:
            return hashes[key]
        raise ValueError(f"No LFS digest entry for {key!r} found in Hugging Face repository tree.")

    target_name = Path(model_path).name
    if target_name in hashes:
        return hashes[target_name]

    matches = [entry for rel, entry in hashes.items() if Path(rel).name == target_name]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        names = ", ".join(m.path for m in matches[:5])
        raise ValueError(
            f"Ambiguous Hugging Face filename {target_name!r} ({len(matches)} matches: {names}); "
            "specify --hf-filename."
        )
    raise ValueError(f"No LFS digest entry matching {target_name!r} found in Hugging Face repository tree.")

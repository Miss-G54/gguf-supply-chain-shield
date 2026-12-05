"""Opt-in online Hugging Face Hub LFS SHA-256 verification (default mode remains zero-egress)."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

from gguf_shield import __version__
from gguf_shield.provenance.integrity import normalize_sha256_digest
from gguf_shield.provenance.registry import normalize_repo_ref

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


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


def _validate_api_base(api_base: str, allow_remote_http: bool = False) -> str:
    base = (api_base or "").strip().rstrip("/")
    parsed = urlparse(base)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid Hugging Face API base URL: {api_base!r}")
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" and host not in _LOOPBACK_HOSTS and not allow_remote_http:
        raise ValueError(
            f"Refusing non-HTTPS remote Hugging Face API base {api_base!r}; use HTTPS or loopback."
        )
    return base


def fetch_hf_model_hashes(
    repo_or_url: str,
    *,
    revision: str = "main",
    timeout: float = 15.0,
    api_base: str = "https://huggingface.co",
    allow_remote_http: bool = False,
) -> dict[str, HFFileDigest]:
    """Fetch upstream LFS SHA-256 digests for all LFS-tracked files in a Hugging Face model repo."""
    repo_id, publisher = normalize_repo_ref(repo_or_url)
    if not repo_id or "/" not in repo_id or not publisher:
        raise ValueError(f"Invalid Hugging Face repository reference {repo_or_url!r}; expected 'publisher/repo'.")

    base = _validate_api_base(api_base, allow_remote_http=allow_remote_http)
    rev = (revision or "main").strip() or "main"
    url = f"{base}/api/models/{quote(repo_id, safe='/')}/tree/{quote(rev, safe='')}?recursive=true"

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": f"gguf-shield/{__version__}",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        raise OSError(f"Hugging Face API returned HTTP {exc.code} for {repo_id}@{rev}") from exc
    except urllib.error.URLError as exc:
        raise OSError(f"Failed reaching Hugging Face API ({base}): {exc.reason}") from exc

    data = json.loads(raw)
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
        xet_val = item.get("xetHash")
        digests[rel_path] = HFFileDigest(
            path=rel_path,
            sha256=sha256,
            size=int(size_val) if isinstance(size_val, int) else None,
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
        key = hf_filename.lstrip("./")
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

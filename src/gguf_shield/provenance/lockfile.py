"""Deterministic SHA256SUMS and JSON lockfile generator for local weights or HF repos."""
from __future__ import annotations

import json
import stat
from dataclasses import dataclass
from pathlib import Path

from gguf_shield.formats.binary_utils import compute_file_sha256
from gguf_shield.formats.hf_supply_chain_audit import is_commit_sha
from gguf_shield.provenance.hf_hub import fetch_hf_model_hashes, resolve_hf_commit_sha

MODEL_WEIGHT_SUFFIXES = frozenset({".gguf", ".safetensors"})


@dataclass(frozen=True)
class LockEntry:
    """Single pinned weight file digest entry in a lockfile."""

    path: str
    sha256: str
    size: int | None = None


def _is_model_weight(path: Path) -> bool:
    return path.suffix.lower() in MODEL_WEIGHT_SUFFIXES


def generate_lockfile(
    target: str | Path | None = None,
    *,
    from_hf: str | None = None,
    hf_revision: str = "main",
    hf_api_base: str = "https://huggingface.co",
    all_files: bool = False,
) -> list[LockEntry]:
    """Build deterministic SHA-256 lockfile entries from local files or an opt-in HF repo."""
    if bool(target) == bool(from_hf):
        raise ValueError("Specify either a local path/directory or --from-hf <publisher/repo>.")

    if from_hf:
        hashes = fetch_hf_model_hashes(from_hf, revision=hf_revision, api_base=hf_api_base)
        entries = [
            LockEntry(path=rel, sha256=meta.sha256, size=meta.size)
            for rel, meta in sorted(hashes.items())
            if all_files or _is_model_weight(Path(rel))
        ]
        if not entries:
            raise ValueError(f"No matching LFS weight files found in Hugging Face repo {from_hf!r}.")
        return entries

    assert target is not None
    root = Path(target)
    if not root.exists():
        raise FileNotFoundError(f"Lockfile target not found: {root}")

    if root.is_file():
        digest, _ = compute_file_sha256(root, fast_hash=False)
        return [LockEntry(path=root.name, sha256=digest, size=root.stat().st_size)]

    root_resolved = root.resolve()
    files: list[Path] = []
    for p in sorted(root.rglob("*")):
        if not (all_files or _is_model_weight(p)):
            continue
        try:
            resolved = p.resolve(strict=True)
            resolved.relative_to(root_resolved)
            st = resolved.stat()
        except (OSError, ValueError):
            continue
        if stat.S_ISREG(st.st_mode):
            files.append(p)
    if not files:
        raise ValueError(f"No model weight files (.gguf/.safetensors) found under {root}.")

    entries = []
    for file_path in files:
        digest, _ = compute_file_sha256(file_path, fast_hash=False)
        entries.append(
            LockEntry(
                path=file_path.relative_to(root).as_posix(),
                sha256=digest,
                size=file_path.stat().st_size,
            )
        )
    return entries


def generate_pinned_lockfile(
    from_hf: str,
    *,
    hf_revision: str = "main",
    hf_api_base: str = "https://huggingface.co",
    all_files: bool = False,
) -> tuple[list[LockEntry], str]:
    """Resolve mutable HF ref to an immutable 40-hex commit SHA before fetching LFS SHA-256 hashes."""
    commit_sha = (
        hf_revision.strip().lower()
        if is_commit_sha(hf_revision)
        else resolve_hf_commit_sha(from_hf, revision=hf_revision, api_base=hf_api_base)
    )
    entries = generate_lockfile(
        from_hf=from_hf,
        hf_revision=commit_sha,
        hf_api_base=hf_api_base,
        all_files=all_files,
    )
    return entries, commit_sha


def format_lockfile(
    entries: list[LockEntry],
    *,
    fmt: str = "sha256sums",
    source: str | None = None,
    commit_sha: str | None = None,
) -> str:
    """Format LockEntry items as GNU SHA256SUMS text or canonical JSON lockfile."""
    clean_sha = commit_sha.strip().lower() if is_commit_sha(commit_sha) else None
    if fmt == "sha256sums":
        lines = [f"{e.sha256}  {e.path}" for e in entries]
        if clean_sha:
            lines.insert(0, f"# commit_sha: {clean_sha}")
        return "\n".join(lines)
    if fmt == "json":
        payload: dict[str, object] = {
            "schema": "gguf-shield-lock-v1",
            "source": source or "",
            "files": {e.path: e.sha256 for e in entries},
            "sizes": {e.path: e.size for e in entries if e.size is not None},
        }
        if clean_sha:
            payload["commit_sha"] = clean_sha
        return json.dumps(payload, indent=2, ensure_ascii=False)
    raise ValueError(f"Unsupported lockfile format {fmt!r}; expected 'sha256sums' or 'json'.")

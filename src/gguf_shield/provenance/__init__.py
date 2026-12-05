"""Open CC0-1.0 publisher provenance, typosquatting, and offline hash integrity verification."""
from __future__ import annotations

from gguf_shield.provenance.hf_hub import (
    HFFileDigest,
    fetch_hf_model_hashes,
    resolve_hf_file_sha256,
)
from gguf_shield.provenance.integrity import (
    normalize_sha256_digest,
    resolve_manifest_sha256,
    verify_model_sha256,
)
from gguf_shield.provenance.lockfile import LockEntry, format_lockfile, generate_lockfile
from gguf_shield.provenance.registry import load_registry, verify_repository

__all__ = [
    "HFFileDigest",
    "LockEntry",
    "fetch_hf_model_hashes",
    "format_lockfile",
    "generate_lockfile",
    "load_registry",
    "normalize_sha256_digest",
    "resolve_hf_file_sha256",
    "resolve_manifest_sha256",
    "verify_model_sha256",
    "verify_repository",
]

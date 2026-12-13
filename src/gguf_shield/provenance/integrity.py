"""Offline pinned SHA-256 and checksum-manifest verification for local model artifacts."""
from __future__ import annotations

import hmac
import json
import re
from pathlib import Path
from typing import Any

from gguf_shield.formats.binary_utils import compute_file_sha256
from gguf_shield.models import Finding, Severity

_HEX_64_RE = re.compile(r"^[0-9a-f]{64}$")
_GNU_LINE_RE = re.compile(r"^([0-9a-fA-F]{64})\s+[* ]?(.+?)\s*$")
_BSD_LINE_RE = re.compile(r"^SHA256\s*\((.+?)\)\s*=\s*([0-9a-fA-F]{64})\s*$")


def normalize_sha256_digest(value: str) -> str:
    """Validate and normalize a 64-hex SHA-256 digest (accepting an optional 'sha256:' prefix)."""
    raw = (value or "").strip()
    if raw.lower().startswith("sha256:"):
        raw = raw[7:].strip()
    norm = raw.lower()
    if not _HEX_64_RE.fullmatch(norm):
        raise ValueError(f"Invalid SHA-256 digest {value!r}; expected 64 hexadecimal characters.")
    return norm


_MAX_MANIFEST_BYTES = 16 * 1024 * 1024  # 16 MiB cap for hash manifests


def _pick_unique_digest(matches: list[str], target_label: str, manifest_label: str) -> str | None:
    if not matches:
        return None
    unique = list(dict.fromkeys(matches))
    if len(unique) > 1:
        raise ValueError(
            f"Ambiguous/conflicting SHA-256 entries for {target_label!r} in {manifest_label} "
            f"({len(unique)} distinct digests); pass an explicit relative path or deduplicate manifest."
        )
    return unique[0]


def _lookup_json_digest(data: Any, target_name: str, target_str: str, manifest_label: str) -> str | None:
    if not isinstance(data, dict):
        raise ValueError("JSON hash manifest must be an object.")

    has_files_map = isinstance(data.get("files"), dict)
    mapping: dict[str, Any] = data["files"] if has_files_map else data
    norm_target = target_str.replace("\\", "/").lstrip("./")

    exact_matches: list[str] = []
    basename_matches: list[str] = []
    for key, val in mapping.items():
        if not isinstance(key, str) or not isinstance(val, str):
            continue
        norm_key = key.replace("\\", "/").lstrip("./")
        if key == target_str or norm_key == norm_target:
            exact_matches.append(normalize_sha256_digest(val))
        elif Path(norm_key).name == target_name:
            basename_matches.append(normalize_sha256_digest(val))

    if exact_matches:
        return _pick_unique_digest(exact_matches, target_str, manifest_label)
    if basename_matches:
        return _pick_unique_digest(basename_matches, target_name, manifest_label)

    if not has_files_map and isinstance(data.get("sha256"), str):
        return normalize_sha256_digest(data["sha256"])
    return None


def resolve_manifest_sha256(manifest_path: str | Path, model_path: str | Path) -> str:
    """Extract the pinned SHA-256 for `model_path` from a SHA256SUMS text file or JSON lockfile."""
    mpath = Path(manifest_path)
    if not mpath.is_file():
        raise FileNotFoundError(f"Hash manifest not found: {mpath}")
    if mpath.stat().st_size > _MAX_MANIFEST_BYTES:
        raise ValueError(f"Hash manifest exceeds {_MAX_MANIFEST_BYTES} bytes cap: {mpath}")

    target = Path(model_path)
    target_name = target.name
    target_str = str(target)
    norm_target = target_str.replace("\\", "/").lstrip("./")
    text = mpath.read_text(encoding="utf-8")
    stripped = text.lstrip()

    if mpath.suffix.lower() == ".json" or stripped.startswith("{"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON hash manifest {mpath}: {exc}") from exc
        found = _lookup_json_digest(data, target_name, target_str, str(mpath))
        if found is not None:
            return found
        raise ValueError(f"No SHA-256 entry matching {target_name!r} found in JSON manifest {mpath}.")

    exact_matches: list[str] = []
    basename_matches: list[str] = []
    for line in text.splitlines():
        entry = line.strip()
        if not entry or entry.startswith("#"):
            continue
        m_gnu = _GNU_LINE_RE.match(entry)
        if m_gnu:
            digest_raw, rel_name = m_gnu.group(1), m_gnu.group(2).strip().replace("\\", "/").lstrip("./")
        else:
            m_bsd = _BSD_LINE_RE.match(entry)
            if not m_bsd:
                continue
            rel_name, digest_raw = m_bsd.group(1).strip().replace("\\", "/").lstrip("./"), m_bsd.group(2)
        if rel_name == target_str or rel_name == norm_target:
            exact_matches.append(normalize_sha256_digest(digest_raw))
        elif Path(rel_name).name == target_name:
            basename_matches.append(normalize_sha256_digest(digest_raw))

    if exact_matches:
        picked = _pick_unique_digest(exact_matches, target_str, str(mpath))
        if picked is not None:
            return picked
    if basename_matches:
        picked = _pick_unique_digest(basename_matches, target_name, str(mpath))
        if picked is not None:
            return picked

    raise ValueError(f"No SHA-256 entry matching {target_name!r} found in checksum manifest {mpath}.")


def verify_model_sha256(
    path: Path,
    expected_sha256: str | None = None,
    hash_manifest: str | Path | None = None,
    hf_sha256: str | None = None,
) -> tuple[str, list[Finding]]:
    """Verify streaming file SHA-256 against inline, manifest, and/or upstream HF digests."""
    pins: list[tuple[str, str]] = []
    if expected_sha256 is not None:
        pins.append(("inline", normalize_sha256_digest(expected_sha256)))
    if hash_manifest is not None:
        pins.append(("manifest", resolve_manifest_sha256(hash_manifest, path)))
    if hf_sha256 is not None:
        pins.append(("hf-hub", normalize_sha256_digest(hf_sha256)))

    if not pins:
        raise ValueError("At least one SHA-256 reference must be provided.")

    ref_label, resolved_expected = pins[0]
    for other_label, other_digest in pins[1:]:
        if not hmac.compare_digest(resolved_expected, other_digest):
            raise ValueError(
                f"Conflicting pinned SHA-256 digests: {ref_label}={resolved_expected[:16]}... "
                f"vs {other_label}={other_digest[:16]}..."
            )

    actual_digest, _ = compute_file_sha256(path, fast_hash=False)
    if hmac.compare_digest(actual_digest, resolved_expected):
        return actual_digest, [
            Finding(
                rule_id="PROV-HASH-000",
                severity=Severity.INFO,
                category="provenance",
                title="Model file SHA-256 matches pinned reference",
                message=f"Streaming SHA-256 verified against pinned digest ({actual_digest}).",
                location=f"file:{path.name}",
                evidence=actual_digest,
                metadata={"expected_sha256": resolved_expected, "actual_sha256": actual_digest},
            )
        ]

    return actual_digest, [
        Finding(
            rule_id="PROV-HASH-001",
            severity=Severity.CRITICAL,
            category="provenance",
            title="Model file SHA-256 mismatch against pinned reference",
            message=(
                f"Actual SHA-256 ({actual_digest}) does not match expected pinned digest "
                f"({resolved_expected})."
            ),
            location=f"file:{path.name}",
            evidence=f"expected={resolved_expected[:16]}... actual={actual_digest[:16]}...",
            remediation=(
                "Quarantine or re-download the weights from the official publisher; "
                "the local artifact was modified or corrupted."
            ),
            metadata={"expected_sha256": resolved_expected, "actual_sha256": actual_digest},
        )
    ]

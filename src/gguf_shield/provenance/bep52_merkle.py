"""Streaming BitTorrent v2 (BEP 52) 16 KiB SHA-256 Merkle root provenance verifier.

Implements PirateFace PACKING_SPEC.md v1.1 piece-length sizing and BEP 52
16 KiB block Merkle tree hashing in pure Python stdlib with O(log N) RAM.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from gguf_shield.models import Finding, Severity

BEP52_BLOCK_BYTES = 16_384
_ZERO_HASH = bytes(32)
_MIN_EXP = 18  # 256 KiB
_MAX_EXP = 26  # 64 MiB
_TARGET_PIECES = 2_000
_MAX_PIECES = 57_000


def compute_bep52_piece_length(total_size: int) -> int:
    """Compute deterministic BEP 52 piece length (256 KiB .. 256 MiB) per PACKING_SPEC v1.1."""
    if total_size < 0:
        raise ValueError(f"total_size must be non-negative, got {total_size}")
    exp = _MIN_EXP
    while exp < _MAX_EXP and total_size / (1 << exp) > _TARGET_PIECES:
        exp += 1
    while total_size / (1 << exp) > _MAX_PIECES and exp < _MAX_EXP + 2:
        exp += 1
    return 1 << exp


def _merkle_root(nodes: list[bytes], pad: bytes) -> bytes:
    """Compute balanced binary SHA-256 Merkle root, padding to next power of two with `pad`."""
    if not nodes:
        return pad
    if len(nodes) == 1:
        return nodes[0]
    target = 1 << (len(nodes) - 1).bit_length()
    layer = list(nodes) + [pad] * (target - len(nodes))
    while len(layer) > 1:
        layer = [hashlib.sha256(layer[i] + layer[i + 1]).digest() for i in range(0, len(layer), 2)]
    return layer[0]


def compute_bep52_pieces_root(path: str | Path, piece_len: int | None = None) -> str:
    """Stream-compute the 64-char hex BEP 52 `pieces root` for a model file."""
    target = Path(path)
    file_size = target.stat().st_size
    if file_size == 0:
        return ""
    plen = piece_len if piece_len is not None else compute_bep52_piece_length(file_size)
    if plen < BEP52_BLOCK_BYTES or (plen & (plen - 1)) != 0:
        raise ValueError(f"piece_len must be a power of two >= {BEP52_BLOCK_BYTES}, got {plen}")

    per_piece = plen // BEP52_BLOCK_BYTES
    with target.open("rb") as fh:
        if file_size <= plen:
            leaves: list[bytes] = []
            while True:
                block = fh.read(BEP52_BLOCK_BYTES)
                if not block:
                    break
                leaves.append(hashlib.sha256(block).digest())
            return _merkle_root(leaves, _ZERO_HASH).hex()

        piece_roots: list[bytes] = []
        piece_leaves: list[bytes] = []
        while True:
            block = fh.read(BEP52_BLOCK_BYTES)
            if not block:
                break
            piece_leaves.append(hashlib.sha256(block).digest())
            if len(piece_leaves) == per_piece:
                piece_roots.append(_merkle_root(piece_leaves, _ZERO_HASH))
                piece_leaves = []
        if piece_leaves:
            piece_leaves.extend([_ZERO_HASH] * (per_piece - len(piece_leaves)))
            piece_roots.append(_merkle_root(piece_leaves, _ZERO_HASH))

    piece_pad = _merkle_root([_ZERO_HASH] * per_piece, _ZERO_HASH)
    return _merkle_root(piece_roots, piece_pad).hex()


def verify_bep52_root(
    path: str | Path,
    expected_root_hex: str,
    *,
    piece_len: int | None = None,
) -> Finding | None:
    """Verify a model file against an expected BEP 52 16 KiB Merkle `pieces root`."""
    target = Path(path)
    expected = expected_root_hex.strip().lower()
    actual = compute_bep52_pieces_root(target, piece_len=piece_len)
    if actual == expected:
        return None
    return Finding(
        rule_id="HASH-BEP52-001",
        severity=Severity.CRITICAL,
        category="provenance",
        title="BEP 52 Merkle pieces root mismatch",
        message=(
            f"Computed BEP 52 16 KiB Merkle root for `{target.name}` does not match "
            f"expected provenance root ({actual[:16]} != {expected[:16]})."
        ),
        location=target.name,
        evidence=f"actual={actual[:24]} expected={expected[:24]}",
        remediation="Do not load this file; re-download from a verified torrent/mirror and re-check BEP 52 root.",
        metadata={"actual_bep52_root": actual, "expected_bep52_root": expected},
    )

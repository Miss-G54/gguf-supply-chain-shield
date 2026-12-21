"""Bounded raw-Deflate and filler-sandwich executable probing for GGUF/model EOF tails.

Counters December 2026 Hugging Face malware campaigns (e.g., Mir2k raw Deflate
PE payloads & filler-sandwiched executables appended past declared tensor EOF)
using strictly stdlib `zlib` with hard zip-bomb memory caps.
"""
from __future__ import annotations

import zlib
from typing import TYPE_CHECKING

from gguf_shield.models import Finding, Severity

if TYPE_CHECKING:
    from gguf_shield.formats.binary_utils import SeekableBinaryStream

MAX_DEFLATE_INPUT_BYTES = 262_144  # 256 KiB compressed read cap
MAX_DEFLATE_OUTPUT_BYTES = 262_144  # 256 KiB decompressed cap (zip-bomb guard)
MAX_FILLER_SCAN_BYTES = 2 * 1024 * 1024  # 2 MiB bounded EOF scan window
_FILLER_CHUNK_BYTES = 65_536
_MIN_DEFLATE_OUT_BYTES = 64

_STRONG_EXEC_MAGICS: tuple[tuple[bytes, str], ...] = (
    (b"\x7fELF", "Linux/Unix ELF executable"),
    (b"\xfe\xed\xfa\xce", "Mach-O 32-bit binary"),
    (b"\xce\xfa\xed\xfe", "Mach-O 32-bit LE binary"),
    (b"\xfe\xed\xfa\xcf", "Mach-O 64-bit binary"),
    (b"\xcf\xfa\xed\xfe", "Mach-O 64-bit LE binary"),
    (b"PK\x03\x04", "ZIP / JAR / PyInstaller archive"),
    (b"#!/", "Executable script shebang (#!/)"),
    (b"#! ", "Executable script shebang (#!)"),
)


def _match_pe_signature(blob: bytes) -> bool:
    """Confirm Windows PE signature (MZ + PE\\x00\\x00 or DOS stub) to keep FP at 0%."""
    mz_idx = blob.find(b"MZ")
    if mz_idx == -1:
        return False
    window = blob[mz_idx : mz_idx + 4096]
    return b"PE\x00\x00" in window or b"This program" in window


def _try_raw_deflate(data: bytes) -> bytes | None:
    """Attempt bounded raw Deflate (wbits=-15) decompression safe against zip bombs."""
    if len(data) < 8:
        return None
    try:
        dec = zlib.decompressobj(wbits=-15)
        out = dec.decompress(data[:MAX_DEFLATE_INPUT_BYTES], MAX_DEFLATE_OUTPUT_BYTES)
        if len(out) < MAX_DEFLATE_OUTPUT_BYTES:
            out += dec.flush(MAX_DEFLATE_OUTPUT_BYTES - len(out))
    except zlib.error:
        return None
    return out if len(out) >= _MIN_DEFLATE_OUT_BYTES else None


def _is_uniform_filler(chunk: bytes) -> bool:
    """Return True if chunk is purely zero-padding or a single repeated filler byte."""
    return bool(chunk) and chunk.count(chunk[0]) == len(chunk)


def probe_eof_deflate_and_filler(
    fh: SeekableBinaryStream,
    declared_eof: int,
    file_size: int,
    *,
    rule_prefix: str = "GGUF",
) -> list[Finding]:
    """Probe trailing EOF region for raw-Deflate payloads and filler-sandwiched executables."""
    from gguf_shield.formats.binary_utils import SUSPICIOUS_TAIL_PATTERNS

    trailing = file_size - declared_eof
    if trailing <= 0:
        return []

    fh.seek(declared_eof)
    head_raw = fh.read(min(trailing, MAX_DEFLATE_INPUT_BYTES))
    deflate_candidates: list[tuple[int, bytes]] = [(declared_eof, head_raw)]
    # Also probe after leading zero/whitespace filler inside first 64 KiB
    stripped = head_raw.lstrip(b"\x00\r\n\t ")
    if stripped and len(stripped) != len(head_raw):
        deflate_candidates.append((declared_eof + (len(head_raw) - len(stripped)), stripped))

    for off, cand in deflate_candidates:
        inflated = _try_raw_deflate(cand)
        if inflated is None:
            continue
        if _match_pe_signature(inflated):
            return [
                Finding(
                    rule_id=f"{rule_prefix}-EOF-DEFLATE-EXEC",
                    severity=Severity.CRITICAL,
                    category="binary_eof",
                    title="Raw-Deflate compressed Windows PE executable hidden past EOF",
                    message=(
                        f"Bounded raw-Deflate probe at offset 0x{off:x} inflated {len(inflated)} bytes "
                        "containing an embedded Windows PE executable (Mir2k-style polyglot dropper)."
                    ),
                    location=f"offset:0x{off:x}",
                    evidence=f"inflated_bytes={len(inflated)}, magic=MZ+PE",
                    remediation="Quarantine this model immediately; raw-Deflate EOF executables indicate active malware.",
                    metadata={"declared_eof": declared_eof, "trailing_bytes": trailing, "inflated_bytes": len(inflated)},
                )
            ]
        for magic, desc in _STRONG_EXEC_MAGICS:
            if inflated.startswith(magic) or magic in inflated[:4096]:
                return [
                    Finding(
                        rule_id=f"{rule_prefix}-EOF-DEFLATE-EXEC",
                        severity=Severity.CRITICAL,
                        category="binary_eof",
                        title=f"Raw-Deflate compressed {desc} hidden past EOF",
                        message=(
                            f"Bounded raw-Deflate probe at offset 0x{off:x} inflated {len(inflated)} bytes "
                            f"containing {desc}."
                        ),
                        location=f"offset:0x{off:x}",
                        evidence=f"inflated_bytes={len(inflated)}, magic={magic!r}",
                        remediation="Quarantine this model immediately and verify SHA-256 provenance.",
                        metadata={"declared_eof": declared_eof, "trailing_bytes": trailing, "inflated_bytes": len(inflated)},
                    )
                ]
        for pat, desc in SUSPICIOUS_TAIL_PATTERNS:
            m = pat.search(inflated)
            if m:
                return [
                    Finding(
                        rule_id=f"{rule_prefix}-EOF-DEFLATE-PAYLOAD",
                        severity=Severity.HIGH,
                        category="binary_eof",
                        title=f"Raw-Deflate compressed suspicious payload ({desc}) past EOF",
                        message=(
                            f"Bounded raw-Deflate probe at offset 0x{off:x} inflated {len(inflated)} bytes "
                            f"matching {desc}."
                        ),
                        location=f"offset:0x{off:x}",
                        evidence=m.group(0)[:100].decode("latin-1", errors="replace"),
                        remediation="Inspect and quarantine this model; compressed EOF scripts are never benign.",
                        metadata={"declared_eof": declared_eof, "trailing_bytes": trailing, "inflated_bytes": len(inflated)},
                    )
                ]

    # Bounded 2 MiB stride scan for filler-sandwiched PE / ELF / ZIP hidden deeper than 64 KiB
    scan_limit = min(trailing, MAX_FILLER_SCAN_BYTES)
    if scan_limit <= _FILLER_CHUNK_BYTES:
        return []

    fh.seek(declared_eof)
    scanned = 0
    overlap = b""
    while scanned < scan_limit:
        to_read = min(_FILLER_CHUNK_BYTES, scan_limit - scanned)
        chunk = fh.read(to_read)
        if not chunk:
            break
        chunk_off = declared_eof + scanned
        scanned += len(chunk)
        if _is_uniform_filler(chunk):
            overlap = b""
            continue
        buf = overlap + chunk
        buf_off = chunk_off - len(overlap)
        if _match_pe_signature(buf):
            hit_off = buf_off + buf.find(b"MZ")
            return [
                Finding(
                    rule_id=f"{rule_prefix}-EOF-FILLER-EXEC",
                    severity=Severity.CRITICAL,
                    category="binary_eof",
                    title="Filler-sandwiched Windows PE executable hidden past EOF",
                    message=(
                        f"Bounded filler-skip scan located an embedded Windows PE executable at offset "
                        f"0x{hit_off:x} ({hit_off - declared_eof} bytes past declared EOF)."
                    ),
                    location=f"offset:0x{hit_off:x}",
                    evidence=f"offset_past_eof={hit_off - declared_eof}, magic=MZ+PE",
                    remediation="Quarantine this model immediately; filler-sandwiched binaries indicate deliberate evasion.",
                    metadata={"declared_eof": declared_eof, "trailing_bytes": trailing, "hit_offset": hit_off},
                )
            ]
        for magic, desc in _STRONG_EXEC_MAGICS[:6]:
            pos = buf.find(magic)
            if pos != -1:
                hit_off = buf_off + pos
                return [
                    Finding(
                        rule_id=f"{rule_prefix}-EOF-FILLER-EXEC",
                        severity=Severity.CRITICAL,
                        category="binary_eof",
                        title=f"Filler-sandwiched {desc} hidden past EOF",
                        message=(
                            f"Bounded filler-skip scan located {desc} at offset 0x{hit_off:x} "
                            f"({hit_off - declared_eof} bytes past declared EOF)."
                        ),
                        location=f"offset:0x{hit_off:x}",
                        evidence=f"offset_past_eof={hit_off - declared_eof}, magic={magic!r}",
                        remediation="Quarantine this model immediately.",
                        metadata={"declared_eof": declared_eof, "trailing_bytes": trailing, "hit_offset": hit_off},
                    )
                ]
        overlap = chunk[-4096:]
    return []

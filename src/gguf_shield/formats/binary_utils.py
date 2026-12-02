"""Shared zero-copy binary inspection helpers (EOF analysis, magic signatures, entropy, hashes)."""
from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import BinaryIO

from gguf_shield.models import Finding, Severity

MAX_TAIL_SAMPLE_BYTES = 65_536
HASH_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming chunks

EXECUTABLE_MAGICS: tuple[tuple[bytes, str, Severity], ...] = (
    (b"MZ", "Windows PE/DOS executable (MZ)", Severity.CRITICAL),
    (b"\x7fELF", "Linux/Unix ELF executable", Severity.CRITICAL),
    (b"\xfe\xed\xfa\xce", "Mach-O 32-bit binary", Severity.CRITICAL),
    (b"\xce\xfa\xed\xfe", "Mach-O 32-bit LE binary", Severity.CRITICAL),
    (b"\xfe\xed\xfa\xcf", "Mach-O 64-bit binary", Severity.CRITICAL),
    (b"\xcf\xfa\xed\xfe", "Mach-O 64-bit LE binary", Severity.CRITICAL),
    (b"\xca\xfe\xba\xbe", "Mach-O Universal / Java class binary", Severity.CRITICAL),
    (b"PK\x03\x04", "ZIP / JAR / PyInstaller archive", Severity.HIGH),
    (b"\x1f\x8b\x08", "GZIP compressed payload", Severity.HIGH),
    (b"7z\xbc\xaf\x27\x1c", "7-Zip archive payload", Severity.HIGH),
    (b"Rar!\x1a\x07", "RAR archive payload", Severity.HIGH),
    (b"#!/", "Executable script shebang (#!/)", Severity.CRITICAL),
    (b"#! ", "Executable script shebang (#!)", Severity.CRITICAL),
)

SUSPICIOUS_TAIL_PATTERNS: tuple[tuple[re.Pattern[bytes], str], ...] = (
    (re.compile(rb"(?i)powershell(?:\.exe)?\b"), "PowerShell invocation string"),
    (re.compile(rb"(?i)invoke-webrequest|invoke-expression|\biwr\b|\biex\b"), "PowerShell download cradle"),
    (re.compile(rb"(?i)cmd\.exe\s*/c|/bin/(?:ba)?sh\s+-c"), "Shell execution command"),
    (re.compile(rb"(?i)curl\s+[^|\n]{4,160}\|\s*(?:ba)?sh"), "Piped curl-to-shell command"),
    (re.compile(rb"(?i)wget\s+[^|\n]{4,160}\|\s*(?:ba)?sh"), "Piped wget-to-shell command"),
    (re.compile(rb"PE\x00\x00"), "Embedded PE NT header signature"),
    (re.compile(rb"https?://[A-Za-z0-9._:/?&=%-]{6,}"), "Embedded HTTP/HTTPS URL"),
)


def align_up(offset: int, alignment: int) -> int:
    """Align non-negative offset upward to a positive power-of-two boundary."""
    if alignment <= 1:
        return offset
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def shannon_entropy(data: bytes) -> float:
    """Compute Shannon entropy in bits per byte (0.0..8.0)."""
    if not data:
        return 0.0
    counts = [0] * 256
    for byte in data:
        counts[byte] += 1
    length = len(data)
    entropy = 0.0
    for count in counts:
        if count:
            p = count / length
            entropy -= p * math.log2(p)
    return entropy


def inspect_trailing_eof(
    fh: BinaryIO,
    declared_eof: int,
    file_size: int,
    alignment_slack: int,
    rule_prefix: str,
) -> list[Finding]:
    """Inspect bytes appended past declared tensor EOF without loading model weights."""
    trailing = file_size - declared_eof
    if trailing <= 0:
        return []

    sample_len = min(trailing, MAX_TAIL_SAMPLE_BYTES)
    fh.seek(declared_eof)
    sample = fh.read(sample_len)

    # Benign zero-padding within alignment slack is normal in serialized weight formats.
    if trailing <= alignment_slack and all(b == 0 for b in sample):
        return []

    findings: list[Finding] = []
    stripped = sample.lstrip(b"\x00\r\n\t ")
    matched_magic = False

    for magic, label, severity in EXECUTABLE_MAGICS:
        if stripped.startswith(magic) or (len(magic) >= 4 and magic in sample[:4096]):
            matched_magic = True
            findings.append(
                Finding(
                    rule_id=f"{rule_prefix}-EOF-EXEC",
                    severity=severity,
                    category="binary_eof",
                    title=f"Executable/archive payload appended past declared EOF ({label})",
                    message=(
                        f"Detected {trailing} trailing bytes after declared tensor EOF at offset "
                        f"0x{declared_eof:x}; tail matches {label}."
                    ),
                    location=f"offset:0x{declared_eof:x}",
                    evidence=f"trailing_bytes={trailing}, magic={magic!r}",
                    remediation=(
                        "Quarantine this model file immediately. Legitimate model weights do not "
                        "append executables or archives after declared tensor data."
                    ),
                    metadata={"declared_eof": declared_eof, "trailing_bytes": trailing, "signature": label},
                )
            )
            break

    for pat, label in SUSPICIOUS_TAIL_PATTERNS:
        m = pat.search(sample)
        if m:
            matched_magic = True
            snippet = m.group(0)[:80].decode("latin-1", errors="replace")
            findings.append(
                Finding(
                    rule_id=f"{rule_prefix}-EOF-PAYLOAD",
                    severity=Severity.CRITICAL,
                    category="binary_eof",
                    title=f"Suspicious command/payload string past declared EOF ({label})",
                    message=(
                        f"Found {label} inside {trailing} trailing bytes past declared EOF "
                        f"(offset 0x{declared_eof:x})."
                    ),
                    location=f"offset:0x{declared_eof:x}",
                    evidence=snippet,
                    remediation="Do not load this file; inspect or discard the trailing EOF blob.",
                    metadata={"declared_eof": declared_eof, "trailing_bytes": trailing},
                )
            )
            break

    if not matched_magic:
        if all(b == 0 for b in sample):
            # Large zero padding past slack is unusual but low severity unless huge.
            if trailing > max(alignment_slack * 4, 4096):
                findings.append(
                    Finding(
                        rule_id=f"{rule_prefix}-EOF-ZEROPAD",
                        severity=Severity.LOW,
                        category="binary_eof",
                        title="Excessive zero-padding after declared tensor EOF",
                        message=(
                            f"File has {trailing} trailing bytes (first {sample_len} bytes are zero) "
                            f"past declared EOF at 0x{declared_eof:x}."
                        ),
                        location=f"offset:0x{declared_eof:x}",
                        evidence=f"trailing_bytes={trailing}",
                    )
                )
        else:
            ent = shannon_entropy(sample)
            sev = Severity.HIGH if (trailing >= 64 or ent >= 5.5) else Severity.MEDIUM
            findings.append(
                Finding(
                    rule_id=f"{rule_prefix}-EOF-TRAILING",
                    severity=sev,
                    category="binary_eof",
                    title="Unexpected non-zero data appended past declared tensor EOF",
                    message=(
                        f"Found {trailing} non-zero trailing bytes after declared EOF at offset "
                        f"0x{declared_eof:x} (Shannon entropy={ent:.2f} bits/byte)."
                    ),
                    location=f"offset:0x{declared_eof:x}",
                    evidence=f"trailing_bytes={trailing}, entropy={ent:.2f}, preview={stripped[:24]!r}",
                    remediation=(
                        "Verify file provenance and SHA-256 against the upstream publisher before loading."
                    ),
                    metadata={
                        "declared_eof": declared_eof,
                        "trailing_bytes": trailing,
                        "entropy": round(ent, 3),
                    },
                )
            )

    return findings


def compute_file_sha256(path: Path, fast_hash: bool = False) -> tuple[str, str]:
    """Compute streaming full SHA-256 or bounded fast-bounds SHA-256 with minimal RAM.

    Returns (hex_digest, algorithm_label).
    """
    h = hashlib.sha256()
    size = path.stat().st_size
    with path.open("rb") as fh:
        if not fast_hash or size <= 2 * HASH_CHUNK_BYTES:
            while True:
                chunk = fh.read(HASH_CHUNK_BYTES)
                if not chunk:
                    break
                h.update(chunk)
            return h.hexdigest(), "sha256"

        # Fast-bounds digest: size || first 1 MiB || last 1 MiB (never claims full sha256!)
        h.update(f"gguf-shield-bounds-v1:{size}:".encode("ascii"))
        h.update(fh.read(HASH_CHUNK_BYTES))
        fh.seek(max(0, size - HASH_CHUNK_BYTES))
        h.update(fh.read(HASH_CHUNK_BYTES))
        return h.hexdigest(), "sha256-partial-bounds"

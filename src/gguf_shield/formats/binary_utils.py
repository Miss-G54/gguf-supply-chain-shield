"""Shared zero-copy binary inspection helpers (EOF analysis, magic signatures, entropy, hashes)."""
from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

from gguf_shield.models import Finding, Severity


class SeekableBinaryStream(Protocol):
    """Minimal seekable binary stream protocol satisfied by BinaryIO and HTTPRangeReader."""

    def read(self, size: int = -1, /) -> bytes: ...
    def seek(self, offset: int, whence: int = 0, /) -> int: ...
    def tell(self) -> int: ...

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


def _match_exec_or_payload(
    sample: bytes,
    offset: int,
    total_len: int,
    *,
    rule_prefix: str,
    tag: str,
    category: str,
    region_desc: str,
    extra_meta: Mapping[str, int | float | str],
) -> list[Finding]:
    """Scan a binary byte window for executable magics or suspicious command strings."""
    findings: list[Finding] = []
    stripped = sample.lstrip(b"\x00\r\n\t ")
    head_win = sample[:4096]
    stripped_win = stripped[:4096]
    tail_win = sample[-4096:] if len(sample) > 4096 else b""
    for magic, label, severity in EXECUTABLE_MAGICS:
        if stripped.startswith(magic) or (
            len(magic) >= 4 and (magic in head_win or magic in stripped_win or magic in tail_win)
        ):
            findings.append(
                Finding(
                    rule_id=f"{rule_prefix}-{tag}-EXEC",
                    severity=severity,
                    category=category,
                    title=f"Executable/archive payload in {region_desc} ({label})",
                    message=(
                        f"Detected {total_len} bytes in {region_desc} at offset "
                        f"0x{offset:x}; content matches {label}."
                    ),
                    location=f"offset:0x{offset:x}",
                    evidence=f"bytes={total_len}, magic={magic!r}",
                    remediation=(
                        "Quarantine this model file immediately. Legitimate model weights do not "
                        "embed executables or archives inside EOF or padding regions."
                    ),
                    metadata={**extra_meta, "signature": label},
                )
            )
            break

    for pat, label in SUSPICIOUS_TAIL_PATTERNS:
        m = pat.search(sample)
        if m:
            snippet = m.group(0)[:80].decode("latin-1", errors="replace")
            findings.append(
                Finding(
                    rule_id=f"{rule_prefix}-{tag}-PAYLOAD",
                    severity=Severity.CRITICAL,
                    category=category,
                    title=f"Suspicious command/payload string in {region_desc} ({label})",
                    message=(
                        f"Found {label} inside {total_len} bytes in {region_desc} "
                        f"(offset 0x{offset:x})."
                    ),
                    location=f"offset:0x{offset:x}",
                    evidence=snippet,
                    remediation="Do not load this file; inspect or discard the hidden binary payload.",
                    metadata=dict(extra_meta),
                )
            )
            break
    return findings


def inspect_slack_gap(
    fh: SeekableBinaryStream,
    start_offset: int,
    byte_length: int,
    *,
    region: str,
    rule_prefix: str,
) -> list[Finding]:
    """Inspect internal GGUF alignment/inter-tensor padding without reading tensor weights."""
    if byte_length <= 0 or start_offset < 0:
        return []
    sample_len = min(byte_length, MAX_TAIL_SAMPLE_BYTES)
    fh.seek(start_offset)
    sample = fh.read(sample_len)
    sample_offset = start_offset
    if (not sample or all(b == 0 for b in sample)) and byte_length > MAX_TAIL_SAMPLE_BYTES:
        tail_off = start_offset + byte_length - MAX_TAIL_SAMPLE_BYTES
        fh.seek(tail_off)
        tail_sample = fh.read(MAX_TAIL_SAMPLE_BYTES)
        if tail_sample and not all(b == 0 for b in tail_sample):
            sample = tail_sample
            sample_offset = tail_off
    if not sample or all(b == 0 for b in sample):
        return []

    nonzero = len(sample) - sample.count(0)
    ent = shannon_entropy(sample)
    extra_meta: dict[str, int | float | str] = {
        "region": region,
        "start_offset": sample_offset,
        "byte_length": byte_length,
        "nonzero_bytes": nonzero,
        "entropy": round(ent, 3),
    }
    matched = _match_exec_or_payload(
        sample,
        sample_offset,
        byte_length,
        rule_prefix=rule_prefix,
        tag="SLACK",
        category="binary_slack",
        region_desc=f"GGUF {region} slack",
        extra_meta=extra_meta,
    )
    if matched:
        return matched

    stripped = sample.lstrip(b"\x00\r\n\t ")
    sev = Severity.HIGH if (nonzero >= 64 or ent >= 5.5) else Severity.MEDIUM
    return [
        Finding(
            rule_id=f"{rule_prefix}-SLACK-NONZERO",
            severity=sev,
            category="binary_slack",
            title=f"Unexpected non-zero data hidden in GGUF {region} slack",
            message=(
                f"Found {nonzero}/{byte_length} non-zero bytes in GGUF {region} slack at offset "
                f"0x{sample_offset:x} (Shannon entropy={ent:.2f} bits/byte)."
            ),
            location=f"offset:0x{sample_offset:x}",
            evidence=f"region={region}, bytes={byte_length}, nonzero={nonzero}, entropy={ent:.2f}, preview={stripped[:24]!r}",
            remediation="Verify file provenance; GGUF alignment/gap padding must be zero-filled.",
            metadata=extra_meta,
        )
    ]


def inspect_trailing_exec_only(
    fh: SeekableBinaryStream,
    declared_eof: int,
    file_size: int,
    rule_prefix: str,
) -> list[Finding]:
    """Scan head & tail of unparsed trailing bytes strictly for executable magics / shell cradles."""
    trailing = file_size - declared_eof
    if trailing <= 0:
        return []

    sample_len = min(trailing, MAX_TAIL_SAMPLE_BYTES)
    fh.seek(declared_eof)
    head_sample = fh.read(sample_len)
    extra = {"declared_eof": declared_eof, "trailing_bytes": trailing}
    matched = _match_exec_or_payload(
        head_sample,
        declared_eof,
        trailing,
        rule_prefix=rule_prefix,
        tag="EOF",
        category="binary_eof",
        region_desc="unverified trailing weight/EOF region",
        extra_meta=extra,
    )
    if matched:
        return matched

    if trailing > MAX_TAIL_SAMPLE_BYTES:
        tail_off = file_size - MAX_TAIL_SAMPLE_BYTES
        fh.seek(tail_off)
        tail_sample = fh.read(MAX_TAIL_SAMPLE_BYTES)
        return _match_exec_or_payload(
            tail_sample,
            tail_off,
            trailing,
            rule_prefix=rule_prefix,
            tag="EOF",
            category="binary_eof",
            region_desc="unverified trailing weight/EOF region",
            extra_meta=extra,
        )
    return []


def inspect_trailing_eof(
    fh: SeekableBinaryStream,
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
    tail_sample: bytes | None = None
    tail_off = declared_eof
    if trailing > MAX_TAIL_SAMPLE_BYTES:
        tail_off = file_size - MAX_TAIL_SAMPLE_BYTES
        fh.seek(tail_off)
        tail_sample = fh.read(MAX_TAIL_SAMPLE_BYTES)

    # Benign zero-padding within alignment slack is normal in serialized weight formats.
    if trailing <= alignment_slack and all(b == 0 for b in sample):
        return []

    matched = _match_exec_or_payload(
        sample,
        declared_eof,
        trailing,
        rule_prefix=rule_prefix,
        tag="EOF",
        category="binary_eof",
        region_desc="declared tensor EOF tail",
        extra_meta={"declared_eof": declared_eof, "trailing_bytes": trailing},
    )
    if matched:
        return matched

    if tail_sample is not None:
        tail_matched = _match_exec_or_payload(
            tail_sample,
            tail_off,
            trailing,
            rule_prefix=rule_prefix,
            tag="EOF",
            category="binary_eof",
            region_desc="declared tensor EOF tail",
            extra_meta={"declared_eof": declared_eof, "trailing_bytes": trailing},
        )
        if tail_matched:
            return tail_matched

    from gguf_shield.formats.eof_deflate_probe import probe_eof_deflate_and_filler

    deep_matched = probe_eof_deflate_and_filler(
        fh,
        declared_eof,
        file_size,
        rule_prefix=rule_prefix,
    )
    if deep_matched:
        return deep_matched

    active_sample = sample
    active_off = declared_eof
    if all(b == 0 for b in sample):
        if tail_sample is not None and not all(b == 0 for b in tail_sample):
            active_sample = tail_sample
            active_off = tail_off
        else:
            # Large zero padding past slack is unusual but low severity unless huge.
            if trailing > max(alignment_slack * 4, 4096):
                return [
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
                ]
            return []

    ent = shannon_entropy(active_sample)
    stripped = active_sample.lstrip(b"\x00\r\n\t ")
    sev = Severity.HIGH if (trailing >= 64 or ent >= 5.5) else Severity.MEDIUM
    return [
        Finding(
            rule_id=f"{rule_prefix}-EOF-TRAILING",
            severity=sev,
            category="binary_eof",
            title="Unexpected non-zero data appended past declared tensor EOF",
            message=(
                f"Found {trailing} non-zero trailing bytes after declared EOF at offset "
                f"0x{active_off:x} (Shannon entropy={ent:.2f} bits/byte)."
            ),
            location=f"offset:0x{active_off:x}",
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
    ]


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

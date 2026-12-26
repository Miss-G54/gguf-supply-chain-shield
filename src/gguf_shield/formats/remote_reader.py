"""Zero-download HTTP Range seekable reader & remote GGUF/Safetensors scanner (stdlib-only)."""
from __future__ import annotations

import io
import re
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from pathlib import Path
from typing import Any

from gguf_shield import __version__
from gguf_shield.analyzers.lora_audit import audit_gguf_adapter
from gguf_shield.analyzers.template_ast import analyze_chat_template
from gguf_shield.formats.gguf_parser import GGUF_MAGIC, inspect_gguf_stream
from gguf_shield.formats.hf_supply_chain_audit import audit_hf_revision_pin, is_commit_sha
from gguf_shield.formats.remote_url import (
    RemoteRangeError,
    _is_forbidden_ip,
    _is_forbidden_ip_obj,
    build_pinned_opener,
    has_control_chars,
    resolve_remote_target,
    validate_and_resolve_url,
    validate_remote_url,
)
from gguf_shield.formats.safetensors_parser import inspect_safetensors_stream
from gguf_shield.models import ScanReport
from gguf_shield.provenance.registry import verify_repository

DEFAULT_CHUNK_BYTES = 65_536  # 64 KiB base block size (small headers & EOF seeks)
MAX_READAHEAD_CHUNKS = 16  # Up to 1 MiB per sequential Range request
DEFAULT_MAX_BYTES = 32 * 1024 * 1024  # 32 MiB strict download cap
DEFAULT_MAX_CACHED_CHUNKS = 128
DEFAULT_MAX_REQUESTS = 128
MAX_REDIRECT_HOPS = 5
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)
_USER_AGENT = f"gguf-supply-chain-shield/{__version__} (range-header-scanner)"

__all__ = [
    "DEFAULT_CHUNK_BYTES",
    "DEFAULT_MAX_BYTES",
    "DEFAULT_MAX_CACHED_CHUNKS",
    "DEFAULT_MAX_REQUESTS",
    "HTTPRangeReader",
    "MAX_READAHEAD_CHUNKS",
    "MAX_REDIRECT_HOPS",
    "RemoteRangeError",
    "_is_forbidden_ip",
    "_is_forbidden_ip_obj",
    "resolve_remote_target",
    "scan_remote_model",
    "validate_remote_url",
]


class HTTPRangeReader(io.RawIOBase):
    """Seekable, chunk-cached BinaryIO over HTTP Range requests with strict byte & request budgets."""

    def __init__(
        self,
        url: str,
        *,
        timeout: float = 20.0,
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
        max_bytes: int = DEFAULT_MAX_BYTES,
        max_requests: int = DEFAULT_MAX_REQUESTS,
        allow_private_hosts: bool = False,
        allow_insecure_http: bool = False,
    ) -> None:
        super().__init__()
        self._chunk_bytes = max(4096, int(chunk_bytes))
        self._max_bytes = max(self._chunk_bytes, int(max_bytes))
        self._max_requests = max(1, int(max_requests))
        self._timeout = float(timeout)
        self._allow_private = allow_private_hosts
        self._allow_http = allow_insecure_http
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self._pos = 0
        self._last_miss_block = -2
        self._seq_streak = 0
        self.bytes_fetched = 0
        self.request_count = 0
        self.final_url = url
        self.total_size = 0
        self._size_known = False
        self.repo_commit: str | None = None

        # Prime chunk 0, validate/pin DNS, and learn authoritative total size + resolved CDN target.
        first_chunk, total = self._fetch_range_with_redirects(0, self._chunk_bytes - 1)
        self.total_size = total
        self._size_known = True
        self._put_cache(0, first_chunk)

    def _put_cache(self, block_idx: int, data: bytes) -> None:
        self._cache[block_idx] = data
        self._cache.move_to_end(block_idx)
        while len(self._cache) > DEFAULT_MAX_CACHED_CHUNKS:
            self._cache.popitem(last=False)

    def _fetch_range_with_redirects(self, start: int, end: int) -> tuple[bytes, int]:
        cur_url = self.final_url
        for _ in range(MAX_REDIRECT_HOPS + 1):
            cur_parsed, pinned_ips = validate_and_resolve_url(
                cur_url,
                allow_private_hosts=self._allow_private,
                allow_insecure_http=self._allow_http,
            )
            if self.request_count >= self._max_requests:
                raise RemoteRangeError(
                    f"Remote scan request budget exceeded ({self.request_count} >= {self._max_requests})."
                )
            opener = build_pinned_opener(
                allow_private_hosts=self._allow_private,
                pinned_ips=pinned_ips,
            )
            req = urllib.request.Request(
                cur_url,
                headers={
                    "Range": f"bytes={start}-{end}",
                    "User-Agent": _USER_AGENT,
                    "Accept-Encoding": "identity",
                },
                method="GET",
            )
            self.request_count += 1
            try:
                resp = opener.open(req, timeout=self._timeout)
            except urllib.error.HTTPError as err:
                if err.code in (301, 302, 303, 307, 308):
                    loc = err.headers.get("Location")
                    err.close()
                    if not loc:
                        raise RemoteRangeError(f"HTTP {err.code} redirect without Location header.") from err
                    if has_control_chars(loc):
                        raise RemoteRangeError("HTTP redirect Location header contains control characters.") from err
                    next_url = urllib.parse.urljoin(cur_url, loc)
                    next_parsed = urllib.parse.urlparse(next_url)
                    if cur_parsed.scheme == "https" and next_parsed.scheme.lower() != "https":
                        raise RemoteRangeError(
                            f"Refusing HTTPS->HTTP redirect downgrade to {next_url!r}."
                        ) from err
                    cur_url = next_url
                    continue
                err.close()
                raise RemoteRangeError(f"Remote HTTP request failed with status {err.code}.") from err
            except (urllib.error.URLError, OSError) as exc:
                reason = getattr(exc, "reason", exc)
                raise RemoteRangeError(f"Remote connection error: {reason}") from exc

            try:
                status = getattr(resp, "status", resp.getcode())
                self.final_url = cur_url
                hdr_commit = resp.headers.get("X-Repo-Commit") if resp.headers else None
                if is_commit_sha(hdr_commit):
                    self.repo_commit = hdr_commit.strip()
                if status == 206:
                    return self._handle_206_response(resp, start)
                if status == 200:
                    return self._handle_200_response(resp, start, end)
                raise RemoteRangeError(f"Unexpected HTTP status {status} during Range fetch.")
            finally:
                resp.close()

        raise RemoteRangeError(f"Exceeded maximum redirect hops ({MAX_REDIRECT_HOPS}).")

    def _handle_206_response(self, resp: Any, start: int) -> tuple[bytes, int]:
        cr = resp.headers.get("Content-Range", "")
        m = _CONTENT_RANGE_RE.match(cr.strip())
        if not m or m.group(3) == "*":
            raise RemoteRangeError(f"Missing or invalid Content-Range header: {cr!r}")
        r_start, r_end, r_total = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if r_start != start or r_end < r_start or r_end >= r_total:
            raise RemoteRangeError(f"Unexpected Content-Range {cr!r} for start={start}")
        if self._size_known and r_total != self.total_size:
            raise RemoteRangeError(
                f"Remote total size changed mid-stream ({self.total_size} -> {r_total})."
            )
        expected = r_end - r_start + 1
        if self.bytes_fetched + expected > self._max_bytes:
            raise RemoteRangeError(
                f"Remote scan byte budget exceeded ({self.bytes_fetched + expected} > {self._max_bytes})."
            )
        data = resp.read(expected + 1)
        if len(data) > expected:
            raise RemoteRangeError(
                f"HTTP 206 body exceeded Content-Range length ({len(data)} > {expected})."
            )
        if len(data) != expected:
            raise RemoteRangeError(
                f"Truncated HTTP 206 body: expected {expected} bytes, got {len(data)}."
            )
        self.bytes_fetched += len(data)
        return data, r_total

    def _handle_200_response(self, resp: Any, start: int, end: int) -> tuple[bytes, int]:
        budget_left = self._max_bytes - self.bytes_fetched
        cl_raw = resp.headers.get("Content-Length")
        cl_val = int(cl_raw) if (cl_raw and cl_raw.isdigit()) else None
        if cl_val is not None and cl_val > budget_left:
            raise RemoteRangeError(
                f"Server ignored Range header (HTTP 200 OK) and file size {cl_val} "
                f"exceeds remaining budget={budget_left}; aborting download."
            )
        data = resp.read(budget_left + 1)
        if len(data) > budget_left:
            raise RemoteRangeError(
                f"Server ignored Range header (HTTP 200 OK) and response exceeds max_bytes={self._max_bytes}."
            )
        if self._size_known and len(data) != self.total_size:
            raise RemoteRangeError(
                f"Remote total size changed mid-stream on HTTP 200 ({self.total_size} -> {len(data)})."
            )
        self.bytes_fetched += len(data)
        for idx, off in enumerate(range(0, len(data), self._chunk_bytes)):
            if idx >= DEFAULT_MAX_CACHED_CHUNKS:
                break
            self._put_cache(idx, data[off : off + self._chunk_bytes])
        return data[start : end + 1], len(data)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            target = offset
        elif whence == io.SEEK_CUR:
            target = self._pos + offset
        elif whence == io.SEEK_END:
            target = self.total_size + offset
        else:
            raise ValueError(f"Invalid whence: {whence}")
        if target < 0:
            raise OSError("Negative seek position")
        self._pos = target
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self.total_size:
            return b""
        if size is None or size < 0:
            want = min(self.total_size - self._pos, self._max_bytes)
        else:
            want = min(size, self.total_size - self._pos)
        if want <= 0:
            return b""

        out = bytearray()
        while len(out) < want and self._pos < self.total_size:
            block_idx = self._pos // self._chunk_bytes
            block_off = self._pos % self._chunk_bytes
            block = self._cache.get(block_idx)
            if block is None:
                block, local_off = self._fetch_aligned_block(block_idx, block_off)
            elif block_off >= len(block):
                block = self._fetch_direct_slice(self._pos)
                local_off = 0
            else:
                self._cache.move_to_end(block_idx)
                local_off = block_off
            take = min(want - len(out), len(block) - local_off)
            if take <= 0:
                break
            out.extend(block[local_off : local_off + take])
            self._pos += take
        return bytes(out)

    def _fetch_direct_slice(self, pos: int) -> bytes:
        self._seq_streak = 0
        remaining_budget = max(self._chunk_bytes, self._max_bytes - self.bytes_fetched)
        b_end = min(pos + min(self._chunk_bytes, remaining_budget) - 1, self.total_size - 1)
        fetched, _ = self._fetch_range_with_redirects(pos, b_end)
        return fetched

    def _fetch_aligned_block(self, block_idx: int, block_off: int) -> tuple[bytes, int]:
        if block_idx == self._last_miss_block + 1:
            self._seq_streak = min(self._seq_streak + 1, 4)
            span = min(1 << self._seq_streak, MAX_READAHEAD_CHUNKS)
        else:
            self._seq_streak = 0
            span = 1
        b_start = block_idx * self._chunk_bytes
        remaining_budget = max(self._chunk_bytes, self._max_bytes - self.bytes_fetched)
        want_span_bytes = min(span * self._chunk_bytes, remaining_budget)
        b_end = min(b_start + want_span_bytes - 1, self.total_size - 1)
        fetched, _ = self._fetch_range_with_redirects(b_start, b_end)
        blocks_loaded = 0
        for off in range(0, len(fetched), self._chunk_bytes):
            sub_idx = block_idx + (off // self._chunk_bytes)
            self._put_cache(sub_idx, fetched[off : off + self._chunk_bytes])
            blocks_loaded += 1
        self._last_miss_block = block_idx + max(0, blocks_loaded - 1)
        cached = self._cache.get(block_idx, b"")
        if block_off < len(cached):
            return cached, block_off
        return self._fetch_direct_slice(self._pos), 0


def _infer_metadata_repo(metadata: dict[str, Any]) -> str | None:
    for key in ("general.repo_url", "general.url", "general.source.url"):
        val = metadata.get(key)
        if isinstance(val, str):
            s = val.strip()
            if s and not any(ch.isspace() for ch in s) and ("/" in s):
                return s
    return None


def scan_remote_model(
    target: str,
    *,
    verify_repo: str | None = None,
    custom_registry: str | Path | None = None,
    strict: bool = False,
    hf_revision: str = "main",
    hf_api_base: str = "https://huggingface.co",
    timeout: float = 20.0,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_requests: int = DEFAULT_MAX_REQUESTS,
    allow_private_hosts: bool = False,
    allow_insecure_http: bool = False,
) -> ScanReport:
    """Scan a remote GGUF or Safetensors model via HTTP Range without downloading full weights."""
    url, inferred_repo = resolve_remote_target(
        target,
        hf_revision=hf_revision,
        hf_api_base=hf_api_base,
    )
    reader = HTTPRangeReader(
        url,
        timeout=timeout,
        max_bytes=max_bytes,
        max_requests=max_requests,
        allow_private_hosts=allow_private_hosts,
        allow_insecure_http=allow_insecure_http,
    )
    head = reader.read(64)
    reader.seek(0)
    path_lower = urllib.parse.urlparse(reader.final_url).path.lower()
    orig_path_lower = urllib.parse.urlparse(url).path.lower()
    if head[:4] == GGUF_MAGIC or path_lower.endswith(".gguf") or orig_path_lower.endswith(".gguf"):
        fmt_report = inspect_gguf_stream(reader, reader.total_size, label=target)
    elif (
        path_lower.endswith(".safetensors")
        or orig_path_lower.endswith(".safetensors")
        or (len(head) >= 9 and head[8:].lstrip().startswith(b"{"))
    ):
        fmt_report = inspect_safetensors_stream(reader, reader.total_size, label=target)
    else:
        raise ValueError(f"Unrecognized remote model header for {target!r} (magic={head[:4]!r}).")

    saved_pct = (
        round((1.0 - reader.bytes_fetched / reader.total_size) * 100.0, 2)
        if reader.total_size > 0
        else 0.0
    )
    remote_meta: dict[str, Any] = {
        "url": url,
        "total_size": reader.total_size,
        "bytes_fetched": reader.bytes_fetched,
        "request_count": reader.request_count,
        "bandwidth_saved_pct": max(0.0, saved_pct),
    }
    if reader.repo_commit:
        remote_meta["repo_commit"] = reader.repo_commit
    fmt_report.metadata["_remote_scan"] = remote_meta

    findings = list(fmt_report.findings)
    findings.extend(
        audit_hf_revision_pin(
            target,
            url,
            hf_revision,
            observed_commit=reader.repo_commit,
        )
    )
    if fmt_report.file_format == "gguf":
        findings.extend(audit_gguf_adapter(fmt_report, custom_registry=custom_registry))
    for tpl_key, tpl_body in sorted(fmt_report.chat_templates.items()):
        findings.extend(analyze_chat_template(tpl_body, template_key=tpl_key))

    repo_ref = verify_repo or inferred_repo or _infer_metadata_repo(fmt_report.metadata)
    provenance = None
    if repo_ref:
        provenance = verify_repository(repo_ref, custom_registry_path=custom_registry)
        findings.extend(provenance.findings)

    findings.sort(key=lambda f: (-f.severity.rank, f.rule_id, f.location))
    return ScanReport(
        target=target,
        format_report=fmt_report,
        provenance=provenance,
        findings=findings,
        strict=strict,
    )

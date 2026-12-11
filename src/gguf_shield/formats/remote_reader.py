"""Zero-download HTTP Range seekable reader & remote GGUF/Safetensors scanner (stdlib-only)."""
from __future__ import annotations

import io
import ipaddress
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from pathlib import Path
from typing import Any

from gguf_shield import __version__
from gguf_shield.analyzers.template_ast import analyze_chat_template
from gguf_shield.formats.gguf_parser import GGUF_MAGIC, inspect_gguf_stream
from gguf_shield.formats.safetensors_parser import inspect_safetensors_stream
from gguf_shield.models import ScanReport
from gguf_shield.provenance.registry import verify_repository

DEFAULT_CHUNK_BYTES = 65_536  # 64 KiB base block size (small headers & EOF seeks)
MAX_READAHEAD_CHUNKS = 16  # Up to 1 MiB per sequential Range request (14x fewer RTTs on large vocabs)
DEFAULT_MAX_BYTES = 32 * 1024 * 1024  # 32 MiB strict download cap (handles 262K+ vocab headers)
DEFAULT_MAX_CACHED_CHUNKS = 128
MAX_REDIRECT_HOPS = 5
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)
_HF_SLUG_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_USER_AGENT = f"gguf-supply-chain-shield/{__version__} (range-header-scanner)"


class RemoteRangeError(RuntimeError):
    """Raised when remote HTTP Range inspection fails policy, SSRF, or size bounds."""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Disable urllib automatic redirects so every hop is re-validated against SSRF rules."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        return None


def resolve_remote_target(
    spec: str,
    *,
    hf_revision: str = "main",
    hf_api_base: str = "https://huggingface.co",
) -> tuple[str, str | None]:
    """Resolve `hf://owner/repo/path.gguf` or an `https://` URL to `(url, inferred_repo)`."""
    cleaned = spec.strip()
    if not cleaned:
        raise RemoteRangeError("Remote target URL must not be empty.")
    if cleaned.startswith("hf://"):
        rest = cleaned[5:].lstrip("/")
        parts = rest.split("/", 2)
        if len(parts) < 3 or not all(parts):
            raise RemoteRangeError(
                f"Invalid hf:// URI {spec!r}; expected hf://<owner>/<repo>/<path/to/file.gguf>"
            )
        owner, repo, rel_path = parts
        if (
            not _HF_SLUG_RE.match(owner)
            or owner in (".", "..")
            or not _HF_SLUG_RE.match(repo)
            or repo in (".", "..")
            or any(c in rel_path for c in ("?", "#", "\\"))
            or any(seg in ("", ".", "..") for seg in rel_path.split("/"))
        ):
            raise RemoteRangeError(f"Unsafe or malformed hf:// target path in {spec!r}.")
        base = hf_api_base.rstrip("/")
        rev_q = urllib.parse.quote(hf_revision, safe="")
        path_q = urllib.parse.quote(rel_path, safe="/")
        return f"{base}/{owner}/{repo}/resolve/{rev_q}/{path_q}", f"{owner}/{repo}"

    parsed = urllib.parse.urlparse(cleaned)
    inferred_repo: str | None = None
    if parsed.hostname and parsed.hostname.lower() in ("huggingface.co", "hf.co"):
        segs = [s for s in parsed.path.split("/") if s]
        if len(segs) >= 4 and segs[2] in ("resolve", "blob"):
            inferred_repo = f"{segs[0]}/{segs[1]}"
    return cleaned, inferred_repo


def _is_forbidden_ip_obj(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped is not None and _is_forbidden_ip_obj(addr.ipv4_mapped):
            return True
        if addr.sixtofour is not None and _is_forbidden_ip_obj(addr.sixtofour):
            return True
        if addr.teredo is not None and any(_is_forbidden_ip_obj(a) for a in addr.teredo):
            return True
    return bool(
        not addr.is_global
        or addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def _is_forbidden_ip(ip_str: str) -> bool:
    return _is_forbidden_ip_obj(ipaddress.ip_address(ip_str.split("%", 1)[0]))


def validate_remote_url(
    url: str,
    *,
    allow_private_hosts: bool = False,
    allow_insecure_http: bool = False,
    resolve_dns: bool = True,
) -> urllib.parse.ParseResult:
    """Validate URL scheme and reject loopback/private/link-local targets to mitigate SSRF."""
    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    if scheme == "http":
        if not allow_insecure_http:
            raise RemoteRangeError(
                f"Insecure HTTP URL blocked by default ({url!r}); use HTTPS or --allow-insecure-http."
            )
    elif scheme != "https":
        raise RemoteRangeError(f"Unsupported URL scheme {scheme!r}; only HTTPS (or opt-in HTTP) is allowed.")

    host = parsed.hostname
    if not host:
        raise RemoteRangeError(f"URL is missing a hostname: {url!r}")
    if parsed.username or parsed.password:
        raise RemoteRangeError("Embedded URL credentials are not permitted for remote scanning.")

    if not allow_private_hosts:
        host_norm = host.lower().rstrip(".")
        if (
            host_norm in ("localhost", "localhost.localdomain", "metadata.goog")
            or host_norm.endswith((".local", ".internal", ".localhost"))
        ):
            raise RemoteRangeError(f"Blocked loopback/local or internal hostname {host!r} (SSRF guard).")
        try:
            if _is_forbidden_ip(host):
                raise RemoteRangeError(f"Blocked private/loopback IP address {host!r} (SSRF guard).")
            return parsed
        except ValueError:
            pass
        if resolve_dns:
            port = parsed.port or (443 if scheme == "https" else 80)
            try:
                infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
            except OSError as exc:
                raise RemoteRangeError(f"DNS lookup failed for {host!r}: {exc}") from exc
            for info in infos:
                sockaddr = info[4]
                if sockaddr and _is_forbidden_ip(str(sockaddr[0])):
                    raise RemoteRangeError(
                        f"Blocked host {host!r}: resolves to private/loopback IP {sockaddr[0]} (SSRF guard)."
                    )
    return parsed


def _build_opener(allow_private_hosts: bool) -> urllib.request.OpenerDirector:
    handlers: list[Any] = [_NoRedirectHandler()]
    if allow_private_hosts:
        # Bypass ambient HTTP proxies when explicitly scanning local loopback test servers.
        handlers.append(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener(*handlers)


class HTTPRangeReader(io.RawIOBase):
    """Seekable, chunk-cached BinaryIO over HTTP Range requests with a strict byte budget."""

    def __init__(
        self,
        url: str,
        *,
        timeout: float = 20.0,
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
        max_bytes: int = DEFAULT_MAX_BYTES,
        allow_private_hosts: bool = False,
        allow_insecure_http: bool = False,
    ) -> None:
        super().__init__()
        self._chunk_bytes = max(4096, int(chunk_bytes))
        self._max_bytes = max(self._chunk_bytes, int(max_bytes))
        self._timeout = float(timeout)
        self._allow_private = allow_private_hosts
        self._allow_http = allow_insecure_http
        self._opener = _build_opener(allow_private_hosts)
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self._pos = 0
        self._last_miss_block = -2
        self._seq_streak = 0
        self.bytes_fetched = 0
        self.request_count = 0
        self.final_url = url
        self.total_size = 0

        validate_remote_url(
            url,
            allow_private_hosts=self._allow_private,
            allow_insecure_http=self._allow_http,
        )
        # Prime chunk 0 and learn authoritative total size + resolved CDN target.
        first_chunk, total = self._fetch_range_with_redirects(0, self._chunk_bytes - 1)
        self.total_size = total
        self._put_cache(0, first_chunk)

    def _put_cache(self, block_idx: int, data: bytes) -> None:
        self._cache[block_idx] = data
        self._cache.move_to_end(block_idx)
        while len(self._cache) > DEFAULT_MAX_CACHED_CHUNKS:
            self._cache.popitem(last=False)

    def _fetch_range_with_redirects(self, start: int, end: int) -> tuple[bytes, int]:
        cur_url = self.final_url
        for _ in range(MAX_REDIRECT_HOPS + 1):
            cur_parsed = validate_remote_url(
                cur_url,
                allow_private_hosts=self._allow_private,
                allow_insecure_http=self._allow_http,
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
                resp = self._opener.open(req, timeout=self._timeout)
            except urllib.error.HTTPError as err:
                if err.code in (301, 302, 303, 307, 308):
                    loc = err.headers.get("Location")
                    err.close()
                    if not loc:
                        raise RemoteRangeError(f"HTTP {err.code} redirect without Location header.") from err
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
            except urllib.error.URLError as exc:
                raise RemoteRangeError(f"Remote connection error: {exc.reason}") from exc

            try:
                status = getattr(resp, "status", resp.getcode())
                self.final_url = cur_url
                if status == 206:
                    cr = resp.headers.get("Content-Range", "")
                    m = _CONTENT_RANGE_RE.match(cr.strip())
                    if not m or m.group(3) == "*":
                        raise RemoteRangeError(f"Missing or invalid Content-Range header: {cr!r}")
                    r_start, r_end, r_total = int(m.group(1)), int(m.group(2)), int(m.group(3))
                    if r_start != start or r_end < r_start or r_end >= r_total:
                        raise RemoteRangeError(f"Unexpected Content-Range {cr!r} for start={start}")
                    expected = r_end - r_start + 1
                    if self.bytes_fetched + expected > self._max_bytes:
                        raise RemoteRangeError(
                            f"Remote scan byte budget exceeded ({self.bytes_fetched + expected} > {self._max_bytes})."
                        )
                    data = resp.read(expected + 1)
                    if len(data) > expected:
                        data = data[:expected]
                    if len(data) != expected:
                        raise RemoteRangeError(
                            f"Truncated HTTP 206 body: expected {expected} bytes, got {len(data)}."
                        )
                    self.bytes_fetched += len(data)
                    return data, r_total

                if status == 200:
                    cl_raw = resp.headers.get("Content-Length")
                    cl_val = int(cl_raw) if (cl_raw and cl_raw.isdigit()) else None
                    if cl_val is not None and cl_val > self._max_bytes:
                        raise RemoteRangeError(
                            f"Server ignored Range header (HTTP 200 OK) and file size {cl_val} "
                            f"exceeds max_bytes={self._max_bytes}; aborting download."
                        )
                    budget_left = self._max_bytes - self.bytes_fetched
                    data = resp.read(budget_left + 1)
                    if len(data) > budget_left:
                        raise RemoteRangeError(
                            f"Server ignored Range header (HTTP 200 OK) and response exceeds max_bytes={self._max_bytes}."
                        )
                    self.bytes_fetched += len(data)
                    for idx, off in enumerate(range(0, len(data), self._chunk_bytes)):
                        if idx >= DEFAULT_MAX_CACHED_CHUNKS:
                            break
                        self._put_cache(idx, data[off : off + self._chunk_bytes])
                    slice_data = data[start : end + 1]
                    return slice_data, len(data)

                raise RemoteRangeError(f"Unexpected HTTP status {status} during Range fetch.")
            finally:
                resp.close()

        raise RemoteRangeError(f"Exceeded maximum redirect hops ({MAX_REDIRECT_HOPS}).")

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
                block = self._cache.get(block_idx, b"")
            else:
                self._cache.move_to_end(block_idx)
            take = min(want - len(out), len(block) - block_off)
            if take <= 0:
                break
            out.extend(block[block_off : block_off + take])
            self._pos += take
        return bytes(out)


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
    fmt_report.metadata["_remote_scan"] = {
        "url": url,
        "total_size": reader.total_size,
        "bytes_fetched": reader.bytes_fetched,
        "request_count": reader.request_count,
        "bandwidth_saved_pct": max(0.0, saved_pct),
    }

    findings = list(fmt_report.findings)
    for tpl_key, tpl_body in sorted(fmt_report.chat_templates.items()):
        findings.extend(analyze_chat_template(tpl_body, template_key=tpl_key))

    repo_ref = verify_repo or inferred_repo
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

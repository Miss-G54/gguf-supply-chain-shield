"""URL validation, hf:// resolution, SSRF guard, and DNS-pinned HTTP/HTTPS openers."""
from __future__ import annotations

import http.client
import ipaddress
import re
import socket
import urllib.parse
import urllib.request
from typing import Any

_HF_SLUG_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_HF_REV_RE = re.compile(r"^[A-Za-z0-9._][A-Za-z0-9._-]{0,127}$")
_NUMERIC_LABEL_RE = re.compile(r"^(?:0[xX][0-9a-fA-F]+|[0-9]+)$")
_NAT64_WELL_KNOWN = ipaddress.IPv6Network("64:ff9b::/96")
_NAT64_LOCAL_USE = ipaddress.IPv6Network("64:ff9b:1::/48")
_BLOCKED_HOSTS = frozenset({"localhost", "localhost.localdomain", "metadata", "metadata.goog"})
_BLOCKED_SUFFIXES = (".local", ".internal", ".localhost", ".localdomain", ".arpa", ".home.arpa")
_ALLOWED_PROXY_SCHEMES = frozenset({"http", "https", "socks4", "socks4a", "socks5", "socks5h"})


class RemoteRangeError(RuntimeError):
    """Raised when remote HTTP Range inspection fails policy, SSRF, or size bounds."""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Disable urllib automatic redirects so every hop is re-validated against SSRF rules."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        return None


def has_control_chars(value: str) -> bool:
    """Return True if value contains ASCII control characters (including CR, LF, NUL)."""
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


def resolve_remote_target(
    spec: str,
    *,
    hf_revision: str = "main",
    hf_api_base: str = "https://huggingface.co",
) -> tuple[str, str | None]:
    """Resolve `hf://owner/repo/path.gguf` or an `https://` URL to `(url, inferred_repo)`."""
    if has_control_chars(spec):
        raise RemoteRangeError("Remote target URL contains illegal control characters.")
    cleaned = spec.strip()
    if not cleaned:
        raise RemoteRangeError("Remote target URL must not be empty.")
    if cleaned.startswith("hf://"):
        if (
            not hf_revision
            or has_control_chars(hf_revision)
            or hf_revision in (".", "..")
            or not _HF_REV_RE.match(hf_revision)
        ):
            raise RemoteRangeError(f"Unsafe or malformed Hugging Face revision {hf_revision!r}.")
        if has_control_chars(hf_api_base):
            raise RemoteRangeError("hf_api_base contains illegal control characters.")
        base_parsed = urllib.parse.urlparse(hf_api_base)
        if base_parsed.scheme.lower() not in ("http", "https") or not base_parsed.hostname:
            raise RemoteRangeError(f"Invalid hf_api_base URL: {hf_api_base!r}")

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
        if addr in _NAT64_LOCAL_USE:
            return True
        if addr in _NAT64_WELL_KNOWN:
            embedded = ipaddress.IPv4Address(int(addr) & 0xFFFFFFFF)
            if _is_forbidden_ip_obj(embedded):
                return True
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


def _looks_like_legacy_numeric_ipv4(host_norm: str) -> bool:
    """Detect obfuscated decimal/octal/hex IPv4 literals such as 0177.0.0.1, 0x7f.1, 127.1."""
    labels = host_norm.split(".")
    return bool(labels) and all(_NUMERIC_LABEL_RE.match(lbl) for lbl in labels)


def validate_and_resolve_url(
    url: str,
    *,
    allow_private_hosts: bool = False,
    allow_insecure_http: bool = False,
    resolve_dns: bool = True,
) -> tuple[urllib.parse.ParseResult, tuple[str, ...]]:
    """Validate URL scheme/host against SSRF and return `(parsed, validated_ips)` for DNS pinning."""
    if not isinstance(url, str) or not url.strip():
        raise RemoteRangeError("Remote URL must be a non-empty string.")
    if has_control_chars(url):
        raise RemoteRangeError("Remote URL contains illegal control characters (CR/LF/NUL).")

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

    if allow_private_hosts:
        return parsed, ()

    host_norm = host.lower().rstrip(".")
    if host_norm in _BLOCKED_HOSTS or host_norm.endswith(_BLOCKED_SUFFIXES):
        raise RemoteRangeError(f"Blocked loopback/local or internal hostname {host!r} (SSRF guard).")

    try:
        if _is_forbidden_ip(host):
            raise RemoteRangeError(f"Blocked private/loopback IP address {host!r} (SSRF guard).")
        return parsed, (host.split("%", 1)[0],)
    except ValueError:
        pass

    if "." not in host_norm:
        raise RemoteRangeError(f"Blocked single-label internal hostname {host!r} (SSRF guard).")
    if _looks_like_legacy_numeric_ipv4(host_norm):
        raise RemoteRangeError(f"Blocked legacy numeric/octal/hex IPv4 host {host!r} (SSRF guard).")

    if not resolve_dns:
        return parsed, ()

    port = parsed.port or (443 if scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise RemoteRangeError(f"DNS lookup failed for {host!r}: {exc}") from exc

    pinned: list[str] = []
    for info in infos:
        sockaddr = info[4]
        if len(sockaddr) == 0:
            continue
        ip_text = str(sockaddr[0])
        if _is_forbidden_ip(ip_text):
            raise RemoteRangeError(
                f"Blocked host {host!r}: resolves to private/loopback IP {ip_text} (SSRF guard)."
            )
        clean_ip = ip_text.split("%", 1)[0]
        if clean_ip not in pinned:
            pinned.append(clean_ip)
    if not pinned:
        raise RemoteRangeError(f"DNS lookup returned no usable addresses for {host!r}.")
    return parsed, tuple(pinned)


def validate_remote_url(
    url: str,
    *,
    allow_private_hosts: bool = False,
    allow_insecure_http: bool = False,
    resolve_dns: bool = True,
) -> urllib.parse.ParseResult:
    """Validate URL scheme and reject loopback/private/link-local targets to mitigate SSRF."""
    parsed, _ = validate_and_resolve_url(
        url,
        allow_private_hosts=allow_private_hosts,
        allow_insecure_http=allow_insecure_http,
        resolve_dns=resolve_dns,
    )
    return parsed


def _make_pinned_http_cls(pinned_ips: tuple[str, ...]) -> type[http.client.HTTPConnection]:
    class _PinnedHTTPConnection(http.client.HTTPConnection):
        def connect(self) -> None:
            if getattr(self, "_tunnel_host", None) or not pinned_ips:
                super().connect()
                return
            last_err: OSError | None = None
            src_addr = getattr(self, "source_address", None)
            for ip in pinned_ips:
                try:
                    self.sock = socket.create_connection((ip, self.port), self.timeout, src_addr)
                    return
                except OSError as exc:
                    last_err = exc
            raise last_err if last_err is not None else OSError("Failed to connect to pinned IP")

    return _PinnedHTTPConnection


def _make_pinned_https_cls(pinned_ips: tuple[str, ...]) -> type[http.client.HTTPSConnection]:
    class _PinnedHTTPSConnection(http.client.HTTPSConnection):
        def connect(self) -> None:
            if getattr(self, "_tunnel_host", None) or not pinned_ips:
                super().connect()
                return
            last_err: OSError | None = None
            src_addr = getattr(self, "source_address", None)
            ssl_ctx = getattr(self, "_context", None)
            if ssl_ctx is None:
                raise OSError("Missing SSL context on HTTPSConnection")
            for ip in pinned_ips:
                try:
                    raw_sock = socket.create_connection((ip, self.port), self.timeout, src_addr)
                except OSError as exc:
                    last_err = exc
                    continue
                try:
                    self.sock = ssl_ctx.wrap_socket(raw_sock, server_hostname=self.host)
                    return
                except Exception:
                    raw_sock.close()
                    raise
            raise last_err if last_err is not None else OSError("Failed to connect to pinned IP")

    return _PinnedHTTPSConnection


def _validate_ambient_proxies(proxies: dict[str, str]) -> None:
    for proto in ("http", "https"):
        pval = proxies.get(proto)
        if not pval:
            continue
        if has_control_chars(pval):
            raise RemoteRangeError(f"Ambient {proto} proxy URL contains control characters.")
        pscheme = urllib.parse.urlparse(pval).scheme.lower()
        if pscheme and pscheme not in _ALLOWED_PROXY_SCHEMES:
            raise RemoteRangeError(f"Unsupported ambient {proto} proxy scheme {pscheme!r}.")


def build_pinned_opener(
    *,
    allow_private_hosts: bool,
    pinned_ips: tuple[str, ...] = (),
) -> urllib.request.OpenerDirector:
    """Build a no-redirect urllib opener pinning validated IPs when connecting directly."""
    handlers: list[Any] = [_NoRedirectHandler()]
    if allow_private_hosts:
        handlers.append(urllib.request.ProxyHandler({}))
        return urllib.request.build_opener(*handlers)

    proxies = urllib.request.getproxies()
    _validate_ambient_proxies(proxies)
    if pinned_ips and not (proxies.get("http") or proxies.get("https")):
        http_cls = _make_pinned_http_cls(pinned_ips)
        https_cls = _make_pinned_https_cls(pinned_ips)

        class _PinnedHTTPHandler(urllib.request.HTTPHandler):
            def http_open(self, req: urllib.request.Request) -> Any:
                return self.do_open(http_cls, req)

        class _PinnedHTTPSHandler(urllib.request.HTTPSHandler):
            def https_open(self, req: urllib.request.Request) -> Any:
                return self.do_open(https_cls, req, context=getattr(self, "_context", None))

        handlers.extend([urllib.request.ProxyHandler({}), _PinnedHTTPHandler(), _PinnedHTTPSHandler()])
    return urllib.request.build_opener(*handlers)

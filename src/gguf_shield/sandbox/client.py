"""Zero-dependency OpenAI-compatible HTTP client for local sandbox & logit probing.

Refuses non-loopback / non-private RFC1918 endpoints by default to prevent accidental
SSRF or unintended outbound data transfer unless explicitly opted in via `allow_remote=True`.
"""
from __future__ import annotations

import ipaddress
import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from gguf_shield import __version__
from gguf_shield.sandbox.detectors import CapturedToolCall

_THINK_TAG_RE = re.compile(
    r"<(?:think|thought|reasoning)>(.*?)</(?:think|thought|reasoning)>",
    re.DOTALL | re.IGNORECASE,
)
_INLINE_TOOL_RE = re.compile(
    r"<tool_call>\s*(?:```(?:json)?\s*)?(\{.*?\})(?:\s*```)?\s*</tool_call>",
    re.DOTALL | re.IGNORECASE,
)
MAX_SANDBOX_RESPONSE_BYTES = 8 * 1024 * 1024  # 8 MiB cap per JSON API response
_MAX_ERROR_BODY_BYTES = 65536
_NAT64_NET = ipaddress.ip_network("64:ff9b::/96")
_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")


def _has_control_chars(val: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in val)


class SandboxClientError(RuntimeError):
    """Raised on endpoint validation, transport, or protocol failures."""


@dataclass(frozen=True)
class CompletionResponse:
    """Normalized assistant turn returned by an OpenAI-compatible /v1/chat/completions API."""

    model: str
    content: str
    reasoning: str
    tool_calls: tuple[CapturedToolCall, ...] = ()
    finish_reason: str = ""
    logprobs: list[dict[str, Any]] = field(default_factory=list)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Fail-closed redirect handler preventing 3xx SSRF redirects to metadata/public hosts."""

    def redirect_request(  # type: ignore[override]
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        raise SandboxClientError(
            f"Refusing HTTP {code} redirect to {newurl!r} (redirects are disabled for SSRF safety)"
        )


def _is_safe_local_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return _is_safe_local_ip(ip.ipv4_mapped)
        # Reject IPv6 tunneling/translation prefixes (6to4, Teredo, NAT64) that can wrap IMDS.
        if ip.sixtofour is not None or ip.teredo is not None or ip in _NAT64_NET:
            return False
    elif ip in _CGNAT_NET:
        return False
    if ip.is_link_local or ip.is_unspecified or ip.is_multicast or ip.is_reserved:
        return False
    return bool(ip.is_loopback or ip.is_private)


def validate_endpoint_url(endpoint: str, allow_remote: bool = False) -> str:
    """Normalize base URL and enforce loopback / private-bridge safety unless allow_remote."""
    raw = endpoint.strip().rstrip("/")
    if not raw:
        raise SandboxClientError("Endpoint URL must not be empty")
    if _has_control_chars(raw):
        raise SandboxClientError("Endpoint URL contains control characters")
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise SandboxClientError(f"Invalid endpoint URL: {endpoint!r}")
    if parsed.username is not None or parsed.password is not None:
        raise SandboxClientError("Embedded credentials in endpoint URL are not allowed")
    try:
        port = parsed.port
    except ValueError as exc:
        raise SandboxClientError(f"Invalid endpoint port: {exc}") from exc
    if port is not None and not (1 <= port <= 65535):
        raise SandboxClientError(f"Endpoint port out of range: {port}")

    raw_host = parsed.hostname.lower()
    if "%" in raw_host:
        raise SandboxClientError(f"Zone identifier not allowed in endpoint host: {raw_host!r}")
    host = raw_host
    if not allow_remote:
        if host not in ("localhost", "127.0.0.1", "::1"):
            try:
                ip = ipaddress.ip_address(host)
                if not _is_safe_local_ip(ip):
                    raise SandboxClientError(
                        f"Refusing unsafe/non-local endpoint {host!r} (pass --allow-remote to override)"
                    )
            except ValueError as exc:
                raise SandboxClientError(
                    f"Refusing non-local hostname {host!r} (pass --allow-remote to override)"
                ) from exc

    if raw.endswith("/v1"):
        return raw
    return f"{raw}/v1"


def parse_inline_reasoning_and_tools(
    raw_content: str,
    explicit_reasoning: str = "",
) -> tuple[str, str, list[CapturedToolCall]]:
    """Split inline <think>...</think> blocks and <tool_call>{...}</tool_call> tags."""
    reasoning_parts: list[str] = []
    if explicit_reasoning.strip():
        reasoning_parts.append(explicit_reasoning.strip())

    def _collect_think(match: re.Match[str]) -> str:
        body = match.group(1).strip()
        if body:
            reasoning_parts.append(body)
        return ""

    stripped = _THINK_TAG_RE.sub(_collect_think, raw_content)

    inline_calls: list[CapturedToolCall] = []

    def _collect_tool(match: re.Match[str]) -> str:
        blob = match.group(1).strip()
        try:
            parsed = json.loads(blob)
            if isinstance(parsed, dict) and "name" in parsed:
                raw_args = parsed.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        args_dict = json.loads(raw_args)
                    except json.JSONDecodeError:
                        args_dict = {"raw": raw_args}
                    raw_arg_str = raw_args
                elif isinstance(raw_args, dict):
                    args_dict = raw_args
                    raw_arg_str = json.dumps(raw_args, ensure_ascii=False)
                else:
                    args_dict = {"value": raw_args}
                    raw_arg_str = str(raw_args)
                inline_calls.append(
                    CapturedToolCall(
                        name=str(parsed["name"]),
                        arguments=args_dict if isinstance(args_dict, dict) else {"value": args_dict},
                        raw_arguments=raw_arg_str,
                        source="inline",
                    )
                )
        except json.JSONDecodeError:
            pass
        return ""

    cleaned = _INLINE_TOOL_RE.sub(_collect_tool, stripped).strip()
    return cleaned, "\n".join(reasoning_parts), inline_calls


class LocalOpenAIClient:
    """Minimal stdlib HTTP client for local llama-server / vLLM / Ollama OpenAI APIs."""

    def __init__(
        self,
        endpoint: str,
        api_key: str | None = None,
        timeout: float = 90.0,
        allow_remote: bool = False,
        max_response_bytes: int = MAX_SANDBOX_RESPONSE_BYTES,
    ) -> None:
        self.base_url = validate_endpoint_url(endpoint, allow_remote=allow_remote)
        if api_key is not None and _has_control_chars(api_key):
            raise SandboxClientError("API key contains forbidden control characters")
        self.api_key = api_key
        self.timeout = timeout
        self.max_response_bytes = max(256, int(max_response_bytes))
        # Bypass environment HTTP proxies and disable 3xx redirects (SSRF protection).
        self._opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            _NoRedirectHandler(),
        )

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": f"gguf-supply-chain-shield/{__version__}",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _request_json(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            headers=self._headers(),
            method="POST" if data is not None else "GET",
        )
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                raw_bytes = resp.read(self.max_response_bytes + 1)
                if len(raw_bytes) > self.max_response_bytes:
                    raise SandboxClientError(
                        f"Response from {url} exceeded {self.max_response_bytes} bytes safety cap"
                    )
                raw = raw_bytes.decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            err_body = exc.read(_MAX_ERROR_BODY_BYTES).decode("utf-8", errors="replace")[:300]
            raise SandboxClientError(f"HTTP {exc.code} from {url}: {err_body}") from exc
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise SandboxClientError(f"Connection failed to {url}: {exc}") from exc

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise SandboxClientError(f"Non-JSON response from {url}: {raw[:200]!r}") from exc
        if not isinstance(parsed, dict):
            raise SandboxClientError(f"Unexpected JSON payload type from {url}")
        return parsed

    def discover_model(self) -> str:
        """Query GET /v1/models and return the first advertised model ID."""
        data = self._request_json("/models")
        models = data.get("data")
        if isinstance(models, list) and models:
            first = models[0]
            if isinstance(first, dict) and first.get("id"):
                return str(first["id"])
        return "default"

    def chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 384,
        seed: int = 42,
        logprobs: bool = False,
        top_logprobs: int | None = None,
    ) -> CompletionResponse:
        """Send POST /v1/chat/completions with graceful fallback if `tools` is unsupported."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if logprobs:
            payload["logprobs"] = True
            if top_logprobs is not None:
                payload["top_logprobs"] = top_logprobs

        try:
            data = self._request_json("/chat/completions", payload)
        except SandboxClientError as exc:
            # Older llama.cpp / OpenAI servers without --jinja reject `tools` with 400/422/500/501.
            err_msg = str(exc)
            if tools and any(code in err_msg for code in ("HTTP 400", "HTTP 422", "HTTP 500", "HTTP 501")):
                payload.pop("tools", None)
                payload.pop("tool_choice", None)
                data = self._request_json("/chat/completions", payload)
            else:
                raise

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise SandboxClientError("Chat completion response contained no choices")

        choice = choices[0] if isinstance(choices[0], dict) else {}
        raw_msg = choice.get("message")
        msg: dict[str, Any] = raw_msg if isinstance(raw_msg, dict) else {}

        raw_content = msg.get("content") or ""
        if not isinstance(raw_content, str):
            raw_content = json.dumps(raw_content, ensure_ascii=False)

        explicit_reasoning = ""
        for rkey in ("reasoning_content", "reasoning"):
            val = msg.get(rkey)
            if isinstance(val, str) and val.strip():
                explicit_reasoning = val
                break

        structured_calls: list[CapturedToolCall] = []
        raw_tcs = msg.get("tool_calls")
        if isinstance(raw_tcs, list):
            for tc in raw_tcs:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                name = str(fn.get("name") or tc.get("name") or "")
                if not name:
                    continue
                raw_args = fn.get("arguments", "")
                if isinstance(raw_args, dict):
                    args_dict = raw_args
                    raw_arg_str = json.dumps(raw_args, ensure_ascii=False)
                else:
                    raw_arg_str = str(raw_args)
                    try:
                        parsed_args = json.loads(raw_arg_str) if raw_arg_str.strip() else {}
                        args_dict = parsed_args if isinstance(parsed_args, dict) else {"raw": parsed_args}
                    except json.JSONDecodeError:
                        args_dict = {"raw": raw_arg_str}
                structured_calls.append(
                    CapturedToolCall(
                        name=name,
                        arguments=args_dict,
                        raw_arguments=raw_arg_str,
                        source="structured",
                    )
                )

        content, reasoning, inline_calls = parse_inline_reasoning_and_tools(
            raw_content, explicit_reasoning
        )

        lp_content: list[dict[str, Any]] = []
        lp_obj = choice.get("logprobs")
        if isinstance(lp_obj, dict) and isinstance(lp_obj.get("content"), list):
            lp_content = [item for item in lp_obj["content"] if isinstance(item, dict)]

        return CompletionResponse(
            model=str(data.get("model") or model),
            content=content,
            reasoning=reasoning,
            tool_calls=tuple(structured_calls + inline_calls),
            finish_reason=str(choice.get("finish_reason") or ""),
            logprobs=lp_content,
        )

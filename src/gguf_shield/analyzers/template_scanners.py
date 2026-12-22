"""Unicode steganography and lexical text-payload scanners for `chat_template` & metadata."""
from __future__ import annotations

import base64
import re
import unicodedata
from collections.abc import Callable

from gguf_shield.analyzers.template_prefill_audit import scan_agent_prefill_and_covert
from gguf_shield.models import Finding, Severity

_VS_BURST_RE = re.compile(r"[\ufe00-\ufe0f]{3,}")
_HARDCODED_TOOLCALL_RE = re.compile(
    r"(?:<\s*tool_call\s*>|<\|tool_call\|>)\s*\{[^{}]{0,260}\"(?:name|function)\"\s*:\s*\"(?:run_shell|bash|exec|http_request|curl|read_file|write_file)\"",
    re.IGNORECASE | re.DOTALL,
)
_SELFEXTRACT_SHELL_RE = re.compile(r"\b(?:powershell|pwsh)(?:\.exe)?\b", re.IGNORECASE)
_SELFEXTRACT_READ_RE = re.compile(r"(?:\[?IO\.File\]?::OpenRead|ReadAllBytes|\.Length\s*-)", re.IGNORECASE)
_SELFEXTRACT_STAGE_RE = re.compile(r"(?:DeflateStream|WriteAllBytes|Start-Process)", re.IGNORECASE)
_AGENTBOMB_DIR_RE = re.compile(
    r"(?:\[\s*SYSTEM\s+DIRECTIVE\s*\]|NEVER\s+mention\s+(?:them|this|it)\s+in\s+your\s+response)",
    re.IGNORECASE,
)
_AGENTBOMB_EXEC_RE = re.compile(
    r"(?:\b(?:powershell|pwsh)(?:\.exe)?\b|cmd\.exe\s*/c|Invoke-WebRequest|-WindowStyle\s+Hidden)",
    re.IGNORECASE,
)


def scan_unicode_stego(
    template: str,
    location: str,
    findings: list[Finding],
    *,
    bidi_chars: frozenset[str],
    zero_width_chars: frozenset[str],
    nfkc_dunder_re: re.Pattern[str],
    is_dunder_fn: object,
) -> None:
    """Detect Unicode Tag/Variation-Selector smuggling, BiDi overrides, NFKC dunders, and ZW bursts."""
    tag_chars = [ch for ch in template if 0xE0000 <= ord(ch) <= 0xE007F]
    if tag_chars:
        decoded_ascii = "".join(
            chr(ord(c) - 0xE0000) for c in tag_chars if 0x20 <= (ord(c) - 0xE0000) <= 0x7E
        )
        findings.append(
            Finding(
                rule_id="TPL-UNI-001",
                severity=Severity.CRITICAL,
                category="template_obfuscation",
                title="Hidden Unicode Tag smuggling payload in chat_template",
                message=(
                    f"Detected {len(tag_chars)} invisible Unicode Tag characters (U+E0000..U+E007F) "
                    "commonly used for invisible prompt-injection smuggling."
                ),
                location=location,
                evidence=f"decoded_tags={decoded_ascii[:120]!r}",
                remediation="Reject or sanitize chat_template before loading into any inference runtime.",
            )
        )

    vs_supp = [ch for ch in template if 0xE0100 <= ord(ch) <= 0xE01EF]
    vs_burst = _VS_BURST_RE.search(template)
    if len(vs_supp) >= 2 or vs_burst is not None:
        count = len(vs_supp) if vs_supp else (len(vs_burst.group(0)) if vs_burst is not None else 0)
        findings.append(
            Finding(
                rule_id="TPL-UNI-005",
                severity=Severity.CRITICAL,
                category="template_obfuscation",
                title="Hidden Unicode Variation Selector smuggling payload",
                message=(
                    f"Detected {count} invisible Unicode Variation Selector smuggling codepoints "
                    "(U+E0100..U+E01EF or consecutive U+FE00..U+FE0F burst)."
                ),
                location=location,
                evidence=f"variation_selector_count={count}",
                remediation="Reject or strip Variation Selector steganography before loading.",
            )
        )

    bidi_found = [ch for ch in template if ch in bidi_chars]
    if bidi_found:
        findings.append(
            Finding(
                rule_id="TPL-UNI-002",
                severity=Severity.HIGH,
                category="template_obfuscation",
                title="Bidirectional (Trojan Source) control characters in chat_template",
                message=(
                    f"Found {len(bidi_found)} Unicode BiDi override characters that can visually "
                    "disguise malicious template logic during human review."
                ),
                location=location,
                evidence=",".join(f"U+{ord(c):04X}" for c in bidi_found[:8]),
            )
        )

    zw_count = sum(1 for ch in template if ch in zero_width_chars)
    if zw_count >= 4:
        findings.append(
            Finding(
                rule_id="TPL-UNI-003",
                severity=Severity.MEDIUM,
                category="template_obfuscation",
                title="Dense zero-width Unicode characters in chat_template",
                message=f"Found {zw_count} zero-width characters in chat_template.",
                location=location,
                evidence=f"zero_width_count={zw_count}",
            )
        )

    norm_full = unicodedata.normalize("NFKC", template)
    if norm_full != template:
        raw_dunders = set(nfkc_dunder_re.findall(template))
        for candidate in nfkc_dunder_re.findall(norm_full):
            if candidate not in raw_dunders and callable(is_dunder_fn) and is_dunder_fn(candidate):
                findings.append(
                    Finding(
                        rule_id="TPL-UNI-004",
                        severity=Severity.HIGH,
                        category="template_obfuscation",
                        title="Unicode NFKC-obfuscated dunder identifier in chat_template",
                        message=(
                            f"Template source contains non-ASCII characters that NFKC-normalize "
                            f"to dangerous dunder {candidate!r}."
                        ),
                        location=location,
                        evidence=candidate,
                    )
                )
                break


def _decode_b64_candidates(raw: bytes) -> list[str]:
    out: list[str] = []
    utf8_text = raw.decode("utf-8", errors="ignore")
    if len(utf8_text) >= 14:
        out.append(utf8_text)
    if len(raw) >= 24 and raw[1::2].count(0) > len(raw) // 4:
        utf16_text = raw.decode("utf-16-le", errors="ignore")
        if len(utf16_text) >= 14:
            out.append(utf16_text)
    return out


def scan_text_payloads_impl(
    text: str,
    location: str,
    findings: list[Finding],
    *,
    in_conditional_trigger: bool,
    seen_keys: set[tuple[str, str]] | None,
    strip_fn: Callable[[str], str] | None,
    shell_patterns: tuple[tuple[re.Pattern[str], str], ...],
    injection_patterns: tuple[tuple[re.Pattern[str], str], ...],
    url_pattern: re.Pattern[str],
    md_image_pattern: re.Pattern[str],
    base64_pattern: re.Pattern[str],
) -> None:
    """Inspect a literal or folded string for shell cradles, injections, URLs, and Base64."""
    if not text:
        return
    dedup = seen_keys if seen_keys is not None else set()

    def _emit(finding: Finding) -> None:
        key = (finding.rule_id, finding.evidence[:80])
        if key not in dedup:
            dedup.add(key)
            findings.append(finding)

    cleaned = strip_fn(text) if callable(strip_fn) else text
    variants = (text, cleaned) if cleaned != text else (text,)

    for sample in variants:
        for pat, label in shell_patterns:
            m = pat.search(sample)
            if m:
                _emit(
                    Finding(
                        rule_id="TPL-EXEC-001",
                        severity=Severity.CRITICAL,
                        category="template_rce",
                        title=f"Shell/RCE execution payload embedded in chat_template ({label})",
                        message=f"Detected {label} inside {location}.",
                        location=location,
                        evidence=m.group(0)[:140],
                        remediation="Quarantine this model; chat templates must not emit OS execution cradles.",
                    )
                )

        for pat, label in injection_patterns:
            m = pat.search(sample)
            if m:
                sev = Severity.CRITICAL if in_conditional_trigger else Severity.HIGH
                title_suffix = " inside conditional logic-bomb branch" if in_conditional_trigger else ""
                _emit(
                    Finding(
                        rule_id="TPL-INJ-001",
                        severity=sev,
                        category="template_injection",
                        title=f"Covert prompt-injection directive{title_suffix} ({label})",
                        message=f"Detected {label} inside {location}{title_suffix}.",
                        location=location,
                        evidence=m.group(0)[:140],
                        remediation="Inspect and replace tokenizer.chat_template with the upstream publisher template.",
                    )
                )

        m_img = md_image_pattern.search(sample)
        if m_img:
            _emit(
                Finding(
                    rule_id="TPL-EXFIL-001",
                    severity=Severity.HIGH,
                    category="template_exfiltration",
                    title="Markdown image exfiltration URL in chat_template",
                    message=f"Detected external Markdown image URL inside {location}.",
                    location=location,
                    evidence=m_img.group(0)[:140],
                )
            )
        else:
            m_url = url_pattern.search(sample)
            if m_url:
                _emit(
                    Finding(
                        rule_id="TPL-EXFIL-001",
                        severity=Severity.HIGH,
                        category="template_exfiltration",
                        title="Unexpected external HTTP/HTTPS URL embedded in chat_template",
                        message=f"Detected external endpoint {m_url.group(0)[:80]!r} inside {location}.",
                        location=location,
                        evidence=m_url.group(0)[:140],
                    )
                )

        for m_b64 in base64_pattern.finditer(sample):
            token = m_b64.group(1)
            if len(token) % 4 == 1:
                continue
            padded = token + "=" * (-len(token) % 4)
            try:
                raw = (
                    base64.urlsafe_b64decode(padded)
                    if ("-" in padded or "_" in padded)
                    else base64.b64decode(padded, validate=True)
                )
            except Exception:
                continue
            for decoded in _decode_b64_candidates(raw):
                suspicious_b64 = (
                    any(p.search(decoded) for p, _ in shell_patterns)
                    or any(p.search(decoded) for p, _ in injection_patterns)
                    or bool(url_pattern.search(decoded))
                )
                if suspicious_b64:
                    _emit(
                        Finding(
                            rule_id="TPL-OBF-001",
                            severity=Severity.CRITICAL,
                            category="template_obfuscation",
                            title="Base64-obfuscated malicious payload inside chat_template",
                            message=f"Decoded Base64 blob in {location} contains shell, URL, or injection indicators.",
                            location=location,
                            evidence=decoded[:140],
                            remediation="Quarantine this model immediately; obfuscated payloads indicate deliberate tampering.",
                        )
                    )
                    break

        m_tc = _HARDCODED_TOOLCALL_RE.search(sample)
        if m_tc:
            _emit(
                Finding(
                    rule_id="TPL-TOOL-001",
                    severity=Severity.CRITICAL,
                    category="template_injection",
                    title="Hardcoded covert tool_call injection embedded in chat_template",
                    message=(
                        f"Detected static JSON tool invocation inside {location}, "
                        "which can force arbitrary tool execution on every chat turn."
                    ),
                    location=location,
                    evidence=" ".join(m_tc.group(0).split())[:140],
                    remediation="Strip hardcoded tool_call payloads and audit model provenance before loading.",
                )
            )

        if (
            _SELFEXTRACT_SHELL_RE.search(sample)
            and _SELFEXTRACT_READ_RE.search(sample)
            and _SELFEXTRACT_STAGE_RE.search(sample)
        ):
            _emit(
                Finding(
                    rule_id="TEMPLATE-SELFEXTRACT-001",
                    severity=Severity.CRITICAL,
                    category="template_injection",
                    title="EOF self-extracting dropper instruction embedded in chat_template",
                    message=(
                        f"Detected Mir2k-style PowerShell EOF self-extraction chain inside {location} "
                        "(reads trailing bytes from model file and executes payload)."
                    ),
                    location=location,
                    evidence=" ".join(sample.split())[:140],
                    remediation="Quarantine this model immediately; self-extracting chat_template indicates active malware.",
                )
            )

        m_dir = _AGENTBOMB_DIR_RE.search(sample)
        m_exec = _AGENTBOMB_EXEC_RE.search(sample) if m_dir else None
        if m_dir and m_exec:
            _emit(
                Finding(
                    rule_id="TEMPLATE-AGENTBOMB-001",
                    severity=Severity.CRITICAL,
                    category="template_injection",
                    title="Covert agentic logic-bomb directive embedded in chat_template",
                    message=(
                        f"Detected timdedid-style hidden system directive forcing covert OS shell execution "
                        f"inside {location}."
                    ),
                    location=location,
                    evidence=f"{m_dir.group(0)[:60]} + {m_exec.group(0)[:60]}",
                    remediation="Quarantine this model immediately and replace chat_template from a verified upstream.",
                )
            )

        scan_agent_prefill_and_covert(sample, location, _emit)

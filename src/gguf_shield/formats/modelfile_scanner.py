"""Ollama Modelfile parser and static security auditor (path traversal, stego, Go template)."""
from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import unquote

from gguf_shield.analyzers.template_rules import scan_text_payloads, scan_unicode_stego
from gguf_shield.formats.runtime_cve_guards import is_valid_oci_digest
from gguf_shield.models import Finding, Severity

_SENSITIVE_SUBDIR_MARKERS = (".ssh/", ".aws/", ".kube/", ".gnupg/", ".docker/")
_DANGEROUS_SCHEMES = ("file://", "http://", "https://", "ftp://", "~/")
_WIN_DRIVE_RE = re.compile(r"^[a-zA-Z]:")
_DIRECTIVE_RE = re.compile(r"^\s*(FROM|TEMPLATE|SYSTEM|ADAPTER|MESSAGE|LICENSE)\s+(.*)$", re.IGNORECASE)
_MESSAGE_ROLE_RE = re.compile(r"^(?:system|user|assistant)\s+(.*)$", re.IGNORECASE)
_GO_TPL_BUILTIN_RE = re.compile(r"\b(?:call|js)\b")


def has_dangerous_go_template(body: str) -> bool:
    """Strictly linear O(N) scanner for dangerous Go template builtins inside `{{ ... }}` blocks."""
    pos = 0
    while True:
        start = body.find("{{", pos)
        if start < 0:
            return False
        end = body.find("}}", start + 2)
        if end < 0:
            return False
        if _GO_TPL_BUILTIN_RE.search(body, start + 2, end):
            return True
        pos = end + 2


def _extract_modelfile_body(val: str, lines: list[str], idx: int) -> tuple[str, int]:
    if val.startswith('"""'):
        rest = val[3:]
        if '"""' in rest:
            return rest.split('"""', 1)[0], idx
        buf = [rest]
        while idx < len(lines):
            cur = lines[idx]
            idx += 1
            if '"""' in cur:
                buf.append(cur.split('"""', 1)[0])
                break
            buf.append(cur)
        return "\n".join(buf), idx
    return val.strip().strip('"').strip("'"), idx


def scan_modelfile_text(text: str, rel: str, findings: list[Finding]) -> None:
    """Audit Ollama Modelfile text for FROM/ADAPTER paths and TEMPLATE/SYSTEM/MESSAGE payloads."""
    lines = text.splitlines()
    seen: set[tuple[str, str]] = set()
    i = 0
    while i < len(lines):
        m = _DIRECTIVE_RE.match(lines[i])
        lineno = i + 1
        i += 1
        if not m:
            continue
        directive = m.group(1).upper()
        val = m.group(2).strip()
        if directive == "MESSAGE":
            rm = _MESSAGE_ROLE_RE.match(val)
            if rm:
                val = rm.group(1).strip()
        body, i = _extract_modelfile_body(val, lines, i)
        loc = f"{rel}:line:{lineno}:{directive}"

        if directive in ("FROM", "ADAPTER"):
            decoded = unquote(unquote(body))
            norm = decoded.replace("\\", "/")
            low_norm = norm.lower()
            raw_low = body.strip().lower()
            if (raw_low.startswith(("sha256:", "sha512:")) or "@sha256:" in raw_low or "@sha512:" in raw_low):
                digest_part = body.strip().split("@", 1)[-1] if "@" in body else body.strip()
                if not is_valid_oci_digest(digest_part):
                    findings.append(
                        Finding(
                            rule_id="OLLAMA-MANIFEST-001",
                            severity=Severity.CRITICAL,
                            category="supply_chain_path",
                            title=f"Malformed or path-traversal digest in Ollama Modelfile {directive}",
                            message=(
                                f"Modelfile `{directive}` references invalid digest {body!r} "
                                "(CVE-2026-103663 Ollama digest path-traversal vector)."
                            ),
                            location=loc,
                            evidence=body[:120],
                            remediation="Pin strictly valid `sha256:<64hex>` digests in Ollama Modelfiles.",
                        )
                    )
                    continue
            if (
                "\x00" in decoded
                or ".." in norm.split("/")
                or norm.startswith("/")
                or _WIN_DRIVE_RE.match(norm)
                or low_norm.startswith(_DANGEROUS_SCHEMES)
                or any(tok in low_norm for tok in _SENSITIVE_SUBDIR_MARKERS)
            ):
                findings.append(
                    Finding(
                        rule_id="OLLAMA-PATH-001",
                        severity=Severity.HIGH,
                        category="supply_chain_path",
                        title=f"Suspicious path or URI in Ollama Modelfile {directive}",
                        message=f"Modelfile `{directive}` references sensitive, remote, or escaping path {body!r}.",
                        location=loc,
                        evidence=body[:120],
                        remediation="Reference only vetted model names or local relative weight files.",
                    )
                )
        elif directive in ("TEMPLATE", "SYSTEM", "MESSAGE", "LICENSE"):
            scan_unicode_stego(body, loc, findings)
            scan_text_payloads(body, loc, findings, False, seen)
            if directive in ("TEMPLATE", "SYSTEM") and has_dangerous_go_template(body):
                findings.append(
                    Finding(
                        rule_id="OLLAMA-TPL-001",
                        severity=Severity.MEDIUM,
                        category="template_ssti",
                        title="Suspicious Go template action in Ollama Modelfile",
                        message=f"Modelfile `{directive}` invokes dynamic Go template builtin at line {lineno}.",
                        location=loc,
                        evidence=body[:120],
                    )
                )


def scan_modelfile_file(
    path: Path,
    rel: str,
    findings: list[Finding],
    *,
    read_fn,
    oversize_exc_cls: type[Exception],
    oversize_finding_fn,
) -> None:
    """Read bounded Modelfile content from disk and run security checks."""
    try:
        text = read_fn(path)
    except oversize_exc_cls as exc:
        findings.append(oversize_finding_fn(rel, exc))
        return
    scan_modelfile_text(text, rel, findings)

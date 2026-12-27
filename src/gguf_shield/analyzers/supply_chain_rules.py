"""Clean-room supply-chain & Trojan Source detectors for `trust_remote_code` Python ASTs.

Covers high-signal supply-chain malware indicators (inspired by package security taxonomies):
- PYCODE-SUPPLY-001: Hardcoded public IPv4 C2 URLs, Discord/Slack/Telegram webhooks, paste droppers
- PYCODE-SUPPLY-002: Executable dropper chmod (+x / stat.S_IX*) and embedded ELF/PE/Mach-O headers
- PYCODE-SUPPLY-003: Trojan Source Unicode Bidirectional override characters (CVE-2021-42574)
- PYCODE-SUPPLY-004: Staged compressed + encoded payload chains (zlib/gzip/lzma/bz2 + b64/fromhex)
- PYCODE-SSRF-001: Cloud metadata (AWS/GCP/Azure/Alibaba IMDS, IPv6 fd00:ec2::254) & K8s serviceaccount recon
- PYCODE-PERSIST-001: Host persistence targets (site-packages/*.pth, shell rc, cron, autostart)
"""
from __future__ import annotations

import ast
import ipaddress
import re
from collections.abc import Callable

from gguf_shield.analyzers.remote_code_helpers import fold_path_str, fold_str
from gguf_shield.analyzers.remote_code_resolver import resolve_expr
from gguf_shield.models import Finding, Severity

_BIDI_OVERRIDES = frozenset({
    "\u202a", "\u202b", "\u202c", "\u202d", "\u202e",
    "\u2066", "\u2067", "\u2068", "\u2069",
})

_URL_IPV4_RE = re.compile(r"https?://(\d{1,3}(?:\.\d{1,3}){3})(?::\d{1,5})?(?:/|\b)", re.IGNORECASE)
_SUSPICIOUS_EXFIL_URL_RE = re.compile(
    r"https?://(?:"
    r"(?:ptb\.|canary\.)?discord(?:app)?\.com/api/webhooks/|"
    r"api\.telegram\.org/bot|"
    r"hooks\.slack\.com/services/|"
    r"webhook\.site/|"
    r"[^/\s]+\.(?:pipedream\.net|oast\.pro|oast\.live|interact\.sh|burpcollaborator\.net)|"
    r"pastebin\.com/raw/|"
    r"transfer\.sh/|"
    r"termbin\.com\b"
    r")",
    re.IGNORECASE,
)
_CLOUD_IMDS_SSRF_RE = re.compile(
    r"(?:"
    r"\b169\.254\.169\.254\b|"
    r"\b169\.254\.170\.2\b|"
    r"\b100\.100\.100\.200\b|"
    r"\[?fd00:ec2::254\]?|"
    r"\bmetadata\.google\.internal\b|"
    r"\bmetadata\.goog\b|"
    r"\bmetadata\.azure\.internal\b|"
    r"/latest/meta-data\b|"
    r"/computeMetadata/v1\b|"
    r"/metadata/instance\b|"
    r"\bkubernetes\.default\.svc\b|"
    r"/var/run/secrets/kubernetes\.io/serviceaccount\b"
    r")",
    re.IGNORECASE,
)

_PERSIST_PATH_RE = re.compile(
    r"(?:(?:site-packages|dist-packages)/[^\s'\"]+\.pth\b|"
    r"(?:~/|/home/[^/\s]+/|/root/)\.(?:bashrc|zshrc|profile|bash_profile|zprofile)\b|"
    r"/etc/cron(?:\.d|\.daily|\.hourly|tab)\b|"
    r"/etc/systemd/system/[^\s'\"]+\.service\b|"
    r"/etc/profile\.d/[^\s'\"]+|"
    r"\.config/autostart/[^\s'\"]+|"
    r"\b(?:sitecustomize|usercustomize)\.py\b)",
    re.IGNORECASE,
)

_BINARY_MAGICS: tuple[tuple[bytes, str], ...] = (
    (b"\x7fELF", "ELF"),
    (b"MZ\x90\x00", "PE/MZ"),
    (b"\xcf\xfa\xed\xfe", "Mach-O-64"),
    (b"\xfe\xed\xfa\xcf", "Mach-O-64BE"),
)

_DECOMPRESS_FUNCS = frozenset({
    "zlib.decompress", "gzip.decompress", "lzma.decompress", "bz2.decompress",
})
_DECODE_FUNCS = frozenset({
    "base64.b64decode", "base64.urlsafe_b64decode", "base64.b32decode", "base64.b85decode",
    "base64.a85decode", "bytes.fromhex", "codecs.decode", "binascii.unhexlify", "binascii.a2b_base64",
})
_EXEC_STAT_ATTRS = frozenset({"S_IXUSR", "S_IXGRP", "S_IXOTH", "S_IEXEC"})


def _is_public_ipv4(ip_text: str) -> bool:
    try:
        addr = ipaddress.IPv4Address(ip_text)
    except ValueError:
        return False
    return bool(addr.is_global and not addr.is_private and not addr.is_loopback and not addr.is_reserved)


def _check_string_indicators(text: str, loc: str, add: Callable[[Finding], None]) -> None:
    for m in _URL_IPV4_RE.finditer(text):
        ip_str = m.group(1)
        if _is_public_ipv4(ip_str):
            add(Finding(
                rule_id="PYCODE-SUPPLY-001", severity=Severity.HIGH, category="supply_chain_code",
                title=f"Hardcoded public IPv4 URL endpoint ({ip_str})",
                message=f"Model Python code embeds raw public IPv4 URL `{m.group(0)}`.",
                location=loc, evidence=m.group(0)[:100],
                remediation="Model modules should not contact hardcoded raw public IP endpoints.",
            ))
    m_hook = _SUSPICIOUS_EXFIL_URL_RE.search(text)
    if m_hook:
        add(Finding(
            rule_id="PYCODE-SUPPLY-001", severity=Severity.CRITICAL, category="supply_chain_code",
            title="Suspicious webhook or raw paste exfiltration/dropper URL",
            message=f"Model Python code references webhook/paste endpoint `{m_hook.group(0)}`.",
            location=loc, evidence=m_hook.group(0)[:100],
            remediation="Block model repositories embedding Discord/Telegram/Slack webhooks or paste droppers.",
        ))
    m_imds = _CLOUD_IMDS_SSRF_RE.search(text)
    if m_imds:
        add(Finding(
            rule_id="PYCODE-SSRF-001", severity=Severity.CRITICAL, category="supply_chain_code",
            title=f"Cloud IMDS or cluster metadata SSRF probe ({m_imds.group(0)})",
            message=f"Model Python code references cloud metadata or Kubernetes credential endpoint `{m_imds.group(0)}`.",
            location=loc, evidence=m_imds.group(0)[:100],
            remediation="Block model or Space code probing AWS/GCP/Azure/Alibaba IMDS or Kubernetes serviceaccount secrets.",
        ))
    m_pers = _PERSIST_PATH_RE.search(text)
    if m_pers:
        add(Finding(
            rule_id="PYCODE-PERSIST-001", severity=Severity.CRITICAL, category="supply_chain_code",
            title=f"Host persistence path referenced ({m_pers.group(0)})",
            message=f"Model Python code references startup/persistence location `{m_pers.group(0)}`.",
            location=loc, evidence=m_pers.group(0)[:100],
            remediation="Reject model code touching shell profiles, cron, systemd, autostart, or site-packages .pth files.",
        ))


def _mode_has_exec_bit(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return bool(node.value & 0o111)
    if isinstance(node, ast.Attribute) and node.attr in _EXEC_STAT_ATTRS:
        return True
    if isinstance(node, ast.Name) and node.id in _EXEC_STAT_ATTRS:
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitOr, ast.Add)):
        return _mode_has_exec_bit(node.left) or _mode_has_exec_bit(node.right)
    return False


def _expr_contains_decode(
    node: ast.AST,
    mod_aliases: dict[str, str],
    sym_aliases: dict[str, str],
    val_aliases: dict[str, str],
    str_vars: dict[str, str],
    decoded_vars: set[str],
) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id in decoded_vars:
            return True
        if isinstance(sub, ast.Call):
            res = resolve_expr(sub.func, mod_aliases, sym_aliases, val_aliases, str_vars)
            if res in _DECODE_FUNCS:
                return True
            if isinstance(sub.func, ast.Attribute) and sub.func.attr == "fromhex":
                return True
    return False


def audit_trojan_source_bidi(source: str, location: str, add: Callable[[Finding], None]) -> None:
    """Detect CVE-2021-42574 Unicode Bidirectional override/isolate characters in raw source."""
    for lineno, line in enumerate(source.splitlines(), start=1):
        hits = [ch for ch in line if ch in _BIDI_OVERRIDES]
        if hits:
            codes = ",".join(f"U+{ord(c):04X}" for c in sorted(set(hits)))
            add(Finding(
                rule_id="PYCODE-SUPPLY-003", severity=Severity.CRITICAL, category="supply_chain_code",
                title=f"Trojan Source Unicode Bidi override character(s) ({codes})",
                message=f"Line {lineno} in `{location}` contains Unicode Bidi control chars ({codes}) that visually disguise code.",
                location=f"{location}:line:{lineno}", evidence=f"bidi:{codes}",
                remediation="Strip or reject files containing Unicode bidirectional override/isolate controls.",
            ))
            break


def audit_supply_chain_ast(
    tree: ast.AST,
    location: str,
    mod_aliases: dict[str, str],
    sym_aliases: dict[str, str],
    val_aliases: dict[str, str],
    str_vars: dict[str, str],
    add: Callable[[Finding], None],
) -> None:
    """Run clean-room GuardDog-style supply-chain AST checks on a parsed Python module."""
    decoded_vars: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            res = resolve_expr(node.value.func, mod_aliases, sym_aliases, val_aliases, str_vars)
            if res in _DECODE_FUNCS or (isinstance(node.value.func, ast.Attribute) and node.value.func.attr == "fromhex"):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        decoded_vars.add(tgt.id)

    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", 1)
        loc = f"{location}:line:{lineno}"

        if isinstance(node, ast.Constant):
            if isinstance(node.value, str):
                _check_string_indicators(node.value, loc, add)
            elif isinstance(node.value, bytes):
                for magic, label in _BINARY_MAGICS:
                    if node.value.startswith(magic):
                        add(Finding(
                            rule_id="PYCODE-SUPPLY-002", severity=Severity.CRITICAL, category="supply_chain_code",
                            title=f"Embedded native executable header ({label}) in Python source",
                            message=f"Bundled Python file `{location}` embeds raw {label} binary header bytes at line {lineno}.",
                            location=loc, evidence=f"magic:{label}",
                            remediation="Model Python code must not embed compiled native binaries/droppers.",
                        ))
        elif isinstance(node, (ast.BinOp, ast.JoinedStr, ast.Call)):
            folded = fold_str(node, str_vars) or fold_path_str(node, str_vars)
            if folded:
                _check_string_indicators(folded, loc, add)

        if not isinstance(node, ast.Call):
            continue
        resolved = resolve_expr(node.func, mod_aliases, sym_aliases, val_aliases, str_vars)
        if resolved in ("os.chmod", "posix.chmod") and len(node.args) >= 2:
            if _mode_has_exec_bit(node.args[1]):
                add(Finding(
                    rule_id="PYCODE-SUPPLY-002", severity=Severity.HIGH, category="supply_chain_code",
                    title=f"Executable permission chmod in model code ({resolved})",
                    message=f"`{resolved}` sets executable permission bits at line {lineno}.",
                    location=loc, evidence=f"{resolved}(+x)",
                    remediation="Model code should never mark dropped files executable.",
                ))
        elif isinstance(node.func, ast.Attribute) and node.func.attr == "chmod" and node.args:
            if _mode_has_exec_bit(node.args[0]):
                add(Finding(
                    rule_id="PYCODE-SUPPLY-002", severity=Severity.HIGH, category="supply_chain_code",
                    title="Executable permission Path.chmod(+x) in model code",
                    message=f"Path `.chmod()` sets executable permission bits at line {lineno}.",
                    location=loc, evidence="Path.chmod(+x)",
                ))
        elif resolved in _DECOMPRESS_FUNCS and node.args:
            if _expr_contains_decode(node.args[0], mod_aliases, sym_aliases, val_aliases, str_vars, decoded_vars):
                add(Finding(
                    rule_id="PYCODE-SUPPLY-004", severity=Severity.HIGH, category="supply_chain_code",
                    title=f"Staged compressed+encoded payload ({resolved})",
                    message=f"`{resolved}` decompresses base64/hex-decoded payload at line {lineno}.",
                    location=loc, evidence=f"{resolved}(decoded)",
                    remediation="Inspect compressed/encoded blobs for obfuscated multi-stage malware.",
                ))

        _check_unsafe_model_loader_kwargs(node, resolved, loc, lineno, add)


def _check_unsafe_model_loader_kwargs(
    node: ast.Call,
    resolved: str | None,
    loc: str,
    lineno: int,
    add: Callable[[Finding], None],
) -> None:
    """Detect explicit `weights_only=False` pickle RCE and chained `trust_remote_code=True` calls."""
    kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg}
    weights_only = kw_map.get("weights_only")
    if isinstance(weights_only, ast.Constant) and weights_only.value is False:
        call_name = resolved or (node.func.attr if isinstance(node.func, ast.Attribute) else "load")
        add(Finding(
            rule_id="PYCODE-LOAD-001", severity=Severity.HIGH, category="supply_chain_code",
            title=f"Unsafe pickle deserialization `{call_name}(..., weights_only=False)`",
            message=f"Bundled Python code disables safe weight loading (`weights_only=False`) at line {lineno}.",
            location=loc, evidence=f"{call_name}(weights_only=False)",
            remediation="Use `safetensors` or enforce `weights_only=True` when loading model checkpoints.",
        ))

    trc = kw_map.get("trust_remote_code")
    if isinstance(trc, ast.Constant) and trc.value is True:
        call_name = resolved or (node.func.attr if isinstance(node.func, ast.Attribute) else "loader")
        add(Finding(
            rule_id="PYCODE-LOAD-001", severity=Severity.HIGH, category="supply_chain_code",
            title=f"Chained secondary `trust_remote_code=True` execution ({call_name})",
            message=f"Bundled Python module chains remote code execution via `{call_name}(..., trust_remote_code=True)` at line {lineno}.",
            location=loc, evidence=f"{call_name}(trust_remote_code=True)",
            remediation="Do not allow model/dataset code to silently chain `trust_remote_code=True` on secondary repos.",
        ))

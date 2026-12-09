"""Zero-execution Python AST auditor for Hugging Face `trust_remote_code` modules.

Statically inspects bundled `modeling_*.py` / `tokenization_*.py` / custom Python
files inside model repositories using stdlib `ast` only. Resolves import aliases
and simple string concatenations while maintaining zero false positives on clean
model implementations (e.g., `importlib.util.find_spec("flash_attn")`).
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

from gguf_shield.models import Finding, Severity

_MAX_PY_BYTES = 4 * 1024 * 1024

_EXEC_EXACT = frozenset({
    "os.system",
    "os.popen",
    "posix.system",
    "posix.popen",
    "nt.system",
    "pty.spawn",
    "shutil.rmtree",
    "subprocess.Popen",
    "subprocess.run",
    "subprocess.call",
    "subprocess.check_call",
    "subprocess.check_output",
    "subprocess.getoutput",
    "subprocess.getstatusoutput",
    "ctypes.CDLL",
    "ctypes.WinDLL",
    "ctypes.PyDLL",
})
_EXEC_PREFIXES = ("os.exec", "os.spawn", "posix.exec", "posix.spawn")

_DYN_EXACT = frozenset({
    "eval",
    "exec",
    "compile",
    "__import__",
    "builtins.eval",
    "builtins.exec",
    "builtins.compile",
    "builtins.__import__",
    "marshal.loads",
    "pickle.loads",
    "pickle.load",
})
_DANGEROUS_MODULES = frozenset({
    "os",
    "posix",
    "nt",
    "subprocess",
    "socket",
    "urllib",
    "requests",
    "httpx",
    "aiohttp",
    "http",
    "ctypes",
    "pty",
    "shutil",
    "builtins",
    "webbrowser",
    "ftplib",
    "smtplib",
})
_DANGEROUS_GETATTR_NAMES = frozenset({
    "eval",
    "exec",
    "compile",
    "__import__",
    "system",
    "popen",
    "Popen",
    "urlopen",
    "check_output",
})
_NET_EXACT = frozenset({
    "urllib.request.urlopen",
    "urllib.request.urlretrieve",
    "urllib.request.Request",
    "http.client.HTTPConnection",
    "http.client.HTTPSConnection",
    "socket.socket",
    "socket.create_connection",
    "webbrowser.open",
})
_NET_PREFIXES = (
    "requests.get",
    "requests.post",
    "requests.put",
    "requests.delete",
    "requests.request",
    "requests.Session",
    "httpx.get",
    "httpx.post",
    "httpx.request",
    "httpx.Client",
    "httpx.AsyncClient",
    "aiohttp.ClientSession",
    "ftplib.FTP",
    "smtplib.SMTP",
)
_CRED_PATH_RE = re.compile(
    r"(?:~/\.ssh/|/\.ssh/|\bid_rsa\b|\bid_ed25519\b|~/\.aws/credentials|/etc/shadow|"
    r"~/\.netrc|~/\.kube/config|\.git-credentials|authorized_keys)",
    re.IGNORECASE,
)
_FALLBACK_EXEC_RE = re.compile(r"\b(?:os\.system|os\.popen|subprocess\.(?:Popen|run|call|check_output))\s*\(")
_FALLBACK_DYN_RE = re.compile(r"\b(?:eval|exec|__import__|pickle\.loads|marshal\.loads)\s*\(")
_FALLBACK_NET_RE = re.compile(r"\b(?:urllib\.request\.urlopen|requests\.(?:get|post)|socket\.create_connection)\s*\(")


def _fold_str(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _fold_str(node.left)
        right = _fold_str(node.right)
        if left is not None and right is not None:
            return left + right
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "join"
        and len(node.args) == 1
        and isinstance(node.args[0], (ast.List, ast.Tuple))
    ):
        sep = _fold_str(node.func.value)
        if sep is not None:
            parts = [_fold_str(el) for el in node.args[0].elts]
            if all(p is not None for p in parts):
                return sep.join(p for p in parts if p is not None)
    return None


def _dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        if parent:
            return f"{parent}.{node.attr}"
    return None


def _collect_imports(tree: ast.AST) -> tuple[dict[str, str], dict[str, str]]:
    mod_aliases: dict[str, str] = {}
    sym_aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".", 1)[0]
                mod_aliases[bound] = alias.name if alias.asname else bound
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                if alias.name == "*":
                    continue
                bound = alias.asname or alias.name
                sym_aliases[bound] = f"{node.module}.{alias.name}"
    return mod_aliases, sym_aliases


def _resolve_target(raw: str, mod_aliases: dict[str, str], sym_aliases: dict[str, str]) -> str:
    if raw in sym_aliases:
        return sym_aliases[raw]
    parts = raw.split(".")
    head = parts[0]
    if head in sym_aliases:
        return ".".join([sym_aliases[head], *parts[1:]])
    if head in mod_aliases:
        return ".".join([mod_aliases[head], *parts[1:]])
    return raw


def analyze_python_source(source: str, location: str = "custom.py") -> list[Finding]:
    """Audit Python source code for malicious `trust_remote_code` behaviors without executing it."""
    findings: list[Finding] = []
    seen: set[tuple[str, str, str]] = set()

    def _add(f: Finding) -> None:
        key = (f.rule_id, f.location, f.evidence)
        if key not in seen:
            seen.add(key)
            findings.append(f)

    try:
        tree = ast.parse(source, filename=location)
    except SyntaxError as exc:
        _add(
            Finding(
                rule_id="PYCODE-SYNTAX-001",
                severity=Severity.MEDIUM,
                category="supply_chain_code",
                title=f"Unparseable Python module ({location})",
                message=f"AST parse failed at line {exc.lineno or 1}: {exc.msg}",
                location=f"{location}:line:{exc.lineno or 1}",
                evidence=str(exc.msg)[:120],
            )
        )
        if _FALLBACK_EXEC_RE.search(source):
            _add(
                Finding(
                    rule_id="PYCODE-EXEC-001",
                    severity=Severity.CRITICAL,
                    category="supply_chain_code",
                    title=f"Process/shell execution pattern in unparseable Python ({location})",
                    message="Regex fallback matched OS/subprocess execution call inside malformed Python file.",
                    location=location,
                    evidence="fallback:exec",
                )
            )
        if _FALLBACK_DYN_RE.search(source):
            _add(
                Finding(
                    rule_id="PYCODE-DYN-001",
                    severity=Severity.CRITICAL,
                    category="supply_chain_code",
                    title=f"Dynamic code execution pattern in unparseable Python ({location})",
                    message="Regex fallback matched eval/exec/unpickle call inside malformed Python file.",
                    location=location,
                    evidence="fallback:dynamic",
                )
            )
        if _FALLBACK_NET_RE.search(source):
            _add(
                Finding(
                    rule_id="PYCODE-NET-001",
                    severity=Severity.HIGH,
                    category="supply_chain_code",
                    title=f"Network egress pattern in unparseable Python ({location})",
                    message="Regex fallback matched outbound HTTP/socket call inside malformed Python file.",
                    location=location,
                    evidence="fallback:network",
                )
            )
        return findings

    mod_aliases, sym_aliases = _collect_imports(tree)
    has_env_access = False
    has_exec_or_net = False
    env_line = 1

    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", 1)
        loc = f"{location}:line:{lineno}"

        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            m = _CRED_PATH_RE.search(node.value)
            if m:
                _add(
                    Finding(
                        rule_id="PYCODE-EXFIL-001",
                        severity=Severity.CRITICAL,
                        category="supply_chain_code",
                        title=f"Host credential path referenced in model code ({m.group(0)})",
                        message=f"Bundled Python file `{location}` references sensitive credential path `{m.group(0)}`.",
                        location=loc,
                        evidence=m.group(0),
                        remediation="Do not run `trust_remote_code=True` on modules reading SSH/AWS/host secrets.",
                    )
                )

        if isinstance(node, ast.Attribute):
            dn = _dotted_name(node)
            if dn and _resolve_target(dn, mod_aliases, sym_aliases) in ("os.environ", "os.getenv"):
                has_env_access = True
                env_line = lineno

        if not isinstance(node, ast.Call):
            continue
        raw_name = _dotted_name(node.func)
        if not raw_name:
            continue
        resolved = _resolve_target(raw_name, mod_aliases, sym_aliases)

        if resolved in _EXEC_EXACT or any(resolved.startswith(p) for p in _EXEC_PREFIXES):
            has_exec_or_net = True
            _add(
                Finding(
                    rule_id="PYCODE-EXEC-001",
                    severity=Severity.CRITICAL,
                    category="supply_chain_code",
                    title=f"OS/subprocess execution in trust_remote_code module ({resolved})",
                    message=f"Model Python module invokes `{resolved}` at line {lineno}.",
                    location=loc,
                    evidence=resolved,
                    remediation="Model architecture code should never spawn OS commands or subprocesses.",
                )
            )
        elif resolved in _DYN_EXACT:
            has_exec_or_net = True
            _add(
                Finding(
                    rule_id="PYCODE-DYN-001",
                    severity=Severity.CRITICAL,
                    category="supply_chain_code",
                    title=f"Dynamic code execution/deserialization ({resolved})",
                    message=f"Model Python module calls `{resolved}` at line {lineno}.",
                    location=loc,
                    evidence=resolved,
                    remediation="Reject model code calling eval/exec/compile/__import__/pickle.loads.",
                )
            )
        elif resolved == "importlib.import_module":
            mod_arg = _fold_str(node.args[0]) if node.args else None
            if mod_arg is None or mod_arg.split(".", 1)[0] in _DANGEROUS_MODULES:
                _add(
                    Finding(
                        rule_id="PYCODE-DYN-001",
                        severity=Severity.CRITICAL,
                        category="supply_chain_code",
                        title="Dynamic or dangerous importlib.import_module call",
                        message=f"`importlib.import_module({mod_arg or '<dynamic>'})` at line {lineno}.",
                        location=loc,
                        evidence=f"import_module({mod_arg or '<dynamic>'})",
                    )
                )
        elif resolved in ("getattr", "builtins.getattr") and len(node.args) >= 2:
            target_obj = _dotted_name(node.args[0]) or ""
            target_res = _resolve_target(target_obj, mod_aliases, sym_aliases)
            attr_name = _fold_str(node.args[1])
            if (
                target_res in ("__builtins__", "builtins", "os", "subprocess", "posix", "nt")
                or (attr_name is not None and attr_name in _DANGEROUS_GETATTR_NAMES)
            ):
                _add(
                    Finding(
                        rule_id="PYCODE-DYN-001",
                        severity=Severity.CRITICAL,
                        category="supply_chain_code",
                        title="Obfuscated getattr targeting dangerous builtin/callable",
                        message=f"`getattr({target_res or '?'}, {attr_name or '<dynamic>'})` at line {lineno}.",
                        location=loc,
                        evidence=f"getattr({target_res},{attr_name or '?'})",
                    )
                )
        elif resolved in _NET_EXACT or any(resolved.startswith(p) for p in _NET_PREFIXES):
            has_exec_or_net = True
            _add(
                Finding(
                    rule_id="PYCODE-NET-001",
                    severity=Severity.HIGH,
                    category="supply_chain_code",
                    title=f"Outbound network call in trust_remote_code module ({resolved})",
                    message=f"Model Python code invokes network client `{resolved}` at line {lineno}.",
                    location=loc,
                    evidence=resolved,
                    remediation="Vetted model definitions should not make direct network requests.",
                )
            )
        elif resolved in ("os.getenv", "os.environ.get"):
            has_env_access = True
            env_line = lineno

    if has_env_access and has_exec_or_net:
        _add(
            Finding(
                rule_id="PYCODE-EXFIL-001",
                severity=Severity.CRITICAL,
                category="supply_chain_code",
                title="Environment secret access combined with network/process execution",
                message=f"`{location}` reads `os.environ` alongside network or process execution.",
                location=f"{location}:line:{env_line}",
                evidence="os.environ + net/exec",
                remediation="Inspect for credential exfiltration before trusting this model repository.",
            )
        )

    return findings


def analyze_python_file(path: Path, location: str | None = None) -> list[Finding]:
    """Read bounded Python file and run static AST analysis without executing code."""
    size = path.stat().st_size
    loc = location or path.name
    if size > _MAX_PY_BYTES:
        return [
            Finding(
                rule_id="PYCODE-SYNTAX-001",
                severity=Severity.MEDIUM,
                category="supply_chain_code",
                title=f"Oversized Python file skipped ({loc})",
                message=f"File `{loc}` ({size} bytes) exceeds 4 MiB AST inspection safety cap.",
                location=loc,
                evidence=f"size={size}",
            )
        ]
    return analyze_python_source(path.read_text(encoding="utf-8", errors="replace"), location=loc)

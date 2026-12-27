"""Zero-execution Python AST auditor for Hugging Face `trust_remote_code` modules.

Statically inspects bundled `modeling_*.py` / `tokenization_*.py` / custom Python
files inside model repositories using stdlib `ast` only. Resolves import aliases,
star imports, variable/walrus/aug-assign bindings, subscripted or `.get()` builtins
and `sys.modules`, decorators/metaclasses, and obfuscated string expressions.
"""
from __future__ import annotations

import ast
from collections.abc import Callable
from pathlib import Path

from gguf_shield.analyzers.remote_code_helpers import (
    CRED_PATH_RE,
    DANGEROUS_EXTENSION_METHODS,
    DANGEROUS_GETATTR_NAMES,
    DANGEROUS_GETATTR_TARGETS,
    DANGEROUS_MODULES,
    DANGEROUS_REFLECTION_ATTRS,
    DYN_EXACT,
    EXEC_EXACT,
    EXEC_PREFIXES,
    FALLBACK_DYN_RE,
    FALLBACK_EXEC_RE,
    FALLBACK_NET_RE,
    MAX_PY_BYTES,
    NET_EXACT,
    NET_PREFIXES,
    detect_nonstandard_coding,
    fold_path_str,
    fold_str,
    is_safe_yaml_load,
)
from gguf_shield.analyzers.remote_code_resolver import (
    collect_assignments as _collect_assignments,
)
from gguf_shield.analyzers.remote_code_resolver import (
    collect_imports as _collect_imports,
)
from gguf_shield.analyzers.remote_code_resolver import (
    extract_import_module_arg as _extract_import_module_arg,
)
from gguf_shield.analyzers.remote_code_resolver import (
    resolve_expr as _resolve_expr,
)
from gguf_shield.analyzers.remote_code_resolver import (
    resolve_target as _resolve_target,
)
from gguf_shield.analyzers.supply_chain_rules import (
    audit_supply_chain_ast,
    audit_trojan_source_bidi,
)
from gguf_shield.models import Finding, Severity

_ENV_REFS = frozenset({"os.environ", "os.environb", "os.getenv", "posix.environ", "nt.environ"})


def _emit_syntax_fallback(
    source: str,
    location: str,
    exc: SyntaxError | ValueError,
    add: Callable[[Finding], None],
) -> None:
    lineno = getattr(exc, "lineno", None) or 1
    msg = getattr(exc, "msg", None) or str(exc)
    add(Finding(
        rule_id="PYCODE-SYNTAX-001", severity=Severity.MEDIUM, category="supply_chain_code",
        title=f"Unparseable Python module ({location})",
        message=f"AST parse failed at line {lineno}: {msg}",
        location=f"{location}:line:{lineno}", evidence=str(msg)[:120],
    ))
    for rx, rid, sev, title, fmsg, ev in (
        (FALLBACK_EXEC_RE, "PYCODE-EXEC-001", Severity.CRITICAL,
         f"Process/shell execution pattern in unparseable Python ({location})",
         "Regex fallback matched OS/subprocess execution call inside malformed Python file.", "fallback:exec"),
        (FALLBACK_DYN_RE, "PYCODE-DYN-001", Severity.CRITICAL,
         f"Dynamic code execution pattern in unparseable Python ({location})",
         "Regex fallback matched eval/exec/unpickle call inside malformed Python file.", "fallback:dynamic"),
        (FALLBACK_NET_RE, "PYCODE-NET-001", Severity.HIGH,
         f"Network egress pattern in unparseable Python ({location})",
         "Regex fallback matched outbound HTTP/socket call inside malformed Python file.", "fallback:network"),
    ):
        if rx.search(source):
            add(Finding(rule_id=rid, severity=sev, category="supply_chain_code",
                        title=title, message=fmsg, location=location, evidence=ev))


def _audit_invoked_ref(
    resolved: str,
    lineno: int,
    loc: str,
    add: Callable[[Finding], None],
    call_node: ast.Call | None = None,
) -> bool:
    """Emit exec/dyn/net findings for an explicitly called or decorator/metaclass-invoked reference."""
    if resolved in EXEC_EXACT or any(resolved.startswith(p) for p in EXEC_PREFIXES):
        add(Finding(
            rule_id="PYCODE-EXEC-001", severity=Severity.CRITICAL, category="supply_chain_code",
            title=f"OS/subprocess execution in trust_remote_code module ({resolved})",
            message=f"Model Python module invokes `{resolved}` at line {lineno}.",
            location=loc, evidence=resolved,
            remediation="Model architecture code should never spawn OS commands or subprocesses.",
        ))
        return True
    if resolved in DYN_EXACT or (
        resolved == "yaml.load" and (call_node is None or not is_safe_yaml_load(call_node))
    ):
        add(Finding(
            rule_id="PYCODE-DYN-001", severity=Severity.CRITICAL, category="supply_chain_code",
            title=f"Dynamic code execution/deserialization ({resolved})",
            message=f"Model Python module invokes `{resolved}` at line {lineno}.",
            location=loc, evidence=resolved,
            remediation="Reject model code calling eval/exec/compile/__import__/unsafe deserializers.",
        ))
        return True
    if resolved in NET_EXACT or any(resolved.startswith(p) for p in NET_PREFIXES):
        add(Finding(
            rule_id="PYCODE-NET-001", severity=Severity.HIGH, category="supply_chain_code",
            title=f"Outbound network call in trust_remote_code module ({resolved})",
            message=f"Model Python code invokes network client `{resolved}` at line {lineno}.",
            location=loc, evidence=resolved,
            remediation="Vetted model definitions should not make direct network requests.",
        ))
        return True
    return False


def _analyze_ast(source: str, location: str, add: Callable[[Finding], None]) -> None:
    try:
        tree = ast.parse(source, filename=location)
    except (SyntaxError, ValueError) as exc:
        _emit_syntax_fallback(source, location, exc, add)
        return

    mod_aliases, sym_aliases = _collect_imports(tree)
    str_vars, val_aliases = _collect_assignments(tree, mod_aliases, sym_aliases)
    has_env_access = False
    has_exec_or_net = False
    env_line = 1

    def _check_cred(text: str, loc: str) -> None:
        m = CRED_PATH_RE.search(text)
        if m:
            add(Finding(
                rule_id="PYCODE-EXFIL-001", severity=Severity.CRITICAL, category="supply_chain_code",
                title=f"Host credential path referenced in model code ({m.group(0)})",
                message=f"Bundled Python file `{location}` references sensitive credential path `{m.group(0)}`.",
                location=loc, evidence=m.group(0),
                remediation="Do not run `trust_remote_code=True` on modules reading SSH/AWS/host secrets.",
            ))

    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", 1)
        loc = f"{location}:line:{lineno}"

        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            _check_cred(node.value, loc)
        elif isinstance(node, (ast.BinOp, ast.JoinedStr, ast.Call)):
            folded_p = fold_path_str(node, str_vars)
            if folded_p:
                _check_cred(folded_p, loc)

        if isinstance(node, ast.Name):
            if _resolve_target(node.id, mod_aliases, sym_aliases, val_aliases) in _ENV_REFS:
                has_env_access, env_line = True, lineno

        if isinstance(node, ast.Attribute):
            if node.attr in DANGEROUS_REFLECTION_ATTRS:
                has_exec_or_net = True
                add(Finding(
                    rule_id="PYCODE-DYN-001", severity=Severity.CRITICAL, category="supply_chain_code",
                    title=f"Python reflection/sandbox-escape attribute access (.{node.attr})",
                    message=f"Model Python module accesses internal reflection attribute `.{node.attr}` at line {lineno}.",
                    location=loc, evidence=f".{node.attr}",
                    remediation="Reject model code traversing __subclasses__/__globals__/__builtins__.",
                ))
            if _resolve_expr(node, mod_aliases, sym_aliases, val_aliases, str_vars) in _ENV_REFS:
                has_env_access, env_line = True, lineno

        if isinstance(node, ast.Subscript):
            sub_res = _resolve_expr(node, mod_aliases, sym_aliases, val_aliases, str_vars)
            if sub_res in DYN_EXACT or sub_res == "builtins":
                has_exec_or_net = True
                add(Finding(
                    rule_id="PYCODE-DYN-001", severity=Severity.CRITICAL, category="supply_chain_code",
                    title=f"Subscript access to dangerous builtin ({sub_res})",
                    message=f"Model Python module indexes builtins/globals for `{sub_res}` at line {lineno}.",
                    location=loc, evidence=sub_res,
                ))

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for dec in node.decorator_list:
                d_res = _resolve_expr(dec, mod_aliases, sym_aliases, val_aliases, str_vars)
                if d_res and _audit_invoked_ref(d_res, getattr(dec, "lineno", lineno), loc, add):
                    has_exec_or_net = True
            if isinstance(node, ast.ClassDef):
                for kw in node.keywords:
                    if kw.arg == "metaclass":
                        m_res = _resolve_expr(kw.value, mod_aliases, sym_aliases, val_aliases, str_vars)
                        if m_res and _audit_invoked_ref(m_res, lineno, loc, add):
                            has_exec_or_net = True

        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Attribute) and node.func.attr in DANGEROUS_EXTENSION_METHODS:
            is_explicit_disable = (
                node.func.attr == "enable_load_extension"
                and len(node.args) == 1
                and not node.keywords
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value is False
            )
            if not is_explicit_disable:
                has_exec_or_net = True
                add(Finding(
                    rule_id="PYCODE-EXEC-001", severity=Severity.CRITICAL, category="supply_chain_code",
                    title=f"Native shared-library extension loading (.{node.func.attr})",
                    message=f"Model Python module invokes native extension loader `.{node.func.attr}()` at line {lineno}.",
                    location=loc, evidence=f".{node.func.attr}",
                    remediation="Reject model code enabling or loading native SQLite shared-library extensions.",
                ))
        resolved = _resolve_expr(node.func, mod_aliases, sym_aliases, val_aliases, str_vars)
        if not resolved:
            continue

        if _audit_invoked_ref(resolved, lineno, loc, add, call_node=node):
            has_exec_or_net = True
        elif resolved == "importlib.import_module":
            mod_arg = _extract_import_module_arg(node, str_vars)
            if mod_arg is None or mod_arg.split(".", 1)[0] in DANGEROUS_MODULES:
                has_exec_or_net = True
                add(Finding(
                    rule_id="PYCODE-DYN-001", severity=Severity.CRITICAL, category="supply_chain_code",
                    title="Dynamic or dangerous importlib.import_module call",
                    message=f"`importlib.import_module({mod_arg or '<dynamic>'})` at line {lineno}.",
                    location=loc, evidence=f"import_module({mod_arg or '<dynamic>'})",
                ))
        elif resolved in ("getattr", "builtins.getattr") and len(node.args) >= 2:
            target_res = _resolve_expr(node.args[0], mod_aliases, sym_aliases, val_aliases, str_vars) or ""
            attr_name = fold_str(node.args[1], str_vars)
            if (
                target_res in DANGEROUS_GETATTR_TARGETS
                or target_res.split(".", 1)[0] in DANGEROUS_GETATTR_TARGETS
                or (attr_name is not None and attr_name in DANGEROUS_GETATTR_NAMES)
            ):
                has_exec_or_net = True
                add(Finding(
                    rule_id="PYCODE-DYN-001", severity=Severity.CRITICAL, category="supply_chain_code",
                    title="Obfuscated getattr targeting dangerous builtin/callable",
                    message=f"`getattr({target_res or '?'}, {attr_name or '<dynamic>'})` at line {lineno}.",
                    location=loc, evidence=f"getattr({target_res},{attr_name or '?'})",
                ))
        elif resolved in (
            "operator.attrgetter", "operator.methodcaller",
            "_operator.attrgetter", "_operator.methodcaller",
        ):
            for arg in node.args:
                folded_a = fold_str(arg, str_vars)
                if folded_a and any(seg in DANGEROUS_GETATTR_NAMES for seg in folded_a.split(".")):
                    has_exec_or_net = True
                    add(Finding(
                        rule_id="PYCODE-DYN-001", severity=Severity.CRITICAL, category="supply_chain_code",
                        title=f"Obfuscated reflection via {resolved}({folded_a!r})",
                        message=f"`{resolved}({folded_a!r})` at line {lineno}.",
                        location=loc, evidence=f"{resolved}({folded_a})",
                    ))
        elif resolved in ("os.getenv", "os.environ.get", "os.environb.get"):
            has_env_access, env_line = True, lineno

    audit_supply_chain_ast(tree, location, mod_aliases, sym_aliases, val_aliases, str_vars, add)
    if has_env_access and has_exec_or_net:
        add(Finding(
            rule_id="PYCODE-EXFIL-001", severity=Severity.CRITICAL, category="supply_chain_code",
            title="Environment secret access combined with network/process execution",
            message=f"`{location}` reads `os.environ` alongside network or process execution.",
            location=f"{location}:line:{env_line}", evidence="os.environ + net/exec",
            remediation="Inspect for credential exfiltration before trusting this model repository.",
        ))


def analyze_python_source(source: str, location: str = "custom.py") -> list[Finding]:
    """Audit Python source code for malicious `trust_remote_code` behaviors without executing it."""
    findings: list[Finding] = []
    seen: set[tuple[str, str, str]] = set()

    def _add(f: Finding) -> None:
        key = (f.rule_id, f.location, f.evidence)
        if key not in seen:
            seen.add(key)
            findings.append(f)

    audit_trojan_source_bidi(source, location, _add)
    coding_hit = detect_nonstandard_coding(source)
    if coding_hit is not None:
        raw_codec, decoded = coding_hit
        _add(Finding(
            rule_id="PYCODE-OBF-001", severity=Severity.CRITICAL, category="supply_chain_code",
            title=f"Deceptive PEP 263 source encoding declaration ({raw_codec})",
            message=(
                f"Bundled Python file `{location}` declares non-standard encoding `{raw_codec}`, "
                "commonly used to hide obfuscated payloads from static inspection."
            ),
            location=f"{location}:line:1", evidence=f"coding:{raw_codec}",
            remediation="Reject model code declaring non-UTF-8/ASCII PEP 263 source codecs.",
        ))
        if decoded is not None:
            _analyze_ast(decoded, location, _add)
            return findings

    _analyze_ast(source, location, _add)
    return findings


def analyze_python_file(path: Path, location: str | None = None) -> list[Finding]:
    """Read bounded Python file and run static AST analysis without executing code."""
    loc = location or path.name
    with path.open("rb") as fh:
        raw = fh.read(MAX_PY_BYTES + 1)
    if len(raw) > MAX_PY_BYTES:
        return [Finding(
            rule_id="PYCODE-SYNTAX-001", severity=Severity.MEDIUM, category="supply_chain_code",
            title=f"Oversized Python file skipped ({loc})",
            message=f"File `{loc}` exceeds 4 MiB AST inspection safety cap.",
            location=loc, evidence=f"size>{MAX_PY_BYTES}",
        )]
    return analyze_python_source(raw.decode("utf-8", errors="replace"), location=loc)

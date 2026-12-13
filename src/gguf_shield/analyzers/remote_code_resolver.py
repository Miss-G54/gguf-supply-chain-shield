"""Import alias, assignment folding, and expression target resolver for `remote_code_ast`."""
from __future__ import annotations

import ast

from gguf_shield.analyzers.remote_code_helpers import (
    DANGEROUS_GETATTR_NAMES,
    STAR_EXPORTS,
    fold_str,
    is_dangerous_ref,
)


def collect_imports(tree: ast.AST) -> tuple[dict[str, str], dict[str, str]]:
    mod_aliases: dict[str, str] = {}
    sym_aliases: dict[str, str] = {}
    star_modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".", 1)[0]
                mod_aliases[bound] = alias.name if alias.asname else bound
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                if alias.name == "*":
                    star_modules.append(node.module)
                    continue
                sym_aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    for mod in star_modules:
        for sym in STAR_EXPORTS.get(mod, ()):
            sym_aliases.setdefault(sym, f"{mod}.{sym}")
    return mod_aliases, sym_aliases


def _norm_builtins(ref: str) -> str:
    if ref == "__builtins__":
        return "builtins"
    if ref.startswith("__builtins__."):
        return "builtins." + ref[len("__builtins__.") :]
    return ref


def resolve_target(
    raw: str,
    mod_aliases: dict[str, str],
    sym_aliases: dict[str, str],
    val_aliases: dict[str, str] | None = None,
) -> str:
    va = val_aliases or {}
    cur = _norm_builtins(raw)
    for _ in range(4):
        cur = _norm_builtins(cur)
        if cur in va and va[cur] != cur:
            cur = va[cur]
            continue
        if cur in sym_aliases and sym_aliases[cur] != cur:
            cur = sym_aliases[cur]
            continue
        parts = cur.split(".")
        head = parts[0]
        if head in va and va[head] != head:
            cur = ".".join([va[head], *parts[1:]])
        elif head in sym_aliases and sym_aliases[head] != head:
            cur = ".".join([sym_aliases[head], *parts[1:]])
        elif head in mod_aliases and mod_aliases[head] != head:
            cur = ".".join([mod_aliases[head], *parts[1:]])
        else:
            break
    return _norm_builtins(cur)


def extract_import_module_arg(node: ast.Call, str_vars: dict[str, str]) -> str | None:
    if node.args:
        return fold_str(node.args[0], str_vars)
    for kw in node.keywords:
        if kw.arg == "name":
            return fold_str(kw.value, str_vars)
    return None


def _resolve_mapping_lookup(base: str | None, key: str | None) -> str | None:
    if not base or not key:
        return None
    if base == "sys.modules":
        return key
    if base in ("builtins", "builtins.__dict__"):
        return f"builtins.{key}"
    if base == "globals()" and key == "__builtins__":
        return "builtins"
    return None


def resolve_expr(
    node: ast.AST,
    mod_aliases: dict[str, str],
    sym_aliases: dict[str, str],
    val_aliases: dict[str, str],
    str_vars: dict[str, str],
) -> str | None:
    if isinstance(node, ast.Name):
        return resolve_target(node.id, mod_aliases, sym_aliases, val_aliases)
    if isinstance(node, ast.NamedExpr):
        return resolve_expr(node.value, mod_aliases, sym_aliases, val_aliases, str_vars)
    if isinstance(node, ast.Attribute):
        parent = resolve_expr(node.value, mod_aliases, sym_aliases, val_aliases, str_vars)
        return resolve_target(f"{parent}.{node.attr}", mod_aliases, sym_aliases, val_aliases) if parent else None
    if isinstance(node, ast.Subscript):
        base = resolve_expr(node.value, mod_aliases, sym_aliases, val_aliases, str_vars)
        return _resolve_mapping_lookup(base, fold_str(node.slice, str_vars))
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("get", "pop", "setdefault") and node.args:
            recv = resolve_expr(node.func.value, mod_aliases, sym_aliases, val_aliases, str_vars)
            mapped = _resolve_mapping_lookup(recv, fold_str(node.args[0], str_vars))
            if mapped is not None:
                return mapped
        fn = resolve_expr(node.func, mod_aliases, sym_aliases, val_aliases, str_vars)
        if fn in ("globals", "builtins.globals", "locals", "builtins.locals") and not node.args:
            return "globals()"
        if fn in ("vars", "builtins.vars") and len(node.args) == 1:
            if resolve_expr(node.args[0], mod_aliases, sym_aliases, val_aliases, str_vars) == "builtins":
                return "builtins.__dict__"
        if fn in ("importlib.import_module", "__import__", "builtins.__import__"):
            return extract_import_module_arg(node, str_vars)
        if fn in ("getattr", "builtins.getattr") and len(node.args) >= 2:
            t = resolve_expr(node.args[0], mod_aliases, sym_aliases, val_aliases, str_vars)
            a = fold_str(node.args[1], str_vars)
            if t and a:
                return resolve_target(f"{t}.{a}", mod_aliases, sym_aliases, val_aliases)
    return None


def _unpack_assign(tgt: ast.AST, val: ast.AST, out: list[tuple[str, ast.AST]]) -> None:
    if isinstance(tgt, ast.Name):
        out.append((tgt.id, val))
    elif isinstance(tgt, (ast.Tuple, ast.List)) and isinstance(val, (ast.Tuple, ast.List)):
        if len(tgt.elts) == len(val.elts):
            for t_el, v_el in zip(tgt.elts, val.elts, strict=True):
                _unpack_assign(t_el, v_el, out)


def collect_assignments(
    tree: ast.AST,
    mod_aliases: dict[str, str],
    sym_aliases: dict[str, str],
) -> tuple[dict[str, str], dict[str, str]]:
    str_vars: dict[str, str] = {}
    val_aliases: dict[str, str] = {}
    assigns: list[tuple[str, ast.AST]] = []
    aug_adds: list[tuple[int, str, ast.AST]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and node.value is not None:
            for tgt in node.targets:
                _unpack_assign(tgt, node.value, assigns)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            assigns.append((node.target.id, node.value))
        elif isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
            assigns.append((node.target.id, node.value))
        elif (
            isinstance(node, ast.AugAssign)
            and isinstance(node.op, ast.Add)
            and isinstance(node.target, ast.Name)
        ):
            aug_adds.append((id(node), node.target.id, node.value))
    applied_augs: set[int] = set()
    for _ in range(3):
        changed = False
        for name, val_node in assigns:
            folded = fold_str(val_node, str_vars)
            if folded is not None and str_vars.get(name) != folded:
                if name not in str_vars or str_vars[name] not in DANGEROUS_GETATTR_NAMES:
                    str_vars[name] = folded
                    changed = True
            resolved = resolve_expr(val_node, mod_aliases, sym_aliases, val_aliases, str_vars)
            if resolved and resolved != name and val_aliases.get(name) != resolved:
                prev = val_aliases.get(name)
                if prev is None or not is_dangerous_ref(prev) or is_dangerous_ref(resolved):
                    val_aliases[name] = resolved
                    changed = True
        for nid, name, val_node in aug_adds:
            if nid in applied_augs or name not in str_vars:
                continue
            rhs = fold_str(val_node, str_vars)
            if rhs is not None and len(str_vars[name]) + len(rhs) <= 4096:
                str_vars[name] = str_vars[name] + rhs
                applied_augs.add(nid)
                changed = True
        if not changed:
            break
    return str_vars, val_aliases

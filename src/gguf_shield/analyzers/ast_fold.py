"""Pure-static, bounded constant folder for Jinja2 AST expressions (zero execution)."""
from __future__ import annotations

from typing import Any

from jinja2 import nodes

MAX_FOLD_DEPTH = 12
MAX_FOLD_STRING_LEN = 4096
MAX_FOLD_LIST_LEN = 128

_UNRESOLVED = object()


def _safe_percent_format(fmt: str, arg: Any) -> Any:
    """Safely evaluate bounded Python % formatting on literal scalars / flat scalar lists only."""
    if len(fmt) > 512:
        return _UNRESOLVED
    scalar_types = (str, int, float, bool)
    try:
        if isinstance(arg, list):
            if not all(isinstance(item, scalar_types) for item in arg):
                return _UNRESOLVED
            result = fmt % tuple(arg)
        elif isinstance(arg, scalar_types):
            result = fmt % arg
        else:
            return _UNRESOLVED
    except (TypeError, ValueError, KeyError, OverflowError):
        return _UNRESOLVED
    if isinstance(result, str) and len(result) <= MAX_FOLD_STRING_LEN:
        return result
    return _UNRESOLVED


def fold_expr(
    node: nodes.Node | None,
    bindings: dict[str, Any] | None = None,
    depth: int = 0,
) -> Any:
    """Statically fold a Jinja2 expression AST into a Python literal, or return None if dynamic.

    Never executes user code, never calls arbitrary object methods, and enforces
    strict depth and output-size bounds to prevent algorithmic DoS.
    """
    val = _fold_inner(node, bindings or {}, depth)
    return None if val is _UNRESOLVED else val


def _fold_inner(node: nodes.Node | None, bindings: dict[str, Any], depth: int) -> Any:
    if node is None or depth > MAX_FOLD_DEPTH:
        return _UNRESOLVED

    if isinstance(node, nodes.Const):
        val = node.value
        if isinstance(val, (str, int, float, bool)) or val is None:
            if isinstance(val, str) and len(val) > MAX_FOLD_STRING_LEN:
                return val[:MAX_FOLD_STRING_LEN]
            return val
        return _UNRESOLVED

    if isinstance(node, nodes.Name):
        if node.name in bindings:
            return bindings[node.name]
        return _UNRESOLVED

    if isinstance(node, nodes.Neg):
        inner = _fold_inner(node.node, bindings, depth + 1)
        if isinstance(inner, (int, float)) and not isinstance(inner, bool):
            return -inner
        return _UNRESOLVED

    if isinstance(node, (nodes.List, nodes.Tuple)):
        if len(node.items) > MAX_FOLD_LIST_LEN:
            return _UNRESOLVED
        folded = [_fold_inner(item, bindings, depth + 1) for item in node.items]
        if any(v is _UNRESOLVED for v in folded):
            return _UNRESOLVED
        return folded

    if isinstance(node, nodes.Concat):
        parts: list[str] = []
        total = 0
        for child in node.nodes:
            val = _fold_inner(child, bindings, depth + 1)
            if val is _UNRESOLVED:
                return _UNRESOLVED
            s = str(val)
            total += len(s)
            if total > MAX_FOLD_STRING_LEN:
                return _UNRESOLVED
            parts.append(s)
        return "".join(parts)

    if isinstance(node, nodes.Add):
        left = _fold_inner(node.left, bindings, depth + 1)
        right = _fold_inner(node.right, bindings, depth + 1)
        if isinstance(left, str) and isinstance(right, str):
            if len(left) + len(right) <= MAX_FOLD_STRING_LEN:
                return left + right
        if isinstance(left, int) and isinstance(right, int) and not isinstance(left, bool) and not isinstance(right, bool):
            return left + right
        return _UNRESOLVED

    if isinstance(node, nodes.Mod):
        left = _fold_inner(node.left, bindings, depth + 1)
        right = _fold_inner(node.right, bindings, depth + 1)
        if isinstance(left, str) and right is not _UNRESOLVED:
            return _safe_percent_format(left, right)
        return _UNRESOLVED

    if isinstance(node, nodes.Getitem):
        base = _fold_inner(node.node, bindings, depth + 1)
        if isinstance(base, str) and isinstance(node.arg, nodes.Slice):
            start = _fold_inner(node.arg.start, bindings, depth + 1) if node.arg.start else None
            stop = _fold_inner(node.arg.stop, bindings, depth + 1) if node.arg.stop else None
            step = _fold_inner(node.arg.step, bindings, depth + 1) if node.arg.step else None
            if _UNRESOLVED in (start, stop, step):
                return _UNRESOLVED
            if all(v is None or isinstance(v, int) for v in (start, stop, step)) and step != 0:
                return base[slice(start, stop, step)]
        return _UNRESOLVED

    if isinstance(node, nodes.Filter):
        target = _fold_inner(node.node, bindings, depth + 1)
        if target is _UNRESOLVED:
            return _UNRESOLVED
        fname = node.name.lower()
        fargs = [_fold_inner(a, bindings, depth + 1) for a in node.args]

        if fname == "reverse":
            if isinstance(target, str):
                return target[::-1]
            if isinstance(target, list):
                return list(reversed(target))
            return _UNRESOLVED

        if fname == "join":
            sep = ""
            if fargs:
                if not isinstance(fargs[0], str):
                    return _UNRESOLVED
                sep = fargs[0]
            if isinstance(target, list):
                joined = sep.join(str(x) for x in target)
                return joined if len(joined) <= MAX_FOLD_STRING_LEN else _UNRESOLVED
            if isinstance(target, str):
                joined = sep.join(target)
                return joined if len(joined) <= MAX_FOLD_STRING_LEN else _UNRESOLVED
            return _UNRESOLVED

        if fname == "format" and isinstance(target, str):
            if any(a is _UNRESOLVED for a in fargs):
                return _UNRESOLVED
            arg_val: Any = fargs[0] if len(fargs) == 1 else fargs
            return _safe_percent_format(target, arg_val)

        if fname == "lower" and isinstance(target, str):
            return target.lower()
        if fname == "upper" and isinstance(target, str):
            return target.upper()
        if fname == "trim" and isinstance(target, str):
            return target.strip()
        if fname == "string":
            s = str(target)
            return s if len(s) <= MAX_FOLD_STRING_LEN else _UNRESOLVED
        if fname == "replace" and isinstance(target, str) and len(fargs) >= 2:
            if isinstance(fargs[0], str) and isinstance(fargs[1], str):
                replaced = target.replace(fargs[0], fargs[1])
                return replaced if len(replaced) <= MAX_FOLD_STRING_LEN else _UNRESOLVED

    return _UNRESOLVED

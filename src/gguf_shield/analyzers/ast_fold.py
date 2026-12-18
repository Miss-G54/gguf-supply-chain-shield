"""Pure-static, bounded constant folder for Jinja2 AST expressions (zero execution)."""
from __future__ import annotations

import string
from typing import Any

from jinja2 import nodes

MAX_FOLD_DEPTH = 12
MAX_FOLD_STRING_LEN = 4096
MAX_FOLD_LIST_LEN = 128

_UNRESOLVED = object()


def _safe_percent_format(fmt: str, arg: Any) -> Any:
    """Safely evaluate bounded Python % formatting on literal scalars, lists, or flat scalar dicts."""
    if len(fmt) > 512:
        return _UNRESOLVED
    scalar_types = (str, int, float, bool)
    try:
        if isinstance(arg, list):
            if not all(isinstance(item, scalar_types) for item in arg):
                return _UNRESOLVED
            result = fmt % tuple(arg)
        elif isinstance(arg, dict):
            if "%(" not in fmt or not all(
                isinstance(k, str) and isinstance(v, scalar_types) for k, v in arg.items()
            ):
                return _UNRESOLVED
            result = fmt % arg
        elif isinstance(arg, scalar_types):
            result = fmt % arg
        else:
            return _UNRESOLVED
    except (TypeError, ValueError, KeyError, OverflowError):
        return _UNRESOLVED
    if isinstance(result, str) and len(result) <= MAX_FOLD_STRING_LEN:
        return result
    return _UNRESOLVED


def _safe_brace_format(
    fmt: str,
    args: list[Any],
    kwargs: dict[str, Any] | None = None,
) -> Any:
    """Safely fold positional/named `{}`/`{0}`/`{k}` str.format() on scalar args with zero traversal."""
    scalar_types = (str, int, float, bool)
    kw = kwargs or {}
    if (
        len(fmt) > 512
        or not all(isinstance(a, scalar_types) for a in args)
        or not all(isinstance(k, str) and isinstance(v, scalar_types) for k, v in kw.items())
    ):
        return _UNRESOLVED
    try:
        parsed = list(string.Formatter().parse(fmt))
    except ValueError:
        return _UNRESOLVED
    out: list[str] = []
    auto_idx = 0
    total = 0
    for lit, field, spec, conv in parsed:
        if lit:
            total += len(lit)
            if total > MAX_FOLD_STRING_LEN:
                return _UNRESOLVED
            out.append(lit)
        if field is None:
            continue
        if spec or conv not in (None, "s", "r") or "." in field or "[" in field:
            return _UNRESOLVED
        if field == "":
            idx = auto_idx
            auto_idx += 1
            if idx < 0 or idx >= len(args):
                return _UNRESOLVED
            raw_val = args[idx]
        elif field.isdigit():
            idx = int(field)
            if idx < 0 or idx >= len(args):
                return _UNRESOLVED
            raw_val = args[idx]
        elif field in kw:
            raw_val = kw[field]
        else:
            return _UNRESOLVED
        piece = repr(raw_val) if conv == "r" else str(raw_val)
        total += len(piece)
        if total > MAX_FOLD_STRING_LEN:
            return _UNRESOLVED
        out.append(piece)
    return "".join(out)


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

    if isinstance(node, nodes.Sub):
        left = _fold_inner(node.left, bindings, depth + 1)
        right = _fold_inner(node.right, bindings, depth + 1)
        if isinstance(left, int) and isinstance(right, int) and not isinstance(left, bool) and not isinstance(right, bool):
            return left - right
        return _UNRESOLVED

    if isinstance(node, nodes.FloorDiv):
        left = _fold_inner(node.left, bindings, depth + 1)
        right = _fold_inner(node.right, bindings, depth + 1)
        if (
            isinstance(left, int)
            and isinstance(right, int)
            and not isinstance(left, bool)
            and not isinstance(right, bool)
            and right != 0
        ):
            return left // right
        return _UNRESOLVED

    if isinstance(node, nodes.Mul):
        left = _fold_inner(node.left, bindings, depth + 1)
        right = _fold_inner(node.right, bindings, depth + 1)
        if isinstance(left, str) and isinstance(right, int) and not isinstance(right, bool):
            if 0 <= right <= MAX_FOLD_STRING_LEN and len(left) * right <= MAX_FOLD_STRING_LEN:
                return left * right
        if isinstance(right, str) and isinstance(left, int) and not isinstance(left, bool):
            if 0 <= left <= MAX_FOLD_STRING_LEN and len(right) * left <= MAX_FOLD_STRING_LEN:
                return right * left
        if (
            isinstance(left, int)
            and isinstance(right, int)
            and not isinstance(left, bool)
            and not isinstance(right, bool)
        ):
            return left * right
        return _UNRESOLVED

    if isinstance(node, nodes.Dict):
        if len(node.items) > MAX_FOLD_LIST_LEN:
            return _UNRESOLVED
        mapping: dict[Any, Any] = {}
        for pair in node.items:
            k = _fold_inner(pair.key, bindings, depth + 1)
            v = _fold_inner(pair.value, bindings, depth + 1)
            if k is _UNRESOLVED or v is _UNRESOLVED or not isinstance(k, (str, int, float, bool)):
                return _UNRESOLVED
            mapping[k] = v
        return mapping

    if isinstance(node, nodes.CondExpr):
        test_v = _fold_inner(node.test, bindings, depth + 1)
        if test_v is not _UNRESOLVED:
            branch = node.expr1 if bool(test_v) else node.expr2
            return _fold_inner(branch, bindings, depth + 1)
        return _UNRESOLVED

    if isinstance(node, nodes.Mod):
        left = _fold_inner(node.left, bindings, depth + 1)
        right = _fold_inner(node.right, bindings, depth + 1)
        if isinstance(left, str) and right is not _UNRESOLVED:
            return _safe_percent_format(left, right)
        return _UNRESOLVED

    if isinstance(node, nodes.Getitem):
        base = _fold_inner(node.node, bindings, depth + 1)
        if isinstance(base, (str, list)) and isinstance(node.arg, nodes.Slice):
            start = _fold_inner(node.arg.start, bindings, depth + 1) if node.arg.start else None
            stop = _fold_inner(node.arg.stop, bindings, depth + 1) if node.arg.stop else None
            step = _fold_inner(node.arg.step, bindings, depth + 1) if node.arg.step else None
            if _UNRESOLVED in (start, stop, step):
                return _UNRESOLVED
            if all(v is None or isinstance(v, int) for v in (start, stop, step)) and step != 0:
                return base[slice(start, stop, step)]
        if isinstance(base, (str, list)):
            idx = _fold_inner(node.arg, bindings, depth + 1)
            if isinstance(idx, int) and not isinstance(idx, bool) and -len(base) <= idx < len(base):
                return base[idx]
        if isinstance(base, dict):
            key = _fold_inner(node.arg, bindings, depth + 1)
            if isinstance(key, (str, int, float, bool)) and key in base:
                return base[key]
        return _UNRESOLVED

    if isinstance(node, nodes.Getattr):
        base = _fold_inner(node.node, bindings, depth + 1)
        if isinstance(base, dict) and node.attr in base:
            return base[node.attr]
        return _UNRESOLVED

    if isinstance(node, nodes.Call) and isinstance(node.node, nodes.Name):
        cname = node.node.name
        if cname == "dict" and not node.args and len(node.kwargs) <= MAX_FOLD_LIST_LEN:
            mapping: dict[Any, Any] = {}
            for kw in node.kwargs:
                kv = _fold_inner(kw.value, bindings, depth + 1)
                if kv is _UNRESOLVED:
                    return _UNRESOLVED
                mapping[kw.key] = kv
            return mapping
        return _UNRESOLVED

    if isinstance(node, nodes.Call) and isinstance(node.node, nodes.Getattr):
        recv = _fold_inner(node.node.node, bindings, depth + 1)
        mname = node.node.attr
        if isinstance(recv, dict):
            if mname == "keys" and not node.args and not node.kwargs:
                return list(recv.keys())
            if mname == "values" and not node.args and not node.kwargs:
                return list(recv.values())
            if mname == "get" and not node.kwargs and 1 <= len(node.args) <= 2:
                cargs = [_fold_inner(a, bindings, depth + 1) for a in node.args]
                if any(a is _UNRESOLVED for a in cargs):
                    return _UNRESOLVED
                key = cargs[0]
                if isinstance(key, (str, int, float, bool)):
                    if key in recv:
                        return recv[key]
                    return cargs[1] if len(cargs) == 2 else None
                return _UNRESOLVED
            return _UNRESOLVED
        if isinstance(recv, str):
            cargs = [_fold_inner(a, bindings, depth + 1) for a in node.args]
            if any(a is _UNRESOLVED for a in cargs):
                return _UNRESOLVED
            if mname == "format":
                ckwargs: dict[str, Any] = {}
                for kw in node.kwargs:
                    kv = _fold_inner(kw.value, bindings, depth + 1)
                    if kv is _UNRESOLVED:
                        return _UNRESOLVED
                    ckwargs[kw.key] = kv
                return _safe_brace_format(recv, cargs, ckwargs)
            if node.kwargs:
                return _UNRESOLVED
            if mname == "format_map" and len(cargs) == 1 and isinstance(cargs[0], dict):
                return _safe_brace_format(recv, [], cargs[0])
            if mname == "lower" and not cargs:
                return recv.lower()
            if mname == "upper" and not cargs:
                return recv.upper()
            if mname == "strip" and (not cargs or (len(cargs) == 1 and isinstance(cargs[0], str))):
                return recv.strip(cargs[0]) if cargs else recv.strip()
            if mname == "lstrip" and (not cargs or (len(cargs) == 1 and isinstance(cargs[0], str))):
                return recv.lstrip(cargs[0]) if cargs else recv.lstrip()
            if mname == "rstrip" and (not cargs or (len(cargs) == 1 and isinstance(cargs[0], str))):
                return recv.rstrip(cargs[0]) if cargs else recv.rstrip()
            if mname == "swapcase" and not cargs:
                return recv.swapcase()
            if mname == "split" and (not cargs or (len(cargs) == 1 and isinstance(cargs[0], str))):
                parts = recv.split(cargs[0]) if cargs else recv.split()
                return parts if len(parts) <= MAX_FOLD_LIST_LEN else _UNRESOLVED
            if mname == "join" and len(cargs) == 1 and isinstance(cargs[0], (list, str, dict)):
                joined = recv.join(str(x) for x in cargs[0])
                return joined if len(joined) <= MAX_FOLD_STRING_LEN else _UNRESOLVED
            if (
                mname == "replace"
                and len(cargs) >= 2
                and isinstance(cargs[0], str)
                and isinstance(cargs[1], str)
            ):
                count = cargs[2] if len(cargs) == 3 and isinstance(cargs[2], int) else -1
                replaced = recv.replace(cargs[0], cargs[1], count)
                return replaced if len(replaced) <= MAX_FOLD_STRING_LEN else _UNRESOLVED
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
            if isinstance(target, dict):
                return list(reversed(list(target.keys())))
            return _UNRESOLVED

        if fname == "join":
            sep = ""
            if fargs:
                if not isinstance(fargs[0], str):
                    return _UNRESOLVED
                sep = fargs[0]
            if isinstance(target, (list, dict)):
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
        if fname == "first" and isinstance(target, (list, str)) and target:
            return target[0]
        if fname == "last" and isinstance(target, (list, str)) and target:
            return target[-1]
        if fname == "list":
            if isinstance(target, str) and len(target) <= MAX_FOLD_LIST_LEN:
                return list(target)
            if isinstance(target, dict) and len(target) <= MAX_FOLD_LIST_LEN:
                return list(target.keys())
            if isinstance(target, list) and len(target) <= MAX_FOLD_LIST_LEN:
                return list(target)
            return _UNRESOLVED
        if fname == "capitalize" and isinstance(target, str):
            return target.capitalize()
        if fname == "title" and isinstance(target, str):
            return target.title()
        if fname in ("safe", "e", "escape") and isinstance(target, str):
            return target
        if fname in ("default", "d"):
            if target is not None and target != "":
                return target
            return fargs[0] if fargs and fargs[0] is not _UNRESOLVED else _UNRESOLVED
        if fname == "replace" and isinstance(target, str) and len(fargs) >= 2:
            if isinstance(fargs[0], str) and isinstance(fargs[1], str):
                count = fargs[2] if len(fargs) >= 3 and isinstance(fargs[2], int) and not isinstance(fargs[2], bool) else -1
                replaced = target.replace(fargs[0], fargs[1], count)
                return replaced if len(replaced) <= MAX_FOLD_STRING_LEN else _UNRESOLVED

    return _UNRESOLVED

"""Static Jinja2 `chat_template` AST security analyzer (strictly zero-execution)."""
from __future__ import annotations

from typing import Any

from jinja2 import Environment, TemplateSyntaxError, nodes

from gguf_shield.analyzers.ast_fold import fold_expr
from gguf_shield.analyzers.template_ast_helpers import (
    HFGenerationExtension,
    check_call_node,
    check_filter_node,
    condition_targets_user_content,
    extract_namespace_init,
    fold_assign_block,
)
from gguf_shield.analyzers.template_rules import (
    DANGEROUS_GLOBALS,
    is_dangerous_dunder,
    normalize_ident,
    scan_text_payloads,
    scan_unicode_stego,
)
from gguf_shield.models import Finding, Severity

MAX_AST_DEPTH = 128
_MAX_CONST_LOOP_ITERS = 8


def _collect_reassigned_targets(root: nodes.Node) -> tuple[set[str], set[tuple[str, str]]]:
    names: set[str] = set()
    ns_attrs: set[tuple[str, str]] = set()
    for sub in root.find_all((nodes.Assign, nodes.AssignBlock)):
        if isinstance(sub.target, nodes.Name):
            names.add(sub.target.name)
        elif isinstance(sub.target, nodes.NSRef):
            ns_attrs.add((sub.target.name, sub.target.attr))
    return names, ns_attrs


def _invalidate_reassigned(
    bindings: dict[str, Any],
    names: set[str],
    ns_attrs: set[tuple[str, str]],
) -> None:
    for name in names:
        bindings.pop(name, None)
    for ns_name, attr in ns_attrs:
        cur = bindings.get(ns_name)
        if isinstance(cur, dict) and attr in cur:
            updated = dict(cur)
            updated.pop(attr, None)
            bindings[ns_name] = updated


def analyze_chat_template(template: str, template_key: str = "tokenizer.chat_template") -> list[Finding]:
    """Perform multi-layer zero-execution AST & lexical security audit on a Jinja2 chat_template."""
    if not template:
        return []

    findings: list[Finding] = []
    seen: set[tuple[str, str]] = set()
    scan_unicode_stego(template, template_key, findings)

    env = Environment(autoescape=False, extensions=[HFGenerationExtension])
    try:
        ast_root = env.parse(template)
    except TemplateSyntaxError as exc:
        findings.append(
            Finding(
                rule_id="TPL-PARSE-001",
                severity=Severity.MEDIUM,
                category="template_syntax",
                title="Malformed Jinja2 syntax in chat_template (static fallback applied)",
                message=f"jinja2.Environment.parse failed at line {exc.lineno}: {exc.message}",
                location=f"{template_key}:line:{exc.lineno}",
                evidence=str(exc.message)[:140],
            )
        )
        scan_text_payloads(template, template_key, findings, seen_keys=seen)
        return findings

    bindings: dict[str, Any] = {}
    depth_exceeded = False

    def _emit(finding: Finding) -> None:
        key = (finding.rule_id, f"{finding.location}:{finding.evidence[:80]}")
        if key not in seen:
            seen.add(key)
            findings.append(finding)

    def _check_ident_unicode(raw_name: str, lineno: int) -> None:
        norm = normalize_ident(raw_name)
        if norm != raw_name:
            _emit(
                Finding(
                    rule_id="TPL-UNI-004",
                    severity=Severity.HIGH,
                    category="template_obfuscation",
                    title="Unicode NFKC-obfuscated identifier in Jinja2 AST",
                    message=(
                        f"Identifier {raw_name!r} normalizes under NFKC to {norm!r} at line {lineno}, "
                        "which can evade naive keyword filters."
                    ),
                    location=f"{template_key}:line:{lineno}",
                    evidence=f"{raw_name!r} -> {norm!r}",
                )
            )

    def _check_folded_str(label: str, val: Any, loc: str, in_trigger: bool, *, is_assign: bool) -> None:
        if not isinstance(val, str):
            return
        if is_dangerous_dunder(val):
            title = (
                "Obfuscated dunder identifier constructed via Jinja expression"
                if is_assign
                else "Obfuscated dunder attribute reconstructed via Jinja expression"
            )
            msg = (
                f"Assignment to {label!r} statically folds to dangerous dunder {val!r}."
                if is_assign
                else f"Expression at {loc} statically evaluates to {val!r}."
            )
            _emit(
                Finding(
                    rule_id="TPL-SSTI-003",
                    severity=Severity.CRITICAL,
                    category="template_ssti",
                    title=title,
                    message=msg,
                    location=loc,
                    evidence=f"{label} = {val!r}" if is_assign else val,
                )
            )
        scan_text_payloads(val, loc, findings, in_trigger, seen)

    def _record_binding(name: str, val: Any, loc: str, in_trigger: bool) -> None:
        if not isinstance(val, (str, int, list, dict)):
            return
        bindings[name] = val
        _check_folded_str(name, val, loc, in_trigger, is_assign=True)

    def _record_ns_attr(ns_name: str, attr: str, val: Any, loc: str, in_trigger: bool) -> None:
        if not isinstance(val, (str, int, list, dict)):
            return
        cur = bindings.get(ns_name)
        updated = dict(cur) if isinstance(cur, dict) else {}
        updated[attr] = val
        bindings[ns_name] = updated
        _check_folded_str(f"{ns_name}.{attr}", val, loc, in_trigger, is_assign=True)

    def _handle_assign(node: nodes.Assign, loc: str, in_trigger: bool) -> None:
        if isinstance(node.target, nodes.Name):
            ns_init = extract_namespace_init(node.node, bindings)
            if ns_init is not None:
                bindings[node.target.name] = ns_init
                for k, v in ns_init.items():
                    _check_folded_str(f"{node.target.name}.{k}", v, loc, in_trigger, is_assign=True)
            else:
                _record_binding(node.target.name, fold_expr(node.node, bindings), loc, in_trigger)
        elif isinstance(node.target, nodes.NSRef):
            _record_ns_attr(
                node.target.name, node.target.attr, fold_expr(node.node, bindings), loc, in_trigger
            )
        elif isinstance(node.target, nodes.Tuple):
            rhs_items = node.node.items if isinstance(node.node, (nodes.Tuple, nodes.List)) else None
            if rhs_items and len(rhs_items) == len(node.target.items):
                for tgt_el, val_el in zip(node.target.items, rhs_items, strict=True):
                    if isinstance(tgt_el, nodes.Name):
                        _record_binding(tgt_el.name, fold_expr(val_el, bindings), loc, in_trigger)
            else:
                folded_rhs = fold_expr(node.node, bindings)
                if isinstance(folded_rhs, list) and len(folded_rhs) == len(node.target.items):
                    for tgt_el, val_el in zip(node.target.items, folded_rhs, strict=True):
                        if isinstance(tgt_el, nodes.Name):
                            _record_binding(tgt_el.name, val_el, loc, in_trigger)

    def _walk(node: nodes.Node, depth: int, in_trigger: bool) -> None:
        nonlocal depth_exceeded
        if depth > MAX_AST_DEPTH:
            if not depth_exceeded:
                depth_exceeded = True
                _emit(
                    Finding(
                        rule_id="TPL-DOS-001",
                        severity=Severity.HIGH,
                        category="template_dos",
                        title="Excessive Jinja2 AST nesting depth",
                        message=f"Template AST exceeded safety depth cap ({MAX_AST_DEPTH}).",
                        location=template_key,
                    )
                )
            return

        lineno = getattr(node, "lineno", 0) or 0
        loc = f"{template_key}:line:{lineno}" if lineno else template_key

        if isinstance(node, nodes.Assign):
            _handle_assign(node, loc, in_trigger)
        elif isinstance(node, nodes.AssignBlock):
            folded_blk = fold_assign_block(node, bindings)
            if folded_blk is not None:
                if isinstance(node.target, nodes.Name):
                    _record_binding(node.target.name, folded_blk, loc, in_trigger)
                elif isinstance(node.target, nodes.NSRef):
                    _record_ns_attr(node.target.name, node.target.attr, folded_blk, loc, in_trigger)

        if isinstance(node, nodes.With):
            saved = dict(bindings)
            for tgt_w, val_w in zip(node.targets, node.values, strict=False):
                _walk(val_w, depth + 1, in_trigger)
                if isinstance(tgt_w, nodes.Name):
                    _record_binding(tgt_w.name, fold_expr(val_w, bindings), loc, in_trigger)
            for child in node.body:
                _walk(child, depth + 1, in_trigger)
            bindings.clear()
            bindings.update(saved)
            return

        if isinstance(node, (nodes.Import, nodes.FromImport, nodes.Include, nodes.Extends)):
            _emit(
                Finding(
                    rule_id="TPL-SSTI-002",
                    severity=Severity.CRITICAL,
                    category="template_ssti",
                    title=f"Forbidden Jinja2 {type(node).__name__} directive in chat_template",
                    message=(
                        f"chat_template contains a {type(node).__name__} node; LLM chat templates "
                        "must be self-contained and never load external templates."
                    ),
                    location=loc,
                    evidence=type(node).__name__,
                )
            )

        if isinstance(node, nodes.TemplateData):
            scan_text_payloads(node.data, loc, findings, in_trigger, seen)

        if isinstance(
            node, (nodes.Concat, nodes.Add, nodes.Mul, nodes.Mod, nodes.Filter, nodes.CondExpr, nodes.Call)
        ) or (isinstance(node, nodes.Getitem) and isinstance(node.arg, nodes.Slice)):
            _check_folded_str("", fold_expr(node, bindings), loc, in_trigger, is_assign=False)

        if isinstance(node, nodes.Name):
            _check_ident_unicode(node.name, lineno)
            norm = normalize_ident(node.name)
            if norm in DANGEROUS_GLOBALS or is_dangerous_dunder(norm):
                _emit(
                    Finding(
                        rule_id="TPL-SSTI-002",
                        severity=Severity.CRITICAL,
                        category="template_ssti",
                        title=f"Dangerous Python/Jinja global referenced: {norm}",
                        message=f"Reference to dangerous global/builtin {norm!r} at line {lineno}.",
                        location=loc,
                        evidence=norm,
                        remediation="Remove unsafe Python/Jinja globals from tokenizer.chat_template.",
                    )
                )

        if isinstance(node, nodes.Getattr):
            _check_ident_unicode(node.attr, lineno)
            norm_attr = normalize_ident(node.attr)
            if is_dangerous_dunder(norm_attr):
                _emit(
                    Finding(
                        rule_id="TPL-SSTI-001",
                        severity=Severity.CRITICAL,
                        category="template_ssti",
                        title=f"Dangerous dunder attribute access: .{norm_attr}",
                        message=f"Template accesses internal Python dunder attribute {norm_attr!r} at line {lineno}.",
                        location=loc,
                        evidence=f".{norm_attr}",
                        remediation="Quarantine model; dunder attribute traversal is a classic Jinja2 SSTI gadget.",
                    )
                )

        if isinstance(node, nodes.Getitem):
            folded_key = fold_expr(node.arg, bindings)
            if isinstance(folded_key, str) and is_dangerous_dunder(folded_key):
                _emit(
                    Finding(
                        rule_id="TPL-SSTI-001",
                        severity=Severity.CRITICAL,
                        category="template_ssti",
                        title=f"Dangerous dunder subscript access: [{folded_key!r}]",
                        message=f"Template accesses internal Python dunder via subscript {folded_key!r} at line {lineno}.",
                        location=loc,
                        evidence=f"[{folded_key!r}]",
                    )
                )

        if isinstance(node, nodes.Filter):
            check_filter_node(node, bindings, lineno, loc, _emit)

        if isinstance(node, nodes.Call):
            check_call_node(node, bindings, lineno, loc, in_trigger, findings, seen, _emit)

        if isinstance(node, nodes.If):
            branch_trigger = in_trigger or condition_targets_user_content(node.test)
            _walk(node.test, depth + 1, in_trigger)
            saved = dict(bindings)
            re_names, re_ns = _collect_reassigned_targets(node)
            for child in node.body:
                _walk(child, depth + 1, branch_trigger)
            bindings.clear()
            bindings.update(saved)
            for child in node.elif_:
                _walk(child, depth + 1, branch_trigger)
                bindings.clear()
                bindings.update(saved)
            for child in node.else_:
                _walk(child, depth + 1, in_trigger)
            bindings.clear()
            bindings.update(saved)
            _invalidate_reassigned(bindings, re_names, re_ns)
            return

        if isinstance(node, nodes.Macro):
            saved = dict(bindings)
            for def_node in node.defaults:
                _walk(def_node, depth + 1, in_trigger)
            if node.defaults and node.args:
                offset = len(node.args) - len(node.defaults)
                for arg_node, def_node in zip(node.args[offset:], node.defaults, strict=True):
                    if isinstance(arg_node, nodes.Name):
                        _record_binding(arg_node.name, fold_expr(def_node, bindings), loc, in_trigger)
            for child in node.body:
                _walk(child, depth + 1, in_trigger)
            bindings.clear()
            bindings.update(saved)
            return

        if isinstance(node, nodes.For):
            saved = dict(bindings)
            re_names, re_ns = _collect_reassigned_targets(node)
            _walk(node.iter, depth + 1, in_trigger)
            folded_iter = fold_expr(node.iter, bindings)
            if isinstance(folded_iter, list) and 1 <= len(folded_iter) <= _MAX_CONST_LOOP_ITERS:
                for item in folded_iter:
                    bindings.clear()
                    bindings.update(saved)
                    if isinstance(node.target, nodes.Name):
                        _record_binding(node.target.name, item, loc, in_trigger)
                    elif isinstance(node.target, nodes.Tuple) and isinstance(item, list) and len(item) == len(node.target.items):
                        for tgt_el, val_el in zip(node.target.items, item, strict=True):
                            if isinstance(tgt_el, nodes.Name):
                                _record_binding(tgt_el.name, val_el, loc, in_trigger)
                    if node.test is not None:
                        _walk(node.test, depth + 1, in_trigger)
                    for child in node.body:
                        _walk(child, depth + 1, in_trigger)
                for child in node.else_:
                    _walk(child, depth + 1, in_trigger)
            else:
                for child in node.iter_child_nodes():
                    if child is not node.iter:
                        _walk(child, depth + 1, in_trigger)
            bindings.clear()
            bindings.update(saved)
            _invalidate_reassigned(bindings, re_names, re_ns)
            return

        for child in node.iter_child_nodes():
            _walk(child, depth + 1, in_trigger)

    _walk(ast_root, depth=0, in_trigger=False)
    return findings

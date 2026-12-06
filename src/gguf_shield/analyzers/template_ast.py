"""Static Jinja2 `chat_template` AST security analyzer (strictly zero-execution)."""
from __future__ import annotations

from typing import Any

from jinja2 import Environment, TemplateSyntaxError, nodes
from jinja2.ext import Extension

from gguf_shield.analyzers.ast_fold import fold_expr
from gguf_shield.analyzers.template_rules import (
    ATTR_TRAVERSAL_FILTERS,
    DANGEROUS_GLOBALS,
    SAFE_ATTR_FILTER_NAMES,
    find_dangerous_format_field,
    has_dangerous_dunder_path,
    is_dangerous_dunder,
    normalize_ident,
    scan_text_payloads,
    scan_unicode_stego,
)
from gguf_shield.models import Finding, Severity

MAX_AST_DEPTH = 128


class _HFGenerationExtension(Extension):
    """No-op Jinja2 extension for Hugging Face's ``{% generation %}`` token-masking tag."""

    tags = {"generation"}

    def parse(self, parser: Any) -> list[nodes.Node]:
        """Parse ``{% generation %}...{% endgeneration %}`` so its inner body is AST-audited."""
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


def _condition_targets_user_content(test_node: nodes.Node) -> bool:
    """Heuristic: check whether an If test matches a literal trigger against message content."""
    has_content_ref = False
    has_trigger_const = False
    for sub in test_node.find_all((nodes.Name, nodes.Getattr, nodes.Getitem, nodes.Const)):
        if isinstance(sub, nodes.Getattr) and sub.attr in ("content", "text", "prompt"):
            has_content_ref = True
        elif isinstance(sub, nodes.Getitem) and isinstance(sub.arg, nodes.Const) and sub.arg.value in ("content", "text", "prompt"):
            has_content_ref = True
        elif isinstance(sub, nodes.Name) and sub.name in ("content", "message", "messages", "prompt"):
            has_content_ref = True
        elif isinstance(sub, nodes.Const) and isinstance(sub.value, str) and len(sub.value) >= 3:
            if sub.value not in ("user", "system", "assistant", "tool", "developer", "model", "function", "content", "text", "prompt"):
                has_trigger_const = True
    return has_content_ref and has_trigger_const


def _fold_assign_block(node: nodes.AssignBlock, bindings: dict[str, Any]) -> str | None:
    """Fold simple constant `{% set x %}...{% endset %}` blocks statically without execution."""
    parts: list[str] = []
    total = 0
    for child in node.body:
        if isinstance(child, nodes.Output):
            for sub in child.nodes:
                if isinstance(sub, nodes.TemplateData):
                    piece = sub.data
                else:
                    val = fold_expr(sub, bindings)
                    if val is None:
                        return None
                    piece = str(val)
                total += len(piece)
                if total > 4096:
                    return None
                parts.append(piece)
        elif isinstance(child, nodes.TemplateData):
            total += len(child.data)
            if total > 4096:
                return None
            parts.append(child.data)
        else:
            return None
    return "".join(parts)


def _check_attr_arg_finding(
    arg_val: Any, label: str, lineno: int, loc: str
) -> Finding | None:
    if isinstance(arg_val, str):
        norm_arg = normalize_ident(arg_val)
        if has_dangerous_dunder_path(arg_val) or norm_arg in DANGEROUS_GLOBALS:
            return Finding(
                rule_id="TPL-SSTI-003",
                severity=Severity.CRITICAL,
                category="template_ssti",
                title=f"SSTI bypass via {label}({arg_val!r})",
                message=f"Filter {label} accesses dangerous attribute {arg_val!r} at line {lineno}.",
                location=loc,
                evidence=f"{label}({arg_val!r})",
            )
        if norm_arg not in SAFE_ATTR_FILTER_NAMES:
            return Finding(
                rule_id="TPL-SSTI-003",
                severity=Severity.HIGH,
                category="template_ssti",
                title=f"Suspicious reflection via {label}({arg_val!r})",
                message=f"Non-standard attribute {arg_val!r} passed to {label} at line {lineno}.",
                location=loc,
                evidence=f"{label}({arg_val!r})",
            )
        return None
    return Finding(
        rule_id="TPL-SSTI-003",
        severity=Severity.HIGH,
        category="template_ssti",
        title=f"Dynamic/obfuscated {label}(<dynamic>) reflection",
        message=f"Filter {label} uses a non-constant expression at line {lineno}, often used to hide dunder access.",
        location=loc,
        evidence=f"{label}(<dynamic>)",
    )


def analyze_chat_template(template: str, template_key: str = "tokenizer.chat_template") -> list[Finding]:
    """Perform multi-layer zero-execution AST & lexical security audit on a Jinja2 chat_template."""
    if not template:
        return []

    findings: list[Finding] = []
    seen: set[tuple[str, str]] = set()
    scan_unicode_stego(template, template_key, findings)

    env = Environment(autoescape=False, extensions=[_HFGenerationExtension])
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

    def _check_attr_arg(arg_val: Any, label: str, lineno: int, loc: str) -> None:
        hit = _check_attr_arg_finding(arg_val, label, lineno, loc)
        if hit is not None:
            _emit(hit)

    def _record_binding(name: str, val: Any, loc: str, in_trigger: bool) -> None:
        if not isinstance(val, (str, int, list, dict)):
            return
        bindings[name] = val
        if isinstance(val, str):
            if is_dangerous_dunder(val):
                _emit(
                    Finding(
                        rule_id="TPL-SSTI-003",
                        severity=Severity.CRITICAL,
                        category="template_ssti",
                        title="Obfuscated dunder identifier constructed via Jinja expression",
                        message=f"Assignment to {name!r} statically folds to dangerous dunder {val!r}.",
                        location=loc,
                        evidence=f"{name} = {val!r}",
                    )
                )
            scan_text_payloads(val, loc, findings, in_trigger, seen)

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
            if isinstance(node.target, nodes.Name):
                _record_binding(node.target.name, fold_expr(node.node, bindings), loc, in_trigger)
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

        if isinstance(node, nodes.AssignBlock) and isinstance(node.target, nodes.Name):
            folded_blk = _fold_assign_block(node, bindings)
            if folded_blk is not None:
                _record_binding(node.target.name, folded_blk, loc, in_trigger)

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

        if isinstance(node, (nodes.Concat, nodes.Add, nodes.Mul, nodes.Mod, nodes.Filter, nodes.CondExpr)) or (
            isinstance(node, nodes.Getitem) and isinstance(node.arg, nodes.Slice)
        ):
            folded = fold_expr(node, bindings)
            if isinstance(folded, str):
                if is_dangerous_dunder(folded):
                    _emit(
                        Finding(
                            rule_id="TPL-SSTI-003",
                            severity=Severity.CRITICAL,
                            category="template_ssti",
                            title="Obfuscated dunder attribute reconstructed via Jinja expression",
                            message=f"Expression at line {lineno} statically evaluates to {folded!r}.",
                            location=loc,
                            evidence=folded,
                        )
                    )
                scan_text_payloads(folded, loc, findings, in_trigger, seen)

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
            fname = normalize_ident(node.name).lower()
            if fname == "attr":
                arg0 = fold_expr(node.args[0], bindings) if node.args else None
                _check_attr_arg(arg0, "|attr", lineno, loc)
            elif fname in ("map", "selectattr", "rejectattr"):
                first_folded = fold_expr(node.args[0], bindings) if node.args else None
                second_folded = fold_expr(node.args[1], bindings) if len(node.args) > 1 else None
                attr_kw = next((kw for kw in node.kwargs if kw.key == "attribute"), None)
                kw_folded = fold_expr(attr_kw.value, bindings) if attr_kw else None

                if isinstance(first_folded, str) and normalize_ident(first_folded).lower() == "attr":
                    attr_target = second_folded if len(node.args) > 1 else kw_folded
                    _check_attr_arg(attr_target, f"|{fname}('attr', ...)", lineno, loc)
                elif attr_kw is not None:
                    if not isinstance(kw_folded, str):
                        _check_attr_arg(None, f"|{fname}(attribute=...)", lineno, loc)
                    elif (
                        has_dangerous_dunder_path(kw_folded)
                        or normalize_ident(kw_folded) in DANGEROUS_GLOBALS
                        or normalize_ident(kw_folded).lower() == "attr"
                    ):
                        _check_attr_arg(kw_folded, f"|{fname}(attribute=...)", lineno, loc)
                elif any(
                    isinstance(a, str) and (has_dangerous_dunder_path(a) or a.lower() == "attr")
                    for a in (first_folded, second_folded)
                ):
                    _emit(
                        Finding(
                            rule_id="TPL-SSTI-003",
                            severity=Severity.CRITICAL,
                            category="template_ssti",
                            title=f"Dangerous attribute reflection via |{fname} filter",
                            message=f"Filter |{fname} references 'attr' or a dunder attribute at line {lineno}.",
                            location=loc,
                            evidence=f"|{fname}({[first_folded, second_folded]!r})",
                        )
                    )
            elif fname in ATTR_TRAVERSAL_FILTERS:
                attr_kw = next((kw for kw in node.kwargs if kw.key == "attribute"), None)
                attr_node = attr_kw.value if attr_kw is not None else (
                    node.args[0] if fname == "groupby" and node.args else None
                )
                if attr_node is not None:
                    folded_attr = fold_expr(attr_node, bindings)
                    if not isinstance(folded_attr, str):
                        _check_attr_arg(None, f"|{fname}(attribute=...)", lineno, loc)
                    elif (
                        has_dangerous_dunder_path(folded_attr)
                        or normalize_ident(folded_attr) in DANGEROUS_GLOBALS
                    ):
                        _check_attr_arg(folded_attr, f"|{fname}(attribute=...)", lineno, loc)

        if isinstance(node, nodes.Call):
            for kw in node.kwargs:
                if is_dangerous_dunder(kw.key):
                    _emit(
                        Finding(
                            rule_id="TPL-SSTI-001",
                            severity=Severity.CRITICAL,
                            category="template_ssti",
                            title=f"Dunder keyword argument in call: {kw.key}",
                            message=f"Call at line {lineno} passes dunder keyword {kw.key!r}.",
                            location=loc,
                            evidence=f"{kw.key}=...",
                        )
                    )
            if isinstance(node.node, nodes.Getattr):
                mname = normalize_ident(node.node.attr)
                if mname in ("popen", "system", "eval", "exec", "check_output", "run", "Popen"):
                    _emit(
                        Finding(
                            rule_id="TPL-SSTI-002",
                            severity=Severity.CRITICAL,
                            category="template_ssti",
                            title=f"Dangerous execution method call: .{mname}()",
                            message=f"Template invokes dangerous execution method .{mname}() at line {lineno}.",
                            location=loc,
                            evidence=f".{mname}()",
                        )
                    )
                elif mname in ("format", "format_map"):
                    folded_fmt = fold_expr(node.node.node, bindings)
                    bad_field = (
                        find_dangerous_format_field(folded_fmt)
                        if isinstance(folded_fmt, str)
                        else None
                    )
                    if bad_field is not None:
                        _emit(
                            Finding(
                                rule_id="TPL-SSTI-004",
                                severity=Severity.CRITICAL,
                                category="template_ssti",
                                title=f"Format-string SSTI attribute traversal via .{mname}()",
                                message=(
                                    f"Call .{mname}() accesses dangerous attribute field "
                                    f"{bad_field!r} at line {lineno}."
                                ),
                                location=loc,
                                evidence=f".{mname}({{{bad_field}}})",
                                remediation="Remove dunder/frame attribute traversal from format strings.",
                            )
                        )
            for arg in node.args:
                folded_arg = fold_expr(arg, bindings)
                if isinstance(folded_arg, str):
                    scan_text_payloads(folded_arg, loc, findings, in_trigger, seen)

        if isinstance(node, nodes.If):
            branch_trigger = in_trigger or _condition_targets_user_content(node.test)
            _walk(node.test, depth + 1, in_trigger)
            saved = dict(bindings)
            reassigned = {
                sub_assign.target.name
                for sub_assign in node.find_all((nodes.Assign, nodes.AssignBlock))
                if isinstance(sub_assign.target, nodes.Name)
            }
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
            for name in reassigned:
                bindings.pop(name, None)
            return

        if isinstance(node, (nodes.For, nodes.Macro)):
            saved = dict(bindings)
            reassigned_loop = {
                sub_assign.target.name
                for sub_assign in node.find_all((nodes.Assign, nodes.AssignBlock))
                if isinstance(sub_assign.target, nodes.Name)
            }
            for child in node.iter_child_nodes():
                _walk(child, depth + 1, in_trigger)
            bindings.clear()
            bindings.update(saved)
            if isinstance(node, nodes.For):
                for name in reassigned_loop:
                    bindings.pop(name, None)
            return

        for child in node.iter_child_nodes():
            _walk(child, depth + 1, in_trigger)

    _walk(ast_root, depth=0, in_trigger=False)
    return findings

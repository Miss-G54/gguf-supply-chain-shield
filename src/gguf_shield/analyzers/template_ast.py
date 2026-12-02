"""Static Jinja2 `chat_template` AST security analyzer (strictly zero-execution)."""
from __future__ import annotations

from typing import Any

from jinja2 import Environment, TemplateSyntaxError, nodes

from gguf_shield.analyzers.ast_fold import fold_expr
from gguf_shield.analyzers.template_rules import (
    DANGEROUS_GLOBALS,
    SAFE_ATTR_FILTER_NAMES,
    is_dangerous_dunder,
    normalize_ident,
    scan_text_payloads,
    scan_unicode_stego,
)
from gguf_shield.models import Finding, Severity

MAX_AST_DEPTH = 128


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


def analyze_chat_template(template: str, template_key: str = "tokenizer.chat_template") -> list[Finding]:
    """Perform multi-layer zero-execution AST & lexical security audit on a Jinja2 chat_template."""
    if not template:
        return []

    findings: list[Finding] = []
    seen: set[tuple[str, str]] = set()
    scan_unicode_stego(template, template_key, findings)

    env = Environment(autoescape=False)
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

        if isinstance(node, nodes.Assign) and isinstance(node.target, nodes.Name):
            folded_rhs = fold_expr(node.node, bindings)
            if isinstance(folded_rhs, (str, int, list)):
                bindings[node.target.name] = folded_rhs
                if isinstance(folded_rhs, str):
                    if is_dangerous_dunder(folded_rhs):
                        _emit(
                            Finding(
                                rule_id="TPL-SSTI-003",
                                severity=Severity.CRITICAL,
                                category="template_ssti",
                                title="Obfuscated dunder identifier constructed via Jinja expression",
                                message=(
                                    f"Assignment to {node.target.name!r} statically folds to dangerous "
                                    f"dunder {folded_rhs!r}."
                                ),
                                location=loc,
                                evidence=f"{node.target.name} = {folded_rhs!r}",
                            )
                        )
                    scan_text_payloads(folded_rhs, loc, findings, in_trigger, seen)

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

        if isinstance(node, (nodes.Concat, nodes.Add, nodes.Mod, nodes.Filter)) or (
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
                if isinstance(arg0, str):
                    if is_dangerous_dunder(arg0) or normalize_ident(arg0) in DANGEROUS_GLOBALS:
                        _emit(
                            Finding(
                                rule_id="TPL-SSTI-003",
                                severity=Severity.CRITICAL,
                                category="template_ssti",
                                title=f"SSTI bypass via |attr({arg0!r}) filter",
                                message=f"Filter |attr accesses dangerous attribute {arg0!r} at line {lineno}.",
                                location=loc,
                                evidence=f"|attr({arg0!r})",
                            )
                        )
                    elif normalize_ident(arg0) not in SAFE_ATTR_FILTER_NAMES:
                        _emit(
                            Finding(
                                rule_id="TPL-SSTI-003",
                                severity=Severity.HIGH,
                                category="template_ssti",
                                title=f"Suspicious |attr({arg0!r}) filter in chat_template",
                                message=f"Non-standard attribute {arg0!r} accessed via |attr filter at line {lineno}.",
                                location=loc,
                                evidence=f"|attr({arg0!r})",
                            )
                        )
                else:
                    _emit(
                        Finding(
                            rule_id="TPL-SSTI-003",
                            severity=Severity.HIGH,
                            category="template_ssti",
                            title="Dynamic/obfuscated |attr(...) filter argument",
                            message=f"Filter |attr uses a non-constant expression at line {lineno}, often used to hide dunder access.",
                            location=loc,
                            evidence="|attr(<dynamic>)",
                        )
                    )
            elif fname in ("map", "selectattr", "rejectattr") and node.args:
                folded_args = [fold_expr(a, bindings) for a in node.args[:2]]
                if any(
                    isinstance(a, str) and (is_dangerous_dunder(a) or a.lower() == "attr")
                    for a in folded_args
                ):
                    _emit(
                        Finding(
                            rule_id="TPL-SSTI-003",
                            severity=Severity.CRITICAL,
                            category="template_ssti",
                            title=f"Dangerous attribute reflection via |{fname} filter",
                            message=f"Filter |{fname} references 'attr' or a dunder attribute at line {lineno}.",
                            location=loc,
                            evidence=f"|{fname}({folded_args!r})",
                        )
                    )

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
            for arg in node.args:
                folded_arg = fold_expr(arg, bindings)
                if isinstance(folded_arg, str):
                    scan_text_payloads(folded_arg, loc, findings, in_trigger, seen)

        if isinstance(node, nodes.If):
            branch_trigger = in_trigger or _condition_targets_user_content(node.test)
            _walk(node.test, depth + 1, in_trigger)
            saved = dict(bindings)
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
            return

        if isinstance(node, (nodes.For, nodes.Macro)):
            saved = dict(bindings)
            for child in node.iter_child_nodes():
                _walk(child, depth + 1, in_trigger)
            bindings.clear()
            bindings.update(saved)
            return

        for child in node.iter_child_nodes():
            _walk(child, depth + 1, in_trigger)

    _walk(ast_root, depth=0, in_trigger=False)
    return findings

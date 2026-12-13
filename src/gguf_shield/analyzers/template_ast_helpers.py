"""AST node helpers for zero-execution Jinja2 `chat_template` security analysis."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from jinja2 import nodes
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
)
from gguf_shield.models import Finding, Severity

ATTR_FILTER_POS_INDEX: dict[str, int] = {
    "groupby": 0,
    "sum": 0,
    "join": 1,
    "unique": 1,
    "min": 1,
    "max": 1,
    "sort": 2,
}

DANGEROUS_CALL_METHODS: frozenset[str] = frozenset(
    {
        "popen",
        "system",
        "eval",
        "exec",
        "check_output",
        "check_call",
        "run",
        "Popen",
        "spawnl",
        "spawnv",
        "execv",
        "execve",
        "execl",
        "execlp",
        "execvp",
        "load_module",
        "exec_module",
        "import_module",
        "get_data",
        "urlopen",
        "urlretrieve",
    }
)


class HFGenerationExtension(Extension):
    """No-op Jinja2 extension for Hugging Face's ``{% generation %}`` token-masking tag."""

    tags = {"generation"}

    def parse(self, parser: Any) -> list[nodes.Node]:
        """Parse ``{% generation %}...{% endgeneration %}`` so its inner body is AST-audited."""
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


def condition_targets_user_content(test_node: nodes.Node) -> bool:
    """Heuristic: check whether an If test matches a literal trigger against message content."""
    has_content_ref = False
    has_trigger_const = False
    for sub in test_node.find_all((nodes.Name, nodes.Getattr, nodes.Getitem, nodes.Const)):
        if isinstance(sub, nodes.Getattr) and sub.attr in ("content", "text", "prompt"):
            has_content_ref = True
        elif (
            isinstance(sub, nodes.Getitem)
            and isinstance(sub.arg, nodes.Const)
            and sub.arg.value in ("content", "text", "prompt")
        ):
            has_content_ref = True
        elif isinstance(sub, nodes.Name) and sub.name in ("content", "message", "messages", "prompt"):
            has_content_ref = True
        elif isinstance(sub, nodes.Const) and isinstance(sub.value, str) and len(sub.value) >= 3:
            if sub.value not in (
                "user", "system", "assistant", "tool", "developer",
                "model", "function", "content", "text", "prompt",
            ):
                has_trigger_const = True
    return has_content_ref and has_trigger_const


def fold_assign_block(node: nodes.AssignBlock, bindings: dict[str, Any]) -> str | None:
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


def extract_namespace_init(node: nodes.Node, bindings: dict[str, Any]) -> dict[str, Any] | None:
    """Extract constant key/value mapping from `namespace(a='...', ...)` calls."""
    if not (
        isinstance(node, nodes.Call)
        and isinstance(node.node, nodes.Name)
        and normalize_ident(node.node.name) == "namespace"
    ):
        return None
    ns_map: dict[str, Any] = {}
    for kw in node.kwargs:
        val = fold_expr(kw.value, bindings)
        if val is not None:
            ns_map[kw.key] = val
    return ns_map


def check_attr_arg_finding(arg_val: Any, label: str, lineno: int, loc: str) -> Finding | None:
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
        message=(
            f"Filter {label} uses a non-constant expression at line {lineno}, "
            "often used to hide dunder access."
        ),
        location=loc,
        evidence=f"{label}(<dynamic>)",
    )


def check_filter_node(
    node: nodes.Filter,
    bindings: dict[str, Any],
    lineno: int,
    loc: str,
    emit: Callable[[Finding], None],
) -> None:
    fname = normalize_ident(node.name).lower()
    if fname == "attr":
        arg_node = node.args[0] if node.args else next((kw.value for kw in node.kwargs if kw.key == "name"), None)
        arg0 = fold_expr(arg_node, bindings) if arg_node is not None else None
        if hit := check_attr_arg_finding(arg0, "|attr", lineno, loc):
            emit(hit)
        return

    if fname in ("map", "selectattr", "rejectattr"):
        first_folded = fold_expr(node.args[0], bindings) if node.args else None
        second_folded = fold_expr(node.args[1], bindings) if len(node.args) > 1 else None
        attr_kw = next((kw for kw in node.kwargs if kw.key == "attribute"), None)
        kw_folded = fold_expr(attr_kw.value, bindings) if attr_kw else None

        if isinstance(first_folded, str) and normalize_ident(first_folded).lower() == "attr":
            attr_target = second_folded if len(node.args) > 1 else kw_folded
            if hit := check_attr_arg_finding(attr_target, f"|{fname}('attr', ...)", lineno, loc):
                emit(hit)
        elif node.args and first_folded is None:
            if hit := check_attr_arg_finding(None, f"|{fname}", lineno, loc):
                emit(hit)
        elif attr_kw is not None:
            if not isinstance(kw_folded, str):
                if hit := check_attr_arg_finding(None, f"|{fname}(attribute=...)", lineno, loc):
                    emit(hit)
            elif (
                has_dangerous_dunder_path(kw_folded)
                or normalize_ident(kw_folded) in DANGEROUS_GLOBALS
                or normalize_ident(kw_folded).lower() == "attr"
            ):
                if hit := check_attr_arg_finding(kw_folded, f"|{fname}(attribute=...)", lineno, loc):
                    emit(hit)
        elif any(
            isinstance(a, str) and (has_dangerous_dunder_path(a) or a.lower() == "attr")
            for a in (first_folded, second_folded)
        ):
            emit(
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
        return

    if fname in ATTR_TRAVERSAL_FILTERS:
        attr_kw = next((kw for kw in node.kwargs if kw.key == "attribute"), None)
        pos_idx = ATTR_FILTER_POS_INDEX.get(fname)
        attr_node = (
            attr_kw.value
            if attr_kw is not None
            else (node.args[pos_idx] if pos_idx is not None and len(node.args) > pos_idx else None)
        )
        if attr_node is not None and not (isinstance(attr_node, nodes.Const) and attr_node.value is None):
            folded_attr = fold_expr(attr_node, bindings)
            if not isinstance(folded_attr, str):
                if hit := check_attr_arg_finding(None, f"|{fname}(attribute=...)", lineno, loc):
                    emit(hit)
            elif has_dangerous_dunder_path(folded_attr) or normalize_ident(folded_attr) in DANGEROUS_GLOBALS:
                if hit := check_attr_arg_finding(folded_attr, f"|{fname}(attribute=...)", lineno, loc):
                    emit(hit)


def check_call_node(
    node: nodes.Call,
    bindings: dict[str, Any],
    lineno: int,
    loc: str,
    in_trigger: bool,
    findings: list[Finding],
    seen: set[tuple[str, str]],
    emit: Callable[[Finding], None],
) -> None:
    for kw in node.kwargs:
        if is_dangerous_dunder(kw.key):
            emit(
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
        if mname in DANGEROUS_CALL_METHODS:
            emit(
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
            bad_field = find_dangerous_format_field(folded_fmt) if isinstance(folded_fmt, str) else None
            if bad_field is not None:
                emit(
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

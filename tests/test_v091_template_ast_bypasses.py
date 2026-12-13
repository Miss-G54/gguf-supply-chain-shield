"""Regression tests for v0.9.1 Jinja2 chat_template AST SSTI & constant-folding bypasses."""
from __future__ import annotations

import pytest

from gguf_shield.analyzers.template_ast import analyze_chat_template
from gguf_shield.models import Severity


class TestAttributeTraversalFilterBypasses:
    @pytest.mark.parametrize(
        "tpl",
        [
            "{{ [messages] | join(attribute='__class__.__mro__') }}",
            "{{ [messages] | join('', '__class__.__mro__') }}",
            "{{ [messages] | sum('__class__.__base__.__subclasses__') }}",
            "{{ [messages] | sort(false, false, '__init__.__globals__') }}",
            "{{ [messages] | unique(false, '__class__.__mro__') }}",
            "{{ [messages] | min(false, '__init__.__globals__') }}",
            "{{ [messages] | max(false, '__init__.__globals__') }}",
            "{{ [messages] | attr(name='__class__') }}",
            "{{ [messages] | selectattr(dyn_k) }}",
            "{{ [messages] | rejectattr(dyn_k) }}",
            "{{ [messages] | map(dyn_f) }}",
        ],
    )
    def test_blocks_positional_kwarg_and_dynamic_attr_filters(self, tpl: str) -> None:
        findings = analyze_chat_template(tpl)
        rids = [f.rule_id for f in findings]
        assert "TPL-SSTI-003" in rids, f"Expected TPL-SSTI-003 for {tpl!r}, got {findings}"
        if "attr(name='__class__')" in tpl:
            assert any(f.severity is Severity.CRITICAL for f in findings)


class TestFormatSpecAndNamespaceFoldingBypasses:
    @pytest.mark.parametrize(
        "tpl",
        [
            "{{ '{0:{0.__class__.__mro__}}'.format(messages) }}",
            "{{ '{0:{1:{0.__init__.__globals__}}}'.format(messages, '') }}",
            "{% set ns = namespace(f='{0.__class__}') %}{{ ns.f.format(messages) }}",
        ],
    )
    def test_blocks_format_spec_and_namespace_format_ssti(self, tpl: str) -> None:
        findings = analyze_chat_template(tpl)
        assert any(f.rule_id == "TPL-SSTI-004" for f in findings), (
            f"Expected TPL-SSTI-004 for {tpl!r}, got {findings}"
        )

    @pytest.mark.parametrize(
        "tpl",
        [
            "{% set ns = namespace(a='__cl', b='ass__') %}{{ ''[ns.a ~ ns.b] }}",
            "{% set ns = namespace(a='', b='') %}{% set ns.a = '__cl' %}{% set ns.b = 'ass__' %}{{ ''[ns.a ~ ns.b] }}",
            "{% set d = {'a': '__cl', 'b': 'ass__'} %}{{ ''[d.a ~ d.b] }}",
            "{% macro m(a='__cl', b='ass__') %}{{ ''[a ~ b] }}{% endmacro %}",
            "{% for a, b in [('__cl', 'ass__')] %}{{ ''[a ~ b] }}{% endfor %}",
        ],
    )
    def test_blocks_namespace_dict_macro_and_const_loop_dunder_folding(self, tpl: str) -> None:
        findings = analyze_chat_template(tpl)
        rids = {f.rule_id for f in findings}
        assert rids & {"TPL-SSTI-001", "TPL-SSTI-003"}, (
            f"Expected SSTI finding for {tpl!r}, got {findings}"
        )


class TestConstantFolderAndMethodGlobalBypasses:
    @pytest.mark.parametrize(
        "tpl",
        [
            "{{ ''['{0}{1}'.format('__cl', 'ass__')] }}",
            "{{ ''['___class__'|replace('_', '', 1)] }}",
            "{{ ''['__cl'|safe ~ 'ass__'] }}",
            "{{ ''['__cl'|default('x') ~ 'ass__'] }}",
            "{{ ''['__class__x'[0:10-1]] }}",
            "{{ ''['__class__xxx'.rstrip('x')] }}",
            "{{ ''['__CLASS__'.swapcase()] }}",
            "{{ ''['__class__,ok'.split(',')[0]] }}",
        ],
    )
    def test_blocks_constant_folder_evasion_expressions(self, tpl: str) -> None:
        findings = analyze_chat_template(tpl)
        rids = {f.rule_id for f in findings}
        assert rids & {"TPL-SSTI-001", "TPL-SSTI-003"}, (
            f"Expected SSTI finding for {tpl!r}, got {findings}"
        )

    @pytest.mark.parametrize(
        "tpl",
        [
            "{{ loader.load_module('os') }}",
            "{{ mod.import_module('os') }}",
            "{{ url_for }}",
            "{{ get_flashed_messages() }}",
        ],
    )
    def test_blocks_extended_exec_methods_and_ssti_globals(self, tpl: str) -> None:
        findings = analyze_chat_template(tpl)
        assert any(f.rule_id == "TPL-SSTI-002" for f in findings), (
            f"Expected TPL-SSTI-002 for {tpl!r}, got {findings}"
        )


class TestBenignChatTemplateControls:
    @pytest.mark.parametrize(
        "tpl",
        [
            (
                "{% set ns = namespace(found=false) %}"
                "{% for m in messages %}{% if m.role == 'system' %}{% set ns.found = true %}{% endif %}"
                "{{ m.content }}{% endfor %}"
            ),
            "{{ messages | selectattr('role', 'equalto', 'user') | map(attribute='content') | join('\\n') }}",
            "{{ messages | sort(attribute='role') | list }}",
            "{{ messages | join(', ', attribute='role') }}",
            "{{ 'Hello {0}'.format(user_name) }}",
        ],
    )
    def test_zero_false_positives_on_legitimate_hf_chat_templates(self, tpl: str) -> None:
        findings = analyze_chat_template(tpl)
        assert findings == [], f"False positive on benign template {tpl!r}: {findings}"

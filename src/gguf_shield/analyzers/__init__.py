"""Static Jinja2 `chat_template` AST security analyzer (zero execution)."""
from __future__ import annotations

from gguf_shield.analyzers.template_ast import analyze_chat_template

__all__ = ["analyze_chat_template"]

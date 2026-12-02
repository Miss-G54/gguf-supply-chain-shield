"""Zero-copy binary format inspectors for GGUF v2/v3 and Safetensors."""
from __future__ import annotations

from gguf_shield.formats.gguf_parser import inspect_gguf
from gguf_shield.formats.safetensors_parser import inspect_safetensors

__all__ = ["inspect_gguf", "inspect_safetensors"]

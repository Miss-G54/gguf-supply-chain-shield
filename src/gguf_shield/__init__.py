"""GGUF Supply-Chain Shield: static scanner, zero-egress behavioral sandbox, weight/logit fingerprinter & SPDX 3.0.1 SBOM generator."""
from __future__ import annotations

from gguf_shield.axioms import VerdictAxiom, derive_gguf_axioms

__version__ = "0.17.0"
__all__ = ["VerdictAxiom", "__version__", "derive_gguf_axioms"]

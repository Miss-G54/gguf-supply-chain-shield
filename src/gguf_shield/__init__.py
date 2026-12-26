"""GGUF Supply-Chain Shield: static scanner, zero-egress behavioral sandbox, weight/logit fingerprinter & SPDX 3.0.1 SBOM generator."""
from __future__ import annotations

from gguf_shield.axioms import VerdictAxiom, derive_gguf_axioms
from gguf_shield.rule_catalog import RULE_FAMILY_CATALOG, RuleFamilySpec, list_rule_families

__version__ = "0.25.0"
__all__ = [
    "RULE_FAMILY_CATALOG",
    "RuleFamilySpec",
    "VerdictAxiom",
    "__version__",
    "derive_gguf_axioms",
    "list_rule_families",
]

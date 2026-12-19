"""Explicit unchecked assumptions (`verdict.axioms`) for GGUF Supply-Chain Shield reports.

Inspired by `anthropics/rattle` axiom accounting: surfaces what a static PASS verdict did NOT
verify (dynamic behavioral probing, SHA-256 verification, publisher vs behavior, sharded siblings).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class VerdictAxiom:
    """Single unchecked assumption underlying a scan verdict."""

    axiom_id: str
    scope: str  # "behavior", "integrity", "provenance", "coverage", "policy"
    summary: str
    remediation: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "axiom_id": self.axiom_id,
            "scope": self.scope,
            "summary": self.summary,
            "remediation": self.remediation,
        }


def derive_gguf_axioms(
    report: Any,
    *,
    hash_verified: bool = False,
    dynamic_probed: bool = False,
) -> tuple[VerdictAxiom, ...]:
    """Derive explicit unchecked assumptions for a `ScanReport`."""
    axioms: list[VerdictAxiom] = []

    if not dynamic_probed:
        axioms.append(
            VerdictAxiom(
                axiom_id="AXIOM-GGUF-BEHAVIOR-UNPROBED",
                scope="behavior",
                summary="Static scan only; runtime sleeper triggers and tool deception were not probed.",
                remediation="Run `gguf-shield probe` inside a zero-egress sandbox before granting tools.",
            )
        )

    if not hash_verified:
        axioms.append(
            VerdictAxiom(
                axiom_id="AXIOM-GGUF-HASH-UNVERIFIED",
                scope="integrity",
                summary="File SHA-256 was not verified against an expected digest or Hugging Face LFS hash.",
                remediation="Pass `--expected-sha256`, `--hash-manifest`, or `--fetch-hf-sha256`.",
            )
        )

    prov = getattr(report, "provenance", None)
    if prov is None:
        axioms.append(
            VerdictAxiom(
                axiom_id="AXIOM-GGUF-PROVENANCE-ABSENT",
                scope="provenance",
                summary="No repository provenance reference was supplied or present in metadata.",
                remediation="Pass `--verify-repo <org/repo>` to check publisher registry and typosquats.",
            )
        )
    elif getattr(prov, "trusted", False):
        axioms.append(
            VerdictAxiom(
                axiom_id="AXIOM-GGUF-ORIGIN-NOT-BEHAVIOR",
                scope="provenance",
                summary="Trusted publisher registry verifies origin only, not weight behavioral safety.",
                remediation="Treat weights as zero-trust and enforce runtime egress isolation.",
            )
        )

    fmt = getattr(report, "format_report", None)
    if fmt is not None:
        if getattr(fmt, "tensor_count", 0) > 0:
            axioms.append(
                VerdictAxiom(
                    axiom_id="AXIOM-GGUF-WEIGHTS-ZERO-COPY",
                    scope="coverage",
                    summary="Zero-copy parser audited headers/bounds/templates only; raw weights unread.",
                    remediation="Pair with `gguf-shield fingerprint` to detect silent weight drift.",
                )
            )
        if getattr(fmt, "is_sharded", False) and (getattr(fmt, "split_count", 1) or 1) > 1:
            axioms.append(
                VerdictAxiom(
                    axiom_id="AXIOM-GGUF-SHARD-PARTIAL",
                    scope="coverage",
                    summary=f"Single shard scanned ({fmt.split_no}/{fmt.split_count}); sibling shards unchecked.",
                    remediation="Scan the full model directory or all shards with a lockfile.",
                )
            )
        if any(not getattr(t, "known_dtype", True) for t in getattr(fmt, "tensors", [])):
            axioms.append(
                VerdictAxiom(
                    axiom_id="AXIOM-GGUF-UNKNOWN-DTYPE",
                    scope="coverage",
                    summary="Unknown tensor dtype prevented exact byte-bound proof for one or more tensors.",
                    remediation="Upgrade gguf-shield dtype table or inspect tensor layout manually.",
                )
            )

    if not getattr(report, "strict", False):
        medium_count = sum(
            1 for f in getattr(report, "findings", []) if getattr(f.severity, "value", "") == "MEDIUM"
        )
        if medium_count > 0:
            axioms.append(
                VerdictAxiom(
                    axiom_id="AXIOM-GGUF-MEDIUMS-WAIVED",
                    scope="policy",
                    summary=f"Non-strict mode allowed {medium_count} MEDIUM finding(s) under PASS verdict.",
                    remediation="Re-run with `--strict` to fail on MEDIUM findings.",
                )
            )

    return tuple(axioms)

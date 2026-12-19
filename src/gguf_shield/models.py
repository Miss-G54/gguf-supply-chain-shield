"""Core data models for GGUF Supply-Chain Shield."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from gguf_shield.axioms import VerdictAxiom, derive_gguf_axioms


class Severity(str, Enum):
    """Normalized finding severity levels mapped to CLI exit codes and SARIF."""

    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    INFO = "INFO"

    @property
    def rank(self) -> int:
        return {
            Severity.INFO: 0,
            Severity.LOW: 1,
            Severity.MEDIUM: 2,
            Severity.HIGH: 3,
            Severity.CRITICAL: 4,
        }[self]


@dataclass(frozen=True)
class Finding:
    """Single deterministic security or structural finding."""

    rule_id: str
    severity: Severity
    category: str
    title: str
    message: str
    location: str = ""
    evidence: str = ""
    remediation: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity.value,
            "category": self.category,
            "title": self.title,
            "message": self.message,
            "location": self.location,
            "evidence": self.evidence,
            "remediation": self.remediation,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class TensorInfo:
    """Parsed tensor entry without loading tensor weight bytes into memory."""

    name: str
    dimensions: tuple[int, ...]
    dtype: str
    offset: int
    nbytes: int | None
    known_dtype: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dimensions": list(self.dimensions),
            "dtype": self.dtype,
            "offset": self.offset,
            "nbytes": self.nbytes,
            "known_dtype": self.known_dtype,
        }


@dataclass
class FormatReport:
    """Zero-copy structural inspection result for a GGUF or Safetensors file."""

    path: str
    file_format: str
    format_version: str
    file_size: int
    header_end: int
    tensor_data_start: int
    declared_data_end: int
    trailing_bytes: int
    alignment: int = 32
    tensor_count: int = 0
    metadata_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    tensors: list[TensorInfo] = field(default_factory=list)
    chat_templates: dict[str, str] = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)
    is_sharded: bool = False
    split_no: int | None = None
    split_count: int | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "file_format": self.file_format,
            "format_version": self.format_version,
            "file_size": self.file_size,
            "header_end": self.header_end,
            "tensor_data_start": self.tensor_data_start,
            "declared_data_end": self.declared_data_end,
            "trailing_bytes": self.trailing_bytes,
            "alignment": self.alignment,
            "tensor_count": self.tensor_count,
            "metadata_count": self.metadata_count,
            "is_sharded": self.is_sharded,
            "split_no": self.split_no,
            "split_count": self.split_count,
            "chat_template_keys": sorted(self.chat_templates.keys()),
        }


@dataclass
class ProvenanceResult:
    """Result of verifying a publisher/repository identifier against the CC0 registry."""

    input_ref: str
    normalized_repo: str
    publisher: str
    verdict: str  # TRUSTED, BLOCKED, WARNING, UNVERIFIED
    trusted: bool
    blocked: bool
    matched_trusted_target: str = ""
    edit_distance: int | None = None
    findings: list[Finding] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_ref": self.input_ref,
            "normalized_repo": self.normalized_repo,
            "publisher": self.publisher,
            "verdict": self.verdict,
            "trusted": self.trusted,
            "blocked": self.blocked,
            "matched_trusted_target": self.matched_trusted_target,
            "edit_distance": self.edit_distance,
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass
class ScanReport:
    """Aggregated security scan report for a model artifact."""

    target: str
    format_report: FormatReport | None = None
    provenance: ProvenanceResult | None = None
    findings: list[Finding] = field(default_factory=list)
    strict: bool = False
    hash_verified: bool = False
    dynamic_probed: bool = False

    @property
    def max_severity(self) -> Severity:
        if not self.findings:
            return Severity.INFO
        return max((f.severity for f in self.findings), key=lambda s: s.rank)

    @property
    def passed(self) -> bool:
        threshold = Severity.MEDIUM if self.strict else Severity.HIGH
        return all(f.severity.rank < threshold.rank for f in self.findings)

    @property
    def unchecked_assumptions(self) -> tuple[VerdictAxiom, ...]:
        return derive_gguf_axioms(
            self,
            hash_verified=self.hash_verified,
            dynamic_probed=self.dynamic_probed,
        )

    def to_dict(self) -> dict[str, Any]:
        axioms = self.unchecked_assumptions
        return {
            "target": self.target,
            "passed": self.passed,
            "strict": self.strict,
            "max_severity": self.max_severity.value,
            "finding_count": len(self.findings),
            "format": self.format_report.to_summary_dict() if self.format_report else None,
            "provenance": self.provenance.to_dict() if self.provenance else None,
            "findings": [f.to_dict() for f in self.findings],
            "axiom_count": len(axioms),
            "unchecked_assumptions": [a.to_dict() for a in axioms],
        }

"""SARIF 2.1.0 serializer for native GitHub Code Scanning / CI integration."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from gguf_shield import __version__
from gguf_shield.models import ScanReport, Severity

SARIF_SCHEMA_URL = "https://json.schemastore.org/sarif-2.1.0.json"
TOOL_INFO_URI = "https://github.com/Miss-G54/gguf-supply-chain-shield"


def _severity_to_sarif_level(severity: Severity) -> str:
    if severity in (Severity.CRITICAL, Severity.HIGH):
        return "error"
    if severity == Severity.MEDIUM:
        return "warning"
    return "note"


def _severity_to_security_score(severity: Severity) -> str:
    return {
        Severity.CRITICAL: "9.5",
        Severity.HIGH: "7.8",
        Severity.MEDIUM: "5.3",
        Severity.LOW: "3.1",
        Severity.INFO: "1.0",
    }[severity]


def report_to_sarif(report: ScanReport) -> dict[str, Any]:
    """Convert a ScanReport into a valid SARIF 2.1.0 JSON document."""
    artifact_uri = Path(report.target).name
    rules_by_id: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []

    for finding in report.findings:
        level = _severity_to_sarif_level(finding.severity)
        if finding.rule_id not in rules_by_id:
            rules_by_id[finding.rule_id] = {
                "id": finding.rule_id,
                "name": finding.rule_id.replace("-", ""),
                "shortDescription": {"text": finding.title},
                "fullDescription": {"text": finding.remediation or finding.message},
                "defaultConfiguration": {"level": level},
                "properties": {
                    "tags": ["security", "ai-supply-chain", finding.category],
                    "security-severity": _severity_to_security_score(finding.severity),
                },
            }

        loc_entry: dict[str, Any] = {
            "physicalLocation": {
                "artifactLocation": {"uri": artifact_uri},
                "region": {"startLine": 1},
            },
            "logicalLocations": [
                {
                    "name": finding.location or artifact_uri,
                    "kind": finding.category,
                }
            ],
        }

        result_entry: dict[str, Any] = {
            "ruleId": finding.rule_id,
            "level": level,
            "message": {"text": finding.message},
            "locations": [loc_entry],
            "properties": {
                "severity": finding.severity.value,
                "category": finding.category,
                "evidence": finding.evidence,
            },
        }
        results.append(result_entry)

    return {
        "$schema": SARIF_SCHEMA_URL,
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "gguf-supply-chain-shield",
                        "version": __version__,
                        "informationUri": TOOL_INFO_URI,
                        "rules": list(rules_by_id.values()),
                    }
                },
                "artifacts": [
                    {
                        "location": {"uri": artifact_uri},
                    }
                ],
                "results": results,
            }
        ],
    }

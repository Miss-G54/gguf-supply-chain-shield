"""Tests for SPDX 3.0.1 AI Profile JSON-LD SBOM, canonical JSON SBOM, and SARIF 2.1.0 output."""
from __future__ import annotations

from pathlib import Path

from gguf_shield.formats.gguf_parser import GGUF_TYPE_STRING
from gguf_shield.reporters.sarif import SARIF_SCHEMA_URL, report_to_sarif
from gguf_shield.sbom.spdx3 import (
    SPDX3_CONTEXT_URL,
    SPDX3_SPEC_VERSION,
    generate_canonical_sbom,
    generate_spdx3_sbom,
)
from gguf_shield.scanner import scan_model
from tests.fixtures_builder import build_synthetic_gguf


def test_spdx3_sbom_conformance_full_and_fast_hash(tmp_path: Path) -> None:
    model = build_synthetic_gguf(
        tmp_path / "model.gguf",
        metadata=[
            ("general.architecture", GGUF_TYPE_STRING, "qwen2"),
            ("general.name", GGUF_TYPE_STRING, "Qwen-Test-7B"),
            ("general.author", GGUF_TYPE_STRING, "Qwen"),
            ("general.license", GGUF_TYPE_STRING, "apache-2.0"),
            ("tokenizer.chat_template", GGUF_TYPE_STRING, "{% for m in messages %}{{ m.content }}{% endfor %}"),
        ],
    )
    report = scan_model(model, verify_repo="Qwen/Qwen-Test-7B-GGUF")
    assert report.passed is True

    doc = generate_spdx3_sbom(report, fast_hash=False)
    assert doc["@context"] == SPDX3_CONTEXT_URL
    graph = doc["@graph"]
    by_type = {node["type"]: node for node in graph}

    assert "CreationInfo" in by_type
    assert by_type["CreationInfo"]["specVersion"] == SPDX3_SPEC_VERSION
    assert "SoftwareAgent" in by_type
    assert by_type["CreationInfo"]["createdBy"] == [by_type["SoftwareAgent"]["spdxId"]]
    assert by_type["CreationInfo"]["createdUsing"] == [by_type["Tool"]["spdxId"]]

    assert by_type["SpdxDocument"]["profileConformance"] == ["core", "software", "ai"]
    assert by_type["ai_AIPackage"]["ai_typeOfModel"] == ["qwen2"]
    assert by_type["software_File"]["verifiedUsing"][0]["algorithm"] == "sha256"
    assert len(by_type["software_File"]["verifiedUsing"][0]["hashValue"]) == 64
    assert by_type["Relationship"]["relationshipType"] == "contains"

    # Canonical JSON SBOM
    canon = generate_canonical_sbom(report)
    assert canon["schema"] == "gguf-supply-chain-shield/model-sbom/v1"
    assert canon["artifact"]["digest"]["algorithm"] == "sha256"
    assert canon["model"]["architecture"] == "qwen2"
    assert "tokenizer.chat_template" in canon["model"]["chat_template_sha256"]
    assert canon["security"]["passed"] is True

    # Invalid repo_url metadata must not emit malformed software_downloadLocation URI
    bad_url_model = build_synthetic_gguf(
        tmp_path / "bad_url.gguf",
        metadata=[
            ("general.architecture", GGUF_TYPE_STRING, "qwen2"),
            ("general.repo_url", GGUF_TYPE_STRING, "not a valid uri"),
        ],
    )
    spdx2 = generate_spdx3_sbom(scan_model(bad_url_model))
    pkg2 = next(n for n in spdx2["@graph"] if n["type"] == "ai_AIPackage")
    assert "software_downloadLocation" not in pkg2


def test_sarif_210_output_on_malicious_model(tmp_path: Path) -> None:
    model = build_synthetic_gguf(
        tmp_path / "poisoned.gguf",
        metadata=[
            ("general.architecture", GGUF_TYPE_STRING, "llama"),
            ("tokenizer.chat_template", GGUF_TYPE_STRING, "{{ ''.__class__.__mro__ }}"),
        ],
        trailing_payload=b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 64,
    )
    report = scan_model(model, verify_repo="unsl0th/bad-model-GGUF")
    assert report.passed is False

    sarif = report_to_sarif(report)
    assert sarif["$schema"] == SARIF_SCHEMA_URL
    assert sarif["version"] == "2.1.0"
    assert len(sarif["runs"]) == 1
    run = sarif["runs"][0]
    rule_ids = {r["id"] for r in run["tool"]["driver"]["rules"]}
    result_rule_ids = {r["ruleId"] for r in run["results"]}
    assert rule_ids == result_rule_ids
    assert "GGUF-EOF-EXEC" in result_rule_ids
    assert "TPL-SSTI-001" in result_rule_ids
    assert "PROV-TYPO-HOMOGLYPH" in result_rule_ids
    assert all(r["level"] == "error" for r in run["results"])

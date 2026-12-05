"""Tests for pinned SHA-256 manifest verification, scanner format detection, SARIF levels, and CLI."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from gguf_shield.cli import main
from gguf_shield.formats.gguf_parser import GGUF_TYPE_STRING
from gguf_shield.models import Finding, ScanReport, Severity
from gguf_shield.reporters.sarif import report_to_sarif
from gguf_shield.scanner import detect_format, inspect_model_file, scan_model
from tests.fixtures_builder import build_synthetic_gguf, build_synthetic_safetensors


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_expected_sha256_match_and_prefix_normalization(tmp_path: Path) -> None:
    model = build_synthetic_gguf(tmp_path / "clean.gguf")
    digest = _sha256_file(model)

    rep_plain = scan_model(model, expected_sha256=digest)
    assert rep_plain.passed is True
    assert any(f.rule_id == "PROV-HASH-000" and f.severity == Severity.INFO for f in rep_plain.findings)

    rep_prefixed = scan_model(model, expected_sha256=f"sha256:{digest.upper()}", strict=True)
    assert rep_prefixed.passed is True
    hash_findings = [f for f in rep_prefixed.findings if f.rule_id == "PROV-HASH-000"]
    assert len(hash_findings) == 1
    assert hash_findings[0].metadata["actual_sha256"] == digest


def test_expected_sha256_mismatch_fails_critical(tmp_path: Path) -> None:
    model = build_synthetic_gguf(tmp_path / "tampered.gguf")
    wrong = "0" * 64

    report = scan_model(model, expected_sha256=wrong)
    assert report.passed is False
    bad = [f for f in report.findings if f.rule_id == "PROV-HASH-001"]
    assert len(bad) == 1
    assert bad[0].severity == Severity.CRITICAL
    assert bad[0].metadata["expected_sha256"] == wrong
    assert bad[0].metadata["actual_sha256"] == _sha256_file(model)


def test_invalid_sha256_or_conflicting_manifest_raises(tmp_path: Path) -> None:
    model = build_synthetic_gguf(tmp_path / "m.gguf")
    digest = _sha256_file(model)
    manifest = tmp_path / "SHA256SUMS"
    manifest.write_text(f"{digest}  m.gguf\n", encoding="utf-8")

    with pytest.raises(ValueError, match="SHA-256"):
        scan_model(model, expected_sha256="not-a-hex-digest")

    with pytest.raises(ValueError, match="Conflicting"):
        scan_model(model, expected_sha256="a" * 64, hash_manifest=manifest)


def test_hash_manifest_gnu_sha256sums_and_json_formats(tmp_path: Path) -> None:
    model = build_synthetic_gguf(tmp_path / "target.gguf")
    digest = _sha256_file(model)

    sums = tmp_path / "SHA256SUMS"
    sums.write_text(
        f"# release checksums\n{'f' * 64}  other.gguf\n{digest.upper()} *subdir/target.gguf\n",
        encoding="utf-8",
    )
    rep_gnu = scan_model(model, hash_manifest=sums)
    assert rep_gnu.passed is True
    assert any(f.rule_id == "PROV-HASH-000" for f in rep_gnu.findings)

    json_nested = tmp_path / "lock.json"
    json_nested.write_text(json.dumps({"files": {"target.gguf": f"sha256:{digest}"}}), encoding="utf-8")
    rep_json = scan_model(model, hash_manifest=json_nested)
    assert rep_json.passed is True

    json_flat = tmp_path / "flat.json"
    json_flat.write_text(json.dumps({"target.gguf": "b" * 64}), encoding="utf-8")
    rep_bad = scan_model(model, hash_manifest=json_flat)
    assert rep_bad.passed is False
    assert any(f.rule_id == "PROV-HASH-001" for f in rep_bad.findings)

    missing_manifest = tmp_path / "missing.txt"
    missing_manifest.write_text(f"{'c' * 64}  unrelated.gguf\n", encoding="utf-8")
    with pytest.raises(ValueError, match="target.gguf"):
        scan_model(model, hash_manifest=missing_manifest)


def test_scanner_format_detection_and_lineage_branches(tmp_path: Path) -> None:
    fake_gguf = tmp_path / "bad_header.gguf"
    fake_gguf.write_bytes(b"NOPE" + b"\x00" * 16)
    assert detect_format(fake_gguf) == "gguf"

    st_ext = build_synthetic_safetensors(tmp_path / "weights.safetensors")
    assert detect_format(st_ext) == "safetensors"
    fmt = inspect_model_file(st_ext)
    assert fmt.file_format == "safetensors"

    st_no_ext = build_synthetic_safetensors(tmp_path / "weights_blob")
    assert detect_format(st_no_ext) == "safetensors"

    unknown = tmp_path / "random.bin"
    unknown.write_bytes(b"RANDOM_BYTES_123456")
    with pytest.raises(ValueError, match="Unrecognized model format"):
        detect_format(unknown)

    with pytest.raises(FileNotFoundError):
        inspect_model_file(tmp_path / "does_not_exist.gguf")

    lineage_model = build_synthetic_gguf(
        tmp_path / "lineage.gguf",
        metadata=[
            ("general.architecture", GGUF_TYPE_STRING, "llama"),
            ("general.url", GGUF_TYPE_STRING, "https://huggingface.co/Qwen/Qwen2.5-7B"),
            ("general.base_model.0.repo_url", GGUF_TYPE_STRING, "https://huggingface.co/mir2k/trojan-base"),
        ],
    )
    rep = scan_model(lineage_model, verify_repo="Qwen/Qwen2.5-7B")
    assert rep.passed is False
    assert any(f.rule_id == "PROV-IOC-ACTOR" and f.evidence == "mir2k" for f in rep.findings)


def test_sarif_medium_low_info_severity_mapping() -> None:
    rep = ScanReport(
        target="/tmp/example.gguf",
        findings=[
            Finding("TST-MED", Severity.MEDIUM, "template", "Med", "Medium issue", location="tok"),
            Finding("TST-LOW", Severity.LOW, "binary_eof", "Low", "Low issue", location="eof"),
            Finding("TST-INF", Severity.INFO, "provenance", "Info", "Verified hash", location="file:a.gguf"),
        ],
    )
    sarif = report_to_sarif(rep)
    assert sarif["version"] == "2.1.0"
    results = sarif["runs"][0]["results"]
    assert [r["level"] for r in results] == ["warning", "note", "note"]
    rules = {r["id"]: r for r in sarif["runs"][0]["tool"]["driver"]["rules"]}
    assert rules["TST-MED"]["properties"]["security-severity"] == "5.3"
    assert rules["TST-LOW"]["properties"]["security-severity"] == "3.1"
    assert rules["TST-INF"]["properties"]["security-severity"] == "1.0"


def test_cli_scan_sha256_sarif_json_inspect_and_sbom(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    model = build_synthetic_gguf(tmp_path / "cli_model.gguf")
    digest = _sha256_file(model)
    out_sarif = tmp_path / "out.sarif"
    out_sbom = tmp_path / "sbom.json"

    assert main(["scan", str(model), "--expected-sha256", digest, "--format", "sarif", "-o", str(out_sarif)]) == 0
    sarif_doc = json.loads(out_sarif.read_text(encoding="utf-8"))
    assert sarif_doc["runs"][0]["results"][0]["ruleId"] == "PROV-HASH-000"

    assert main(["scan", str(model), "--expected-sha256", "d" * 64, "--format", "json"]) == 1
    scan_json = json.loads(capsys.readouterr().out)
    assert scan_json["passed"] is False

    assert main(["scan", str(model), "--expected-sha256", "badhex"]) == 2
    assert "Invalid SHA-256" in capsys.readouterr().err

    assert main(["sbom", str(model), "--format", "json", "-o", str(out_sbom)]) == 0
    sbom_doc = json.loads(out_sbom.read_text(encoding="utf-8"))
    assert sbom_doc["artifact"]["format"] == "gguf"
    assert sbom_doc["artifact"]["digest"]["value"] == digest

    bsd_manifest = tmp_path / "BSD_SUMS"
    bsd_manifest.write_text(f"SHA256 ({model.name}) = {digest}\n", encoding="utf-8")
    assert main(["scan", str(model), "--hash-manifest", str(bsd_manifest)]) == 0

    assert main(["inspect", str(model)]) == 0
    assert "Format: GGUF" in capsys.readouterr().out

    assert main(["verify-repo", "unsl0th/Llama-3-8B"]) == 1
    assert "[BLOCKED]" in capsys.readouterr().out

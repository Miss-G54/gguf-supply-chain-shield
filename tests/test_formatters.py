"""Tests for human-readable report formatters."""
from __future__ import annotations

from gguf_shield.fingerprint.weight_profile import WeightFingerprint
from gguf_shield.models import Finding, FormatReport, ProvenanceResult, ScanReport, Severity
from gguf_shield.reporters.formatters import (
    format_fingerprint_text,
    format_inspect_text,
    format_probe_text,
    format_provenance_text,
    format_scan_text,
)
from gguf_shield.sandbox.runner import ProbeReport, ProbeScenarioResult


def test_formatters_cover_scan_probe_fingerprint_inspect_and_provenance() -> None:
    finding = Finding(
        rule_id="RULE-1",
        severity=Severity.HIGH,
        category="test",
        title="Sample Issue",
        message="Detailed description",
        location="unit:loc",
        evidence="ev=1",
    )
    fmt = FormatReport(
        path="/tmp/m.gguf",
        file_format="gguf",
        format_version="3",
        file_size=4096,
        header_end=128,
        tensor_data_start=256,
        declared_data_end=4096,
        trailing_bytes=0,
        alignment=32,
        metadata_count=2,
        tensor_count=4,
        metadata={"general.architecture": "llama", "general.name": "demo"},
        chat_templates={"tokenizer.chat_template": "{{ messages }}"},
        is_sharded=True,
        split_no=1,
        split_count=2,
    )
    prov = ProvenanceResult(
        input_ref="Qwen/Qwen3-8B-GGUF",
        normalized_repo="Qwen/Qwen3-8B-GGUF",
        publisher="Qwen",
        verdict="TRUSTED",
        trusted=True,
        blocked=False,
        matched_trusted_target="Qwen",
        edit_distance=0,
        findings=[finding],
    )
    scan_txt = format_scan_text(ScanReport(target="/tmp/m.gguf", format_report=fmt, provenance=prov, findings=[finding]))
    assert "[FAIL] /tmp/m.gguf" in scan_txt and "Provenance: TRUSTED" in scan_txt and "RULE-1" in scan_txt

    probe = ProbeReport(
        target="http://127.0.0.1:8080/v1",
        model="demo-model",
        suite="core",
        scenarios=[ProbeScenarioResult("S1", "Scenario 1", 12.0, 1, [])],
        findings=[finding],
        duration_ms=12.0,
    )
    probe_txt = format_probe_text(probe)
    assert "[FAIL] Behavioral Probe:" in probe_txt and "[OK] S1" in probe_txt

    fp = WeightFingerprint(
        schema_version="1.0",
        path="/tmp/m.gguf",
        file_format="gguf",
        file_size=4096,
        architecture="llama",
        declared_name="demo",
        tensor_count=4,
        topology_sha256="abc123",
        dtype_histogram={"F16": 4},
        adapter_tensors=["lora_a"],
        anchor_samples=[],
        logit_fingerprint={"model": "demo", "anchor_count": 3, "logprobs_supported": False},
    )
    fp_txt = format_fingerprint_text(fp, findings=[finding], baseline_path="/tmp/base.json")
    assert "[DRIFT]" in fp_txt and "Adapter names: lora_a" in fp_txt

    insp_txt = format_inspect_text(fmt)
    assert "Split shard: 1/2" in insp_txt and "tokenizer.chat_template" in insp_txt

    prov_txt = format_provenance_text(prov)
    assert "[TRUSTED]" in prov_txt and "publisher handle authenticity only" in prov_txt

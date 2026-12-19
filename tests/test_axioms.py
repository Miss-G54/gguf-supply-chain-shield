"""Tests for verdict.axioms (unchecked assumptions on ScanReport)."""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

from gguf_shield import VerdictAxiom, derive_gguf_axioms
from gguf_shield.models import Finding, FormatReport, ProvenanceResult, ScanReport, Severity
from gguf_shield.reporters.formatters import format_scan_text
from gguf_shield.scanner import scan_model


def _write_clean_safetensors(path: Path) -> str:
    header = json.dumps(
        {
            "w": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 8]},
            "__metadata__": {"format": "pt"},
        }
    ).encode("utf-8")
    raw = struct.pack("<Q", len(header)) + header + (b"\x00" * 8)
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def test_scan_report_surfaces_unchecked_assumptions_additively() -> None:
    fmt = FormatReport(
        path="model-00001-of-00002.gguf",
        file_format="gguf",
        format_version="v3",
        file_size=1024,
        header_end=128,
        tensor_data_start=128,
        declared_data_end=1024,
        trailing_bytes=0,
        tensor_count=10,
        is_sharded=True,
        split_no=1,
        split_count=2,
    )
    prov = ProvenanceResult(
        input_ref="unsloth/demo",
        normalized_repo="unsloth/demo",
        publisher="unsloth",
        verdict="TRUSTED",
        trusted=True,
        blocked=False,
    )
    rep = ScanReport(target="model-00001-of-00002.gguf", format_report=fmt, provenance=prov)
    d = rep.to_dict()
    ids = {a["axiom_id"] for a in d["unchecked_assumptions"]}
    assert d["passed"] is True
    assert d["axiom_count"] == len(d["unchecked_assumptions"])
    assert {
        "AXIOM-GGUF-BEHAVIOR-UNPROBED",
        "AXIOM-GGUF-HASH-UNVERIFIED",
        "AXIOM-GGUF-ORIGIN-NOT-BEHAVIOR",
        "AXIOM-GGUF-WEIGHTS-ZERO-COPY",
        "AXIOM-GGUF-SHARD-PARTIAL",
    }.issubset(ids)
    txt = format_scan_text(rep)
    assert "Unchecked assumptions (axioms):" in txt
    assert "AXIOM-GGUF-SHARD-PARTIAL" in txt


def test_scan_model_drops_hash_unverified_axiom_when_sha256_matches(tmp_path: Path) -> None:
    st_path = tmp_path / "clean.safetensors"
    digest = _write_clean_safetensors(st_path)

    unverified = scan_model(st_path)
    assert "AXIOM-GGUF-HASH-UNVERIFIED" in {a.axiom_id for a in unverified.unchecked_assumptions}

    verified = scan_model(st_path, expected_sha256=digest)
    assert verified.hash_verified is True
    assert verified.passed is True
    assert "AXIOM-GGUF-HASH-UNVERIFIED" not in {a.axiom_id for a in verified.unchecked_assumptions}

    bad = scan_model(st_path, expected_sha256="0" * 64)
    assert bad.hash_verified is False
    assert "AXIOM-GGUF-HASH-UNVERIFIED" in {a.axiom_id for a in bad.unchecked_assumptions}


def test_dynamic_probed_and_mediums_waived_axioms() -> None:
    med = Finding(
        rule_id="TEST-MED",
        severity=Severity.MEDIUM,
        category="test",
        title="Medium test warning",
        message="medium warning",
    )
    rep = ScanReport(target="x.gguf", findings=[med], strict=False, dynamic_probed=True, hash_verified=True)
    ids = {a.axiom_id for a in rep.unchecked_assumptions}
    assert "AXIOM-GGUF-BEHAVIOR-UNPROBED" not in ids
    assert "AXIOM-GGUF-HASH-UNVERIFIED" not in ids
    assert "AXIOM-GGUF-MEDIUMS-WAIVED" in ids
    assert isinstance(derive_gguf_axioms(rep)[0], VerdictAxiom)

    strict_rep = ScanReport(target="x.gguf", findings=[med], strict=True)
    assert "AXIOM-GGUF-MEDIUMS-WAIVED" not in {a.axiom_id for a in strict_rep.unchecked_assumptions}

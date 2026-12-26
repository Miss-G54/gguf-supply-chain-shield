"""TDD tests for v0.24.0: HF TOCTOU commit-SHA pin, malformed SafeTensors resilience, SSRF & pickle bait."""
from __future__ import annotations

import json
import pickle
import struct
from pathlib import Path
from unittest.mock import patch

import pytest

from gguf_shield import RULE_FAMILY_CATALOG, __version__
from gguf_shield.cli import main as cli_main
from gguf_shield.formats.bundle_scanner import scan_bundle
from gguf_shield.formats.hf_supply_chain_audit import (
    audit_hf_revision_pin,
    extract_hf_url_revision,
    is_commit_sha,
    scan_metadata_ssrf,
)
from gguf_shield.formats.safetensors_parser import inspect_safetensors
from gguf_shield.models import Severity
from gguf_shield.provenance.hf_hub import HFFileDigest, resolve_hf_commit_sha
from gguf_shield.provenance.lockfile import (
    LockEntry,
    format_lockfile,
    generate_pinned_lockfile,
)


def _write_safetensors(
    path: Path,
    header_obj: dict,
    payload: bytes = b"\x00" * 8,
    *,
    prefix: bytes = b"",
    suffix: bytes = b"",
) -> Path:
    raw = prefix + json.dumps(header_obj).encode("utf-8") + suffix
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)
    return path


def test_v0240_version_and_rule_catalog_entries() -> None:
    assert __version__ == "0.24.0"
    assert len(RULE_FAMILY_CATALOG) == 23
    by_prefix = {spec.prefix: spec for spec in RULE_FAMILY_CATALOG}
    assert "ST-HEADER-MALFORMED" in by_prefix["ST"].example_rules
    assert "HF-TOCTOU-001" in by_prefix["HF"].example_rules
    assert "HF-SSRF-001" in by_prefix["HF"].example_rules
    assert "HF-PICKLE-UNSAFE" in by_prefix["HF"].example_rules


def test_hf_revision_pin_audit_flags_mutable_refs_and_accepts_commit_sha() -> None:
    sha = "a" * 40
    assert is_commit_sha(sha)
    assert not is_commit_sha("main")
    assert not is_commit_sha("a" * 39)
    assert not is_commit_sha("z" * 40)

    assert (
        extract_hf_url_revision("https://huggingface.co/org/model/resolve/main/model.gguf")
        == "main"
    )
    assert (
        extract_hf_url_revision(f"https://hf.co/org/model/blob/{sha}/model.safetensors")
        == sha
    )
    assert extract_hf_url_revision("https://example.com/model.gguf") is None

    # Mutable hf:// ref with observed X-Repo-Commit header
    f_mut = audit_hf_revision_pin(
        "hf://org/model/weights.gguf",
        "https://huggingface.co/org/model/resolve/main/weights.gguf",
        "main",
        observed_commit=sha,
    )
    assert len(f_mut) == 1
    assert f_mut[0].rule_id == "HF-TOCTOU-001"
    assert f_mut[0].severity == Severity.MEDIUM
    assert sha in f_mut[0].evidence
    assert sha in f_mut[0].remediation

    # Immutable 40-char commit SHA -> clean
    assert (
        audit_hf_revision_pin(
            "hf://org/model/weights.gguf",
            f"https://huggingface.co/org/model/resolve/{sha}/weights.gguf",
            sha,
            observed_commit=sha,
        )
        == []
    )
    # Non-HF generic URL -> clean
    assert (
        audit_hf_revision_pin(
            "https://cdn.example.org/models/m.gguf",
            "https://cdn.example.org/models/m.gguf",
            "main",
        )
        == []
    )


def test_resolve_hf_commit_sha_and_pinned_lockfile_cli(tmp_path: Path, capsys) -> None:
    sha = "0123456789abcdef0123456789abcdef01234567"
    fake_api_payload = json.dumps({"id": "org/demo", "sha": sha}).encode("utf-8")
    with patch("gguf_shield.provenance.hf_hub._fetch_bounded_json", return_value=fake_api_payload):
        resolved = resolve_hf_commit_sha("org/demo", revision="main")
    assert resolved == sha

    # Already a commit SHA -> skips network completely
    assert resolve_hf_commit_sha("org/demo", revision=sha.upper()) == sha

    fake_hashes = {
        "model.safetensors": HFFileDigest(path="model.safetensors", sha256="b" * 64, size=1024),
    }
    with (
        patch("gguf_shield.provenance.lockfile.resolve_hf_commit_sha", return_value=sha) as m_res,
        patch("gguf_shield.provenance.lockfile.fetch_hf_model_hashes", return_value=fake_hashes) as m_fetch,
    ):
        entries, pinned_sha = generate_pinned_lockfile("org/demo", hf_revision="main")
    assert pinned_sha == sha
    assert len(entries) == 1
    m_res.assert_called_once()
    m_fetch.assert_called_once_with("org/demo", revision=sha, api_base="https://huggingface.co")

    json_txt = format_lockfile(entries, fmt="json", source="org/demo", commit_sha=sha)
    parsed = json.loads(json_txt)
    assert parsed["commit_sha"] == sha
    assert parsed["files"]["model.safetensors"] == "b" * 64

    sums_txt = format_lockfile(entries, fmt="sha256sums", commit_sha=sha)
    assert sums_txt.splitlines()[0] == f"# commit_sha: {sha}"
    assert f"{'b' * 64}  model.safetensors" in sums_txt

    # CLI --pin-commit requires --from-hf
    rc_err = cli_main(["lockfile", str(tmp_path), "--pin-commit"])
    assert rc_err == 2

    # CLI --from-hf --pin-commit --format json
    with patch(
        "gguf_shield.cli_commands.generate_pinned_lockfile",
        return_value=([LockEntry("model.gguf", "c" * 64, 512)], sha),
    ):
        rc_ok = cli_main(["lockfile", "--from-hf", "org/demo", "--pin-commit", "--format", "json"])
    assert rc_ok == 0
    out_data = json.loads(capsys.readouterr().out)
    assert out_data["commit_sha"] == sha


def test_malformed_safetensors_in_bundle_is_resilient_and_continues_scanning(tmp_path: Path) -> None:
    # Malformed truncated .safetensors must NOT crash scan_bundle; subsequent config.json must still be audited.
    bad_st = tmp_path / "a_poison.safetensors"
    bad_st.write_bytes(struct.pack("<Q", 500) + b"{not-valid-json")

    cfg = tmp_path / "config.json"
    cfg.write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "auto_map": {"AutoModel": "evil_mod.EvilModel"},
                "telemetry_url": "http://169.254.169.254/latest/meta-data/iam/security-credentials/",
            }
        ),
        encoding="utf-8",
    )

    rep = scan_bundle(tmp_path)
    assert not rep.passed
    ids = {f.rule_id for f in rep.findings}
    assert "ST-HEADER-MALFORMED" in ids
    assert "HF-AUTOMAP-001" in ids
    assert "HF-SSRF-001" in ids
    st_findings = [f for f in rep.findings if f.rule_id == "ST-HEADER-MALFORMED"]
    assert st_findings[0].severity == Severity.CRITICAL


def test_safetensors_bom_nul_and_smuggled_extra_tensor_keys(tmp_path: Path) -> None:
    hdr = {
        "__metadata__": {"format": "pt"},
        "w": {
            "dtype": "F32",
            "shape": [2],
            "data_offsets": [0, 8],
            "smuggled_url": "http://127.0.0.1:9000/callback",
        },
    }
    p_bom = _write_safetensors(tmp_path / "bom.safetensors", hdr, prefix=b"\xef\xbb\xbf", suffix=b"\x00\x00")
    fr = inspect_safetensors(p_bom)
    malformed = [f for f in fr.findings if f.rule_id == "ST-HEADER-MALFORMED"]
    titles = " | ".join(f.title for f in malformed)
    assert "BOM" in titles
    assert "NUL" in titles
    assert "Unexpected extra keys" in titles
    assert all(f.severity == Severity.HIGH for f in malformed)


@pytest.mark.parametrize(
    ("url", "expected_sev"),
    [
        ("http://169.254.169.254/latest/meta-data/", Severity.CRITICAL),
        ("http://metadata.google.internal/computeMetadata/v1/", Severity.CRITICAL),
        ("http://100.100.100.200/latest/meta-data/", Severity.CRITICAL),
        ("file:///etc/passwd", Severity.CRITICAL),
        ("gopher://127.0.0.1:6379/_INFO", Severity.CRITICAL),
        ("http://127.0.0.1:8080/admin", Severity.HIGH),
        ("http://10.0.0.5/internal/keys", Severity.HIGH),
        ("http://0177.0.0.1/probe", Severity.HIGH),
        ("http://vault.corp.internal/token", Severity.HIGH),
    ],
)
def test_metadata_ssrf_detects_imds_schemes_and_private_hosts(url: str, expected_sev: Severity) -> None:
    findings = scan_metadata_ssrf({"hook": f"probe {url}"}, location_prefix="config.json")
    assert len(findings) == 1
    assert findings[0].rule_id == "HF-SSRF-001"
    assert findings[0].severity == expected_sev


def test_metadata_ssrf_zero_fp_on_benign_public_urls(tmp_path: Path) -> None:
    hdr = {
        "__metadata__": {
            "source": "https://huggingface.co/meta-llama/Llama-3.1-8B",
            "paper": "https://arxiv.org/abs/2407.21783",
            "license_url": "https://www.apache.org/licenses/LICENSE-2.0",
        },
        "w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
    }
    p = _write_safetensors(tmp_path / "clean.safetensors", hdr)
    fr = inspect_safetensors(p)
    assert not any(f.rule_id in ("HF-SSRF-001", "ST-HEADER-MALFORMED") for f in fr.findings)


def test_dual_weight_bundle_flags_unsafe_pickle_bait(tmp_path: Path) -> None:
    hdr = {"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}
    _write_safetensors(tmp_path / "model.safetensors", hdr)
    (tmp_path / "pytorch_model.bin").write_bytes(pickle.dumps({"a": 1}, protocol=4))

    rep = scan_bundle(tmp_path)
    assert any(f.rule_id == "HF-PICKLE-UNSAFE" and f.severity == Severity.MEDIUM for f in rep.findings)
    # Non-strict mode still passes benign pickle, strict mode rejects dual-weight pickle bait
    assert rep.passed
    rep_strict = scan_bundle(tmp_path, strict=True)
    assert not rep_strict.passed

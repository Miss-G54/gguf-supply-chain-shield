"""TDD regression tests for v0.18.1 real runtime bugfixes caught by ty 1.5.0."""
from __future__ import annotations

import json
import pickle
import zipfile
from pathlib import Path

from gguf_shield import __version__
from gguf_shield.formats.skops_scanner import inspect_skops
from gguf_shield.formats.tokenizer_scanner import inspect_tokenizer
from gguf_shield.models import Finding
from gguf_shield.provenance.lockfile import format_lockfile, generate_lockfile


class _Exploit:
    def __reduce__(self) -> tuple[object, tuple[str]]:
        import os

        return (os.system, ("echo pwned",))


def test_skops_embedded_pickle_returns_flat_finding_objects(tmp_path: Path) -> None:
    """Bug #1: skops_scanner previously did findings.extend(_scan_pickle_bytes(...)) on a 4-tuple."""
    skops_path = tmp_path / "malicious.skops"
    pkl_bytes = pickle.dumps(_Exploit(), protocol=4)
    with zipfile.ZipFile(skops_path, "w") as zf:
        zf.writestr("schema.json", json.dumps({"__class__": "dict", "__module__": "builtins"}))
        zf.writestr("payload.pkl", pkl_bytes)

    report = inspect_skops(skops_path)
    assert report.findings
    assert all(isinstance(f, Finding) for f in report.findings), (
        f"Corrupt non-Finding items in report.findings: {[type(x).__name__ for x in report.findings]}"
    )
    rule_ids = {f.rule_id for f in report.findings}
    assert "SKOPS-EMBEDDED-001" in rule_ids
    assert any(rid.startswith("PKL-") for rid in rule_ids)


def test_generate_lockfile_stores_real_int_file_size_not_hash_algo(tmp_path: Path) -> None:
    """Bug #2: lockfile.py previously unpacked (digest, 'sha256') into LockEntry.size."""
    weight_file = tmp_path / "mini.gguf"
    payload = b"GGUF" + b"\x00" * 123
    weight_file.write_bytes(payload)

    entries_single = generate_lockfile(weight_file)
    assert len(entries_single) == 1
    assert isinstance(entries_single[0].size, int)
    assert entries_single[0].size == len(payload)

    entries_dir = generate_lockfile(tmp_path)
    assert len(entries_dir) == 1
    assert isinstance(entries_dir[0].size, int)
    assert entries_dir[0].size == len(payload)

    rendered = json.loads(format_lockfile(entries_dir, fmt="json"))
    assert rendered["sizes"]["mini.gguf"] == len(payload)


def test_inspect_tokenizer_format_version_is_str(tmp_path: Path) -> None:
    """Bug #3: inspect_tokenizer previously set FormatReport.format_version=1 (int) instead of str."""
    tok_path = tmp_path / "tokenizer_config.json"
    tok_path.write_text(json.dumps({"bos_token": "<s>", "eos_token": "</s>"}), encoding="utf-8")
    report = inspect_tokenizer(tok_path)
    assert isinstance(report.format_version, str)
    assert __version__ >= "0.18.1"

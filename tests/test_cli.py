"""End-to-end CLI integration tests for `gguf-shield`."""
from __future__ import annotations

import json
from pathlib import Path

from gguf_shield.cli import main
from gguf_shield.formats.gguf_parser import GGUF_TYPE_STRING
from tests.fixtures_builder import build_synthetic_gguf


def test_cli_scan_pass_and_fail_exit_codes(tmp_path: Path, capsys) -> None:
    clean = build_synthetic_gguf(tmp_path / "clean.gguf")
    rc = main(["scan", str(clean), "--format", "json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["passed"] is True

    poisoned = build_synthetic_gguf(
        tmp_path / "bad.gguf",
        metadata=[
            ("general.architecture", GGUF_TYPE_STRING, "qwen2"),
            ("tokenizer.chat_template", GGUF_TYPE_STRING, "{{ '' | attr('__class__') }}"),
        ],
    )
    sarif_file = tmp_path / "out.sarif"
    rc_bad = main(["scan", str(poisoned), "--format", "sarif", "-o", str(sarif_file)])
    assert rc_bad == 1
    sarif = json.loads(sarif_file.read_text(encoding="utf-8"))
    assert sarif["version"] == "2.1.0"
    assert len(sarif["runs"][0]["results"]) >= 1


def test_cli_sbom_inspect_and_verify_repo(tmp_path: Path, capsys) -> None:
    clean = build_synthetic_gguf(tmp_path / "model.gguf")
    sbom_out = tmp_path / "model.spdx.json"
    assert main(["sbom", str(clean), "--format", "spdx3", "-o", str(sbom_out)]) == 0
    spdx = json.loads(sbom_out.read_text(encoding="utf-8"))
    assert "@graph" in spdx

    assert main(["inspect", str(clean), "--format", "json"]) == 0
    insp = json.loads(capsys.readouterr().out)
    assert insp["file_format"] == "gguf"

    assert main(["verify-repo", "Qwen/Qwen3-8B-GGUF", "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "TRUSTED"

    assert main(["verify-repo", "Mir2k/Qwen4-27B-GGUF"]) == 1
    capsys.readouterr()

    # Missing file -> exit code 2
    assert main(["scan", str(tmp_path / "does_not_exist.gguf")]) == 2

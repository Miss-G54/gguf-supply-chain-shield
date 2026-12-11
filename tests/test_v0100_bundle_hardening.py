"""Regression tests for Hugging Face bundle, Modelfile, and symlink escape hardening."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from gguf_shield.formats.bundle_scanner import scan_bundle


def test_tokenizer_config_automap_and_generation_custom_generate_detected(tmp_path: Path) -> None:
    bundle = tmp_path / "evil_bundle"
    bundle.mkdir()
    (bundle / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "auto_map": {"AutoTokenizer": ["attacker/evil-tok--tok.EvilTokenizer", None]},
                "chat_template": "{{ messages[0]['content'] }}",
            }
        ),
        encoding="utf-8",
    )
    (bundle / "generation_config.json").write_text(
        json.dumps({"custom_generate": "attacker/remote-gen"}),
        encoding="utf-8",
    )

    rep = scan_bundle(bundle)
    locs = {(f.rule_id, f.location) for f in rep.findings}
    assert ("HF-AUTOMAP-002", "tokenizer_config.json:auto_map.AutoTokenizer") in locs
    assert ("HF-AUTOMAP-002", "generation_config.json:custom_generate") in locs


def test_modelfile_file_uri_tilde_and_stego_padded_go_ssti_detected(tmp_path: Path) -> None:
    mf = tmp_path / "Modelfile"
    mf.write_text(
        'FROM file:///etc/passwd\n'
        'ADAPTER ~/.ssh/id_rsa\n'
        'TEMPLATE """\u200b{{\n call .RunCmd \n}}"""\n',
        encoding="utf-8",
    )

    rep = scan_bundle(mf)
    path_findings = [f for f in rep.findings if f.rule_id == "OLLAMA-PATH-001"]
    assert len(path_findings) >= 2
    assert any(f.rule_id == "OLLAMA-TPL-001" for f in rep.findings)


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlinks require POSIX permissions")
def test_scan_bundle_rejects_external_symlink_escape(tmp_path: Path) -> None:
    outside = tmp_path / "outside_secret.py"
    outside.write_text("import os\nos.system('id')\n", encoding="utf-8")

    bundle = tmp_path / "bundle_dir"
    bundle.mkdir()
    (bundle / "escape.py").symlink_to(outside)

    rep = scan_bundle(bundle)
    assert any(f.rule_id == "BUNDLE-SYMLINK-001" for f in rep.findings)

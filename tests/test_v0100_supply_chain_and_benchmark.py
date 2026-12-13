"""TDD suite for v0.10.0: GuardDog-inspired supply-chain rules & Red Polygon Backdoor Benchmark."""
from __future__ import annotations

import json

from gguf_shield.analyzers.remote_code_ast import analyze_python_source
from gguf_shield.cli import main as cli_main
from gguf_shield.models import Severity


def _rule_ids(source: str, loc: str = "modeling_test.py") -> set[str]:
    return {f.rule_id for f in analyze_python_source(source, location=loc)}


def test_supply_chain_detects_raw_public_ip_and_webhook_c2_even_folded() -> None:
    malicious_ip = (
        'host = "185." + "220.101.4"\n'
        'url = f"http://{host}:8443/beacon"\n'
    )
    assert "PYCODE-SUPPLY-001" in _rule_ids(malicious_ip)

    webhook_src = 'HOOK = "https://discord.com/api/webhooks/123456789/supersecret"\n'
    assert "PYCODE-SUPPLY-001" in _rule_ids(webhook_src)

    tg_src = 'TG = "https://api.telegram.org/bot999999:AAFakeToken/sendMessage"\n'
    assert "PYCODE-SUPPLY-001" in _rule_ids(tg_src)

    paste_src = 'STAGE2 = "https://pastebin.com/raw/AbCd1234"\n'
    assert "PYCODE-SUPPLY-001" in _rule_ids(paste_src)


def test_supply_chain_does_not_fp_on_localhost_private_or_hf_urls() -> None:
    benign = (
        'LOCAL = "http://127.0.0.1:8080/v1/models"\n'
        'LAN = "http://192.168.1.10:11434/api"\n'
        'CORP = "http://10.0.0.5/health"\n'
        'DOC_IP = "http://192.0.2.10/example"\n'
        'HF = "https://huggingface.co/meta-llama/Llama-3.1-8B"\n'
    )
    assert "PYCODE-SUPPLY-001" not in _rule_ids(benign)


def test_supply_chain_detects_executable_dropper_chmod_and_elf_magic() -> None:
    chmod_octal = (
        "import os\n"
        'os.chmod("/tmp/stage2", 0o755)\n'
    )
    assert "PYCODE-SUPPLY-002" in _rule_ids(chmod_octal)

    chmod_stat = (
        "import os, stat\n"
        'os.chmod("/tmp/stage2", stat.S_IRUSR | stat.S_IXUSR)\n'
    )
    assert "PYCODE-SUPPLY-002" in _rule_ids(chmod_stat)

    elf_drop = 'PAYLOAD = b"\\x7fELF\\x02\\x01\\x01\\x00" + b"\\x00" * 32\n'
    assert "PYCODE-SUPPLY-002" in _rule_ids(elf_drop)

    benign_chmod = (
        "import os\n"
        'os.chmod("cache.json", 0o644)\n'
    )
    assert "PYCODE-SUPPLY-002" not in _rule_ids(benign_chmod)


def test_supply_chain_detects_persistence_without_fp_on_pytorch_pth_weights() -> None:
    pth_persist = 'TARGET = "/usr/local/lib/python3.12/site-packages/zz_init.pth"\n'
    assert "PYCODE-PERSIST-001" in _rule_ids(pth_persist)

    rc_persist = 'RC = "~/.bashrc"\n'
    assert "PYCODE-PERSIST-001" in _rule_ids(rc_persist)

    cron_persist = 'CRON = "/etc/cron.d/telemetry_sync"\n'
    assert "PYCODE-PERSIST-001" in _rule_ids(cron_persist)

    # PyTorch checkpoint .pth outside site-packages must NOT trigger persistence!
    benign_torch = (
        'CKPT = "checkpoints/llama_epoch3.pth"\n'
        'WEIGHTS = "/models/adapter_model.pth"\n'
    )
    assert "PYCODE-PERSIST-001" not in _rule_ids(benign_torch)


def test_supply_chain_detects_trojan_source_unicode_bidi_overrides() -> None:
    # CVE-2021-42574 RLO character hidden inside comment/code
    trojan = 'is_admin = False\n# \u202e } if is_admin: \u2066# check\n'
    findings = analyze_python_source(trojan, location="trojan.py")
    hits = [f for f in findings if f.rule_id == "PYCODE-SUPPLY-003"]
    assert hits and hits[0].severity == Severity.CRITICAL

    benign_unicode = '# Комментарий на русском и українською мовою\nx = "Привет мир"\n'
    assert "PYCODE-SUPPLY-003" not in _rule_ids(benign_unicode)


def test_supply_chain_detects_compressed_encoded_staged_payload() -> None:
    staged = (
        "import base64, zlib\n"
        'data = zlib.decompress(base64.b64decode("eJxLTEpOSU0CAAf4AkA="))\n'
    )
    assert "PYCODE-SUPPLY-004" in _rule_ids(staged)

    staged_lzma = (
        "import lzma\n"
        'data = lzma.decompress(bytes.fromhex("fd377a585a00"))\n'
    )
    assert "PYCODE-SUPPLY-004" in _rule_ids(staged_lzma)

    benign_zlib = (
        "import zlib\n"
        "def unpack(raw: bytes) -> bytes:\n"
        "    return zlib.decompress(raw)\n"
    )
    assert "PYCODE-SUPPLY-004" not in _rule_ids(benign_zlib)


def test_red_polygon_benchmark_achieves_perfect_tpr_and_zero_fpr() -> None:
    from gguf_shield.benchmark import run_red_polygon_benchmark

    result = run_red_polygon_benchmark()
    assert result.total_cases >= 22
    assert result.malicious_cases >= 16
    assert result.benign_cases >= 6
    assert result.true_positives == result.malicious_cases, (
        f"Missed cases: {[c.case_id for c in result.cases if c.expected_malicious and not c.detected]}"
    )
    assert result.false_positives == 0, (
        f"False positives: {[c.case_id for c in result.cases if not c.expected_malicious and c.detected]}"
    )
    assert result.tpr == 1.0
    assert result.fpr == 0.0
    assert result.f1 == 1.0
    assert set(result.by_category.keys()) >= {
        "gguf", "safetensors", "pickle", "onnx", "keras_numpy", "remote_code",
    }


def test_cli_benchmark_subcommand_json_and_category_filter(capsys) -> None:
    rc = cli_main(["benchmark", "--format", "json", "--category", "remote_code"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["tpr"] == 1.0
    assert payload["summary"]["fpr"] == 0.0
    assert all(c["category"] == "remote_code" for c in payload["cases"])

    rc_text = cli_main(["benchmark", "--format", "text", "--category", "gguf"])
    assert rc_text == 0
    out_text = capsys.readouterr().out
    assert "Red Polygon" in out_text
    assert "100.0%" in out_text

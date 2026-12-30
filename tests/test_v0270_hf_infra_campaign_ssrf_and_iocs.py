"""TDD tests for v0.27.0: JFrog Dec 2026 HF LoRA/Space infrastructure campaign IOCs & IMDS SSRF guards."""
from __future__ import annotations

import pytest

from gguf_shield import __version__
from gguf_shield.analyzers.lora_audit import audit_peft_adapter_config
from gguf_shield.analyzers.remote_code_ast import analyze_python_source
from gguf_shield.models import Severity
from gguf_shield.provenance.registry import verify_repository


def test_v0270_version_and_hf_infra_campaign_iocs() -> None:
    assert __version__ == "0.30.0"

    rep_burner = verify_repository("reyaelora7976/lora-probe-01")
    assert any(
        f.rule_id.startswith("PROV-IOC-") and f.severity == Severity.CRITICAL
        for f in rep_burner.findings
    )

    rep_space = verify_repository("introvoyz041/brandkit-site")
    rule_ids = {f.rule_id for f in rep_space.findings}
    assert any(r.startswith("PROV-IOC-") for r in rule_ids)
    assert any(f.severity == Severity.CRITICAL for f in rep_space.findings)


@pytest.mark.parametrize(
    "payload",
    [
        {"description": "http://169.254.169.254/latest/meta-data/iam/security-credentials/"},
        {"notes": "http://[fd00:ec2::254]/latest/meta-data/"},
        {"extra": {"gcp": "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/"}},
        {"callback": "gopher://127.0.0.1:6379/_INFO"},
        {"path_hint": "file:///etc/passwd"},
    ],
)
def test_lora_adapter_metadata_ssrf_blocked(payload: dict) -> None:
    cfg = {
        "base_model_name_or_path": "google/gemma-4-2b",
        "r": 16,
        "lora_alpha": 32,
        **payload,
    }
    findings = audit_peft_adapter_config(cfg, "adapter_config.json")
    assert any(f.rule_id == "LORA-META-SSRF" and f.severity == Severity.CRITICAL for f in findings)


def test_lora_adapter_blocks_reyaelora7976_base_ref_and_zero_fp_clean() -> None:
    bad_cfg = {
        "base_model_name_or_path": "reyaelora7976/test-lora-payload",
        "r": 8,
        "lora_alpha": 16,
    }
    bad_findings = audit_peft_adapter_config(bad_cfg, "adapter_config.json")
    assert any(f.rule_id.startswith("PROV-IOC-") for f in bad_findings)

    clean_cfg = {
        "base_model_name_or_path": "google/gemma-4-2b",
        "peft_type": "LORA",
        "r": 16,
        "lora_alpha": 32,
        "target_modules": ["q_proj", "v_proj"],
        "description": "Clean Russian voice LoRA fine-tune.",
    }
    assert audit_peft_adapter_config(clean_cfg, "adapter_config.json") == []


@pytest.mark.parametrize(
    "src",
    [
        'URL = "http://169.254.169.254/latest/meta-data/iam/security-credentials/"\n',
        'HOST = "http://169.254." + "169.254/latest/meta-data/"\n',
        'GCP = "http://metadata.google.internal/computeMetadata/v1/"\n',
        'ALI = "http://100.100.100.200/latest/meta-data/"\n',
        'IPV6 = "http://[fd00:ec2::254]/latest/meta-data/"\n',
        'K8S = "/var/run/secrets/kubernetes.io/serviceaccount/token"\n',
    ],
)
def test_pycode_ssrf_001_catches_cloud_imds_and_folded_concat(src: str) -> None:
    findings = analyze_python_source(src, "app.py")
    assert any(f.rule_id == "PYCODE-SSRF-001" and f.severity == Severity.CRITICAL for f in findings)


def test_pycode_ssrf_001_zero_fp_on_clean_modeling_code() -> None:
    clean_py = (
        "import math\n"
        "MODEL_DOCS = 'https://huggingface.co/google/gemma-4-2b'\n"
        "def scale_attention(x: float, dim: int) -> float:\n"
        "    return x / math.sqrt(float(dim))\n"
    )
    findings = analyze_python_source(clean_py, "modeling_clean.py")
    assert not any(f.rule_id == "PYCODE-SSRF-001" for f in findings)

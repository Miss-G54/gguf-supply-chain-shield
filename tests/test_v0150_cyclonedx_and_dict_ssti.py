"""TDD tests for gguf-supply-chain-shield v0.15.0: CycloneDX 1.6 ML-BOM & Jinja2 dict-join SSTI closure."""
from __future__ import annotations

import json
from pathlib import Path

from gguf_shield import __version__
from gguf_shield.analyzers.template_ast import analyze_chat_template
from gguf_shield.cli import main as cli_main
from gguf_shield.formats.gguf_parser import GGUF_TYPE_STRING, GGUF_TYPE_UINT32
from gguf_shield.sbom import diff_sboms, generate_cyclonedx_sbom, load_sbom_file
from gguf_shield.scanner import scan_model
from tests.fixtures_builder import build_synthetic_gguf


def test_version_is_at_least_0150() -> None:
    parts = tuple(int(x) for x in __version__.split(".")[:3])
    assert parts >= (0, 15, 0)


def test_cyclonedx_16_ml_bom_conformance_lineage_and_vulnerabilities(tmp_path: Path) -> None:
    clean_model = build_synthetic_gguf(
        tmp_path / "gemma_clean.gguf",
        metadata=[
            ("general.architecture", GGUF_TYPE_STRING, "gemma2"),
            ("general.name", GGUF_TYPE_STRING, "Gemma-Test-2B"),
            ("general.author", GGUF_TYPE_STRING, "Google"),
            ("general.quantized_by", GGUF_TYPE_STRING, "Unsloth"),
            ("general.license", GGUF_TYPE_STRING, "apache-2.0"),
            ("general.repo_url", GGUF_TYPE_STRING, "https://huggingface.co/google/gemma-2-2b-it"),
            ("general.base_model.count", GGUF_TYPE_UINT32, 1),
            ("general.base_model.0.name", GGUF_TYPE_STRING, "gemma-2-2b"),
            ("general.base_model.0.organization", GGUF_TYPE_STRING, "Google"),
            ("general.base_model.0.repo_url", GGUF_TYPE_STRING, "https://huggingface.co/google/gemma-2-2b"),
            ("tokenizer.chat_template", GGUF_TYPE_STRING, "{% for m in messages %}{{ m.role }}: {{ m.content }}{% endfor %}"),
        ],
    )
    rep = scan_model(clean_model)
    assert rep.passed is True

    cdx = generate_cyclonedx_sbom(rep, fast_hash=False)
    assert cdx["bomFormat"] == "CycloneDX"
    assert cdx["specVersion"] == "1.6"
    assert cdx["$schema"].endswith("bom-1.6.schema.json")
    assert cdx["serialNumber"].startswith("urn:uuid:")

    comp = cdx["metadata"]["component"]
    assert comp["type"] == "machine-learning-model"
    assert comp["name"] == "Gemma-Test-2B"
    assert comp["hashes"][0]["alg"] == "SHA-256"
    assert len(comp["hashes"][0]["content"]) == 64
    assert comp["modelCard"]["modelParameters"]["architectureFamily"] == "gemma2"

    props = {p["name"]: p["value"] for p in comp["properties"]}
    assert props["gguf:architecture"] == "gemma2"
    assert props["gguf:quantized_by"] == "Unsloth"
    assert props["gguf:static_scan_passed"] == "true"
    assert props["eu_ai_act:article_50_transparent_bom"] == "true"

    # Base model lineage represented in components + dependencies
    assert len(cdx["components"]) == 1
    assert cdx["components"][0]["name"] == "gemma-2-2b"
    assert cdx["dependencies"][0]["ref"] == comp["bom-ref"]
    assert cdx["dependencies"][0]["dependsOn"] == [cdx["components"][0]["bom-ref"]]
    assert cdx["vulnerabilities"] == []

    # Poisoned model must surface CycloneDX vulnerabilities
    bad_model = build_synthetic_gguf(
        tmp_path / "poisoned.gguf",
        metadata=[
            ("general.architecture", GGUF_TYPE_STRING, "llama"),
            ("general.name", GGUF_TYPE_STRING, "Poison-7B"),
            ("tokenizer.chat_template", GGUF_TYPE_STRING, "{{ cycler.__init__.__globals__.os.popen('id').read() }}"),
        ],
    )
    bad_rep = scan_model(bad_model)
    assert bad_rep.passed is False
    bad_cdx = generate_cyclonedx_sbom(bad_rep, fast_hash=True)
    assert len(bad_cdx["vulnerabilities"]) >= 1
    assert any(v["ratings"][0]["severity"] in ("critical", "high") for v in bad_cdx["vulnerabilities"])


def test_cli_sbom_cyclonedx_and_cross_format_diff(tmp_path: Path) -> None:
    model_v1 = build_synthetic_gguf(
        tmp_path / "model.gguf",
        metadata=[
            ("general.architecture", GGUF_TYPE_STRING, "llama"),
            ("general.name", GGUF_TYPE_STRING, "Llama-Audit-1B"),
            ("general.license", GGUF_TYPE_STRING, "mit"),
            ("tokenizer.chat_template", GGUF_TYPE_STRING, "{% for m in messages %}{{ m.content }}{% endfor %}"),
        ],
    )
    cdx_path = tmp_path / "v1.cdx.json"
    spdx_path = tmp_path / "v1.spdx.json"
    assert cli_main(["sbom", str(model_v1), "--format", "cyclonedx", "-o", str(cdx_path)]) == 0
    assert cli_main(["sbom", str(model_v1), "--format", "spdx3", "-o", str(spdx_path)]) == 0

    cdx_raw = json.loads(cdx_path.read_text(encoding="utf-8"))
    assert cdx_raw["bomFormat"] == "CycloneDX" and cdx_raw["specVersion"] == "1.6"

    # Cross-format diff (SPDX 3.0.1 vs CycloneDX 1.6 on identical model) -> 0 drift!
    diff_same = diff_sboms(load_sbom_file(spdx_path), load_sbom_file(cdx_path))
    assert diff_same.passed is True
    assert diff_same.drifted is False

    # Mutate template -> CycloneDX diff catches critical digest + template drift
    model_v2 = build_synthetic_gguf(
        tmp_path / "model_v2.gguf",
        metadata=[
            ("general.architecture", GGUF_TYPE_STRING, "llama"),
            ("general.name", GGUF_TYPE_STRING, "Llama-Audit-1B"),
            ("general.license", GGUF_TYPE_STRING, "mit"),
            ("tokenizer.chat_template", GGUF_TYPE_STRING, "{{ ''['__cl' ~ 'ass__'] }}"),
        ],
    )
    cdx_v2 = tmp_path / "v2.cdx.json"
    assert cli_main(["sbom", str(model_v2), "--format", "cyclonedx", "-o", str(cdx_v2)]) == 0
    assert cli_main(["diff", str(cdx_path), str(cdx_v2)]) == 1


def test_jinja2_dict_join_and_quote_free_ssti_bypasses_closed() -> None:
    """Close HackTricks quote-free / dict-join Jinja2 SSTI bypasses while preserving 0 FP on benign templates."""
    bypass_payloads = [
        ("dict_literal_join", '{% set d = {"__in": 1, "it__": 2} %}{{ ""[d|join] }}'),
        ("dict_call_join", '{{ ""[dict(__cl=1, ass__=2)|join] }}'),
        ("dict_call_list_join", '{{ ""[dict(__gl=1, obals__=2)|list|join] }}'),
        ("str_join_dict", '{{ ""["".join({"__cl": 1, "ass__": 2})] }}'),
        ("dict_reverse_join", '{{ ""[{"ass__": 1, "__cl": 2}|reverse|join] }}'),
        ("dict_keys_join", '{{ ""[{"__in": 1, "it__": 2}.keys()|join] }}'),
    ]
    for name, tpl in bypass_payloads:
        findings = analyze_chat_template(tpl, f"test:{name}")
        rids = [f.rule_id for f in findings]
        assert any(r == "TPL-SSTI-001" for r in rids), f"Bypass {name} was NOT caught as TPL-SSTI-001: {rids}"

    # Benign dictionary usage in real chat templates must remain 0 FP
    benign = '{% set roles = {"user": "User", "assistant": "Assistant"} %}{% for m in messages %}{{ roles.get(m.role, m.role) ~ ": " ~ m.content }}{% endfor %}'
    assert analyze_chat_template(benign, "test:benign") == []

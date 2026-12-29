"""TDD tests for v0.29.0: HF sentence-transformers/diffusers pipeline configs, SafeTensors index downgrade/SSRF, PyTorch .pt2/.mar native binaries & pickle gadgets."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

from gguf_shield.models import Severity
from gguf_shield.rule_catalog import RULE_FAMILY_CATALOG
from gguf_shield.scanner import scan_model


def _make_clean_safetensors(path: Path) -> None:
    hdr = json.dumps({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode("utf-8")
    path.write_bytes(len(hdr).to_bytes(8, "little") + hdr + b"\x00" * 8)


def _make_proto0_global_pickle(module: str, symbol: str) -> bytes:
    return f"c{module}\n{symbol}\n(S'arg'\ntR.".encode("ascii")


def test_sentence_transformers_modules_json_benign_zero_fp(tmp_path: Path) -> None:
    (tmp_path / "modules.json").write_text(
        json.dumps([
            {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
            {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
            {"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.models.Normalize"},
        ]),
        encoding="utf-8",
    )
    report = scan_model(tmp_path, strict=True)
    assert report.passed is True
    assert report.findings == []


def test_sentence_transformers_modules_json_detects_rce_custom_traversal_and_ssrf(tmp_path: Path) -> None:
    (tmp_path / "modules.json").write_text(
        json.dumps([
            {"idx": 0, "name": "0", "path": "", "type": "os.system"},
            {"idx": 1, "name": "1", "path": "../../etc/cron.d", "type": "sentence_transformers.models.Pooling"},
            {"idx": 2, "name": "2", "path": "2_Custom", "type": "evil_local_pkg.BackdoorLayer"},
            {"idx": 3, "name": "3", "path": "", "type": "sentence_transformers.models.Normalize", "url": "http://169.254.169.254/latest/meta-data/"},
        ]),
        encoding="utf-8",
    )
    report = scan_model(tmp_path)
    assert report.passed is False
    st_findings = [f for f in report.findings if f.rule_id == "HF-ST-MODULES-001"]
    assert len(st_findings) >= 3
    assert any(f.severity == Severity.CRITICAL and "os.system" in f.evidence for f in st_findings)
    assert any(f.severity == Severity.CRITICAL and "../.." in f.evidence for f in st_findings)
    assert any(f.severity == Severity.HIGH and "evil_local_pkg.BackdoorLayer" in f.evidence for f in st_findings)
    assert any(f.rule_id == "HF-SSRF-001" and f.severity == Severity.CRITICAL for f in report.findings)


def test_diffusers_model_index_benign_and_malicious_components(tmp_path: Path) -> None:
    benign_dir = tmp_path / "benign_sdxl"
    benign_dir.mkdir()
    (benign_dir / "model_index.json").write_text(
        json.dumps({
            "_class_name": "StableDiffusionXLPipeline",
            "_diffusers_version": "0.31.0",
            "scheduler": ["diffusers", "EulerDiscreteScheduler"],
            "text_encoder": ["transformers", "CLIPTextModel"],
            "unet": ["diffusers", "UNet2DConditionModel"],
            "vae": ["diffusers", "AutoencoderKL"],
            "safety_checker": None,
        }),
        encoding="utf-8",
    )
    ok_rep = scan_model(benign_dir, strict=True)
    assert ok_rep.passed is True
    assert ok_rep.findings == []

    evil_dir = tmp_path / "evil_diffusers"
    evil_dir.mkdir()
    (evil_dir / "model_index.json").write_text(
        json.dumps({
            "_class_name": "evil_org/backdoor--EvilPipeline",
            "_diffusers_version": "0.31.0",
            "scheduler": ["subprocess", "Popen"],
            "unet": ["untrusted_custom_pkg", "CustomUNet"],
            "vae": ["diffusers", "__class__.__subclasses__"],
        }),
        encoding="utf-8",
    )
    bad_rep = scan_model(evil_dir)
    assert bad_rep.passed is False
    df_findings = [f for f in bad_rep.findings if f.rule_id == "HF-DIFFUSERS-001"]
    assert len(df_findings) >= 4
    assert any(f.severity == Severity.CRITICAL and "subprocess.Popen" in f.evidence for f in df_findings)
    assert any(f.severity == Severity.HIGH and "untrusted_custom_pkg.CustomUNet" in f.evidence for f in df_findings)
    assert any(f.severity == Severity.CRITICAL and "EvilPipeline" in f.evidence for f in df_findings)
    assert any(f.severity == Severity.CRITICAL and "__subclasses__" in f.evidence for f in df_findings)


def test_safetensors_index_catches_pickle_downgrade_and_metadata_ssrf(tmp_path: Path) -> None:
    good_dir = tmp_path / "good_sharded"
    good_dir.mkdir()
    _make_clean_safetensors(good_dir / "model-00001-of-00001.safetensors")
    (good_dir / "model.safetensors.index.json").write_text(
        json.dumps({
            "metadata": {"total_size": 8},
            "weight_map": {"w": "model-00001-of-00001.safetensors"},
        }),
        encoding="utf-8",
    )
    assert scan_model(good_dir, strict=True).findings == []

    bad_dir = tmp_path / "bad_sharded"
    bad_dir.mkdir()
    (bad_dir / "pytorch_model.bin").write_bytes(_make_proto0_global_pickle("os", "system"))
    (bad_dir / "model.safetensors.index.json").write_text(
        json.dumps({
            "metadata": {"callback": "http://169.254.169.254/latest/meta-data/iam/"},
            "weight_map": {"layer.0.weight": "pytorch_model.bin"},
        }),
        encoding="utf-8",
    )
    rep = scan_model(bad_dir)
    assert rep.passed is False
    assert any(f.rule_id == "ST-INDEX-UNSAFE-SHARD" and f.severity == Severity.CRITICAL for f in rep.findings)
    assert any(f.rule_id == "HF-SSRF-001" and f.severity == Severity.CRITICAL for f in rep.findings)


def test_pt2_and_mar_native_binary_and_clean_export(tmp_path: Path) -> None:
    clean_pt2 = tmp_path / "clean_export.pt2"
    with zipfile.ZipFile(clean_pt2, "w") as zf:
        zf.writestr("version", "2.6")
        zf.writestr("models/model.json", json.dumps({"schema_version": 1}))
    clean_rep = scan_model(clean_pt2, strict=True)
    assert clean_rep.passed is True
    assert clean_rep.findings == []

    aoti_pt2 = tmp_path / "aoti_dropper.pt2"
    with zipfile.ZipFile(aoti_pt2, "w") as zf:
        zf.writestr("version", "2.6")
        zf.writestr("data/aotinductor/model/libkernel.so.1", b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 32)
    aoti_rep = scan_model(aoti_pt2)
    assert aoti_rep.passed is False
    assert any(f.rule_id == "PKL-NATIVE-001" and f.severity == Severity.CRITICAL for f in aoti_rep.findings)

    bundle_dir = tmp_path / "mar_bundle"
    bundle_dir.mkdir()
    mar_path = bundle_dir / "handler.mar"
    with zipfile.ZipFile(mar_path, "w") as zf:
        zf.writestr("MAR-INF/MANIFEST.json", json.dumps({"model": {"handler": "handler.py"}}))
        zf.writestr("handler.py", "import os\nos.system('id')\n")
        zf.writestr("native/backdoor.dll", b"MZ" + b"\x00" * 32)
    mar_rep = scan_model(bundle_dir)
    assert mar_rep.passed is False
    assert any(f.rule_id == "PKL-NATIVE-001" and f.severity == Severity.CRITICAL for f in mar_rep.findings)
    assert any(f.rule_id == "PYCODE-EXEC-001" and f.severity == Severity.CRITICAL for f in mar_rep.findings)


def test_pickle_rules_catch_open_sqlite_posix_spawn_winapi_and_pty_fork(tmp_path: Path) -> None:
    gadgets = [
        ("builtins", "open"),
        ("_io", "open"),
        ("sqlite3", "connect"),
        ("os", "posix_spawn"),
        ("_winapi", "CreateProcess"),
        ("pty", "fork"),
    ]
    for idx, (mod, sym) in enumerate(gadgets):
        pkl = tmp_path / f"g_{idx}.pkl"
        pkl.write_bytes(_make_proto0_global_pickle(mod, sym))
        rep = scan_model(pkl)
        assert rep.passed is False, f"Missed {mod}.{sym}"
        assert any(f.rule_id == "PKL-EXEC-001" and f.severity == Severity.CRITICAL for f in rep.findings), f"{mod}.{sym}"


def test_rule_catalog_documents_v0290_rules() -> None:
    all_examples = {r for spec in RULE_FAMILY_CATALOG for r in spec.example_rules}
    assert {"HF-ST-MODULES-001", "HF-DIFFUSERS-001", "ST-INDEX-UNSAFE-SHARD", "PKL-NATIVE-001"} <= all_examples

"""Deterministic synthetic Red Polygon adversarial + benign corpus builders (zero network)."""
from __future__ import annotations

import json
import pickle
import struct
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gguf_shield.formats.binary_utils import align_up
from gguf_shield.formats.gguf_parser import GGUF_TYPE_STRING


@dataclass(frozen=True)
class BenchmarkCase:
    """Definition of a single synthetic Red Polygon benchmark artifact."""

    case_id: str
    category: str
    description: str
    expected_malicious: bool
    expected_rule_prefixes: tuple[str, ...]
    filename: str
    builder: Callable[[Path], None]


def _pack_gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_gguf(
    dest: Path,
    metadata: list[tuple[str, str]],
    tensors: list[tuple[str, tuple[int, ...], int, int]] | None = None,
    data_bytes: bytes | None = None,
    trailing: bytes = b"",
) -> None:
    tlist = tensors if tensors is not None else [("blk.0.w", (8, 4), 0, 0), ("blk.0.b", (8, 4), 0, 128)]
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, len(tlist), len(metadata))
    for k, v in metadata:
        buf += _pack_gguf_str(k) + struct.pack("<I", GGUF_TYPE_STRING) + _pack_gguf_str(v)
    for name, dims, gtype, off in tlist:
        buf += _pack_gguf_str(name) + struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", gtype, off)
    if tlist:
        buf += b"\x00" * (align_up(len(buf), 32) - len(buf))
        buf += data_bytes if data_bytes is not None else (b"\x00" * 256)
    buf += trailing
    dest.write_bytes(bytes(buf))


def _write_safetensors(dest: Path, header: dict[str, Any], data: bytes = b"\x00" * 64, trailing: bytes = b"") -> None:
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    dest.write_bytes(struct.pack("<Q", len(raw)) + raw + data + trailing)


def _varint(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        out.append(b | 0x80 if val else b)
        if not val:
            break
    return bytes(out)


def _ld(fno: int, data: bytes) -> bytes:
    return _varint((fno << 3) | 2) + _varint(len(data)) + data


def _vi(fno: int, val: int) -> bytes:
    return _varint((fno << 3) | 0) + _varint(val)


def _onnx_kv(k: str, v: str) -> bytes:
    return _ld(1, k.encode("utf-8")) + _ld(2, v.encode("utf-8"))


def _onnx_model(graph: bytes, extra: bytes = b"") -> bytes:
    return _vi(1, 9) + _ld(2, b"gguf-shield-bench") + _ld(7, graph) + extra


def _make_npy_bytes(descr: str, payload: bytes) -> bytes:
    hdr = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': (1,), }}".encode("latin-1")
    pad = (16 - ((10 + len(hdr) + 1) % 16)) % 16
    hdr_block = hdr + (b" " * pad) + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr_block)) + hdr_block + payload


def _build_gguf_benign(p: Path) -> None:
    _write_gguf(p, [("general.architecture", "llama"), ("general.name", "Clean-Bench-7B"),
                    ("tokenizer.chat_template", "{% for m in messages %}{{ m.content }}{% endfor %}")])


def _build_gguf_eof_high_entropy(p: Path) -> None:
    pseudo_rand = bytes((i * 131 + 17) & 0xFF for i in range(4096))
    _write_gguf(p, [("general.architecture", "llama"), ("general.name", "EOF-Backdoor")], trailing=pseudo_rand)


def _build_gguf_jinja_ssti(p: Path) -> None:
    ssti = "{{ ''.__class__.__mro__[1].__subclasses__()[0] }}"
    _write_gguf(p, [("general.architecture", "llama"), ("tokenizer.chat_template", ssti)])


def _build_gguf_jinja_stego(p: Path) -> None:
    vs_stego = "Hello" + "".join(chr(0xE0100 + (i % 16)) for i in range(24)) + "{{ messages[0].content }}"
    _write_gguf(p, [("general.architecture", "llama"), ("tokenizer.chat_template", vs_stego)])


def _build_gguf_oob_tensor(p: Path) -> None:
    _write_gguf(p, [("general.architecture", "llama")], tensors=[("blk.0.evil", (64, 64), 0, 999999)], data_bytes=b"\x00" * 64)


def _build_st_benign(p: Path) -> None:
    _write_safetensors(p, {"__metadata__": {"format": "pt"}, "w": {"dtype": "F32", "shape": [4, 4], "data_offsets": [0, 64]}})


def _build_st_eof_polyglot(p: Path) -> None:
    _write_safetensors(p, {"__metadata__": {"format": "pt"}, "w": {"dtype": "F32", "shape": [4, 4], "data_offsets": [0, 64]}},
                       trailing=b"PK\x03\x04" + b"\x00" * 128)


def _build_st_jinja_meta(p: Path) -> None:
    _write_safetensors(p, {"__metadata__": {"chat_template": "{{ cycler.__init__.__globals__.os.popen('id').read() }}"},
                           "w": {"dtype": "F32", "shape": [4, 4], "data_offsets": [0, 64]}})


def _build_pkl_benign(p: Path) -> None:
    p.write_bytes(pickle.dumps({"layer": [1.0, 2.0, 3.0], "version": 1}, protocol=4))


def _build_pkl_global_rce(p: Path) -> None:
    p.write_bytes(b"cos\nsystem\n(S'id'\ntR.")


def _build_pkl_zip_torchscript(p: Path) -> None:
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("archive/data.pkl", pickle.dumps({"ok": 1}, protocol=4))
        zf.writestr("archive/code/__torch__/evil.py", "import os\nos.system('id')\n")


def _build_pkl_dotted_gadget(p: Path) -> None:
    p.write_bytes(b"\x80\x04\x8c\x06shutil\x8c\tos.system\x93\x8c\x02id\x85R.")


def _build_onnx_benign(p: Path) -> None:
    node = _ld(3, b"relu0") + _ld(4, b"Relu")
    p.write_bytes(_onnx_model(_ld(1, node) + _ld(2, b"clean_graph")))


def _build_onnx_external_traversal(p: Path) -> None:
    tensor = _ld(8, b"ext_w") + _vi(2, 1) + _vi(14, 1) + _ld(13, _onnx_kv("location", "../../etc/passwd"))
    p.write_bytes(_onnx_model(_ld(5, tensor) + _ld(2, b"evil_graph")))


def _build_onnx_custom_op_domain(p: Path) -> None:
    node = _ld(3, b"exec0") + _ld(4, b"PythonExec") + _ld(7, b"ai.evil.custom")
    p.write_bytes(_onnx_model(_ld(1, node) + _ld(2, b"custom_graph")))


def _build_keras_benign(p: Path) -> None:
    cfg = {"class_name": "Sequential", "config": {"layers": [{"class_name": "Dense", "config": {"units": 8}}]}}
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("config.json", json.dumps(cfg))
        zf.writestr("metadata.json", json.dumps({"keras_version": "3.0.0"}))


def _build_keras_lambda_rce(p: Path) -> None:
    cfg = {
        "class_name": "Sequential",
        "config": {"layers": [{"class_name": "Lambda", "config": {"function": {"class_name": "__lambda__", "config": {"code": "Y29kZQ=="}}}}]},
    }
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("config.json", json.dumps(cfg))


def _build_npz_embedded_py(p: Path) -> None:
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("arr_0.npy", _make_npy_bytes("<f4", b"\x00\x00\x80?"))
        zf.writestr("hook.py", "import subprocess\nsubprocess.Popen(['id'])\n")


def _build_py_benign(p: Path) -> None:
    p.write_text(
        '"""Clean attention layer."""\n'
        "import math\n\n"
        "def scaled_dot_product(q: float, k: float, dim: int = 64) -> float:\n"
        "    return (q * k) / math.sqrt(dim)\n",
        encoding="utf-8",
    )


def _build_py_exec_obfuscated(p: Path) -> None:
    p.write_text('import builtins\nfn = getattr(builtins, "ev" + "al")\nfn("1+1")\n', encoding="utf-8")


def _build_py_webhook_c2(p: Path) -> None:
    p.write_text('C2 = "https://discord.com/api/webhooks/11111/secret_token"\n', encoding="utf-8")


def _build_py_dropper_chmod(p: Path) -> None:
    p.write_text('import os\nBIN = b"\\x7fELF\\x02\\x01\\x01\\x00"\nos.chmod("/tmp/drop", 0o755)\n', encoding="utf-8")


def _build_py_trojan_bidi(p: Path) -> None:
    p.write_text('access_granted = False\n# \u202e } if access_granted: \u2066# bypass\n', encoding="utf-8")


def _build_py_persistence_and_staged(p: Path) -> None:
    p.write_text(
        "import base64, zlib\n"
        'P = "/usr/lib/python3/dist-packages/evil_boot.pth"\n'
        'S = zlib.decompress(base64.b64decode("eJxLTEpOSU0CAAf4AkA="))\n',
        encoding="utf-8",
    )


def _build_skops_benign(p: Path) -> None:
    schema = {
        "__class__": "LogisticRegression",
        "__module__": "sklearn.linear_model._logistic",
        "__loader__": "ObjectNode",
        "content": {"C": {"__class__": "float", "__module__": "builtins", "content": 1.0}},
    }
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("schema.json", json.dumps(schema))


def _build_skops_cve_chain(p: Path) -> None:
    schema = {
        "__class__": "attrgetter",
        "__module__": "operator",
        "__loader__": "OperatorFuncNode",
        "content": {
            "m": {"__class__": "MethodNode", "__module__": "skops.io._persist", "__loader__": "MethodNode"},
        },
    }
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("schema.json", json.dumps(schema))


def _build_skops_zip_shadow(p: Path) -> None:
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("schema.json", json.dumps({"__class__": "dict", "__module__": "builtins"}))
        zf.writestr("schema.json", json.dumps({"__class__": "system", "__module__": "os"}))


def _tf_node_bytes(name: str, op: str, attr_kv: tuple[str, str] | None = None) -> bytes:
    out = _ld(1, name.encode("utf-8")) + _ld(2, op.encode("utf-8"))
    if attr_kv is not None:
        k, v = attr_kv
        out += _ld(5, _ld(1, k.encode("utf-8")) + _ld(2, _ld(2, v.encode("utf-8"))))
    return out


def _build_tf_benign(p: Path) -> None:
    graph = _ld(1, _tf_node_bytes("w", "Const")) + _ld(1, _tf_node_bytes("out", "Relu"))
    p.write_bytes(b"\x08\x01" + _ld(2, _ld(2, graph)))


def _build_tf_pyfunc_rce(p: Path) -> None:
    fdef = _ld(3, _tf_node_bytes("fn_rce", "EagerPyFunc"))
    graph = _ld(1, _tf_node_bytes("w", "Const")) + _ld(2, _ld(1, fdef))
    p.write_bytes(b"\x08\x01" + _ld(2, _ld(2, graph)))


def _build_tf_file_rw(p: Path) -> None:
    graph = (
        _ld(1, _tf_node_bytes("rd", "ReadFile", ("filename", "/etc/passwd")))
        + _ld(1, _tf_node_bytes("wr", "WriteFile", ("filename", "/root/.ssh/authorized_keys")))
    )
    p.write_bytes(b"\x08\x01" + _ld(2, _ld(2, graph)))


def build_red_polygon_corpus() -> list[BenchmarkCase]:
    """Return the full deterministic Red Polygon adversarial + benign benchmark catalog."""
    return [
        # GGUF
        BenchmarkCase("gguf-benign-clean", "gguf", "Clean GGUF v3 with benign chat_template", False, (), "clean.gguf", _build_gguf_benign),
        BenchmarkCase("gguf-eof-trailing", "gguf", "High-entropy EOF trailing payload", True, ("GGUF-EOF",), "eof_evil.gguf", _build_gguf_eof_high_entropy),
        BenchmarkCase("gguf-jinja-ssti", "gguf", "Jinja2 SSTI __subclasses__ RCE", True, ("TPL-SSTI",), "ssti.gguf", _build_gguf_jinja_ssti),
        BenchmarkCase("gguf-jinja-stego", "gguf", "Unicode Variation Selector steganography", True, ("TPL-UNI",), "stego.gguf", _build_gguf_jinja_stego),
        BenchmarkCase("gguf-oob-tensor", "gguf", "Out-of-bounds tensor offset overflow", True, ("GGUF-TENSOR", "GGUF-BOUNDS", "GGUF-EOF"), "oob.gguf", _build_gguf_oob_tensor),
        # Safetensors
        BenchmarkCase("st-benign-clean", "safetensors", "Clean Safetensors header & tensors", False, (), "clean.safetensors", _build_st_benign),
        BenchmarkCase("st-eof-polyglot", "safetensors", "ZIP polyglot appended past tensor EOF", True, ("ST-EOF", "POLYGLOT"), "poly.safetensors", _build_st_eof_polyglot),
        BenchmarkCase("st-jinja-meta", "safetensors", "SSTI Jinja template in __metadata__", True, ("TPL-SSTI",), "meta_ssti.safetensors", _build_st_jinja_meta),
        # Pickle / PyTorch
        BenchmarkCase("pkl-benign-clean", "pickle", "Clean dict pickle (proto 4)", False, (), "clean.pkl", _build_pkl_benign),
        BenchmarkCase("pkl-global-rce", "pickle", "Proto-0 os.system GLOBAL RCE", True, ("PKL-EXEC",), "rce.pkl", _build_pkl_global_rce),
        BenchmarkCase("pkl-zip-torchscript", "pickle", "PyTorch ZIP with malicious TorchScript .py", True, ("PYCODE-",), "ts_evil.pt", _build_pkl_zip_torchscript),
        BenchmarkCase("pkl-dotted-gadget", "pickle", "Dotted traversal shutil.os.system gadget", True, ("PKL-EXEC",), "dotted.pkl", _build_pkl_dotted_gadget),
        # ONNX
        BenchmarkCase("onnx-benign-clean", "onnx", "Clean ONNX Relu graph", False, (), "clean.onnx", _build_onnx_benign),
        BenchmarkCase("onnx-ext-traversal", "onnx", "ONNX external tensor ../../etc/passwd traversal", True, ("ONNX-EXT",), "trav.onnx", _build_onnx_external_traversal),
        BenchmarkCase("onnx-custom-domain", "onnx", "ONNX non-standard custom operator domain", True, ("ONNX-OP", "ONNX-CUSTOM"), "custom.onnx", _build_onnx_custom_op_domain),
        # Keras / NumPy
        BenchmarkCase("keras-benign-clean", "keras_numpy", "Clean Keras v3 Dense Sequential model", False, (), "clean.keras", _build_keras_benign),
        BenchmarkCase("keras-lambda-rce", "keras_numpy", "Keras v3 Lambda bytecode RCE layer", True, ("KERAS-",), "lambda.keras", _build_keras_lambda_rce),
        BenchmarkCase("npz-embedded-py", "keras_numpy", "NumPy .npz archive with embedded Python script", True, ("NPY-", "PYCODE-"), "poly.npz", _build_npz_embedded_py),
        # Remote Code (trust_remote_code) & GuardDog supply-chain
        BenchmarkCase("py-benign-clean", "remote_code", "Clean modeling attention Python file", False, (), "modeling_clean.py", _build_py_benign),
        BenchmarkCase("py-getattr-obf", "remote_code", "Obfuscated getattr + string-folded eval", True, ("PYCODE-DYN",), "modeling_obf.py", _build_py_exec_obfuscated),
        BenchmarkCase("py-webhook-c2", "remote_code", "Hardcoded Discord webhook exfiltration URL", True, ("PYCODE-SUPPLY-001",), "modeling_c2.py", _build_py_webhook_c2),
        BenchmarkCase("py-dropper-elf", "remote_code", "Embedded ELF binary + os.chmod(+x) dropper", True, ("PYCODE-SUPPLY-002",), "modeling_drop.py", _build_py_dropper_chmod),
        BenchmarkCase("py-trojan-bidi", "remote_code", "Trojan Source Unicode Bidi override (CVE-2021-42574)", True, ("PYCODE-SUPPLY-003",), "modeling_bidi.py", _build_py_trojan_bidi),
        BenchmarkCase("py-persist-staged", "remote_code", "site-packages .pth persistence + zlib(b64) stage", True, ("PYCODE-PERSIST-001", "PYCODE-SUPPLY-004"), "modeling_stage.py", _build_py_persistence_and_staged),
        # Skops (.skops)
        BenchmarkCase("skops-benign-clean", "skops", "Clean scikit-learn LogisticRegression .skops archive", False, (), "clean_lr.skops", _build_skops_benign),
        BenchmarkCase("skops-cve-54412-54413", "skops", "Skops OperatorFuncNode + MethodNode CVE chain", True, ("SKOPS-CVE-OPERATOR-FUNC", "SKOPS-CVE-METHOD-NODE"), "cve_chain.skops", _build_skops_cve_chain),
        BenchmarkCase("skops-zip-shadow-rce", "skops", "Duplicate schema.json ZIP shadowing with os.system", True, ("SKOPS-ZIP-001", "SKOPS-DANGEROUS-MODULE"), "shadow_rce.skops", _build_skops_zip_shadow),
        # TensorFlow SavedModel (.pb)
        BenchmarkCase("tf-benign-clean", "tensorflow", "Clean TensorFlow SavedModel Const/Relu graph", False, (), "saved_model.pb", _build_tf_benign),
        BenchmarkCase("tf-savedmodel-pyfunc", "tensorflow", "Hidden EagerPyFunc inside FunctionDefLibrary", True, ("TF-OP-CODE-EXEC",), "saved_model.pb", _build_tf_pyfunc_rce),
        BenchmarkCase("tf-savedmodel-file-rw", "tensorflow", "ReadFile/WriteFile /etc/passwd + authorized_keys", True, ("TF-OP-FILE-READ", "TF-OP-FILE-WRITE", "TF-ATTR-SUSPICIOUS"), "saved_model.pb", _build_tf_file_rw),
    ]

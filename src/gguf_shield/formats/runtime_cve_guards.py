"""2026 Inference-Runtime CVE Guards for HF configs, Ollama OCI manifests & standalone Keras JSON.

Covers:
- CVE-2026-41523 (`HF-CFG-ACT-001`): vLLM < 0.22.0 activation-function code injection via `config.json`
  bypassing stripped Python `assert` checks under `python -O` / `PYTHONOPTIMIZE=1`.
- CVE-2026-10614 / CVE-2026-12499 (`HF-CFG-WEIGHTS-001`): Hugging Face `transformers` path traversal
  and unsafe URI staging via `transformers_weights` and companion weight/path keys in `config.json`.
- CVE-2026-103663 (`OLLAMA-MANIFEST-001`): Ollama `/api/pull` layer-digest path traversal (`../`)
  in OCI/Docker/Ollama manifest JSONs and Modelfile digest refs enabling arbitrary file write / root RCE.
- CVE-2026-14284 (`KERAS-LAMBDA-001` / `KERAS-MODULE-001`): Standalone Keras model JSON configs
  (`model_config.json` / `config.json`) loaded via `keras.Model.from_config()` / `model_from_json()`.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from gguf_shield.models import Finding, Severity

_MAX_RECURSION_DEPTH = 6
_WIN_DRIVE_RE = re.compile(r"^[a-zA-Z]:")
_URI_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
_STRICT_OCI_DIGEST_RE = re.compile(r"^(?:sha256:[0-9a-fA-F]{64}|sha512:[0-9a-fA-F]{128})$")

_ACTIVATION_CONFIG_KEYS = (
    "hidden_act",
    "hidden_activation",
    "activation_function",
    "act_fn",
    "mlp_act_fn",
    "ffn_act",
    "feed_forward_proj",
    "activation",
    "classifier_activation",
    "decoder_activation_function",
    "encoder_activation_function",
    "projection_activation",
    "dense_act_fn",
    "pooler_activation",
    "router_activation",
    "gate_activation",
)

_SAFE_ACTIVATIONS = frozenset(
    {
        "silu", "swish", "swiglu", "swi_glu", "clamped_swiglu", "geglu", "reglu", "glu",
        "gelu", "gelu_new", "gelu_fast", "gelu_approx", "gelu_python", "gelu_pytorch_tanh",
        "gelu_tanh", "gelu_10", "approx_gelu", "new_gelu", "fast_gelu", "bloom_gelu",
        "scaled_gelu", "quick_gelu", "tanh_gelu", "pytorch_gelu",
        "gated-gelu", "gated_gelu", "gated-silu", "gated_silu", "gated-relu", "gated_relu",
        "relu", "relu2", "relu6", "squared_relu", "starrelu", "leaky_relu", "prelu", "rrelu",
        "elu", "celu", "selu", "mish", "tanh", "sigmoid", "hardswish", "hardsigmoid",
        "hardtanh", "softplus", "softsign", "softmax", "log_softmax", "linear", "identity",
        "none", "laplace", "bilinear", "xielu",
        "silu_and_mul", "gelu_and_mul", "gelu_tanh_and_mul", "fatrelu_and_mul",
    }
)

_ACT_CODE_INJECT_RE = re.compile(
    r"[()\[\]{};'\"`$\n\r\\/=]|__|\b(?:import|eval|exec|getattr|setattr|delattr|compile|"
    r"system|popen|lambda|builtins|subprocess|open|os|sys)\b",
    re.IGNORECASE,
)

_WEIGHTS_PATH_KEYS = (
    "transformers_weights",
    "weight_map",
    "weights_map",
    "checkpoint_path",
    "pretrained_model_name_or_path",
    "base_model_name_or_path",
    "model_path",
    "tokenizer_path",
    "vocab_file",
    "merges_file",
    "sp_model_file",
    "sentencepiece_model_file",
)

_SENSITIVE_PATH_MARKERS = (".ssh/", ".aws/", ".kube/", ".gnupg/", ".docker/", "/etc/", "/proc/", "/usr/lib/ollama")
_SKIP_RECURSE_KEYS = frozenset({"auto_map", "custom_pipelines", "chat_template", "id2label", "label2id"})

_OLLAMA_MANIFEST_NAMES = frozenset({"manifest.json", "ollama-manifest.json", "oci-manifest.json"})
_OLLAMA_MEDIA_PREFIXES = (
    "application/vnd.ollama.",
    "application/vnd.docker.distribution.manifest",
    "application/vnd.oci.image.manifest",
    "application/vnd.oci.image.index",
)


def is_ollama_manifest_file(path: Path) -> bool:
    """Return True if filename is an Ollama / OCI image manifest JSON."""
    low = path.name.lower()
    return low in _OLLAMA_MANIFEST_NAMES or low.endswith(".manifest.json")


def is_ollama_manifest_dict(data: dict[str, Any]) -> bool:
    """Return True if parsed JSON dict matches an Ollama / Docker / OCI manifest schema."""
    media = str(data.get("mediaType") or "").lower()
    if any(media.startswith(pref) for pref in _OLLAMA_MEDIA_PREFIXES):
        return True
    if "schemaVersion" in data and (isinstance(data.get("layers"), list) or isinstance(data.get("config"), dict)):
        return True
    layers = data.get("layers")
    if isinstance(layers, list) and any(
        isinstance(item, dict) and "digest" in item and str(item.get("mediaType") or "").lower().startswith("application/vnd.ollama.")
        for item in layers
    ):
        return True
    return False


def is_standalone_keras_config(data: dict[str, Any]) -> bool:
    """Return True if parsed JSON dict is a standalone Keras model configuration (CVE-2026-14284)."""
    cls_name = data.get("class_name")
    cfg = data.get("config")
    if not isinstance(cls_name, str) or not isinstance(cfg, dict):
        return False
    if isinstance(cfg.get("layers"), list):
        return True
    mod = data.get("module")
    return isinstance(mod, str) and mod.startswith("keras")


def _has_unsafe_path_or_uri(raw: str) -> bool:
    """Check raw & URL-decoded path value for traversal, absolute/UNC/drive paths, URIs, or NUL bytes."""
    if not raw:
        return False
    for candidate in (raw, unquote(raw), unquote(unquote(raw))):
        norm = candidate.replace("\\", "/")
        low = norm.lower()
        if (
            "\x00" in candidate
            or norm.startswith("/")
            or norm.startswith("//")
            or bool(_WIN_DRIVE_RE.match(norm))
            or bool(_URI_SCHEME_RE.match(norm))
            or ".." in norm.split("/")
            or any(marker in low for marker in _SENSITIVE_PATH_MARKERS)
        ):
            return True
    return False


def scan_hf_activation_config(
    data: dict[str, Any],
    rel: str,
    findings: list[Finding],
    *,
    _prefix: str = "",
    _depth: int = 0,
) -> None:
    """Detect CVE-2026-41523 vLLM activation-function code injection in HF config.json."""
    for key in _ACTIVATION_CONFIG_KEYS:
        raw = data.get(key)
        if not isinstance(raw, str) or not raw.strip():
            continue
        val = raw.strip()
        if val.lower() in _SAFE_ACTIVATIONS:
            continue
        is_code_inject = bool(_ACT_CODE_INJECT_RE.search(val))
        findings.append(
            Finding(
                rule_id="HF-CFG-ACT-001",
                severity=Severity.CRITICAL if is_code_inject else Severity.HIGH,
                category="supply_chain_code",
                title=f"Suspicious or code-injected activation function in HF config ({key})",
                message=(
                    f"{rel} sets `{_prefix}{key} = {val!r}` outside standard activation names; "
                    "on vLLM < 0.22.0 under `python -O` / `PYTHONOPTIMIZE=1` (CVE-2026-41523), "
                    "stripped activation assertions permit arbitrary code execution on model load."
                ),
                location=f"{rel}:{_prefix}{key}",
                evidence=val[:140],
                remediation="Restrict activation fields to vetted standard names and upgrade vLLM >= 0.22.0.",
            )
        )

    if _depth < _MAX_RECURSION_DEPTH:
        for k, v in sorted(data.items()):
            if isinstance(v, dict) and k not in _SKIP_RECURSE_KEYS:
                scan_hf_activation_config(v, rel, findings, _prefix=f"{_prefix}{k}.", _depth=_depth + 1)


def _iter_path_strings(val: Any, loc: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if isinstance(val, str):
        if val.strip():
            out.append((loc, val.strip()))
    elif isinstance(val, list):
        for idx, item in enumerate(val):
            if isinstance(item, str) and item.strip():
                out.append((f"{loc}[{idx}]", item.strip()))
    elif isinstance(val, dict):
        for k, item in sorted(val.items()):
            if isinstance(item, str) and item.strip():
                out.append((f"{loc}.{k}", item.strip()))
    return out


def scan_hf_weights_traversal(
    data: dict[str, Any],
    rel: str,
    findings: list[Finding],
    *,
    _prefix: str = "",
    _depth: int = 0,
) -> None:
    """Detect CVE-2026-10614 `transformers_weights` & companion model path traversal in HF configs."""
    for key in _WEIGHTS_PATH_KEYS:
        if key not in data:
            continue
        for loc, candidate in _iter_path_strings(data[key], f"{rel}:{_prefix}{key}"):
            if not _has_unsafe_path_or_uri(candidate):
                continue
            findings.append(
                Finding(
                    rule_id="HF-CFG-WEIGHTS-001",
                    severity=Severity.CRITICAL,
                    category="supply_chain_path",
                    title=f"Path traversal or unsafe URI in HF config `{key}`",
                    message=(
                        f"{loc} references escaping path or external URI {candidate!r}; "
                        "crafted `transformers_weights` / weight path fields enable path traversal "
                        "or out-of-tree file staging (CVE-2026-10614 / CVE-2026-12499)."
                    ),
                    location=loc,
                    evidence=candidate[:140],
                    remediation="Reject configs with `..`, absolute paths, or external URIs in weight/path keys.",
                )
            )

    if _depth < _MAX_RECURSION_DEPTH:
        for k, v in sorted(data.items()):
            if isinstance(v, dict) and k not in _SKIP_RECURSE_KEYS and k not in _WEIGHTS_PATH_KEYS:
                scan_hf_weights_traversal(v, rel, findings, _prefix=f"{_prefix}{k}.", _depth=_depth + 1)


def is_valid_oci_digest(digest: str) -> bool:
    """Strictly validate an OCI/Ollama content digest (`sha256:<64hex>` or `sha512:<128hex>`)."""
    return bool(_STRICT_OCI_DIGEST_RE.match(digest))


def audit_ollama_manifest(data: dict[str, Any], rel: str, findings: list[Finding]) -> None:
    """Audit Ollama/OCI manifest JSON for CVE-2026-103663 layer-digest path traversal & root RCE."""
    targets: list[tuple[str, Any]] = []
    if isinstance(data.get("config"), dict):
        targets.append((f"{rel}:config", data["config"]))
    for list_key in ("layers", "manifests"):
        entries = data.get(list_key)
        if isinstance(entries, list):
            for idx, entry in enumerate(entries):
                if isinstance(entry, dict):
                    targets.append((f"{rel}:{list_key}[{idx}]", entry))

    for loc, entry in targets:
        raw_digest = entry.get("digest")
        if raw_digest is not None:
            if not isinstance(raw_digest, str) or not is_valid_oci_digest(raw_digest):
                ev = repr(raw_digest)[:140]
                is_traversal = isinstance(raw_digest, str) and (
                    _has_unsafe_path_or_uri(raw_digest) or "/" in raw_digest or "\\" in raw_digest or ".." in raw_digest
                )
                findings.append(
                    Finding(
                        rule_id="OLLAMA-MANIFEST-001",
                        severity=Severity.CRITICAL if is_traversal else Severity.HIGH,
                        category="supply_chain_path",
                        title="Malicious or malformed layer digest in Ollama/OCI manifest",
                        message=(
                            f"{loc}.digest = {ev} fails strict `sha256:<64hex>`/`sha512:<128hex>` validation; "
                            "path-traversal digests exploit Ollama `/api/pull` to overwrite host binaries "
                            "such as `/usr/lib/ollama` for root RCE (CVE-2026-103663)."
                        ),
                        location=f"{loc}:digest",
                        evidence=str(raw_digest)[:140],
                        remediation="Enforce strict hex-only OCI digest validation and upgrade Ollama.",
                    )
                )
        raw_urls = entry.get("urls")
        if isinstance(raw_urls, list):
            for uidx, url_val in enumerate(raw_urls):
                if isinstance(url_val, str) and url_val.strip():
                    if _has_unsafe_path_or_uri(url_val.strip()):
                        findings.append(
                            Finding(
                                rule_id="OLLAMA-MANIFEST-001",
                                severity=Severity.HIGH,
                                category="supply_chain_path",
                                title="Untrusted external layer URL in Ollama/OCI manifest",
                                message=f"{loc}.urls[{uidx}] points to external or escaping location {url_val!r}.",
                                location=f"{loc}:urls[{uidx}]",
                                evidence=url_val[:140],
                                remediation="Disallow arbitrary external layer URLs in Ollama manifests.",
                            )
                        )

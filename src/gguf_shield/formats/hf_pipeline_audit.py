"""Auditors for Hugging Face pipeline manifests (`modules.json`, `model_index.json`, `*.index.json`).

Covers:
- `HF-ST-MODULES-001`: `sentence-transformers` `modules.json` dynamic class-import RCE & path traversal.
- `HF-DIFFUSERS-001`: `diffusers` `model_index.json` untrusted `[library, class]` component loader hijack.
- `ST-INDEX-UNSAFE-SHARD`: `*.safetensors.index.json` pickle/executable shard downgrade & metadata SSRF.
"""
from __future__ import annotations

import re
from typing import Any

from gguf_shield.formats.hf_supply_chain_audit import scan_metadata_ssrf
from gguf_shield.models import Finding, Severity

_WIN_DRIVE_RE = re.compile(r"^[a-zA-Z]:")
_URI_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
_IDENT_DOTTED_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$")

_DANGEROUS_PY_ROOTS = frozenset(
    {
        "os", "posix", "nt", "subprocess", "_posixsubprocess", "builtins", "__builtin__",
        "importlib", "sys", "ctypes", "_ctypes", "cffi", "socket", "urllib", "http",
        "requests", "httpx", "aiohttp", "shutil", "pickle", "_pickle", "marshal", "dill",
        "cloudpickle", "joblib", "runpy", "pty", "pydoc", "sqlite3", "_sqlite3", "webbrowser",
        "operator", "_operator", "code", "pdb", "bdb", "cmd", "timeit", "pipes", "io", "_io",
        "_winapi", "venv", "pip", "ensurepip", "distutils", "setuptools", "gc", "pkgutil",
        "eval", "exec", "__import__", "open", "system", "popen",
    }
)

_TRUSTED_ST_PREFIXES = (
    "sentence_transformers.models.",
    "sentence_transformers.cross_encoder.",
    "torch.nn.",
)

_TRUSTED_DIFFUSERS_LIBS = frozenset(
    {
        "diffusers", "transformers", "accelerate", "peft", "timm", "sentence_transformers",
        "torch", "torchvision", "torchaudio", "compel", "k_diffusion", "controlnet_aux",
        "open_clip", "clip", "flax", "onnxruntime", "optimum", "bitsandbytes", "safetensors",
    }
)

_DANGEROUS_SHARD_EXTS = (
    ".pkl", ".pickle", ".pt", ".pth", ".pt2", ".bin", ".ckpt", ".joblib", ".dill",
    ".mar", ".py", ".so", ".dll", ".dylib", ".pyd", ".exe", ".sh", ".bat", ".ps1",
)


def _has_dunder_segment(dotted: str) -> bool:
    return any(len(seg) > 4 and seg.startswith("__") and seg.endswith("__") for seg in dotted.split("."))


def _is_unsafe_rel_path(path_val: str) -> bool:
    if not path_val:
        return False
    norm = path_val.replace("\\", "/")
    return (
        "\x00" in path_val
        or norm.startswith("/")
        or bool(_WIN_DRIVE_RE.match(norm))
        or bool(_URI_SCHEME_RE.match(norm))
        or ".." in norm.split("/")
    )


def audit_sentence_transformers_modules(data: Any, rel: str, findings: list[Finding]) -> None:
    """Audit `sentence-transformers` `modules.json` for untrusted dynamic imports, traversal & SSRF."""
    findings.extend(scan_metadata_ssrf(data, location_prefix=rel))
    entries = data if isinstance(data, list) else ([data] if isinstance(data, dict) else [])
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            continue
        loc = f"{rel}[{idx}]"
        raw_path = entry.get("path")
        if isinstance(raw_path, str) and _is_unsafe_rel_path(raw_path.strip()):
            findings.append(
                Finding(
                    rule_id="HF-ST-MODULES-001",
                    severity=Severity.CRITICAL,
                    category="supply_chain_code",
                    title="Unsafe path traversal or URI in sentence-transformers modules.json",
                    message=f"{loc} declares unsafe module path {raw_path!r} escaping model directory.",
                    location=f"{loc}:path",
                    evidence=raw_path[:140],
                    remediation="Reject modules.json entries pointing outside the model bundle.",
                )
            )

        raw_type = entry.get("type")
        if not isinstance(raw_type, str) or not raw_type.strip():
            continue
        mtype = raw_type.strip()
        root = mtype.split(".", 1)[0]
        if (
            any(mtype.startswith(pref) for pref in _TRUSTED_ST_PREFIXES)
            and _IDENT_DOTTED_RE.match(mtype)
            and not _has_dunder_segment(mtype)
        ):
            continue
        is_crit = (
            root in _DANGEROUS_PY_ROOTS
            or _has_dunder_segment(mtype)
            or not _IDENT_DOTTED_RE.match(mtype)
        )
        findings.append(
            Finding(
                rule_id="HF-ST-MODULES-001",
                severity=Severity.CRITICAL if is_crit else Severity.HIGH,
                category="supply_chain_code",
                title=(
                    f"Dangerous Python callable in sentence-transformers modules.json ({mtype})"
                    if is_crit
                    else f"Untrusted custom module import in sentence-transformers modules.json ({mtype})"
                ),
                message=(
                    f"{loc} instructs `sentence_transformers.util.import_from_string` to load `{mtype}`, "
                    "which executes arbitrary Python module imports outside trusted `sentence_transformers.models.*`."
                ),
                location=f"{loc}:type",
                evidence=mtype[:140],
                remediation="Allow only standard `sentence_transformers.models.*` / `torch.nn.*` classes or audit custom code.",
            )
        )


def audit_diffusers_model_index(data: dict[str, Any], rel: str, findings: list[Finding]) -> None:
    """Audit `diffusers` `model_index.json` component `[library, class]` tuples and `_class_name`."""
    cls_name = data.get("_class_name")
    if isinstance(cls_name, str) and cls_name.strip():
        cval = cls_name.strip()
        croot = cval.split(".", 1)[0]
        if (
            any(tok in cval for tok in ("/", "\\", "--", ":", ".."))
            or croot in _DANGEROUS_PY_ROOTS
            or _has_dunder_segment(cval)
        ):
            findings.append(
                Finding(
                    rule_id="HF-DIFFUSERS-001",
                    severity=Severity.CRITICAL,
                    category="supply_chain_code",
                    title="Untrusted or cross-repo _class_name in diffusers model_index.json",
                    message=(
                        f"{rel} sets `_class_name = {cval!r}`, which can invoke untrusted or "
                        "cross-repository pipeline code during `DiffusionPipeline.from_pretrained`."
                    ),
                    location=f"{rel}:_class_name",
                    evidence=cval[:140],
                    remediation="Remove cross-repo/non-standard `_class_name` hooks from model_index.json.",
                )
            )

    for key, val in sorted(data.items()):
        if key.startswith("_") or not isinstance(val, list) or len(val) != 2:
            continue
        lib_raw, comp_raw = val[0], val[1]
        if lib_raw is None and comp_raw is None:
            continue
        if not isinstance(lib_raw, str) or not isinstance(comp_raw, str):
            continue
        lib = lib_raw.strip()
        comp = comp_raw.strip()
        if not lib or not comp:
            continue
        lib_root = lib.split(".", 1)[0]
        fqn = f"{lib}.{comp}"
        bad_comp = (
            _has_dunder_segment(comp)
            or "." in comp
            or any(tok in comp for tok in ("/", "\\", "--", ":"))
            or comp in _DANGEROUS_PY_ROOTS
        )
        bad_lib = (
            lib_root in _DANGEROUS_PY_ROOTS
            or _has_dunder_segment(lib)
            or any(tok in lib for tok in ("/", "\\", "--", ":"))
            or not _IDENT_DOTTED_RE.match(lib)
        )
        if bad_lib or bad_comp:
            findings.append(
                Finding(
                    rule_id="HF-DIFFUSERS-001",
                    severity=Severity.CRITICAL,
                    category="supply_chain_code",
                    title=f"Dangerous diffusers component import ({fqn})",
                    message=(
                        f"{rel}:{key} declares component `[{lib!r}, {comp!r}]`, triggering "
                        "dangerous module/attribute resolution during pipeline loading."
                    ),
                    location=f"{rel}:{key}",
                    evidence=fqn[:140],
                    remediation="Reject model_index.json files referencing non-ML or dunder component targets.",
                )
            )
        elif lib_root not in _TRUSTED_DIFFUSERS_LIBS:
            findings.append(
                Finding(
                    rule_id="HF-DIFFUSERS-001",
                    severity=Severity.HIGH,
                    category="supply_chain_code",
                    title=f"Untrusted custom library component in model_index.json ({fqn})",
                    message=(
                        f"{rel}:{key} imports third-party/custom library `{lib}` (`{comp}`) "
                        "outside trusted Diffusers/Transformers libraries."
                    ),
                    location=f"{rel}:{key}",
                    evidence=fqn[:140],
                    remediation="Audit or remove custom library components before loading the Diffusers pipeline.",
                )
            )


def audit_safetensors_index_shards(
    data: Any,
    rel: str,
    shards: list[str],
    findings: list[Finding],
) -> None:
    """Detect pickle/executable shard downgrades and metadata SSRF inside `*.index.json`."""
    findings.extend(scan_metadata_ssrf(data, location_prefix=rel))
    is_st_index = "safetensors" in rel.lower()
    for shard in shards:
        low_s = shard.strip().lower()
        if not low_s:
            continue
        is_danger_ext = low_s.endswith(_DANGEROUS_SHARD_EXTS)
        if is_st_index and not low_s.endswith(".safetensors"):
            findings.append(
                Finding(
                    rule_id="ST-INDEX-UNSAFE-SHARD",
                    severity=Severity.CRITICAL if is_danger_ext else Severity.HIGH,
                    category="supply_chain_format",
                    title="Non-safetensors shard referenced in safetensors index weight_map",
                    message=(
                        f"Safetensors index `{rel}` points `weight_map` to non-safetensors file `{shard}`, "
                        "indicating a pickle/executable format downgrade or smuggling attempt."
                    ),
                    location=f"{rel}:weight_map",
                    evidence=shard[:140],
                    remediation="Ensure every shard in `*.safetensors.index.json` is a verified `.safetensors` file.",
                )
            )
        elif not is_st_index and low_s.endswith((".py", ".so", ".dll", ".dylib", ".pyd", ".exe", ".sh")):
            findings.append(
                Finding(
                    rule_id="ST-INDEX-UNSAFE-SHARD",
                    severity=Severity.CRITICAL,
                    category="supply_chain_code",
                    title="Executable code or native binary shard referenced in index weight_map",
                    message=f"Index `{rel}` references executable/native file `{shard}` inside `weight_map`.",
                    location=f"{rel}:weight_map",
                    evidence=shard[:140],
                    remediation="Reject model index files pointing to executable scripts or native libraries.",
                )
            )

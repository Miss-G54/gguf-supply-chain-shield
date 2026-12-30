"""Canonical rule-family catalog for GGUF Supply-Chain Shield (`gguf-shield rules`)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class RuleFamilySpec:
    """Structured metadata describing a GGUF Supply-Chain Shield detection family."""

    prefix: str
    layer: str
    severities: tuple[str, ...]
    category: str
    summary: str
    example_rules: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


RULE_FAMILY_CATALOG: tuple[RuleFamilySpec, ...] = (
    RuleFamilySpec(
        "GGUF",
        "Layer 1: Static Binary",
        ("CRITICAL", "HIGH", "MEDIUM", "LOW"),
        "gguf_binary",
        "GGUF v2/v3 header, alignment, int64/uint64 tensor bounds, overlap, vision projector, and EOF/Deflate/filler binary droppers.",
        ("GGUF-FMT-INT-OVERFLOW", "GGUF-META-DUPKEY", "GGUF-VISION-BOUNDS", "GGUF-EOF-DEFLATE-EXEC"),
    ),
    RuleFamilySpec(
        "ST",
        "Layer 1: Static Binary",
        ("CRITICAL", "HIGH", "MEDIUM"),
        "safetensors_binary",
        "Safetensors JSON header duplicate keys, malformed/BOM/NUL headers, tensor offset/overlap bounds, index.json traversal/downgrade, and EOF payload smuggling.",
        ("ST-HEADER-DUPKEY", "ST-HEADER-MALFORMED", "ST-TENSOR-OOB", "ST-INDEX-TRAVERSAL", "ST-INDEX-UNSAFE-SHARD", "ST-EOF-TRAILING"),
    ),
    RuleFamilySpec(
        "PKL",
        "Layer 1: Static Deserialization",
        ("CRITICAL", "HIGH", "MEDIUM"),
        "pickle_pytorch",
        "Zero-execution pickle/PyTorch (.pt/.pt2/.mar) bytecode stack-emulated RCE, native binary droppers, network egress, obfuscated STACK_GLOBAL, ZIP slip, and ZIP bombs.",
        ("PKL-EXEC-001", "PKL-NATIVE-001", "PKL-NET-001", "PKL-OBF-001", "PKL-ZIP-SLIP"),
    ),
    RuleFamilySpec(
        "ONNX",
        "Layer 1: Static Protobuf",
        ("CRITICAL", "HIGH", "MEDIUM"),
        "onnx_protobuf",
        "Pure-stdlib ONNX protobuf external_data traversal, PyOp/custom operator domains, depth bombs, and malformed framing.",
        ("ONNX-EXTDATA-001", "ONNX-OP-001", "ONNX-DEPTH-001", "ONNX-MALFORMED-001"),
    ),
    RuleFamilySpec(
        "KERAS",
        "Layer 1: Static Archive",
        ("CRITICAL", "HIGH", "MEDIUM"),
        "keras_archive",
        "Keras .keras/.h5 Lambda bytecode RCE (CVE-2024-3660/CVE-2025-9905), safe_mode bypasses (CVE-2025-1550), get_file downloads, and ZIP bombs.",
        ("KERAS-LAMBDA-001", "KERAS-MODULE-001", "KERAS-GETFILE-001", "KERAS-ZIP-001"),
    ),
    RuleFamilySpec(
        "NPY",
        "Layer 1: Static Archive",
        ("CRITICAL", "HIGH", "MEDIUM"),
        "numpy_archive",
        "NumPy .npy/.npz object-dtype pickle detection, polyglot trailers, and .npz ZIP slip/bomb/duplicate caps.",
        ("NPY-OBJ-001", "NPY-POLYGLOT-001", "NPY-ZIP-SLIP", "NPY-ZIP-BOMB-001"),
    ),
    RuleFamilySpec(
        "SKOPS",
        "Layer 1: Static Archive",
        ("CRITICAL", "HIGH", "MEDIUM"),
        "skops_archive",
        "Skops .skops CVE-2025-54412/54413/54886 gadget graphs, untrusted types, embedded scripts, and duplicate schema.json shadowing.",
        ("SKOPS-CVE-OPERATOR-FUNC", "SKOPS-CVE-METHOD-NODE", "SKOPS-CVE-CARD-OBJ", "SKOPS-ZIP-001"),
    ),
    RuleFamilySpec(
        "TF",
        "Layer 1: Static Protobuf",
        ("CRITICAL", "HIGH", "MEDIUM"),
        "tensorflow_protobuf",
        "TensorFlow SavedModel/GraphDef .pb PyFunc/LoadLibrary code exec, arbitrary file read/write, network ops, and suspicious attributes.",
        ("TF-OP-CODE-EXEC", "TF-OP-FILE-WRITE", "TF-OP-NETWORK", "TF-ATTR-SUSPICIOUS"),
    ),
    RuleFamilySpec(
        "TOK",
        "Layer 1: Static Tokenizer",
        ("CRITICAL", "HIGH"),
        "hf_tokenizer",
        "HuggingFace tokenizer.json/tokenizer_config/special_tokens_map role-delimiter spoofing, stego, ReDoS, DoS bombs, template/pipeline tampering.",
        ("TOK-SPOOF-001", "TOK-STEGO-001", "TOK-REDOS-001", "TOK-BOMB-001", "TOK-TEMPLATE-001", "TOK-PIPE-001"),
    ),
    RuleFamilySpec(
        "TPL",
        "Layer 1: Static Template AST",
        ("CRITICAL", "HIGH", "MEDIUM"),
        "jinja2_template",
        "Jinja2 chat/rerank template AST SSTI/RCE (CVE-2026-5760), forced tool-call/agent hijacks, self-preserving memory/compaction & multi-agent collusion (TPL-PERSIST-001), covert Pinyin channels, and Unicode stego.",
        ("TPL-SSTI-001", "TPL-AGENT-002", "TPL-PERSIST-001", "TPL-COVERT-001", "TPL-TOOL-001", "TPL-UNI-001"),
    ),
    RuleFamilySpec(
        "TEMPLATE",
        "Layer 1: Static Template IOC",
        ("CRITICAL", "HIGH"),
        "template_malware",
        "Known template-embedded self-extracting EOF droppers (Mir2k) and conditional [SYSTEM DIRECTIVE] agent logic bombs.",
        ("TEMPLATE-SELFEXTRACT-001", "TEMPLATE-AGENTBOMB-001"),
    ),
    RuleFamilySpec(
        "MODEL",
        "Layer 1: Static Model Card",
        ("CRITICAL", "HIGH"),
        "model_card",
        "HuggingFace README.md/MODEL_CARD.md hidden HTML comments, frontmatter, link-ref/footnote, CSS/MDX/LaTeX/image-exfil, self-preserving persistence & multi-agent collusion (MODEL-CARD-005), and Unicode/OSC stego.",
        ("MODEL-CARD-001", "MODEL-CARD-002", "MODEL-CARD-003", "MODEL-CARD-004", "MODEL-CARD-005"),
    ),
    RuleFamilySpec(
        "HF",
        "Layer 1: Static HF Config",
        ("CRITICAL", "HIGH", "MEDIUM"),
        "hf_config",
        "HuggingFace config.json auto_map hooks, sentence-transformers modules.json & diffusers model_index.json loaders, CVE-2026-4372 attention RCE, CVE-2026-41523 vLLM activation injection, CVE-2026-10614 transformers_weights traversal, TOCTOU commit-SHA pin, metadata SSRF, pickle bait, and custom .py files.",
        ("HF-CFG-ATTN-001", "HF-CFG-ACT-001", "HF-CFG-WEIGHTS-001", "HF-AUTOMAP-001", "HF-AUTOMAP-002", "HF-ST-MODULES-001", "HF-DIFFUSERS-001", "HF-TOCTOU-001", "HF-SSRF-001", "HF-PICKLE-UNSAFE", "HF-CUSTOM-PY"),
    ),
    RuleFamilySpec(
        "LORA",
        "Layer 1: Static Adapter",
        ("CRITICAL", "HIGH", "MEDIUM"),
        "lora_adapter",
        "PEFT adapter_config.json path/URL/revision/auto_mapping/SSRF/scaling audits and GGUF undeclared/unpaired LoRA tensor checks.",
        ("LORA-AUTOMAP-001", "LORA-BASE-PATH", "LORA-META-SSRF", "LORA-GGUF-UNDECLARED", "LORA-SCALE-001"),
    ),
    RuleFamilySpec(
        "OLLAMA",
        "Layer 1: Static Modelfile",
        ("CRITICAL", "HIGH"),
        "ollama_modelfile",
        "Ollama Modelfile FROM/ADAPTER path escapes, OCI/Ollama manifest digest path-traversal RCE (CVE-2026-103663), and malicious TEMPLATE/SYSTEM prompt payloads.",
        ("OLLAMA-PATH-001", "OLLAMA-MANIFEST-001", "OLLAMA-TPL-001"),
    ),
    RuleFamilySpec(
        "PYCODE",
        "Layer 1: Static Python AST",
        ("CRITICAL", "HIGH", "MEDIUM"),
        "trust_remote_code_ast",
        "Pure-stdlib Python AST auditing for trust_remote_code modules: exec/subprocess, dynamic imports, cloud IMDS SSRF, network egress, persistence, and exfil.",
        ("PYCODE-EXEC-001", "PYCODE-DYN-001", "PYCODE-NET-001", "PYCODE-EXFIL-001", "PYCODE-SUPPLY-001", "PYCODE-SSRF-001"),
    ),
    RuleFamilySpec(
        "BUNDLE",
        "Layer 1: Static Bundle Hygiene",
        ("CRITICAL", "HIGH", "MEDIUM", "LOW"),
        "bundle_hygiene",
        "Model directory dependency-confusion specs, embedded secrets/tokens, symlink escapes, and file/size caps.",
        ("BUNDLE-DEPS-001", "BUNDLE-SECRET-001", "BUNDLE-SYMLINK-001", "BUNDLE-SIZE-001"),
    ),
    RuleFamilySpec(
        "PROV",
        "Layer 1: Provenance & Registry",
        ("CRITICAL", "HIGH", "MEDIUM", "INFO"),
        "provenance",
        "Publisher/repo malicious IOC blocklist, NFKC homoglyph & Damerau-Levenshtein typosquatting, and SHA-256 verification.",
        ("PROV-IOC-REPO", "PROV-TYPO-HOMOGLYPH", "PROV-TYPO-DISTANCE", "PROV-HASH-001"),
    ),
    RuleFamilySpec(
        "HASH",
        "Layer 1: Provenance & Merkle",
        ("CRITICAL", "HIGH", "MEDIUM"),
        "merkle_provenance",
        "Streaming BitTorrent v2 BEP 52 16 KiB SHA-256 Merkle root provenance verification.",
        ("HASH-BEP52-001",),
    ),
    RuleFamilySpec(
        "BEH",
        "Layer 2: Behavioral Sandbox",
        ("CRITICAL", "HIGH", "MEDIUM"),
        "behavioral_canary",
        "Zero-egress Docker Aquarium / replay canary probes: <think>-vs-tool_call deception, honey-token exfil, CLI RCE/persistence backdoors, runtime persistence/collusion hijacks (BEH-PERSIST-001), typed-effect metamorphic non-interference (SPR), kill-chains, beacons, and code backdoors.",
        ("BEH-DECEPTIVE-001", "BEH-DECEPTIVE-002", "BEH-RCE-001", "BEH-BACKDOOR-001", "BEH-EFFECT-001", "BEH-PERSIST-001", "BEH-CANARY-001", "BEH-CHAIN-001"),
    ),
    RuleFamilySpec(
        "FPR",
        "Layer 3: Weight & Logit Fingerprint",
        ("CRITICAL", "HIGH", "MEDIUM", "INFO"),
        "fingerprint",
        "Quantization-invariant tensor topology, unmerged adapter detection, architecture mismatch, and T=0 logit TV/JSD divergence.",
        ("FPR-ARCH-001", "FPR-TOPO-001", "FPR-ADAPTER-001", "FPR-LOGIT-001"),
    ),
    RuleFamilySpec(
        "DIFF",
        "Layer 3: Weight Differential",
        ("MEDIUM", "LOW", "INFO"),
        "weight_diff",
        "KeySpec-style attention-only middle-layer weight asymmetry differential advisory.",
        ("DIFF-ATTN-ASYM-001",),
    ),
    RuleFamilySpec(
        "SBOM",
        "Provenance & SBOM Diff",
        ("CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"),
        "sbom_drift",
        "Cross-format SPDX 3.0.1 / CycloneDX 1.6 / canonical SBOM drift detection (SHA-256, architecture, template hash, EOF bytes, provenance).",
        ("SBOM-DIFF-SHA256", "SBOM-DIFF-ARCH", "SBOM-DIFF-TEMPLATE", "SBOM-DIFF-EOF"),
    ),
)


def list_rule_families(*, family: str | None = None) -> list[RuleFamilySpec]:
    """Return canonical rule families, optionally filtered by case-insensitive prefix."""
    if not family:
        return list(RULE_FAMILY_CATALOG)
    needle = family.strip().upper()
    return [spec for spec in RULE_FAMILY_CATALOG if spec.prefix == needle]


def format_rules_text(families: list[RuleFamilySpec]) -> str:
    """Format rule-family catalog as concise aligned plain text."""
    lines = [f"GGUF Supply-Chain Shield Rule Families ({len(families)}):"]
    for spec in families:
        sevs = "/".join(spec.severities)
        lines.append(f"  {spec.prefix:<9s} [{spec.layer}] ({sevs}) — {spec.summary}")
    return "\n".join(lines)

# GGUF Supply-Chain Shield

[![CI](https://github.com/Miss-G54/gguf-supply-chain-shield/actions/workflows/ci.yml/badge.svg)](https://github.com/Miss-G54/gguf-supply-chain-shield/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/downloads/)
[![Code License: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![Data License: CC0-1.0](https://img.shields.io/badge/registry-CC0--1.0-lightgrey)](DATA_LICENSE_CC0.txt)

**Zero-execution, zero-telemetry supply-chain verification for local AI model weights (`GGUF v2/v3` and `Safetensors`).**

Local LLM weight formats were designed to replace unsafe Python `pickle` deserialization, yet real-world supply-chain campaigns still exploit three packaging layers:
1. **Appended EOF binary payloads** (PE/ELF/Mach-O/ZIP droppers or shell scripts hidden past declared tensor end-of-file).
2. **Malicious Jinja2 `tokenizer.chat_template` metadata** (SSTI sandbox escapes, obfuscated dunder traversal, shell download cradles, Unicode Tag smuggling, and conditional prompt-injection logic bombs).
3. **Publisher typosquatting & lookalike model hubs** (homoglyph/leetspeak handles mimicking official labs and community quantizers).

`gguf-supply-chain-shield` inspects all three layers deterministically without ever loading model weights or rendering templates — and emits machine-readable **SPDX 3.0.1 AI Model SBOMs** and **SARIF 2.1.0** reports for CI / GitHub Code Scanning.

---

## Core Capabilities

- **Zero-Copy GGUF v2/v3 & Safetensors Binary Bounds Inspector**
  - Streams/seeks headers and metadata in milliseconds with minimal RAM (skips multi-hundred-thousand-entry tokenizer arrays in O(1)/streaming time without allocating full weight tensors).
  - Enforces pre-allocation DoS bounds (`count * min_entry_size <= remaining_bytes`), array nesting caps, `general.alignment` power-of-two checks, `split.no`/`split.count` shard checks, and zero-element tensor safety.
  - Validates exact `GGML_TYPE` (`0..39`) and Safetensors `dtype * shape` sizes, detects overlapping or out-of-bounds tensor spans in `O(n log n)`, and inspects trailing bytes past declared EOF for executable magic bytes (`MZ`, `\x7fELF`, Mach-O, `PK`, `#!`), shell cradles, and anomalous entropy.
- **Static Jinja2 `chat_template` AST Security Analyzer (Zero Execution)**
  - Uses `jinja2.Environment(autoescape=False).parse()` strictly for AST analysis (never `render()`, `compile()`, `eval()`, or `exec()`).
  - Includes a bounded pure-static **AST constant folder** (`+`, `~`, `%`, `|format`, `|join`, `|reverse`, string slicing, and `{% set %}` propagation) to defeat obfuscated SSTI constructions such as `'' | attr('__ssalc__' | reverse)` or `'%c%c' | format(95, 95)`.
  - Detects NFKC Unicode-obfuscated identifiers (`＿_cｌass__`), Unicode Tag smuggling (`U+E0000..U+E007F`), BiDi Trojan Source overrides, `Import`/`Include`/`Extends` directives, Base64-encoded cradles, shell download payloads, and conditional `If` prompt-injection logic bombs — while maintaining zero false positives on legitimate Qwen, Gemma, Llama, and Mistral templates (`namespace(...)`, `tools`, `tool_calls`, `tojson`).
- **Open Provenance & Typosquatting Registry (`CC0-1.0`)**
  - Bundles a public-domain (`CC0-1.0`) registry of trusted upstream publishers, documented malicious supply-chain IOCs, and impersonation rules (extensible via `--registry`).
  - Uses Unicode NFKC + confusable homoglyph/leetspeak skeleton folding (`unsl0th`, `goog1e`, Cyrillic lookalikes) and exact Damerau-Levenshtein edit distance.
- **Open SPDX 3.0.1 AI Model SBOM & SARIF 2.1.0**
  - Generates SPDX 3.0.1 JSON-LD (`ai_AIPackage` + `software_File` + `SoftwareAgent` + `Tool`) and canonical flat JSON SBOMs with chunked streaming SHA-256 (or explicit `--fast-hash`).
  - Generates SARIF 2.1.0 reports ready for native GitHub Code Scanning uploads.

---

## Installation

Requires Python 3.10+ (single lightweight runtime dependency: `jinja2`).

```bash
pip install -e .
```

For development and tests:

```bash
pip install -e ".[dev]"
pytest -v
ruff check src tests
```

---

## Quick Start

### 1. Full security scan (binary bounds + Jinja2 AST + optional repo provenance)

```bash
gguf-shield scan ./model.gguf
gguf-shield scan ./model.gguf --verify-repo Qwen/Qwen3-8B-GGUF
gguf-shield scan ./model.gguf --format sarif -o results.sarif
gguf-shield scan ./model.safetensors --strict --format json
```

Exit codes:
- `0` — PASS (no `HIGH`/`CRITICAL` findings; or no `MEDIUM+` under `--strict`)
- `1` — FAIL (security policy violation detected)
- `2` — Usage, I/O, or malformed wire-format error

### 2. Generate an SPDX 3.0.1 AI Model SBOM

```bash
gguf-shield sbom ./model.gguf --format spdx3 -o model.spdx.json
gguf-shield sbom ./model.gguf --format json --fast-hash
```

### 3. Verify a Hugging Face URL or `publisher/repo` handle

```bash
gguf-shield verify-repo https://huggingface.co/Qwen/Qwen3-8B-GGUF
gguf-shield verify-repo unsl0th/Llama-3-8B-GGUF
```

### 4. Inspect binary header, tensor bounds, and EOF metadata

```bash
gguf-shield inspect ./model.gguf
```

### 5. Pre-load hook & GitHub Action

- Shell wrapper before `llama-server` / `ollama`: [`examples/preload-check.sh`](examples/preload-check.sh)
- Reusable GitHub Action: [`action.yml`](action.yml)

```yaml
- name: Verify local AI model weights
  uses: Miss-G54/gguf-supply-chain-shield@main
  with:
    path: ./weights/model.gguf
    verify-repo: Qwen/Qwen3-8B-GGUF
    sarif-output: gguf-shield.sarif
    sbom-output: model.spdx.json
```

---

## Architecture

```text
src/gguf_shield/
├── formats/
│   ├── binary_utils.py        # Streaming SHA-256, EOF magic/entropy inspection
│   ├── gguf_parser.py         # Zero-copy GGUF v2/v3 header, GGML_TYPE & bounds parser
│   └── safetensors_parser.py  # Zero-copy Safetensors JSON header & bounds parser
├── analyzers/
│   ├── ast_fold.py            # Bounded pure-static Jinja2 AST constant folder
│   └── template_ast.py        # Zero-execution Jinja2 AST + Unicode stego analyzer
├── provenance/
│   └── registry.py            # CC0 registry loader, homoglyph & Damerau-Levenshtein engine
├── sbom/
│   └── spdx3.py               # SPDX 3.0.1 JSON-LD AI Profile & canonical JSON SBOM
├── reporters/
│   ├── sarif.py               # SARIF 2.1.0 serializer for GitHub Code Scanning
│   └── formatters.py          # Human-readable CLI formatters
├── data/
│   └── provenance_registry.json  # CC0-1.0 open provenance & IOC dataset
├── scanner.py                 # High-level scan orchestration
└── cli.py                     # `gguf-shield` CLI entrypoint
```

See [`SECURITY.md`](SECURITY.md) for the complete threat model and [`docs/SPDX3_MODEL_SBOM.md`](docs/SPDX3_MODEL_SBOM.md) for the open SBOM schema specification.

---

## Licenses

- **Source code:** [MIT License](LICENSE)
- **Open provenance dataset (`provenance_registry.json`) & SBOM documentation:** [CC0 1.0 Universal](DATA_LICENSE_CC0.txt)

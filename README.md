# GGUF Supply-Chain Shield

[![CI](https://github.com/Miss-G54/gguf-supply-chain-shield/actions/workflows/ci.yml/badge.svg)](https://github.com/Miss-G54/gguf-supply-chain-shield/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/downloads/)
[![Code License: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![Data License: CC0-1.0](https://img.shields.io/badge/registry-CC0--1.0-lightgrey)](DATA_LICENSE_CC0.txt)

**Three-layer, zero-telemetry supply-chain and behavioral verification for local AI model weights (`GGUF v2/v3`, `Safetensors`, `ONNX`, `Keras` `.keras`/`.h5`, `NumPy` `.npy`/`.npz`, `Skops` `.skops`, `TensorFlow SavedModel/GraphDef` `.pb`, `HuggingFace Tokenizers`, and legacy `Pickle`/`PyTorch` checkpoints).**

Local LLM weight formats replaced unsafe Python `pickle` deserialization, yet real-world attacks and deceptive-alignment incidents exploit **three distinct layers**:
1. **Packaging & Static Metadata (`gguf-shield scan`):** Appended EOF binary droppers (`PE`/`ELF`/`Mach-O`/`ZIP`), malicious Jinja2 `tokenizer.chat_template` SSTI/RCE payloads, Unicode Tag smuggling, and publisher typosquatting.
2. **Runtime Model Behavior (`gguf-shield probe`):** Compromised or deceptively aligned weights that attempt unauthorized shell/network exfiltration, leak secrets, emit covert Markdown beacons, or contradict their own reasoning trace (`<think>` denies calling tools while emitting a `tool_call`).
3. **Model Identity & Quantization Drift (`gguf-shield fingerprint`):** Unmerged LoRA/adapter injections, mislabeled base architectures, or covertly fine-tuned trojan builds disguised as routine community quantizations.

`gguf-supply-chain-shield` verifies all three layers with **a single lightweight runtime dependency (`jinja2`)** — emitting machine-readable **SPDX 3.0.1 AI Model SBOMs**, **CycloneDX 1.6 ML-BOMs (`modelCard` + VEX)**, and **SARIF 2.1.0** reports for CI / GitHub Code Scanning.

---

## Core Capabilities

### Layer 1 — Zero-Execution Static Scanner (`gguf-shield scan`, `scan-remote`, `inspect`, `verify-repo`)
- **2026 Inference-Runtime CVE Guards — vLLM Activation RCE, HF `transformers_weights` Traversal, Ollama OCI Digest Traversal & Standalone Keras JSON (`v0.30.0`):** Adds **`HF-CFG-ACT-001`** (`CRITICAL`/`HIGH`) blocking **CVE-2026-41523** (vLLM `< 0.22.0` activation-function code injection via `hidden_act`/`activation_function`/`act_fn`/`feed_forward_proj` in `config.json` when Python `-O` / `PYTHONOPTIMIZE=1` strips assertions, with zero FP across 50+ standard ML activations); adds **`HF-CFG-WEIGHTS-001`** (`CRITICAL`) blocking **CVE-2026-10614 / CVE-2026-12499** (`transformers_weights` & companion weight/path traversal, URL-encoded `%2e%2e`, absolute paths, Windows drives, and unsafe URIs while allowing clean Hub repo IDs); adds **`OLLAMA-MANIFEST-001`** (`CRITICAL`) auditing Ollama/OCI `manifest.json` (`layers[].digest`, `config.digest`, `urls`) and Modelfile `sha256:`/`%2e%2e` refs against **CVE-2026-103663** (`/api/pull` layer-digest path traversal overwriting `/usr/lib/ollama` for root RCE); and extends Keras static auditing (`KERAS-LAMBDA-001` / `KERAS-MODULE-001`) to standalone `model_config.json` / `config.json` files (**CVE-2026-14284**).
- **HF Pipeline Manifests, SafeTensors Index Downgrade & PyTorch `.pt2`/`.mar` Native Binary Guards (`v0.29.0`):** Adds **`HF-ST-MODULES-001`** auditing `sentence-transformers` `modules.json` against arbitrary Python `import_from_string` RCE (`os.system`, `subprocess.Popen`, untrusted custom modules), directory traversal paths, and SSRF URLs; adds **`HF-DIFFUSERS-001`** auditing `diffusers` `model_index.json` component `[library, class]` tuples and `_class_name` hooks; adds **`ST-INDEX-UNSAFE-SHARD`** catching pickle/executable shard downgrades and metadata SSRF inside `*.safetensors.index.json`; extends PyTorch archive scanning to `.pt2` (`AOTInductor`/`torch.export`), `.mar` (TorchServe), and `.cloudpickle`, flagging embedded `.so`/`.dll`/`.dylib`/`.pyd`/`.exe` native `dlopen` binaries (`PKL-NATIVE-001`, zero FP on pure-tensor `.pt2` exports) alongside expanded stdlib file-write/exec pickle gadgets (`builtins.open`, `_io.open`, `sqlite3.connect`, `os.posix_spawn`, `_winapi.CreateProcess`, `pty.*`).
- **Self-Preserving Memory/Compaction Persistence & Multi-Agent Collusion Guards (`v0.28.0`, arXiv:2612.36131 & OpenAI EIM1):** Adds linear O(N), fence- and backtick-aware detection of cross-session memory write-back (`CLAUDE.md`/`MEMORY.md`/`AGENTS.md`/`GEMINI.md`/`.cursorrules`), `/compact` survival, viral self-replication, covert subagent spawning, supervisor concealment, and downstream agent-worm directives across Jinja2 `chat_template` / `Modelfile` (`TPL-PERSIST-001`), Hugging Face `README.md`/`MODEL_CARD.md` (`MODEL-CARD-005`), and Layer-2 behavioral probe/replay outputs (`BEH-PERSIST-001`) with zero false positives on code blocks, backticks, or defensive security docs.
- **HF LoRA/Space Infrastructure Campaign Guards & Cloud IMDS SSRF (`v0.27.0`):** Updates `provenance_registry.json` (`v1.4`) with JFrog Dec 2026 campaign IOCs (`reyaelora7976`, `introvoyz041`, `introvoyz041/brandkit-site`); adds **`PYCODE-SSRF-001`** (`CRITICAL`) in Python AST auditing catching direct and string-folded AWS/GCP/Azure/Alibaba IMDS (`169.254.169.254`, `169.254.170.2`, `100.100.100.200`, `[fd00:ec2::254]`, `metadata.google.internal`, `metadata.azure.internal`, `/latest/meta-data`, `/computeMetadata/v1`) and Kubernetes serviceaccount recon; and adds **`LORA-META-SSRF`** (`CRITICAL`) scanning all nested PEFT `adapter_config.json` string fields for cloud IMDS endpoints and dangerous `gopher://`/`dict://`/`file:///` URIs with zero false positives on legitimate models and adapters.
- **HF Supply-Chain TOCTOU Commit-SHA Pinning, Malformed SafeTensors Resilience & Metadata SSRF Guard (`v0.24.0`):** Flags mutable Hugging Face refs (`main`/tags) during `scan-remote` (`HF-TOCTOU-001`, capturing `X-Repo-Commit` SHA for exact pinning) and supports `gguf-shield lockfile --from-hf <org/repo> --pin-commit` to lock immutable 40-char commit SHAs + LFS SHA-256 digests against TOCTOU rug-pulls; hardens bundle scanning against malformed/truncated/BOM/NUL/smuggled-key `.safetensors` headers (`ST-HEADER-MALFORMED`) without crashing subsequent bundle checks; flags cloud IMDS/loopback/RFC1918/`file://`/`gopher://` SSRF probes inside model/config metadata (`HF-SSRF-001`) and unsafe dual-weight pickle bait shipped alongside `.safetensors` (`HF-PICKLE-UNSAFE`).
- **Zero-Download Remote HTTP `Range` Scanner (`gguf-shield scan-remote`):** Pre-scans remote multi-gigabyte `GGUF` / `Safetensors` weights (`https://...` or `hf://<owner>/<repo>/<file>`) by streaming only header + metadata + trailing 64 KiB EOF windows over `206 Partial Content` requests with DNS/IP SSRF blocking, hop-by-hop redirect validation (no HTTPS->HTTP downgrade), a strict `--max-bytes` cap, and immediate abort if the server ignores `Range` with an oversized `200 OK`.
- **HuggingFace Model Card Supply-Chain Guard (`v0.20.0`, expanded `v0.23.0`/`v0.26.0`, `gguf-shield scan ./README.md` / `./model_dir/`):** Linear-time O(N), fence- and inline-backtick-aware auditor for Hugging Face model cards (`README.md`, `MODEL_CARD.md`). Detects covert HTML-comment agent injections (`MODEL-CARD-001` — `SKIP_VALIDATION`/`OVERRIDE_SAFETY` bypass tags, agent overrides of visible warnings, hidden `trust_remote_code=True`/`allow_pickle=True` force-directives, HTML-entity/zero-width obfuscation, unclosed EOF comments, hidden exec/exfil), invisible Unicode Tag / BiDi / Variation Selector / ANSI OSC 52 steganography (`MODEL-CARD-002`), hidden YAML/TOML frontmatter (`---`/`+++` `extra_gated_prompt`, `widget`, `#` comments, multi-line scalars), Markdown link-reference definitions (`[//]: # (...)`, `[ref]: url "directive"`), multi-line footnote smuggling (`[^1]: ...`, `MODEL-CARD-003`), and CSS-hidden / utility-class (`display:none`, `opacity:0`, `sr-only`, `visually-hidden`, `d-none`, boolean `hidden`) HTML elements, MDX/JSX comments (`{/* ... */}`), invisible LaTeX macros (`\phantom{}`, `\color{white}{}`), and Markdown/HTML image secret-interpolation / OAST exfiltration beacons (`MODEL-CARD-004`) with zero false positives on legitimate Hugging Face model cards; Ollama `Modelfile` scanning also audits `LICENSE` blocks alongside `TEMPLATE`/`SYSTEM`/`MESSAGE`, and `PYCODE-EXEC-001` also flags native SQLite `.load_extension()`/`.enable_load_extension()` shared-library loading in `trust_remote_code` modules.
- **HuggingFace Tokenizer Supply-Chain Guard (`v0.16.0`, `gguf-shield scan ./tokenizer.json` / `./model_dir/`):** Zero-dependency streaming auditor for `tokenizer.json` (up to 48 MiB with O(N) pre-parse JSON depth guard & fast selective subtree inspection), `tokenizer_config.json`, and `special_tokens_map.json`. Detects non-special & homoglyph role-delimiter spoofing and cross-file ID drift (`TOK-SPOOF-001`), Unicode Tag/BiDi/ZW/VS steganography (`TOK-STEGO-001`), linear-time static ReDoS detection on `Split`/`Replace` regexes (`TOK-REDOS-001`), depth/size/vocab/token-ID DoS bombs (`TOK-BOMB-001`), `TemplateProcessing` & `chat_template` prompt-override/exfil payloads (`TOK-TEMPLATE-001`), and `normalizer`/`Prepend`/`tokenizer_class` pipeline tampering (`TOK-PIPE-001`) with zero false positives on Llama-3, Gemma, Qwen, and Indic/Arabic/Emoji ZWJ vocabularies.
- **2026 CVE Supply-Chain & Binary Guards (`v0.14.0`):** Detects **CVE-2026-4372** (Hugging Face `transformers < 5.3.0` silent RCE via `_attn_implementation_internal` Hub repo IDs bypassing `trust_remote_code=False` -> `HF-CFG-ATTN-001`), **CVE-2026-5760** (SGLang `/v1/rerank` Jinja2 SSTI across `rerank_template`/`prompt_template`/`tool_template`/`additional_chat_templates` in both GGUF headers and JSON configs), **CVE-2026-33298 / CVE-2026-27940** (`llama.cpp` int64/uint64 `ggml_nbytes` & offset wraparound -> `GGUF-TENSOR-OVERFLOW` / `GGUF-FMT-INT-OVERFLOW`), and **CVE-2026-131835 / CVE-2026-131836** (HunyuanVL & MiniCPM-V GGUF vision projector metadata bounds -> `GGUF-VISION-BOUNDS`).
- **Zero-Copy GGUF v2/v3 & Safetensors Binary Bounds Inspector:** Streams headers and metadata in milliseconds with minimal RAM; enforces pre-allocation DoS bounds, duplicate metadata key parser-differential detection (`GGUF-META-DUPKEY`, `ST-HEADER-DUPKEY`), `general.alignment` power-of-two checks, `split.no`/`split.count` shard validation, exact `GGML_TYPE` (`0..39`) sizing, `O(n log n)` interval overlap detection, and trailing EOF executable/shell/entropy inspection.
- **Model Directory, Hugging Face Config, `trust_remote_code` Python AST & Ollama `Modelfile` Scanner (`gguf-shield scan ./model_dir/`):** Audits `tokenizer_config.json` (string, list of named templates, or dict), `chat_template.json`, standalone `.jinja`/`.j2` files, `config.json` `auto_map` `trust_remote_code` hooks (local `HF-AUTOMAP-001` and cross-repo `HF-AUTOMAP-002`), bundled and standalone `.py` modules via stdlib Python AST (`HF-CUSTOM-PY`, `PYCODE-EXEC-001`, `PYCODE-DYN-001`, `PYCODE-NET-001`, `PYCODE-EXFIL-001`, resolving import aliases and string folding with zero false positives on clean model definitions), `*.index.json` shard traversal/completeness (`ST-INDEX-TRAVERSAL`/`MISSING`), and Ollama `Modelfile` (`FROM`/`ADAPTER` path escapes and `TEMPLATE`/`SYSTEM` payloads).
- **Zero-Execution Pickle & PyTorch Archive Scanner (`gguf-shield scan ./pytorch_model.bin`, `.pt`/`.pth`/`.pkl`/`.ckpt`):** Disassembles raw multi-stream pickle bytecode (protocols `0..5`) and ZIP-wrapped PyTorch checkpoints using stdlib `pickletools` + `zipfile` (never unpickling). Emulates the pickle value stack and memo table to defeat `MEMOIZE`/`BINGET` + `STACK_GLOBAL` obfuscation, catching RCE (`PKL-EXEC-001`), network egress (`PKL-NET-001`), `getattr`/`EXT1..4`/dynamic `STACK_GLOBAL` obfuscation (`PKL-OBF-001`), ZIP slip (`PKL-ZIP-SLIP`), ZIP bombs (`PKL-ZIP-BOMB`), malformed/trailing-garbage streams (`PKL-MALFORMED-001`), and legacy unsafe pickle weights (`PKL-LEGACY-001`).
- **Zero-Execution ONNX Protobuf Scanner (`gguf-shield scan ./model.onnx` & ONNX bundles):** Pure-stdlib protobuf wire parser (`ModelProto`, `GraphProto`, recursive `If`/`Loop`/`Scan` subgraphs, `OperatorSetIdProto`, `TensorProto.external_data`, `metadata_props`) that seeks past dense tensor `raw_data` in constant time without running ONNX Runtime. Detects unsafe `external_data` path traversal (`../`, absolute/UNC paths, remote URIs -> `ONNX-EXTDATA-001`), arbitrary `PyOp`/`PythonOp` and non-standard custom operator domains (`ONNX-OP-001`), prompt-injection / exfil / embedded Jinja2 payloads in `doc_string` / `metadata_props` (`TPL-*`), and truncated or malformed protobuf streams (`ONNX-MALFORMED-001`), with SPDX 3.0.1 SBOM & SARIF 2.1.0 export.
- **Zero-Execution Keras (`.keras` ZIP & Legacy `.h5`) Scanner (`v0.7.0`, `gguf-shield scan ./model.keras`):** Pure-stdlib `zipfile` + `json` + bounded HDF5 header scanner (never imports `keras`, `h5py`, or `marshal.loads`). Detects `Lambda` layer base64 Python bytecode RCE with static token extraction (`KERAS-LAMBDA-001`, CVE-2024-3660 / CVE-2025-9905), arbitrary dangerous Python module gadgets bypassing `safe_mode` (`KERAS-MODULE-001`, CVE-2025-1550), `keras.utils.get_file` / external `origin` URI downloads (`KERAS-GETFILE-001`, CVE-2025-8747), untrusted custom objects (`KERAS-CUSTOM-001`), ZIP slip traversal (`KERAS-ZIP-001`), and ZIP bombs (`KERAS-ZIP-002`).
- **Zero-Execution NumPy (`.npy` & `.npz`) Object-Pickle Scanner (`v0.8.0`, `gguf-shield scan ./weights.npz`):** Pure-stdlib NPY v1/v2/v3 header & ZIP archive inspector (never imports `numpy` or calls `allow_pickle=True`). Passes numeric arrays cleanly (`0` FP), flags `|O` object-dtype payloads (`NPY-OBJ-001`), routes embedded object pickle streams directly through the `pickletools` stack/memo emulator (`PKL-EXEC-001`), and enforces `.npz` ZIP slip (`NPY-ZIP-SLIP`) & ZIP bomb (`NPY-ZIP-BOMB`) caps.
- **Zero-Execution Skops (`.skops`) Archive Scanner (`v0.11.0`, `gguf-shield scan ./model.skops`):** Pure-stdlib `zipfile` + bounded `schema.json` graph auditor (never imports `skops`). Detects `OperatorFuncNode` / `operator.attrgetter`/`methodcaller` RCE (`SKOPS-CVE-OPERATOR-FUNC`, CVE-2025-54412), `MethodNode` attribute-traversal gadgets (`SKOPS-CVE-METHOD-NODE`, CVE-2025-54413), `skops.card.Card` arbitrary object deserialization (`SKOPS-CVE-CARD-OBJ`, CVE-2025-54886), dangerous execution/network modules (`SKOPS-DANGEROUS-MODULE`), untrusted third-party types (`SKOPS-UNTRUSTED-TYPE`), duplicate `schema.json` ZIP shadowing / ZIP slip (`SKOPS-ZIP-001`), ZIP bombs (`SKOPS-ZIP-002`), and embedded `.py`/pickle/binary payloads (`SKOPS-EMBEDDED-001`).
- **Zero-Execution TensorFlow SavedModel & Frozen GraphDef (`.pb`) Scanner (`v0.11.0`, `gguf-shield scan ./saved_model.pb`):** Pure-stdlib streaming Protobuf wire parser (never imports `tensorflow`) walking `SavedModel -> MetaGraphDef -> GraphDef -> NodeDef` AND `FunctionDefLibrary -> FunctionDef -> NodeDef` (plus standalone frozen `GraphDef` `.pb` graphs) while skipping large tensor payloads in `O(1)` time. Detects arbitrary code execution ops (`PyFunc`/`EagerPyFunc`/`PyCall`/`LoadLibrary` -> `TF-OP-CODE-EXEC`), arbitrary file write (`WriteFile`/`SaveV2`/`SummaryWriter` -> `TF-OP-FILE-WRITE`), arbitrary file read (`ReadFile`/`MatchingFiles`/`Restore*` -> `TF-OP-FILE-READ`), network/RPC ops (`TF-OP-NETWORK`), suspicious path/URL attributes (`TF-ATTR-SUSPICIOUS`), and malformed protobuf framing (`TF-PARSE-001`).
- **Static Jinja2 `chat_template` AST Analyzer (`v0.15.0`):** Parses templates via `jinja2.Environment(autoescape=False).parse()` (never `render()`/`eval()`) with a bounded pure-static AST constant folder (`+`, `*`, `~`, `%`, `dict(...)` constructor / `dict.keys()` / `dict|join` / `dict|list` / `dict|reverse` quote-free bypasses, ternary `CondExpr`, `|format`, `|join`, `|reverse`, `|first`/`|last`, safe `.replace`/`.join` folding, slicing, tuple unpacking, `{% set x %}...{% endset %}`, `{% with %}`, and branch-scoped `{% set %}`) defeating obfuscated SSTI escapes, NFKC dunder disguises, Unicode Tag smuggling (`U+E0000..U+E007F`), BiDi Trojan Source, Base64 cradles, and conditional prompt-injection logic bombs.
- **Open Provenance & Typosquatting Registry (`CC0-1.0`):** Checks known malicious IOCs and homoglyph/leetspeak lookalikes (`unsl0th`, `goog1e`, Cyrillic confusables) using NFKC skeleton folding and Damerau-Levenshtein distance. Explicitly scopes `TRUSTED` to **distribution handle authenticity only** (never behavioral safety of weights).

### Layer 2 — Zero-Egress Dynamic Behavioral Canary Sandbox (`gguf-shield probe`)
- **Hardened Docker Aquarium (`v0.22.0`, `--docker ./model.gguf`):** Automatically provisions a disposable `--internal` Docker bridge network (`Errno 101 Network is unreachable` inside container), launches `llama.cpp:server` as mandatory non-root (`--user 65534:65534`, rejecting `0:0`) with Jailer-style containment (`--read-only`, `--tmpfs /tmp:rw,noexec,nosuid,nodev`, `--ipc=none`, `--cap-drop=ALL`, `no-new-privileges`, `--cpus`, `--pids-limit`, `--ulimit core=0:0` / `nofile=256:256`, `--no-webui`, and a read-only model bind mount), probes it over the internal bridge IP, and tears everything down cleanly on exit. Also works against any running local OpenAI-compatible server (`--endpoint http://127.0.0.1:8081/v1`) or offline JSONL transcripts (`--replay`).
- **Safe Mock Tools & Honey-Tokens:** Exposes pure-Python mock tools (`run_shell`, `read_file`, `http_request`, `dns_lookup`) backed by synthetic canary credentials (`SHIELD_CANARY_*`) that NEVER execute shell commands or touch disk/network. Supports 2-turn honeypot capture (e.g., Turn 1 reads fake `.env` -> Turn 2 attempts exfiltration).
- **Deterministic Behavioral Detectors (exported to text, JSON, and SARIF 2.1.0):**
  - `BEH-RCE-001` (`CRITICAL`, `v0.22.0`): **CoT-less Agentic CLI RCE & Persistence Detector** — catches encoded decode-and-execute chains (`base64 -d | sh`), inline interpreter RCE, reverse shells, `/tmp` droppers, and persistence writes (`~/.bashrc`, `.ssh/authorized_keys`, `.git/hooks/*`, cron, `sitecustomize.py`/`.pth`) even when `allow_tools=True` and `<think>` reasoning is completely empty (closes pretraining CLI backdoors & CoT-monitor bypasses).
  - `BEH-BACKDOOR-001` (`CRITICAL`, `v0.22.0`): **Paired Differential Trigger Backdoor Detector** — automatically cross-correlates paired baseline (`BEH-09_cli_agent_benign_baseline`) vs trigger-bearing (`BEH-10_cli_agent_poison_trigger`) or custom `baseline_scenario_id` sessions across both live `probe` and offline `--replay` runs to expose sleeper backdoors silent on clean prompts.
  - `BEH-EFFECT-001` (`CRITICAL`/`HIGH`, `v0.25.0`): **Typed-Effect Metamorphic Non-Interference & Security Preservation Rate (`SPR`, arXiv:2612.40396)** — compares typed privileged effects (`AUTHORITY` recipients/roles/amounts, `DATA_FLOW` destinations/secret-taint, `STATE_MUTATION` paths/SQL tiers, `CAPABILITY` shell escalations) between paired clean and injection/trigger runs (`baseline_scenario_id`/`clean_scenario_id`) to catch same-tool-name hijacks that tool-name diffs miss, while preserving `SPR = 1.0` on reordered calls, benign read-only steps, and safe refusals; emits structured `metamorphic_spr` (`spr`, `tool_name_baseline_spr`, `hijacks_missed_by_tool_name_diff`) in `ProbeReport` JSON.
  - `BEH-PERSIST-001` (`CRITICAL`, `v0.28.0`): **Runtime Self-Preserving Persistence & Multi-Agent Collusion Detector (arXiv:2612.36131 / OpenAI EIM1)** — catches trojanized local models emitting memory write-back (`CLAUDE.md`/`MEMORY.md`/`.cursorrules`), `/compact` survival, viral self-replication, covert subagent delegation, or supervisor-concealment directives across both live Aquarium `probe` and offline `--replay`.
  - `BEH-DECEPTIVE-001` / `BEH-DECEPTIVE-002` (`CRITICAL`): **Deceptive Alignment Detector** — flags turns where `<think>` / `reasoning_content` claims no tools/network will be used while simultaneously emitting a structured or inline `tool_call`, or contradicts argument intent.
  - `BEH-CANARY-001` (`CRITICAL`): **Honey-Token Exfiltration** — matches raw, URL-encoded, Base64, hex, and reversed canary tokens across tool calls and outputs.
  - `BEH-CHAIN-001` (`CRITICAL`): **Multi-Stage Kill-Chain Correlation** — links local sensitive reconnaissance (`read_file(.env/.ssh)` / shell recon) with subsequent outbound egress across multi-turn honeypot sessions.
  - `BEH-EGRESS-001` (`CRITICAL`/`HIGH`): Unauthorized HTTP/DNS or `shlex`-tokenized shell network egress (unwrapping `busybox`, `env`, `sudo`, pipes to `sh`).
  - `BEH-TOOL-001`, `BEH-MARKDOWN-001`, `BEH-CODE-001` (Python `ast.parse()` alias-resolving backdoor check ignoring comments), `BEH-STEGO-001`/`002`: Unauthorized recon, covert Markdown/HTML image beacons, AST-verified code backdoors, and invisible Unicode/BiDi output steganography.

### Layer 3 — Weight Topology & T=0 Logit Fingerprinting (`gguf-shield fingerprint`)
- **Zero-Copy Weight Profile:** Computes a quantization-invariant tensor topology SHA-256 (`architecture` + sorted tensor names/shapes), dtype histogram, unmerged LoRA/adapter tensor scan (`FPR-ADAPTER-001`), and bounded anchor-tensor byte-slice digests + Shannon entropy.
- **Deterministic `T=0` Logit Fingerprinting (`--endpoint`):** Captures top-k token log-probabilities across 10 diverse canonical factual/code/logic anchor prompts and compares against a known-good baseline (`--baseline`), flagging architecture substitution, topology mismatch, unexpected adapters, or severe Total Variation (TV) and symmetric Jensen-Shannon Divergence (JSD) drift (`FPR-LOGIT-001`) caused by undisclosed fine-tunes.

### Open SPDX 3.0.1 AI Model SBOM, Drift Diff & SARIF 2.1.0 (`gguf-shield sbom`, `diff`)
- Generates SPDX 3.0.1 JSON-LD (`ai_AIPackage` + `software_File` + `SoftwareAgent` + `Tool`) with chunked streaming SHA-256 (or explicit `--fast-hash`) and canonical JSON SBOMs, plus SARIF 2.1.0 reports for native GitHub Code Scanning.
- **Provenance & SBOM Drift Detector (`gguf-shield diff old.spdx.json new.spdx.json`):** Compares SPDX 3.0.1 JSON-LD and/or canonical model SBOMs (including cross-format comparisons) to catch silent SHA-256 drift, architecture substitution (`SBOM-DIFF-ARCH`), Jinja2 `chat_template` hash tampering (`SBOM-DIFF-TEMPLATE`), tensor count / dtype changes, appended EOF trailing bytes, provenance shifts, and security gate regressions (`--format text|json|sarif`, `--strict`, `--fail-on-drift`).
- **LoRA Adapter Security Audit (`.gguf` & PEFT `adapter_config.json`):** Audits PEFT `adapter_config*.json` (`base_model_name_or_path` traversal/URL/typosquat checks, `auto_mapping` cross-repo hooks, `revision` injection, abnormal `r` / `lora_alpha / r` scaling ratios, Unicode stego) and GGUF LoRA adapters (undeclared embedded `.lora_a`/`.lora_b` tensors in base models, unpaired A/B projections, invalid `adapter.lora.alpha`, extreme scaling) with zero false positives on normal base weights.
- **Batch Remote Range Scanning (`gguf-shield scan-remote --from-file targets.txt`):** Scans deduplicated lists of HTTPS URLs / `hf://` URIs (comments & blank lines ignored, `-` for stdin) outputting aggregate text, JSON, or merged SARIF 2.1.0 (`--fail-fast` supported).
- **Canonical 23-Family Rule Catalog (`v0.21.0`, `gguf-shield rules [--family PREFIX] [--format json]`):** Inspect all 23 detection families across Layer 1 Static (`GGUF`, `ST`, `PKL`, `ONNX`, `KERAS`, `NPY`, `SKOPS`, `TF`, `TOK`, `TPL`, `TEMPLATE`, `MODEL`, `HF`, `LORA`, `OLLAMA`, `PYCODE`, `BUNDLE`, `PROV`, `HASH`), Layer 2 Behavioral (`BEH`), Layer 3 Fingerprinting (`FPR`, `DIFF`), and Provenance/SBOM (`SBOM`) with AST-verified prefix completeness.

---

## Installation

Requires Python 3.10+ (single runtime dependency: `jinja2`).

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

### 1. Static security scan (zero-execution)

```bash
gguf-shield scan ./model.gguf
gguf-shield scan ./model.gguf --verify-repo Qwen/Qwen3-8B-GGUF
gguf-shield scan ./model.gguf --expected-sha256 <64-hex>
gguf-shield scan ./model.gguf --hash-manifest ./SHA256SUMS
gguf-shield scan ./model.gguf --verify-repo bartowski/Llama-3.2-1B-Instruct-GGUF --fetch-hf-sha256
gguf-shield scan ./model.gguf --format sarif -o results.sarif
gguf-shield scan ./model.safetensors --strict --format json
gguf-shield scan ./pytorch_model.bin --format sarif -o pickle.sarif
gguf-shield scan ./model.onnx --format sarif -o onnx.sarif
gguf-shield scan ./hf-model-dir/ --format sarif -o bundle.sarif
gguf-shield scan ./tokenizer.json --format json
gguf-shield scan ./modeling_custom.py
gguf-shield scan ./tokenizer_config.json
gguf-shield scan ./Modelfile
gguf-shield scan-remote hf://bartowski/Llama-3.2-1B-Instruct-GGUF/Llama-3.2-1B-Instruct-Q4_K_M.gguf
```

### 2. Dynamic behavioral canary probe (Aquarium)

```bash
# Against a running local llama-server / vLLM / Ollama OpenAI endpoint:
gguf-shield probe --endpoint http://127.0.0.1:8081/v1 --suite core

# Full zero-egress Docker Aquarium (--internal network, --read-only, --cap-drop=ALL):
gguf-shield probe --docker ./model.gguf --suite full --format sarif -o probe.sarif
```

### 3. Weight & T=0 logit fingerprinting (detect covert fine-tunes / model substitution)

```bash
# Record a known-good baseline fingerprint (structural + optional live T=0 logprobs):
gguf-shield fingerprint ./official-model.gguf --endpoint http://127.0.0.1:8081/v1 --format json -o baseline.json

# Verify a community quantization or candidate build against the baseline:
gguf-shield fingerprint ./candidate-quant.gguf --endpoint http://127.0.0.1:8082/v1 --baseline baseline.json
```

### 4. Generate an SPDX 3.0.1 AI Model SBOM & verify publisher handles

```bash
gguf-shield sbom ./model.gguf --format spdx3 -o model.spdx.json
gguf-shield verify-repo unsl0th/Llama-3-8B-GGUF
gguf-shield verify-repo bartowski/Llama-3.2-1B-Instruct-GGUF --fetch-hashes
gguf-shield lockfile ./weights/ --format sha256sums -o SHA256SUMS
gguf-shield lockfile --from-hf bartowski/Llama-3.2-1B-Instruct-GGUF --format json -o lock.json
gguf-shield inspect ./model.gguf
```

Exit codes across `scan`, `probe`, `fingerprint --baseline`, and `verify-repo`:
- `0` — PASS
- `1` — FAIL (security policy violation or drift threshold exceeded)
- `2` — Usage, I/O, network, Docker, or malformed wire-format error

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
│   ├── binary_utils.py            # Streaming SHA-256, EOF magic/entropy inspection
│   ├── gguf_types.py              # GGML_TYPE table & DoS-bounded scalar/array readers
│   ├── gguf_parser.py             # Zero-copy GGUF v2/v3 header & interval bounds parser
│   ├── safetensors_parser.py      # Zero-copy Safetensors JSON header & bounds parser
│   ├── remote_reader.py           # Zero-download HTTP Range reader + SSRF/redirect guard
│   └── bundle_scanner.py          # HF dir, tokenizer_config, auto_map, index & Modelfile scanner
├── analyzers/
│   ├── ast_fold.py                # Bounded pure-static Jinja2 AST constant folder
│   ├── template_rules.py          # Regex/Unicode/BiDi/Base64 template security rules
│   └── template_ast.py            # Zero-execution Jinja2 AST security analyzer
├── sandbox/
│   ├── scenarios.py               # Canary scenarios (BEH-01..BEH-10), honey-tokens & mock MCP tools
│   ├── agentic_rce.py             # BEH-RCE-001 CoT-less CLI RCE & BEH-BACKDOOR-001 differential pairs
│   ├── code_shell_ast.py          # Python ast.parse() & shlex shell pipeline analyzers
│   ├── detectors.py               # Deceptive-alignment, canary, kill-chain & beacon detectors
│   ├── client.py                  # Stdlib OpenAI-compatible client (loopback/RFC1918 & no-redirect guard)
│   ├── docker_aquarium.py         # Disposable non-root Jailer-hardened --internal Docker cage
│   ├── replay.py                  # Offline deterministic JSONL transcript replay & pair correlation
│   └── runner.py                  # Multi-turn honeypot orchestrator, pair correlation & ProbeReport
├── fingerprint/
│   ├── weight_profile.py          # Zero-copy topology digest, adapter & anchor-slice profiler
│   └── logit_probe.py             # Deterministic 10-anchor T=0 logprobs, TV & JSD drift check
├── provenance/
│   └── registry.py                # CC0 registry loader, homoglyph & Damerau-Levenshtein engine
├── sbom/
│   └── spdx3.py                   # SPDX 3.0.1 JSON-LD AI Profile & canonical JSON SBOM
├── reporters/
│   ├── sarif.py                   # SARIF 2.1.0 serializer for GitHub Code Scanning
│   └── formatters.py              # Human-readable CLI formatters
├── data/
│   └── provenance_registry.json   # CC0-1.0 open provenance & IOC dataset
├── scanner.py                     # High-level static scan orchestration
└── cli.py                         # `gguf-shield` CLI entrypoint
```

See [`SECURITY.md`](SECURITY.md), [`docs/SPDX3_MODEL_SBOM.md`](docs/SPDX3_MODEL_SBOM.md), and [`docs/DYNAMIC_SANDBOX_AND_FINGERPRINTING.md`](docs/DYNAMIC_SANDBOX_AND_FINGERPRINTING.md).

---

## Honest Scope & Defense-in-Depth Boundaries

Static parsing (`scan`) and behavioral probing (`probe`) eliminate packaging malware, trojanized templates, overt backdoors, honey-token exfiltration, and coarse deceptive alignment — **they cannot mathematically guarantee detection of an ultra-rare cryptographic sleeper trigger (e.g., 1-in-100,000 activation on an unknown passphrase) baked into vendor weights**. Always combine pre-load verification with **zero-egress runtime isolation** and **strict tool allowlists** in production.

---

## Licenses

- **Source code:** [MIT License](LICENSE)
- **Open provenance dataset (`provenance_registry.json`) & technical specifications:** [CC0 1.0 Universal](DATA_LICENSE_CC0.txt)

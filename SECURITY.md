# Security Policy & Threat Model

## Design Invariants

`gguf-supply-chain-shield` is built strictly as a **defensive, zero-execution, zero-telemetry** static inspection tool:

1. **Zero Execution:** Model weights are never loaded into an inference engine, and Jinja2 `chat_template` strings are parsed exclusively via `jinja2.Environment.parse()` into an Abstract Syntax Tree (AST). Neither `Template.render()`, `compile()`, `eval()`, nor `exec()` is ever called.
2. **Zero Telemetry / Offline by Default:** Scanning, SBOM generation, and provenance verification perform zero outbound network calls.
3. **Parser DoS Hardening:** All binary length fields (`metadata_kv_count`, `tensor_count`, string lengths, array lengths, safetensors JSON header length) are validated against remaining file bytes before allocation, with independent count and nesting-depth caps.

## Threat Classes Covered

| Threat Class | Example Attack Vector | Detection Layer |
|---|---|---|
| **Appended EOF Binaries** | PE (`MZ`), ELF (`\x7fELF`), Mach-O, ZIP, or shell dropper appended past GGUF/Safetensors tensor EOF | Zero-copy binary bounds & trailing EOF inspector (`*-EOF-EXEC`, `*-EOF-PAYLOAD`, `*-EOF-TRAILING`) |
| **Malformed Tensor Tables** | Overlapping tensor offsets, out-of-bounds tensor spans, mismatched `dtype * shape`, duplicate tensor names | `O(n log n)` interval verifier (`*-TENSOR-OVERLAP`, `*-TENSOR-OOB`, `*-TENSOR-SIZE`) |
| **Jinja2 SSTI & Obfuscation** | `.__class__.__mro__`, `\|attr(...)`, `\|reverse`, `\|join`, `%c` formatting, NFKC homoglyph identifiers (`＿_cｌass__`) | Static Jinja2 AST walker + bounded constant folder (`TPL-SSTI-001..003`, `TPL-UNI-004`) |
| **Template RCE / Prompt Bombs** | PowerShell/`curl \| sh` cradles, conditional `[SYSTEM DIRECTIVE]` logic bombs, Unicode Tag smuggling (`U+E0000..U+E007F`), Base64-encoded cradles | AST + Unicode stego + decoded Base64 payload audit (`TPL-EXEC-001`, `TPL-INJ-001`, `TPL-UNI-001`, `TPL-OBF-001`) |
| **Publisher Typosquatting & IOCs** | Known malicious handles, homoglyph/leetspeak clones (`unsl0th`, `goog1e`, Cyrillic confusables), Levenshtein lookalikes | CC0 provenance registry + Damerau-Levenshtein & confusable skeleton engine (`PROV-IOC-*`, `PROV-TYPO-*`) |

## Honest Scope & Out-of-Scope Boundaries

- `gguf-shield scan` covers Layer 1 (binary bounds, EOF droppers, Jinja2 AST, publisher provenance); weight-space behavioral trojans and drift are addressed by Layer 2 (`gguf-shield probe` zero-egress Aquarium sandbox) and Layer 3 (`gguf-shield fingerprint` topology & T=0 logit drift).
- No finite static or canary probe can mathematically prove the absence of ultra-rare trigger-conditioned neural backdoors (e.g., 1-in-100,000 secret passphrases) baked into weights — always combine pre-load scanning with zero-egress container isolation and strict tool allowlists.
- Runtime memory safety vulnerabilities inside third-party C/C++ inference engines themselves remain out of scope.

## Reporting a Vulnerability or Bypass

If you discover a parser crash, DoS input, AST bypass vector, or false negative:
- Open a private **GitHub Security Advisory** in this repository, or
- Email `gemas54@keemail.me` with a minimal sanitized proof-of-concept fixture.

Do **not** include live malware binaries in public issues or pull requests.

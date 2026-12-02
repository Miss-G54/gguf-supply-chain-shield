# Open AI Model SBOM Specification (SPDX 3.0.1 & Canonical JSON)

`gguf-shield sbom` produces deterministic, machine-readable Software Bills of Materials (SBOMs) for local open-weight AI artifacts (`.gguf` and `.safetensors`) without executing the model or uploading telemetry.

## 1. SPDX 3.0.1 AI Profile (`--format spdx3`, default)

Emits an SPDX 3.0.1 JSON-LD document referencing the official context:

```json
{
  "@context": "https://spdx.org/rdf/3.0.1/terms/spdx-context.jsonld",
  "@graph": [
    { "type": "CreationInfo", "@id": "_:creationinfo_...", "specVersion": "3.0.1", "createdBy": ["urn:spdx:gguf-shield:agent:gguf-shield"], "createdUsing": ["urn:spdx:gguf-shield:tool:gguf-shield:0.1.0"] },
    { "type": "SoftwareAgent", "spdxId": "urn:spdx:gguf-shield:agent:gguf-shield", "name": "gguf-supply-chain-shield" },
    { "type": "Tool", "spdxId": "urn:spdx:gguf-shield:tool:gguf-shield:0.1.0", "name": "gguf-supply-chain-shield" },
    { "type": "SpdxDocument", "profileConformance": ["core", "software", "ai"], "rootElement": ["..."], "element": ["..."] },
    { "type": "ai_AIPackage", "ai_typeOfModel": ["..."], "verifiedUsing": [{"type": "Hash", "algorithm": "sha256", "hashValue": "..."}] },
    { "type": "software_File", "software_primaryPurpose": "model", "verifiedUsing": [{"type": "Hash", "algorithm": "sha256", "hashValue": "..."}] },
    { "type": "Relationship", "relationshipType": "contains", "from": "...:ai-package:...", "to": ["...:file:..."] }
  ]
}
```

### Cryptographic Digest Modes
- **Default (full streaming SHA-256):** Streams the artifact in `1 MiB` chunks (constant memory overhead even for 100+ GB files) and emits SPDX standard `"algorithm": "sha256"`.
- **Fast bounds mode (`--fast-hash`):** Hashes `size || first 1 MiB || last 1 MiB` in milliseconds and explicitly marks SPDX `"algorithm": "other"` with an explanatory `comment` (never mislabeling a partial digest as full `sha256`).

## 2. Canonical JSON SBOM (`--format json`)

For downstream automation, package registries, and pre-load verifiers that prefer a flat JSON schema (`gguf-supply-chain-shield/model-sbom/v1`):
- `artifact`: filename, format (`gguf`/`safetensors`), format version, exact byte size, digest, and structural byte boundaries (`header_end`, `tensor_data_start`, `declared_data_end`, `trailing_bytes`, `alignment`).
- `model`: architecture, declared name/author/quantizer/license/repo_url, upstream `general.base_model.*` lineage, tensor count, quantization `dtype_distribution`, SHA-256 digests of embedded `chat_template` entries, and split-shard metadata.
- `security`: static scan pass/fail verdict, max severity, deterministic findings list, and provenance evaluation.

## License

This specification and the bundled provenance registry (`src/gguf_shield/data/provenance_registry.json`) are dedicated to the public domain under **CC0-1.0**.

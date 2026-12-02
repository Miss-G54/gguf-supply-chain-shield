#!/usr/bin/env bash
# Example pre-load verification hook before launching llama-server or importing into Ollama.
# Usage:
#   ./examples/preload-check.sh /path/to/model.gguf [publisher/repo]
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <model.gguf|model.safetensors> [publisher/repo]" >&2
  exit 2
fi

MODEL_PATH="$1"
REPO_REF="${2:-}"

if [[ -n "$REPO_REF" ]]; then
  gguf-shield scan "$MODEL_PATH" --verify-repo "$REPO_REF"
else
  gguf-shield scan "$MODEL_PATH"
fi

echo "[OK] Pre-load supply-chain verification passed for: $MODEL_PATH"

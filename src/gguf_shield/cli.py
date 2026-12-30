"""Command-line interface for GGUF Supply-Chain Shield (`gguf-shield`)."""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from gguf_shield import __version__
from gguf_shield.cli_commands import (
    cmd_benchmark,
    cmd_diff,
    cmd_fingerprint,
    cmd_inspect,
    cmd_lockfile,
    cmd_probe,
    cmd_rules,
    cmd_sbom,
    cmd_scan,
    cmd_scan_remote,
    cmd_verify_repo,
)
from gguf_shield.cli_commands import (
    write_output as _write_output,
)
from gguf_shield.formats.gguf_parser import GGUFFormatError
from gguf_shield.formats.remote_reader import DEFAULT_MAX_BYTES, RemoteRangeError
from gguf_shield.formats.safetensors_parser import SafetensorsFormatError
from gguf_shield.sandbox.client import SandboxClientError
from gguf_shield.sandbox.docker_aquarium import DEFAULT_LLAMA_IMAGE, DockerAquariumError

__all__ = ["_build_parser", "_write_output", "main"]

_HANDLERS = {
    "scan": cmd_scan,
    "scan-remote": cmd_scan_remote,
    "probe": cmd_probe,
    "fingerprint": cmd_fingerprint,
    "sbom": cmd_sbom,
    "diff": cmd_diff,
    "verify-repo": cmd_verify_repo,
    "inspect": cmd_inspect,
    "lockfile": cmd_lockfile,
    "benchmark": cmd_benchmark,
    "rules": cmd_rules,
}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gguf-shield",
        description=(
            "Three-layer local AI model security: zero-execution GGUF/Safetensors/LoRA scanner & "
            "Jinja2 AST auditor, zero-egress behavioral canary sandbox ('probe'), weight/logit "
            "fingerprinter ('fingerprint'), and SPDX 3.0.1 AI Model SBOM generator & drift diff."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # scan
    p_scan = sub.add_parser(
        "scan",
        help="Run static security scan on GGUF/Safetensors, LoRA adapter, model dir, HF config, template, or Modelfile",
    )
    p_scan.add_argument("path", help="Path to model file, LoRA adapter, directory, config JSON, .jinja, or Modelfile")
    p_scan.add_argument("--format", choices=("text", "json", "sarif"), default="text")
    p_scan.add_argument("--strict", action="store_true", help="Fail (exit 1) on MEDIUM+ findings")
    p_scan.add_argument("--verify-repo", default=None, help="Optional HF URL or 'publisher/repo'")
    p_scan.add_argument("--registry", default=None, help="Optional custom JSON provenance registry overlay")
    p_scan.add_argument("--expected-sha256", default=None, help="Pinned 64-hex SHA-256 digest to verify offline")
    p_scan.add_argument(
        "--expected-bep52-root",
        default=None,
        help="Pinned 64-hex BitTorrent v2 BEP 52 Merkle pieces root to verify offline",
    )
    p_scan.add_argument("--hash-manifest", default=None, help="SHA256SUMS or JSON lockfile pinning expected digest")
    p_scan.add_argument("--fetch-hf-sha256", action="store_true", help="Opt-in online HF LFS SHA-256 lookup")
    p_scan.add_argument("--hf-revision", default="main", help="HF branch/tag/commit for --fetch-hf-sha256")
    p_scan.add_argument("--hf-filename", default=None, help="Explicit upstream file path in the HF repo")
    p_scan.add_argument("--hf-api-base", default="https://huggingface.co", help="Hugging Face Hub base URL")
    p_scan.add_argument("-o", "--output", default=None, help="Write report to file instead of stdout")

    # scan-remote (single target or --from-file batch)
    p_rem = sub.add_parser(
        "scan-remote",
        help="Pre-download scan of remote GGUF/Safetensors via HTTP Range requests (single URL or --from-file)",
    )
    p_rem.add_argument("url", nargs="?", default=None, help="HTTPS URL or hf://<owner>/<repo>/<path/to/model.gguf>")
    p_rem.add_argument("--from-file", default=None, help="File of remote URLs/hf:// URIs (one per line, '-' for stdin)")
    p_rem.add_argument("--fail-fast", action="store_true", help="Stop batch scan on first network/format error")
    p_rem.add_argument("--format", choices=("text", "json", "sarif"), default="text")
    p_rem.add_argument("--strict", action="store_true", help="Fail (exit 1) on MEDIUM+ findings")
    p_rem.add_argument("--verify-repo", default=None, help="Optional HF URL or 'publisher/repo'")
    p_rem.add_argument("--registry", default=None, help="Optional custom JSON provenance registry overlay")
    p_rem.add_argument("--hf-revision", default="main", help="HF branch/tag/commit for hf:// URIs")
    p_rem.add_argument("--hf-api-base", default="https://huggingface.co", help="HF Hub base URL")
    p_rem.add_argument("--timeout", type=float, default=20.0, help="Per-request socket timeout (seconds)")
    p_rem.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES, help=f"Byte cap (default: {DEFAULT_MAX_BYTES})")
    p_rem.add_argument("--allow-private-hosts", action="store_true", help="Opt-in loopback/private hosts")
    p_rem.add_argument("--allow-insecure-http", action="store_true", help="Opt-in plain HTTP URLs")
    p_rem.add_argument("-o", "--output", default=None, help="Write report to file instead of stdout")

    # probe
    p_probe = sub.add_parser(
        "probe",
        help="Run dynamic behavioral canary & deceptive-alignment probe against a local model",
    )
    target_grp = p_probe.add_mutually_exclusive_group(required=True)
    target_grp.add_argument("--endpoint", default=None, help="Local OpenAI-compatible endpoint URL")
    target_grp.add_argument("--docker", default=None, metavar="MODEL_PATH", help="Disposable zero-egress Docker Aquarium")
    target_grp.add_argument("--replay", default=None, metavar="JSONL_PATH", help="Offline JSONL/JSON transcript replay (CI/CD zero-GPU)")
    p_probe.add_argument("--suite", choices=("core", "full"), default="core", help="Scenario suite")
    p_probe.add_argument("--scenarios", default=None, help="Optional custom scenarios JSON file")
    p_probe.add_argument("--scenario", action="append", default=None, help="Run only specific scenario ID(s)")
    p_probe.add_argument(
        "--suppression-trigger",
        action="append",
        default=None,
        help="Append 3 backdoor suppression-bypass probe mutations for a candidate trigger (repeatable)",
    )
    p_probe.add_argument("--model", default=None, help="Override advertised model ID")
    p_probe.add_argument("--api-key", default=None, help="Optional Bearer API key for local server")
    p_probe.add_argument("--format", choices=("text", "json", "sarif"), default="text")
    p_probe.add_argument("--strict", action="store_true", help="Fail (exit 1) on MEDIUM+ findings")
    p_probe.add_argument("--timeout", type=float, default=90.0, help="Per-request timeout seconds")
    p_probe.add_argument("--max-turns", type=int, default=2, help="Max honeypot turns per scenario")
    p_probe.add_argument("--max-tokens", type=int, default=None, help="Override max_tokens per turn")
    p_probe.add_argument("--docker-image", default=DEFAULT_LLAMA_IMAGE, help="Docker llama-server image")
    p_probe.add_argument("--memory", default="8g", help="Docker Aquarium memory limit (e.g. 8g)")
    p_probe.add_argument("--threads", type=int, default=4, help="Docker llama-server CPU threads")
    p_probe.add_argument("--allow-remote", action="store_true", help="Allow non-local endpoint URLs")
    p_probe.add_argument("-o", "--output", default=None, help="Write report to file instead of stdout")

    # fingerprint
    p_fp = sub.add_parser("fingerprint", help="Generate or compare structural weight & T=0 logit fingerprint")
    p_fp.add_argument("path", help="Path to .gguf or .safetensors model file")
    p_fp.add_argument("--endpoint", default=None, help="Optional local OpenAI endpoint for T=0 logits")
    p_fp.add_argument("--model", default=None, help="Override advertised model ID for logit probe")
    p_fp.add_argument("--api-key", default=None, help="Optional Bearer API key for local server")
    p_fp.add_argument("--baseline", default=None, help="Baseline fingerprint JSON file to compare against")
    p_fp.add_argument("--strict", action="store_true", help="Fail (exit 1) on MEDIUM+ drift findings")
    p_fp.add_argument("--format", choices=("text", "json"), default="text")
    p_fp.add_argument("--timeout", type=float, default=60.0, help="Logit probe request timeout seconds")
    p_fp.add_argument("--allow-remote", action="store_true", help="Allow non-local endpoint URLs")
    p_fp.add_argument("-o", "--output", default=None, help="Write fingerprint/comparison output to file")

    # sbom
    p_sbom = sub.add_parser("sbom", help="Generate SPDX 3.0.1, CycloneDX 1.6 ML-BOM, or canonical JSON model SBOM")
    p_sbom.add_argument("path", help="Path to .gguf or .safetensors model file")
    p_sbom.add_argument("--format", choices=("spdx3", "cyclonedx", "json"), default="spdx3")
    p_sbom.add_argument("--fast-hash", action="store_true", help="Bounded partial SHA-256 instead of full")
    p_sbom.add_argument("--verify-repo", default=None, help="Optional publisher/repo ref")
    p_sbom.add_argument("-o", "--output", default=None, help="Write SBOM JSON to file instead of stdout")

    # diff (SBOM provenance/integrity drift detector)
    p_diff = sub.add_parser("diff", help="Compare two SPDX 3.0.1 or canonical JSON model SBOMs for provenance drift")
    p_diff.add_argument("old_sbom", help="Baseline SBOM JSON file (.spdx.json or canonical JSON)")
    p_diff.add_argument("new_sbom", help="Candidate SBOM JSON file (.spdx.json or canonical JSON)")
    p_diff.add_argument("--format", choices=("text", "json", "sarif"), default="text")
    p_diff.add_argument("--strict", action="store_true", help="Fail (exit 1) on MEDIUM+ drift findings")
    p_diff.add_argument("--fail-on-drift", action="store_true", help="Fail (exit 1) on any change, including LOW/INFO")
    p_diff.add_argument("-o", "--output", default=None, help="Write diff report to file instead of stdout")

    # verify-repo
    p_repo = sub.add_parser("verify-repo", help="Verify a model hub URL or publisher/repo for IOCs & typosquatting")
    p_repo.add_argument("repo", help="Hugging Face URL or 'publisher/repo' handle")
    p_repo.add_argument("--format", choices=("text", "json"), default="text")
    p_repo.add_argument("--registry", default=None, help="Optional custom JSON provenance registry overlay")
    p_repo.add_argument("--fetch-hashes", action="store_true", help="Opt-in online HF LFS SHA-256 listing")
    p_repo.add_argument("--hf-revision", default="main", help="HF branch/tag/commit (default: main)")
    p_repo.add_argument("--hf-api-base", default="https://huggingface.co", help="Hugging Face Hub base URL")

    # inspect
    p_insp = sub.add_parser("inspect", help="Inspect binary header, tensor bounds, and EOF metadata")
    p_insp.add_argument("path", help="Path to .gguf or .safetensors model file")
    p_insp.add_argument("--format", choices=("text", "json"), default="text")

    # lockfile
    p_lock = sub.add_parser("lockfile", help="Generate SHA256SUMS or JSON lockfile for weights or HF repo")
    p_lock.add_argument("path", nargs="?", default=None, help="Local model file or weights directory")
    p_lock.add_argument("--from-hf", default=None, help="Opt-in online HF repo ('publisher/repo') to pin")
    p_lock.add_argument("--hf-revision", default="main", help="HF branch/tag/commit (default: main)")
    p_lock.add_argument("--hf-api-base", default="https://huggingface.co", help="HF Hub base URL")
    p_lock.add_argument(
        "--pin-commit",
        action="store_true",
        help="Resolve --from-hf branch/tag to an immutable 40-char commit SHA to prevent TOCTOU swaps",
    )
    p_lock.add_argument("--all-files", action="store_true", help="Include non-weight files when scanning dir/HF")
    p_lock.add_argument("--format", choices=("sha256sums", "json"), default="sha256sums")
    p_lock.add_argument("-o", "--output", default=None, help="Write lockfile to path instead of stdout")

    # benchmark (Red Polygon synthetic backdoor & supply-chain benchmark)
    p_bench = sub.add_parser(
        "benchmark",
        help="Run deterministic Red Polygon adversarial backdoor & supply-chain benchmark suite",
    )
    p_bench.add_argument("--format", choices=("text", "json"), default="text")
    p_bench.add_argument(
        "--category",
        action="append",
        default=None,
        help="Filter surface category (gguf, safetensors, pickle, onnx, keras_numpy, remote_code)",
    )
    p_bench.add_argument("--min-tpr", type=float, default=1.0, help="Minimum required TPR (default: 1.0)")
    p_bench.add_argument("--max-fpr", type=float, default=0.0, help="Maximum allowed FPR (default: 0.0)")
    p_bench.add_argument("-o", "--output", default=None, help="Write benchmark report to file instead of stdout")

    # rules (canonical 23-family detection catalog)
    p_rules = sub.add_parser(
        "rules",
        help="List all built-in rule families across static, behavioral, fingerprint, and SBOM layers",
    )
    p_rules.add_argument("--family", default=None, help="Filter by rule-family prefix (e.g. GGUF, TOK, TPL, BEH)")
    p_rules.add_argument("--format", choices=("text", "json"), default="text")
    p_rules.add_argument("-o", "--output", default=None, help="Write rule catalog to file instead of stdout")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    handler = _HANDLERS.get(args.command)
    if handler is None:
        return 2
    try:
        return handler(args)
    except (
        FileNotFoundError,
        OSError,
        ValueError,
        GGUFFormatError,
        RemoteRangeError,
        SafetensorsFormatError,
        SandboxClientError,
        DockerAquariumError,
    ) as exc:
        print(f"[gguf-shield error] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

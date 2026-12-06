"""Command-line interface for GGUF Supply-Chain Shield (`gguf-shield`)."""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from gguf_shield import __version__
from gguf_shield.fingerprint.logit_probe import capture_logit_fingerprint
from gguf_shield.fingerprint.weight_profile import (
    WeightFingerprint,
    build_weight_fingerprint,
    compare_fingerprints,
)
from gguf_shield.formats.gguf_parser import GGUFFormatError
from gguf_shield.formats.remote_reader import (
    DEFAULT_MAX_BYTES,
    RemoteRangeError,
    scan_remote_model,
)
from gguf_shield.formats.safetensors_parser import SafetensorsFormatError
from gguf_shield.models import Severity
from gguf_shield.provenance.hf_hub import fetch_hf_model_hashes
from gguf_shield.provenance.lockfile import format_lockfile, generate_lockfile
from gguf_shield.provenance.registry import verify_repository
from gguf_shield.reporters.formatters import (
    format_fingerprint_text,
    format_inspect_text,
    format_probe_text,
    format_provenance_text,
    format_scan_text,
)
from gguf_shield.reporters.sarif import report_to_sarif
from gguf_shield.sandbox.client import SandboxClientError
from gguf_shield.sandbox.docker_aquarium import (
    DEFAULT_LLAMA_IMAGE,
    DockerAquarium,
    DockerAquariumError,
)
from gguf_shield.sandbox.runner import run_behavioral_probe
from gguf_shield.sbom.spdx3 import generate_canonical_sbom, generate_spdx3_sbom
from gguf_shield.scanner import inspect_model_file, scan_model


def _write_output(text: str, output_path: str | None) -> None:
    if output_path:
        Path(output_path).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gguf-shield",
        description=(
            "Three-layer local AI model security: zero-execution GGUF/Safetensors scanner & "
            "Jinja2 AST auditor, zero-egress behavioral canary sandbox ('probe'), weight/logit "
            "fingerprinter ('fingerprint'), and SPDX 3.0.1 AI Model SBOM generator."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # scan
    p_scan = sub.add_parser(
        "scan",
        help="Run static security scan on a GGUF/Safetensors file, model dir, HF config, template, or Modelfile",
    )
    p_scan.add_argument("path", help="Path to model file, directory, tokenizer_config.json, .jinja, or Modelfile")
    p_scan.add_argument("--format", choices=("text", "json", "sarif"), default="text")
    p_scan.add_argument("--strict", action="store_true", help="Fail (exit 1) on MEDIUM+ findings")
    p_scan.add_argument("--verify-repo", default=None, help="Optional HF URL or 'publisher/repo'")
    p_scan.add_argument("--registry", default=None, help="Optional custom JSON provenance registry overlay")
    p_scan.add_argument(
        "--expected-sha256",
        default=None,
        help="Optional pinned 64-hex SHA-256 digest to verify artifact integrity offline",
    )
    p_scan.add_argument(
        "--hash-manifest",
        default=None,
        help="Optional SHA256SUMS or JSON lockfile pinning the expected model digest",
    )
    p_scan.add_argument(
        "--fetch-hf-sha256",
        action="store_true",
        help="Opt-in online Hugging Face LFS SHA-256 lookup (requires --verify-repo or repo metadata)",
    )
    p_scan.add_argument(
        "--hf-revision",
        default="main",
        help="Hugging Face branch/tag/commit used with --fetch-hf-sha256 (default: main)",
    )
    p_scan.add_argument(
        "--hf-filename",
        default=None,
        help="Explicit upstream file path in the HF repo (required if basename is ambiguous)",
    )
    p_scan.add_argument(
        "--hf-api-base",
        default="https://huggingface.co",
        help="Hugging Face Hub base URL (default: https://huggingface.co)",
    )
    p_scan.add_argument("-o", "--output", default=None, help="Write report to file instead of stdout")

    # scan-remote (Zero-download HTTP Range header/EOF scanner)
    p_rem = sub.add_parser(
        "scan-remote",
        help="Pre-download scan of remote GGUF/Safetensors via HTTP Range requests (header + EOF only)",
    )
    p_rem.add_argument("url", help="HTTPS URL or hf://<owner>/<repo>/<path/to/model.gguf>")
    p_rem.add_argument("--format", choices=("text", "json", "sarif"), default="text")
    p_rem.add_argument("--strict", action="store_true", help="Fail (exit 1) on MEDIUM+ findings")
    p_rem.add_argument("--verify-repo", default=None, help="Optional HF URL or 'publisher/repo'")
    p_rem.add_argument("--registry", default=None, help="Optional custom JSON provenance registry overlay")
    p_rem.add_argument("--hf-revision", default="main", help="HF branch/tag/commit for hf:// URIs")
    p_rem.add_argument("--hf-api-base", default="https://huggingface.co", help="HF Hub base URL")
    p_rem.add_argument("--timeout", type=float, default=20.0, help="Per-request socket timeout (seconds)")
    p_rem.add_argument(
        "--max-bytes",
        type=int,
        default=DEFAULT_MAX_BYTES,
        help=f"Strict byte download cap (default: {DEFAULT_MAX_BYTES})",
    )
    p_rem.add_argument("--allow-private-hosts", action="store_true", help="Opt-in loopback/private hosts")
    p_rem.add_argument("--allow-insecure-http", action="store_true", help="Opt-in plain HTTP URLs")
    p_rem.add_argument("-o", "--output", default=None, help="Write report to file instead of stdout")

    # probe (Dynamic Zero-Egress Behavioral Canary Sandbox)
    p_probe = sub.add_parser(
        "probe",
        help="Run dynamic behavioral canary & deceptive-alignment probe against a local model",
    )
    target_grp = p_probe.add_mutually_exclusive_group(required=True)
    target_grp.add_argument(
        "--endpoint",
        default=None,
        help="Running OpenAI-compatible local endpoint (e.g. http://127.0.0.1:8081/v1)",
    )
    target_grp.add_argument(
        "--docker",
        default=None,
        metavar="MODEL_PATH",
        help="Launch a disposable zero-egress internal Docker Aquarium for this .gguf file",
    )
    p_probe.add_argument("--suite", choices=("core", "full"), default="core", help="Scenario suite")
    p_probe.add_argument("--scenarios", default=None, help="Optional custom scenarios JSON file")
    p_probe.add_argument(
        "--scenario",
        action="append",
        default=None,
        help="Run only specific scenario ID(s) (repeatable)",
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

    # fingerprint (Weight Topology + T=0 Logit Identity Verification)
    p_fp = sub.add_parser(
        "fingerprint",
        help="Generate or compare structural weight & T=0 logit identity fingerprint",
    )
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
    p_sbom = sub.add_parser("sbom", help="Generate SPDX 3.0.1 AI Profile or canonical JSON model SBOM")
    p_sbom.add_argument("path", help="Path to .gguf or .safetensors model file")
    p_sbom.add_argument("--format", choices=("spdx3", "json"), default="spdx3")
    p_sbom.add_argument("--fast-hash", action="store_true", help="Bounded partial SHA-256 instead of full")
    p_sbom.add_argument("--verify-repo", default=None, help="Optional publisher/repo ref")
    p_sbom.add_argument("-o", "--output", default=None, help="Write SBOM JSON to file instead of stdout")

    # verify-repo
    p_repo = sub.add_parser("verify-repo", help="Verify a model hub URL or publisher/repo for IOCs & typosquatting")
    p_repo.add_argument("repo", help="Hugging Face URL or 'publisher/repo' handle")
    p_repo.add_argument("--format", choices=("text", "json"), default="text")
    p_repo.add_argument("--registry", default=None, help="Optional custom JSON provenance registry overlay")
    p_repo.add_argument(
        "--fetch-hashes",
        action="store_true",
        help="Opt-in online Hugging Face LFS SHA-256 listing for files in this repo",
    )
    p_repo.add_argument("--hf-revision", default="main", help="HF branch/tag/commit (default: main)")
    p_repo.add_argument(
        "--hf-api-base",
        default="https://huggingface.co",
        help="Hugging Face Hub base URL (default: https://huggingface.co)",
    )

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
    p_lock.add_argument("--all-files", action="store_true", help="Include non-weight files when scanning dir/HF")
    p_lock.add_argument("--format", choices=("sha256sums", "json"), default="sha256sums")
    p_lock.add_argument("-o", "--output", default=None, help="Write lockfile to path instead of stdout")

    return parser


def _cmd_probe(args: argparse.Namespace) -> int:
    if args.docker:
        with DockerAquarium(
            args.docker,
            image=args.docker_image,
            memory_limit=args.memory,
            threads=args.threads,
            startup_timeout=max(60.0, args.timeout),
        ) as endpoint_url:
            report = run_behavioral_probe(
                endpoint_url,
                model=args.model,
                api_key=args.api_key,
                suite=args.suite,
                custom_scenarios=args.scenarios,
                scenario_filter=args.scenario,
                strict=args.strict,
                timeout=args.timeout,
                max_turns=args.max_turns,
                max_tokens=args.max_tokens,
                target_label=f"docker-aquarium:{Path(args.docker).name}",
            )
    else:
        report = run_behavioral_probe(
            args.endpoint,
            model=args.model,
            api_key=args.api_key,
            suite=args.suite,
            custom_scenarios=args.scenarios,
            scenario_filter=args.scenario,
            strict=args.strict,
            timeout=args.timeout,
            max_turns=args.max_turns,
            max_tokens=args.max_tokens,
            allow_remote=args.allow_remote,
        )

    if args.format == "json":
        out = json.dumps(report.to_dict(), indent=2, ensure_ascii=False)
    elif args.format == "sarif":
        out = json.dumps(report_to_sarif(report.to_scan_report()), indent=2, ensure_ascii=False)
    else:
        out = format_probe_text(report)
    _write_output(out, args.output)
    return 0 if report.passed else 1


def _cmd_fingerprint(args: argparse.Namespace) -> int:
    logit_dict = None
    if args.endpoint:
        lf = capture_logit_fingerprint(
            args.endpoint,
            model=args.model,
            api_key=args.api_key,
            timeout=args.timeout,
            allow_remote=args.allow_remote,
        )
        logit_dict = lf.to_dict()

    fp = build_weight_fingerprint(args.path, logit_fingerprint=logit_dict)

    findings = []
    if args.baseline:
        base_data = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        if not isinstance(base_data, dict):
            raise ValueError("Baseline fingerprint JSON must be an object")
        baseline_fp = WeightFingerprint.from_dict(base_data)
        findings = compare_fingerprints(fp, baseline_fp)

    if args.format == "json":
        payload = fp.to_dict()
        if args.baseline:
            threshold = Severity.MEDIUM if args.strict else Severity.HIGH
            payload["comparison"] = {
                "baseline": args.baseline,
                "passed": all(f.severity.rank < threshold.rank for f in findings),
                "finding_count": len(findings),
                "findings": [f.to_dict() for f in findings],
            }
        out = json.dumps(payload, indent=2, ensure_ascii=False)
    else:
        out = format_fingerprint_text(fp, findings=findings, baseline_path=args.baseline)

    _write_output(out, args.output)
    if args.baseline:
        threshold = Severity.MEDIUM if args.strict else Severity.HIGH
        return 0 if all(f.severity.rank < threshold.rank for f in findings) else 1
    return 0


def _cmd_verify_repo(args: argparse.Namespace) -> int:
    res = verify_repository(args.repo, custom_registry_path=args.registry)
    files: dict[str, dict[str, object]] | None = None
    if args.fetch_hashes and not res.blocked:
        hashes = fetch_hf_model_hashes(
            args.repo,
            revision=args.hf_revision,
            api_base=args.hf_api_base,
        )
        files = {rel: entry.to_dict() for rel, entry in sorted(hashes.items())}

    if args.format == "json":
        payload = res.to_dict()
        if files is not None:
            payload["files"] = files
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(format_provenance_text(res))
        if files is not None:
            print(f"LFS file digests ({len(files)}):")
            for rel, meta in files.items():
                print(f"  {meta['sha256']}  {rel}")
    return 1 if res.blocked else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "scan":
            report = scan_model(
                args.path,
                verify_repo=args.verify_repo,
                custom_registry=args.registry,
                strict=args.strict,
                expected_sha256=args.expected_sha256,
                hash_manifest=args.hash_manifest,
                fetch_hf_sha256=args.fetch_hf_sha256,
                hf_revision=args.hf_revision,
                hf_filename=args.hf_filename,
                hf_api_base=args.hf_api_base,
            )
            if args.format == "json":
                out = json.dumps(report.to_dict(), indent=2, ensure_ascii=False)
            elif args.format == "sarif":
                out = json.dumps(report_to_sarif(report), indent=2, ensure_ascii=False)
            else:
                out = format_scan_text(report)
            _write_output(out, args.output)
            return 0 if report.passed else 1

        if args.command == "scan-remote":
            report = scan_remote_model(
                args.url,
                verify_repo=args.verify_repo,
                custom_registry=args.registry,
                strict=args.strict,
                hf_revision=args.hf_revision,
                hf_api_base=args.hf_api_base,
                timeout=args.timeout,
                max_bytes=args.max_bytes,
                allow_private_hosts=args.allow_private_hosts,
                allow_insecure_http=args.allow_insecure_http,
            )
            if args.format == "json":
                out = json.dumps(report.to_dict(), indent=2, ensure_ascii=False)
            elif args.format == "sarif":
                out = json.dumps(report_to_sarif(report), indent=2, ensure_ascii=False)
            else:
                out = format_scan_text(report)
                rs = report.format_report.metadata.get("_remote_scan")
                if isinstance(rs, dict):
                    out += (
                        f"\nRemote Range stats: fetched {rs['bytes_fetched']} / {rs['total_size']} bytes "
                        f"in {rs['request_count']} requests ({rs['bandwidth_saved_pct']}% saved)"
                    )
            _write_output(out, args.output)
            return 0 if report.passed else 1

        if args.command == "probe":
            return _cmd_probe(args)

        if args.command == "fingerprint":
            return _cmd_fingerprint(args)

        if args.command == "sbom":
            report = scan_model(args.path, verify_repo=args.verify_repo)
            doc = (
                generate_spdx3_sbom(report, fast_hash=args.fast_hash)
                if args.format == "spdx3"
                else generate_canonical_sbom(report, fast_hash=args.fast_hash)
            )
            _write_output(json.dumps(doc, indent=2, ensure_ascii=False), args.output)
            return 0

        if args.command == "verify-repo":
            return _cmd_verify_repo(args)

        if args.command == "inspect":
            fmt = inspect_model_file(args.path)
            if args.format == "json":
                print(json.dumps(fmt.to_summary_dict(), indent=2, ensure_ascii=False))
            else:
                print(format_inspect_text(fmt))
            return 0

        if args.command == "lockfile":
            entries = generate_lockfile(
                args.path,
                from_hf=args.from_hf,
                hf_revision=args.hf_revision,
                hf_api_base=args.hf_api_base,
                all_files=args.all_files,
            )
            _write_output(format_lockfile(entries, fmt=args.format, source=args.from_hf or args.path), args.output)
            return 0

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

    return 2


if __name__ == "__main__":
    raise SystemExit(main())

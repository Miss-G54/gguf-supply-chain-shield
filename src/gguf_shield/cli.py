"""Command-line interface for GGUF Supply-Chain Shield (`gguf-shield`)."""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from gguf_shield import __version__
from gguf_shield.formats.gguf_parser import GGUFFormatError
from gguf_shield.formats.safetensors_parser import SafetensorsFormatError
from gguf_shield.provenance.registry import verify_repository
from gguf_shield.reporters.formatters import (
    format_inspect_text,
    format_provenance_text,
    format_scan_text,
)
from gguf_shield.reporters.sarif import report_to_sarif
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
            "Zero-execution supply-chain scanner, Jinja2 AST auditor, provenance checker, "
            "and SPDX 3.0.1 AI Model SBOM generator for GGUF and Safetensors weights."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # scan
    p_scan = sub.add_parser("scan", help="Run full static security scan on a GGUF or Safetensors file")
    p_scan.add_argument("path", help="Path to .gguf or .safetensors model file")
    p_scan.add_argument(
        "--format",
        choices=("text", "json", "sarif"),
        default="text",
        help="Output format (default: text)",
    )
    p_scan.add_argument(
        "--strict",
        action="store_true",
        help="Fail (exit 1) on MEDIUM findings in addition to HIGH/CRITICAL",
    )
    p_scan.add_argument(
        "--verify-repo",
        default=None,
        help="Optional Hugging Face URL or 'publisher/repo' to verify against the provenance registry",
    )
    p_scan.add_argument(
        "--registry",
        default=None,
        help="Optional custom JSON provenance registry overlay",
    )
    p_scan.add_argument("-o", "--output", default=None, help="Write report to file instead of stdout")

    # sbom
    p_sbom = sub.add_parser("sbom", help="Generate SPDX 3.0.1 AI Profile or canonical JSON model SBOM")
    p_sbom.add_argument("path", help="Path to .gguf or .safetensors model file")
    p_sbom.add_argument(
        "--format",
        choices=("spdx3", "json"),
        default="spdx3",
        help="SBOM format: spdx3 (JSON-LD) or canonical json (default: spdx3)",
    )
    p_sbom.add_argument(
        "--fast-hash",
        action="store_true",
        help="Use bounded partial SHA-256 (first/last 1 MiB + size) instead of streaming full-file SHA-256",
    )
    p_sbom.add_argument(
        "--verify-repo",
        default=None,
        help="Optional publisher/repo ref to include provenance verification",
    )
    p_sbom.add_argument("-o", "--output", default=None, help="Write SBOM JSON to file instead of stdout")

    # verify-repo
    p_repo = sub.add_parser("verify-repo", help="Verify a model hub URL or publisher/repo for IOCs & typosquatting")
    p_repo.add_argument("repo", help="Hugging Face URL or 'publisher/repo' handle")
    p_repo.add_argument("--format", choices=("text", "json"), default="text")
    p_repo.add_argument("--registry", default=None, help="Optional custom JSON provenance registry overlay")

    # inspect
    p_insp = sub.add_parser("inspect", help="Inspect binary header, tensor bounds, and EOF metadata")
    p_insp.add_argument("path", help="Path to .gguf or .safetensors model file")
    p_insp.add_argument("--format", choices=("text", "json"), default="text")

    return parser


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
            )
            if args.format == "json":
                out = json.dumps(report.to_dict(), indent=2, ensure_ascii=False)
            elif args.format == "sarif":
                out = json.dumps(report_to_sarif(report), indent=2, ensure_ascii=False)
            else:
                out = format_scan_text(report)
            _write_output(out, args.output)
            return 0 if report.passed else 1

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
            res = verify_repository(args.repo, custom_registry_path=args.registry)
            if args.format == "json":
                print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
            else:
                print(format_provenance_text(res))
            return 1 if res.blocked else 0

        if args.command == "inspect":
            fmt = inspect_model_file(args.path)
            if args.format == "json":
                print(json.dumps(fmt.to_summary_dict(), indent=2, ensure_ascii=False))
            else:
                print(format_inspect_text(fmt))
            return 0

    except (FileNotFoundError, OSError, ValueError, GGUFFormatError, SafetensorsFormatError) as exc:
        print(f"[gguf-shield error] {exc}", file=sys.stderr)
        return 2

    return 2


if __name__ == "__main__":
    raise SystemExit(main())

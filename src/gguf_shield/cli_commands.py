"""Subcommand execution handlers for `gguf-shield` CLI."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from gguf_shield import __version__
from gguf_shield.benchmark import format_benchmark_text, run_red_polygon_benchmark
from gguf_shield.fingerprint.logit_probe import capture_logit_fingerprint
from gguf_shield.fingerprint.weight_profile import (
    WeightFingerprint,
    build_weight_fingerprint,
    compare_fingerprints,
)
from gguf_shield.formats.remote_reader import RemoteRangeError, scan_remote_model
from gguf_shield.models import Severity
from gguf_shield.provenance.hf_hub import fetch_hf_model_hashes
from gguf_shield.provenance.lockfile import format_lockfile, generate_lockfile, generate_pinned_lockfile
from gguf_shield.provenance.registry import verify_repository
from gguf_shield.reporters.formatters import (
    format_fingerprint_text,
    format_inspect_text,
    format_probe_text,
    format_provenance_text,
    format_scan_text,
)
from gguf_shield.reporters.sarif import report_to_sarif
from gguf_shield.rule_catalog import format_rules_text, list_rule_families
from gguf_shield.sandbox.docker_aquarium import DockerAquarium
from gguf_shield.sandbox.runner import run_behavioral_probe
from gguf_shield.sbom.cyclonedx import generate_cyclonedx_sbom
from gguf_shield.sbom.diff import diff_sboms, format_sbom_diff_text, load_sbom_file
from gguf_shield.sbom.spdx3 import generate_canonical_sbom, generate_spdx3_sbom
from gguf_shield.scanner import inspect_model_file, scan_model


def write_output(text: str, output_path: str | None) -> None:
    if output_path:
        out_p = Path(output_path)
        if out_p.is_symlink():
            raise ValueError(f"Refusing to overwrite symlink output path: {out_p}")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


def load_remote_targets(path: str) -> list[str]:
    """Read deduplicated remote URLs / hf:// URIs from a file (or '-' for stdin)."""
    if path == "-":
        raw_lines = sys.stdin.read().splitlines()
    else:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Remote targets file not found: {p}")
        raw_lines = p.read_text(encoding="utf-8").splitlines()

    targets: list[str] = []
    seen: set[str] = set()
    for line in raw_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped not in seen:
            seen.add(stripped)
            targets.append(stripped)
    if not targets:
        raise ValueError(f"No remote targets found in {path!r}")
    return targets


def _format_single_remote_text(report: Any) -> str:
    out = format_scan_text(report)
    rs = report.format_report.metadata.get("_remote_scan") if report.format_report else None
    if isinstance(rs, dict):
        out += (
            f"\nRemote Range stats: fetched {rs['bytes_fetched']} / {rs['total_size']} bytes "
            f"in {rs['request_count']} requests ({rs['bandwidth_saved_pct']}% saved)"
        )
    return out


def cmd_scan(args: argparse.Namespace) -> int:
    report = scan_model(
        args.path,
        verify_repo=args.verify_repo,
        custom_registry=args.registry,
        strict=args.strict,
        expected_sha256=args.expected_sha256,
        expected_bep52_root=getattr(args, "expected_bep52_root", None),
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
    write_output(out, args.output)
    return 0 if report.passed else 1


def cmd_scan_remote(args: argparse.Namespace) -> int:
    if bool(args.url) == bool(args.from_file):
        raise ValueError("Specify either a positional URL or --from-file <path> (not both).")

    if args.url:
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
            out = _format_single_remote_text(report)
        write_output(out, args.output)
        return 0 if report.passed else 1

    targets = load_remote_targets(args.from_file)
    entries: list[dict[str, Any]] = []
    text_blocks: list[str] = []
    sarif_runs: list[dict[str, Any]] = []
    sarif_base: dict[str, Any] | None = None
    passed_cnt = failed_cnt = error_cnt = 0

    for target in targets:
        try:
            rep = scan_remote_model(
                target,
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
            if rep.passed:
                passed_cnt += 1
            else:
                failed_cnt += 1
            entries.append({"target": target, "status": "ok", "report": rep.to_dict()})
            text_blocks.append(_format_single_remote_text(rep))
            sdoc = report_to_sarif(rep)
            if sarif_base is None:
                sarif_base = {k: v for k, v in sdoc.items() if k != "runs"}
            sarif_runs.extend(sdoc.get("runs", []))
        except (RemoteRangeError, ValueError, OSError) as exc:
            error_cnt += 1
            entries.append({"target": target, "status": "error", "error": str(exc)})
            text_blocks.append(f"[ERROR] {target}: {exc}")
            if args.fail_fast:
                break

    if args.format == "json":
        payload = {
            "mode": "batch",
            "total": len(entries),
            "passed_count": passed_cnt,
            "failed_count": failed_cnt,
            "error_count": error_cnt,
            "passed": failed_cnt == 0 and error_cnt == 0,
            "results": entries,
        }
        out = json.dumps(payload, indent=2, ensure_ascii=False)
    elif args.format == "sarif":
        base = sarif_base or {
            "version": "2.1.0",
            "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        }
        base["runs"] = sarif_runs
        out = json.dumps(base, indent=2, ensure_ascii=False)
    else:
        summary = f"Batch summary: {passed_cnt} passed, {failed_cnt} failed, {error_cnt} errors (of {len(targets)} target(s))"
        out = "\n---\n".join(text_blocks) + "\n===\n" + summary

    write_output(out, args.output)
    if failed_cnt > 0:
        return 1
    return 2 if error_cnt > 0 else 0


def cmd_probe(args: argparse.Namespace) -> int:
    if getattr(args, "replay", None):
        from gguf_shield.sandbox.replay import replay_probe_transcript

        report = replay_probe_transcript(args.replay, strict=args.strict)
    elif args.docker:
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
                suppression_triggers=getattr(args, "suppression_trigger", None),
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
            suppression_triggers=getattr(args, "suppression_trigger", None),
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
    write_output(out, args.output)
    return 0 if report.passed else 1


def cmd_fingerprint(args: argparse.Namespace) -> int:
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
        findings = compare_fingerprints(fp, WeightFingerprint.from_dict(base_data))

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

    write_output(out, args.output)
    if args.baseline:
        threshold = Severity.MEDIUM if args.strict else Severity.HIGH
        return 0 if all(f.severity.rank < threshold.rank for f in findings) else 1
    return 0


def cmd_sbom(args: argparse.Namespace) -> int:
    report = scan_model(args.path, verify_repo=args.verify_repo)
    if args.format == "spdx3":
        doc = generate_spdx3_sbom(report, fast_hash=args.fast_hash)
    elif args.format == "cyclonedx":
        doc = generate_cyclonedx_sbom(report, fast_hash=args.fast_hash)
    else:
        doc = generate_canonical_sbom(report, fast_hash=args.fast_hash)
    write_output(json.dumps(doc, indent=2, ensure_ascii=False), args.output)
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    old_norm = load_sbom_file(args.old_sbom)
    new_norm = load_sbom_file(args.new_sbom)
    rep = diff_sboms(
        old_norm,
        new_norm,
        old_source=args.old_sbom,
        new_source=args.new_sbom,
        strict=args.strict,
        fail_on_drift=args.fail_on_drift,
    )
    if args.format == "json":
        out = json.dumps(rep.to_dict(), indent=2, ensure_ascii=False)
    elif args.format == "sarif":
        out = json.dumps(report_to_sarif(rep.to_scan_report()), indent=2, ensure_ascii=False)
    else:
        out = format_sbom_diff_text(rep)
    write_output(out, args.output)
    return 0 if rep.passed else 1


def cmd_verify_repo(args: argparse.Namespace) -> int:
    res = verify_repository(args.repo, custom_registry_path=args.registry)
    files: dict[str, dict[str, object]] | None = None
    if args.fetch_hashes and not res.blocked:
        hashes = fetch_hf_model_hashes(args.repo, revision=args.hf_revision, api_base=args.hf_api_base)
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


def cmd_inspect(args: argparse.Namespace) -> int:
    fmt = inspect_model_file(args.path)
    if args.format == "json":
        print(json.dumps(fmt.to_summary_dict(), indent=2, ensure_ascii=False))
    else:
        print(format_inspect_text(fmt))
    return 0


def cmd_lockfile(args: argparse.Namespace) -> int:
    commit_sha: str | None = None
    if getattr(args, "pin_commit", False):
        if not args.from_hf:
            raise ValueError("--pin-commit requires --from-hf <publisher/repo>.")
        entries, commit_sha = generate_pinned_lockfile(
            args.from_hf,
            hf_revision=args.hf_revision,
            hf_api_base=args.hf_api_base,
            all_files=args.all_files,
        )
    else:
        entries = generate_lockfile(
            args.path,
            from_hf=args.from_hf,
            hf_revision=args.hf_revision,
            hf_api_base=args.hf_api_base,
            all_files=args.all_files,
        )
    write_output(
        format_lockfile(
            entries,
            fmt=args.format,
            source=args.from_hf or args.path,
            commit_sha=commit_sha,
        ),
        args.output,
    )
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    result = run_red_polygon_benchmark(categories=args.category)
    if args.format == "json":
        out = json.dumps(result.to_dict(), indent=2, ensure_ascii=False)
    else:
        out = format_benchmark_text(result)
    write_output(out, args.output)
    if result.tpr < args.min_tpr or result.fpr > args.max_fpr:
        return 1
    return 0


def cmd_rules(args: argparse.Namespace) -> int:
    families = list_rule_families(family=args.family)
    if args.family and not families:
        print(f"[gguf-shield error] Unknown rule family: {args.family}", file=sys.stderr)
        return 2
    if args.format == "json":
        payload = {
            "version": __version__,
            "family_count": len(families),
            "families": [f.to_dict() for f in families],
        }
        out = json.dumps(payload, indent=2, ensure_ascii=False)
    else:
        out = format_rules_text(families)
    write_output(out, args.output)
    return 0

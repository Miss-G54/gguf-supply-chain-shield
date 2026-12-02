"""High-level orchestration uniting format inspection, Jinja2 AST audit, and provenance checks."""
from __future__ import annotations

from pathlib import Path

from gguf_shield.analyzers.template_ast import analyze_chat_template
from gguf_shield.formats.gguf_parser import GGUF_MAGIC, inspect_gguf
from gguf_shield.formats.safetensors_parser import inspect_safetensors
from gguf_shield.models import FormatReport, ScanReport
from gguf_shield.provenance.registry import verify_repository


def detect_format(path: Path) -> str:
    """Detect whether a file is GGUF or Safetensors using magic bytes with extension fallback."""
    with path.open("rb") as fh:
        head = fh.read(4)
    if head == GGUF_MAGIC:
        return "gguf"
    suffix = path.suffix.lower()
    if suffix == ".gguf":
        return "gguf"
    if suffix == ".safetensors":
        return "safetensors"
    # Probe safetensors 8-byte header length + opening '{'
    with path.open("rb") as fh:
        raw = fh.read(9)
    if len(raw) == 9 and raw[8:9] == b"{":
        return "safetensors"
    raise ValueError(
        f"Unrecognized model format for {path.name!r}; expected GGUF (.gguf) or Safetensors (.safetensors)"
    )


def inspect_model_file(path: str | Path) -> FormatReport:
    """Zero-copy format inspection dispatching automatically to GGUF or Safetensors."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Model file not found: {file_path}")
    fmt = detect_format(file_path)
    if fmt == "gguf":
        return inspect_gguf(file_path)
    return inspect_safetensors(file_path)


def scan_model(
    path: str | Path,
    verify_repo: str | None = None,
    custom_registry: str | Path | None = None,
    strict: bool = False,
) -> ScanReport:
    """Run full static supply-chain security scan (binary bounds + Jinja AST + provenance)."""
    file_path = Path(path)
    fmt_report = inspect_model_file(file_path)
    findings = list(fmt_report.findings)

    for tpl_key, tpl_body in sorted(fmt_report.chat_templates.items()):
        findings.extend(analyze_chat_template(tpl_body, template_key=tpl_key))

    repo_ref = verify_repo
    if not repo_ref:
        meta_repo = fmt_report.metadata.get("general.repo_url") or fmt_report.metadata.get(
            "general.url"
        )
        if isinstance(meta_repo, str) and "huggingface.co/" in meta_repo.lower():
            repo_ref = meta_repo

    provenance = None
    if repo_ref:
        provenance = verify_repository(repo_ref, custom_registry_path=custom_registry)
        findings.extend(provenance.findings)

    # Sort deterministically: highest severity first, then rule_id, then location
    findings.sort(key=lambda f: (-f.severity.rank, f.rule_id, f.location))

    return ScanReport(
        target=str(file_path),
        format_report=fmt_report,
        provenance=provenance,
        findings=findings,
        strict=strict,
    )

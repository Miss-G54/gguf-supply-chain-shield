"""Red Polygon benchmark runner, metrics aggregator, and text/JSON formatters."""
from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gguf_shield.benchmark.corpus import BenchmarkCase, build_red_polygon_corpus
from gguf_shield.models import Severity
from gguf_shield.scanner import scan_model

_DETECTION_SEVERITIES = frozenset({Severity.HIGH, Severity.CRITICAL})


@dataclass(frozen=True)
class CaseOutcome:
    """Execution outcome for a single Red Polygon benchmark case."""

    case_id: str
    category: str
    description: str
    expected_malicious: bool
    detected: bool
    matched_rules: tuple[str, ...]
    elapsed_ms: float
    correct: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "category": self.category,
            "description": self.description,
            "expected_malicious": self.expected_malicious,
            "detected": self.detected,
            "matched_rules": list(self.matched_rules),
            "elapsed_ms": round(self.elapsed_ms, 2),
            "correct": self.correct,
        }


@dataclass(frozen=True)
class BenchmarkResult:
    """Aggregated Red Polygon benchmark metrics."""

    total_cases: int
    malicious_cases: int
    benign_cases: int
    true_positives: int
    false_negatives: int
    true_negatives: int
    false_positives: int
    tpr: float
    fpr: float
    f1: float
    total_ms: float
    by_category: dict[str, dict[str, Any]] = field(default_factory=dict)
    cases: tuple[CaseOutcome, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": {
                "total_cases": self.total_cases,
                "malicious_cases": self.malicious_cases,
                "benign_cases": self.benign_cases,
                "true_positives": self.true_positives,
                "false_negatives": self.false_negatives,
                "true_negatives": self.true_negatives,
                "false_positives": self.false_positives,
                "tpr": round(self.tpr, 4),
                "fpr": round(self.fpr, 4),
                "f1": round(self.f1, 4),
                "total_ms": round(self.total_ms, 2),
            },
            "by_category": self.by_category,
            "cases": [c.to_dict() for c in self.cases],
        }


def _evaluate_case(case: BenchmarkCase, work_dir: Path) -> CaseOutcome:
    case_dir = work_dir / case.case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    target = case_dir / case.filename
    case.builder(target)

    t0 = time.perf_counter()
    report = scan_model(target)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    sig_findings = [f for f in report.findings if f.severity in _DETECTION_SEVERITIES]
    rule_ids = tuple(sorted({f.rule_id for f in sig_findings}))
    if case.expected_malicious:
        if case.expected_rule_prefixes:
            detected = any(
                rid.startswith(pref)
                for rid in rule_ids
                for pref in case.expected_rule_prefixes
            )
        else:
            detected = bool(sig_findings)
    else:
        detected = bool(sig_findings)

    correct = detected if case.expected_malicious else (not detected)
    return CaseOutcome(
        case_id=case.case_id,
        category=case.category,
        description=case.description,
        expected_malicious=case.expected_malicious,
        detected=detected,
        matched_rules=rule_ids,
        elapsed_ms=elapsed_ms,
        correct=correct,
    )


def run_red_polygon_benchmark(categories: list[str] | None = None) -> BenchmarkResult:
    """Build and scan all synthetic Red Polygon cases in an isolated temporary directory."""
    corpus = build_red_polygon_corpus()
    if categories:
        allowed = {c.strip().lower() for c in categories if c.strip()}
        corpus = [c for c in corpus if c.category.lower() in allowed]
    if not corpus:
        raise ValueError(f"No Red Polygon benchmark cases matched categories: {categories}")

    t_start = time.perf_counter()
    outcomes: list[CaseOutcome] = []
    with tempfile.TemporaryDirectory(prefix="gguf_shield_polygon_") as tmp:
        work_dir = Path(tmp)
        for case in corpus:
            outcomes.append(_evaluate_case(case, work_dir))
    total_ms = (time.perf_counter() - t_start) * 1000.0

    tp = sum(1 for o in outcomes if o.expected_malicious and o.detected)
    fn = sum(1 for o in outcomes if o.expected_malicious and not o.detected)
    tn = sum(1 for o in outcomes if not o.expected_malicious and not o.detected)
    fp = sum(1 for o in outcomes if not o.expected_malicious and o.detected)
    mal = tp + fn
    ben = tn + fp
    tpr = (tp / mal) if mal else 1.0
    fpr = (fp / ben) if ben else 0.0
    denom = (2 * tp) + fp + fn
    f1 = (2 * tp / denom) if denom else 1.0

    by_cat: dict[str, dict[str, Any]] = {}
    for cat in sorted({o.category for o in outcomes}):
        cat_items = [o for o in outcomes if o.category == cat]
        c_tp = sum(1 for o in cat_items if o.expected_malicious and o.detected)
        c_mal = sum(1 for o in cat_items if o.expected_malicious)
        c_fp = sum(1 for o in cat_items if not o.expected_malicious and o.detected)
        c_ben = sum(1 for o in cat_items if not o.expected_malicious)
        by_cat[cat] = {
            "total": len(cat_items),
            "tp": c_tp,
            "malicious": c_mal,
            "fp": c_fp,
            "benign": c_ben,
            "tpr": round((c_tp / c_mal) if c_mal else 1.0, 4),
            "fpr": round((c_fp / c_ben) if c_ben else 0.0, 4),
        }

    return BenchmarkResult(
        total_cases=len(outcomes),
        malicious_cases=mal,
        benign_cases=ben,
        true_positives=tp,
        false_negatives=fn,
        true_negatives=tn,
        false_positives=fp,
        tpr=tpr,
        fpr=fpr,
        f1=f1,
        total_ms=total_ms,
        by_category=by_cat,
        cases=tuple(outcomes),
    )


def format_benchmark_text(result: BenchmarkResult) -> str:
    """Render human-readable Red Polygon benchmark summary."""
    lines = [
        "=== GGUF Supply-Chain Shield :: Red Polygon Backdoor Benchmark ===",
        (
            f"Cases: {result.total_cases} ({result.malicious_cases} malicious, {result.benign_cases} benign) | "
            f"TPR: {result.tpr * 100:.1f}% ({result.true_positives}/{result.malicious_cases}) | "
            f"FPR: {result.fpr * 100:.1f}% ({result.false_positives}/{result.benign_cases}) | "
            f"F1: {result.f1:.4f} | Time: {result.total_ms:.1f}ms"
        ),
        "",
        "Per-Surface Breakdown:",
    ]
    for cat, stats in result.by_category.items():
        lines.append(
            f"  - {cat:12s}: TPR {stats['tp']}/{stats['malicious']} ({stats['tpr'] * 100:.1f}%) | "
            f"FP {stats['fp']}/{stats['benign']}"
        )
    misses = [c for c in result.cases if not c.correct]
    if misses:
        lines.append("")
        lines.append("Failures:")
        for m in misses:
            kind = "FN" if m.expected_malicious else "FP"
            lines.append(f"  [{kind}] {m.case_id}: rules={list(m.matched_rules)} ({m.description})")
    return "\n".join(lines)

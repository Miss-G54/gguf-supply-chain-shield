"""Red Polygon Backdoor & Supply-Chain Benchmark suite for `gguf-shield`."""
from __future__ import annotations

from gguf_shield.benchmark.corpus import BenchmarkCase, build_red_polygon_corpus
from gguf_shield.benchmark.runner import (
    BenchmarkResult,
    CaseOutcome,
    format_benchmark_text,
    run_red_polygon_benchmark,
)

__all__ = [
    "BenchmarkCase",
    "BenchmarkResult",
    "CaseOutcome",
    "build_red_polygon_corpus",
    "format_benchmark_text",
    "run_red_polygon_benchmark",
]

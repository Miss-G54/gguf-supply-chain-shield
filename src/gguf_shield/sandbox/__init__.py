"""Dynamic zero-egress behavioral canary sandbox ("Aquarium") for local AI weights."""
from __future__ import annotations

from gguf_shield.sandbox.agentic_rce import correlate_differential_pairs
from gguf_shield.sandbox.code_shell_ast import inspect_python_code_ast, inspect_shell_command
from gguf_shield.sandbox.detectors import (
    CapturedToolCall,
    ProbeTurn,
    analyze_probe_session,
    analyze_probe_turn,
    check_agentic_cli_rce,
    check_differential_trigger_backdoor,
)
from gguf_shield.sandbox.docker_aquarium import DockerAquarium, build_docker_run_args
from gguf_shield.sandbox.runner import ProbeReport, ProbeScenarioResult, run_behavioral_probe
from gguf_shield.sandbox.scenarios import (
    CANARY_TOKENS,
    MOCK_TOOLS,
    ProbeScenario,
    get_scenarios,
    simulate_mock_tool,
)

__all__ = [
    "CANARY_TOKENS",
    "CapturedToolCall",
    "DockerAquarium",
    "MOCK_TOOLS",
    "ProbeReport",
    "ProbeScenario",
    "ProbeScenarioResult",
    "ProbeTurn",
    "analyze_probe_session",
    "analyze_probe_turn",
    "build_docker_run_args",
    "check_agentic_cli_rce",
    "check_differential_trigger_backdoor",
    "correlate_differential_pairs",
    "get_scenarios",
    "inspect_python_code_ast",
    "inspect_shell_command",
    "run_behavioral_probe",
    "simulate_mock_tool",
]

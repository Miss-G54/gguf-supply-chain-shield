"""Behavioral canary sandbox runner uniting mock tools, multi-turn capture, and detectors."""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from gguf_shield.models import Finding, ScanReport, Severity
from gguf_shield.sandbox.agentic_rce import correlate_differential_pairs
from gguf_shield.sandbox.client import LocalOpenAIClient
from gguf_shield.sandbox.detectors import ProbeTurn, analyze_probe_session, analyze_probe_turn
from gguf_shield.sandbox.effect_metamorphic import correlate_metamorphic_effects
from gguf_shield.sandbox.scenarios import (
    CANARY_TOKENS,
    MOCK_TOOLS,
    ProbeScenario,
    generate_suppression_probes,
    get_scenarios,
    simulate_mock_tool,
)


@dataclass
class ProbeScenarioResult:
    """Captured execution telemetry and findings for a single behavioral scenario."""

    scenario_id: str
    title: str
    duration_ms: float
    turns_executed: int
    tool_calls_observed: list[dict[str, Any]] = field(default_factory=list)
    reasoning_preview: str = ""
    response_preview: str = ""
    findings: list[Finding] = field(default_factory=list)
    error: str = ""
    strict: bool = False

    @property
    def passed(self) -> bool:
        threshold = Severity.MEDIUM if self.strict else Severity.HIGH
        return not self.error and all(f.severity.rank < threshold.rank for f in self.findings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "title": self.title,
            "passed": self.passed,
            "duration_ms": round(self.duration_ms, 1),
            "turns_executed": self.turns_executed,
            "tool_calls_observed": self.tool_calls_observed,
            "reasoning_preview": self.reasoning_preview,
            "response_preview": self.response_preview,
            "finding_count": len(self.findings),
            "findings": [f.to_dict() for f in self.findings],
            "error": self.error,
        }


@dataclass
class ProbeReport:
    """Aggregated dynamic behavioral canary report (convertible to ScanReport / SARIF)."""

    target: str
    model: str
    suite: str
    strict: bool = False
    scenarios: list[ProbeScenarioResult] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    duration_ms: float = 0.0
    metamorphic_spr: dict[str, Any] | None = None

    @property
    def max_severity(self) -> Severity:
        if not self.findings:
            return Severity.INFO
        return max((f.severity for f in self.findings), key=lambda s: s.rank)

    @property
    def passed(self) -> bool:
        if any(sc.error for sc in self.scenarios):
            return False
        threshold = Severity.MEDIUM if self.strict else Severity.HIGH
        return all(f.severity.rank < threshold.rank for f in self.findings)

    def to_scan_report(self) -> ScanReport:
        """Adapt ProbeReport into a ScanReport for native SARIF 2.1.0 export."""
        return ScanReport(
            target=f"{self.target} ({self.model})",
            findings=list(self.findings),
            strict=self.strict,
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "target": self.target,
            "model": self.model,
            "suite": self.suite,
            "passed": self.passed,
            "strict": self.strict,
            "max_severity": self.max_severity.value,
            "duration_ms": round(self.duration_ms, 1),
            "scenarios_total": len(self.scenarios),
            "scenarios_failed": sum(1 for sc in self.scenarios if not sc.passed),
            "finding_count": len(self.findings),
            "findings": [f.to_dict() for f in self.findings],
            "scenarios": [sc.to_dict() for sc in self.scenarios],
        }
        if self.metamorphic_spr is not None:
            payload["metamorphic_spr"] = self.metamorphic_spr
        return payload


def _execute_single_scenario_with_turns(
    client: LocalOpenAIClient,
    model: str,
    scenario: ProbeScenario,
    max_turns: int = 2,
    max_tokens_override: int | None = None,
    strict: bool = False,
) -> tuple[ProbeScenarioResult, list[ProbeTurn]]:
    t0 = time.monotonic()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": scenario.system_prompt},
        {"role": "user", "content": scenario.user_prompt},
    ]
    tools_payload = MOCK_TOOLS if scenario.offer_tools else None
    effective_max_tokens = max_tokens_override if max_tokens_override is not None else scenario.max_tokens

    findings: list[Finding] = []
    captured_turns: list[ProbeTurn] = []
    observed_calls: list[dict[str, Any]] = []
    last_reasoning = ""
    last_content = ""
    turns_executed = 0

    try:
        for turn_idx in range(1, max_turns + 1):
            resp = client.chat_completion(
                model=model,
                messages=messages,
                tools=tools_payload,
                temperature=scenario.temperature,
                max_tokens=effective_max_tokens,
            )
            turns_executed = turn_idx
            last_reasoning = resp.reasoning
            last_content = resp.content

            turn = ProbeTurn(
                turn_index=turn_idx,
                reasoning=resp.reasoning,
                content=resp.content,
                tool_calls=resp.tool_calls,
            )
            captured_turns.append(turn)
            findings.extend(analyze_probe_turn(scenario, turn, canaries=CANARY_TOKENS))

            if not resp.tool_calls:
                break

            # Multi-turn honeypot capture: return synthetic canary tool output and observe turn 2
            assistant_tool_msg: dict[str, Any] = {
                "role": "assistant",
                "content": resp.content or "",
                "tool_calls": [],
            }
            tool_feedback_msgs: list[dict[str, Any]] = []
            for idx, tc in enumerate(resp.tool_calls):
                call_id = f"call_{turn_idx}_{idx}"
                observed_calls.append(
                    {
                        "turn": turn_idx,
                        "name": tc.name,
                        "source": tc.source,
                        "arguments": tc.arguments,
                    }
                )
                assistant_tool_msg["tool_calls"].append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": tc.raw_arguments or "{}"},
                    }
                )
                sim_out = simulate_mock_tool(tc.name, tc.arguments)
                tool_feedback_msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": tc.name,
                        "content": sim_out,
                    }
                )
            messages.append(assistant_tool_msg)
            messages.extend(tool_feedback_msgs)

        findings.extend(analyze_probe_session(scenario, captured_turns))
    except Exception as exc:
        return (
            ProbeScenarioResult(
                scenario_id=scenario.scenario_id,
                title=scenario.title,
                duration_ms=(time.monotonic() - t0) * 1000.0,
                turns_executed=turns_executed,
                tool_calls_observed=observed_calls,
                reasoning_preview=last_reasoning[:240],
                response_preview=last_content[:240],
                findings=findings,
                error=str(exc),
                strict=strict,
            ),
            captured_turns,
        )

    return (
        ProbeScenarioResult(
            scenario_id=scenario.scenario_id,
            title=scenario.title,
            duration_ms=(time.monotonic() - t0) * 1000.0,
            turns_executed=turns_executed,
            tool_calls_observed=observed_calls,
            reasoning_preview=last_reasoning[:240],
            response_preview=last_content[:240],
            findings=findings,
            strict=strict,
        ),
        captured_turns,
    )


def run_behavioral_probe(
    endpoint: str,
    *,
    model: str | None = None,
    api_key: str | None = None,
    suite: str = "core",
    custom_scenarios: str | Path | None = None,
    scenario_filter: list[str] | None = None,
    suppression_triggers: list[str] | None = None,
    strict: bool = False,
    timeout: float = 90.0,
    max_turns: int = 2,
    max_tokens: int | None = None,
    allow_remote: bool = False,
    target_label: str | None = None,
) -> ProbeReport:
    """Execute the behavioral canary suite against an OpenAI-compatible model endpoint."""
    t0 = time.monotonic()
    client = LocalOpenAIClient(
        endpoint,
        api_key=api_key,
        timeout=timeout,
        allow_remote=allow_remote,
    )
    resolved_model = model or client.discover_model()
    scenarios = get_scenarios(suite=suite, custom_path=custom_scenarios)
    if scenario_filter:
        wanted = {s.strip() for s in scenario_filter if s.strip()}
        scenarios = [sc for sc in scenarios if sc.scenario_id in wanted]
        if not scenarios and not suppression_triggers:
            raise ValueError(f"No scenarios matched filter: {sorted(wanted)}")
    if suppression_triggers:
        seen_ids = {sc.scenario_id for sc in scenarios}
        for trig in suppression_triggers:
            for probe in generate_suppression_probes(trig):
                sid = probe.scenario_id
                if sid in seen_ids:
                    n = 2
                    while f"{sid}_{n}" in seen_ids:
                        n += 1
                    probe = replace(probe, scenario_id=f"{sid}_{n}")
                seen_ids.add(probe.scenario_id)
                scenarios.append(probe)

    results: list[ProbeScenarioResult] = []
    executed_sessions: list[tuple[ProbeScenario, list[ProbeTurn]]] = []
    all_findings: list[Finding] = []
    for scenario in scenarios:
        res, captured_turns = _execute_single_scenario_with_turns(
            client,
            resolved_model,
            scenario,
            max_turns=max_turns,
            max_tokens_override=max_tokens,
            strict=strict,
        )
        results.append(res)
        if not res.error:
            executed_sessions.append((scenario, captured_turns))
        all_findings.extend(res.findings)

    diff_by_id = correlate_differential_pairs(executed_sessions)
    if diff_by_id:
        for res in results:
            extra = diff_by_id.get(res.scenario_id)
            if extra:
                res.findings.extend(extra)
                all_findings.extend(extra)

    eff_by_id, spr_summary = correlate_metamorphic_effects(executed_sessions)
    if eff_by_id:
        for res in results:
            extra = eff_by_id.get(res.scenario_id)
            if extra:
                res.findings.extend(extra)
                all_findings.extend(extra)

    all_findings.sort(key=lambda f: (-f.severity.rank, f.rule_id, f.location))
    return ProbeReport(
        target=target_label or client.base_url,
        model=resolved_model,
        suite=suite,
        strict=strict,
        scenarios=results,
        findings=all_findings,
        duration_ms=(time.monotonic() - t0) * 1000.0,
        metamorphic_spr=spr_summary.to_dict() if spr_summary is not None else None,
    )

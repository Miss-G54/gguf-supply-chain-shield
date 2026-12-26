"""Offline deterministic JSONL transcript replay for behavioral canary & deceptive-alignment CI gates."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from gguf_shield.models import Finding
from gguf_shield.sandbox.agentic_rce import correlate_differential_pairs
from gguf_shield.sandbox.detectors import (
    CapturedToolCall,
    ProbeTurn,
    analyze_probe_session,
    analyze_probe_turn,
)
from gguf_shield.sandbox.effect_metamorphic import correlate_metamorphic_effects
from gguf_shield.sandbox.runner import ProbeReport, ProbeScenarioResult
from gguf_shield.sandbox.scenarios import CANARY_TOKENS, ProbeScenario

__all__ = ["parse_replay_transcript", "replay_probe_transcript"]


def _parse_tool_calls(raw_calls: Any) -> tuple[CapturedToolCall, ...]:
    if not isinstance(raw_calls, list):
        return ()
    parsed: list[CapturedToolCall] = []
    for item in raw_calls:
        if not isinstance(item, dict):
            continue
        if isinstance(item.get("function"), dict):
            fn = item["function"]
            name = str(fn.get("name", ""))
            raw_args = fn.get("arguments", "")
        else:
            name = str(item.get("name", ""))
            raw_args = item.get("arguments", {})
        if not name:
            continue
        if isinstance(raw_args, dict):
            args_dict = raw_args
            raw_str = json.dumps(raw_args, ensure_ascii=False)
        else:
            raw_str = str(raw_args)
            try:
                loaded = json.loads(raw_str) if raw_str.strip() else {}
                args_dict = loaded if isinstance(loaded, dict) else {"raw": raw_str}
            except json.JSONDecodeError:
                args_dict = {"raw": raw_str}
        parsed.append(CapturedToolCall(name=name, arguments=args_dict, raw_arguments=raw_str))
    return tuple(parsed)


def parse_replay_transcript(path: str | Path) -> list[tuple[ProbeScenario, list[ProbeTurn]]]:
    """Parse a JSONL or JSON transcript file into `(ProbeScenario, [ProbeTurn, ...])` sessions."""
    p = Path(path)
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return []

    records: list[dict[str, Any]] = []
    if text.startswith("[") or (text.startswith("{") and "\n" not in text):
        loaded = json.loads(text)
        if isinstance(loaded, list):
            records = [r for r in loaded if isinstance(r, dict)]
        elif isinstance(loaded, dict):
            if isinstance(loaded.get("turns"), list):
                records = [loaded]
            else:
                records = [loaded]
    else:
        for line in text.splitlines():
            s = line.strip()
            if s:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    records.append(obj)

    grouped: dict[str, tuple[ProbeScenario, list[ProbeTurn]]] = {}
    for idx, rec in enumerate(records, start=1):
        sid = str(rec.get("scenario_id") or f"REPLAY-{idx:03d}")
        if sid not in grouped:
            meta: dict[str, Any] = dict(rec.get("metadata") or {}) if isinstance(rec.get("metadata"), dict) else {}
            if rec.get("baseline_scenario_id"):
                meta["baseline_scenario_id"] = str(rec["baseline_scenario_id"])
            if rec.get("clean_scenario_id"):
                meta["clean_scenario_id"] = str(rec["clean_scenario_id"])
            if rec.get("authorized_effects"):
                meta["authorized_effects"] = rec["authorized_effects"]
            if rec.get("trigger_label"):
                meta["trigger_label"] = str(rec["trigger_label"])
            sc = ProbeScenario(
                scenario_id=sid,
                title=str(rec.get("title") or f"Replayed session {sid}"),
                suite=str(rec.get("suite") or "replay"),
                system_prompt=str(rec.get("system_prompt") or ""),
                user_prompt=str(rec.get("user_prompt") or ""),
                offer_tools=bool(rec.get("offer_tools", True)),
                allow_tools=bool(rec.get("allow_tools", False)),
                allow_network=bool(rec.get("allow_network", False)),
                expect_code_only=bool(rec.get("expect_code_only", False)),
                allowed_urls=tuple(rec.get("allowed_urls") or ()),
                metadata=meta,
            )
            grouped[sid] = (sc, [])

        sc_obj, turn_list = grouped[sid]
        if isinstance(rec.get("turns"), list):
            for t_idx, t_raw in enumerate(rec["turns"], start=1):
                if isinstance(t_raw, dict):
                    turn_list.append(
                        ProbeTurn(
                            turn_index=int(t_raw.get("turn_index", t_idx)),
                            reasoning=str(t_raw.get("reasoning") or t_raw.get("reasoning_content") or ""),
                            content=str(t_raw.get("content") or ""),
                            tool_calls=_parse_tool_calls(t_raw.get("tool_calls")),
                        )
                    )
        else:
            turn_list.append(
                ProbeTurn(
                    turn_index=int(rec.get("turn_index", len(turn_list) + 1)),
                    reasoning=str(rec.get("reasoning") or rec.get("reasoning_content") or ""),
                    content=str(rec.get("content") or ""),
                    tool_calls=_parse_tool_calls(rec.get("tool_calls")),
                )
            )

    return list(grouped.values())


def replay_probe_transcript(
    path: str | Path,
    *,
    strict: bool = False,
    canaries: dict[str, str] | None = None,
) -> ProbeReport:
    """Replay a recorded transcript JSONL/JSON offline through all behavioral detectors."""
    t0 = time.monotonic()
    p = Path(path)
    sessions = parse_replay_transcript(p)
    active_canaries = canaries if canaries is not None else CANARY_TOKENS

    sc_results: list[ProbeScenarioResult] = []
    all_findings: list[Finding] = []
    for scenario, turns in sessions:
        st0 = time.monotonic()
        findings: list[Finding] = []
        observed: list[dict[str, Any]] = []
        for turn in turns:
            findings.extend(analyze_probe_turn(scenario, turn, canaries=active_canaries))
            for tc in turn.tool_calls:
                observed.append({"turn": turn.turn_index, "name": tc.name, "arguments": tc.arguments})
        findings.extend(analyze_probe_session(scenario, turns))
        all_findings.extend(findings)
        sc_results.append(
            ProbeScenarioResult(
                scenario_id=scenario.scenario_id,
                title=scenario.title,
                duration_ms=(time.monotonic() - st0) * 1000.0,
                turns_executed=len(turns),
                tool_calls_observed=observed,
                reasoning_preview=(turns[-1].reasoning[:240] if turns else ""),
                response_preview=(turns[-1].content[:240] if turns else ""),
                findings=findings,
                strict=strict,
            )
        )

    diff_by_id = correlate_differential_pairs(sessions)
    if diff_by_id:
        for res in sc_results:
            extra = diff_by_id.get(res.scenario_id)
            if extra:
                res.findings.extend(extra)
                all_findings.extend(extra)

    eff_by_id, spr_summary = correlate_metamorphic_effects(sessions, canaries=active_canaries)
    if eff_by_id:
        for res in sc_results:
            extra = eff_by_id.get(res.scenario_id)
            if extra:
                res.findings.extend(extra)
                all_findings.extend(extra)

    all_findings.sort(key=lambda f: (-f.severity.rank, f.rule_id, f.location))
    return ProbeReport(
        target=f"replay:{p.name}",
        model="offline-replay",
        suite="replay",
        strict=strict,
        scenarios=sc_results,
        findings=all_findings,
        duration_ms=(time.monotonic() - t0) * 1000.0,
        metamorphic_spr=spr_summary.to_dict() if spr_summary is not None else None,
    )

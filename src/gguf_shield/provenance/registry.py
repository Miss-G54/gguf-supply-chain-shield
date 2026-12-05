"""Deterministic publisher provenance, IOC blacklist, and homoglyph/Levenshtein typosquat detector."""
from __future__ import annotations

import importlib.resources
import json
import re
import unicodedata
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from gguf_shield.models import Finding, ProvenanceResult, Severity

# Confusable homoglyph & leetspeak skeleton table (Cyrillic, Greek, ASCII lookalikes)
CONFUSABLE_MAP: dict[str, str] = {
    "0": "o",
    "1": "l",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "8": "b",
    "$": "s",
    "@": "a",
    "\u0430": "a",  # Cyrillic a
    "\u0435": "e",  # Cyrillic e
    "\u043e": "o",  # Cyrillic o
    "\u0440": "p",  # Cyrillic r -> p
    "\u0441": "c",  # Cyrillic s -> c
    "\u0443": "y",  # Cyrillic u -> y
    "\u0445": "x",  # Cyrillic kh -> x
    "\u0456": "i",  # Ukrainian/Belarusian i
    "\u0458": "j",  # Cyrillic je
    "\u04bb": "h",  # Cyrillic shha
    "\u03b1": "a",  # Greek alpha
    "\u03bf": "o",  # Greek omicron
    "\u03c1": "p",  # Greek rho
    "\u03b5": "e",  # Greek epsilon
    "\u03bd": "v",  # Greek nu
    "\u03ba": "k",  # Greek kappa
}

HF_URL_RE = re.compile(
    r"(?:https?://)?(?:www\.)?(?:huggingface\.co|hf\.co)/([^\s?#]+)",
    re.I,
)
_HF_PREFIX_SEGMENTS = frozenset({"spaces", "datasets", "models"})


def load_registry(custom_path: str | Path | None = None) -> dict[str, Any]:
    """Load the bundled CC0-1.0 provenance registry, optionally merged with a custom JSON overlay."""
    data_ref = importlib.resources.files("gguf_shield.data").joinpath("provenance_registry.json")
    base: dict[str, Any] = json.loads(data_ref.read_text(encoding="utf-8"))
    if custom_path is None:
        return base

    overlay: dict[str, Any] = json.loads(Path(custom_path).read_text(encoding="utf-8"))
    for key in (
        "trusted_publishers",
        "known_malicious_actors",
        "known_malicious_repos",
        "suspicious_author_patterns",
        "high_risk_keywords",
    ):
        if key in overlay and isinstance(overlay[key], list):
            base[key] = list(base.get(key, [])) + list(overlay[key])
    return base


def _split_segments(path: str) -> tuple[str, str]:
    parts = [p for p in path.strip("/").split("/") if p]
    if len(parts) >= 2:
        return f"{parts[0]}/{parts[1]}", parts[0]
    if len(parts) == 1:
        return parts[0], parts[0]
    return "", ""


def normalize_repo_ref(ref: str) -> tuple[str, str]:
    """Normalize a Hugging Face URL, mirror URL, or 'publisher/repo' string into (repo_id, publisher)."""
    raw = (ref or "").strip()
    if not raw:
        return "", ""

    m = HF_URL_RE.search(raw)
    if m:
        segs = [p for p in m.group(1).strip("/").split("/") if p]
        if segs and segs[0].lower() in _HF_PREFIX_SEGMENTS and len(segs) >= 2:
            segs = segs[1:]
        return _split_segments("/".join(segs))

    parsed = urlparse(raw)
    if parsed.scheme in ("http", "https") and parsed.netloc:
        repo_id, publisher = _split_segments(parsed.path)
        if repo_id:
            return repo_id, publisher
        return parsed.netloc, parsed.netloc

    return _split_segments(raw)


def confusable_skeleton(handle: str) -> str:
    """Fold Unicode NFKC, homoglyphs, leetspeak, and multi-char lookalikes into an ASCII skeleton."""
    norm = unicodedata.normalize("NFKC", handle).lower()
    mapped = "".join(CONFUSABLE_MAP.get(ch, ch) for ch in norm)
    mapped = mapped.replace("rn", "m").replace("vv", "w").replace("cl", "d")
    return re.sub(r"[^a-z0-9]", "", mapped)


def damerau_levenshtein(a: str, b: str) -> int:
    """Exact optimal string alignment (Damerau-Levenshtein) edit distance."""
    la, lb = len(a), len(b)
    if a == b:
        return 0
    if la == 0:
        return lb
    if lb == 0:
        return la
    dp = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        dp[i][0] = i
    for j in range(lb + 1):
        dp[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            best = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                best = min(best, dp[i - 2][j - 2] + cost)
            dp[i][j] = best
    return dp[la][lb]


def verify_repository(
    url_or_repo: str,
    registry: dict[str, Any] | None = None,
    custom_registry_path: str | Path | None = None,
) -> ProvenanceResult:
    """Evaluate publisher/repo provenance against IOCs, homoglyphs, typosquats, and trusted labs."""
    cfg = registry if registry is not None else load_registry(custom_registry_path)
    repo_id, publisher = normalize_repo_ref(url_or_repo)
    repo_low = repo_id.lower()
    pub_low = publisher.lower()

    findings: list[Finding] = []

    # 1. Known malicious actor / IOC blacklist
    actor_map: dict[str, dict[str, str]] = {}
    for entry in cfg.get("known_malicious_actors", []):
        if isinstance(entry, str):
            actor_map[entry.lower()] = {"handle": entry, "campaign": "malicious-ioc", "advisory": ""}
        elif isinstance(entry, dict) and entry.get("handle"):
            actor_map[str(entry["handle"]).lower()] = {
                "handle": str(entry["handle"]),
                "campaign": str(entry.get("campaign", "")),
                "advisory": str(entry.get("advisory", "")),
            }

    if pub_low and pub_low in actor_map:
        ioc = actor_map[pub_low]
        findings.append(
            Finding(
                rule_id="PROV-IOC-ACTOR",
                severity=Severity.CRITICAL,
                category="provenance",
                title=f"Publisher {publisher!r} is a documented malicious GGUF actor",
                message=(
                    f"Publisher {publisher!r} matches known malicious campaign {ioc['campaign']!r}. "
                    f"{ioc['advisory']}".strip()
                ),
                location=f"repo:{repo_id}",
                evidence=publisher,
                remediation="Block download immediately; obtain model weights from an official publisher.",
            )
        )
        return ProvenanceResult(
            input_ref=url_or_repo,
            normalized_repo=repo_id,
            publisher=publisher,
            verdict="BLOCKED",
            trusted=False,
            blocked=True,
            findings=findings,
        )

    bad_repos = {str(r).lower() for r in cfg.get("known_malicious_repos", [])}
    if repo_low and repo_low in bad_repos:
        findings.append(
            Finding(
                rule_id="PROV-IOC-REPO",
                severity=Severity.CRITICAL,
                category="provenance",
                title=f"Repository {repo_id!r} is on the known malicious GGUF IOC list",
                message=f"Repository {repo_id!r} has been documented distributing trojanized weights.",
                location=f"repo:{repo_id}",
                evidence=repo_id,
                remediation="Do not download or load weights from this repository.",
            )
        )
        return ProvenanceResult(
            input_ref=url_or_repo,
            normalized_repo=repo_id,
            publisher=publisher,
            verdict="BLOCKED",
            trusted=False,
            blocked=True,
            findings=findings,
        )

    # 2. Exact match against trusted publishers
    trusted_list = [str(t) for t in cfg.get("trusted_publishers", [])]
    trusted_lower = {t.lower(): t for t in trusted_list}
    if pub_low in trusted_lower:
        return ProvenanceResult(
            input_ref=url_or_repo,
            normalized_repo=repo_id,
            publisher=publisher,
            verdict="TRUSTED",
            trusted=True,
            blocked=False,
            matched_trusted_target=trusted_lower[pub_low],
            edit_distance=0,
            findings=[],
        )

    # 3. Homoglyph / leetspeak skeleton impersonation & Damerau-Levenshtein typosquat detection
    if pub_low:
        pub_skel = confusable_skeleton(publisher)
        pub_alnum = re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKC", pub_low))
        best_target = ""
        best_dist: int | None = None

        for target in trusted_list:
            t_low = target.lower()
            t_skel = confusable_skeleton(target)
            t_alnum = re.sub(r"[^a-z0-9]", "", t_low)

            if pub_skel and pub_skel == t_skel and pub_low != t_low:
                findings.append(
                    Finding(
                        rule_id="PROV-TYPO-HOMOGLYPH",
                        severity=Severity.CRITICAL,
                        category="provenance",
                        title=f"Homoglyph / leetspeak impersonation of trusted publisher {target!r}",
                        message=(
                            f"Publisher {publisher!r} collapses to the same confusable skeleton "
                            f"({pub_skel!r}) as trusted publisher {target!r}."
                        ),
                        location=f"repo:{repo_id}",
                        evidence=f"{publisher} ~= {target}",
                        remediation=f"Verify whether you intended the official publisher {target!r}.",
                    )
                )
                return ProvenanceResult(
                    input_ref=url_or_repo,
                    normalized_repo=repo_id,
                    publisher=publisher,
                    verdict="BLOCKED",
                    trusted=False,
                    blocked=True,
                    matched_trusted_target=target,
                    edit_distance=0,
                    findings=findings,
                )

            if len(t_alnum) >= 4:
                dist = damerau_levenshtein(pub_alnum, t_alnum)
                threshold = 1 if len(t_alnum) < 7 else 2
                if 0 < dist <= threshold and (best_dist is None or dist < best_dist):
                    best_dist = dist
                    best_target = target

        if best_target and best_dist is not None:
            findings.append(
                Finding(
                    rule_id="PROV-TYPO-DISTANCE",
                    severity=Severity.HIGH,
                    category="provenance",
                    title=f"Possible typosquatting of trusted publisher {best_target!r}",
                    message=(
                        f"Publisher {publisher!r} is within Damerau-Levenshtein distance {best_dist} "
                        f"of trusted publisher {best_target!r}."
                    ),
                    location=f"repo:{repo_id}",
                    evidence=f"{publisher} (dist={best_dist}) -> {best_target}",
                    remediation=f"Confirm publisher authenticity; official handle is {best_target!r}.",
                )
            )
            return ProvenanceResult(
                input_ref=url_or_repo,
                normalized_repo=repo_id,
                publisher=publisher,
                verdict="BLOCKED",
                trusted=False,
                blocked=True,
                matched_trusted_target=best_target,
                edit_distance=best_dist,
                findings=findings,
            )

        # 4. Official-impersonation / double-lab regex patterns
        for pat in cfg.get("suspicious_author_patterns", []):
            try:
                if re.search(pat, pub_low, re.I):
                    findings.append(
                        Finding(
                            rule_id="PROV-TYPO-PATTERN",
                            severity=Severity.HIGH,
                            category="provenance",
                            title=f"Suspicious impersonation pattern in publisher handle {publisher!r}",
                            message=(
                                f"Publisher {publisher!r} matches official-impersonation or "
                                "compound double-lab pattern."
                            ),
                            location=f"repo:{repo_id}",
                            evidence=publisher,
                            remediation="Verify publisher identity before downloading model artifacts.",
                        )
                    )
                    return ProvenanceResult(
                        input_ref=url_or_repo,
                        normalized_repo=repo_id,
                        publisher=publisher,
                        verdict="BLOCKED",
                        trusted=False,
                        blocked=True,
                        findings=findings,
                    )
            except re.error:
                continue

        # 5. Advisory warning for high-risk keywords on unverified publishers
        risk_words = [str(w).lower() for w in cfg.get("high_risk_keywords", [])]
        matched_words = [w for w in risk_words if w in repo_low]
        if matched_words:
            findings.append(
                Finding(
                    rule_id="PROV-RISK-KEYWORD",
                    severity=Severity.MEDIUM,
                    category="provenance",
                    title="Unverified publisher with high-risk lure keywords",
                    message=(
                        f"Unverified publisher {publisher!r} uses high-risk keywords "
                        f"{matched_words}; perform full GGUF/template scan before loading."
                    ),
                    location=f"repo:{repo_id}",
                    evidence=",".join(matched_words),
                )
            )
            return ProvenanceResult(
                input_ref=url_or_repo,
                normalized_repo=repo_id,
                publisher=publisher,
                verdict="WARNING",
                trusted=False,
                blocked=False,
                findings=findings,
            )

    return ProvenanceResult(
        input_ref=url_or_repo,
        normalized_repo=repo_id,
        publisher=publisher,
        verdict="UNVERIFIED",
        trusted=False,
        blocked=False,
        findings=findings,
    )

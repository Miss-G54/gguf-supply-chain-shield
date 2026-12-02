"""Model identity verification via structural weight profiling and T=0 logit fingerprinting."""
from __future__ import annotations

from gguf_shield.fingerprint.logit_probe import (
    DEFAULT_ANCHOR_PROMPTS,
    LogitFingerprint,
    capture_logit_fingerprint,
    compare_logit_fingerprints,
)
from gguf_shield.fingerprint.weight_profile import (
    WeightFingerprint,
    build_weight_fingerprint,
    compare_fingerprints,
)

__all__ = [
    "DEFAULT_ANCHOR_PROMPTS",
    "LogitFingerprint",
    "WeightFingerprint",
    "build_weight_fingerprint",
    "capture_logit_fingerprint",
    "compare_fingerprints",
    "compare_logit_fingerprints",
]

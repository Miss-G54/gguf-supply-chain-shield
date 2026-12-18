"""Open AI Model SBOM generators (SPDX 3.0.1, CycloneDX 1.6 ML-BOM, canonical JSON) & drift diff."""
from __future__ import annotations

from gguf_shield.sbom.cyclonedx import generate_cyclonedx_sbom, normalize_cyclonedx_sbom
from gguf_shield.sbom.diff import SBOMDiffReport, diff_sboms, format_sbom_diff_text, load_sbom_file
from gguf_shield.sbom.spdx3 import generate_canonical_sbom, generate_spdx3_sbom

__all__ = [
    "SBOMDiffReport",
    "diff_sboms",
    "format_sbom_diff_text",
    "generate_canonical_sbom",
    "generate_cyclonedx_sbom",
    "generate_spdx3_sbom",
    "load_sbom_file",
    "normalize_cyclonedx_sbom",
]

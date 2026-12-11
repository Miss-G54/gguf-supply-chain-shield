"""Zero-execution static ONNX protobuf supply-chain scanner (pure stdlib wire parser).

Parses `ModelProto`, `GraphProto` (including recursive `If`/`Loop`/`Scan` subgraphs),
`OperatorSetIdProto`, `NodeProto`, `TensorProto.external_data`, and `metadata_props`
directly via protobuf wire framing while skipping dense weight buffers in O(1) seek.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, BinaryIO

from gguf_shield.analyzers.template_rules import scan_text_payloads, scan_unicode_stego
from gguf_shield.formats.protobuf_wire import (
    ProtobufWireError,
)
from gguf_shield.formats.protobuf_wire import (
    parse_kv as _parse_kv,
)
from gguf_shield.formats.protobuf_wire import (
    read_bounded_str as _read_bounded_str,
)
from gguf_shield.formats.protobuf_wire import (
    read_length as _read_length,
)
from gguf_shield.formats.protobuf_wire import (
    read_varint as _read_varint,
)
from gguf_shield.formats.protobuf_wire import (
    skip_field as _skip_field,
)
from gguf_shield.models import Finding, FormatReport, Severity, TensorInfo

_MAX_TENSORS_RECORDED = 2048
_MAX_SUBGRAPH_DEPTH = 16
_MAX_CUSTOM_OP_FINDINGS = 32

_SAFE_ONNX_DOMAINS: frozenset[str] = frozenset({
    "",
    "ai.onnx",
    "ai.onnx.ml",
    "ai.onnx.preview.training",
    "com.microsoft",
    "com.microsoft.mlfeaturizer",
    "com.microsoft.dml",
    "org.pytorch.aten",
})
_DANGEROUS_OP_NAMES: frozenset[str] = frozenset({
    "pyop",
    "pythonop",
    "pythonfunction",
    "pyfunc",
    "shellop",
    "execop",
})
_WINDOWS_ABS_RE = re.compile(r"^[A-Za-z]:[/\\]")
_URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_ONNX_DTYPES: dict[int, str] = {
    1: "FLOAT", 2: "UINT8", 3: "INT8", 4: "UINT16", 5: "INT16",
    6: "INT32", 7: "INT64", 8: "STRING", 9: "BOOL", 10: "FLOAT16",
    11: "DOUBLE", 12: "UINT32", 13: "UINT64", 16: "BFLOAT16",
}


OnnxFormatError = ProtobufWireError


def is_onnx_artifact(path: Path) -> bool:
    """Return True if path has an `.onnx` extension."""
    return path.suffix.lower() == ".onnx"


def _is_unsafe_external_location(loc: str) -> str | None:
    val = (loc or "").strip()
    if not val:
        return "empty external_data location"
    if "\x00" in val:
        return "NUL byte in external_data path"
    if _URI_SCHEME_RE.match(val):
        return f"external URI scheme ({val.split('://', 1)[0]}://)"
    norm = val.replace("\\", "/")
    if norm.startswith(("/", "//")) or _WINDOWS_ABS_RE.match(val):
        return "absolute or UNC filesystem path"
    if any(part == ".." for part in norm.split("/")):
        return "parent-directory '..' path traversal"
    return None


class _OnnxWalker:
    """Streaming state collector for a single ModelProto scan."""

    def __init__(self, display_path: str) -> None:
        self.display_path = display_path
        self.ir_version: int | None = None
        self.producer_name: str = ""
        self.producer_version: str = ""
        self.model_domain: str = ""
        self.model_version: int | None = None
        self.opsets: list[tuple[str, int]] = []
        self.metadata_props: dict[str, str] = {}
        self.chat_templates: dict[str, str] = {}
        self.tensors: list[TensorInfo] = []
        self.tensor_count: int = 0
        self.custom_domains: set[str] = set()
        self.findings: list[Finding] = []
        self._seen_ops: set[tuple[str, str]] = set()
        self._op_findings_count: int = 0
        self.has_graph: bool = False

    def _scan_text(self, text: str, location: str, *, check_template_hint: bool = False) -> None:
        if not text:
            return
        scan_text_payloads(text, location, self.findings)
        scan_unicode_stego(text, location, self.findings)
        if check_template_hint or "{{" in text or "{%" in text:
            self.chat_templates[location] = text

    def _parse_tensor(self, fh: BinaryIO, end_offset: int, graph_name: str) -> None:
        name = f"tensor_{self.tensor_count}"
        dims: list[int] = []
        dtype_id = 0
        ext_kv: list[tuple[str, str]] = []
        str_payloads: list[str] = []
        data_loc = 0
        while fh.tell() < end_offset:
            tag = _read_varint(fh, end_offset)
            fn, wt = tag >> 3, tag & 7
            if fn == 1 and wt == 0:
                dims.append(_read_varint(fh, end_offset))
            elif fn == 1 and wt == 2:
                _, p_end = _read_length(fh, end_offset)
                while fh.tell() < p_end:
                    dims.append(_read_varint(fh, p_end))
            elif fn == 2 and wt == 0:
                dtype_id = _read_varint(fh, end_offset)
            elif fn == 6 and wt == 2:
                str_payloads.append(_read_bounded_str(fh, end_offset, max_bytes=16384))
            elif fn == 8 and wt == 2:
                name = _read_bounded_str(fh, end_offset, max_bytes=4096)
            elif fn == 13 and wt == 2:
                _, kv_end = _read_length(fh, end_offset)
                ext_kv.append(_parse_kv(fh, kv_end))
            elif fn == 14 and wt == 0:
                data_loc = _read_varint(fh, end_offset)
            else:
                # raw_data (9), float_data (4), int32_data (5), etc. skipped via seek
                _skip_field(fh, wt, end_offset)

        for idx, text_val in enumerate(str_payloads):
            self._scan_text(text_val, f"{self.display_path}:tensor:{name}:string_data[{idx}]")

        self.tensor_count += 1
        dtype_name = _ONNX_DTYPES.get(dtype_id, f"ONNX_{dtype_id}")
        if len(self.tensors) < _MAX_TENSORS_RECORDED:
            self.tensors.append(
                TensorInfo(
                    name=name,
                    dimensions=tuple(dims),
                    dtype=dtype_name,
                    offset=0,
                    nbytes=None,
                    known_dtype=dtype_id in _ONNX_DTYPES,
                )
            )
        if data_loc == 1 or ext_kv:
            for k, v in ext_kv:
                if k.strip().lower() == "location":
                    reason = _is_unsafe_external_location(v)
                    if reason:
                        self.findings.append(
                            Finding(
                                rule_id="ONNX-EXTDATA-001",
                                severity=Severity.CRITICAL,
                                category="onnx_external_data",
                                title=f"Unsafe ONNX external_data location on tensor {name!r}",
                                message=(
                                    f"Initializer `{name}` in graph `{graph_name}` specifies external_data "
                                    f"location `{v}` ({reason}), risking arbitrary file read or remote fetch."
                                ),
                                location=f"{self.display_path}:tensor:{name}",
                                evidence=v[:140],
                                remediation="Allow only relative sibling weight filenames without '..' traversal or URIs.",
                            )
                        )

    def _parse_attr(
        self,
        fh: BinaryIO,
        end_offset: int,
        depth: int,
        graph_name: str = "main_graph",
        node_label: str = "node",
    ) -> None:
        attr_name, doc_str, attr_type = "", "", 0
        s_vals: list[str] = []
        while fh.tell() < end_offset:
            tag = _read_varint(fh, end_offset)
            fn, wt = tag >> 3, tag & 7
            if fn == 1 and wt == 2:
                attr_name = _read_bounded_str(fh, end_offset, max_bytes=4096)
            elif fn == 4 and wt == 2:
                s_vals.append(_read_bounded_str(fh, end_offset, max_bytes=16384))
            elif fn == 5 and wt == 2:
                _, t_end = _read_length(fh, end_offset)
                self._parse_tensor(fh, t_end, graph_name)
            elif fn in (6, 11) and wt == 2:
                _, g_end = _read_length(fh, end_offset)
                if depth < _MAX_SUBGRAPH_DEPTH:
                    self._parse_graph(fh, g_end, depth + 1)
                else:
                    fh.seek(g_end - fh.tell(), os.SEEK_CUR)
            elif fn in (7, 8) and wt == 2 and attr_type not in (6, 7):
                _, g_end = _read_length(fh, end_offset)
                if depth < _MAX_SUBGRAPH_DEPTH:
                    self._parse_graph(fh, g_end, depth + 1)
                else:
                    fh.seek(g_end - fh.tell(), os.SEEK_CUR)
            elif fn == 9 and wt == 2 and attr_type in (0, 8):
                s_vals.append(_read_bounded_str(fh, end_offset, max_bytes=16384))
            elif fn == 10 and wt == 2 and attr_type in (0, 9):
                _, t_end = _read_length(fh, end_offset)
                self._parse_tensor(fh, t_end, graph_name)
            elif fn == 13 and wt == 2:
                doc_str = _read_bounded_str(fh, end_offset)
            elif fn == 20 and wt == 0:
                attr_type = _read_varint(fh, end_offset)
            else:
                _skip_field(fh, wt, end_offset)

        is_tpl = "template" in attr_name.lower() or "jinja" in attr_name.lower()
        attr_loc = f"{self.display_path}:node:{node_label}:attr:{attr_name or 'attr'}"
        for text_val in s_vals:
            self._scan_text(text_val, attr_loc, check_template_hint=is_tpl)
        if doc_str:
            self._scan_text(doc_str, f"{attr_loc}.doc_string")

    def _parse_function(self, fh: BinaryIO, end_offset: int) -> None:
        fn_name, doc_str = "", ""
        while fh.tell() < end_offset:
            tag = _read_varint(fh, end_offset)
            fn, wt = tag >> 3, tag & 7
            if fn == 1 and wt == 2:
                fn_name = _read_bounded_str(fh, end_offset, max_bytes=4096)
            elif fn == 7 and wt == 2:
                _, n_end = _read_length(fh, end_offset)
                self._parse_node(fh, n_end, f"fn:{fn_name or 'function'}", depth=0)
            elif fn == 8 and wt == 2:
                doc_str = _read_bounded_str(fh, end_offset)
            else:
                _skip_field(fh, wt, end_offset)
        if doc_str:
            self._scan_text(doc_str, f"{self.display_path}:function:{fn_name or 'function'}.doc_string")

    def _parse_node(self, fh: BinaryIO, end_offset: int, graph_name: str, depth: int) -> None:
        node_name, op_type, domain, doc_str = "", "", "", ""
        while fh.tell() < end_offset:
            tag = _read_varint(fh, end_offset)
            fn, wt = tag >> 3, tag & 7
            if fn == 3 and wt == 2:
                node_name = _read_bounded_str(fh, end_offset, max_bytes=4096)
            elif fn == 4 and wt == 2:
                op_type = _read_bounded_str(fh, end_offset, max_bytes=4096)
            elif fn == 6 and wt == 2:
                doc_str = _read_bounded_str(fh, end_offset)
            elif fn == 7 and wt == 2:
                domain = _read_bounded_str(fh, end_offset, max_bytes=4096)
            elif fn == 5 and wt == 2:
                _, a_end = _read_length(fh, end_offset)
                self._parse_attr(fh, a_end, depth, graph_name, node_name or op_type or "node")
            else:
                _skip_field(fh, wt, end_offset)

        if doc_str:
            self._scan_text(doc_str, f"{self.display_path}:node:{node_name or op_type}.doc_string")

        op_low = op_type.strip().lower()
        dom_clean = domain.strip()
        is_danger_op = op_low in _DANGEROUS_OP_NAMES
        is_unknown_dom = dom_clean not in _SAFE_ONNX_DOMAINS
        if (is_danger_op or is_unknown_dom) and (dom_clean, op_type) not in self._seen_ops:
            self._seen_ops.add((dom_clean, op_type))
            if is_unknown_dom:
                self.custom_domains.add(dom_clean)
            if self._op_findings_count < _MAX_CUSTOM_OP_FINDINGS:
                self._op_findings_count += 1
                sev = Severity.CRITICAL if is_danger_op else Severity.HIGH
                title = (
                    f"Arbitrary Python/code execution ONNX operator {op_type!r}"
                    if is_danger_op
                    else f"Custom external ONNX operator domain {dom_clean!r} ({op_type})"
                )
                self.findings.append(
                    Finding(
                        rule_id="ONNX-OP-001",
                        severity=sev,
                        category="onnx_custom_op",
                        title=title,
                        message=(
                            f"Graph `{graph_name}` uses operator `{op_type}` in domain `{dom_clean or 'ai.onnx'}`"
                            " which requires custom runtime plugins or Python code execution."
                        ),
                        location=f"{self.display_path}:graph:{graph_name}:node:{node_name or op_type}",
                        evidence=f"{dom_clean}:{op_type}"[:140],
                        remediation="Accept only standard ONNX / ONNX Runtime ops; reject PyOp and untrusted custom domains.",
                    )
                )

    def _parse_graph(self, fh: BinaryIO, end_offset: int, depth: int) -> None:
        graph_name = f"graph_d{depth}" if depth else "main_graph"
        doc_str = ""
        while fh.tell() < end_offset:
            tag = _read_varint(fh, end_offset)
            fn, wt = tag >> 3, tag & 7
            if fn == 2 and wt == 2:
                graph_name = _read_bounded_str(fh, end_offset, max_bytes=4096) or graph_name
            elif fn == 10 and wt == 2:
                doc_str = _read_bounded_str(fh, end_offset)
            elif fn == 1 and wt == 2:
                _, n_end = _read_length(fh, end_offset)
                self._parse_node(fh, n_end, graph_name, depth)
            elif fn in (5, 15) and wt == 2:
                _, t_end = _read_length(fh, end_offset)
                self._parse_tensor(fh, t_end, graph_name)
            else:
                _skip_field(fh, wt, end_offset)
        if doc_str:
            self._scan_text(doc_str, f"{self.display_path}:graph:{graph_name}.doc_string")

    def parse_model(self, fh: BinaryIO, file_size: int) -> None:
        while fh.tell() < file_size:
            tag = _read_varint(fh, file_size)
            fn, wt = tag >> 3, tag & 7
            if fn == 1 and wt == 0:
                self.ir_version = _read_varint(fh, file_size)
            elif fn == 2 and wt == 2:
                self.producer_name = _read_bounded_str(fh, file_size, max_bytes=4096)
                self._scan_text(self.producer_name, f"{self.display_path}:producer_name")
            elif fn == 3 and wt == 2:
                self.producer_version = _read_bounded_str(fh, file_size, max_bytes=4096)
            elif fn == 4 and wt == 2:
                self.model_domain = _read_bounded_str(fh, file_size, max_bytes=4096)
            elif fn == 5 and wt == 0:
                self.model_version = _read_varint(fh, file_size)
            elif fn == 6 and wt == 2:
                doc = _read_bounded_str(fh, file_size)
                self._scan_text(doc, f"{self.display_path}:model.doc_string")
            elif fn == 7 and wt == 2:
                self.has_graph = True
                _, g_end = _read_length(fh, file_size)
                self._parse_graph(fh, g_end, depth=0)
            elif fn == 8 and wt == 2:
                _, o_end = _read_length(fh, file_size)
                dom, ver = "", 0
                while fh.tell() < o_end:
                    t2 = _read_varint(fh, o_end)
                    f2, w2 = t2 >> 3, t2 & 7
                    if f2 == 1 and w2 == 2:
                        dom = _read_bounded_str(fh, o_end, max_bytes=4096)
                    elif f2 == 2 and w2 == 0:
                        ver = _read_varint(fh, o_end)
                    else:
                        _skip_field(fh, w2, o_end)
                self.opsets.append((dom, ver))
            elif fn == 14 and wt == 2:
                _, kv_end = _read_length(fh, file_size)
                k, v = _parse_kv(fh, kv_end)
                if k:
                    self.metadata_props[k] = v[:4096]
                    is_tpl = "template" in k.lower() or "jinja" in k.lower()
                    self._scan_text(v, f"{self.display_path}:meta:{k}", check_template_hint=is_tpl)
            elif fn == 20 and wt == 2:
                _, f_end = _read_length(fh, file_size)
                self._parse_function(fh, f_end)
            else:
                _skip_field(fh, wt, file_size)


def inspect_onnx(path: str | Path, *, display_location: str | None = None) -> FormatReport:
    """Inspect an `.onnx` protobuf ModelProto safely without running ONNX Runtime."""
    file_path = Path(path)
    label = display_location or str(file_path)
    file_size = file_path.stat().st_size
    walker = _OnnxWalker(display_path=label)

    if file_size == 0:
        walker.findings.append(
            Finding(
                rule_id="ONNX-MALFORMED-001",
                severity=Severity.HIGH,
                category="binary_structure",
                title="Empty ONNX file",
                message=f"ONNX file `{label}` is 0 bytes.",
                location=label,
            )
        )
    else:
        try:
            with file_path.open("rb") as fh:
                walker.parse_model(fh, file_size)
        except (OnnxFormatError, OSError, ValueError) as exc:
            walker.findings.append(
                Finding(
                    rule_id="ONNX-MALFORMED-001",
                    severity=Severity.HIGH,
                    category="binary_structure",
                    title="Malformed or truncated ONNX protobuf wire stream",
                    message=f"Failed parsing `{label}`: {exc}",
                    location=label,
                    evidence=str(exc)[:140],
                )
            )
        else:
            if not walker.has_graph or walker.ir_version is None or not (1 <= walker.ir_version <= 100):
                walker.findings.append(
                    Finding(
                        rule_id="ONNX-MALFORMED-001",
                        severity=Severity.HIGH,
                        category="binary_structure",
                        title="Missing graph or invalid ONNX IR version",
                        message=f"`{label}` has ir_version={walker.ir_version!r}, has_graph={walker.has_graph}.",
                        location=label,
                    )
                )

    meta: dict[str, Any] = {
        "ir_version": walker.ir_version,
        "producer_name": walker.producer_name,
        "producer_version": walker.producer_version,
        "opsets": [{"domain": d, "version": v} for d, v in walker.opsets],
        "metadata_props": walker.metadata_props,
        "custom_domains": sorted(walker.custom_domains),
    }
    return FormatReport(
        path=label,
        file_format="onnx",
        format_version=f"ir{walker.ir_version or 0}",
        file_size=file_size,
        header_end=file_size,
        tensor_data_start=file_size,
        declared_data_end=file_size,
        trailing_bytes=0,
        alignment=1,
        tensor_count=walker.tensor_count,
        metadata_count=len(walker.metadata_props),
        metadata=meta,
        tensors=walker.tensors,
        chat_templates=walker.chat_templates,
        findings=walker.findings,
    )

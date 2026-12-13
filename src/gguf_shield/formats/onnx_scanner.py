"""Zero-execution static ONNX protobuf supply-chain scanner (pure stdlib wire parser).

Parses `ModelProto`, `GraphProto` (including recursive `If`/`Loop`/`Scan` subgraphs),
`OperatorSetIdProto`, `NodeProto`, `TensorProto.external_data`, `SparseTensorProto`,
`FunctionProto`, and `metadata_props` directly via protobuf wire framing while skipping
dense weight buffers in O(1) seek.
"""
from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

from gguf_shield.analyzers.template_rules import scan_text_payloads, scan_unicode_stego
from gguf_shield.formats.onnx_helpers import (
    DANGEROUS_OP_NAMES,
    MAX_CUSTOM_OP_FINDINGS,
    MAX_SUBGRAPH_DEPTH,
    MAX_TENSORS_RECORDED,
    MAX_WIRE_FIELDS,
    ONNX_DTYPES,
    SAFE_ONNX_DOMAINS,
    build_onnx_report,
    check_local_external_symlink,
    is_unsafe_external_location,
    make_custom_op_finding,
    make_depth_finding,
    make_extdata_finding,
    make_malformed_finding,
)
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
from gguf_shield.models import Finding, FormatReport, TensorInfo

OnnxFormatError = ProtobufWireError
_MAX_TENSOR_STRINGS = 64


def is_onnx_artifact(path: Path) -> bool:
    """Return True if path has an `.onnx` extension."""
    return path.suffix.lower() == ".onnx"


class _OnnxWalker:
    """Streaming state collector for a single ModelProto scan."""

    def __init__(self, display_path: str, *, base_dir: Path | None = None) -> None:
        self.display_path = display_path
        self.base_dir = base_dir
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
        self._field_count: int = 0
        self._depth_warned: bool = False
        self.has_graph: bool = False

    def _tick_field(self) -> None:
        self._field_count += 1
        if self._field_count > MAX_WIRE_FIELDS:
            raise OnnxFormatError(f"ONNX protobuf field budget exceeded ({MAX_WIRE_FIELDS} fields).")

    def _scan_text(self, text: str, location: str, *, check_template_hint: bool = False) -> None:
        if not text:
            return
        scan_text_payloads(text, location, self.findings)
        scan_unicode_stego(text, location, self.findings)
        if check_template_hint or "{{" in text or "{%" in text:
            self.chat_templates[location] = text

    def _record_custom_domain_or_op(
        self,
        domain: str,
        op_type: str,
        location: str,
        context_label: str,
        *,
        is_danger_op: bool = False,
    ) -> None:
        dom_clean = domain.strip()
        is_unknown_dom = dom_clean not in SAFE_ONNX_DOMAINS
        if not (is_danger_op or is_unknown_dom):
            return
        key = (dom_clean, op_type)
        if key in self._seen_ops:
            return
        self._seen_ops.add(key)
        if is_unknown_dom:
            self.custom_domains.add(dom_clean)
        if self._op_findings_count >= MAX_CUSTOM_OP_FINDINGS:
            return
        self._op_findings_count += 1
        self.findings.append(
            make_custom_op_finding(dom_clean, op_type, location, context_label, is_danger_op=is_danger_op)
        )

    def _parse_tensor(self, fh: BinaryIO, end_offset: int, graph_name: str) -> None:
        name = f"tensor_{self.tensor_count}"
        dims: list[int] = []
        dtype_id = 0
        ext_kv: list[tuple[str, str]] = []
        str_payloads: list[str] = []
        data_loc = 0
        while fh.tell() < end_offset:
            self._tick_field()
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
                if len(str_payloads) < _MAX_TENSOR_STRINGS:
                    str_payloads.append(_read_bounded_str(fh, end_offset, max_bytes=16384))
                else:
                    _skip_field(fh, wt, end_offset)
            elif fn == 8 and wt == 2:
                name = _read_bounded_str(fh, end_offset, max_bytes=4096)
            elif fn == 13 and wt == 2:
                _, kv_end = _read_length(fh, end_offset)
                ext_kv.append(_parse_kv(fh, kv_end))
            elif fn == 14 and wt == 0:
                data_loc = _read_varint(fh, end_offset)
            else:
                _skip_field(fh, wt, end_offset)

        for idx, text_val in enumerate(str_payloads):
            self._scan_text(text_val, f"{self.display_path}:tensor:{name}:string_data[{idx}]")

        self.tensor_count += 1
        dtype_name = ONNX_DTYPES.get(dtype_id, f"ONNX_{dtype_id}")
        if len(self.tensors) < MAX_TENSORS_RECORDED:
            self.tensors.append(
                TensorInfo(
                    name=name,
                    dimensions=tuple(dims),
                    dtype=dtype_name,
                    offset=0,
                    nbytes=None,
                    known_dtype=dtype_id in ONNX_DTYPES,
                )
            )
        if data_loc == 1 or ext_kv:
            for k, v in ext_kv:
                if k.strip().lower() == "location":
                    reason = is_unsafe_external_location(v) or check_local_external_symlink(self.base_dir, v)
                    if reason:
                        self.findings.append(
                            make_extdata_finding(self.display_path, graph_name, name, v, reason)
                        )

    def _parse_sparse_tensor(self, fh: BinaryIO, end_offset: int, graph_name: str) -> None:
        while fh.tell() < end_offset:
            self._tick_field()
            tag = _read_varint(fh, end_offset)
            fn, wt = tag >> 3, tag & 7
            if fn in (1, 2) and wt == 2:
                _, t_end = _read_length(fh, end_offset)
                self._parse_tensor(fh, t_end, graph_name)
            else:
                _skip_field(fh, wt, end_offset)

    def _descend_subgraph(self, fh: BinaryIO, g_start: int, g_end: int, depth: int, loc: str) -> None:
        if depth < MAX_SUBGRAPH_DEPTH:
            fh.seek(g_start)
            self._parse_graph(fh, g_end, depth + 1)
            return
        if not self._depth_warned:
            self._depth_warned = True
            self.findings.append(make_depth_finding(loc))
        fh.seek(g_end)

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
        deferred: list[tuple[int, int, int]] = []
        while fh.tell() < end_offset:
            self._tick_field()
            tag = _read_varint(fh, end_offset)
            fn, wt = tag >> 3, tag & 7
            if fn == 1 and wt == 2:
                attr_name = _read_bounded_str(fh, end_offset, max_bytes=4096)
            elif fn in (4, 9) and wt == 2:
                s_vals.append(_read_bounded_str(fh, end_offset, max_bytes=16384))
            elif fn in (5, 6, 7, 8, 10, 11, 22, 23) and wt == 2:
                _, sub_end = _read_length(fh, end_offset)
                deferred.append((fn, fh.tell(), sub_end))
                fh.seek(sub_end)
            elif fn == 13 and wt == 2:
                doc_str = _read_bounded_str(fh, end_offset)
            elif fn == 20 and wt == 0:
                attr_type = _read_varint(fh, end_offset)
            else:
                _skip_field(fh, wt, end_offset)

        attr_loc = f"{self.display_path}:node:{node_label}:attr:{attr_name or 'attr'}"
        for fn, sub_start, sub_end in deferred:
            if fn in (5, 10):
                fh.seek(sub_start)
                self._parse_tensor(fh, sub_end, graph_name)
            elif fn in (22, 23):
                fh.seek(sub_start)
                self._parse_sparse_tensor(fh, sub_end, graph_name)
            elif fn in (6, 11) or (fn in (7, 8) and attr_type not in (6, 7)):
                self._descend_subgraph(fh, sub_start, sub_end, depth, attr_loc)
        fh.seek(end_offset)

        is_tpl = "template" in attr_name.lower() or "jinja" in attr_name.lower()
        for text_val in s_vals:
            self._scan_text(text_val, attr_loc, check_template_hint=is_tpl)
        if doc_str:
            self._scan_text(doc_str, f"{attr_loc}.doc_string")

    def _parse_opset_import(self, fh: BinaryIO, o_end: int) -> tuple[str, int]:
        dom, ver = "", 0
        while fh.tell() < o_end:
            self._tick_field()
            t2 = _read_varint(fh, o_end)
            f2, w2 = t2 >> 3, t2 & 7
            if f2 == 1 and w2 == 2:
                dom = _read_bounded_str(fh, o_end, max_bytes=4096)
            elif f2 == 2 and w2 == 0:
                ver = _read_varint(fh, o_end)
            else:
                _skip_field(fh, w2, o_end)
        return dom, ver

    def _parse_function(self, fh: BinaryIO, end_offset: int) -> None:
        fn_name, fn_domain, doc_str = "", "", ""
        while fh.tell() < end_offset:
            self._tick_field()
            tag = _read_varint(fh, end_offset)
            fn, wt = tag >> 3, tag & 7
            if fn == 1 and wt == 2:
                fn_name = _read_bounded_str(fh, end_offset, max_bytes=4096)
            elif fn == 7 and wt == 2:
                _, n_end = _read_length(fh, end_offset)
                self._parse_node(fh, n_end, f"fn:{fn_name or 'function'}", depth=0)
            elif fn == 8 and wt == 2:
                doc_str = _read_bounded_str(fh, end_offset)
            elif fn == 9 and wt == 2:
                _, o_end = _read_length(fh, end_offset)
                dom, _ = self._parse_opset_import(fh, o_end)
                if dom:
                    self._record_custom_domain_or_op(
                        dom,
                        "opset_import",
                        f"{self.display_path}:function:{fn_name or 'function'}:opset",
                        f"Function `{fn_name or 'function'}`",
                    )
            elif fn == 10 and wt == 2:
                fn_domain = _read_bounded_str(fh, end_offset, max_bytes=4096)
            elif fn == 11 and wt == 2:
                _, a_end = _read_length(fh, end_offset)
                self._parse_attr(
                    fh, a_end, depth=0, graph_name=f"fn:{fn_name or 'function'}", node_label=fn_name or "function"
                )
            else:
                _skip_field(fh, wt, end_offset)
        if fn_domain:
            self._record_custom_domain_or_op(
                fn_domain,
                fn_name or "function",
                f"{self.display_path}:function:{fn_name or 'function'}",
                f"Function `{fn_name or 'function'}`",
            )
        if doc_str:
            self._scan_text(doc_str, f"{self.display_path}:function:{fn_name or 'function'}.doc_string")

    def _parse_node(self, fh: BinaryIO, end_offset: int, graph_name: str, depth: int) -> None:
        node_name, op_type, domain, doc_str = "", "", "", ""
        while fh.tell() < end_offset:
            self._tick_field()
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
        self._record_custom_domain_or_op(
            domain,
            op_type,
            f"{self.display_path}:graph:{graph_name}:node:{node_name or op_type}",
            f"Graph `{graph_name}`",
            is_danger_op=op_type.strip().lower() in DANGEROUS_OP_NAMES,
        )

    def _parse_graph(self, fh: BinaryIO, end_offset: int, depth: int) -> None:
        graph_name = f"graph_d{depth}" if depth else "main_graph"
        doc_str = ""
        while fh.tell() < end_offset:
            self._tick_field()
            tag = _read_varint(fh, end_offset)
            fn, wt = tag >> 3, tag & 7
            if fn == 2 and wt == 2:
                graph_name = _read_bounded_str(fh, end_offset, max_bytes=4096) or graph_name
            elif fn == 10 and wt == 2:
                doc_str = _read_bounded_str(fh, end_offset)
            elif fn == 1 and wt == 2:
                _, n_end = _read_length(fh, end_offset)
                self._parse_node(fh, n_end, graph_name, depth)
            elif fn == 5 and wt == 2:
                _, t_end = _read_length(fh, end_offset)
                self._parse_tensor(fh, t_end, graph_name)
            elif fn == 15 and wt == 2:
                _, st_end = _read_length(fh, end_offset)
                self._parse_sparse_tensor(fh, st_end, graph_name)
            else:
                _skip_field(fh, wt, end_offset)
        if doc_str:
            self._scan_text(doc_str, f"{self.display_path}:graph:{graph_name}.doc_string")

    def parse_model(self, fh: BinaryIO, file_size: int) -> None:
        while fh.tell() < file_size:
            self._tick_field()
            tag = _read_varint(fh, file_size)
            fn, wt = tag >> 3, tag & 7
            if fn == 1 and wt == 0:
                self.ir_version = _read_varint(fh, file_size)
            elif fn == 2 and wt == 2:
                self.producer_name = _read_bounded_str(fh, file_size, max_bytes=4096)
                self._scan_text(self.producer_name, f"{self.display_path}:producer_name")
            elif fn == 3 and wt == 2:
                self.producer_version = _read_bounded_str(fh, file_size, max_bytes=4096)
                self._scan_text(self.producer_version, f"{self.display_path}:producer_version")
            elif fn == 4 and wt == 2:
                self.model_domain = _read_bounded_str(fh, file_size, max_bytes=4096)
                self._scan_text(self.model_domain, f"{self.display_path}:model_domain")
            elif fn == 5 and wt == 0:
                self.model_version = _read_varint(fh, file_size)
            elif fn == 6 and wt == 2:
                self._scan_text(_read_bounded_str(fh, file_size), f"{self.display_path}:model.doc_string")
            elif fn == 7 and wt == 2:
                self.has_graph = True
                _, g_end = _read_length(fh, file_size)
                self._parse_graph(fh, g_end, depth=0)
            elif fn == 8 and wt == 2:
                _, o_end = _read_length(fh, file_size)
                dom, ver = self._parse_opset_import(fh, o_end)
                self.opsets.append((dom, ver))
                if dom:
                    self._record_custom_domain_or_op(
                        dom, "opset_import", f"{self.display_path}:opset_import:{dom}", "Model opset_import"
                    )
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
    walker = _OnnxWalker(display_path=label, base_dir=file_path.parent)

    if file_size == 0:
        walker.findings.append(make_malformed_finding(label, "Empty ONNX file", f"ONNX file `{label}` is 0 bytes."))
    else:
        try:
            with file_path.open("rb") as fh:
                walker.parse_model(fh, file_size)
        except (OnnxFormatError, OSError, ValueError) as exc:
            walker.findings.append(
                make_malformed_finding(
                    label, "Malformed or truncated ONNX protobuf wire stream", f"Failed parsing `{label}`: {exc}", str(exc)
                )
            )
        else:
            if not walker.has_graph or walker.ir_version is None or not (1 <= walker.ir_version <= 100):
                walker.findings.append(
                    make_malformed_finding(
                        label,
                        "Missing graph or invalid ONNX IR version",
                        f"`{label}` has ir_version={walker.ir_version!r}, has_graph={walker.has_graph}.",
                    )
                )

    return build_onnx_report(
        label=label,
        file_size=file_size,
        ir_version=walker.ir_version,
        producer_name=walker.producer_name,
        producer_version=walker.producer_version,
        opsets=walker.opsets,
        metadata_props=walker.metadata_props,
        custom_domains=walker.custom_domains,
        tensor_count=walker.tensor_count,
        tensors=walker.tensors,
        chat_templates=walker.chat_templates,
        findings=walker.findings,
    )

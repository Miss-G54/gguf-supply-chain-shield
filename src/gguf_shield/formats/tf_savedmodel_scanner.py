"""Zero-execution streaming TensorFlow SavedModel & GraphDef (.pb) scanner (stdlib only).

Uses zero-copy Protobuf wire framing (`protobuf_wire.py`) to inspect `saved_model.pb` and
standalone frozen `GraphDef` `.pb` files without importing TensorFlow:
  - TF-OP-CODE-EXEC: PyFunc / PyFuncStateless / EagerPyFunc / PyCall / LoadLibrary RCE ops
  - TF-OP-FILE-WRITE: WriteFile / Save / SaveV2 / MergeV2Checkpoints / SummaryWriter file writes
  - TF-OP-FILE-READ: ReadFile / MatchingFiles / WholeFileReader* / Restore* arbitrary file reads
  - TF-OP-NETWORK: RpcCall / RpcServer / RpcClient / SendTensor / RecvTensor network ops
  - TF-ATTR-SUSPICIOUS: Sensitive paths (/etc/passwd, .ssh, .bashrc) or URLs embedded in node attrs
  - TF-PARSE-001: Malformed/truncated protobuf wire framing or node-budget exceeded (fail-closed)
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import BinaryIO

from gguf_shield.formats.protobuf_wire import (
    ProtobufWireError,
    read_bounded_str,
    read_length,
    read_varint,
    skip_field,
)
from gguf_shield.models import Finding, FormatReport, Severity

_MAX_NODES = 250_000
_MAX_ATTR_STR_BYTES = 4096

_CODE_EXEC_OPS = frozenset({
    "PyFunc", "PyFuncStateless", "EagerPyFunc", "PyCall", "LoadLibrary", "LoadAndRemapMatrix",
})
_FILE_WRITE_OPS = frozenset({
    "WriteFile", "Save", "SaveV2", "SaveSlices", "MergeV2Checkpoints",
    "SummaryWriter", "CreateSummaryFileWriter", "RecordWriter", "TextLineWriter",
    "WriteAudio", "WriteImage", "WriteScalar", "WriteHistogram",
})
_FILE_READ_OPS = frozenset({
    "ReadFile", "WholeFileReader", "WholeFileReaderV2", "TextLineReader", "TextLineReaderV2",
    "FixedLengthRecordReader", "FixedLengthRecordReaderV2", "TFRecordReader", "TFRecordReaderV2",
    "MatchingFiles", "ShardedFilename", "ShardedFilespec", "Restore", "RestoreV2", "RestoreSlice",
})
_NETWORK_OPS = frozenset({
    "RpcCall", "RpcServer", "RpcClient", "SendTensor", "RecvTensor",
    "CollectiveInitializeCommunicator", "GrpcServer", "HttpRequest",
})

_SUSPICIOUS_ATTR_RE = re.compile(
    r"(?i)(/etc/(?:passwd|shadow|hosts|sudoers)|\.ssh/|authorized_keys|id_rsa|"
    r"\.(?:bashrc|zshrc|profile|aws/credentials|env)\b|https?://|ftp://|file://|\.\./)"
)
_TF_PB_NAMES = frozenset({"saved_model.pb", "keras_metadata.pb", "frozen_graph.pb"})


def is_tf_savedmodel_artifact(path: Path) -> bool:
    """Return True if `path` is a TensorFlow SavedModel or frozen GraphDef `.pb` file."""
    low_name = path.name.lower()
    if low_name in _TF_PB_NAMES:
        return True
    if path.suffix.lower() != ".pb":
        return False
    # Exclude obvious text-format `.pbtxt` masquerading as `.pb` only if plain ASCII comment
    try:
        with path.open("rb") as fh:
            head = fh.read(2)
        return bool(head)
    except OSError:
        return False


def _extract_attr_strings(fh: BinaryIO, attr_end: int) -> list[str]:
    """Decode `AttrValue` string values (`s` field 2 and `list.s` field 1 -> field 2)."""
    values: list[str] = []
    while fh.tell() < attr_end:
        tag = read_varint(fh, attr_end)
        fn, wt = tag >> 3, tag & 7
        if fn == 2 and wt == 2:
            values.append(read_bounded_str(fh, attr_end, max_bytes=_MAX_ATTR_STR_BYTES))
        elif fn == 1 and wt == 2:
            _, list_end = read_length(fh, attr_end)
            while fh.tell() < list_end:
                ltag = read_varint(fh, list_end)
                lfn, lwt = ltag >> 3, ltag & 7
                if lfn == 2 and lwt == 2:
                    values.append(read_bounded_str(fh, list_end, max_bytes=_MAX_ATTR_STR_BYTES))
                else:
                    skip_field(fh, lwt, list_end)
        else:
            skip_field(fh, wt, attr_end)
    return values


def _parse_node_def(
    fh: BinaryIO,
    node_end: int,
    scope: str,
    loc: str,
    findings: list[Finding],
    seen: set[tuple[str, str]],
) -> None:
    """Inspect a single TensorFlow `NodeDef` protobuf message."""
    name = ""
    op = ""
    attr_strings: list[tuple[str, str]] = []
    while fh.tell() < node_end:
        tag = read_varint(fh, node_end)
        fn, wt = tag >> 3, tag & 7
        if fn == 1 and wt == 2:
            name = read_bounded_str(fh, node_end, max_bytes=512)
        elif fn == 2 and wt == 2:
            op = read_bounded_str(fh, node_end, max_bytes=256)
        elif fn == 5 and wt == 2:
            _, entry_end = read_length(fh, node_end)
            key = ""
            vals: list[str] = []
            while fh.tell() < entry_end:
                etag = read_varint(fh, entry_end)
                efn, ewt = etag >> 3, etag & 7
                if efn == 1 and ewt == 2:
                    key = read_bounded_str(fh, entry_end, max_bytes=256)
                elif efn == 2 and ewt == 2:
                    _, val_end = read_length(fh, entry_end)
                    vals.extend(_extract_attr_strings(fh, val_end))
                else:
                    skip_field(fh, ewt, entry_end)
            for v in vals:
                if v:
                    attr_strings.append((key, v))
        else:
            skip_field(fh, wt, node_end)

    node_loc = f"{loc}:{scope}/{name or '<unnamed>'}"
    if op in _CODE_EXEC_OPS:
        k = ("TF-OP-CODE-EXEC", f"{op}:{name}")
        if k not in seen:
            seen.add(k)
            findings.append(
                Finding(
                    rule_id="TF-OP-CODE-EXEC",
                    severity=Severity.CRITICAL,
                    category="supply_chain_code",
                    title=f"TensorFlow arbitrary code execution op `{op}`",
                    message=f"Node `{name or '<unnamed>'}` in `{scope}` invokes `{op}`, allowing arbitrary Python/native execution.",
                    location=node_loc,
                    evidence=f"op={op} node={name}"[:140],
                    remediation="Reject TensorFlow models embedding PyFunc/EagerPyFunc/PyCall/LoadLibrary ops.",
                )
            )
    elif op in _FILE_WRITE_OPS:
        k = ("TF-OP-FILE-WRITE", f"{op}:{name}")
        if k not in seen:
            seen.add(k)
            findings.append(
                Finding(
                    rule_id="TF-OP-FILE-WRITE",
                    severity=Severity.CRITICAL,
                    category="supply_chain_code",
                    title=f"TensorFlow arbitrary file-write op `{op}`",
                    message=f"Node `{name or '<unnamed>'}` in `{scope}` invokes `{op}`, enabling arbitrary file overwrite on load/inference.",
                    location=node_loc,
                    evidence=f"op={op} node={name}"[:140],
                    remediation="Audit or reject SavedModels containing WriteFile/SaveV2/SummaryWriter graph ops.",
                )
            )
    elif op in _FILE_READ_OPS:
        k = ("TF-OP-FILE-READ", f"{op}:{name}")
        if k not in seen:
            seen.add(k)
            findings.append(
                Finding(
                    rule_id="TF-OP-FILE-READ",
                    severity=Severity.HIGH,
                    category="supply_chain_code",
                    title=f"TensorFlow arbitrary file-read op `{op}`",
                    message=f"Node `{name or '<unnamed>'}` in `{scope}` invokes `{op}`, enabling local file exfiltration.",
                    location=node_loc,
                    evidence=f"op={op} node={name}"[:140],
                    remediation="Inspect file paths passed to ReadFile/MatchingFiles/Restore ops.",
                )
            )
    elif op in _NETWORK_OPS:
        k = ("TF-OP-NETWORK", f"{op}:{name}")
        if k not in seen:
            seen.add(k)
            findings.append(
                Finding(
                    rule_id="TF-OP-NETWORK",
                    severity=Severity.CRITICAL,
                    category="supply_chain_code",
                    title=f"TensorFlow network/RPC op `{op}`",
                    message=f"Node `{name or '<unnamed>'}` in `{scope}` invokes network/RPC operator `{op}`.",
                    location=node_loc,
                    evidence=f"op={op} node={name}"[:140],
                    remediation="Reject models containing RPC or raw network tensor transfer ops.",
                )
            )

    for attr_k, attr_v in attr_strings:
        if _SUSPICIOUS_ATTR_RE.search(attr_v):
            k = ("TF-ATTR-SUSPICIOUS", f"{name}:{attr_k}:{attr_v[:60]}")
            if k not in seen:
                seen.add(k)
                findings.append(
                    Finding(
                        rule_id="TF-ATTR-SUSPICIOUS",
                        severity=Severity.HIGH,
                        category="supply_chain_code",
                        title=f"Suspicious path or URL in TensorFlow node `{name or op}`",
                        message=f"Attribute `{attr_k}` on `{op}` node references sensitive path/URL.",
                        location=node_loc,
                        evidence=f"{attr_k}={attr_v}"[:140],
                        remediation="Inspect embedded filesystem paths and external URLs inside graph attributes.",
                    )
                )


def _scan_function_library(
    fh: BinaryIO,
    lib_end: int,
    loc: str,
    findings: list[Finding],
    seen: set[tuple[str, str]],
    counter: list[int],
) -> None:
    """Scan `FunctionDefLibrary` -> `FunctionDef` (field 1) -> `node_def` (field 3)."""
    while fh.tell() < lib_end:
        tag = read_varint(fh, lib_end)
        fn, wt = tag >> 3, tag & 7
        if fn == 1 and wt == 2:
            _, fdef_end = read_length(fh, lib_end)
            while fh.tell() < fdef_end:
                ftag = read_varint(fh, fdef_end)
                ffn, fwt = ftag >> 3, ftag & 7
                if ffn == 3 and fwt == 2:
                    counter[0] += 1
                    if counter[0] > _MAX_NODES:
                        raise ProtobufWireError(f"Graph exceeds {_MAX_NODES} node cap.")
                    _, node_end = read_length(fh, fdef_end)
                    _parse_node_def(fh, node_end, "function_library", loc, findings, seen)
                else:
                    skip_field(fh, fwt, fdef_end)
        else:
            skip_field(fh, wt, lib_end)


def _scan_graph_def(
    fh: BinaryIO,
    graph_end: int,
    loc: str,
    findings: list[Finding],
    seen: set[tuple[str, str]],
    counter: list[int],
) -> None:
    """Scan a TensorFlow `GraphDef` message (`node` field 1, `library` field 2)."""
    while fh.tell() < graph_end:
        tag = read_varint(fh, graph_end)
        fn, wt = tag >> 3, tag & 7
        if fn == 1 and wt == 2:
            counter[0] += 1
            if counter[0] > _MAX_NODES:
                raise ProtobufWireError(f"Graph exceeds {_MAX_NODES} node cap.")
            _, node_end = read_length(fh, graph_end)
            _parse_node_def(fh, node_end, "graph", loc, findings, seen)
        elif fn == 2 and wt == 2:
            _, lib_end = read_length(fh, graph_end)
            _scan_function_library(fh, lib_end, loc, findings, seen, counter)
        else:
            skip_field(fh, wt, graph_end)


def inspect_tf_savedmodel(path: str | Path, *, display_location: str | None = None) -> FormatReport:
    """Stream-inspect a TensorFlow `SavedModel` or frozen `GraphDef` `.pb` file."""
    file_path = Path(path)
    loc = display_location or file_path.name
    file_size = file_path.stat().st_size
    findings: list[Finding] = []
    seen: set[tuple[str, str]] = set()
    node_counter = [0]
    schema_version = 0
    meta_graphs = 0

    try:
        with file_path.open("rb") as fh:
            while fh.tell() < file_size:
                tag = read_varint(fh, file_size)
                fn, wt = tag >> 3, tag & 7
                if fn == 1 and wt == 0:
                    schema_version = read_varint(fh, file_size)
                elif fn == 1 and wt == 2:
                    # Standalone GraphDef (`node` is field 1, wire type 2)
                    node_counter[0] += 1
                    if node_counter[0] > _MAX_NODES:
                        raise ProtobufWireError(f"Graph exceeds {_MAX_NODES} node cap.")
                    _, node_end = read_length(fh, file_size)
                    _parse_node_def(fh, node_end, "graph", loc, findings, seen)
                elif fn == 2 and wt == 2:
                    _, sub_end = read_length(fh, file_size)
                    if schema_version > 0 or file_path.name.lower() == "saved_model.pb":
                        meta_graphs += 1
                        while fh.tell() < sub_end:
                            mtag = read_varint(fh, sub_end)
                            mfn, mwt = mtag >> 3, mtag & 7
                            if mfn == 2 and mwt == 2:
                                _, graph_end = read_length(fh, sub_end)
                                _scan_graph_def(fh, graph_end, loc, findings, seen, node_counter)
                            else:
                                skip_field(fh, mwt, sub_end)
                    else:
                        # Standalone GraphDef FunctionDefLibrary (field 2)
                        _scan_function_library(fh, sub_end, loc, findings, seen, node_counter)
                else:
                    skip_field(fh, wt, file_size)
    except (OSError, ProtobufWireError) as exc:
        findings.append(
            Finding(
                rule_id="TF-PARSE-001",
                severity=Severity.HIGH,
                category="binary_structure",
                title="Malformed TensorFlow protobuf artifact (fail-closed)",
                message=f"Failed to stream-parse `{loc}`: {exc}",
                location=loc,
                evidence=str(exc)[:140],
                remediation="Reject truncated or malformed TensorFlow .pb files.",
            )
        )

    return FormatReport(
        path=str(file_path),
        file_format="tensorflow",
        format_version=str(schema_version or 1),
        file_size=file_size,
        header_end=0,
        tensor_data_start=0,
        declared_data_end=file_size,
        trailing_bytes=0,
        alignment=1,
        tensor_count=0,
        metadata_count=node_counter[0],
        metadata={"schema_version": schema_version, "meta_graphs": meta_graphs, "nodes_scanned": node_counter[0]},
        chat_templates={},
        findings=findings,
    )

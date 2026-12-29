"""Static global classification rules and dotted-attribute traversal guards for Pickle/PyTorch."""
from __future__ import annotations

from dataclasses import replace

from gguf_shield.models import Finding, Severity

_EXEC_EXACT = frozenset({
    "os.system", "os.popen", "os.startfile", "os.posix_spawn", "os.posix_spawnp",
    "posix.system", "posix.popen", "posix.posix_spawn", "posix.posix_spawnp",
    "nt.system", "nt.popen", "nt.startfile", "_winapi.CreateProcess",
    "builtins.eval", "builtins.exec", "builtins.compile", "builtins.__import__", "builtins.breakpoint", "builtins.open",
    "__builtin__.eval", "__builtin__.exec", "__builtin__.compile", "__builtin__.__import__", "__builtin__.open",
    "io.open", "_io.open", "sqlite3.connect", "_sqlite3.connect", "cmd.Cmd.onecmd", "distutils.spawn.spawn",
    "sys.breakpointhook",
    "importlib.import_module", "pkgutil.resolve_name",
    "pydoc.locate", "pydoc.pipepager", "pydoc.tempfilepager", "pydoc.ttypager", "pydoc.getpager", "pydoc.pager",
    "pty.spawn", "shutil.rmtree", "webbrowser.open", "pip.main", "venv.create",
    "pipes.Template", "logging.config.listen", "logging.config.fileConfig",
    "torch.hub.load", "torch.load", "torch.jit.load", "torch.serialization._load",
    "torch.serialization._legacy_load", "torch.storage._load_from_bytes", "torch.package.PackageImporter",
    "numpy.load", "pandas.read_pickle",
    "marshal.loads", "types.FunctionType", "types.CodeType",
    "pickle.loads", "pickle.load", "_pickle.loads", "_pickle.load",
    "dill.loads", "dill.load", "cloudpickle.loads", "cloudpickle.load", "joblib.load",
    "timeit.timeit", "doctest.debug_script", "pdb.run", "pdb.runctx", "pdb.runcall",
    "profile.run", "profile.runctx", "cProfile.run", "cProfile.runctx",
    "code.InteractiveInterpreter", "code.InteractiveConsole", "code.compile_command",
    "uuid._get_command_stdout",
})
_EXEC_PREFIXES = (
    "subprocess.", "_posixsubprocess.", "runpy.", "commands.", "ctypes.", "_ctypes.", "cffi.",
    "os.exec", "os.spawn", "os.fork", "posix.exec", "posix.spawn", "nt.exec", "nt.spawn",
    "pip._internal.", "ensurepip.", "importlib.", "torch.utils.cpp_extension.", "numpy.f2py.",
    "asyncio.create_subprocess", "asyncio.subprocess.", "multiprocessing.", "bdb.", "webbrowser.", "pty.", "_winapi.",
)
_NET_PREFIXES = (
    "socket.", "urllib.", "http.client.", "requests.", "httpx.", "aiohttp.",
    "ftplib.", "smtplib.", "xmlrpc.", "ssl.",
)
_OBF_EXACT = frozenset({
    "builtins.getattr", "__builtin__.getattr",
    "builtins.setattr", "__builtin__.setattr",
    "builtins.delattr", "__builtin__.delattr",
    "builtins.globals", "__builtin__.globals",
    "builtins.locals", "builtins.vars", "__builtin__.vars",
    "operator.attrgetter", "operator.methodcaller",
    "_operator.attrgetter", "_operator.methodcaller",
    "sys.modules", "sys._getframe", "gc.get_objects",
})
_REEXPORTED_DANGER_MODS = frozenset({
    "os", "posix", "nt", "subprocess", "builtins", "__builtin__", "sys",
    "importlib", "ctypes", "socket", "urllib", "requests", "httpx", "pydoc", "shutil",
})


def _matches_exact_or_attr(fqn: str, exact_set: frozenset[str]) -> bool:
    if fqn in exact_set:
        return True
    return any(fqn.startswith(item + ".") for item in exact_set)


def _classify_direct(fqn: str, loc: str) -> Finding | None:
    if _matches_exact_or_attr(fqn, _EXEC_EXACT) or any(fqn.startswith(p) for p in _EXEC_PREFIXES):
        return Finding(
            rule_id="PKL-EXEC-001",
            severity=Severity.CRITICAL,
            category="pickle_rce",
            title=f"Arbitrary code execution global in pickle ({fqn})",
            message=f"Pickle stream imports dangerous callable `{fqn}`, enabling RCE on `pickle.load`/`torch.load`.",
            location=loc,
            evidence=fqn,
            remediation="Do not load this file with pickle/torch.load; convert trusted weights to Safetensors or GGUF.",
        )
    if any(fqn.startswith(p) for p in _NET_PREFIXES):
        return Finding(
            rule_id="PKL-NET-001",
            severity=Severity.CRITICAL,
            category="pickle_network",
            title=f"Network egress global in pickle ({fqn})",
            message=f"Pickle stream imports network primitive `{fqn}`, indicating potential exfiltration or C2 dropper.",
            location=loc,
            evidence=fqn,
            remediation="Quarantine this artifact and reject pickle weights that invoke network modules.",
        )
    if _matches_exact_or_attr(fqn, _OBF_EXACT):
        return Finding(
            rule_id="PKL-OBF-001",
            severity=Severity.CRITICAL,
            category="pickle_obfuscation",
            title=f"Dynamic attribute/gadget resolution in pickle ({fqn})",
            message=f"Pickle stream imports `{fqn}`, commonly used to bypass static global allowlists via gadget chaining.",
            location=loc,
            evidence=fqn,
            remediation="Reject obfuscated pickle streams and prefer Safetensors/GGUF weight formats.",
        )
    return None


def classify_global(module: str, name: str, loc: str) -> Finding | None:
    """Classify a pickle GLOBAL/INST/STACK_GLOBAL import, including dotted attribute traversal."""
    fqn = f"{module}.{name}"
    direct = _classify_direct(fqn, loc)
    if direct is not None:
        return direct

    if "." in name:
        parts = name.split(".")
        # Catch re-exported module traversals like shutil.os.system or random._os.system.
        for idx, seg in enumerate(parts[:-1]):
            norm_mod = seg.lstrip("_") if seg != "__builtin__" else seg
            if norm_mod in _REEXPORTED_DANGER_MODS:
                tail = ".".join(parts[idx + 1 :])
                nested = _classify_direct(f"{norm_mod}.{tail}", loc)
                if nested is not None:
                    return replace(nested, evidence=fqn)
        # Catch dunder attribute traversal gadgets (e.g. torch.__class__.__subclasses__).
        if any(len(seg) > 4 and seg.startswith("__") and seg.endswith("__") for seg in parts):
            return Finding(
                rule_id="PKL-OBF-001",
                severity=Severity.CRITICAL,
                category="pickle_obfuscation",
                title=f"Dunder attribute traversal in pickle global ({fqn})",
                message=(
                    f"Pickle stream resolves dotted dunder attribute `{fqn}` via `pickle._getattribute`, "
                    "a common gadget-chaining sandbox bypass."
                ),
                location=loc,
                evidence=fqn,
                remediation="Reject pickle streams traversing dunder attributes and migrate to Safetensors/GGUF.",
            )
    return None

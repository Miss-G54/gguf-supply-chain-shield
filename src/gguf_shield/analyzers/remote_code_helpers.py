"""Constants, static string/path folders, PEP 263 checks, and alias helpers for `remote_code_ast`."""
from __future__ import annotations

import ast
import base64
import codecs
import re

MAX_PY_BYTES = 4 * 1024 * 1024
_MAX_FOLD_DEPTH = 12
_MAX_FOLD_LEN = 4096

EXEC_EXACT = frozenset({
    "os.system", "os.popen", "os.startfile", "os.forkpty", "os.posix_spawn", "os.posix_spawnp",
    "posix.system", "posix.popen", "posix.posix_spawn", "posix.posix_spawnp",
    "nt.system", "nt.popen", "nt.startfile", "pty.spawn", "pty.fork", "shutil.rmtree",
    "subprocess.Popen", "subprocess.run", "subprocess.call", "subprocess.check_call",
    "subprocess.check_output", "subprocess.getoutput", "subprocess.getstatusoutput",
    "_posixsubprocess.fork_exec",
    "asyncio.create_subprocess_shell", "asyncio.create_subprocess_exec",
    "runpy.run_path", "runpy.run_module", "commands.getoutput", "commands.getstatusoutput",
    "code.InteractiveInterpreter", "code.InteractiveConsole",
    "pydoc.locate", "pydoc.pipepager", "pydoc.tempfilepager", "pydoc.ttypager", "pydoc.getpager", "pydoc.pager",
    "pkgutil.resolve_name", "pip.main",
    "torch.utils.cpp_extension.load", "torch.utils.cpp_extension.load_inline",
    "ctypes.CDLL", "ctypes.WinDLL", "ctypes.PyDLL", "ctypes.OleDLL",
    "ctypes.cdll.LoadLibrary", "ctypes.windll.LoadLibrary", "_ctypes.PyObj_FromPtr", "cffi.FFI",
})
EXEC_PREFIXES = (
    "os.exec", "os.spawn", "posix.exec", "posix.spawn", "nt.exec", "nt.spawn",
    "asyncio.subprocess.", "pip._internal.",
)

DYN_EXACT = frozenset({
    "eval", "exec", "compile", "__import__", "breakpoint",
    "builtins.eval", "builtins.exec", "builtins.compile", "builtins.__import__", "builtins.breakpoint",
    "marshal.loads", "marshal.load", "pickle.loads", "pickle.load", "pickle.Unpickler",
    "_pickle.loads", "_pickle.load", "_pickle.Unpickler",
    "cloudpickle.loads", "cloudpickle.load", "dill.loads", "dill.load",
    "shelve.open", "joblib.load", "yaml.unsafe_load", "yaml.unsafe_load_all",
    "torch.hub.load", "logging.config.listen", "logging.config.fileConfig",
    "sys._getframe", "timeit.timeit", "pdb.run", "pdb.runctx", "pdb.runcall",
    "profile.run", "cProfile.run", "doctest.debug_script",
    "importlib._bootstrap._find_and_load",
    "importlib.util.spec_from_file_location", "importlib.machinery.SourceFileLoader",
    "importlib.machinery.ExtensionFileLoader", "types.CodeType", "types.FunctionType",
})

DANGEROUS_MODULES = frozenset({
    "os", "posix", "nt", "subprocess", "_posixsubprocess", "socket", "urllib", "urllib3", "requests",
    "httpx", "aiohttp", "curl_cffi", "http", "ctypes", "_ctypes", "cffi", "pty", "shutil",
    "builtins", "webbrowser", "ftplib", "smtplib", "runpy", "pydoc", "pkgutil", "_operator",
    "pickle", "_pickle", "cloudpickle", "dill", "marshal", "shelve",
})

DANGEROUS_GETATTR_TARGETS = frozenset({
    "__builtins__", "builtins", "os", "subprocess", "_posixsubprocess", "posix", "nt", "importlib",
    "ctypes", "_ctypes", "pickle", "_pickle", "cloudpickle", "dill", "marshal",
    "runpy", "pty", "shutil", "socket", "pydoc", "pkgutil",
})

DANGEROUS_GETATTR_NAMES = frozenset({
    "eval", "exec", "compile", "__import__", "breakpoint", "system", "popen", "Popen", "urlopen",
    "check_output", "check_call", "getoutput", "getstatusoutput", "locate", "resolve_name",
    "create_subprocess_shell", "create_subprocess_exec", "LoadLibrary", "load_inline",
    "run_path", "run_module", "unsafe_load", "__subclasses__", "__globals__", "__builtins__",
})

DANGEROUS_REFLECTION_ATTRS = frozenset({
    "__subclasses__", "__globals__", "__builtins__",
    "f_globals", "f_builtins", "f_back", "f_locals", "tb_frame", "gi_frame", "cr_frame", "ag_frame",
})
DANGEROUS_EXTENSION_METHODS = frozenset({"load_extension", "enable_load_extension"})

NET_EXACT = frozenset({
    "urllib.request.urlopen", "urllib.request.urlretrieve", "urllib.request.Request",
    "urllib.request.build_opener", "urllib3.PoolManager", "urllib3.HTTPConnectionPool",
    "urllib3.HTTPSConnectionPool", "urllib3.request",
    "http.client.HTTPConnection", "http.client.HTTPSConnection",
    "socket.socket", "socket.create_connection", "socket.create_server",
    "webbrowser.open", "webbrowser.open_new", "webbrowser.open_new_tab",
    "xmlrpc.client.ServerProxy", "aiohttp.request",
})
NET_PREFIXES = (
    "requests.get", "requests.post", "requests.put", "requests.delete",
    "requests.request", "requests.Session", "httpx.get", "httpx.post",
    "httpx.request", "httpx.Client", "httpx.AsyncClient", "aiohttp.ClientSession",
    "curl_cffi.requests.get", "curl_cffi.requests.post",
    "curl_cffi.requests.request", "curl_cffi.requests.Session",
    "ftplib.FTP", "smtplib.SMTP",
)

STAR_EXPORTS: dict[str, tuple[str, ...]] = {
    "os": (
        "system", "popen", "startfile", "forkpty", "posix_spawn", "posix_spawnp",
        "execl", "execle", "execlp", "execlpe", "execv", "execve", "execvp", "execvpe",
        "spawnl", "spawnle", "spawnlp", "spawnlpe", "spawnv", "spawnve", "spawnvp", "spawnvpe",
        "environ", "environb", "getenv",
    ),
    "posix": ("system", "popen", "posix_spawn", "posix_spawnp", "environ"),
    "nt": ("system", "startfile", "environ"),
    "subprocess": ("Popen", "run", "call", "check_call", "check_output", "getoutput", "getstatusoutput"),
    "urllib.request": ("urlopen", "urlretrieve", "Request", "build_opener"),
    "urllib3": ("PoolManager", "HTTPConnectionPool", "HTTPSConnectionPool", "request"),
    "requests": ("get", "post", "put", "delete", "request", "Session"),
    "httpx": ("get", "post", "request", "Client", "AsyncClient"),
    "aiohttp": ("ClientSession", "request"),
    "socket": ("socket", "create_connection", "create_server"),
    "ctypes": ("CDLL", "WinDLL", "PyDLL", "OleDLL", "cdll", "windll"),
    "pickle": ("loads", "load", "Unpickler"),
    "_pickle": ("loads", "load", "Unpickler"),
    "cloudpickle": ("loads", "load"),
    "dill": ("loads", "load"),
    "marshal": ("loads", "load"),
    "shutil": ("rmtree",),
    "pty": ("spawn", "fork"),
    "asyncio": ("create_subprocess_shell", "create_subprocess_exec"),
    "runpy": ("run_path", "run_module"),
    "webbrowser": ("open", "open_new", "open_new_tab"),
    "builtins": ("eval", "exec", "compile", "__import__", "getattr"),
    "yaml": ("load", "unsafe_load", "unsafe_load_all"),
    "operator": ("attrgetter", "methodcaller"),
    "_operator": ("attrgetter", "methodcaller"),
    "pydoc": ("locate", "pipepager", "tempfilepager"),
    "pkgutil": ("resolve_name",),
}

CRED_PATH_RE = re.compile(
    r"(?:~/\.ssh/|/\.ssh/|\.ssh/config\b|\bid_rsa\b|\bid_ed25519\b|"
    r"(?:~/)?\.aws/credentials|/etc/shadow|~/\.netrc|(?:~/)?\.kube/config|"
    r"\.git-credentials|authorized_keys|(?:~/)?(?:\.cache/)?huggingface/token|"
    r"~/\.npmrc|~/\.pypirc|\.config/gcloud)",
    re.IGNORECASE,
)
FALLBACK_EXEC_RE = re.compile(r"\b(?:os\.system|os\.popen|subprocess\.(?:Popen|run|call|check_output))\s*\(")
FALLBACK_DYN_RE = re.compile(r"\b(?:eval|exec|__import__|pickle\.loads|marshal\.loads)\s*\(")
FALLBACK_NET_RE = re.compile(r"\b(?:urllib\.request\.urlopen|requests\.(?:get|post)|socket\.create_connection)\s*\(")

_PEP263_RE = re.compile(r"^[ \t\f]*#.*?coding[:=][ \t]*([-_.a-zA-Z0-9]+)")
_SAFE_CODINGS = frozenset({
    "utf-8", "utf8", "utf-8-sig", "ascii", "us-ascii",
    "latin-1", "latin1", "iso-8859-1", "iso8859-1", "cp1252", "windows-1252",
})
_YAML_SAFE_LOADERS = frozenset({"SafeLoader", "CSafeLoader", "BaseLoader", "CBaseLoader"})


def is_dangerous_ref(ref: str) -> bool:
    """Return True if a resolved reference points to a sensitive module/callable."""
    root = ref.split(".", 1)[0]
    return (
        ref in EXEC_EXACT
        or any(ref.startswith(p) for p in EXEC_PREFIXES)
        or ref in DYN_EXACT
        or ref in NET_EXACT
        or any(ref.startswith(p) for p in NET_PREFIXES)
        or root in DANGEROUS_MODULES
        or ref in ("importlib.import_module", "builtins.getattr", "getattr")
    )


def detect_nonstandard_coding(source: str) -> tuple[str, str | None] | None:
    """Detect deceptive PEP 263 source encoding declarations in lines 1-2."""
    lines = source.lstrip("\ufeff").splitlines(keepends=True)
    for idx, line in enumerate(lines[:2]):
        m = _PEP263_RE.match(line)
        if not m:
            continue
        raw_codec = m.group(1)
        norm = raw_codec.lower().replace("_", "-")
        if norm in _SAFE_CODINGS:
            return None
        stripped_lines = list(lines)
        stripped_lines[idx] = "# coding cookie stripped\n"
        body = "".join(stripped_lines)
        decoded: str | None = None
        try:
            if norm in ("unicode-escape", "raw-unicode-escape"):
                decoded = body.encode("latin-1", errors="ignore").decode(norm.replace("-", "_"), errors="ignore")
            elif norm in ("rot-13", "rot13"):
                decoded = codecs.decode(body, "rot_13")
            elif norm in ("utf-7", "utf7"):
                decoded = body.encode("ascii", errors="ignore").decode("utf-7", errors="ignore")
        except Exception:
            decoded = None
        return raw_codec, decoded
    return None


def _fold_int(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _fold_int(node.operand)
        return -inner if inner is not None else None
    return None


def _fold_bytes(node: ast.AST, str_vars: dict[str, str], depth: int) -> bytes | None:
    if depth > _MAX_FOLD_DEPTH:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, bytes):
        return node.value[:_MAX_FOLD_LEN]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("bytes", "bytearray") and len(node.args) == 1:
        seq = node.args[0]
        if isinstance(seq, (ast.List, ast.Tuple)) and len(seq.elts) <= _MAX_FOLD_LEN:
            vals = [_fold_int(el) for el in seq.elts]
            if all(v is not None and 0 <= v <= 255 for v in vals):
                return bytes(v for v in vals if v is not None)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        attr = node.func.attr
        if attr == "fromhex" and isinstance(node.func.value, ast.Name) and node.func.value.id == "bytes" and len(node.args) == 1:
            hx = fold_str(node.args[0], str_vars, depth + 1)
            if hx is not None:
                try:
                    return bytes.fromhex(hx)[:_MAX_FOLD_LEN]
                except ValueError:
                    return None
        if attr in ("b64decode", "urlsafe_b64decode") and node.args:
            arg_s = fold_str(node.args[0], str_vars, depth + 1)
            arg_b = arg_s.encode("ascii", errors="ignore") if arg_s is not None else _fold_bytes(node.args[0], str_vars, depth + 1)
            if arg_b is not None:
                try:
                    fn = base64.urlsafe_b64decode if attr == "urlsafe_b64decode" else base64.b64decode
                    return fn(arg_b)[:_MAX_FOLD_LEN]
                except Exception:
                    return None
        if attr == "encode":
            s = fold_str(node.func.value, str_vars, depth + 1)
            if s is not None:
                return s.encode("utf-8", errors="ignore")[:_MAX_FOLD_LEN]
    return None


def fold_str(node: ast.AST, str_vars: dict[str, str] | None = None, depth: int = 0) -> str | None:
    """Statically fold obfuscated Python string expressions without executing code."""
    if depth > _MAX_FOLD_DEPTH:
        return None
    sv = str_vars or {}
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value[:_MAX_FOLD_LEN]
    if isinstance(node, ast.Name):
        return sv.get(node.id)
    if isinstance(node, ast.NamedExpr):
        return fold_str(node.value, sv, depth + 1)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = fold_str(node.left, sv, depth + 1), fold_str(node.right, sv, depth + 1)
        if left is not None and right is not None and len(left) + len(right) <= _MAX_FOLD_LEN:
            return left + right
        return None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        ls, ri = fold_str(node.left, sv, depth + 1), _fold_int(node.right)
        if ls is not None and ri is not None and 0 <= ri <= _MAX_FOLD_LEN and len(ls) * ri <= _MAX_FOLD_LEN:
            return ls * ri
        li, rs = _fold_int(node.left), fold_str(node.right, sv, depth + 1)
        if rs is not None and li is not None and 0 <= li <= _MAX_FOLD_LEN and len(rs) * li <= _MAX_FOLD_LEN:
            return rs * li
        return None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        fmt = fold_str(node.left, sv, depth + 1)
        if fmt is not None:
            if isinstance(node.right, (ast.Tuple, ast.List)):
                rhs_items = [fold_str(el, sv, depth + 1) for el in node.right.elts]
                if all(p is not None for p in rhs_items):
                    try:
                        out = fmt % tuple(p for p in rhs_items if p is not None)
                        return out if len(out) <= _MAX_FOLD_LEN else None
                    except (TypeError, ValueError):
                        return None
            else:
                rhs_s = fold_str(node.right, sv, depth + 1)
                if rhs_s is not None:
                    try:
                        out = fmt % rhs_s
                        return out if len(out) <= _MAX_FOLD_LEN else None
                    except (TypeError, ValueError):
                        return None
        return None
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        total = 0
        for val in node.values:
            piece = fold_str(val.value, sv, depth + 1) if isinstance(val, ast.FormattedValue) else fold_str(val, sv, depth + 1)
            if piece is None or (total := total + len(piece)) > _MAX_FOLD_LEN:
                return None
            parts.append(piece)
        return "".join(parts)
    if isinstance(node, ast.Subscript):
        base = fold_str(node.value, sv, depth + 1)
        if base is None:
            return None
        if isinstance(node.slice, ast.Slice):
            lo = _fold_int(node.slice.lower) if node.slice.lower is not None else None
            hi = _fold_int(node.slice.upper) if node.slice.upper is not None else None
            st = _fold_int(node.slice.step) if node.slice.step is not None else None
            if (
                (node.slice.lower is not None and lo is None)
                or (node.slice.upper is not None and hi is None)
                or (node.slice.step is not None and st is None)
                or st == 0
            ):
                return None
            return base[slice(lo, hi, st)]
        idx = _fold_int(node.slice)
        return base[idx] if idx is not None and -len(base) <= idx < len(base) else None
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id == "chr" and len(node.args) == 1:
            code = _fold_int(node.args[0])
            return chr(code) if code is not None and 0 <= code <= 0x10FFFF else None
        if isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            if attr == "join" and len(node.args) == 1 and isinstance(node.args[0], (ast.List, ast.Tuple)):
                sep = fold_str(node.func.value, sv, depth + 1)
                if sep is not None:
                    items = [fold_str(el, sv, depth + 1) for el in node.args[0].elts]
                    if all(p is not None for p in items):
                        joined = sep.join(p for p in items if p is not None)
                        return joined if len(joined) <= _MAX_FOLD_LEN else None
            if attr == "format":
                fmt = fold_str(node.func.value, sv, depth + 1)
                if fmt is not None:
                    f_args = [fold_str(a, sv, depth + 1) for a in node.args]
                    f_kw = {kw.arg: fold_str(kw.value, sv, depth + 1) for kw in node.keywords if kw.arg}
                    if all(a is not None for a in f_args) and all(v is not None for v in f_kw.values()):
                        try:
                            out = fmt.format(
                                *(a for a in f_args if a is not None),
                                **{k: v for k, v in f_kw.items() if v is not None},
                            )
                            return out if len(out) <= _MAX_FOLD_LEN else None
                        except (IndexError, KeyError, ValueError):
                            return None
            if attr == "decode":
                raw_b = _fold_bytes(node.func.value, sv, depth + 1)
                if raw_b is not None:
                    return raw_b.decode("utf-8", errors="ignore")
                if len(node.args) >= 2:
                    s_arg = fold_str(node.args[0], sv, depth + 1)
                    enc_arg = fold_str(node.args[1], sv, depth + 1)
                    if s_arg is not None and enc_arg and enc_arg.lower().replace("_", "-") in ("rot-13", "rot13"):
                        return codecs.decode(s_arg, "rot_13")
    return None


def fold_path_str(node: ast.AST, str_vars: dict[str, str], depth: int = 0) -> str | None:
    """Fold path expressions including `Path.home() / '.ssh' / 'id_rsa'` and `os.path.join(...)`."""
    if depth > _MAX_FOLD_DEPTH:
        return None
    direct = fold_str(node, str_vars, depth + 1)
    if direct is not None:
        return direct
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        right = fold_path_str(node.right, str_vars, depth + 1)
        if right is None:
            return None
        left = fold_path_str(node.left, str_vars, depth + 1)
        if left is None and isinstance(node.left, ast.Call):
            if isinstance(node.left.func, ast.Attribute) and node.left.func.attr == "home":
                left = "~"
        return f"{left}/{right}" if left else right
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in ("Path", "PurePath", "PosixPath", "WindowsPath") and node.args:
            clean = [s for s in (fold_path_str(a, str_vars, depth + 1) for a in node.args) if s]
            if clean:
                return "/".join(clean)
        if isinstance(node.func, ast.Attribute):
            if node.func.attr == "home" and not node.args:
                return "~"
            if node.func.attr == "joinpath" and node.args:
                left = fold_path_str(node.func.value, str_vars, depth + 1)
                parts = [s for s in (fold_path_str(a, str_vars, depth + 1) for a in node.args) if s]
                if left:
                    parts = [left, *parts]
                if len(parts) >= 2:
                    return "/".join(parts)
            if node.func.attr == "join" and node.args:
                clean = [s for s in (fold_path_str(a, str_vars, depth + 1) for a in node.args) if s]
                if len(clean) >= 2:
                    return "/".join(clean)
            if node.func.attr == "expanduser":
                if len(node.args) == 1:
                    return fold_path_str(node.args[0], str_vars, depth + 1)
                if not node.args:
                    return fold_path_str(node.func.value, str_vars, depth + 1)
    return None


def is_safe_yaml_load(node: ast.Call) -> bool:
    """Return True if `yaml.load(...)` explicitly passes SafeLoader/BaseLoader."""
    loader_node: ast.AST | None = node.args[1] if len(node.args) >= 2 else None
    for kw in node.keywords:
        if kw.arg == "Loader":
            loader_node = kw.value
    if loader_node is None:
        return False
    if isinstance(loader_node, ast.Name):
        return loader_node.id in _YAML_SAFE_LOADERS
    if isinstance(loader_node, ast.Attribute):
        return loader_node.attr in _YAML_SAFE_LOADERS
    return False

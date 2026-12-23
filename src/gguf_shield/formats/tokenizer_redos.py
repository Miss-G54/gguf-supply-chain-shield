"""Linear-time static regex ReDoS analyzer for HuggingFace tokenizer Split/Replace patterns."""
from __future__ import annotations

import re
from typing import Any

from gguf_shield.formats.tokenizer_primitives import MAX_REGEX_GROUP_DEPTH, MAX_REGEX_LEN

_BACKREF_RE = re.compile(r"(?<!\\)(?:\\\\)*(?:\\[1-9]|\\k<[A-Za-z_]\w*>)")
_BROAD_ESCAPE_CLASSES = frozenset({".", r"\s", r"\S", r"\w", r"\W", r"\d", r"\D", r"\p", r"\P"})


def _read_quantifier(pattern: str, idx: int) -> tuple[str | None, int, int]:
    """Parse quantifier at idx; return (kind: None|'repeat'|'unbounded'|'huge', max_val, next_idx)."""
    n = len(pattern)
    if idx >= n:
        return None, 0, idx
    ch = pattern[idx]
    if ch in ("+", "*"):
        nxt = idx + 1
        if nxt < n and pattern[nxt] in ("?", "+"):
            nxt += 1
        return "unbounded", 10**9, nxt
    if ch == "{":
        close = pattern.find("}", idx + 1, min(n, idx + 32))
        if close != -1:
            body = pattern[idx + 1 : close]
            parts = body.split(",")
            nxt = close + 1
            if nxt < n and pattern[nxt] in ("?", "+"):
                nxt += 1
            if len(parts) == 1 and parts[0].isdigit():
                val = int(parts[0])
                if val > 1000:
                    return "huge", val, nxt
                if val > 20:
                    return "unbounded", val, nxt
                if val > 1:
                    return "repeat", val, nxt
            elif len(parts) == 2 and (parts[0] == "" or parts[0].isdigit()) and (parts[1] == "" or parts[1].isdigit()):
                lo = int(parts[0]) if parts[0] else 0
                if parts[1] == "":
                    return ("huge" if lo > 1000 else "unbounded"), 10**9, nxt
                hi = int(parts[1])
                if hi > 1000:
                    return "huge", hi, nxt
                if hi > 20:
                    return "unbounded", hi, nxt
                if hi > 1:
                    return "repeat", hi, nxt
    return None, 0, idx


def _branch_is_nullable(tokens: list[tuple[str, bool]]) -> bool:
    """Return True only if branch is empty or every atom in branch is optional (? or *)."""
    if not tokens:
        return True
    return all(opt for _, opt in tokens)


def detect_redos_pattern(
    pattern: str,
    *,
    max_len: int = MAX_REGEX_LEN,
    max_group_depth: int = MAX_REGEX_GROUP_DEPTH,
) -> str | None:
    """Linear-time static regex ReDoS analyzer (never compiles or runs untrusted regexes)."""
    if len(pattern) > max_len:
        return f"Regex length {len(pattern)} exceeds {max_len} char cap"
    if _BACKREF_RE.search(pattern):
        return "Backreference inside tokenizer regex (exponential backtracking risk)"

    # Frame: [has_inner_quant, has_alt, branches_list, cur_branch_tokens, case_insensitive]
    stack: list[list[Any]] = []
    in_class = False
    class_start = -1
    class_buf: list[str] = []
    i = 0
    n = len(pattern)
    global_ci = pattern.startswith("(?i)")

    while i < n:
        ch = pattern[i]
        if ch == "\\":
            tok = pattern[i : i + 2]
            if in_class:
                class_buf.append(tok)
            elif stack:
                stack[-1][3].append((tok, False))
            i += 2
            continue
        if in_class:
            # Leading ']' right after '[' or '[^' is a literal character, not closing bracket
            is_leading_close = (i == class_start + 1) or (i == class_start + 2 and pattern[class_start + 1] == "^")
            if ch == "]" and not is_leading_close:
                in_class = False
                if stack:
                    stack[-1][3].append((f"[{''.join(class_buf)}]", False))
                class_buf = []
            else:
                class_buf.append(ch)
            i += 1
            continue
        if ch == "[":
            in_class = True
            class_start = i
            class_buf = []
            i += 1
            continue
        if ch == "(":
            if len(stack) + 1 > max_group_depth:
                return f"Regex group nesting exceeds {max_group_depth}"
            j = i + 1
            ci = stack[-1][4] if stack else global_ci
            if j < n and pattern[j] == "?":
                j += 1
                neg = False
                while j < n and pattern[j] in "aiLmsux-":
                    if pattern[j] == "-":
                        neg = True
                    elif pattern[j] == "i":
                        ci = not neg
                    j += 1
                if j < n and pattern[j] in (":", "=", "!", "<"):
                    j += 1
                    if j < n and pattern[j - 1] == "<" and pattern[j] in ("=", "!"):
                        j += 1
            stack.append([False, False, [], [], ci])
            i = j
            continue
        if ch == "|" and stack:
            frame = stack[-1]
            frame[1] = True
            frame[2].append(frame[3])
            frame[3] = []
            i += 1
            continue
        if ch == ")" and stack:
            frame = stack.pop()
            frame[2].append(frame[3])
            qkind, _, nxt = _read_quantifier(pattern, i + 1)
            if qkind == "huge":
                return "Extreme bounded repetition count (>1000) in regex"
            if qkind in ("unbounded", "repeat"):
                if frame[0]:
                    return "Nested quantifier inside repeated group"
                if qkind == "unbounded" and frame[1]:
                    branches: list[list[tuple[str, bool]]] = frame[2]
                    if any(_branch_is_nullable(b) for b in branches):
                        return "Quantified alternation with nullable/optional branch"
                    ci_flag = bool(frame[4])
                    starts = [b[0][0].lower() if (ci_flag and len(b[0][0]) == 1) else b[0][0] for b in branches]
                    if len(set(starts)) < len(starts) or any(s in _BROAD_ESCAPE_CLASSES for s in starts):
                        return "Quantified overlapping alternation branches"
                if stack:
                    stack[-1][0] = True
            elif stack and frame[0]:
                stack[-1][0] = True
            i = nxt
            continue
        if ch == "?":
            if stack and stack[-1][3]:
                tok_s, _ = stack[-1][3][-1]
                stack[-1][3][-1] = (tok_s, True)
            i += 1
            continue
        if ch in ("+", "*", "{"):
            qkind, _, nxt = _read_quantifier(pattern, i)
            if qkind == "huge":
                return "Extreme bounded repetition count (>1000) in regex"
            if qkind in ("unbounded", "repeat") and stack:
                stack[-1][0] = True
                if ch == "*" and stack[-1][3]:
                    tok_s, _ = stack[-1][3][-1]
                    stack[-1][3][-1] = (tok_s, True)
            i = nxt if nxt > i else i + 1
            continue
        if stack:
            stack[-1][3].append((ch, False))
        i += 1
    return None

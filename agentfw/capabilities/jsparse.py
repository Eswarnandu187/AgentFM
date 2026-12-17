"""Lightweight JavaScript/TypeScript structure extractor (standard library only).

Not a full parser: it masks strings and comments, then finds imports, functions,
arrow functions, classes, methods, test cases and the calls inside each body by
pattern and brace matching. That is enough for the code graph (impact analysis,
retrieval, test selection). Unusual syntax can be missed; Tree-sitter can replace
`parse()` later behind the same output shape.
"""
from __future__ import annotations

import re

JS_EXTS = (".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx")
IDENT = r"[A-Za-z_$][\w$]*"
KEYWORDS = {"if", "for", "while", "switch", "catch", "return", "function", "typeof", "new", "await", "super",
            "import", "require", "constructor", "else", "do", "try", "with", "delete", "void", "yield", "in", "of"}

_FUNC = re.compile(rf"(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*({IDENT})\s*(?:<[^>]*>)?\s*\(")
_ARROW = re.compile(rf"(?:export\s+)?(?:const|let|var)\s+({IDENT})\s*(?::[^=;]+)?=\s*(?:async\s+)?"
                    rf"(?:function\b[^(]*\(|\([^)]*\)\s*(?::[^=;{{]+)?=>|{IDENT}\s*=>)")
_CLASS = re.compile(rf"(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+({IDENT})(?:\s*<[^>]*>)?"
                    rf"(?:\s+extends\s+({IDENT}(?:\.{IDENT})*))?")
_METHOD = re.compile(rf"^[ \t]*(?:(?:static|async|public|private|protected|readonly|override|get|set)\s+)*"
                     rf"\*?\s*({IDENT})\s*(?:<[^>]*>)?\s*\([^)]*\)\s*(?::[^{{;]+)?\{{", re.M)
_CALL = re.compile(rf"(?<![\w$])((?:{IDENT}\.)*{IDENT})\s*(?:<[^>()]*>)?\s*\(")
_IMPORTS = [re.compile(r"""import\s+(?:[^'";]+?\s+from\s+)?['"]([^'"]+)['"]"""),
            re.compile(r"""export\s+[^'";]*?\s+from\s+['"]([^'"]+)['"]"""),
            re.compile(r"""require\(\s*['"]([^'"]+)['"]\s*\)"""),
            re.compile(r"""import\(\s*['"]([^'"]+)['"]\s*\)""")]
_TEST = re.compile(r"""(?<![\w$.])(?:it|test)(?:\.(?:only|skip|each\([^)]*\)))?\s*\(\s*(['"`])(.+?)\1""")


def mask(src: str) -> str:
    """Replace the contents of strings and comments with spaces (same length, newlines kept)."""
    out, i, n = list(src), 0, len(src)
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            j = src.find("\n", i)
            j = n if j < 0 else j
            for k in range(i, j):
                out[k] = " "
            i = j
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            for k in range(i, j):
                if out[k] != "\n":
                    out[k] = " "
            i = j
        elif c in "'\"`":
            j = i + 1
            while j < n and src[j] != c:
                if src[j] == "\\":
                    j += 1
                elif c != "`" and src[j] == "\n":
                    break
                j += 1
            for k in range(i + 1, min(j, n)):
                if out[k] != "\n":
                    out[k] = " "
            i = j + 1
        else:
            i += 1
    return "".join(out)


def _match(masked: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    for k in range(open_idx, len(masked)):
        if masked[k] == open_ch:
            depth += 1
        elif masked[k] == close_ch:
            depth -= 1
            if depth == 0:
                return k
    return len(masked) - 1


def _body(masked: str, start: int) -> tuple[int, int]:
    """Span of the block that starts at the first `{` after `start` (or the expression to line end)."""
    brace, semi = masked.find("{", start), masked.find("\n", start)
    if brace < 0 or (0 <= semi < brace and "=>" in masked[start:semi] and "{" not in masked[start:semi]):
        end = semi if semi >= 0 else len(masked)
        return start, end
    return brace, _match(masked, brace)


def _calls(masked_body: str) -> list[str]:
    names = set()
    for m in _CALL.finditer(masked_body):
        short = m.group(1).rsplit(".", 1)[-1]
        if short not in KEYWORDS:
            names.add(m.group(1))
    return sorted(names)


def _line(src: str, idx: int) -> int:
    return src.count("\n", 0, idx) + 1


def is_js_test_file(rel: str) -> bool:
    name = rel.rsplit("/", 1)[-1]
    return bool(re.search(r"\.(test|spec)\.[cm]?[jt]sx?$", name)) or "/__tests__/" in f"/{rel}"


def parse(src: str, test_file: bool = False) -> dict:
    masked = mask(src)
    imports = sorted({m.group(1) for rx in _IMPORTS for m in rx.finditer(src)})
    classes, functions, tests, taken = [], [], [], []
    for m in _CLASS.finditer(masked):
        b0, b1 = _body(masked, m.end())
        body = masked[b0 + 1:b1]
        methods = []
        for mm in _METHOD.finditer(body):
            name = mm.group(1)
            if name in KEYWORDS - {"constructor"} or _depth(body, mm.start()) != 0:
                continue
            ms = b0 + 1 + mm.start()
            open_idx = b0 + 1 + mm.end() - 1
            me = _match(masked, open_idx)
            methods.append({"name": name, "lines": [_line(src, ms), _line(src, me)],
                            "calls": _calls(masked[open_idx:me])})
        classes.append({"name": m.group(1), "bases": [m.group(2)] if m.group(2) else [],
                        "lines": [_line(src, m.start()), _line(src, b1)], "methods": methods})
        taken.append((b0, b1))
    for rx in (_FUNC, _ARROW):
        for m in rx.finditer(masked):
            if any(a < m.start() < b for a, b in taken):
                continue  # inside a class body: already a method
            b0, b1 = _body(masked, m.end() - 1)
            functions.append({"name": m.group(1), "lines": [_line(src, m.start()), _line(src, b1)],
                              "calls": _calls(masked[b0:b1 + 1])})
    if test_file:
        for m in _TEST.finditer(src):
            p_open = src.find("(", m.start())
            end = _match(masked, p_open, "(", ")")
            tests.append({"name": m.group(2)[:120], "lines": [_line(src, m.start()), _line(src, end)],
                          "calls": _calls(masked[m.end():end])})
    return {"imports": imports, "classes": classes, "functions": functions, "tests": tests}


def _depth(body: str, idx: int) -> int:
    return body.count("{", 0, idx) - body.count("}", 0, idx)

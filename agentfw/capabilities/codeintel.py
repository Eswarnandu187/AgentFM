"""Codebase Intelligence Engine: a graph of the actual source code.

Python is indexed with the stdlib `ast` module; JavaScript/TypeScript with
jsparse.py (pattern-based). Tree-sitter can replace either behind the same
indexer interface. Indexing is
incremental: only files whose sha changed are re-parsed; CALLS/TESTS edges
are re-resolved globally because a change in one file can resolve calls in
another.
"""
from __future__ import annotations

import ast
import hashlib
import re
from pathlib import Path

from ..contracts.common import Provenance, TrustLevel, utcnow
from ..contracts.ontology import EdgeType, Node, NodeType
from ..infra.db import Database
from ..knowledge.graph_store import GraphStore
from .jsparse import JS_EXTS, is_js_test_file
from .jsparse import parse as parse_js

CODE_EXTS = (".py",) + JS_EXTS

SKIP_DIRS = {".git", ".agentfw", "__pycache__", "node_modules", ".venv", "venv", "dist", "build"}
PROV = Provenance(TrustLevel.SYSTEM, "codeintel:ast")


def is_test_file(rel: str) -> bool:
    name = rel.rsplit("/", 1)[-1]
    if rel.endswith(JS_EXTS):
        return is_js_test_file(rel)
    return name.startswith("test_") or name.endswith("_test.py")


class CodeIndexer:
    def __init__(self, db: Database, graph: GraphStore, project_id: str, workspace: Path):
        self.db, self.graph, self.project_id, self.ws = db, graph, project_id, workspace

    def files(self) -> list[str]:
        out = []
        for p in self.ws.rglob("*"):
            if p.is_file() and not any(part in SKIP_DIRS for part in p.relative_to(self.ws).parts):
                out.append(p.relative_to(self.ws).as_posix())
        return sorted(out)

    def structure(self, limit: int = 200) -> str:
        fs = self.files()
        return "\n".join(fs[:limit]) + (f"\n… {len(fs) - limit} more" if len(fs) > limit else "")

    # -- indexing -------------------------------------------------------------
    def refresh(self) -> list[str]:
        """Re-index changed .py files. Returns changed paths."""
        known = {r["path"]: r["sha"] for r in self.db.query(
            "SELECT path, sha FROM file_index WHERE project_id=?", (self.project_id,))}
        current = {f for f in self.files() if f.endswith(CODE_EXTS)}
        changed = []
        for gone in set(known) - current:
            self.graph.delete_file(self.project_id, gone)
            self.db.execute("DELETE FROM file_index WHERE project_id=? AND path=?", (self.project_id, gone))
            changed.append(gone)
        for rel in sorted(current):
            data = (self.ws / rel).read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            if known.get(rel) == sha:
                continue
            changed.append(rel)
            with self.db.tx():
                self.graph.delete_file(self.project_id, rel)
                self._index_file(rel, data.decode("utf-8", "replace"))
                self.db.execute("INSERT OR REPLACE INTO file_index VALUES (?,?,?,?)",
                                (self.project_id, rel, sha, utcnow().isoformat()))
        if changed:
            self._resolve_calls()
        return changed

    def _node(self, t: NodeType, key: str, rel: str, **props) -> str:
        return self.graph.upsert_node(Node(t, key, self.project_id, PROV, props), file=rel)

    def _index_js(self, rel: str, src: str, file_id: str) -> None:
        info = parse_js(src, is_test_file(rel))
        base_dir = rel.rsplit("/", 1)[0] if "/" in rel else ""
        for spec in info["imports"]:
            if spec.startswith("."):
                target = self._resolve_js(base_dir, spec)
                dst = self._node(NodeType.FILE, target, target, name=target) if target else None
            else:
                pkg = "/".join(spec.split("/")[:2]) if spec.startswith("@") else spec.split("/")[0]
                dst = self.graph.upsert_node(Node(NodeType.LIBRARY, f"lib:{pkg}", self.project_id, PROV,
                                                  {"name": pkg}))
            if dst:
                self.graph.add_edge_ids(self.project_id, EdgeType.IMPORTS, file_id, dst, rel)
        for c in info["classes"]:
            cid = self._node(NodeType.CLASS, f"{rel}::{c['name']}", rel, name=c["name"], lines=c["lines"],
                             bases=c["bases"])
            self.graph.add_edge_ids(self.project_id, EdgeType.CONTAINS, file_id, cid, rel)
            for m in c["methods"]:
                mid = self._node(NodeType.FUNCTION, f"{rel}::{c['name']}.{m['name']}", rel, name=m["name"],
                                 calls=m["calls"], lines=m["lines"], doc="", args=[])
                self.graph.add_edge_ids(self.project_id, EdgeType.CONTAINS, cid, mid, rel)
        for f in info["functions"]:
            fid = self._node(NodeType.FUNCTION, f"{rel}::{f['name']}", rel, name=f["name"], calls=f["calls"],
                             lines=f["lines"], doc="", args=[])
            self.graph.add_edge_ids(self.project_id, EdgeType.CONTAINS, file_id, fid, rel)
        for t in info["tests"]:
            tid = self._node(NodeType.TEST, f"{rel}::{t['name']}", rel, name=t["name"], calls=t["calls"],
                             lines=t["lines"])
            self.graph.add_edge_ids(self.project_id, EdgeType.CONTAINS, file_id, tid, rel)

    def _resolve_js(self, base_dir: str, spec: str) -> str | None:
        import posixpath
        stem = posixpath.normpath(posixpath.join(base_dir, spec))
        for cand in [stem, *(stem + e for e in JS_EXTS), *(f"{stem}/index{e}" for e in JS_EXTS)]:
            if (self.ws / cand).is_file():
                return cand
        return None

    def _index_file(self, rel: str, src: str) -> None:
        file_id = self._node(NodeType.FILE, rel, rel, name=rel, lines=src.count("\n") + 1)
        if rel.endswith(JS_EXTS):
            return self._index_js(rel, src, file_id)
        try:
            tree = ast.parse(src)
        except SyntaxError as e:
            self.db.execute("UPDATE nodes SET props=json_set(props, '$.syntax_error', ?) WHERE id=?",
                            (str(e), file_id))
            return
        test_file = is_test_file(rel)
        for stmt in ast.walk(tree):
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                mods = [a.name for a in stmt.names] if isinstance(stmt, ast.Import) else [stmt.module or ""]
                for m in filter(None, mods):
                    local = m.replace(".", "/") + ".py"
                    if (self.ws / local).exists():
                        dst = self._node(NodeType.FILE, local, local, name=local)
                    else:
                        dst = self.graph.upsert_node(Node(NodeType.LIBRARY, f"lib:{m.split('.')[0]}",
                                                          self.project_id, PROV, {"name": m.split(".")[0]}))
                    self.graph.add_edge_ids(self.project_id, EdgeType.IMPORTS, file_id, dst, rel)

        def visit(body, parent_id: str, parent_type: NodeType, prefix: str, cls: ast.ClassDef | None):
            for n in body:
                if isinstance(n, ast.ClassDef):
                    cid = self._node(NodeType.CLASS, f"{rel}::{prefix}{n.name}", rel, name=n.name,
                                     lines=[n.lineno, n.end_lineno], bases=[_name(b) for b in n.bases])
                    self.graph.add_edge_ids(self.project_id, EdgeType.CONTAINS, parent_id if parent_type is NodeType.FILE else file_id, cid, rel)
                    visit(n.body, cid, NodeType.CLASS, f"{prefix}{n.name}.", n)
                elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    is_test = test_file and n.name.startswith("test")
                    calls = sorted({_name(c.func) for c in ast.walk(n) if isinstance(c, ast.Call)} - {""})
                    ntype = NodeType.TEST if is_test else NodeType.FUNCTION
                    fid = self._node(ntype, f"{rel}::{prefix}{n.name}", rel, name=n.name, calls=calls,
                                     lines=[n.lineno, n.end_lineno], doc=(ast.get_docstring(n) or "")[:200],
                                     args=[a.arg for a in n.args.args])
                    container = file_id if (is_test or parent_type is NodeType.FILE) else parent_id
                    self.graph.add_edge_ids(self.project_id, EdgeType.CONTAINS, container, fid, rel)

        visit(tree.body, file_id, NodeType.FILE, "", None)

    def _resolve_calls(self) -> None:
        g = self.graph
        g.delete_edges(self.project_id, [EdgeType.CALLS, EdgeType.TESTS, EdgeType.INHERITS])
        funcs = g.find(self.project_id, type=NodeType.FUNCTION)
        classes = g.find(self.project_id, type=NodeType.CLASS)
        by_name: dict[str, list[dict]] = {}
        for f in funcs:
            by_name.setdefault(f["props"]["name"], []).append(f)
        cls_by_name = {c["props"]["name"]: c for c in classes}
        for caller in funcs + g.find(self.project_id, type=NodeType.TEST):
            for call in caller["props"].get("calls", []):
                short = call.rsplit(".", 1)[-1]
                for target in by_name.get(short, []):
                    if target["id"] == caller["id"]:
                        continue
                    g.add_edge_ids(self.project_id, EdgeType.CALLS, caller["id"], target["id"], caller["file"], 0.8)
                    if caller["type"] == NodeType.TEST.value:
                        g.add_edge_ids(self.project_id, EdgeType.TESTS, caller["id"], target["id"], caller["file"], 0.8)
        for c in classes:
            for b in c["props"].get("bases", []):
                base = cls_by_name.get(b.rsplit(".", 1)[-1])
                if base and base["id"] != c["id"]:
                    g.add_edge_ids(self.project_id, EdgeType.INHERITS, c["id"], base["id"], c["file"])

    # -- queries --------------------------------------------------------------
    def symbol(self, name: str) -> list[dict]:
        return [n for n in self.graph.find(self.project_id, name=name)
                if n["type"] in (NodeType.FUNCTION.value, NodeType.CLASS.value, NodeType.TEST.value)]

    def impacted(self, name: str) -> dict:
        out: dict[str, list[str]] = {"functions": [], "tests": [], "other": []}
        for s in self.symbol(name):
            for n in self.graph.impacted(s["id"]):
                bucket = {"function": "functions", "test": "tests"}.get(n["type"], "other")
                out[bucket].append(n["key"])
        return {k: sorted(set(v)) for k, v in out.items()}

    def impacted_tests_for_files(self, paths: list[str]) -> list[str]:
        tests: set[str] = set()
        for rel in paths:
            for n in self.db.query("SELECT id, type, key FROM nodes WHERE project_id=? AND file=?",
                                   (self.project_id, rel)):
                if n["type"] == NodeType.TEST.value:
                    tests.add(n["key"])
                for m in self.graph.impacted(n["id"]):
                    if m["type"] == NodeType.TEST.value:
                        tests.add(m["key"])
        return sorted(tests)

    def unused_functions(self) -> list[str]:
        rows = self.db.query(
            "SELECT key FROM nodes n WHERE project_id=? AND type='function' AND NOT EXISTS "
            "(SELECT 1 FROM edges e WHERE e.dst=n.id AND e.type IN ('calls','tests','exposes'))",
            (self.project_id,))
        entry_points = {"main", "setUp", "tearDown", "setUpClass", "tearDownClass", "setUpModule", "tearDownModule",
                        "run", "handle", "constructor", "render"}
        out = []
        for r in rows:
            name = r["key"].rsplit("::", 1)[-1].split(".")[-1]
            if name.startswith("_") or name in entry_points or is_test_file(r["key"].split("::")[0]):
                continue  # private, framework-called, or test helpers
            out.append(r["key"])
        return out

    def search(self, text: str, max_chars: int = 8000) -> str:
        """Code retrieval for the Context Engine: rank symbols by term overlap, return source."""
        terms = {w.lower() for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", text)}
        scored = []
        for n in self.graph.find(self.project_id):
            if n["type"] not in ("function", "class", "test", "file"):
                continue
            hay = (n["key"] + " " + n["props"].get("doc", "")).lower()
            s = sum(1 for t in terms if t in hay)
            if s:
                scored.append((s, n))
        scored.sort(key=lambda x: -x[0])
        out, used, files_done = [], 0, set()
        for _, n in scored:
            rel = n["file"] or n["key"]
            if rel in files_done:
                continue
            p = self.ws / rel
            if not p.exists():
                continue
            src = p.read_text(encoding="utf-8", errors="replace")
            chunk = f"### {rel}\n```\n{src}\n```"
            if used + len(chunk) > max_chars:
                continue
            out.append(chunk); used += len(chunk); files_done.add(rel)
        return "\n\n".join(out)


def _name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""

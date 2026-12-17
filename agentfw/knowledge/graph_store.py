"""Graph persistence in SQL. Every edge is validated against the ontology
before it is written; NetworkX-style views can be rebuilt from these tables."""
from __future__ import annotations

import json

from ..contracts.common import new_id
from ..contracts.ontology import IMPACT_EDGES, Edge, EdgeType, Node, NodeType, validate_edge
from ..infra.db import Database


class GraphStore:
    def __init__(self, db: Database):
        self.db = db

    def upsert_node(self, node: Node, file: str | None = None) -> str:
        row = self.db.one("SELECT id FROM nodes WHERE project_id IS ? AND type=? AND key=?",
                          (node.project_id, node.type.value, node.key))
        props = json.dumps(node.props, default=str)
        if row:
            self.db.execute("UPDATE nodes SET props=?, file=? WHERE id=?", (props, file, row["id"]))
            return row["id"]
        self.db.execute("INSERT INTO nodes(id, project_id, type, key, props, file) VALUES (?,?,?,?,?,?)",
                        (node.id, node.project_id, node.type.value, node.key, props, file))
        return node.id

    def add_edge(self, edge: Edge, file: str | None = None) -> None:
        """`edge` was validated on construction; nodes are upserted first."""
        src = self.upsert_node(edge.src, file if edge.src.type.domain.value == "code" else None) \
            if not self._exists(edge.src) else self._id(edge.src)
        dst = self.upsert_node(edge.dst) if not self._exists(edge.dst) else self._id(edge.dst)
        self.db.execute("INSERT OR IGNORE INTO edges(id, project_id, type, src, dst, confidence, file) "
                        "VALUES (?,?,?,?,?,?,?)",
                        (edge.id, edge.src.project_id, edge.type.value, src, dst, edge.confidence, file))

    def add_edge_ids(self, project_id: str, etype: EdgeType, src_id: str, dst_id: str,
                     file: str | None = None, confidence: float = 1.0) -> None:
        s, d = self.node(src_id), self.node(dst_id)
        validate_edge(etype, NodeType(s["type"]), NodeType(d["type"]))
        self.db.execute("INSERT OR IGNORE INTO edges(id, project_id, type, src, dst, confidence, file) "
                        "VALUES (?,?,?,?,?,?,?)", (new_id("EDGE"), project_id, etype.value, src_id, dst_id,
                                                   confidence, file))

    def _exists(self, n: Node) -> bool:
        return self._id(n) is not None

    def _id(self, n: Node) -> str | None:
        return self.db.scalar("SELECT id FROM nodes WHERE project_id IS ? AND type=? AND key=?",
                              (n.project_id, n.type.value, n.key))

    def node(self, node_id: str):
        return self.db.one("SELECT * FROM nodes WHERE id=?", (node_id,))

    def find(self, project_id: str, key: str | None = None, type: NodeType | None = None,
             name: str | None = None) -> list[dict]:
        sql, p = "SELECT * FROM nodes WHERE project_id=?", [project_id]
        if key:
            sql += " AND key=?"; p.append(key)
        if type:
            sql += " AND type=?"; p.append(type.value)
        rows = [dict(r) for r in self.db.query(sql, p)]
        for r in rows:
            r["props"] = json.loads(r["props"] or "{}")
        if name:
            rows = [r for r in rows if r["props"].get("name") == name or r["key"] == name
                    or r["key"].endswith("::" + name) or r["key"].endswith("." + name)]
        return rows

    def delete_file(self, project_id: str, path: str) -> None:
        with self.db.tx():
            ids = [r["id"] for r in self.db.query("SELECT id FROM nodes WHERE project_id=? AND file=?",
                                                  (project_id, path))]
            for i in ids:
                self.db.execute("DELETE FROM edges WHERE src=? OR dst=?", (i, i))
            self.db.execute("DELETE FROM nodes WHERE project_id=? AND file=?", (project_id, path))
            self.db.execute("DELETE FROM edges WHERE project_id=? AND file=?", (project_id, path))

    def delete_edges(self, project_id: str, etypes: list[EdgeType]) -> None:
        q = ",".join("?" * len(etypes))
        self.db.execute(f"DELETE FROM edges WHERE project_id=? AND type IN ({q})",
                        [project_id, *[e.value for e in etypes]])

    def impacted(self, node_id: str, max_depth: int = 5) -> list[dict]:
        """Nodes that may break if `node_id` changes (reverse traversal over IMPACT_EDGES)."""
        types = [e.value for e in IMPACT_EDGES]
        q = ",".join("?" * len(types))
        seen: set[str] = set()
        frontier = {node_id}
        for _ in range(max_depth):
            nxt: set[str] = set()
            for n in frontier:
                for r in self.db.query(f"SELECT src FROM edges WHERE dst=? AND type IN ({q})", [n, *types]):
                    if r["src"] not in seen and r["src"] != node_id:
                        nxt.add(r["src"])
            if not nxt:
                break
            seen |= nxt
            frontier = nxt
        return [dict(self.node(i)) for i in seen]

    def stats(self, project_id: str) -> dict:
        return {
            "nodes": self.db.scalar("SELECT COUNT(*) FROM nodes WHERE project_id=?", (project_id,)),
            "edges": self.db.scalar("SELECT COUNT(*) FROM edges WHERE project_id=?", (project_id,)),
        }

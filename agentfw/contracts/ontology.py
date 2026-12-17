"""Knowledge Graph Ontology: node types, edge types and what they mean.

One graph, two domains sharing the same storage:
- KNOWLEDGE: general technical concepts (libraries, APIs, claims, errors).
- CODE: the actual source tree (files, functions, tests, tables).
Bridges between them (a Function USES a Library) are what let impact
analysis and retrieval cross from "what the code does" to "what we know".

Edges are typed and validated against ALLOWED_EDGES so the graph cannot
silently drift into an untyped "related_to" soup.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .common import Provenance, new_id, utcnow


class Domain(str, Enum):
    KNOWLEDGE = "knowledge"
    CODE = "code"


class NodeType(str, Enum):
    # knowledge domain
    CONCEPT = "concept"
    LIBRARY = "library"
    EXTERNAL_API = "external_api"
    MODEL = "model"
    TOOL = "tool"
    SKILL = "skill"
    SOURCE = "source"                  # URL / paper / doc page
    CLAIM = "claim"                    # an assertion extracted from a source
    ERROR_SIGNATURE = "error_signature"
    SOLUTION = "solution"
    # code domain
    REPOSITORY = "repository"
    FILE = "file"
    MODULE = "module"
    CLASS = "class"
    FUNCTION = "function"
    TEST = "test"
    ENDPOINT = "endpoint"
    DB_TABLE = "db_table"

    @property
    def domain(self) -> Domain:
        return Domain.CODE if self in _CODE_TYPES else Domain.KNOWLEDGE


_CODE_TYPES = {NodeType.REPOSITORY, NodeType.FILE, NodeType.MODULE, NodeType.CLASS,
               NodeType.FUNCTION, NodeType.TEST, NodeType.ENDPOINT, NodeType.DB_TABLE}


class EdgeType(str, Enum):
    # structure
    CONTAINS = "contains"              # repo->file, file->function, class->function
    IS_A = "is_a"                      # concept taxonomy
    # code dependencies (extracted deterministically by Tree-sitter/AST)
    IMPORTS = "imports"
    CALLS = "calls"
    INHERITS = "inherits"
    TESTS = "tests"
    READS = "reads"
    WRITES = "writes"
    EXPOSES = "exposes"                # function -> endpoint
    # bridges code <-> knowledge
    USES = "uses"                      # function/module -> library/external_api/model
    # knowledge semantics
    DEPENDS_ON = "depends_on"
    ALTERNATIVE_TO = "alternative_to"
    IMPLEMENTS = "implements"          # skill/library -> concept
    REQUIRES_TOOL = "requires_tool"
    # epistemics (research engine)
    ASSERTS = "asserts"                # source -> claim
    SUPPORTS = "supports"              # claim -> claim
    CONTRADICTS = "contradicts"
    ABOUT = "about"                    # claim -> any entity
    # debugging memory
    RAISED_BY = "raised_by"            # error_signature -> function/library
    SOLVED_BY = "solved_by"            # error_signature -> solution


N = NodeType
_CODE_UNITS = {N.MODULE, N.CLASS, N.FUNCTION}
_ANY = set(NodeType)

# (edge type) -> set of allowed (source type, target type)
ALLOWED_EDGES: dict[EdgeType, set[tuple[NodeType, NodeType]]] = {
    EdgeType.CONTAINS: {(N.REPOSITORY, N.FILE), (N.FILE, N.MODULE), (N.FILE, N.CLASS),
                        (N.FILE, N.FUNCTION), (N.FILE, N.TEST), (N.CLASS, N.FUNCTION),
                        (N.MODULE, N.CLASS), (N.MODULE, N.FUNCTION)},
    EdgeType.IS_A: {(N.CONCEPT, N.CONCEPT), (N.LIBRARY, N.CONCEPT), (N.TOOL, N.CONCEPT)},
    EdgeType.IMPORTS: {(a, b) for a in {N.FILE, N.MODULE} for b in {N.FILE, N.MODULE, N.LIBRARY}},
    EdgeType.CALLS: {(a, b) for a in _CODE_UNITS | {N.TEST} for b in _CODE_UNITS | {N.ENDPOINT, N.EXTERNAL_API}},
    EdgeType.INHERITS: {(N.CLASS, N.CLASS)},
    EdgeType.TESTS: {(N.TEST, b) for b in _CODE_UNITS | {N.ENDPOINT}},
    EdgeType.READS: {(a, N.DB_TABLE) for a in _CODE_UNITS},
    EdgeType.WRITES: {(a, N.DB_TABLE) for a in _CODE_UNITS},
    EdgeType.EXPOSES: {(N.FUNCTION, N.ENDPOINT)},
    EdgeType.USES: {(a, b) for a in _CODE_UNITS | {N.REPOSITORY, N.SKILL}
                    for b in {N.LIBRARY, N.EXTERNAL_API, N.MODEL, N.TOOL}},
    EdgeType.DEPENDS_ON: {(a, b) for a in {N.LIBRARY, N.TOOL, N.SKILL, N.CONCEPT}
                          for b in {N.LIBRARY, N.TOOL, N.CONCEPT, N.EXTERNAL_API}},
    EdgeType.ALTERNATIVE_TO: {(a, a) for a in {N.LIBRARY, N.EXTERNAL_API, N.MODEL, N.TOOL, N.SOLUTION}},
    EdgeType.IMPLEMENTS: {(a, N.CONCEPT) for a in {N.SKILL, N.LIBRARY, N.TOOL}},
    EdgeType.REQUIRES_TOOL: {(N.SKILL, N.TOOL)},
    EdgeType.ASSERTS: {(N.SOURCE, N.CLAIM)},
    EdgeType.SUPPORTS: {(N.CLAIM, N.CLAIM)},
    EdgeType.CONTRADICTS: {(N.CLAIM, N.CLAIM)},
    EdgeType.ABOUT: {(N.CLAIM, b) for b in _ANY - {N.CLAIM, N.SOURCE}},
    EdgeType.RAISED_BY: {(N.ERROR_SIGNATURE, b) for b in _CODE_UNITS | {N.LIBRARY, N.TOOL, N.EXTERNAL_API}},
    EdgeType.SOLVED_BY: {(N.ERROR_SIGNATURE, N.SOLUTION)},
}

# Edges along which a change propagates, used by impact analysis.
# Read as: if target changes, source may break.
IMPACT_EDGES = {EdgeType.CALLS, EdgeType.IMPORTS, EdgeType.INHERITS, EdgeType.TESTS,
                EdgeType.READS, EdgeType.EXPOSES, EdgeType.USES}


class OntologyError(ValueError):
    pass


@dataclass(frozen=True)
class Node:
    type: NodeType
    key: str                           # natural key: "pkg.mod:process_payment", "lib:fastapi"
    project_id: str | None             # None for global knowledge nodes
    provenance: Provenance
    props: dict = field(default_factory=dict)  # signature, line range, version, ...
    id: str = field(default_factory=lambda: new_id("NODE"))

    def __post_init__(self) -> None:
        if self.type.domain is Domain.CODE and not self.project_id:
            raise OntologyError("code nodes belong to a project")


@dataclass(frozen=True)
class Edge:
    type: EdgeType
    src: Node
    dst: Node
    provenance: Provenance
    confidence: float = 1.0            # 1.0 for AST-extracted, lower for inferred
    id: str = field(default_factory=lambda: new_id("EDGE"))
    created_at: object = field(default_factory=utcnow)

    def __post_init__(self) -> None:
        validate_edge(self.type, self.src.type, self.dst.type)
        if self.src.type.domain is Domain.CODE and self.dst.type.domain is Domain.CODE \
                and self.src.project_id != self.dst.project_id:
            raise OntologyError("code edges cannot cross projects")


def validate_edge(edge: EdgeType, src: NodeType, dst: NodeType) -> None:
    if (src, dst) not in ALLOWED_EDGES[edge]:
        raise OntologyError(f"{src.value} -[{edge.value}]-> {dst.value} is not allowed")


def impacted_by(changed_key: str, edges: list[Edge], max_depth: int = 5) -> set[str]:
    """Reverse-traverse IMPACT_EDGES: which nodes (by key) may break if `changed_key` changes.

    Reference implementation; production uses the NetworkX index rebuilt from SQL.
    """
    reverse: dict[str, set[str]] = {}
    for e in edges:
        if e.type in IMPACT_EDGES:
            reverse.setdefault(e.dst.key, set()).add(e.src.key)
    seen: set[str] = set()
    frontier = {changed_key}
    for _ in range(max_depth):
        frontier = {s for k in frontier for s in reverse.get(k, ())} - seen - {changed_key}
        if not frontier:
            break
        seen |= frontier
    return seen

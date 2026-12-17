"""The single authoritative store. Search indexes (FTS) and graph views are
derived from these tables and can be rebuilt from them."""
from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

MIGRATIONS: list[str] = [
    # v1
    """
    CREATE TABLE projects(id TEXT PRIMARY KEY, name TEXT, workspace TEXT NOT NULL, created_at TEXT);
    CREATE TABLE runs(id TEXT PRIMARY KEY, project_id TEXT REFERENCES projects(id), objective TEXT,
        status TEXT, config TEXT, created_at TEXT, finished_at TEXT);
    CREATE TABLE requirements(id TEXT PRIMARY KEY, run_id TEXT REFERENCES runs(id), body TEXT, created_at TEXT);
    CREATE TABLE tasks(id TEXT PRIMARY KEY, project_id TEXT, run_id TEXT REFERENCES runs(id), parent_id TEXT,
        state TEXT NOT NULL, priority INT, body TEXT NOT NULL, updated_at TEXT);
    CREATE INDEX ix_tasks_run_state ON tasks(run_id, state);
    CREATE TABLE task_transitions(id TEXT PRIMARY KEY, task_id TEXT REFERENCES tasks(id), from_state TEXT,
        to_state TEXT, reason TEXT, actor TEXT, at TEXT);
    CREATE INDEX ix_tt_task ON task_transitions(task_id, at);
    CREATE TABLE events(id TEXT PRIMARY KEY, run_id TEXT, task_id TEXT, agent TEXT, action TEXT, status TEXT,
        model TEXT, duration_ms INT, model_calls INT, input_tokens INT, output_tokens INT,
        refs TEXT, detail TEXT, at TEXT);
    CREATE INDEX ix_events_run ON events(run_id, at);
    CREATE TABLE memories(id TEXT PRIMARY KEY, project_id TEXT, kind TEXT, scope TEXT, content TEXT,
        summary TEXT, trust TEXT, source_type TEXT, source_ref TEXT, confidence REAL, tags TEXT,
        entity_ids TEXT, version INT, supersedes TEXT, superseded_by TEXT, deleted_reason TEXT,
        content_hash TEXT, created_at TEXT);
    CREATE INDEX ix_mem_hash ON memories(content_hash);
    CREATE INDEX ix_mem_project ON memories(project_id, kind);
    CREATE VIRTUAL TABLE memories_fts USING fts5(memory_id UNINDEXED, content, tags);
    CREATE TABLE nodes(id TEXT PRIMARY KEY, project_id TEXT, type TEXT, key TEXT, props TEXT, file TEXT,
        UNIQUE(project_id, type, key));
    CREATE TABLE edges(id TEXT PRIMARY KEY, project_id TEXT, type TEXT, src TEXT, dst TEXT, confidence REAL,
        file TEXT, UNIQUE(type, src, dst));
    CREATE INDEX ix_edges_dst ON edges(dst, type);
    CREATE TABLE file_index(project_id TEXT, path TEXT, sha TEXT, indexed_at TEXT, PRIMARY KEY(project_id, path));
    CREATE TABLE tool_registry(ref TEXT PRIMARY KEY, name TEXT, version TEXT, status TEXT, spec TEXT,
        created_by TEXT, registered_at TEXT);
    CREATE TABLE tool_calls(id TEXT PRIMARY KEY, run_id TEXT, task_id TEXT, tool TEXT, args TEXT,
        idempotency_key TEXT, requested_by TEXT, decision TEXT, ok INT, error_type TEXT, output TEXT,
        duration_ms INT, at TEXT);
    CREATE UNIQUE INDEX ix_toolcalls_idem ON tool_calls(idempotency_key)
        WHERE idempotency_key IS NOT NULL AND ok = 1;
    CREATE TABLE approvals(id TEXT PRIMARY KEY, run_id TEXT, task_id TEXT, tool TEXT, permissions TEXT,
        args TEXT, args_hash TEXT, status TEXT, created_at TEXT, decided_at TEXT);
    CREATE TABLE model_cache(key TEXT PRIMARY KEY, model_id TEXT, response TEXT, created_at TEXT, hits INT DEFAULT 0);
    CREATE TABLE api_usage(id INTEGER PRIMARY KEY AUTOINCREMENT, provider TEXT, model_id TEXT, component TEXT,
        task_id TEXT, run_id TEXT, cache_key TEXT, cached INT, input_tokens INT, output_tokens INT,
        latency_ms INT, ok INT, error TEXT, at TEXT);
    CREATE TABLE skills(id TEXT PRIMARY KEY, name TEXT, version INT, trigger TEXT, body TEXT,
        uses INT DEFAULT 0, successes INT DEFAULT 0, created_at TEXT);
    CREATE VIRTUAL TABLE skills_fts USING fts5(skill_id UNINDEXED, name, trigger);
    CREATE TABLE ideas(id TEXT PRIMARY KEY, project_id TEXT, origin TEXT, title TEXT, body TEXT,
        category TEXT, status TEXT, evidence TEXT, created_at TEXT, UNIQUE(project_id, title));
    CREATE TABLE research_topics(id TEXT PRIMARY KEY, project_id TEXT, question TEXT, motivation TEXT,
        priority INT, status TEXT, existing_knowledge TEXT, sources TEXT, findings TEXT,
        contradictions TEXT, verification TEXT, created_at TEXT, updated_at TEXT);
    CREATE TABLE documents(id TEXT PRIMARY KEY, url TEXT UNIQUE, sha TEXT, etag TEXT, fetched_at TEXT,
        refresh_after TEXT, text TEXT);
    CREATE TABLE checkpoints(id TEXT PRIMARY KEY, run_id TEXT, task_id TEXT, kind TEXT, ref TEXT, at TEXT);
    CREATE TABLE environment(project_id TEXT PRIMARY KEY, snapshot TEXT, at TEXT);
    CREATE TABLE evaluation_runs(id TEXT PRIMARY KEY, name TEXT, config TEXT, metrics TEXT, at TEXT);
    """,
    # v2: vector index, model traces (learning level 3)
    """
    CREATE TABLE memory_vectors(memory_id TEXT PRIMARY KEY, project_id TEXT, model TEXT, dim INT, vec BLOB);
    CREATE INDEX ix_vec_project ON memory_vectors(project_id, model);
    CREATE TABLE model_traces(id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, task_id TEXT, component TEXT,
        model_id TEXT, request TEXT, response TEXT, finish_reason TEXT, at TEXT);
    CREATE INDEX ix_traces_task ON model_traces(task_id, at);
    """,
    """
    CREATE TABLE coordination(run_id TEXT PRIMARY KEY REFERENCES runs(id),
        research TEXT, plan TEXT, supervisor TEXT, guidance TEXT);
    """,
    # Dashboard labels are independent of workspace paths and configured names.
    "ALTER TABLE projects ADD COLUMN display_name TEXT;",
]


class Database:
    """Thread-safe SQLite wrapper. One connection, serialised by a lock."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._depth = 0
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA busy_timeout=5000")
        self.migrate()

    def migrate(self) -> int:
        with self._lock:
            self._conn.execute("CREATE TABLE IF NOT EXISTS schema_version(version INT NOT NULL)")
            row = self._conn.execute("SELECT MAX(version) FROM schema_version").fetchone()
            current = row[0] or 0
            for i, sql in enumerate(MIGRATIONS[current:], start=current + 1):
                self._conn.execute("BEGIN")
                try:
                    for stmt in _split_sql(sql):
                        self._conn.execute(stmt)
                    self._conn.execute("INSERT INTO schema_version VALUES (?)", (i,))
                    self._conn.execute("COMMIT")
                except Exception:
                    self._conn.execute("ROLLBACK")
                    raise
            return len(MIGRATIONS)

    @contextmanager
    def tx(self) -> Iterator["Database"]:
        """Atomic block; nests safely (inner blocks join the outer transaction)."""
        with self._lock:
            outer = self._depth == 0
            if outer:
                self._conn.execute("BEGIN IMMEDIATE")
            self._depth += 1
            try:
                yield self
                self._depth -= 1
                if outer:
                    self._conn.execute("COMMIT")
            except BaseException:
                self._depth -= 1
                if outer:
                    self._conn.execute("ROLLBACK")
                raise

    def execute(self, sql: str, params: tuple | list = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, params)

    def query(self, sql: str, params: tuple | list = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def one(self, sql: str, params: tuple | list = ()) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute(sql, params).fetchone()

    def scalar(self, sql: str, params: tuple | list = ()) -> Any:
        r = self.one(sql, params)
        return r[0] if r else None

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _split_sql(script: str) -> list[str]:
    return [s.strip() for s in script.split(";") if s.strip()]

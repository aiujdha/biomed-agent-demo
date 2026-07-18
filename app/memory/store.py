"""SQLite-backed storage for the three memory layers.

Uses the stdlib sqlite3 module to avoid pulling in SQLAlchemy for what is a
small, single-file store. Each layer has its own table; the schema is created
on first use.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Any


_SCHEMA = """
CREATE TABLE IF NOT EXISTS working_memory (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    turn INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_working_session ON working_memory(session_id, id);

CREATE TABLE IF NOT EXISTS episodic_memory (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    summary TEXT NOT NULL,
    importance REAL NOT NULL DEFAULT 0.5,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_episodic_session ON episodic_memory(session_id, id);

CREATE TABLE IF NOT EXISTS semantic_memory (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    fact_type TEXT NOT NULL,
    subject TEXT NOT NULL,
    predicate TEXT NOT NULL,
    object TEXT NOT NULL,
    statement TEXT NOT NULL,
    embedding BLOB,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_semantic_session ON semantic_memory(session_id, id);
"""


class MemoryStore:
    """Thread-safe handle around a SQLite file holding the three memory tables."""

    def __init__(self, db_path: str | Path = ".local/memory.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        # check_same_thread=False because FastAPI serves requests across threads;
        # we serialize access with the lock.
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ---- working memory ----
    def add_working(
        self, session_id: str, turn: int, role: str, content: str
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO working_memory(session_id, turn, role, content) "
                "VALUES (?, ?, ?, ?)",
                (session_id, turn, role, content),
            )
            self._conn.commit()

    def trim_working(self, session_id: str, limit: int) -> None:
        """Keep only the most recent `limit` rows for this session (FIFO)."""
        with self._lock:
            self._conn.execute(
                "DELETE FROM working_memory WHERE session_id = ? AND id NOT IN ("
                "SELECT id FROM working_memory WHERE session_id = ? "
                "ORDER BY id DESC LIMIT ?)",
                (session_id, session_id, limit),
            )
            self._conn.commit()

    def recent_working(
        self, session_id: str, limit: int
    ) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT session_id, turn, role, content FROM working_memory "
                "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        return [dict(r) for r in reversed(rows)]

    # ---- episodic memory ----
    def add_episodic(
        self,
        session_id: str,
        event_type: str,
        summary: str,
        importance: float = 0.5,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO episodic_memory(session_id, event_type, summary, importance) "
                "VALUES (?, ?, ?, ?)",
                (session_id, event_type, summary, importance),
            )
            self._conn.commit()

    def episodic_for_session(
        self, session_id: str, limit: int
    ) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT session_id, event_type, summary, importance, created_at "
                "FROM episodic_memory WHERE session_id = ? "
                "ORDER BY id DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    # ---- semantic memory ----
    def add_semantic(
        self,
        session_id: str,
        fact_type: str,
        subject: str,
        predicate: str,
        object_: str,
        statement: str,
        embedding: list[float] | None,
    ) -> None:
        import struct

        blob = None
        if embedding is not None:
            blob = struct.pack(f"{len(embedding)}f", *embedding)
        with self._lock:
            self._conn.execute(
                "INSERT INTO semantic_memory(session_id, fact_type, subject, "
                "predicate, object, statement, embedding) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (session_id, fact_type, subject, predicate, object_, statement, blob),
            )
            self._conn.commit()

    def semantic_for_session(
        self, session_id: str, limit: int
    ) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT session_id, fact_type, subject, predicate, object, statement, embedding "
                "FROM semantic_memory WHERE session_id = ? "
                "ORDER BY id DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def decode_embedding(blob: Any, dimension: int) -> list[float]:
        import struct

        if blob is None:
            return [0.0] * dimension
        return list(struct.unpack(f"{dimension}f", blob))

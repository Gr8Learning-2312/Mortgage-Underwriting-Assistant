"""A small registry of submitted cases (SQLite).

LangGraph's checkpointer stores each run's full state by thread id; this table lists the runs so
the UI can show a review queue and a case history. It stores the case id and status only - never
the applicant's name or any other PII.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    thread_id      TEXT PRIMARY KEY,
    case_id        TEXT NOT NULL,
    created_at     TEXT NOT NULL,
    status         TEXT NOT NULL,          -- RUNNING, PAUSED, COMPLETE, ERROR
    ai_decision    TEXT,
    final_decision TEXT,
    risk_score     INTEGER
)
"""


@dataclass
class CaseRecord:
    thread_id: str
    case_id: str
    created_at: str
    status: str
    ai_decision: Optional[str]
    final_decision: Optional[str]
    risk_score: Optional[int]


class CaseStore:
    """Read/write the `cases` table in its own SQLite file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.execute(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def add(self, thread_id: str, case_id: str) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT OR REPLACE INTO cases (thread_id, case_id, created_at, status) VALUES (?, ?, ?, ?)",
                (thread_id, case_id, datetime.now(timezone.utc).isoformat(timespec="seconds"), "RUNNING"),
            )

    def update(self, thread_id: str, status: str, ai_decision: Optional[str] = None,
               final_decision: Optional[str] = None, risk_score: Optional[int] = None) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "UPDATE cases SET status = ?, ai_decision = COALESCE(?, ai_decision), "
                "final_decision = COALESCE(?, final_decision), risk_score = COALESCE(?, risk_score) "
                "WHERE thread_id = ?",
                (status, ai_decision, final_decision, risk_score, thread_id),
            )

    def list(self, status: Optional[str] = None) -> List[CaseRecord]:
        query = "SELECT thread_id, case_id, created_at, status, ai_decision, final_decision, risk_score FROM cases"
        params: tuple = ()
        if status:
            query += " WHERE status = ?"
            params = (status,)
        with closing(self._connect()) as conn:
            rows = conn.execute(query + " ORDER BY created_at DESC", params).fetchall()
        return [CaseRecord(*row) for row in rows]

    def get(self, thread_id: str) -> Optional[CaseRecord]:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT thread_id, case_id, created_at, status, ai_decision, final_decision, risk_score "
                "FROM cases WHERE thread_id = ?", (thread_id,)).fetchone()
        return CaseRecord(*row) if row else None

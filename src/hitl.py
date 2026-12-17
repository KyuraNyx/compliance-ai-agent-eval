"""SQLite-backed Human-in-the-Loop (HITL) review queue and immutable audit log."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


class HITLStore:
    """Persists escalated compliance queries and human reviewer resolutions."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS hitl_reviews (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    query TEXT NOT NULL,
                    proposed_answer TEXT NOT NULL,
                    tool_used TEXT NOT NULL,
                    escalation_reason TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    citations_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    reviewer_notes TEXT NOT NULL DEFAULT '',
                    final_answer TEXT NOT NULL DEFAULT '',
                    reviewed_at TEXT NOT NULL DEFAULT ''
                )
                """
            )
            conn.commit()

    def create_ticket(
        self,
        query: str,
        proposed_answer: str,
        tool_used: str,
        escalation_reason: str,
        confidence: float,
        citations: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        review_id = f"rev-{uuid.uuid4().hex[:10]}"
        created_at = datetime.now(timezone.utc).isoformat()
        citations_json = json.dumps(citations or [])
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO hitl_reviews (
                    id, created_at, query, proposed_answer, tool_used,
                    escalation_reason, confidence, citations_json, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    review_id,
                    created_at,
                    query,
                    proposed_answer,
                    tool_used,
                    escalation_reason,
                    float(confidence),
                    citations_json,
                    "pending_human_review",
                ),
            )
            conn.commit()
        return review_id

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        item = dict(row)
        item["citations"] = json.loads(item.pop("citations_json", "[]"))
        return item

    def list_reviews(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM hitl_reviews WHERE status = ? ORDER BY created_at DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM hitl_reviews ORDER BY created_at DESC"
                ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_review(self, review_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM hitl_reviews WHERE id = ?",
                (review_id,),
            ).fetchone()
        return self._row_to_dict(row) if row else None

    def resolve_review(
        self,
        review_id: str,
        decision: str,
        reviewer_notes: str = "",
        edited_answer: Optional[str] = None,
    ) -> Dict[str, Any]:
        existing = self.get_review(review_id)
        if not existing:
            raise KeyError(f"Review ticket '{review_id}' not found.")

        decision_norm = decision.strip().lower()
        if decision_norm not in {"approved", "rejected", "edited"}:
            raise ValueError("decision must be 'approved', 'rejected', or 'edited'.")

        if decision_norm == "edited":
            if not edited_answer or not edited_answer.strip():
                raise ValueError("edited_answer is required when decision is 'edited'.")
            final_answer = edited_answer.strip()
        elif decision_norm == "approved":
            final_answer = existing["proposed_answer"]
        else:
            final_answer = f"Request rejected by Compliance reviewer. {reviewer_notes}".strip()

        reviewed_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE hitl_reviews
                SET status = ?, reviewer_notes = ?, final_answer = ?, reviewed_at = ?
                WHERE id = ?
                """,
                (decision_norm, reviewer_notes.strip(), final_answer, reviewed_at, review_id),
            )
            conn.commit()
        updated = self.get_review(review_id)
        assert updated is not None
        return updated

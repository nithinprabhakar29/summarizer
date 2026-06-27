import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

DB_PATH = Path(__file__).resolve().parent.parent.parent / "jobs.db"


def _get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                url TEXT NOT NULL,
                embedding_model TEXT NOT NULL,
                llm_model TEXT NOT NULL,
                state TEXT NOT NULL,
                progress INTEGER NOT NULL DEFAULT 0,
                error TEXT,
                created_at TEXT NOT NULL
            )
            """
        )


def create_job(job_id: str, url: str, embedding_model: str, llm_model: str) -> None:
    with _get_connection() as conn:
        conn.execute(
            """
            INSERT INTO jobs (job_id, url, embedding_model, llm_model, state, progress, created_at)
            VALUES (?, ?, ?, ?, 'queued', 0, ?)
            """,
            (job_id, url, embedding_model, llm_model, datetime.now(timezone.utc).isoformat()),
        )


def update_job(
    job_id: str,
    state: Optional[str] = None,
    progress: Optional[int] = None,
    error: Optional[str] = None,
) -> None:
    fields, values = [], []
    if state is not None:
        fields.append("state = ?")
        values.append(state)
    if progress is not None:
        fields.append("progress = ?")
        values.append(progress)
    if error is not None:
        fields.append("error = ?")
        values.append(error)
    if not fields:
        return

    values.append(job_id)
    with _get_connection() as conn:
        conn.execute(f"UPDATE jobs SET {', '.join(fields)} WHERE job_id = ?", values)


def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    with _get_connection() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
    return dict(row) if row else None

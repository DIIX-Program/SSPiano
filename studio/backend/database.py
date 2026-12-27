"""SQLite persistence layer for SSPiano Studio metadata, drafts, jobs, and uploads."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


class StudioDatabase:
    """Thread-safe SQLite wrapper for Studio reviewer drafts, queue, jobs, and uploads."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS review_drafts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    split TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    notes TEXT NOT NULL DEFAULT '',
                    boxes_json TEXT NOT NULL DEFAULT '[]',
                    version INTEGER NOT NULL DEFAULT 1,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_review_filename ON review_drafts(filename);

                CREATE TABLE IF NOT EXISTS review_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL UNIQUE,
                    split TEXT NOT NULL,
                    category TEXT NOT NULL,
                    priority TEXT NOT NULL DEFAULT 'MEDIUM',
                    reason TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS inference_jobs (
                    job_id TEXT PRIMARY KEY,
                    profile_id TEXT NOT NULL,
                    image_source TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    split TEXT NOT NULL,
                    status TEXT NOT NULL,
                    runtime_ms REAL,
                    predictions_json TEXT NOT NULL DEFAULT '[]',
                    config_json TEXT NOT NULL DEFAULT '{}',
                    error TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS uploads (
                    filename TEXT PRIMARY KEY,
                    original_name TEXT NOT NULL,
                    split TEXT NOT NULL DEFAULT 'UNASSIGNED',
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    file_path TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def seed_review_queue_if_empty(self, items: List[Dict[str, str]]) -> None:
        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM review_queue").fetchone()[0]
            if count > 0:
                return
            now = utc_now_iso()
            for it in items:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO review_queue
                    (filename, split, category, priority, reason, status, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        it["filename"],
                        it["split"],
                        it["category"],
                        it.get("priority", "MEDIUM"),
                        it["reason"],
                        it.get("status", "OPEN"),
                        now,
                    ),
                )

    def get_latest_review(self, filename: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM review_drafts WHERE filename = ? ORDER BY version DESC LIMIT 1",
                (filename,),
            ).fetchone()
            if row is None:
                return None
            return {
                "filename": row["filename"],
                "split": row["split"],
                "status": row["status"],
                "notes": row["notes"],
                "boxes": json.loads(row["boxes_json"]),
                "version": row["version"],
                "updated_at": row["updated_at"],
            }

    def get_all_latest_reviews(self) -> Dict[str, Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT r.* FROM review_drafts r
                INNER JOIN (
                    SELECT filename, MAX(version) AS max_v FROM review_drafts GROUP BY filename
                ) m ON r.filename = m.filename AND r.version = m.max_v
                """
            ).fetchall()
            return {
                row["filename"]: {
                    "filename": row["filename"],
                    "split": row["split"],
                    "status": row["status"],
                    "notes": row["notes"],
                    "boxes": json.loads(row["boxes_json"]),
                    "version": row["version"],
                    "updated_at": row["updated_at"],
                }
                for row in rows
            }

    def save_review_draft(
        self,
        filename: str,
        split: str,
        status: str,
        notes: str,
        boxes: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        now = utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT COALESCE(MAX(version), 0) FROM review_drafts WHERE filename = ?",
                (filename,),
            ).fetchone()[0]
            next_v = int(cur) + 1
            conn.execute(
                """
                INSERT INTO review_drafts (filename, split, status, notes, boxes_json, version, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (filename, split, status, notes, json.dumps(boxes), next_v, now),
            )
            if status in ("APPROVED", "REJECTED", "FLAGGED"):
                q_status = "RESOLVED" if status == "APPROVED" else "OPEN"
                conn.execute(
                    "UPDATE review_queue SET status = ?, updated_at = ? WHERE filename = ?",
                    (q_status, now, filename),
                )
        return {
            "filename": filename,
            "split": split,
            "status": status,
            "notes": notes,
            "boxes": boxes,
            "version": next_v,
            "updated_at": now,
        }

    def list_review_queue(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM review_queue ORDER BY CASE priority WHEN 'HIGH' THEN 0 WHEN 'MEDIUM' THEN 1 ELSE 2 END, id ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def update_queue_status(self, filename: str, status: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE review_queue SET status = ?, updated_at = ? WHERE filename = ?",
                (status, utc_now_iso(), filename),
            )
            return cur.rowcount > 0

    def create_job(
        self,
        job_id: str,
        profile_id: str,
        image_source: str,
        filename: str,
        split: str,
        config: Dict[str, Any],
    ) -> Dict[str, Any]:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO inference_jobs
                (job_id, profile_id, image_source, filename, split, status, config_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, 'queued', ?, ?, ?)
                """,
                (job_id, profile_id, image_source, filename, split, json.dumps(config), now, now),
            )
        return self.get_job(job_id)  # type: ignore[return-value]

    def update_job(
        self,
        job_id: str,
        status: str,
        runtime_ms: Optional[float] = None,
        predictions: Optional[List[Dict[str, Any]]] = None,
        error: str = "",
    ) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            if predictions is not None:
                conn.execute(
                    """
                    UPDATE inference_jobs
                    SET status = ?, runtime_ms = ?, predictions_json = ?, error = ?, updated_at = ?
                    WHERE job_id = ?
                    """,
                    (status, runtime_ms, json.dumps(predictions), error, now, job_id),
                )
            else:
                conn.execute(
                    "UPDATE inference_jobs SET status = ?, error = ?, updated_at = ? WHERE job_id = ?",
                    (status, error, now, job_id),
                )

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM inference_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                return None
            return {
                "job_id": row["job_id"],
                "profile_id": row["profile_id"],
                "image_source": row["image_source"],
                "filename": row["filename"],
                "split": row["split"],
                "status": row["status"],
                "runtime_ms": row["runtime_ms"],
                "predictions": json.loads(row["predictions_json"]),
                "config": json.loads(row["config_json"]),
                "error": row["error"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }

    def list_jobs(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM inference_jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [
                {
                    "job_id": r["job_id"],
                    "profile_id": r["profile_id"],
                    "image_source": r["image_source"],
                    "filename": r["filename"],
                    "split": r["split"],
                    "status": r["status"],
                    "runtime_ms": r["runtime_ms"],
                    "predictions": json.loads(r["predictions_json"]),
                    "config": json.loads(r["config_json"]),
                    "error": r["error"],
                    "created_at": r["created_at"],
                    "updated_at": r["updated_at"],
                }
                for r in rows
            ]

    def register_upload(
        self,
        filename: str,
        original_name: str,
        width: int,
        height: int,
        file_path: str,
    ) -> Dict[str, Any]:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO uploads
                (filename, original_name, split, width, height, file_path, created_at)
                VALUES (?, ?, 'UNASSIGNED', ?, ?, ?, ?)
                """,
                (filename, original_name, width, height, file_path, now),
            )
        return {
            "filename": filename,
            "original_name": original_name,
            "split": "UNASSIGNED",
            "width": width,
            "height": height,
            "created_at": now,
        }

    def get_upload(self, filename: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM uploads WHERE filename = ?", (filename,)).fetchone()
            return dict(row) if row else None

    def list_uploads(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM uploads ORDER BY created_at DESC").fetchall()
            return [dict(r) for r in rows]

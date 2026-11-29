"""SQLite persistence for transcripts and their AI summaries.

One small database per install, next to the app instead of inside `models/`,
so deleting cached Whisper weights never deletes the user's history.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS transcripts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    source TEXT,
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    segments TEXT NOT NULL,
    language TEXT,
    language_probability REAL,
    duration REAL,
    model TEXT,
    device TEXT,
    compute_type TEXT,
    summary TEXT,
    summary_at TEXT,
    summary_model TEXT
);

CREATE VIRTUAL TABLE IF NOT EXISTS transcripts_fts USING fts5(
    title,
    text,
    content='transcripts',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS transcripts_ai AFTER INSERT ON transcripts BEGIN
    INSERT INTO transcripts_fts(rowid, title, text) VALUES (new.id, new.title, new.text);
END;

CREATE TRIGGER IF NOT EXISTS transcripts_ad AFTER DELETE ON transcripts BEGIN
    INSERT INTO transcripts_fts(transcripts_fts, rowid, title, text)
    VALUES ('delete', old.id, old.title, old.text);
END;

CREATE TRIGGER IF NOT EXISTS transcripts_au AFTER UPDATE OF title, text ON transcripts BEGIN
    INSERT INTO transcripts_fts(transcripts_fts, rowid, title, text)
    VALUES ('delete', old.id, old.title, old.text);
    INSERT INTO transcripts_fts(rowid, title, text) VALUES (new.id, new.title, new.text);
END;
"""


def make_title(text: str, limit: int = 72) -> str:
    """A short, single-line label derived from the transcript itself."""
    flat = re.sub(r"\s+", " ", text).strip()
    if not flat:
        return "untitled"
    if len(flat) <= limit:
        return flat
    cut = flat[:limit].rsplit(" ", 1)[0].rstrip(" ,.;:-")
    return f"{cut or flat[:limit]}…"


def _fts_query(query: str) -> Optional[str]:
    """Turn free text into an AND of prefix terms, ignoring FTS operators.

    Quoting each word keeps users from tripping over FTS5 syntax (`AND`, `-`,
    `*`, quotes), while the trailing `*` keeps search useful while typing.
    """
    words = re.findall(r"\w+", query, flags=re.UNICODE)
    if not words:
        return None
    return " ".join(f'"{word}"*' for word in words)


class Store:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA foreign_keys=ON")
        with self._lock:
            self._db.executescript(SCHEMA)
            self._db.commit()

    # ---------- writes ----------

    def add(
        self,
        *,
        text: str,
        segments: list[dict[str, Any]],
        source: Optional[str] = None,
        language: Optional[str] = None,
        language_probability: Optional[float] = None,
        duration: Optional[float] = None,
        model: Optional[str] = None,
        device: Optional[str] = None,
        compute_type: Optional[str] = None,
    ) -> Optional[int]:
        """Store a finished transcription. Returns the new id, or None if empty."""
        if not text.strip():
            return None
        created = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock:
            cur = self._db.execute(
                """
                INSERT INTO transcripts
                    (created_at, source, title, text, segments, language,
                     language_probability, duration, model, device, compute_type)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created,
                    (source or "")[:200],
                    make_title(text),
                    text,
                    json.dumps(segments, ensure_ascii=False),
                    language,
                    language_probability,
                    duration,
                    model,
                    device,
                    compute_type,
                ),
            )
            self._db.commit()
            return int(cur.lastrowid)

    def set_summary(self, transcript_id: int, summary: dict[str, Any], model: str) -> bool:
        with self._lock:
            cur = self._db.execute(
                "UPDATE transcripts SET summary = ?, summary_at = ?, summary_model = ? WHERE id = ?",
                (
                    json.dumps(summary, ensure_ascii=False),
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    model,
                    transcript_id,
                ),
            )
            self._db.commit()
            return cur.rowcount > 0

    def delete(self, transcript_id: int) -> bool:
        with self._lock:
            cur = self._db.execute("DELETE FROM transcripts WHERE id = ?", (transcript_id,))
            self._db.commit()
            return cur.rowcount > 0

    # ---------- reads ----------

    def get(self, transcript_id: int) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM transcripts WHERE id = ?", (transcript_id,)
            ).fetchone()
        return _to_dict(row) if row else None

    def list(self, query: str = "", limit: int = 20, offset: int = 0) -> tuple[list[dict[str, Any]], int]:
        fts = _fts_query(query)
        with self._lock:
            if fts:
                total = int(
                    self._db.execute(
                        "SELECT count(*) FROM transcripts_fts WHERE transcripts_fts MATCH ?",
                        (fts,),
                    ).fetchone()[0]
                )
                rows = self._db.execute(
                    """
                    SELECT t.* FROM transcripts_fts f
                    JOIN transcripts t ON t.id = f.rowid
                    WHERE transcripts_fts MATCH ?
                    ORDER BY rank
                    LIMIT ? OFFSET ?
                    """,
                    (fts, limit, offset),
                ).fetchall()
            else:
                total = int(self._db.execute("SELECT count(*) FROM transcripts").fetchone()[0])
                rows = self._db.execute(
                    "SELECT * FROM transcripts ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
        return [_to_dict(row, full=False) for row in rows], total


def _to_dict(row: sqlite3.Row, full: bool = True) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": row["id"],
        "created_at": row["created_at"],
        "title": row["title"],
        "language": row["language"],
        "language_probability": row["language_probability"],
        "duration": row["duration"],
        "model": row["model"],
        "device": row["device"],
        "compute_type": row["compute_type"],
        "source": row["source"],
        "has_summary": row["summary"] is not None,
    }
    if full:
        data["text"] = row["text"]
        data["segments"] = _loads(row["segments"], [])
        data["summary"] = _loads(row["summary"], None)
        data["summary_model"] = row["summary_model"]
        data["summary_at"] = row["summary_at"]
    return data


def _loads(raw: Optional[str], fallback):
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return fallback

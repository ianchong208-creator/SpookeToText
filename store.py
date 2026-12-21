"""SQLite persistence for transcripts and their AI summaries.

One small database per install, next to the app instead of inside `models/`,
so deleting cached Whisper weights never deletes the user's history.
"""

from __future__ import annotations

import array
import json
import math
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
    summary_model TEXT,
    qa TEXT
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

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    transcript_id INTEGER NOT NULL REFERENCES transcripts(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,
    start REAL,
    end REAL,
    text TEXT NOT NULL,
    embedding BLOB NOT NULL,
    dims INTEGER NOT NULL,
    model TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS chunks_transcript ON chunks(transcript_id);
CREATE INDEX IF NOT EXISTS chunks_model ON chunks(model);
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
            columns = {
                row["name"]
                for row in self._db.execute("PRAGMA table_info(transcripts)").fetchall()
            }
            if "qa" not in columns:
                self._db.execute("ALTER TABLE transcripts ADD COLUMN qa TEXT")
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

    def set_qa(self, transcript_id: int, qa: dict[str, Any]) -> bool:
        """Save the latest question/answer for one transcript."""
        with self._lock:
            cur = self._db.execute(
                "UPDATE transcripts SET qa = ? WHERE id = ?",
                (json.dumps(qa, ensure_ascii=False), transcript_id),
            )
            self._db.commit()
            return cur.rowcount > 0

    def delete(self, transcript_id: int) -> bool:
        with self._lock:
            cur = self._db.execute("DELETE FROM transcripts WHERE id = ?", (transcript_id,))
            self._db.commit()
            return cur.rowcount > 0

    # ---------- semantic index ----------

    def replace_chunks(
        self, transcript_id: int, chunks: list[dict[str, Any]], model: str
    ) -> int:
        """Replace every stored passage for one transcript."""
        created = datetime.now(timezone.utc).isoformat(timespec="seconds")
        rows = []
        for chunk in chunks:
            vector = _normalise(chunk["embedding"])
            rows.append(
                (
                    transcript_id,
                    chunk["idx"],
                    chunk.get("start"),
                    chunk.get("end"),
                    chunk["text"],
                    _pack_vector(vector),
                    len(vector),
                    model,
                    created,
                )
            )
        with self._lock:
            self._db.execute("DELETE FROM chunks WHERE transcript_id = ?", (transcript_id,))
            if rows:
                self._db.executemany(
                    """
                    INSERT INTO chunks
                        (transcript_id, idx, start, end, text, embedding, dims, model, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
            self._db.commit()
        return len(rows)

    def pending_transcripts(self, model: str) -> list[int]:
        """Ids that have no passages embedded with the current model."""
        with self._lock:
            rows = self._db.execute(
                """
                SELECT t.id FROM transcripts t
                WHERE NOT EXISTS (
                    SELECT 1 FROM chunks c
                    WHERE c.transcript_id = t.id AND c.model = ?
                )
                ORDER BY t.id
                """,
                (model,),
            ).fetchall()
        return [int(row["id"]) for row in rows]

    def has_chunks(self, transcript_id: int, model: str) -> bool:
        with self._lock:
            row = self._db.execute(
                "SELECT 1 FROM chunks WHERE transcript_id = ? AND model = ? LIMIT 1",
                (transcript_id, model),
            ).fetchone()
        return row is not None

    def index_status(self, model: str) -> dict[str, Any]:
        with self._lock:
            total = int(self._db.execute("SELECT count(*) FROM transcripts").fetchone()[0])
            chunks = int(
                self._db.execute("SELECT count(*) FROM chunks WHERE model = ?", (model,)).fetchone()[0]
            )
            indexed = int(
                self._db.execute(
                    "SELECT count(DISTINCT transcript_id) FROM chunks WHERE model = ?", (model,)
                ).fetchone()[0]
            )
        return {
            "model": model,
            "transcripts": total,
            "indexed": indexed,
            "pending": max(0, total - indexed),
            "chunks": chunks,
        }

    def search_chunks(
        self,
        query: list[float],
        limit: int = 6,
        model: Optional[str] = None,
        transcript_id: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Rank stored passages by cosine similarity to ``query``.

        Pass ``transcript_id`` to search one transcript only.
        """
        probe = _normalise(query)
        sql = """
            SELECT c.transcript_id, c.idx, c.start, c.end, c.text, c.embedding,
                   c.dims, t.title, t.created_at
            FROM chunks c JOIN transcripts t ON t.id = c.transcript_id
        """
        clauses: list[str] = []
        params: list[Any] = []
        if model is not None:
            clauses.append("c.model = ?")
            params.append(model)
        if transcript_id is not None:
            clauses.append("c.transcript_id = ?")
            params.append(transcript_id)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        with self._lock:
            rows = self._db.execute(sql, params).fetchall()

        scored: list[dict[str, Any]] = []
        for row in rows:
            if row["dims"] != len(probe):
                continue
            vector = _unpack_vector(row["embedding"])
            score = sum(a * b for a, b in zip(probe, vector))
            scored.append(
                {
                    "transcript_id": int(row["transcript_id"]),
                    "idx": int(row["idx"]),
                    "start": row["start"],
                    "end": row["end"],
                    "text": row["text"],
                    "title": row["title"],
                    "created_at": row["created_at"],
                    "score": round(score, 6),
                }
            )
        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[: max(1, limit)]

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
        "summary": _loads(row["summary"], None),
    }
    if full:
        data["text"] = row["text"]
        data["segments"] = _loads(row["segments"], [])
        data["summary_model"] = row["summary_model"]
        data["summary_at"] = row["summary_at"]
        data["qa"] = _loads(row["qa"], None)
    return data


def _loads(raw: Optional[str], fallback):
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return fallback


def _normalise(vector: list[float]) -> list[float]:
    """Scale a vector to unit length so ranking is a plain dot product."""
    norm = math.sqrt(sum(value * value for value in vector))
    if not norm:
        return list(vector)
    return [value / norm for value in vector]


def _pack_vector(vector: list[float]) -> bytes:
    return array.array("f", vector).tobytes()


def _unpack_vector(blob: bytes) -> array.array:
    vector = array.array("f")
    vector.frombytes(blob)
    return vector

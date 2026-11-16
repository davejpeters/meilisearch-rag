"""SQLite manifest: the record of what has actually been indexed.

The manifest describes *successful* synchronization, not merely what exists on
disk. A file that fails extraction keeps its previous entry (and its previous
chunks stay searchable); a file whose chunks were uploaded but whose Meilisearch
task failed is marked ``error`` and retried on the next run.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Self

SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    source_id TEXT PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    content_hash TEXT NOT NULL,
    extraction_version INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    last_indexed_at TEXT,
    status TEXT NOT NULL,
    error TEXT,
    size INTEGER,
    mtime_ns INTEGER
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass(frozen=True)
class SourceRecord:
    source_id: str
    path: str
    content_hash: str
    extraction_version: int
    chunk_count: int
    last_indexed_at: str | None
    status: str
    error: str | None
    size: int | None = None
    mtime_ns: int | None = None


class Manifest:
    """Thin wrapper around the SQLite file; one instance per run."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._connection: sqlite3.Connection | None = None

    def __enter__(self) -> Self:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(str(self.path))
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.executescript(SCHEMA)
        self._migrate()
        self._connection.commit()
        return self

    def __exit__(self, *exc_info) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    @property
    def connection(self) -> sqlite3.Connection:
        if self._connection is None:
            raise RuntimeError("Manifest used outside of a 'with' block")
        return self._connection

    def _migrate(self) -> None:
        """Add columns introduced after the first manifest schema."""
        columns = {row["name"] for row in self.connection.execute("PRAGMA table_info(sources)")}
        if "size" not in columns:
            self.connection.execute("ALTER TABLE sources ADD COLUMN size INTEGER")
        if "mtime_ns" not in columns:
            self.connection.execute("ALTER TABLE sources ADD COLUMN mtime_ns INTEGER")

    def records(self) -> dict[str, SourceRecord]:
        rows = self.connection.execute("SELECT * FROM sources").fetchall()
        return {row["path"]: _to_record(row) for row in rows}

    def get(self, path: str) -> SourceRecord | None:
        row = self.connection.execute("SELECT * FROM sources WHERE path = ?", (path,)).fetchone()
        return _to_record(row) if row else None

    def record_success(
        self,
        *,
        source_id: str,
        path: str,
        content_hash: str,
        extraction_version: int,
        chunk_count: int,
        size: int | None = None,
        mtime_ns: int | None = None,
    ) -> None:
        self.connection.execute(
            """
            INSERT INTO sources (
                source_id, path, content_hash, extraction_version,
                chunk_count, last_indexed_at, status, error, size, mtime_ns
            ) VALUES (?, ?, ?, ?, ?, ?, 'indexed', NULL, ?, ?)
            ON CONFLICT(path) DO UPDATE SET
                source_id = excluded.source_id,
                content_hash = excluded.content_hash,
                extraction_version = excluded.extraction_version,
                chunk_count = excluded.chunk_count,
                last_indexed_at = excluded.last_indexed_at,
                status = 'indexed',
                error = NULL,
                size = excluded.size,
                mtime_ns = excluded.mtime_ns
            """,
            (
                source_id,
                path,
                content_hash,
                extraction_version,
                chunk_count,
                utc_now(),
                size,
                mtime_ns,
            ),
        )
        self.connection.commit()

    def record_failure(
        self,
        *,
        source_id: str,
        path: str,
        content_hash: str,
        extraction_version: int,
        error: str,
    ) -> None:
        """Mark a source as failed without discarding its previous chunk count."""
        existing = self.get(path)
        self.connection.execute(
            """
            INSERT INTO sources (
                source_id, path, content_hash, extraction_version,
                chunk_count, last_indexed_at, status, error
            ) VALUES (?, ?, ?, ?, ?, NULL, 'error', ?)
            ON CONFLICT(path) DO UPDATE SET
                source_id = excluded.source_id,
                content_hash = excluded.content_hash,
                extraction_version = excluded.extraction_version,
                status = 'error',
                error = excluded.error
            """,
            (
                source_id,
                path,
                content_hash,
                extraction_version,
                existing.chunk_count if existing else 0,
                error,
            ),
        )
        self.connection.commit()

    def delete(self, path: str) -> None:
        self.connection.execute("DELETE FROM sources WHERE path = ?", (path,))
        self.connection.commit()

    def get_meta(self, key: str) -> str | None:
        row = self.connection.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        self.connection.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )
        self.connection.commit()


def _to_record(row: sqlite3.Row) -> SourceRecord:
    return SourceRecord(
        source_id=row["source_id"],
        path=row["path"],
        content_hash=row["content_hash"],
        extraction_version=row["extraction_version"],
        chunk_count=row["chunk_count"],
        last_indexed_at=row["last_indexed_at"],
        status=row["status"],
        error=row["error"],
        size=row["size"],
        mtime_ns=row["mtime_ns"],
    )

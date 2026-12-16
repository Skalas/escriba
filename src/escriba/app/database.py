"""SQLite database layer for transcription sessions and segments."""

from __future__ import annotations

import json
import logging
import re
import shutil
import sqlite3
import threading
import unicodedata
import uuid
from collections.abc import Callable, Iterable
from itertools import islice
from datetime import datetime, timedelta, timezone
from pathlib import Path

from escriba.app.session_names import strip_part_suffix

logger = logging.getLogger(__name__)

_DEFAULT_DB_DIR = Path.home() / "Library" / "Application Support" / "Escriba"
_LEGACY_DB_DIR = Path.home() / "Library" / "Application Support" / "local-transcriber"
_DB_FILENAME = "transcriber.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS folders (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    position INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    started_at TEXT NOT NULL,
    stopped_at TEXT,
    duration_seconds REAL,
    model TEXT,
    language TEXT,
    backend TEXT,
    status TEXT DEFAULT 'active',
    notes_text TEXT,
    user_notes TEXT,
    parent_session_ids TEXT,
    audio_path TEXT,
    folder_id TEXT REFERENCES folders(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS segments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    start_time REAL,
    end_time REAL,
    text TEXT NOT NULL,
    speaker TEXT
);

CREATE INDEX IF NOT EXISTS idx_segments_session ON segments(session_id);

CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER NOT NULL
);
"""

MigrationFn = Callable[[sqlite3.Connection], None]


def _create_session_indexes(conn: sqlite3.Connection) -> None:
    """Create indexes added in schema migration 3."""
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_sessions_folder ON sessions(folder_id)"
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_status ON sessions(status)")


def _dedupe_segments_and_create_unique_index(conn: sqlite3.Connection) -> None:
    """Collapse duplicate segment timings, then enforce uniqueness."""
    deleted = conn.execute(
        """
        DELETE FROM segments
        WHERE id NOT IN (
            SELECT MIN(id)
            FROM segments
            GROUP BY session_id, start_time, end_time
        )
        """
    ).rowcount
    if deleted:
        logger.info("Migration: removed %d duplicate segment row(s)", deleted)
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_segments_session_timing "
        "ON segments(session_id, start_time, end_time)"
    )


MERGED_NOTES_SEPARATOR = "\n\n---\n\n"


def _join_notes(notes: Iterable[str | None]) -> str | None:
    """Join the non-empty notes in order; None when there is nothing to keep."""
    parts = [n.strip() for n in notes if n and n.strip()]
    return MERGED_NOTES_SEPARATOR.join(parts) or None


def _create_speaker_labels_table(conn: sqlite3.Connection) -> None:
    """Create per-session speaker display-name mappings."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS speaker_labels (
            session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
            speaker_key TEXT NOT NULL,
            display_name TEXT NOT NULL,
            PRIMARY KEY (session_id, speaker_key)
        )
        """
    )


_FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts USING fts5(
    text,
    session_id UNINDEXED,
    segment_id UNINDEXED,
    tokenize = 'unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS segments_fts_ai AFTER INSERT ON segments BEGIN
    INSERT INTO segments_fts (rowid, text, session_id, segment_id)
    VALUES (new.id, new.text, new.session_id, new.id);
END;

CREATE TRIGGER IF NOT EXISTS segments_fts_ad AFTER DELETE ON segments BEGIN
    DELETE FROM segments_fts WHERE rowid = old.id;
END;

CREATE TRIGGER IF NOT EXISTS segments_fts_au AFTER UPDATE ON segments BEGIN
    DELETE FROM segments_fts WHERE rowid = old.id;
    INSERT INTO segments_fts (rowid, text, session_id, segment_id)
    VALUES (new.id, new.text, new.session_id, new.id);
END;
"""


def _create_segments_fts(conn: sqlite3.Connection) -> None:
    """Create the FTS5 index over segment text plus its sync triggers."""
    for statement in _FTS_SCHEMA.split(";\n\n"):
        if statement.strip():
            conn.execute(statement)


def _backfill_segments_fts(conn: sqlite3.Connection) -> int:
    """Index existing segments once when the FTS table is empty (legacy DBs)."""
    if conn.execute("SELECT 1 FROM segments_fts LIMIT 1").fetchone():
        return 0
    if not conn.execute("SELECT 1 FROM segments LIMIT 1").fetchone():
        return 0
    with conn:
        cursor = conn.execute(
            "INSERT INTO segments_fts (rowid, text, session_id, segment_id) "
            "SELECT id, text, session_id, id FROM segments"
        )
    logger.info("FTS backfill: indexed %d segment(s)", cursor.rowcount)
    return cursor.rowcount


_FTS_SNIPPET_TOKENS = 16
_WORD_CHAR = re.compile(r"\w", re.UNICODE)


def fts_match_expression(query: str) -> str:
    """Turn free text into a safe FTS5 MATCH expression (implicit AND of terms).

    Every whitespace-separated token is wrapped in double quotes (internal
    quotes doubled), so FTS5 operators and punctuation (``-``, ``:``, ``*``,
    ``OR``, ``NEAR``) are matched as plain text and never raise a syntax error.
    Tokens without any word character are dropped. Returns ``""`` when nothing
    searchable remains.
    """
    terms = [tok for tok in query.split() if _WORD_CHAR.search(tok)]
    return " ".join('"' + tok.replace('"', '""') + '"' for tok in terms)


def fold_text(value: str) -> str:
    """Case- and accent-insensitive form used for title matching."""
    decomposed = unicodedata.normalize("NFKD", value)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold()


def normalize_since(since: str | None) -> str | None:
    """Validate an ISO-8601 date/datetime and return it as a UTC ISO string.

    Naive values are interpreted as UTC so they compare correctly against
    ``sessions.started_at`` (stored as UTC ISO strings).

    Raises:
        ValueError: When ``since`` is not ISO-8601.
    """
    if since is None or not since.strip():
        return None
    try:
        parsed = datetime.fromisoformat(since.strip())
    except ValueError as exc:
        raise ValueError(f"since must be an ISO-8601 date or datetime (got {since!r})") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat()


def _title_matches(name: str | None, folded_terms: list[str]) -> bool:
    folded_name = fold_text(name or "")
    return all(term in folded_name for term in folded_terms)


_MIGRATIONS: list[tuple[int, MigrationFn]] = [
    (
        1,
        lambda conn: _add_column_if_missing(conn, "sessions", "audio_path", "TEXT"),
    ),
    (
        2,
        lambda conn: _add_column_if_missing(
            conn,
            "sessions",
            "folder_id",
            "TEXT REFERENCES folders(id) ON DELETE SET NULL",
        ),
    ),
    (
        3,
        lambda conn: _create_session_indexes(conn),
    ),
    (
        4,
        lambda conn: _dedupe_segments_and_create_unique_index(conn),
    ),
    (
        5,
        lambda conn: _create_speaker_labels_table(conn),
    ),
    (
        6,
        lambda conn: _add_column_if_missing(conn, "sessions", "user_notes", "TEXT"),
    ),
    (
        7,
        lambda conn: _create_segments_fts(conn),
    ),
    (
        8,
        lambda conn: _add_column_if_missing(conn, "sessions", "source", "TEXT"),
    ),
]


def _add_column_if_missing(
    conn: sqlite3.Connection, table: str, column: str, definition: str
) -> None:
    """Add a column when upgrading legacy databases that predate the column."""
    columns = {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in columns:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
        logger.info("Migration: added %s column to %s", column, table)


def _get_schema_version(conn: sqlite3.Connection) -> int:
    """Return the recorded schema version, or 0 when unset."""
    row = conn.execute("SELECT version FROM schema_version LIMIT 1").fetchone()
    return int(row[0]) if row else 0


def _set_schema_version(conn: sqlite3.Connection, version: int) -> None:
    """Persist the schema version as a single-row table."""
    conn.execute("DELETE FROM schema_version")
    conn.execute("INSERT INTO schema_version (version) VALUES (?)", (version,))


def _run_migrations(conn: sqlite3.Connection) -> None:
    """Apply pending schema migrations in order; safe to call repeatedly."""
    current = _get_schema_version(conn)
    for version, step in _MIGRATIONS:
        if version <= current:
            continue
        logger.info("Applying database migration %d", version)
        with conn:
            step(conn)
            _set_schema_version(conn, version)
        current = version


class Database:
    """Thread-safe SQLite database for transcription history."""

    def __init__(self, db_path: Path | None = None, *, close_stale: bool = True):
        """Open (and migrate) the session database.

        Args:
            db_path: SQLite file; defaults to Escriba's Application Support dir.
            close_stale: Mark leftover ``active`` sessions completed. Only the
                process that owns live recording (the menu bar app) may do
                this; agent/CLI/watch processes pass False so they never end a
                recording running in another process.
        """
        if db_path is None:
            db_dir = _DEFAULT_DB_DIR
            db_dir.mkdir(parents=True, exist_ok=True)
            db_path = db_dir / _DB_FILENAME
            # Migrate from old location if new DB doesn't exist yet
            if not db_path.exists():
                legacy_db = _LEGACY_DB_DIR / _DB_FILENAME
                if legacy_db.exists():
                    shutil.copy2(legacy_db, db_path)
                    logger.info("Migrated database from %s to %s", legacy_db, db_path)
        self._db_path = db_path
        self._lock = threading.RLock()
        with self._lock:
            self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(_SCHEMA)
            _run_migrations(self._conn)
            _backfill_segments_fts(self._conn)
            if close_stale:
                self._close_stale_sessions()
            relinked = self.relink_orphaned_audio()
            if relinked:
                logger.info("Relinked audio for %d session(s) on startup", relinked)
            self._conn.commit()
        logger.info("Database opened: %s", db_path)

    @property
    def db_path(self) -> Path:
        """SQLite file this process opened.

        Doctor and other in-process checks must use this path. The default
        Application Support location is a different file.
        """
        return self._db_path

    def _audio_dir(self) -> Path | None:
        """Derive the canonical audio directory from the database file location."""
        db_path = self._db_path
        if db_path is None:
            return None
        path_str = str(db_path).strip()
        if not path_str or path_str == ":memory:":
            return None
        return Path(db_path).parent / "audio"

    def _managed_audio_dirs(self) -> list[Path]:
        """Directories whose WAVs Escriba itself recorded and may delete."""
        dirs = [_DEFAULT_DB_DIR / "audio", _LEGACY_DB_DIR / "audio"]
        own = self._audio_dir()
        if own is not None:
            dirs.append(own)
        return dirs

    def _is_managed_audio(self, audio_file: Path) -> bool:
        """True only when ``audio_file`` resolves strictly inside a managed audio dir."""
        try:
            resolved = audio_file.resolve()
        except OSError:
            return False
        for directory in self._managed_audio_dirs():
            try:
                root = directory.resolve()
            except OSError:
                continue
            if resolved != root and root in resolved.parents:
                return True
        return False

    @staticmethod
    def _is_missing_audio_path(audio_path: str | None) -> bool:
        """Return True when audio_path is unset or blank."""
        return not audio_path or not str(audio_path).strip()

    def _relink_session_audio_if_orphaned(
        self, session_id: str, *, commit: bool = True
    ) -> str | None:
        """
        Backfill audio_path when the canonical WAV exists on disk.

        Caller must hold ``self._lock``.
        """
        audio_dir = self._audio_dir()
        if audio_dir is None:
            return None
        wav_path = audio_dir / f"{session_id}.wav"
        if not wav_path.is_file():
            return None
        path_str = str(wav_path.resolve())
        self._conn.execute(
            "UPDATE sessions SET audio_path = ? WHERE id = ?",
            (path_str, session_id),
        )
        if commit:
            self._conn.commit()
        logger.info("Relinked audio for session %s", session_id)
        return path_str

    def relink_orphaned_audio(self) -> int:
        """
        Scan sessions with empty audio_path and link any whose WAV file exists.

        Returns:
            Number of sessions relinked.
        """
        if self._audio_dir() is None:
            return 0
        count = 0
        with self._lock:
            rows = self._conn.execute(
                "SELECT id FROM sessions "
                "WHERE audio_path IS NULL OR TRIM(audio_path) = ''"
            ).fetchall()
            for row in rows:
                if self._relink_session_audio_if_orphaned(row["id"], commit=False):
                    count += 1
            if count:
                self._conn.commit()
        return count

    def _close_stale_sessions(self):
        """Mark any leftover 'active' sessions as 'completed' on startup."""
        cursor = self._conn.execute(
            "UPDATE sessions SET status = 'completed' WHERE status = 'active'"
        )
        if cursor.rowcount > 0:
            logger.info("Closed %d stale active session(s)", cursor.rowcount)

    # --- Sessions ---

    def create_session(
        self,
        name: str,
        model: str | None = None,
        language: str | None = None,
        backend: str | None = None,
    ) -> str:
        with self._lock:
            session_id = str(uuid.uuid4())
            now = datetime.now(timezone.utc).isoformat()
            self._conn.execute(
                "INSERT INTO sessions (id, name, started_at, model, language, backend, status) "
                "VALUES (?, ?, ?, ?, ?, ?, 'active')",
                (session_id, name, now, model, language, backend),
            )
            self._conn.commit()
            return session_id

    def stop_session(self, session_id: str, status: str = "completed"):
        with self._lock:
            row = self._conn.execute(
                "SELECT started_at FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
            duration = None
            if row:
                started = datetime.fromisoformat(row["started_at"])
                duration = (datetime.now(timezone.utc) - started).total_seconds()
            now = datetime.now(timezone.utc).isoformat()
            self._conn.execute(
                "UPDATE sessions SET stopped_at = ?, duration_seconds = ?, status = ? WHERE id = ?",
                (now, duration, status, session_id),
            )
            self._conn.commit()

    def set_session_status(self, session_id: str, status: str):
        """Update only the status, leaving stopped_at/duration untouched."""
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET status = ? WHERE id = ?", (status, session_id)
            )
            self._conn.commit()

    def add_segments(self, session_id: str, segments: list[dict]):
        if not segments:
            return
        with self._lock:
            self._conn.executemany(
                "INSERT OR IGNORE INTO segments (session_id, start_time, end_time, text, speaker) "
                "VALUES (?, ?, ?, ?, ?)",
                [
                    (
                        session_id,
                        s.get("start"),
                        s.get("end"),
                        s.get("text", ""),
                        s.get("speaker"),
                    )
                    for s in segments
                ],
            )
            self._conn.commit()

    def get_session(self, session_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT *, (SELECT COUNT(*) FROM segments WHERE session_id = s.id) AS segment_count "
                "FROM sessions s WHERE s.id = ?",
                (session_id,),
            ).fetchone()
            if not row:
                return None
            session = dict(row)
            if self._is_missing_audio_path(session.get("audio_path")):
                relinked = self._relink_session_audio_if_orphaned(
                    session_id, commit=True
                )
                if relinked:
                    session["audio_path"] = relinked
            return session

    def list_sessions(self, limit: int = 100) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT s.*, (SELECT COUNT(*) FROM segments WHERE session_id = s.id) AS segment_count "
                "FROM sessions s ORDER BY s.started_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_latest_session(self) -> dict | None:
        """Return the most recently started session, or None when empty."""
        with self._lock:
            row = self._conn.execute(
                "SELECT id FROM sessions ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
            return self.get_session(row["id"]) if row else None

    def list_sessions_filtered(
        self,
        *,
        limit: int = 20,
        since: str | None = None,
        query: str | None = None,
        status: str | None = None,
    ) -> list[dict]:
        """List sessions newest first, filtered by start time, title and status.

        ``query`` matches every whitespace-separated term against the session
        title, case- and accent-insensitively.

        Raises:
            ValueError: When ``since`` is not ISO-8601.
        """
        clauses: list[str] = []
        params: list[object] = []
        since_utc = normalize_since(since)
        if since_utc:
            clauses.append("s.started_at >= ?")
            params.append(since_utc)
        if status:
            clauses.append("s.status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)} " if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                "SELECT s.*, (SELECT COUNT(*) FROM segments WHERE session_id = s.id) "
                f"AS segment_count FROM sessions s {where}ORDER BY s.started_at DESC",
                params,
            ).fetchall()
        folded_terms = fold_text(query or "").split()
        matches = (dict(r) for r in rows if _title_matches(r["name"], folded_terms))
        return list(islice(matches, max(limit, 0)))

    def create_completed_session(
        self,
        name: str,
        *,
        started_at: str,
        stopped_at: str,
        duration_seconds: float,
        segments: list[dict],
        source: str,
        audio_path: str | None = None,
        model: str | None = None,
        language: str | None = None,
        backend: str | None = None,
    ) -> str:
        """Insert a finished session and its segments in one transaction."""
        session_id = str(uuid.uuid4())
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO sessions (id, name, started_at, stopped_at, "
                "duration_seconds, model, language, backend, status, audio_path, source) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'completed', ?, ?)",
                (
                    session_id,
                    name,
                    started_at,
                    stopped_at,
                    duration_seconds,
                    model,
                    language,
                    backend,
                    audio_path,
                    source,
                ),
            )
            self._conn.executemany(
                "INSERT OR IGNORE INTO segments (session_id, start_time, end_time, text, speaker) "
                "VALUES (?, ?, ?, ?, ?)",
                [
                    (session_id, s.get("start"), s.get("end"), s.get("text", ""), s.get("speaker"))
                    for s in segments
                ],
            )
        return session_id

    def get_segment(self, segment_id: int) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM segments WHERE id = ?", (segment_id,)
            ).fetchone()
            return dict(row) if row else None

    def get_segments(self, session_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM segments WHERE session_id = ? ORDER BY start_time ASC, id ASC",
                (session_id,),
            ).fetchall()
            label_rows = self._conn.execute(
                "SELECT speaker_key, display_name FROM speaker_labels WHERE session_id = ?",
                (session_id,),
            ).fetchall()
        labels = {row["speaker_key"]: row["display_name"] for row in label_rows}
        segments: list[dict] = []
        for row in rows:
            seg = dict(row)
            raw_speaker = seg.get("speaker")
            if raw_speaker:
                seg["speaker_display"] = labels.get(raw_speaker, raw_speaker)
            segments.append(seg)
        return segments

    def get_speaker_labels(self, session_id: str) -> dict[str, str]:
        """Return custom display names keyed by raw speaker label."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT speaker_key, display_name FROM speaker_labels WHERE session_id = ?",
                (session_id,),
            ).fetchall()
        return {row["speaker_key"]: row["display_name"] for row in rows}

    def set_speaker_label(
        self, session_id: str, speaker_key: str, display_name: str
    ) -> None:
        """
        Upsert or remove a per-session speaker display name.

        Blank ``display_name`` deletes the mapping so the raw label is shown again.
        """
        with self._lock:
            if not display_name.strip():
                self._conn.execute(
                    "DELETE FROM speaker_labels WHERE session_id = ? AND speaker_key = ?",
                    (session_id, speaker_key),
                )
            else:
                self._conn.execute(
                    "INSERT INTO speaker_labels (session_id, speaker_key, display_name) "
                    "VALUES (?, ?, ?) "
                    "ON CONFLICT(session_id, speaker_key) DO UPDATE SET "
                    "display_name = excluded.display_name",
                    (session_id, speaker_key, display_name.strip()),
                )
            self._conn.commit()

    def set_speaker_labels(self, session_id: str, mapping: dict[str, str]) -> None:
        """Apply several speaker renames atomically (blank name clears a label)."""
        with self._lock, self._conn:
            for speaker_key, display_name in mapping.items():
                if display_name.strip():
                    self._conn.execute(
                        "INSERT INTO speaker_labels (session_id, speaker_key, display_name) "
                        "VALUES (?, ?, ?) "
                        "ON CONFLICT(session_id, speaker_key) DO UPDATE SET "
                        "display_name = excluded.display_name",
                        (session_id, speaker_key, display_name.strip()),
                    )
                else:
                    self._conn.execute(
                        "DELETE FROM speaker_labels WHERE session_id = ? AND speaker_key = ?",
                        (session_id, speaker_key),
                    )

    def list_speakers(self, session_id: str) -> list[dict]:
        """
        List distinct raw speaker keys in a session with their display names.

        ``display_name`` is the custom mapping when set, otherwise the raw key.
        """
        with self._lock:
            label_rows = self._conn.execute(
                "SELECT speaker_key, display_name FROM speaker_labels WHERE session_id = ?",
                (session_id,),
            ).fetchall()
            speaker_rows = self._conn.execute(
                "SELECT DISTINCT speaker FROM segments "
                "WHERE session_id = ? AND speaker IS NOT NULL AND speaker != '' "
                "ORDER BY speaker ASC",
                (session_id,),
            ).fetchall()
        labels = {row["speaker_key"]: row["display_name"] for row in label_rows}
        return [
            {
                "speaker": row["speaker"],
                "display_name": labels.get(row["speaker"], row["speaker"]),
            }
            for row in speaker_rows
        ]

    @staticmethod
    def _escape_like(value: str) -> str:
        """Escape SQL LIKE wildcards so user input is matched literally."""
        return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")

    @staticmethod
    def _segment_snippet(text: str, max_len: int = 160) -> str:
        """Return a short preview of segment text for search results."""
        if len(text) <= max_len:
            return text
        return text[: max_len - 1].rstrip() + "…"

    def search_segments(self, query: str, limit: int = 50) -> list[dict]:
        """
        Search segment text and session names across all sessions.

        Text matches return every matching segment. Session-name matches return
        at most one representative segment per session (when no segment text
        matched that session).

        Args:
            query: Case-insensitive substring to match.
            limit: Maximum number of rows to return.

        Returns:
            Matches with session_id, session_name, id, start_time, and snippet.
        """
        pattern = f"%{self._escape_like(query)}%"
        with self._lock:
            text_rows = self._conn.execute(
                "SELECT seg.id, seg.session_id, seg.start_time, seg.text, "
                "       sess.name AS session_name, sess.started_at "
                "FROM segments seg "
                "JOIN sessions sess ON seg.session_id = sess.id "
                "WHERE LOWER(seg.text) LIKE LOWER(?) ESCAPE '\\' "
                "ORDER BY sess.started_at DESC, seg.start_time ASC, seg.id ASC",
                (pattern,),
            ).fetchall()
            name_rows = self._conn.execute(
                "SELECT seg.id, seg.session_id, seg.start_time, seg.text, "
                "       sess.name AS session_name, sess.started_at "
                "FROM segments seg "
                "JOIN sessions sess ON seg.session_id = sess.id "
                "INNER JOIN ( "
                "    SELECT session_id, MIN(start_time) AS min_start "
                "    FROM segments GROUP BY session_id "
                ") first_start ON first_start.session_id = seg.session_id "
                "              AND first_start.min_start = seg.start_time "
                "INNER JOIN ( "
                "    SELECT session_id, start_time, MIN(id) AS min_id "
                "    FROM segments GROUP BY session_id, start_time "
                ") first_seg ON first_seg.min_id = seg.id "
                "WHERE LOWER(sess.name) LIKE LOWER(?) ESCAPE '\\' "
                "ORDER BY sess.started_at DESC, seg.start_time ASC, seg.id ASC",
                (pattern,),
            ).fetchall()

        def _row_to_result(row: sqlite3.Row) -> dict:
            return {
                "id": row["id"],
                "session_id": row["session_id"],
                "session_name": row["session_name"],
                "start_time": row["start_time"],
                "snippet": self._segment_snippet(row["text"]),
                "_started_at": row["started_at"],
            }

        text_session_ids = {row["session_id"] for row in text_rows}
        seen_ids: set[int] = set()
        merged: list[dict] = []

        for row in text_rows:
            seg_id = int(row["id"])
            if seg_id in seen_ids:
                continue
            seen_ids.add(seg_id)
            merged.append(_row_to_result(row))

        for row in name_rows:
            if row["session_id"] in text_session_ids:
                continue
            seg_id = int(row["id"])
            if seg_id in seen_ids:
                continue
            seen_ids.add(seg_id)
            merged.append(_row_to_result(row))

        merged.sort(key=lambda item: item["id"])
        merged.sort(
            key=lambda item: (
                item["start_time"] if item["start_time"] is not None else 0.0
            )
        )
        merged.sort(key=lambda item: item["_started_at"] or "", reverse=True)
        for item in merged:
            del item["_started_at"]

        return merged[:limit]

    def search_fts(
        self,
        query: str,
        *,
        limit: int = 20,
        since: str | None = None,
        session_id: str | None = None,
    ) -> list[dict]:
        """Ranked full-text search over segments (FTS5/bm25) plus session titles.

        Segment hits come first, ordered by ``bm25``. Sessions whose title
        matches every term but had no segment hit are appended as title hits
        (``segment_id`` is None). Matching is case- and accent-insensitive.

        Raises:
            ValueError: When ``since`` is not ISO-8601.
        """
        expression = fts_match_expression(query)
        if not expression or limit <= 0:
            return []
        clauses = ["segments_fts MATCH ?"]
        params: list[object] = [expression]
        since_utc = normalize_since(since)
        if since_utc:
            clauses.append("sess.started_at >= ?")
            params.append(since_utc)
        if session_id:
            clauses.append("seg.session_id = ?")
            params.append(session_id)
        with self._lock:
            rows = self._conn.execute(
                "SELECT seg.id AS segment_id, seg.session_id, seg.start_time, seg.text, "
                "       COALESCE(lbl.display_name, seg.speaker) AS speaker, "
                "       sess.name AS session_title, sess.started_at, "
                f"       snippet(segments_fts, 0, '**', '**', '…', {_FTS_SNIPPET_TOKENS}) "
                "       AS snippet "
                "FROM segments_fts "
                "JOIN segments seg ON seg.id = segments_fts.rowid "
                "JOIN sessions sess ON sess.id = seg.session_id "
                "LEFT JOIN speaker_labels lbl "
                "       ON lbl.session_id = seg.session_id AND lbl.speaker_key = seg.speaker "
                f"WHERE {' AND '.join(clauses)} "
                "ORDER BY bm25(segments_fts) ASC, sess.started_at DESC, seg.start_time ASC "
                "LIMIT ?",
                [*params, limit],
            ).fetchall()
            hits = [dict(r) for r in rows]
            if len(hits) < limit:
                hits.extend(
                    self._title_hits(
                        query,
                        since_utc=since_utc,
                        session_id=session_id,
                        exclude={h["session_id"] for h in hits},
                    )
                )
        return hits[:limit]

    def _title_hits(
        self,
        query: str,
        *,
        since_utc: str | None,
        session_id: str | None,
        exclude: set[str],
    ) -> list[dict]:
        """Title-only hits for sessions with no matching segment. Caller holds lock."""
        folded_terms = fold_text(
            " ".join(tok for tok in query.split() if _WORD_CHAR.search(tok))
        ).split()
        if not folded_terms:
            return []
        clauses: list[str] = []
        params: list[object] = []
        if since_utc:
            clauses.append("started_at >= ?")
            params.append(since_utc)
        if session_id:
            clauses.append("id = ?")
            params.append(session_id)
        where = f"WHERE {' AND '.join(clauses)} " if clauses else ""
        rows = self._conn.execute(
            f"SELECT id, name, started_at FROM sessions {where}ORDER BY started_at DESC",
            params,
        ).fetchall()
        return [
            {
                "segment_id": None,
                "session_id": row["id"],
                "start_time": None,
                "text": "",
                "speaker": None,
                "session_title": row["name"],
                "started_at": row["started_at"],
                "snippet": row["name"],
            }
            for row in rows
            if row["id"] not in exclude and _title_matches(row["name"], folded_terms)
        ]

    def delete_segments(self, session_id: str):
        with self._lock:
            self._conn.execute(
                "DELETE FROM segments WHERE session_id = ?", (session_id,)
            )
            self._conn.commit()

    def update_audio_path(self, session_id: str, audio_path: str):
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET audio_path = ? WHERE id = ?",
                (audio_path, session_id),
            )
            self._conn.commit()

    def rename_session(self, session_id: str, name: str):
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET name = ? WHERE id = ?",
                (name, session_id),
            )
            self._conn.commit()

    def move_session_to_folder(self, session_id: str, folder_id: str | None):
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET folder_id = ? WHERE id = ?",
                (folder_id, session_id),
            )
            self._conn.commit()

    def move_sessions_to_folder(self, session_ids: list[str], folder_id: str | None):
        with self._lock:
            placeholders = ",".join("?" for _ in session_ids)
            self._conn.execute(
                f"UPDATE sessions SET folder_id = ? WHERE id IN ({placeholders})",
                [folder_id, *session_ids],
            )
            self._conn.commit()

    def delete_session(self, session_id: str):
        with self._lock:
            row = self._conn.execute(
                "SELECT audio_path FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
            if row and row["audio_path"]:
                audio_file = Path(row["audio_path"])
                if not self._is_managed_audio(audio_file):
                    logger.warning(
                        "Not deleting audio outside Escriba's audio dir: %s", audio_file
                    )
                elif audio_file.exists():
                    audio_file.unlink()
                    logger.info("Deleted audio file: %s", audio_file)
            self._conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            self._conn.commit()

    def split_session(
        self, session_id: str, segment_id: int
    ) -> tuple[str, float, str | None]:
        """Split a session into two at the start of `segment_id`.

        Returns ``(new_session_id, split_time_seconds, original_audio_path)``.
        The caller is responsible for physically slicing the WAV file —
        this method only rearranges DB rows, atomically in one transaction.

        Raises ``ValueError`` if the session or segment can't be split
        (missing, not completed, segment not in session, split at index 0).
        """
        with self._lock:
            session = self.get_session(session_id)
            if not session:
                raise ValueError(f"Session not found: {session_id}")
            if session.get("status") == "active":
                raise ValueError("Cannot split an active (recording) session")

            segment_row = self._conn.execute(
                "SELECT id, session_id, start_time FROM segments WHERE id = ?",
                (segment_id,),
            ).fetchone()
            if not segment_row or segment_row["session_id"] != session_id:
                raise ValueError(
                    f"Segment {segment_id} not found in session {session_id}"
                )

            split_time = float(segment_row["start_time"] or 0.0)
            if split_time <= 0:
                raise ValueError("Cannot split at the first segment")

            # Confirm there's at least one segment on each side.
            before = self._conn.execute(
                "SELECT COUNT(*) FROM segments WHERE session_id = ? AND start_time < ?",
                (session_id, split_time),
            ).fetchone()[0]
            after = self._conn.execute(
                "SELECT COUNT(*) FROM segments WHERE session_id = ? AND start_time >= ?",
                (session_id, split_time),
            ).fetchone()[0]
            if before == 0 or after == 0:
                raise ValueError("Split would leave one side empty")

            new_id = str(uuid.uuid4())
            orig_name = session.get("name") or "Session"
            base_name = strip_part_suffix(orig_name)
            part1_name = f"{base_name} (part 1)"
            part2_name = f"{base_name} (part 2)"
            orig_audio_path = session.get("audio_path")

            # Derive timestamps for the second half.
            started_at_iso = session.get("started_at")
            if isinstance(started_at_iso, str):
                try:
                    orig_started = datetime.fromisoformat(started_at_iso)
                except ValueError:
                    orig_started = datetime.now(timezone.utc)
            else:
                orig_started = datetime.now(timezone.utc)
            part2_started_iso = (
                orig_started + timedelta(seconds=split_time)
            ).isoformat()

            orig_duration = session.get("duration_seconds")
            if orig_duration is None:
                orig_duration = max(split_time, split_time + 1.0)
            part2_duration = max(float(orig_duration) - split_time, 0.0)

            with self._conn:
                # Create the second-half session row.
                self._conn.execute(
                    "INSERT INTO sessions ("
                    "id, name, started_at, stopped_at, duration_seconds, "
                    "model, language, backend, status, folder_id"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'completed', ?)",
                    (
                        new_id,
                        part2_name,
                        part2_started_iso,
                        session.get("stopped_at"),
                        part2_duration,
                        session.get("model"),
                        session.get("language"),
                        session.get("backend"),
                        session.get("folder_id"),
                    ),
                )

                # Move the tail segments onto the new session and rebase their
                # timestamps so both halves start at 0.
                self._conn.execute(
                    "UPDATE segments SET "
                    "session_id = ?, "
                    "start_time = start_time - ?, "
                    "end_time = CASE WHEN end_time IS NULL THEN NULL "
                    "                ELSE end_time - ? END "
                    "WHERE session_id = ? AND start_time >= ?",
                    (new_id, split_time, split_time, session_id, split_time),
                )

                # Rename and shorten the original (which keeps its notes).
                self._conn.execute(
                    "UPDATE sessions SET name = ?, duration_seconds = ? WHERE id = ?",
                    (part1_name, split_time, session_id),
                )

            return new_id, split_time, orig_audio_path

    def merge_sessions(
        self, session_ids: list[str], name: str
    ) -> tuple[str, list[tuple[str | None, float, float]]]:
        """Merge `session_ids` into a new `merged`-status session.

        Returns ``(merged_id, sources)``. ``sources`` is a list, ordered by
        `started_at`, of ``(audio_path, offset_seconds, duration_seconds)``.
        The caller uses it to concatenate the physical WAV files with the
        same offsets used to rebase segment timestamps.

        Raises ``ValueError`` for duplicate ids, missing sessions, or any
        session that is still recording. The merged row carries the sources'
        user notes, AI notes, and speaker labels (earlier sessions win on
        label conflicts).
        """
        if len(set(session_ids)) != len(session_ids):
            raise ValueError("Cannot merge a session with itself (duplicate ids)")
        with self._lock:
            merged_id = str(uuid.uuid4())
            now = datetime.now(timezone.utc).isoformat()

            # Sort source sessions by start time so the merged timeline is
            # chronological and matches the order the user recorded them.
            placeholders = ",".join("?" for _ in session_ids)
            src_rows = self._conn.execute(
                f"SELECT id, started_at, duration_seconds, audio_path, status, "
                f"user_notes, notes_text "
                f"FROM sessions WHERE id IN ({placeholders}) "
                f"ORDER BY started_at ASC",
                session_ids,
            ).fetchall()
            if len(src_rows) != len(set(session_ids)):
                found_ids = {row["id"] for row in src_rows}
                missing_ids = [sid for sid in session_ids if sid not in found_ids]
                raise ValueError(
                    "Cannot merge nonexistent session(s): " + ", ".join(missing_ids)
                )
            if any(row["status"] == "active" for row in src_rows):
                raise ValueError("Cannot merge an active (recording) session")

            offsets: list[tuple[str | None, float, float]] = []
            cumulative = 0.0
            for row in src_rows:
                dur = float(row["duration_seconds"] or 0.0)
                offsets.append((row["audio_path"], cumulative, dur))
                cumulative += dur

            merged_started_iso = src_rows[0]["started_at"] if src_rows else now

            with self._conn:
                self._conn.execute(
                    "INSERT INTO sessions ("
                    "id, name, started_at, duration_seconds, "
                    "status, parent_session_ids, user_notes, notes_text"
                    ") VALUES (?, ?, ?, ?, 'merged', ?, ?, ?)",
                    (
                        merged_id,
                        name,
                        merged_started_iso,
                        cumulative or None,
                        json.dumps(session_ids),
                        _join_notes(row["user_notes"] for row in src_rows),
                        _join_notes(row["notes_text"] for row in src_rows),
                    ),
                )

                # Rebase each source session's segments by that session's
                # offset so the merged timeline is continuous from 0.
                for src_id, offset, _dur in [
                    (row["id"], off, dur)
                    for row, (_ap, off, dur) in zip(src_rows, offsets)
                ]:
                    expected = self._conn.execute(
                        "SELECT COUNT(*) FROM segments WHERE session_id = ?",
                        (src_id,),
                    ).fetchone()[0]
                    cursor = self._conn.execute(
                        "INSERT OR IGNORE INTO segments "
                        "(session_id, start_time, end_time, text, speaker) "
                        "SELECT ?, "
                        "       start_time + ?, "
                        "       CASE WHEN end_time IS NULL THEN NULL "
                        "            ELSE end_time + ? END, "
                        "       text, speaker "
                        "FROM segments WHERE session_id = ? "
                        "ORDER BY start_time ASC, id ASC",
                        (merged_id, offset, offset, src_id),
                    )
                    dropped = expected - cursor.rowcount
                    if dropped > 0:
                        logger.warning(
                            "Merge ignored %d duplicate segment(s) from session %s",
                            dropped,
                            src_id,
                        )
                    self._conn.execute(
                        "INSERT OR IGNORE INTO speaker_labels "
                        "(session_id, speaker_key, display_name) "
                        "SELECT ?, speaker_key, display_name "
                        "FROM speaker_labels WHERE session_id = ?",
                        (merged_id, src_id),
                    )

            return merged_id, offsets

    def save_notes(self, session_id: str, notes_text: str):
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET notes_text = ? WHERE id = ?",
                (notes_text, session_id),
            )
            self._conn.commit()

    def append_notes(
        self,
        session_id: str,
        new_notes: str,
        *,
        separator: str = "\n\n---\n\n",
    ) -> str | None:
        """Atomically append to notes_text inside one transaction.

        Args:
            session_id: Target session id.
            new_notes: Text to append (stripped; empty append is a no-op).
            separator: Inserted between existing and new content when both non-empty.

        Returns:
            Combined notes text, or None when the session does not exist.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT notes_text FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
            if not row:
                return None
            existing = (row["notes_text"] or "").strip()
            new_part = (new_notes or "").strip()
            if not new_part:
                return row["notes_text"] or ""
            combined = f"{existing}{separator}{new_part}" if existing else new_part
            self._conn.execute(
                "UPDATE sessions SET notes_text = ? WHERE id = ?",
                (combined, session_id),
            )
            self._conn.commit()
            return combined

    def save_user_notes(self, session_id: str, user_notes: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET user_notes = ? WHERE id = ?",
                (user_notes, session_id),
            )
            self._conn.commit()

    def get_user_notes(self, session_id: str) -> str:
        with self._lock:
            row = self._conn.execute(
                "SELECT user_notes FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
        if not row:
            return ""
        return row["user_notes"] or ""

    # --- Folders ---

    def create_folder(self, name: str) -> str:
        with self._lock:
            folder_id = str(uuid.uuid4())
            max_pos = self._conn.execute(
                "SELECT COALESCE(MAX(position), -1) + 1 FROM folders"
            ).fetchone()[0]
            self._conn.execute(
                "INSERT INTO folders (id, name, position) VALUES (?, ?, ?)",
                (folder_id, name, max_pos),
            )
            self._conn.commit()
            return folder_id

    def list_folders(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT f.*, (SELECT COUNT(*) FROM sessions WHERE folder_id = f.id) AS session_count "
                "FROM folders f ORDER BY f.position ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def rename_folder(self, folder_id: str, name: str):
        with self._lock:
            self._conn.execute(
                "UPDATE folders SET name = ? WHERE id = ?",
                (name, folder_id),
            )
            self._conn.commit()

    def delete_folder(self, folder_id: str):
        with self._lock:
            # Move sessions out of folder before deleting
            self._conn.execute(
                "UPDATE sessions SET folder_id = NULL WHERE folder_id = ?",
                (folder_id,),
            )
            self._conn.execute("DELETE FROM folders WHERE id = ?", (folder_id,))
            self._conn.commit()

    def close(self):
        with self._lock:
            self._conn.close()

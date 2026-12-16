"""Agent-facing session queries and edits shared by the MCP server and CLI.

Everything returned here is JSON-serializable. Input bounds are enforced here
(``ValueError``) so every presentation layer applies the same limits.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from escriba.knowledge.export_worker import export_session, markdown_path_for
from escriba.mcp.errors import SessionNotFoundError
from escriba.transcribe.formats import (
    DEFAULT_SESSION_SOURCE,
    build_canonical_markdown,
    format_turn_timestamp,
    group_speaker_turns,
)

if TYPE_CHECKING:
    from escriba.app.database import Database
    from escriba.config import AppConfig

LATEST_ALIAS = "latest"
MAX_LIST_LIMIT = 100
MAX_SEARCH_LIMIT = 50
MAX_TITLE_LENGTH = 200
MAX_USER_NOTES_LENGTH = 100_000
MAX_SPEAKER_NAME_LENGTH = 100
MAX_QUERY_LENGTH = 500
ACTIVE_STATUS = "active"


def bounded_int(name: str, value: int, *, minimum: int, maximum: int) -> int:
    """Return ``value`` or raise ``ValueError`` when outside ``[minimum, maximum]``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum} (got {value})")
    return value


def _bounded_text(name: str, value: str, *, maximum: int, allow_empty: bool) -> str:
    cleaned = value.strip()
    if not cleaned and not allow_empty:
        raise ValueError(f"{name} must not be empty")
    if len(cleaned) > maximum:
        raise ValueError(f"{name} must be at most {maximum} characters")
    return cleaned


def _path_str(path: Path | None) -> str | None:
    return str(path) if path else None


def resolve_session(db: "Database", session_id: str) -> dict[str, Any]:
    """Fetch a session by id or the ``latest`` alias.

    Raises:
        SessionNotFoundError: When nothing matches.
    """
    key = (session_id or "").strip()
    session = db.get_latest_session() if key == LATEST_ALIAS else db.get_session(key)
    if not session:
        raise SessionNotFoundError(key or "(empty)")
    return session


def _speaker_map(db: "Database", session_id: str) -> dict[str, str]:
    return {row["speaker"]: row["display_name"] for row in db.list_speakers(session_id)}


def session_summary(
    db: "Database", config: "AppConfig", session: dict[str, Any]
) -> dict[str, Any]:
    """Compact session metadata for listings."""
    return {
        "id": session["id"],
        "title": session.get("name"),
        "started_at": session.get("started_at"),
        "ended_at": session.get("stopped_at"),
        "duration_seconds": session.get("duration_seconds"),
        "status": session.get("status"),
        "source": session.get("source") or DEFAULT_SESSION_SOURCE,
        "segment_count": session.get("segment_count", 0),
        "speakers": _speaker_map(db, session["id"]),
        "has_user_notes": bool((session.get("user_notes") or "").strip()),
        "markdown_path": _path_str(markdown_path_for(config, session)),
    }


def list_session_summaries(
    db: "Database",
    config: "AppConfig",
    *,
    limit: int = 20,
    since: str | None = None,
    query: str | None = None,
    status: str | None = None,
) -> list[dict[str, Any]]:
    """Newest-first session summaries (``limit`` 1..100)."""
    bounded_int("limit", limit, minimum=1, maximum=MAX_LIST_LIMIT)
    sessions = db.list_sessions_filtered(limit=limit, since=since, query=query, status=status)
    return [session_summary(db, config, s) for s in sessions]


def _transcript_entries(
    segments: list[dict[str, Any]], *, grouped_turns: bool
) -> list[dict[str, Any]]:
    if grouped_turns:
        entries = group_speaker_turns(segments)
    else:
        entries = [
            {
                "segment_id": seg.get("id"),
                "start_time": seg.get("start_time"),
                "end_time": seg.get("end_time"),
                "speaker": seg.get("speaker_display") or seg.get("speaker"),
                "text": (seg.get("text") or "").strip(),
            }
            for seg in segments
        ]
    for entry in entries:
        entry["timestamp"] = format_turn_timestamp(entry["start_time"])
    return entries


def _truncate_entries(
    entries: list[dict[str, Any]], max_chars: int
) -> tuple[list[dict[str, Any]], bool]:
    """Keep entries until their combined text reaches ``max_chars``."""
    kept: list[dict[str, Any]] = []
    remaining = max_chars
    for entry in entries:
        text = entry["text"]
        if len(text) > remaining:
            if remaining > 0:
                kept.append({**entry, "text": text[:remaining].rstrip() + "…"})
            return kept, True
        kept.append(entry)
        remaining -= len(text)
    return kept, False


def session_detail(
    db: "Database",
    config: "AppConfig",
    session_id: str,
    *,
    include_transcript: bool = True,
    grouped_turns: bool = True,
    max_chars: int | None = None,
) -> dict[str, Any]:
    """Full session metadata, notes, speakers and (optionally) transcript."""
    if max_chars is not None:
        bounded_int("max_chars", max_chars, minimum=1, maximum=10_000_000)
    session = resolve_session(db, session_id)
    detail = session_summary(db, config, session)
    detail.update(
        {
            "model": session.get("model"),
            "language": session.get("language"),
            "backend": session.get("backend"),
            "audio_path": session.get("audio_path"),
            "user_notes": session.get("user_notes") or "",
            "notes_text": session.get("notes_text") or "",
        }
    )
    if include_transcript:
        entries = _transcript_entries(db.get_segments(session["id"]), grouped_turns=grouped_turns)
        truncated = False
        if max_chars is not None:
            entries, truncated = _truncate_entries(entries, max_chars)
        detail["transcript_format"] = "turns" if grouped_turns else "segments"
        detail["transcript"] = entries
        detail["truncated"] = truncated
    return detail


def render_session_markdown(db: "Database", session_id: str) -> str:
    """Canonical Markdown v2 rendered straight from SQLite (source of truth)."""
    session = resolve_session(db, session_id)
    return build_canonical_markdown(
        session,
        db.get_segments(session["id"]),
        source=session.get("source") or DEFAULT_SESSION_SOURCE,
    )


def search_hits(
    db: "Database",
    config: "AppConfig",
    query: str,
    *,
    limit: int = 20,
    since: str | None = None,
    session_id: str | None = None,
) -> list[dict[str, Any]]:
    """Ranked FTS5 hits enriched with each session's ``markdown_path``."""
    cleaned = _bounded_text("query", query or "", maximum=MAX_QUERY_LENGTH, allow_empty=False)
    bounded_int("limit", limit, minimum=1, maximum=MAX_SEARCH_LIMIT)
    hits = db.search_fts(cleaned, limit=limit, since=since, session_id=session_id)
    paths: dict[str, str | None] = {}
    for hit in hits:
        sid = hit["session_id"]
        if sid not in paths:
            session = db.get_session(sid)
            paths[sid] = _path_str(markdown_path_for(config, session)) if session else None
        hit["markdown_path"] = paths[sid]
    return hits


def _refresh_exports(
    db: "Database", config: "AppConfig", session: dict[str, Any]
) -> str | None:
    """Re-run the unified export (Markdown + legacy store + hooks) after an edit.

    Live sessions are skipped: they export once when recording stops.
    """
    if session.get("status") == ACTIVE_STATUS:
        return None
    return _path_str(export_session(db, config, session["id"]).markdown_path)


def rename_speakers(
    db: "Database", config: "AppConfig", session_id: str, mapping: dict[str, str]
) -> dict[str, Any]:
    """Persist raw-label → display-name renames, then refresh Markdown + hooks.

    A blank display name restores the raw label.

    Raises:
        SessionNotFoundError: Unknown session.
        ValueError: Empty mapping, unknown speaker keys or overlong names.
    """
    session = resolve_session(db, session_id)
    if not mapping:
        raise ValueError("mapping must contain at least one speaker")
    known = set(_speaker_map(db, session["id"]))
    unknown = sorted(set(mapping) - known)
    if unknown:
        raise ValueError(
            f"Unknown speaker label(s) {unknown}; session speakers are {sorted(known)}"
        )
    cleaned = {
        key: _bounded_text(
            f"mapping[{key!r}]", str(name), maximum=MAX_SPEAKER_NAME_LENGTH, allow_empty=True
        )
        for key, name in mapping.items()
    }
    db.set_speaker_labels(session["id"], cleaned)
    return {
        "session_id": session["id"],
        "speakers": _speaker_map(db, session["id"]),
        "markdown_path": _refresh_exports(db, config, session),
    }


def update_session_metadata(
    db: "Database",
    config: "AppConfig",
    session_id: str,
    *,
    title: str | None = None,
    user_notes: str | None = None,
) -> dict[str, Any]:
    """Update title and/or scratchpad notes, then refresh Markdown + hooks.

    Raises:
        SessionNotFoundError: Unknown session.
        ValueError: Nothing to update, blank/overlong title or overlong notes.
    """
    if title is None and user_notes is None:
        raise ValueError("Provide title and/or user_notes")
    session = resolve_session(db, session_id)
    if title is not None:
        db.rename_session(
            session["id"],
            _bounded_text("title", title, maximum=MAX_TITLE_LENGTH, allow_empty=False),
        )
    if user_notes is not None:
        db.save_user_notes(
            session["id"],
            _bounded_text(
                "user_notes", user_notes, maximum=MAX_USER_NOTES_LENGTH, allow_empty=True
            ),
        )
    updated = resolve_session(db, session["id"])
    return {
        "session_id": updated["id"],
        "title": updated.get("name"),
        "user_notes": updated.get("user_notes") or "",
        "markdown_path": _refresh_exports(db, config, updated),
    }

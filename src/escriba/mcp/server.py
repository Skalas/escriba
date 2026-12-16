"""``escriba mcp`` — stdio MCP server exposing local sessions to AI agents.

Startup stays light: no ASR/LLM/GUI/audio modules are imported at module
level (transcription is imported lazily inside ``transcribe_audio``). stdout
carries JSON-RPC frames only, so all logging goes to stderr.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Literal

import anyio
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from escriba.app import session_views
from escriba.app.database import Database
from escriba.app.ingestion import TranscribeFn
from escriba.config import AppConfig
from escriba.mcp.errors import RecordingStateError

logger = logging.getLogger(__name__)

SERVER_NAME = "escriba"
LOCAL_API_HOST = "127.0.0.1"
RECORDING_API_TIMEOUT_SECONDS = 3.0
MCP_FILE_SOURCE = "mcp_file"
MARKDOWN_MIME = "text/markdown"
NOT_RUNNING_HINT = (
    "Start the Escriba menu bar app (`escriba app`) and retry; the MCP server "
    "never captures audio itself."
)
_READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
_LOCAL_WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)


def default_api_base_url() -> str:
    """Local Escriba HTTP API served by the menu bar app."""
    from escriba.app.server import PORT

    return f"http://{LOCAL_API_HOST}:{PORT}"


class _ServerContext:
    """Lazily opens the database/config on first use (keeps the handshake fast)."""

    def __init__(self, db: Database | None, config: AppConfig | None) -> None:
        self._db = db
        self._config = config
        self._lock = threading.Lock()

    @property
    def db(self) -> Database:
        with self._lock:
            if self._db is None:
                self._db = Database(close_stale=False)
            return self._db

    @property
    def config(self) -> AppConfig:
        with self._lock:
            if self._config is None:
                self._config = AppConfig.load()
            return self._config


class _RecordingApiClient:
    """Minimal JSON client for the menu bar app's localhost API (no proxies)."""

    def __init__(self, base_url: str) -> None:
        self._base_url = base_url.rstrip("/")
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(self, method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, dict]:
        """Return ``(status, json)``.

        Raises:
            RecordingStateError: When Escriba is not reachable.
        """
        data = json.dumps(body or {}).encode("utf-8") if method == "POST" else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        request = urllib.request.Request(
            self._base_url + path, data=data, headers=headers, method=method
        )
        try:
            with self._opener.open(request, timeout=RECORDING_API_TIMEOUT_SECONDS) as resp:
                return resp.status, _json_body(resp.read())
        except urllib.error.HTTPError as exc:
            return exc.code, _json_body(exc.read())
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RecordingStateError(
                f"Escriba is not running at {self._base_url} ({exc})"
            ) from exc


def _json_body(raw: bytes) -> dict[str, Any]:
    try:
        parsed = json.loads(raw or b"{}")
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {"data": parsed}


def _status_view(payload: dict[str, Any]) -> dict[str, Any]:
    active = bool(payload.get("is_active"))
    return {
        "ok": True,
        "state": "recording" if active else "idle",
        "session_id": payload.get("db_session_id") or payload.get("session_id"),
        "elapsed": payload.get("elapsed") or None,
        "segments_count": payload.get("segments_count", 0),
    }


def _recording_action(
    client: _RecordingApiClient, action: str, title: str | None
) -> dict[str, Any]:
    if action == "status":
        status, payload = client.call("GET", "/api/status")
        if status == 200:
            return _status_view(payload)
    elif action == "start":
        body = {"name": title} if title else {}
        status, payload = client.call("POST", "/api/recording/start", body)
    else:
        status, payload = client.call("POST", "/api/recording/stop")
    if status >= 400 or payload.get("ok") is False:
        return {
            "ok": False,
            "action": action,
            "http_status": status,
            "error": payload.get("error") or f"Escriba returned HTTP {status}",
        }
    return {"ok": True, "action": action, **payload}


def create_mcp_server(
    db: Database | None = None,
    config: AppConfig | None = None,
    *,
    api_base_url: str | None = None,
    transcribe: TranscribeFn | None = None,
) -> FastMCP:
    """Build the Escriba MCP server (injectable db/config/API/ASR for tests)."""
    ctx = _ServerContext(db, config)
    server = FastMCP(SERVER_NAME)

    @server.tool(annotations=_READ_ONLY)
    def list_sessions(
        limit: int = 20,
        since: str | None = None,
        query: str | None = None,
        status: str | None = None,
    ) -> dict[str, Any]:
        """List recorded sessions, newest first.

        Args:
            limit: Max sessions to return (1-100).
            since: Only sessions started at/after this ISO-8601 date or datetime.
            query: Filter by title words (case/accent-insensitive).
            status: Filter by status (e.g. "completed", "merged", "active").
        """
        sessions = session_views.list_session_summaries(
            ctx.db, ctx.config, limit=limit, since=since, query=query, status=status
        )
        return {"sessions": sessions, "count": len(sessions)}

    @server.tool(annotations=_READ_ONLY)
    def get_session(
        session_id: str,
        include_transcript: bool = True,
        grouped_turns: bool = True,
        max_chars: int | None = None,
    ) -> dict[str, Any]:
        """Read one session: metadata, notes, speakers and transcript.

        Args:
            session_id: Session id, or "latest" for the most recent session.
            include_transcript: Include the transcript entries.
            grouped_turns: Merge consecutive same-speaker segments into turns.
            max_chars: Truncate transcript text to this many characters.
        """
        return session_views.session_detail(
            ctx.db,
            ctx.config,
            session_id,
            include_transcript=include_transcript,
            grouped_turns=grouped_turns,
            max_chars=max_chars,
        )

    @server.tool(annotations=_READ_ONLY)
    def search_transcripts(
        query: str,
        limit: int = 20,
        since: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Full-text search across transcripts and titles (accent-insensitive).

        Args:
            query: Words to find; all must match (punctuation is matched literally).
            limit: Max hits (1-50).
            since: Only sessions started at/after this ISO-8601 date or datetime.
            session_id: Restrict to one session.
        """
        hits = session_views.search_hits(
            ctx.db, ctx.config, query, limit=limit, since=since, session_id=session_id
        )
        return {"hits": hits, "count": len(hits)}

    @server.tool(annotations=_LOCAL_WRITE)
    async def rename_speakers(session_id: str, mapping: dict[str, str]) -> dict[str, Any]:
        """Rename speaker labels (e.g. {"SPEAKER_00": "Ana"}); refreshes Markdown + hooks.

        Args:
            session_id: Session id or "latest".
            mapping: Raw speaker label -> display name; empty name restores the raw label.
        """
        db, config = ctx.db, ctx.config
        return await anyio.to_thread.run_sync(
            lambda: session_views.rename_speakers(db, config, session_id, mapping)
        )

    @server.tool(annotations=_LOCAL_WRITE)
    async def update_session_metadata(
        session_id: str,
        title: str | None = None,
        user_notes: str | None = None,
    ) -> dict[str, Any]:
        """Set a session's title and/or scratchpad notes; refreshes Markdown + hooks.

        Args:
            session_id: Session id or "latest".
            title: New title (1-200 chars).
            user_notes: Replacement scratchpad notes (rendered under "## Scratchpad").
        """
        db, config = ctx.db, ctx.config
        return await anyio.to_thread.run_sync(
            lambda: session_views.update_session_metadata(
                db, config, session_id, title=title, user_notes=user_notes
            )
        )

    @server.tool(annotations=ToolAnnotations(openWorldHint=False))
    def recording_control(
        action: Literal["status", "start", "stop"],
        title: str | None = None,
    ) -> dict[str, Any]:
        """Query or control live recording in the running Escriba app.

        Args:
            action: "status", "start" or "stop".
            title: Optional session title when starting.
        """
        client = _RecordingApiClient(api_base_url or default_api_base_url())
        try:
            return _recording_action(client, action, title)
        except RecordingStateError as exc:
            return {"ok": False, "action": action, "error": str(exc), "hint": NOT_RUNNING_HINT}

    @server.tool(annotations=_LOCAL_WRITE)
    async def transcribe_audio(
        file_path: str,
        title: str | None = None,
        language: str | None = None,
    ) -> dict[str, Any]:
        """Transcribe a local audio file on-device and save it as a session.

        Args:
            file_path: Absolute path to a .wav/.mp3/.m4a/.flac/.aac/.ogg/.mp4 file.
            title: Session title (defaults to the file name).
            language: Language code override (e.g. "es", "en").
        """
        from escriba.app.ingestion import ingest_audio_file

        db, config = ctx.db, ctx.config

        def run() -> dict[str, Any]:
            return ingest_audio_file(
                Path(file_path),
                db=db,
                config=config,
                source=MCP_FILE_SOURCE,
                title=title,
                language=language,
                transcribe=transcribe,
            )

        return await anyio.to_thread.run_sync(run)

    @server.resource(
        "escriba://sessions/latest",
        name="latest_session",
        description="Canonical Markdown of the most recent session.",
        mime_type=MARKDOWN_MIME,
    )
    def latest_session_markdown() -> str:
        return session_views.render_session_markdown(ctx.db, session_views.LATEST_ALIAS)

    @server.resource(
        "escriba://sessions/{session_id}",
        name="session",
        description="Canonical Markdown of one session.",
        mime_type=MARKDOWN_MIME,
    )
    def session_markdown(session_id: str) -> str:
        return session_views.render_session_markdown(ctx.db, session_id)

    return server


def run_mcp_stdio() -> None:
    """Serve MCP over stdio; logs go to stderr so stdout stays JSON-RPC only."""
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    create_mcp_server().run("stdio")

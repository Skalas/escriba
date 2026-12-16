"""MCP server contract: 7 tools, 2 resources, recording bridge, lazy startup."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import struct
import subprocess
import sys
import time
import wave
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from escriba.app.database import Database
from escriba.app.server import AppState, start_server
from escriba.config import AppConfig, OutputConfig
from escriba.mcp.server import create_mcp_server

EXPECTED_TOOLS = {
    "list_sessions",
    "get_session",
    "search_transcripts",
    "rename_speakers",
    "update_session_metadata",
    "recording_control",
    "transcribe_audio",
}
HEAVY_MODULES = ("mlx", "mlx_audio", "mlx_lm", "faster_whisper", "rumps", "webview", "sounddevice")
REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def db(tmp_path: Path) -> Iterator[Database]:
    database = Database(tmp_path / "mcp.db")
    yield database
    database.close()


@pytest.fixture
def config(tmp_path: Path) -> AppConfig:
    return AppConfig(output=OutputConfig(markdown_dir=str(tmp_path / "md")))


def _completed(db: Database, name: str, segments: list[dict], started_at: str) -> str:
    sid = db.create_session(name=name)
    db.add_segments(sid, segments)
    db.stop_session(sid)
    db._conn.execute("UPDATE sessions SET started_at = ? WHERE id = ?", (started_at, sid))
    db._conn.commit()
    return sid


@pytest.fixture
def sessions(db: Database) -> dict[str, str]:
    older = _completed(
        db,
        "Revisión de presupuesto",
        [{"start": 0.0, "end": 2.0, "text": "El presupuesto anual", "speaker": "SPEAKER_00"}],
        "2026-01-10T10:00:00+00:00",
    )
    latest = _completed(
        db,
        "Arquitectura RFC",
        [
            {"start": 0.0, "end": 2.0, "text": "Una reunión sobre la arquitectura", "speaker": "SPEAKER_00"},
            {"start": 3.0, "end": 5.0, "text": "del RFC v2.", "speaker": "SPEAKER_00"},
            {"start": 6.0, "end": 8.0, "text": "Git es innegociable.", "speaker": "SPEAKER_01"},
        ],
        "2026-02-10T10:00:00+00:00",
    )
    return {"older": older, "latest": latest}


@pytest.fixture
def server(db: Database, config: AppConfig) -> FastMCP:
    return create_mcp_server(db, config, api_base_url="http://127.0.0.1:9")


def call(server: FastMCP, name: str, args: dict[str, Any]) -> dict[str, Any]:
    result = asyncio.run(server.call_tool(name, args))
    assert isinstance(result, tuple), result
    return result[1]


def read(server: FastMCP, uri: str) -> str:
    contents = list(asyncio.run(server.read_resource(uri)))
    assert len(contents) == 1
    assert contents[0].mime_type == "text/markdown"
    return str(contents[0].content)


# --- catalog ------------------------------------------------------------------


def test_tool_and_resource_catalog(server: FastMCP) -> None:
    tools = {t.name: t for t in asyncio.run(server.list_tools())}
    assert set(tools) == EXPECTED_TOOLS
    assert tools["list_sessions"].annotations.readOnlyHint is True
    assert tools["recording_control"].inputSchema["properties"]["action"]["enum"] == [
        "status",
        "start",
        "stop",
    ]
    resources = [str(r.uri) for r in asyncio.run(server.list_resources())]
    templates = [t.uriTemplate for t in asyncio.run(server.list_resource_templates())]
    assert resources == ["escriba://sessions/latest"]
    assert templates == ["escriba://sessions/{session_id}"]


# --- read tools -----------------------------------------------------------------


def test_list_sessions_filters_and_shape(server: FastMCP, sessions: dict[str, str]) -> None:
    result = call(server, "list_sessions", {})
    assert result["count"] == 2
    first = result["sessions"][0]
    assert first["id"] == sessions["latest"]
    assert first["segment_count"] == 3
    assert first["speakers"] == {"SPEAKER_00": "SPEAKER_00", "SPEAKER_01": "SPEAKER_01"}
    assert set(first) >= {"title", "started_at", "duration_seconds", "status", "has_user_notes", "markdown_path"}
    assert [s["id"] for s in call(server, "list_sessions", {"since": "2026-02-01"})["sessions"]] == [
        sessions["latest"]
    ]
    assert [s["id"] for s in call(server, "list_sessions", {"query": "revision"})["sessions"]] == [
        sessions["older"]
    ]
    assert call(server, "list_sessions", {"limit": 1})["count"] == 1


@pytest.mark.parametrize(
    ("tool", "args", "message"),
    [
        ("list_sessions", {"limit": 0}, "limit must be between 1 and 100"),
        ("list_sessions", {"limit": 101}, "limit must be between 1 and 100"),
        ("list_sessions", {"since": "yesterday"}, "ISO-8601"),
        ("search_transcripts", {"query": "x", "limit": 51}, "limit must be between 1 and 50"),
        ("search_transcripts", {"query": "   "}, "query must not be empty"),
        ("get_session", {"session_id": "latest", "max_chars": 0}, "max_chars must be between"),
        ("get_session", {"session_id": "missing"}, "Session not found: missing"),
    ],
)
def test_input_bounds_are_validated(
    server: FastMCP, sessions: dict[str, str], tool: str, args: dict, message: str
) -> None:
    with pytest.raises(ToolError, match=message):
        call(server, tool, args)


def test_get_session_latest_alias_with_grouped_turns(server: FastMCP, sessions: dict[str, str]) -> None:
    result = call(server, "get_session", {"session_id": "latest"})
    assert result["id"] == sessions["latest"]
    assert result["transcript_format"] == "turns"
    assert [(t["speaker"], t["text"], t["timestamp"]) for t in result["transcript"]] == [
        ("SPEAKER_00", "Una reunión sobre la arquitectura del RFC v2.", "00:00"),
        ("SPEAKER_01", "Git es innegociable.", "00:06"),
    ]
    assert result["truncated"] is False


def test_get_session_raw_segments_and_truncation(server: FastMCP, sessions: dict[str, str]) -> None:
    raw = call(server, "get_session", {"session_id": sessions["latest"], "grouped_turns": False})
    assert raw["transcript_format"] == "segments"
    assert len(raw["transcript"]) == 3
    assert all(seg["segment_id"] for seg in raw["transcript"])

    cut = call(server, "get_session", {"session_id": "latest", "max_chars": 10})
    assert cut["truncated"] is True
    assert sum(len(t["text"]) for t in cut["transcript"]) <= 11

    meta = call(server, "get_session", {"session_id": "latest", "include_transcript": False})
    assert "transcript" not in meta and meta["title"] == "Arquitectura RFC"


def test_search_transcripts_accent_insensitive_with_markdown_path(
    server: FastMCP, sessions: dict[str, str], db: Database, config: AppConfig
) -> None:
    call(server, "update_session_metadata", {"session_id": sessions["latest"], "user_notes": "nota"})
    result = call(server, "search_transcripts", {"query": "reunion arquitectura"})
    assert result["count"] == 1
    hit = result["hits"][0]
    assert hit["session_id"] == sessions["latest"]
    assert hit["session_title"] == "Arquitectura RFC"
    assert hit["speaker"] == "SPEAKER_00"
    assert "**reunión**" in hit["snippet"]
    assert hit["markdown_path"] and Path(hit["markdown_path"]).is_file()
    scoped = call(server, "search_transcripts", {"query": "presupuesto", "session_id": sessions["latest"]})
    assert scoped["count"] == 0


# --- write tools ----------------------------------------------------------------


def test_rename_speakers_persists_and_regenerates_markdown(
    server: FastMCP, sessions: dict[str, str], db: Database, tmp_path: Path
) -> None:
    result = call(
        server,
        "rename_speakers",
        {"session_id": "latest", "mapping": {"SPEAKER_00": "Miguel Escalante", "SPEAKER_01": "Carlos Méndez"}},
    )
    assert result["speakers"] == {"SPEAKER_00": "Miguel Escalante", "SPEAKER_01": "Carlos Méndez"}
    assert db.get_speaker_labels(sessions["latest"]) == result["speakers"]
    md = Path(result["markdown_path"]).read_text(encoding="utf-8")
    assert '"SPEAKER_00": "Miguel Escalante"' in md
    assert "### Carlos Méndez (00:06)" in md
    assert list((tmp_path / "md").glob("*.md")) == [Path(result["markdown_path"])]

    cleared = call(server, "rename_speakers", {"session_id": "latest", "mapping": {"SPEAKER_01": ""}})
    assert cleared["speakers"]["SPEAKER_01"] == "SPEAKER_01"


def test_rename_speakers_rejects_unknown_labels(server: FastMCP, sessions: dict[str, str], db: Database) -> None:
    with pytest.raises(ToolError, match="Unknown speaker label"):
        call(server, "rename_speakers", {"session_id": "latest", "mapping": {"SPEAKER_09": "X"}})
    with pytest.raises(ToolError, match="at least one speaker"):
        call(server, "rename_speakers", {"session_id": "latest", "mapping": {}})
    assert db.get_speaker_labels(sessions["latest"]) == {}


def test_update_session_metadata_regenerates_markdown(
    server: FastMCP, sessions: dict[str, str], db: Database, tmp_path: Path
) -> None:
    first = call(server, "update_session_metadata", {"session_id": "latest", "user_notes": "- decidir Git"})
    result = call(
        server, "update_session_metadata", {"session_id": sessions["latest"], "title": "Decisión: Git vs SQL"}
    )
    assert result["title"] == "Decisión: Git vs SQL"
    assert db.get_session(sessions["latest"])["user_notes"] == "- decidir Git"
    path = Path(result["markdown_path"])
    assert path.name.endswith(f"_decision-git-vs-sql_{sessions['latest'][:8]}.md")
    assert not Path(first["markdown_path"]).exists()
    content = path.read_text(encoding="utf-8")
    assert "## Scratchpad\n\n- decidir Git" in content
    assert 'title: "Decisión: Git vs SQL"' in content


def test_update_session_metadata_validation(server: FastMCP, sessions: dict[str, str]) -> None:
    with pytest.raises(ToolError, match="Provide title and/or user_notes"):
        call(server, "update_session_metadata", {"session_id": "latest"})
    with pytest.raises(ToolError, match="title must not be empty"):
        call(server, "update_session_metadata", {"session_id": "latest", "title": "  "})
    with pytest.raises(ToolError, match="at most 200"):
        call(server, "update_session_metadata", {"session_id": "latest", "title": "x" * 201})


def test_active_session_edit_does_not_write_markdown(
    server: FastMCP, db: Database, tmp_path: Path
) -> None:
    sid = db.create_session(name="Live")
    result = call(server, "update_session_metadata", {"session_id": sid, "title": "Live call"})
    assert result["markdown_path"] is None
    assert not (tmp_path / "md").exists()


def _write_wav(path: Path) -> Path:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<16000h", *([0] * 16000)))
    return path


def test_transcribe_audio_delegates_to_ingestion(db: Database, config: AppConfig, tmp_path: Path) -> None:
    def fake_transcribe(wav: Path, cfg: AppConfig) -> list[dict]:
        return [{"start": 0.0, "end": 1.0, "text": "nota de voz", "speaker": None}]

    server = create_mcp_server(db, config, transcribe=fake_transcribe)
    audio = _write_wav(tmp_path / "memo.wav")
    result = call(server, "transcribe_audio", {"file_path": str(audio), "title": "Memo", "language": "es"})
    assert result["segment_count"] == 1
    assert result["title"] == "Memo"
    session = db.get_session(result["session_id"])
    assert session["source"] == "mcp_file"
    assert session["language"] == "es"
    assert 'source: "mcp_file"' in Path(result["markdown_path"]).read_text(encoding="utf-8")

    text_file = tmp_path / "x.txt"
    text_file.write_text("not audio")
    with pytest.raises(ToolError, match="unsupported extension"):
        call(server, "transcribe_audio", {"file_path": str(text_file)})


# --- resources ------------------------------------------------------------------


def test_resources_render_canonical_markdown(server: FastMCP, sessions: dict[str, str]) -> None:
    latest = read(server, "escriba://sessions/latest")
    assert latest.startswith("---\nschema_version: 2\n")
    assert f'session_id: "{sessions["latest"]}"' in latest
    older = read(server, f"escriba://sessions/{sessions['older']}")
    assert "# Revisión de presupuesto" in older
    with pytest.raises(ValueError, match="Session not found"):
        read(server, "escriba://sessions/does-not-exist")


# --- recording_control ------------------------------------------------------------


@pytest.fixture
def escriba_api(db: Database) -> Iterator[tuple[str, AppState]]:
    state = AppState(AppConfig(), db)
    http_server = start_server(state, port=0)
    try:
        yield f"http://127.0.0.1:{http_server.server_address[1]}", state
    finally:
        http_server.shutdown()
        http_server.server_close()


def test_recording_control_status_and_stop_against_real_api(
    db: Database, config: AppConfig, escriba_api: tuple[str, AppState]
) -> None:
    base_url, _state = escriba_api
    server = create_mcp_server(db, config, api_base_url=base_url)
    status = call(server, "recording_control", {"action": "status"})
    assert status == {"ok": True, "state": "idle", "session_id": None, "elapsed": None, "segments_count": 0}
    stop = call(server, "recording_control", {"action": "stop"})
    assert stop["ok"] is False
    assert stop["http_status"] == 409
    assert stop["error"] == "Not recording"


def test_recording_control_start_passes_mutation_guard(
    db: Database, config: AppConfig, escriba_api: tuple[str, AppState]
) -> None:
    base_url, state = escriba_api
    server = create_mcp_server(db, config, api_base_url=base_url)
    with patch.object(
        AppState, "try_start_recording", return_value=({"ok": True, "session_id": "s-1"}, 200)
    ) as start:
        result = call(server, "recording_control", {"action": "start", "title": "Weekly"})
    assert result == {"ok": True, "action": "start", "session_id": "s-1"}
    start.assert_called_once_with(session_name="Weekly")


def _unused_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_recording_control_reports_unreachable_daemon(db: Database, config: AppConfig) -> None:
    server = create_mcp_server(db, config, api_base_url=f"http://127.0.0.1:{_unused_port()}")
    started = time.monotonic()
    result = call(server, "recording_control", {"action": "status"})
    assert time.monotonic() - started < 5.0
    assert result["ok"] is False
    assert "not running" in result["error"]
    assert "escriba app" in result["hint"]


# --- protocol + startup isolation ----------------------------------------------------


def test_in_memory_client_round_trip(server: FastMCP, sessions: dict[str, str]) -> None:
    from mcp.shared.memory import create_connected_server_and_client_session

    async def scenario() -> tuple[set[str], dict, bool, str]:
        async with create_connected_server_and_client_session(server._mcp_server) as client:
            tools = {t.name for t in (await client.list_tools()).tools}
            ok = await client.call_tool("get_session", {"session_id": "latest", "include_transcript": False})
            bad = await client.call_tool("get_session", {"session_id": "nope"})
            return tools, ok.structuredContent or {}, bad.isError, bad.content[0].text  # type: ignore[union-attr]

    tools, ok, is_error, message = asyncio.run(scenario())
    assert tools == EXPECTED_TOOLS
    assert ok["id"] == sessions["latest"]
    assert is_error is True
    assert "Session not found: nope" in message


def _clean_env(tmp_path: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "VIRTUAL_ENV"}}
    env["ESCRIBA_CONFIG"] = str(tmp_path / "missing.toml")
    return env


def test_mcp_import_does_not_load_heavy_modules(tmp_path: Path) -> None:
    probe = (
        "import json, sys, time\n"
        "t = time.perf_counter()\n"
        "import escriba.mcp.server, escriba.cli\n"
        "escriba.mcp.server.create_mcp_server()\n"
        "elapsed = time.perf_counter() - t\n"
        f"heavy = [m for m in {HEAVY_MODULES!r} if m in sys.modules]\n"
        "print(json.dumps({'heavy': heavy, 'elapsed': elapsed}))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=tmp_path,
        env=_clean_env(tmp_path),
        check=True,
    )
    report = json.loads(completed.stdout.strip().splitlines()[-1])
    assert report["heavy"] == []
    assert report["elapsed"] < 5.0


def test_escriba_mcp_stdio_handshake(tmp_path: Path) -> None:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "escriba.cli", "mcp"],
        env=_clean_env(tmp_path),
        cwd=str(tmp_path),
    )

    async def handshake() -> set[str]:
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as client:
                await asyncio.wait_for(client.initialize(), timeout=30)
                return {t.name for t in (await client.list_tools()).tools}

    assert asyncio.run(handshake()) == EXPECTED_TOOLS


# --- multi-process safety -----------------------------------------------------


def test_agent_process_never_closes_live_recording(tmp_path: Path, config: AppConfig) -> None:
    path = tmp_path / "shared.db"
    menubar_db = Database(path)
    live = menubar_db.create_session(name="Live call")
    menubar_db.add_segments(live, [{"start": 0.0, "end": 1.0, "text": "en vivo", "speaker": None}])

    agent_db = Database(path, close_stale=False)
    try:
        server = create_mcp_server(agent_db, config)
        assert call(server, "list_sessions", {})["sessions"][0]["status"] == "active"
        assert call(server, "get_session", {"session_id": live})["status"] == "active"
        assert call(server, "search_transcripts", {"query": "vivo"})["count"] == 1
        assert menubar_db.get_session(live)["status"] == "active"
    finally:
        agent_db.close()
        menubar_db.close()


def test_default_open_still_closes_stale_sessions(tmp_path: Path) -> None:
    path = tmp_path / "crash.db"
    crashed = Database(path)
    sid = crashed.create_session(name="Crashed")
    crashed.close()
    reopened = Database(path)
    try:
        assert reopened.get_session(sid)["status"] == "completed"
    finally:
        reopened.close()


def test_mcp_and_cli_open_database_without_closing_stale(monkeypatch: pytest.MonkeyPatch) -> None:
    import escriba.cli as cli_mod
    import escriba.mcp.server as server_mod

    opened: list[dict[str, Any]] = []

    class RecordingDatabase:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            opened.append(kwargs)

    monkeypatch.setattr(server_mod, "Database", RecordingDatabase)
    monkeypatch.setattr(cli_mod, "Database", RecordingDatabase)
    server_mod._ServerContext(None, AppConfig()).db
    cli_mod._open_db()
    assert opened == [{"close_stale": False}, {"close_stale": False}]


def test_mcp_edit_refreshes_hooks_with_markdown_path(
    server: FastMCP, sessions: dict[str, str]
) -> None:
    with patch("escriba.knowledge.export_worker.run_session_hooks", return_value=True) as hooks:
        result = call(server, "update_session_metadata", {"session_id": "latest", "title": "Nuevo"})
    hooks.assert_called_once()
    assert hooks.call_args.kwargs["markdown_path"] == Path(result["markdown_path"])

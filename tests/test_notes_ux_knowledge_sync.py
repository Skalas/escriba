"""Sprint: notes UX, canonical session identity, and knowledge-store sync."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import escriba.app.session as session_module
from escriba.app.database import MERGED_NOTES_SEPARATOR, Database
from escriba.app.server import AppState
from escriba.app.session import NOTES_MAX_TOKENS, TranscriptionSession
from escriba.config import AppConfig, KnowledgeStoreConfig, KnowledgeStoreScriptConfig
from escriba.knowledge.export_worker import run_knowledge_store_export
from escriba.knowledge.local_markdown import LocalMarkdownAdapter
from escriba.transcribe.formats import (
    build_session_export_markdown,
    build_session_export_txt,
)

@pytest.fixture
def app_state(tmp_path: Path) -> AppState:
    return AppState(config=AppConfig(), db=Database(tmp_path / "notes-ux-app.db"))

@pytest.fixture
def db(tmp_path: Path) -> Database:
    database = Database(tmp_path / "sprint.db")
    yield database
    database.close()

def _completed_session(db: Database, name: str, text: str = "hello") -> str:
    sid = db.create_session(name=name)
    db.add_segments(sid, [{"start": 0.0, "end": 1.0, "text": text, "speaker": "S0"}])
    db.stop_session(sid)
    return sid

# --- 1. Canonical session identity -------------------------------------------

def test_get_status_returns_db_session_id_as_canonical(db: Database) -> None:
    sess = TranscriptionSession(AppConfig(), database=db)
    sess.session_id = "20260101_120000"
    sess.db_session_id = "db-uuid"

    status = sess.get_status()

    assert status["session_id"] == "db-uuid"
    assert status["db_session_id"] == "db-uuid"

def test_get_status_falls_back_to_timestamp_id_without_db_row() -> None:
    sess = TranscriptionSession(AppConfig())
    sess.session_id = "20260101_120000"

    assert sess.get_status()["session_id"] == "20260101_120000"
    assert sess.get_status()["db_session_id"] is None

def test_try_start_recording_returns_canonical_session_id(app_state: AppState) -> None:
    class StartedSession:
        canonical_session_id = "db-uuid"

        def __init__(self, config, database=None):
            self.is_active = False
            self.error = None

        def start(self) -> None:
            self.is_active = True

    with patch("escriba.app.session.TranscriptionSession", StartedSession):
        payload, status = app_state.try_start_recording()

    assert status == 200
    assert payload == {"ok": True, "status": "started", "session_id": "db-uuid"}

def test_menubar_auto_start_tracks_canonical_id() -> None:
    source = (
        Path(__file__).parent.parent / "src" / "escriba" / "app" / "menubar.py"
    ).read_text(encoding="utf-8")
    assert "session.session_id" not in source
    assert source.count("canonical_session_id") == 2

# --- 2. Notes state ----------------------------------------------------------

def test_generate_notes_returns_accumulated_notes(db: Database) -> None:
    sid = db.create_session(name="Live")
    db.save_notes(sid, "Earlier notes")
    sess = TranscriptionSession(AppConfig(), database=db)
    sess.db_session_id = sid
    sess.transcriber = MagicMock()
    sess.transcriber.get_full_transcript.return_value = "Transcript"

    with patch.object(
        session_module, "_generate_custom_notes", return_value="New notes"
    ):
        result = sess.generate_notes(prompt="Summarize")

    assert result is not None
    assert result["ok"] is True
    assert result["latest_notes"] == "New notes"
    assert "Earlier notes" in result["notes"]
    assert "New notes" in result["notes"]

def test_generate_notes_reexports_finished_session_only(db: Database) -> None:
    sid = db.create_session(name="Live")
    sess = TranscriptionSession(AppConfig(), database=db)
    sess.db_session_id = sid
    sess.transcriber = MagicMock()
    sess.transcriber.get_full_transcript.return_value = "Transcript"

    with (
        patch.object(session_module, "_generate_custom_notes", return_value="n"),
        patch.object(sess, "_schedule_knowledge_store_export") as schedule,
    ):
        sess.is_active = True
        sess.generate_notes(prompt="p")
        schedule.assert_not_called()
        sess.is_active = False
        sess.generate_notes(prompt="p")
        schedule.assert_called_once()

# --- 3. Claude max_tokens ----------------------------------------------------

def test_custom_notes_pass_notes_budget_to_claude() -> None:
    with (
        patch(
            "escriba.summarize.llm_summary.resolve_provider_and_model",
            return_value=("claude", "claude-test"),
        ),
        patch(
            "escriba.summarize.llm_summary._call_llm_claude", return_value="notes"
        ) as call_claude,
    ):
        result = session_module._generate_custom_notes("transcript", "prompt", "claude")

    assert result == "notes"
    assert call_claude.call_args.kwargs["max_tokens"] == NOTES_MAX_TOKENS == 4096

# --- 4. Dashboard / operations -----------------------------------------------

def test_merge_preserves_notes_and_speaker_labels(db: Database) -> None:
    first = _completed_session(db, "First")
    second = _completed_session(db, "Second")
    db.save_user_notes(first, "mine 1")
    db.save_notes(first, "ai 1")
    db.save_user_notes(second, "mine 2")
    db.set_speaker_label(first, "S0", "Alice")
    db.set_speaker_label(second, "S0", "Bob")
    db.set_speaker_label(second, "S1", "Carol")

    merged_id, _ = db.merge_sessions([second, first], "Merged")
    merged = db.get_session(merged_id)

    assert merged["user_notes"] == f"mine 1{MERGED_NOTES_SEPARATOR}mine 2"
    assert merged["notes_text"] == "ai 1"
    assert db.get_speaker_labels(merged_id) == {"S0": "Alice", "S1": "Carol"}

# --- 5. Knowledge-store export ----------------------------------------------

def test_exports_include_user_notes_before_ai_notes() -> None:
    session = {"name": "S", "user_notes": "mine", "notes_text": "ai"}
    md = build_session_export_markdown(session, [])
    txt = build_session_export_txt(session, [])

    assert md.index("## User Notes") < md.index("## Notes") < md.index("## Transcript")
    assert txt.index("User Notes") < txt.index("\nNotes\n") < txt.index("Transcript")
    assert "## User Notes" not in build_session_export_markdown({"name": "S"}, [])

def test_export_worker_skips_empty_sessions(db: Database) -> None:
    sid = db.create_session(name="Empty")
    adapter = MagicMock()
    with patch("escriba.knowledge.factory.get_knowledge_store", return_value=adapter):
        assert run_knowledge_store_export(db, sid, AppConfig()) is True
    adapter.export.assert_not_called()

def test_export_worker_exports_notes_only_session(db: Database) -> None:
    sid = db.create_session(name="Notes only")
    db.save_user_notes(sid, "jotted")
    adapter = MagicMock()
    with patch("escriba.knowledge.factory.get_markdown_adapter", return_value=adapter):
        assert run_knowledge_store_export(db, sid, AppConfig()) is True
    adapter.write.assert_called_once()

def test_export_worker_runs_non_markdown_legacy_store(db: Database) -> None:
    sid = db.create_session(name="Notes only")
    db.save_user_notes(sid, "jotted")
    adapter = MagicMock()
    cfg = AppConfig(
        knowledge_store=KnowledgeStoreConfig(
            provider="custom-script",
            custom_script=KnowledgeStoreScriptConfig(path="hook.sh"),
        )
    )
    with patch("escriba.knowledge.factory.get_knowledge_store", return_value=adapter):
        assert run_knowledge_store_export(db, sid, cfg) is True
    adapter.export.assert_called_once()
    assert adapter.export.call_args.kwargs["markdown_path"] is not None

def test_local_markdown_removes_stale_export_on_rename(tmp_path: Path) -> None:
    adapter = LocalMarkdownAdapter(output_dir=str(tmp_path))
    session = {"id": "abcdef12-0000", "name": "Session 2026-01-01"}
    unrelated = tmp_path / "Other_99999999.md"
    unrelated.write_text("keep")

    legacy_name = tmp_path / "Session 2026-01-01_abcdef12.md"
    legacy_name.write_text("pre-v2 export")

    adapter.export(session, None, None, [])
    adapter.export({**session, "name": "Planning"}, None, None, [])

    assert sorted(p.name for p in tmp_path.glob("*.md")) == [
        "Other_99999999.md",
        "planning_abcdef12.md",
    ]

def test_stop_exports_after_title_refinement(db: Database) -> None:
    sess = TranscriptionSession(AppConfig(), database=db)
    sess.db_session_id = db.create_session(name="s")
    sess.is_active = True
    calls: list[str] = []
    with (
        patch.object(sess, "_join_process_thread", return_value=True),
        patch.object(sess, "_flush_buffer"),
        patch.object(sess, "_close_audio_file"),
        patch.object(sess, "_export"),
        patch.object(sess, "_refine_title", side_effect=lambda: calls.append("refine")),
        patch.object(
            sess,
            "_schedule_knowledge_store_export",
            side_effect=lambda: calls.append("export"),
        ),
    ):
        sess.stop()
    assert calls == ["refine", "export"]


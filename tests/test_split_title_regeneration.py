"""Tests for post-split session title regeneration (strand A / T1–T4)."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from escriba.app.database import Database
from escriba.app.session_titles import (
    regenerate_session_title,
    strip_part_suffix,
    title_result_to_dict,
)
from escriba.config import AppConfig
from tests.test_database import _add_segments, _seed_completed_session

def _session_name(db: Database, session_id: str) -> str:
    """Return session name, asserting the row exists (for mypy)."""
    session = db.get_session(session_id)
    assert session is not None
    return str(session["name"])

@pytest.fixture
def auto_name_config(tmp_path: Path) -> AppConfig:
    cfg_path = tmp_path / "escriba.toml"
    cfg_path.write_text(
        """
[audio]
audio_source = "mic"
sample_rate = 16000
channels = 1

[streaming]
backend = "mlx-whisper"
model_size = "tiny"
chunk_duration = 0.5
summary_model = "gemini"

[auto_name]
enabled = true
min_segments = 1
max_snippet_words = 500
""".strip(),
        encoding="utf-8",
    )
    return AppConfig.load(cfg_path)

@pytest.fixture
def db(tmp_path: Path) -> Database:
    database = Database(tmp_path / "split-title.db")
    yield database
    database.close()

def test_strip_part_suffix_removes_nested_part_label() -> None:
    assert strip_part_suffix("Weekly sync (part 1)") == "Weekly sync"
    assert strip_part_suffix("Weekly sync (part 2)") == "Weekly sync"

def test_regenerate_session_title_success(db: Database, auto_name_config: AppConfig) -> None:
    session_id = _seed_completed_session(db, name="Meeting (part 1)")
    _add_segments(
        db,
        session_id,
        [(0.0, "We reviewed the quarterly roadmap"), (5.0, "Budget is on track")],
    )

    result = regenerate_session_title(
        db,
        session_id,
        auto_name_config,
        generate_title=lambda _snippet, **_kwargs: "Quarterly Roadmap Review",
    )

    assert result.ok is True
    assert result.title == "Quarterly Roadmap Review"
    assert _session_name(db, session_id) == "Quarterly Roadmap Review"

def test_regenerate_session_title_failure_keeps_part_name(
    db: Database,
    auto_name_config: AppConfig,
    caplog: pytest.LogCaptureFixture,
) -> None:
    session_id = _seed_completed_session(db, name="Meeting (part 2)")
    _add_segments(db, session_id, [(0.0, "Follow-up on hiring plan")])

    with caplog.at_level(logging.WARNING):
        result = regenerate_session_title(
            db,
            session_id,
            auto_name_config,
            generate_title=lambda _snippet, **_kwargs: None,
        )

    assert result.ok is False
    assert result.reason == "generation_empty"
    assert _session_name(db, session_id) == "Meeting (part 2)"
    assert any("returned no title" in record.message for record in caplog.records)

def test_regenerate_session_title_disabled_skips_rename(
    db: Database,
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "disabled-auto-name.toml"
    cfg_path.write_text(
        """
[audio]
audio_source = "mic"
sample_rate = 16000
channels = 1

[streaming]
backend = "mlx-whisper"
model_size = "tiny"
chunk_duration = 0.5
summary_model = "gemini"

[auto_name]
enabled = false
""".strip(),
        encoding="utf-8",
    )
    config = AppConfig.load(cfg_path)
    session_id = _seed_completed_session(db, name="Meeting (part 1)")
    _add_segments(db, session_id, [(0.0, "Hello world")])

    result = regenerate_session_title(db, session_id, config)

    assert result.ok is False
    assert result.reason == "auto_name_disabled"
    assert _session_name(db, session_id) == "Meeting (part 1)"

def test_regenerate_session_title_rename_failure_returns_structured_result(
    db: Database,
    auto_name_config: AppConfig,
    caplog: pytest.LogCaptureFixture,
) -> None:
    session_id = _seed_completed_session(db, name="Meeting (part 1)")
    _add_segments(db, session_id, [(0.0, "Budget review")])

    db.rename_session = MagicMock(side_effect=sqlite3.OperationalError("locked"))  # type: ignore[method-assign]

    with caplog.at_level(logging.WARNING):
        result = regenerate_session_title(
            db,
            session_id,
            auto_name_config,
            generate_title=lambda _snippet, **_kwargs: "Budget Review",
        )

    assert result.ok is False
    assert result.reason == "rename_failed"
    assert _session_name(db, session_id) == "Meeting (part 1)"
    assert any("rename failed" in record.message.lower() for record in caplog.records)

def test_title_result_to_dict_includes_reason() -> None:
    from escriba.app.session_titles import TitleRegenerationResult

    payload = title_result_to_dict(
        TitleRegenerationResult("sid", ok=False, reason="generation_error")
    )
    assert payload == {"ok": False, "reason": "generation_error"}

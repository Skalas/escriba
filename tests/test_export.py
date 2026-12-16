"""Tests for in-browser session export content builders."""

from __future__ import annotations

from pathlib import Path

from escriba.app.formats import unique_export_path
from escriba.transcribe.formats import (
    build_session_export_markdown,
    build_session_export_txt,
    format_export_timestamp,
)

SAMPLE_SESSION: dict = {
    "name": "Team Sync",
    "started_at": "2026-03-01T10:00:00+00:00",
    "duration_seconds": 125.0,
    "notes_text": "Key decisions made.",
}

SAMPLE_SEGMENTS: list[dict] = [
    {
        "id": 1,
        "start_time": 5.0,
        "text": "Hello everyone",
        "speaker": "SPEAKER_00",
        "speaker_display": "Alice",
    },
    {
        "id": 2,
        "start_time": 65.0,
        "text": "Thanks",
        "speaker": "SPEAKER_01",
        "speaker_display": "Bob",
    },
    {
        "id": 3,
        "start_time": 90.0,
        "text": "No speaker here",
        "speaker": None,
    },
]

EXPECTED_MARKDOWN = "\n".join(
    [
        "# Team Sync",
        "",
        "**Date:** 2026-03-01T10:00:00+00:00",
        "**Duration:** 00:02:05",
        "",
        "## Notes",
        "",
        "Key decisions made.",
        "",
        "## Transcript",
        "",
        '<a id="seg-1"></a>[00:00:05] **Alice**: Hello everyone',
        '<a id="seg-2"></a>[00:01:05] **Bob**: Thanks',
        '<a id="seg-3"></a>[00:01:30] No speaker here',
    ]
)

def test_format_export_timestamp() -> None:
    """Timestamps render as zero-padded HH:MM:SS."""
    assert format_export_timestamp(3661) == "01:01:01"
    assert format_export_timestamp(5) == "00:00:05"

def test_build_session_export_markdown_includes_title_and_transcript() -> None:
    """Markdown export contains title, metadata, and formatted transcript lines."""
    content = build_session_export_markdown(SAMPLE_SESSION, SAMPLE_SEGMENTS)
    assert content == EXPECTED_MARKDOWN

def test_build_session_export_markdown_uses_speaker_display() -> None:
    """Renamed speakers appear in bold on transcript lines."""
    content = build_session_export_markdown(SAMPLE_SESSION, SAMPLE_SEGMENTS)
    assert "**Alice**: Hello everyone" in content
    assert "**Bob**: Thanks" in content
    assert "SPEAKER_00" not in content

def test_build_session_export_markdown_includes_notes_when_present() -> None:
    """Notes section is included when notes_text is set."""
    content = build_session_export_markdown(SAMPLE_SESSION, SAMPLE_SEGMENTS)
    assert "## Notes" in content
    assert "Key decisions made." in content

def test_build_session_export_markdown_omits_notes_when_absent() -> None:
    """Notes section is omitted when notes_text is empty."""
    session = {**SAMPLE_SESSION, "notes_text": "   "}
    content = build_session_export_markdown(session, SAMPLE_SEGMENTS)
    assert "## Notes" not in content

def test_build_session_export_txt_returns_plain_text() -> None:
    """TXT export uses plain formatting without Markdown bold or HTML anchors."""
    content = build_session_export_txt(SAMPLE_SESSION, SAMPLE_SEGMENTS)
    assert content.splitlines()[0] == "Team Sync"
    assert "Date: 2026-03-01T10:00:00+00:00" in content
    assert "Duration: 00:02:05" in content
    assert "Notes" in content
    assert "00:00:05  [Alice] Hello everyone" in content
    assert "**Alice**" not in content
    assert "<a id=" not in content

def test_unique_export_path_adds_numeric_suffix(tmp_path: Path) -> None:
    """unique_export_path avoids overwriting an existing file."""
    directory = tmp_path / "Downloads"
    directory.mkdir()
    (directory / "Notes.md").write_text("first", encoding="utf-8")

    second = unique_export_path(directory, "Notes.md")
    assert second.name == "Notes (2).md"
    second.write_text("second", encoding="utf-8")

    third = unique_export_path(directory, "Notes.md")
    assert third.name == "Notes (3).md"

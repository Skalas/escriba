"""Canonical Markdown v2: frontmatter, turn grouping, atomic export."""

from __future__ import annotations

import os
import re
from pathlib import Path
from unittest.mock import patch

import pytest

from escriba.knowledge.local_markdown import (
    LocalMarkdownAdapter,
    canonical_filename,
    slugify_title,
)
from escriba.transcribe.formats import (
    TURN_MERGE_GAP_SECONDS,
    build_canonical_markdown,
    build_session_export_markdown,
    format_turn_timestamp,
    group_speaker_turns,
)

yaml = pytest.importorskip("yaml")

SESSION = {
    "id": "537c9afd-187a-42f9-9234-dcbe7ed4b0fa",
    "name": "Arquitectura GOES — Revisión RFC v2",
    "started_at": "2026-12-15T22:36:51+00:00",
    "stopped_at": "2026-12-15T23:24:16+00:00",
    "duration_seconds": 2845.4,
    "model": "mlx-community/cohere-transcribe-2.0-nano-8bit",
    "language": "es",
    "audio_path": "/tmp/537c9afd.wav",
    "user_notes": "- Validar separación Git vs SQL",
    "notes_text": None,
}


def _seg(start: float, end: float | None, text: str, speaker: str | None = None, display: str | None = None) -> dict:
    seg: dict = {"id": int(start * 10), "start_time": start, "end_time": end, "text": text, "speaker": speaker}
    if speaker:
        seg["speaker_display"] = display or speaker
    return seg


def _frontmatter(markdown: str) -> dict:
    match = re.match(r"^---\n(.*?)\n---\n", markdown, re.DOTALL)
    assert match, markdown
    return yaml.safe_load(match.group(1))


def test_turns_merge_within_gap_threshold() -> None:
    segments = [
        _seg(0.0, 2.0, " Hola ", "SPEAKER_00"),
        _seg(2.0 + TURN_MERGE_GAP_SECONDS, 12.0, "seguimos", "SPEAKER_00"),
    ]
    turns = group_speaker_turns(segments)
    assert turns == [
        {"start_time": 0.0, "end_time": 12.0, "speaker": "SPEAKER_00", "text": "Hola seguimos"}
    ]


def test_turns_split_beyond_gap_threshold() -> None:
    segments = [
        _seg(0.0, 2.0, "uno", "SPEAKER_00"),
        _seg(2.0 + TURN_MERGE_GAP_SECONDS + 0.01, 12.0, "dos", "SPEAKER_00"),
    ]
    assert [t["text"] for t in group_speaker_turns(segments)] == ["uno", "dos"]


def test_turns_split_on_speaker_change_and_use_display_names() -> None:
    segments = [
        _seg(0.0, 1.0, "a", "SPEAKER_00", "Miguel"),
        _seg(1.5, 2.0, "b", "SPEAKER_01", "Carlos"),
        _seg(2.5, 3.0, "c", "SPEAKER_01", "Carlos"),
    ]
    turns = group_speaker_turns(segments)
    assert [(t["speaker"], t["text"]) for t in turns] == [("Miguel", "a"), ("Carlos", "b c")]


def test_turns_gap_falls_back_to_start_when_end_missing() -> None:
    segments = [_seg(0.0, None, "a", "S"), _seg(8.0, None, "b", "S"), _seg(16.5, None, "c", "S")]
    assert [t["text"] for t in group_speaker_turns(segments)] == ["a b", "c"]


def test_turns_drop_blank_segments() -> None:
    assert group_speaker_turns([_seg(0.0, 1.0, "   ")]) == []


def test_frontmatter_is_valid_yaml_with_contract_fields() -> None:
    segments = [_seg(4.0, 6.0, "Arrancamos", "SPEAKER_00", "Miguel Escalante")]
    md = build_canonical_markdown(
        SESSION,
        segments,
        source="watch_folder",
        calendar_event="Revisión: \"RFC\"",
        attendees=["Miguel Escalante", "Carlos Méndez"],
    )
    meta = _frontmatter(md)
    assert meta["schema_version"] == 2
    assert meta["session_id"] == SESSION["id"]
    assert meta["title"] == SESSION["name"]
    assert meta["started_at"] == SESSION["started_at"]
    assert meta["ended_at"] == SESSION["stopped_at"]
    assert meta["duration_seconds"] == 2845
    assert meta["source"] == "watch_folder"
    assert meta["model"] == SESSION["model"]
    assert meta["language"] == "es"
    assert meta["calendar_event"] == 'Revisión: "RFC"'
    assert meta["attendees"] == ["Miguel Escalante", "Carlos Méndez"]
    assert meta["speakers"] == {"SPEAKER_00": "Miguel Escalante"}
    assert meta["audio_path"] == SESSION["audio_path"]


@pytest.mark.parametrize(
    "title",
    [
        'Quote " and backslash \\ here',
        "Line one\nLine two: with colon",
        "# not a comment — ünïcödé",
        "Tab\tand   separator and \x7f del",
        "- looks like a list item",
        "'single' {brace} [bracket] &anchor *alias",
    ],
)
def test_frontmatter_escapes_hostile_strings(title: str) -> None:
    md = build_canonical_markdown({**SESSION, "name": title}, [])
    meta = _frontmatter(md)
    assert meta["title"] == title
    heading = next(line for line in md.splitlines() if line.startswith("# "))
    assert "\n" not in heading
    assert heading == "# " + " ".join(title.split())


def test_optional_frontmatter_keys_omitted_and_nulls_emitted() -> None:
    session = {"id": "abc", "name": "S", "started_at": "2026-01-01T00:00:00+00:00"}
    meta = _frontmatter(build_canonical_markdown(session, []))
    assert "calendar_event" not in meta
    assert "attendees" not in meta
    assert "audio_path" not in meta
    assert meta["speakers"] == {}
    assert meta["ended_at"] is None
    assert meta["duration_seconds"] is None
    assert meta["source"] == "live_call"


def test_body_sections_and_turn_headings() -> None:
    segments = [
        _seg(4.0, 6.0, "Arrancamos con la revisión.", "SPEAKER_00", "Miguel"),
        _seg(19.0, 25.0, "Git es innegociable.", "SPEAKER_01", "Carlos"),
        _seg(3725.0, 3730.0, "Sin speaker."),
    ]
    md = build_canonical_markdown({**SESSION, "notes_text": "AI notes"}, segments)
    body = md.split("\n---\n", 1)[1]
    assert body.index("# Arquitectura") < body.index("## Scratchpad") < body.index("## Notes")
    assert body.index("## Notes") < body.index("## Transcript")
    assert "### Miguel (00:04)\nArrancamos con la revisión." in body
    assert "### Carlos (00:19)\nGit es innegociable." in body
    assert "### (1:02:05)\nSin speaker." in body
    assert "<a id=" not in md
    assert md.endswith("\n")


def test_scratchpad_omitted_when_no_user_notes() -> None:
    md = build_canonical_markdown({**SESSION, "user_notes": "  "}, [])
    assert "## Scratchpad" not in md
    assert "## Transcript" in md


def test_format_turn_timestamp() -> None:
    assert format_turn_timestamp(None) == "00:00"
    assert format_turn_timestamp(65.9) == "01:05"
    assert format_turn_timestamp(3600) == "1:00:00"


def test_legacy_session_export_markdown_unchanged() -> None:
    md = build_session_export_markdown(
        {"name": "S"}, [{"id": 3, "start_time": 1.0, "text": "hi", "speaker": None}]
    )
    assert '<a id="seg-3"></a>[00:00:01] hi' in md


# --- Filenames + atomic export ------------------------------------------------


def test_slugify_title_folds_accents_and_bounds_length() -> None:
    assert slugify_title("Reunión: Arquitectura / RFC v2!") == "reunion-arquitectura-rfc-v2"
    assert slugify_title("  ¿¿??  ") == "session"
    assert len(slugify_title("x" * 200)) == 60


def test_canonical_filename_is_deterministic() -> None:
    session = {"id": "abcdef12-3456", "name": "Planeación Q1", "started_at": "2026-12-15T10:05:00"}
    assert canonical_filename(session) == "2026-12-15_1005_planeacion-q1_abcdef12.md"
    assert canonical_filename({"id": "abcdef12", "name": "X"}) == "x_abcdef12.md"


def test_atomic_write_returns_path_and_leaves_no_temp_files(tmp_path: Path) -> None:
    adapter = LocalMarkdownAdapter(output_dir=str(tmp_path))
    path = adapter.write(SESSION, [_seg(0.0, 1.0, "hola", "SPEAKER_00")])
    assert path.parent == tmp_path
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{4}_arquitectura-goes-revision-rfc-v2_537c9afd\.md", path.name)
    assert path.read_text(encoding="utf-8").startswith("---\nschema_version: 2\n")
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]


def test_atomic_write_failure_keeps_previous_file_and_cleans_temp(tmp_path: Path) -> None:
    adapter = LocalMarkdownAdapter(output_dir=str(tmp_path))
    path = adapter.write(SESSION, [])
    original = path.read_text(encoding="utf-8")
    with patch("escriba.knowledge.local_markdown.os.replace", side_effect=OSError("disk full")):
        with pytest.raises(OSError):
            adapter.write({**SESSION, "user_notes": "changed"}, [])
    assert path.read_text(encoding="utf-8") == original
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]


def test_rename_rewrites_file_and_removes_stale_version(tmp_path: Path) -> None:
    adapter = LocalMarkdownAdapter(output_dir=str(tmp_path))
    first = adapter.write(SESSION, [])
    second = adapter.write({**SESSION, "name": "Nuevo título"}, [])
    assert first != second
    assert not first.exists()
    assert [p.name for p in tmp_path.glob("*.md")] == [second.name]
    assert "# Nuevo título" in second.read_text(encoding="utf-8")


def test_export_never_raises_on_unwritable_dir(tmp_path: Path) -> None:
    locked = tmp_path / "locked"
    locked.mkdir()
    os.chmod(locked, 0o500)
    try:
        LocalMarkdownAdapter(output_dir=str(locked)).export(SESSION, None, None, [])
    finally:
        os.chmod(locked, 0o700)
    assert list(locked.iterdir()) == []

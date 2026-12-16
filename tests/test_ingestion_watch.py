"""Unified audio ingestion + watch-folder integration (no real ASR)."""

from __future__ import annotations

import json
import struct
import threading
import time
import wave
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import pytest

from escriba.app.database import Database
from escriba.app.ingestion import ingest_audio_file, validate_audio_path
from escriba.config import (
    AppConfig,
    HooksConfig,
    KnowledgeStoreConfig,
    KnowledgeStoreScriptConfig,
    OutputConfig,
)
from escriba.mcp.errors import AudioFileValidationError
from escriba.watch import watch_folder as watch_folder_mod

SAMPLE_RATE = 16000
FAKE_SEGMENTS = [
    {"start": 0.0, "end": 1.0, "text": "Hola equipo", "speaker": "SPEAKER_00"},
    {"start": 1.5, "end": 2.0, "text": "seguimos", "speaker": "SPEAKER_00"},
]


def write_wav(path: Path, seconds: float = 2.0) -> Path:
    frames = int(SAMPLE_RATE * seconds)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(struct.pack(f"<{frames}h", *([0] * frames)))
    return path


def fake_transcribe(wav_path: Path, config: AppConfig) -> list[dict]:
    return [dict(seg) for seg in FAKE_SEGMENTS]


@pytest.fixture
def db(tmp_path: Path) -> Iterator[Database]:
    database = Database(tmp_path / "ingest.db")
    yield database
    database.close()


@pytest.fixture
def hook_dir(tmp_path: Path) -> Path:
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    hook = scripts / "hook.sh"
    hook.write_text('#!/bin/sh\ncat > "$(dirname "$0")/payload.json"\n', encoding="utf-8")
    hook.chmod(0o755)
    return scripts


@pytest.fixture
def config(tmp_path: Path, hook_dir: Path) -> AppConfig:
    return AppConfig(
        output=OutputConfig(markdown_dir=str(tmp_path / "md")),
        hooks=HooksConfig(on_session_complete_script="hook.sh"),
        knowledge_store=KnowledgeStoreConfig(
            custom_script=KnowledgeStoreScriptConfig(scripts_dir=str(hook_dir))
        ),
    )


# --- validation ---------------------------------------------------------------


def test_validate_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(AudioFileValidationError, match="does not exist"):
        validate_audio_path(tmp_path / "nope.wav")


def test_validate_rejects_directory(tmp_path: Path) -> None:
    folder = tmp_path / "dir.wav"
    folder.mkdir()
    with pytest.raises(AudioFileValidationError, match="not a regular file"):
        validate_audio_path(folder)


def test_validate_rejects_unsupported_extension(tmp_path: Path) -> None:
    doc = tmp_path / "notes.txt"
    doc.write_text("x")
    with pytest.raises(AudioFileValidationError, match="unsupported extension .txt"):
        validate_audio_path(doc)


def test_validate_rejects_empty_file(tmp_path: Path) -> None:
    empty = tmp_path / "empty.m4a"
    empty.touch()
    with pytest.raises(AudioFileValidationError, match="empty"):
        validate_audio_path(empty)


def test_validate_resolves_symlink_and_checks_target_extension(tmp_path: Path) -> None:
    target = write_wav(tmp_path / "real.wav")
    link = tmp_path / "link.wav"
    link.symlink_to(target)
    assert validate_audio_path(link) == target.resolve()
    sneaky = tmp_path / "sneaky.wav"
    secret = tmp_path / "secret.txt"
    secret.write_text("x")
    sneaky.symlink_to(secret)
    with pytest.raises(AudioFileValidationError, match="unsupported extension"):
        validate_audio_path(sneaky)


def test_invalid_file_creates_no_session(db: Database, config: AppConfig, tmp_path: Path) -> None:
    with pytest.raises(AudioFileValidationError):
        ingest_audio_file(tmp_path / "missing.mp3", db=db, config=config, transcribe=fake_transcribe)
    assert db.list_sessions() == []


def test_undecodable_audio_raises_validation_error(
    db: Database, config: AppConfig, tmp_path: Path
) -> None:
    bogus = tmp_path / "memo.m4a"
    bogus.write_bytes(b"not really audio")
    with patch("escriba.app.ingestion._decode_commands", return_value=[]):
        with pytest.raises(AudioFileValidationError, match="could not decode"):
            ingest_audio_file(bogus, db=db, config=config, transcribe=fake_transcribe)
    assert db.list_sessions() == []


# --- end-to-end ingestion ------------------------------------------------------


def test_ingest_creates_session_markdown_and_runs_hook(
    db: Database, config: AppConfig, tmp_path: Path, hook_dir: Path
) -> None:
    audio = write_wav(tmp_path / "Voice Memo.wav", seconds=2.0)
    result = ingest_audio_file(
        audio, db=db, config=config, source="cli_file", title="Memo iPhone", transcribe=fake_transcribe
    )

    assert result["title"] == "Memo iPhone"
    assert result["duration_seconds"] == pytest.approx(2.0)
    assert result["segment_count"] == 2
    session = db.get_session(result["session_id"])
    assert session is not None
    assert session["status"] == "completed"
    assert session["source"] == "cli_file"
    assert session["audio_path"] is None
    assert session["duration_seconds"] == pytest.approx(2.0)
    assert session["backend"] == config.streaming.backend
    assert session["model"] == config.streaming.model_size
    assert [s["text"] for s in db.get_segments(result["session_id"])] == ["Hola equipo", "seguimos"]

    md_path = Path(result["markdown_path"])
    assert md_path.parent == tmp_path / "md"
    content = md_path.read_text(encoding="utf-8")
    assert 'source: "cli_file"' in content
    assert "### SPEAKER_00 (00:00)\nHola equipo seguimos" in content

    payload = json.loads((hook_dir / "payload.json").read_text(encoding="utf-8"))
    assert payload["markdown_path"] == result["markdown_path"]
    assert payload["session"]["id"] == result["session_id"]
    assert len(payload["segments"]) == 2


def test_ingest_defaults_title_and_applies_language_override(
    db: Database, config: AppConfig, tmp_path: Path
) -> None:
    seen: dict[str, object] = {}

    def capture(wav_path: Path, cfg: AppConfig) -> list[dict]:
        seen["language"] = cfg.streaming.language
        return []

    result = ingest_audio_file(
        write_wav(tmp_path / "standup.wav"), db=db, config=config, language="es", transcribe=capture
    )
    assert result["title"] == "standup"
    assert seen["language"] == "es"
    assert db.get_session(result["session_id"])["language"] == "es"
    assert result["segment_count"] == 0
    assert result["markdown_path"] is None


def test_ingest_survives_failing_hooks(db: Database, config: AppConfig, tmp_path: Path) -> None:
    with patch("escriba.knowledge.export_worker.run_session_hooks", side_effect=RuntimeError("boom")):
        result = ingest_audio_file(
            write_wav(tmp_path / "a.wav"), db=db, config=config, transcribe=fake_transcribe
        )
    assert db.get_session(result["session_id"]) is not None
    assert result["markdown_path"]


def test_ingest_respects_disabled_markdown_export(db: Database, tmp_path: Path) -> None:
    cfg = AppConfig(output=OutputConfig(markdown_dir=str(tmp_path / "md"), auto_export_markdown=False))
    result = ingest_audio_file(write_wav(tmp_path / "a.wav"), db=db, config=cfg, transcribe=fake_transcribe)
    assert result["markdown_path"] is None
    assert not (tmp_path / "md").exists()


def test_non_pcm16_input_is_decoded_before_transcription(
    db: Database, config: AppConfig, tmp_path: Path
) -> None:
    source = tmp_path / "memo.m4a"
    source.write_bytes(b"m4a bytes")
    seen: list[Path] = []

    def fake_decode(src: Path, target: Path) -> None:
        write_wav(target, seconds=1.0)

    def capture(wav_path: Path, cfg: AppConfig) -> list[dict]:
        seen.append(wav_path)
        return list(FAKE_SEGMENTS)

    with patch("escriba.app.ingestion._decode_to_pcm16_wav", side_effect=fake_decode):
        result = ingest_audio_file(source, db=db, config=config, transcribe=capture)
    assert seen and seen[0].suffix == ".wav" and seen[0] != source
    assert not seen[0].exists()
    assert result["duration_seconds"] == pytest.approx(1.0)


def test_deleting_ingested_session_never_deletes_user_audio(
    db: Database, config: AppConfig, tmp_path: Path
) -> None:
    important = write_wav(tmp_path / "important.wav")
    result = ingest_audio_file(important, db=db, config=config, transcribe=fake_transcribe)
    db.delete_session(result["session_id"])
    assert db.get_session(result["session_id"]) is None
    assert important.exists()


def test_delete_session_refuses_audio_outside_managed_dir(db: Database, tmp_path: Path) -> None:
    outside = write_wav(tmp_path / "board-meeting.wav")
    sid = db.create_session(name="Legacy row")
    db.update_audio_path(sid, str(outside))
    db.delete_session(sid)
    assert outside.exists()


def test_delete_session_still_removes_managed_recording(db: Database, tmp_path: Path) -> None:
    managed_dir = tmp_path / "audio"
    managed_dir.mkdir()
    sid = db.create_session(name="Live")
    wav = write_wav(managed_dir / f"{sid}.wav")
    db.update_audio_path(sid, str(wav))
    db.delete_session(sid)
    assert not wav.exists()


def test_delete_session_rejects_symlink_escaping_managed_dir(db: Database, tmp_path: Path) -> None:
    managed_dir = tmp_path / "audio"
    managed_dir.mkdir()
    precious = write_wav(tmp_path / "precious.wav")
    link = managed_dir / "link.wav"
    link.symlink_to(precious)
    sid = db.create_session(name="Sneaky")
    db.update_audio_path(sid, str(link))
    db.delete_session(sid)
    assert precious.exists()


# --- watch folder -------------------------------------------------------------


def _run_watch(input_dir: Path, stop_event: threading.Event, **kwargs: object) -> threading.Thread:
    def run() -> None:
        watch_folder_mod.watch_folder(
            input_dir, input_dir.parent / "out", stop_event=stop_event, skip_stability_check=True, **kwargs
        )

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    time.sleep(0.3)
    return thread


def _wait_for(predicate, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def test_watch_folder_ingests_and_archives(
    db: Database, config: AppConfig, tmp_path: Path, hook_dir: Path
) -> None:
    input_dir = tmp_path / "inbox"
    input_dir.mkdir()
    stop_event = threading.Event()
    with patch("escriba.app.ingestion.transcribe_wav_with_backend", side_effect=fake_transcribe):
        thread = _run_watch(input_dir, stop_event, db=db, config=config, archive_processed=True)
        write_wav(input_dir / "memo.wav")
        assert _wait_for(lambda: (input_dir / "archive" / "memo.wav").exists())
        time.sleep(0.6)
        stop_event.set()
        thread.join(timeout=10.0)

    sessions = db.list_sessions()
    assert len(sessions) == 1
    session = sessions[0]
    assert session["source"] == "watch_folder"
    assert not (input_dir / "memo.wav").exists()
    assert list((tmp_path / "md").glob("*.md"))
    assert json.loads((hook_dir / "payload.json").read_text())["markdown_path"]


def test_watch_folder_keeps_file_when_archive_disabled(
    db: Database, config: AppConfig, tmp_path: Path
) -> None:
    input_dir = tmp_path / "inbox"
    input_dir.mkdir()
    stop_event = threading.Event()
    with patch("escriba.app.ingestion.transcribe_wav_with_backend", side_effect=fake_transcribe):
        thread = _run_watch(input_dir, stop_event, db=db, config=config, archive_processed=False)
        write_wav(input_dir / "memo.wav")
        assert _wait_for(lambda: len(db.list_sessions()) == 1)
        stop_event.set()
        thread.join(timeout=10.0)
    assert (input_dir / "memo.wav").exists()
    assert not (input_dir / "archive").exists()


def test_ingest_handler_reports_invalid_file_without_archiving(
    db: Database, config: AppConfig, tmp_path: Path
) -> None:
    root = tmp_path / "inbox"
    root.mkdir()
    empty = root / "empty.wav"
    empty.touch()
    handler = watch_folder_mod._make_ingest_handler(db, config, root.resolve(), True)
    assert handler(empty) is False
    assert empty.exists()
    assert db.list_sessions() == []


def test_archive_never_overwrites_existing_file(tmp_path: Path) -> None:
    root = tmp_path / "inbox"
    (root / "archive").mkdir(parents=True)
    (root / "archive" / "memo.wav").write_bytes(b"old")
    incoming = root / "memo.wav"
    incoming.write_bytes(b"new")
    watch_folder_mod._archive_file(incoming, root)
    archived = sorted(p.name for p in (root / "archive").iterdir())
    assert len(archived) == 2 and "memo.wav" in archived
    assert (root / "archive" / "memo.wav").read_bytes() == b"old"


def test_legacy_watch_path_unchanged_without_db(tmp_path: Path) -> None:
    audio = write_wav(tmp_path / "clip.wav")
    with patch.object(watch_folder_mod, "_retry_transcribe", return_value=True) as legacy:
        assert watch_folder_mod._process_watch_path(
            audio, tmp_path / "out", None, skip_stability_check=True
        )
    legacy.assert_called_once()


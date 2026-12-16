"""Unified audio-file ingestion: file → transcript → session → Markdown → hooks.

Shared by ``escriba transcribe``, the MCP ``transcribe_audio`` tool and the
watch folder so every external recording lands in SQLite, gets a canonical
Markdown file and fires the configured hooks exactly like a live session.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import shutil
import subprocess
import tempfile
import threading
import wave
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from escriba.knowledge.export_worker import export_session
from escriba.mcp.errors import AudioFileValidationError

if TYPE_CHECKING:
    from escriba.app.database import Database
    from escriba.config import AppConfig

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".wav", ".mp3", ".m4a", ".flac", ".aac", ".ogg", ".mp4"}
)
DEFAULT_SOURCE = "cli_file"
PCM16_SAMPLE_WIDTH = 2
DECODE_SAMPLE_RATE = 16000
DECODE_TIMEOUT_SECONDS = 600

# (wav_path, config) -> segments with "start", "end", "text", optional "speaker".
TranscribeFn = Callable[[Path, "AppConfig"], list[dict[str, Any]]]

# One ASR model in Metal memory at a time for this process.
_TRANSCRIBE_LOCK = threading.Lock()


def validate_audio_path(path: Path | str) -> Path:
    """Resolve symlinks and ensure ``path`` is a non-empty supported audio file.

    Raises:
        AudioFileValidationError: On missing, non-regular, empty or unsupported files.
    """
    candidate = Path(path).expanduser()
    try:
        resolved = candidate.resolve(strict=True)
    except (FileNotFoundError, RuntimeError, OSError):
        raise AudioFileValidationError(candidate, "file does not exist") from None
    if not resolved.is_file():
        raise AudioFileValidationError(resolved, "not a regular file")
    suffix = resolved.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise AudioFileValidationError(
            resolved, f"unsupported extension {suffix or '(none)'}; expected one of {allowed}"
        )
    if resolved.stat().st_size == 0:
        raise AudioFileValidationError(resolved, "file is empty")
    return resolved


def _is_pcm16_wav(path: Path) -> bool:
    if path.suffix.lower() != ".wav":
        return False
    try:
        with wave.open(str(path), "rb") as wf:
            return wf.getsampwidth() == PCM16_SAMPLE_WIDTH
    except (wave.Error, EOFError, OSError):
        return False


def _decode_commands(source: Path, target: Path) -> list[list[str]]:
    """Available decoders (macOS afconvert first, ffmpeg as fallback)."""
    commands: list[list[str]] = []
    if shutil.which("afconvert"):
        commands.append(
            ["afconvert", "-f", "WAVE", "-d", f"LEI16@{DECODE_SAMPLE_RATE}", "-c", "1",
             str(source), str(target)]
        )
    if shutil.which("ffmpeg"):
        commands.append(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(source),
             "-ac", "1", "-ar", str(DECODE_SAMPLE_RATE), "-c:a", "pcm_s16le", str(target)]
        )
    return commands


def _decode_to_pcm16_wav(source: Path, target: Path) -> None:
    for command in _decode_commands(source, target):
        try:
            subprocess.run(
                command, check=True, capture_output=True, timeout=DECODE_TIMEOUT_SECONDS
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
            logger.warning("Decoder %s failed for %s: %s", command[0], source.name, exc)
            continue
        if _is_pcm16_wav(target):
            return
    raise AudioFileValidationError(
        source, "could not decode audio (needs afconvert or ffmpeg for non-WAV files)"
    )


@contextlib.contextmanager
def _pcm16_wav(source: Path) -> Iterator[Path]:
    """Yield a 16-bit PCM WAV for ``source``, decoding into a temp dir if needed."""
    if _is_pcm16_wav(source):
        yield source
        return
    with tempfile.TemporaryDirectory(prefix="escriba-ingest-") as tmp:
        target = Path(tmp) / f"{source.stem}.wav"
        _decode_to_pcm16_wav(source, target)
        yield target


def _wav_duration_seconds(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        rate = wf.getframerate()
        return wf.getnframes() / rate if rate else 0.0


def transcribe_wav_with_backend(wav_path: Path, config: "AppConfig") -> list[dict[str, Any]]:
    """Transcribe with the configured backend (releases Metal memory when done)."""
    from escriba.app.session import retranscribe_from_wav

    return retranscribe_from_wav(wav_path, config)


def _with_language(config: "AppConfig", language: str | None) -> "AppConfig":
    if not language:
        return config
    return dataclasses.replace(
        config, streaming=dataclasses.replace(config.streaming, language=language)
    )


def _recording_window(audio: Path, duration: float) -> tuple[str, str]:
    """Approximate (started_at, stopped_at): the file mtime marks the end."""
    ended = datetime.fromtimestamp(audio.stat().st_mtime, tz=timezone.utc)
    started = ended - timedelta(seconds=duration)
    return started.isoformat(), ended.isoformat()


def ingest_audio_file(
    path: Path,
    *,
    db: "Database",
    config: "AppConfig",
    source: str = DEFAULT_SOURCE,
    title: str | None = None,
    language: str | None = None,
    transcribe: TranscribeFn | None = None,
) -> dict[str, Any]:
    """Transcribe an audio file on-device and store it as a completed session.

    Args:
        path: Audio/video file to ingest.
        db: Session database.
        config: App config (backend, model, ``[output]``, ``[hooks]``).
        source: Provenance recorded in the Markdown frontmatter.
        title: Session title (defaults to the file stem).
        language: Optional language override for this file.
        transcribe: Injectable transcription seam (defaults to the configured backend).

    The source file is never recorded as ``sessions.audio_path``: Escriba
    must not claim (and later delete or overwrite) a user's own recording.

    Returns:
        ``{session_id, title, duration_seconds, segment_count, markdown_path}``.

    Raises:
        AudioFileValidationError: When the file is invalid or cannot be decoded.
    """
    audio = validate_audio_path(path)
    effective = _with_language(config, language)
    run_transcription = transcribe or transcribe_wav_with_backend
    with _TRANSCRIBE_LOCK, _pcm16_wav(audio) as wav_path:
        duration = _wav_duration_seconds(wav_path)
        segments = run_transcription(wav_path, effective)
    started_at, stopped_at = _recording_window(audio, duration)
    session_title = (title or "").strip() or audio.stem
    session_id = db.create_completed_session(
        session_title,
        started_at=started_at,
        stopped_at=stopped_at,
        duration_seconds=duration,
        segments=segments,
        source=source,
        audio_path=None,
        model=effective.streaming.model_size,
        language=effective.streaming.language,
        backend=effective.streaming.backend,
    )
    markdown_path = export_session(db, config, session_id).markdown_path
    logger.info("Ingested %s as session %s (%d segments)", audio.name, session_id, len(segments))
    return {
        "session_id": session_id,
        "title": session_title,
        "duration_seconds": round(duration, 3),
        "segment_count": len(segments),
        "markdown_path": str(markdown_path) if markdown_path else None,
    }

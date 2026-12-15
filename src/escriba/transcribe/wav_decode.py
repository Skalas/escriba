"""Pure audio helpers shared by the MLX streaming transcribers.

No model or framework imports: WAV bytes → 16 kHz float32 mono, and coarse
word timestamps → natural sentence-sized segments.
"""

from __future__ import annotations

import io
import logging
import wave
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16000
WAV_HEADER_BYTES = 44
INT16_SCALE = 32768.0
INT32_SCALE = 2147483648.0
TERMINAL_PUNCTUATION = (".", "?", "!", "…")
DEFAULT_MAX_PAUSE_S = 0.7
DEFAULT_MAX_SEGMENT_S = 12.0


def _has_riff_wave_header(wav_data: bytes) -> bool:
    if len(wav_data) < WAV_HEADER_BYTES:
        logger.warning("WAV chunk too small: %s bytes", len(wav_data))
        return False
    if wav_data[:4] != b"RIFF" or wav_data[8:12] != b"WAVE":
        logger.warning("Invalid WAV header")
        return False
    return True


def _pcm_to_float32(raw_frames: bytes, sample_width: int) -> np.ndarray | None:
    if sample_width == 2:
        return np.frombuffer(raw_frames, dtype=np.int16).astype(np.float32) / INT16_SCALE
    if sample_width == 4:
        return np.frombuffer(raw_frames, dtype=np.int32).astype(np.float32) / INT32_SCALE
    logger.warning("Unsupported sample width: %s", sample_width)
    return None


def _resample_to_target(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    if sample_rate == TARGET_SAMPLE_RATE:
        return audio
    target_len = int(len(audio) / sample_rate * TARGET_SAMPLE_RATE)
    return np.interp(
        np.linspace(0, len(audio), target_len, endpoint=False),
        np.arange(len(audio)),
        audio,
    ).astype(np.float32)


def decode_wav_to_float32_16k(wav_data: bytes) -> tuple[np.ndarray, float] | None:
    """Decode a complete WAV buffer into mono float32 samples at 16 kHz.

    Returns ``(audio, chunk_duration_s)`` or ``None`` when the buffer is too
    small, lacks a RIFF/WAVE header, has an unsupported sample width, or holds
    no frames. Malformed bodies behind a valid header raise ``wave.Error``.
    """
    if not _has_riff_wave_header(wav_data):
        return None

    with wave.open(io.BytesIO(wav_data), "rb") as wav_file:
        sample_rate = wav_file.getframerate()
        n_frames = wav_file.getnframes()
        n_channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        raw_frames = wav_file.readframes(n_frames)

    if sample_rate <= 0 or n_frames <= 0:
        return None

    audio = _pcm_to_float32(raw_frames, sample_width)
    if audio is None:
        return None
    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1).astype(np.float32)

    return _resample_to_target(audio, sample_rate), n_frames / sample_rate


def _word_text(word: dict[str, Any]) -> str:
    return str(word.get("word", word.get("text", ""))).strip()


def _make_segment(texts: list[str], start: float, end: float) -> dict[str, Any]:
    return {"text": " ".join(texts), "start": start, "end": max(start, end)}


def resegment_words(
    words: list[dict[str, Any]] | None,
    *,
    max_pause_s: float = DEFAULT_MAX_PAUSE_S,
    max_segment_s: float = DEFAULT_MAX_SEGMENT_S,
) -> list[dict[str, Any]]:
    """Split word timestamps into ``{"text", "start", "end"}`` segments.

    A segment closes after a word ending in terminal punctuation, before a
    word that follows a pause ``>= max_pause_s``, or once its span reaches
    ``max_segment_s`` (guards long unpunctuated runs).
    """
    segments: list[dict[str, Any]] = []
    texts: list[str] = []
    seg_start = seg_end = 0.0

    for word in words or []:
        text = _word_text(word)
        if not text:
            continue
        start = float(word.get("start", seg_end))
        end = max(start, float(word.get("end", start)))

        if texts and start - seg_end >= max_pause_s:
            segments.append(_make_segment(texts, seg_start, seg_end))
            texts = []
        if not texts:
            seg_start = start
        texts.append(text)
        seg_end = end

        if text.endswith(TERMINAL_PUNCTUATION) or seg_end - seg_start >= max_segment_s:
            segments.append(_make_segment(texts, seg_start, seg_end))
            texts = []

    if texts:
        segments.append(_make_segment(texts, seg_start, seg_end))
    return segments

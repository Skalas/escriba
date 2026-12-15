"""Tests for the shared WAV decoding and word re-segmentation helpers."""

from __future__ import annotations

import io
import wave

import numpy as np
import pytest

from escriba.transcribe.wav_decode import (
    TARGET_SAMPLE_RATE,
    decode_wav_to_float32_16k,
    resegment_words,
)


def _wav_bytes(
    samples: np.ndarray, *, sample_rate: int = 16000, channels: int = 1
) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(samples.dtype.itemsize)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


# ---------------------------------------------------------------------------
# decode_wav_to_float32_16k
# ---------------------------------------------------------------------------


def test_decode_mono_int16_scales_to_unit_range() -> None:
    samples = np.array([16384, -16384, 0, 32767] * 4000, dtype=np.int16)

    decoded = decode_wav_to_float32_16k(_wav_bytes(samples))

    assert decoded is not None
    audio, duration = decoded
    assert audio.dtype == np.float32
    assert len(audio) == len(samples)
    assert audio[0] == pytest.approx(0.5)
    assert audio[1] == pytest.approx(-0.5)
    assert duration == pytest.approx(1.0)


def test_decode_int32_uses_32bit_divisor() -> None:
    samples = np.array([2**30, -(2**30)] * 8000, dtype=np.int32)

    decoded = decode_wav_to_float32_16k(_wav_bytes(samples))

    assert decoded is not None
    audio, _ = decoded
    assert audio[0] == pytest.approx(0.5)
    assert np.max(np.abs(audio)) <= 1.0


def test_decode_stereo_downmixes_to_mono() -> None:
    left = np.full(16000, 16384, dtype=np.int16)
    right = np.zeros(16000, dtype=np.int16)
    interleaved = np.column_stack([left, right]).ravel()

    decoded = decode_wav_to_float32_16k(_wav_bytes(interleaved, channels=2))

    assert decoded is not None
    audio, duration = decoded
    assert len(audio) == 16000
    assert audio[0] == pytest.approx(0.25)
    assert duration == pytest.approx(1.0)


def test_decode_resamples_48k_to_16k() -> None:
    samples = np.zeros(48000 * 2, dtype=np.int16)

    decoded = decode_wav_to_float32_16k(_wav_bytes(samples, sample_rate=48000))

    assert decoded is not None
    audio, duration = decoded
    assert len(audio) == TARGET_SAMPLE_RATE * 2
    assert audio.dtype == np.float32
    assert duration == pytest.approx(2.0)


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"RIFF",
        b"NOT_A_WAV" * 10,
        b"RIFF\x00\x00\x00\x00JUNK" + b"\x00" * 40,
    ],
)
def test_decode_rejects_invalid_or_tiny_buffers(payload: bytes) -> None:
    assert decode_wav_to_float32_16k(payload) is None


def test_decode_rejects_empty_frames() -> None:
    assert decode_wav_to_float32_16k(_wav_bytes(np.zeros(0, dtype=np.int16))) is None


def test_decode_rejects_unsupported_sample_width() -> None:
    samples = np.zeros(16000, dtype=np.int8)
    assert decode_wav_to_float32_16k(_wav_bytes(samples)) is None


# ---------------------------------------------------------------------------
# resegment_words
# ---------------------------------------------------------------------------


def _w(text: str, start: float, end: float, key: str = "word") -> dict:
    return {key: text, "start": start, "end": end}


def test_resegment_splits_on_terminal_punctuation() -> None:
    words = [
        _w("Hola", 0.0, 0.3),
        _w("mundo.", 0.35, 0.7),
        _w("¿Cómo", 0.8, 1.0),
        _w("estás?", 1.05, 1.4),
        _w("Bien!", 1.5, 1.8),
        _w("Vale…", 1.9, 2.2),
    ]

    segments = resegment_words(words)

    assert [s["text"] for s in segments] == [
        "Hola mundo.",
        "¿Cómo estás?",
        "Bien!",
        "Vale…",
    ]
    assert segments[0]["start"] == 0.0 and segments[0]["end"] == 0.7
    assert segments[1]["start"] == 0.8 and segments[1]["end"] == 1.4


def test_resegment_splits_on_pause_at_threshold() -> None:
    words = [
        _w("uno", 0.0, 0.5),
        _w("dos", 1.2, 1.5),  # gap 0.7 == max_pause_s → split
        _w("tres", 1.6, 1.9),  # gap 0.1 → same segment
    ]

    segments = resegment_words(words, max_pause_s=0.7)

    assert [s["text"] for s in segments] == ["uno", "dos tres"]
    assert segments[1]["start"] == 1.2 and segments[1]["end"] == 1.9


def test_resegment_does_not_split_below_pause_threshold() -> None:
    words = [_w("uno", 0.0, 0.5), _w("dos", 1.1, 1.5)]  # gap 0.6

    assert [s["text"] for s in resegment_words(words)] == ["uno dos"]


def test_resegment_caps_unpunctuated_runs_at_max_segment_s() -> None:
    words = [_w(f"w{i}", i * 1.0, i * 1.0 + 0.9) for i in range(30)]

    segments = resegment_words(words, max_segment_s=12.0)

    # A segment closes on the word whose end reaches the cap, so a closed
    # segment spans at least 12s and overshoots by at most one word.
    assert len(segments) == 3
    for seg in segments[:-1]:
        assert 12.0 <= seg["end"] - seg["start"] < 12.0 + 1.0
    assert " ".join(s["text"] for s in segments) == " ".join(f"w{i}" for i in range(30))


@pytest.mark.parametrize("words", [[], None])
def test_resegment_empty_words_returns_empty(words) -> None:
    assert resegment_words(words) == []


def test_resegment_accepts_text_key_and_trims_whitespace() -> None:
    words = [_w("  hola ", 0.0, 0.3, key="text"), _w("", 0.3, 0.4), _w(" amigos.", 0.4, 0.8)]

    assert resegment_words(words) == [{"text": "hola amigos.", "start": 0.0, "end": 0.8}]


def test_resegment_timestamps_are_monotonic() -> None:
    words = [
        _w("a", 0.0, 0.2),
        _w("b", 0.3, 0.25),  # end < start in raw output
        _w("c.", 0.4, 0.6),
        _w("d", 2.0, 2.2),
        _w("e?", 2.3, 2.5),
    ]

    segments = resegment_words(words)

    for seg in segments:
        assert seg["start"] <= seg["end"]
    starts = [s["start"] for s in segments]
    assert starts == sorted(starts)

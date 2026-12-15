"""Tests for the mlx-audio (Cohere Transcribe 2) streaming transcriber."""

from __future__ import annotations

import io
import os
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from escriba.config import DictionaryConfig
from escriba.transcribe import streaming_mlx_audio as sma
from escriba.transcribe.streaming_mlx import (
    CHUNK_INFERENCE_MAX_ATTEMPTS,
    ChunkProcessingError,
)
from escriba.transcribe.streaming_mlx_audio import (
    COHERE_SUPPORTED_LANGUAGES,
    MLX_AUDIO_MODEL_REPOS,
    StreamingTranscriberMLXAudio,
    has_cached_weights,
    is_valid_mlx_audio_model,
    load_mlx_audio_model,
)

NANO_REPO = "mlx-community/cohere-transcribe-2.0-nano-8bit"


def _wav(seconds: float, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(np.zeros(int(seconds * sample_rate), dtype=np.int16).tobytes())
    return buf.getvalue()


def _result(words: list[dict[str, Any]] | None = None, text: str = "") -> SimpleNamespace:
    segment: dict[str, Any] = {"start": 0.0, "end": 30.0, "text": text}
    if words is not None:
        segment["words"] = words
    return SimpleNamespace(text=text, segments=[segment])


def _make_transcriber(
    model: Any, *, language: str = "es", dictionary: DictionaryConfig | None = None
) -> StreamingTranscriberMLXAudio:
    with patch.object(sma, "load_mlx_audio_model", return_value=model):
        return StreamingTranscriberMLXAudio(
            model_size="cohere-nano",
            language=language,
            realtime_output=False,
            dictionary=dictionary,
        )


def _populate_snapshot(cache: Path, repo_id: str, files: list[str]) -> Path:
    snap = cache / f"models--{repo_id.replace('/', '--')}" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    for name in files:
        (snap / name).write_text("{}")
    return snap


# ---------------------------------------------------------------------------
# Model catalog
# ---------------------------------------------------------------------------


def test_presets_map_to_cohere_repos() -> None:
    assert MLX_AUDIO_MODEL_REPOS == {
        "cohere-nano": NANO_REPO,
        "cohere-2b": "mlx-community/cohere-transcribe-2.0-8bit",
    }
    assert "es" in COHERE_SUPPORTED_LANGUAGES and "auto" in COHERE_SUPPORTED_LANGUAGES


@pytest.mark.parametrize(
    "model_size", ["cohere-nano", "cohere-2b", "mlx-community/custom-asr", "mlx-community/model.v2_8bit"]
)
def test_valid_mlx_audio_models(model_size: str) -> None:
    assert is_valid_mlx_audio_model(model_size)


@pytest.mark.parametrize(
    "model_size",
    [
        "medium", "turbo", "", "org/", "/repo", "org/repo/extra", "../etc", "org/..",
        "org /repo", "a/b c", "mlx-community/", "mlx-community/..", "mlx-community/a/b",
    ],
)
def test_invalid_mlx_audio_models(model_size: str) -> None:
    assert not is_valid_mlx_audio_model(model_size)


@pytest.mark.parametrize(
    "model_size", ["attacker/evil-model", "untrusted-org/cohere-transcribe-2.0-8bit", "MLX-Community/x"]
)
def test_untrusted_namespaces_are_rejected(model_size: str) -> None:
    """Only mlx-community repos: other namespaces could run trust_remote_code loaders."""
    assert not is_valid_mlx_audio_model(model_size)
    with patch.object(sma, "load_mlx_audio_model") as load:
        with pytest.raises(ValueError, match="mlx-community/<model>"):
            StreamingTranscriberMLXAudio(model_size=model_size, realtime_output=False)
    load.assert_not_called()


def test_transcriber_resolves_preset_and_passthrough_repo() -> None:
    assert _make_transcriber(MagicMock()).repo_id == NANO_REPO
    with patch.object(sma, "load_mlx_audio_model", return_value=MagicMock()) as load:
        t = StreamingTranscriberMLXAudio(model_size="mlx-community/asr-x", realtime_output=False)
    assert t.repo_id == "mlx-community/asr-x"
    load.assert_called_once_with("mlx-community/asr-x")


# ---------------------------------------------------------------------------
# Offline cache detection + loading
# ---------------------------------------------------------------------------


def test_cached_weights_detected_without_readme_or_gitattributes(tmp_path: Path) -> None:
    _populate_snapshot(tmp_path, NANO_REPO, ["config.json", "model.safetensors"])
    assert has_cached_weights(NANO_REPO, cache_dir=tmp_path)


@pytest.mark.parametrize("files", [["config.json"], ["model.safetensors"], []])
def test_incomplete_snapshot_not_treated_as_cached(tmp_path: Path, files: list[str]) -> None:
    _populate_snapshot(tmp_path, NANO_REPO, files)
    assert not has_cached_weights(NANO_REPO, cache_dir=tmp_path)


def test_missing_repo_not_cached(tmp_path: Path) -> None:
    assert not has_cached_weights(NANO_REPO, cache_dir=tmp_path)


def _is_offline() -> bool:
    from huggingface_hub import constants

    return constants.is_offline_mode()


def test_cached_load_passes_repo_id_with_thread_scoped_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _populate_snapshot(tmp_path, NANO_REPO, ["config.json", "model.safetensors"])
    monkeypatch.setattr(sma, "_hf_hub_cache_dir", lambda: tmp_path)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    seen: dict[str, Any] = {}

    def fake_load(path: str) -> str:
        seen["path"] = path
        seen["offline"] = _is_offline()
        seen["env"] = os.environ.get("HF_HUB_OFFLINE")
        return "model"

    with patch("mlx_audio.stt.load", side_effect=fake_load), patch(
        "huggingface_hub.snapshot_download"
    ) as snapshot_download:
        assert load_mlx_audio_model(NANO_REPO) == "model"

    # Offline inside the load, but the process-global env is never mutated.
    assert seen == {"path": NANO_REPO, "offline": True, "env": None}
    assert "snapshots" not in seen["path"]
    snapshot_download.assert_not_called()
    assert not _is_offline()


def test_offline_scope_does_not_leak_to_other_threads() -> None:
    """A concurrent HF download on another thread keeps network access."""
    import threading

    env_before = os.environ.get("HF_HUB_OFFLINE")
    entered, release = threading.Event(), threading.Event()
    observed: dict[str, bool] = {}

    def loader() -> None:
        with sma.hf_hub_offline_for_current_thread():
            observed["loader"] = _is_offline()
            entered.set()
            release.wait(timeout=5)

    t = threading.Thread(target=loader)
    t.start()
    assert entered.wait(timeout=5)
    observed["other"] = _is_offline()
    release.set()
    t.join(timeout=5)

    assert observed == {"loader": True, "other": False}
    assert os.environ.get("HF_HUB_OFFLINE") == env_before


def test_offline_scope_resets_after_error() -> None:
    with pytest.raises(OSError):
        with sma.hf_hub_offline_for_current_thread():
            raise OSError("boom")
    assert not _is_offline()


def test_offline_gate_installs_once() -> None:
    from huggingface_hub import constants

    sma._install_thread_offline_gate()
    gate = constants.is_offline_mode
    sma._install_thread_offline_gate()
    assert constants.is_offline_mode is gate


def test_incomplete_cached_snapshot_retries_online(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """An interrupted snapshot that fails offline self-heals via an online load."""
    caplog.set_level("WARNING")
    _populate_snapshot(tmp_path, NANO_REPO, ["config.json", "model-00001-of-00002.safetensors"])
    monkeypatch.setattr(sma, "_hf_hub_cache_dir", lambda: tmp_path)
    calls: list[tuple[str, bool]] = []

    def fake_load(path: str) -> str:
        calls.append((path, _is_offline()))
        if len(calls) == 1:
            raise FileNotFoundError("tokenizer.json missing")
        return "model"

    with patch("mlx_audio.stt.load", side_effect=fake_load):
        assert load_mlx_audio_model(NANO_REPO) == "model"

    assert calls == [(NANO_REPO, True), (NANO_REPO, False)]
    assert any("appears incomplete" in r.getMessage() for r in caplog.records)


def test_uncached_load_downloads_online(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sma, "_hf_hub_cache_dir", lambda: tmp_path)
    seen: dict[str, Any] = {}

    def fake_load(path: str) -> str:
        seen["path"] = path
        seen["offline"] = _is_offline()
        return "model"

    with patch("mlx_audio.stt.load", side_effect=fake_load) as load:
        load_mlx_audio_model(NANO_REPO)

    assert seen == {"path": NANO_REPO, "offline": False}
    assert load.call_count == 1


def test_load_mirrors_hf_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sma, "_hf_hub_cache_dir", lambda: tmp_path)
    with patch("mlx_audio.stt.load", return_value="model"), patch(
        "escriba.summarize.llm_summary.ensure_hf_hub_token_env"
    ) as ensure:
        load_mlx_audio_model(NANO_REPO)
    ensure.assert_called_once_with()


# ---------------------------------------------------------------------------
# process_wav_chunk
# ---------------------------------------------------------------------------


def test_process_passes_in_memory_mx_array_at_16k() -> None:
    import mlx.core as mx

    model = MagicMock()
    model.generate.return_value = _result(words=[{"word": "Hola.", "start": 0.1, "end": 0.5}])
    t = _make_transcriber(model)

    assert t.process_wav_chunk(_wav(1.0, sample_rate=48000)) == "Hola."

    (audio,), kwargs = model.generate.call_args
    assert isinstance(audio, mx.array)
    assert audio.dtype == mx.float32
    assert audio.shape == (16000,)
    assert kwargs == {
        "sample_rate": 16000,
        "language": "es",
        "transcript_mode": "clean",
        "word_timestamps": True,
    }


def test_process_resegments_words_and_accumulates_offsets() -> None:
    model = MagicMock()
    model.generate.side_effect = [
        _result(
            words=[
                {"word": "Hola", "start": 0.0, "end": 0.4},
                {"word": "equipo.", "start": 0.5, "end": 1.0},
                {"word": "Empezamos", "start": 1.2, "end": 1.8},
                {"word": "ya?", "start": 1.9, "end": 2.2},
            ]
        ),
        _result(words=[{"word": "Segundo", "start": 0.5, "end": 1.0}]),
    ]
    t = _make_transcriber(model)

    t.process_wav_chunk(_wav(3.0))
    t.process_wav_chunk(_wav(2.0))

    assert t.segments == [
        {"start": 0.0, "end": 1.0, "text": "Hola equipo."},
        {"start": 1.2, "end": 2.2, "text": "Empezamos ya?"},
        {"start": 3.5, "end": 4.0, "text": "Segundo"},
    ]
    assert t.accumulated_audio_time == pytest.approx(5.0)
    assert t.get_full_transcript() == "Hola equipo. Empezamos ya? Segundo"


def test_process_falls_back_to_full_text_when_no_words() -> None:
    model = MagicMock()
    model.generate.return_value = _result(words=[], text="  texto sin tiempos  ")
    t = _make_transcriber(model)

    assert t.process_wav_chunk(_wav(2.0)) == "texto sin tiempos"
    assert t.segments == [{"start": 0.0, "end": 2.0, "text": "texto sin tiempos"}]


def test_process_silence_returns_none() -> None:
    model = MagicMock()
    model.generate.return_value = _result(words=[], text="")
    t = _make_transcriber(model)

    assert t.process_wav_chunk(_wav(1.0)) is None
    assert t.segments == []
    assert t.accumulated_audio_time == pytest.approx(1.0)


def test_process_applies_dictionary_replacements() -> None:
    model = MagicMock()
    model.generate.return_value = _result(
        words=[{"word": "usamos", "start": 0.0, "end": 0.3}, {"word": "whatsapp.", "start": 0.4, "end": 0.8}]
    )
    t = _make_transcriber(model, dictionary=DictionaryConfig(replacements={"whatsapp": "WhatsApp"}))

    assert t.process_wav_chunk(_wav(1.0)) == "usamos WhatsApp."


def test_unsupported_language_falls_back_to_auto(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("WARNING")
    model = MagicMock()
    model.generate.return_value = _result(words=[])
    t = _make_transcriber(model, language="ru")

    t.process_wav_chunk(_wav(1.0))
    t.process_wav_chunk(_wav(1.0))

    assert t.effective_language == "auto"
    assert all(c.kwargs["language"] == "auto" for c in model.generate.call_args_list)
    assert sum("not supported by Cohere" in r.getMessage() for r in caplog.records) == 1


def test_transient_error_is_retried_then_succeeds() -> None:
    model = MagicMock()
    model.generate.side_effect = [
        RuntimeError("Metal hiccup"),
        _result(words=[{"word": "ok.", "start": 0.0, "end": 0.2}]),
    ]
    t = _make_transcriber(model)

    with patch("escriba.transcribe.streaming_mlx.time.sleep"):
        assert t.process_wav_chunk(_wav(1.0)) == "ok."
    assert model.generate.call_count == 2


def test_exhausted_retries_raise_and_still_advance_clock() -> None:
    model = MagicMock()
    model.generate.side_effect = RuntimeError("Metal hiccup")
    t = _make_transcriber(model)

    with patch("escriba.transcribe.streaming_mlx.time.sleep"):
        with pytest.raises(ChunkProcessingError):
            t.process_wav_chunk(_wav(2.0))

    assert model.generate.call_count == CHUNK_INFERENCE_MAX_ATTEMPTS
    assert t.accumulated_audio_time == pytest.approx(2.0)


def test_invalid_wav_returns_none_without_inference() -> None:
    model = MagicMock()
    t = _make_transcriber(model)

    assert t.process_wav_chunk(b"NOT_A_WAV") is None
    model.generate.assert_not_called()
    assert t.accumulated_audio_time == 0.0


# ---------------------------------------------------------------------------
# close()
# ---------------------------------------------------------------------------


def test_close_drops_model_and_clears_metal_cache_idempotently() -> None:
    t = _make_transcriber(MagicMock())

    with patch("mlx.core.clear_cache") as clear_cache:
        t.close()
        t.close()

    assert t.model is None
    assert clear_cache.call_count == 2


def test_process_after_close_raises_without_retry() -> None:
    t = _make_transcriber(MagicMock())
    with patch("mlx.core.clear_cache"):
        t.close()

    with patch("escriba.transcribe.streaming_mlx.time.sleep") as sleep:
        with pytest.raises(ChunkProcessingError):
            t.process_wav_chunk(_wav(1.0))
    sleep.assert_not_called()


def test_offline_scope_blocks_real_hub_requests_on_loader_thread() -> None:
    """Inside the scope, real Hub HTTP calls short-circuit to OfflineModeIsEnabled."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import OfflineModeIsEnabled

    with sma.hf_hub_offline_for_current_thread():
        with pytest.raises(OfflineModeIsEnabled):
            HfApi().repo_info(NANO_REPO)

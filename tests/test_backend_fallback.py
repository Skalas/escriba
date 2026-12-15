"""Verify that deprecated/unavailable backends fall back to a real StreamingTranscriber."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from escriba.config import AppConfig


def _config(tmp_path: Path, backend: str, model_size: str = "tiny") -> AppConfig:
    cfg_path = tmp_path / "escriba.toml"
    cfg_path.write_text(
        f"""
[audio]
audio_source = "mic"
sample_rate = 16000
channels = 1

[streaming]
backend = "{backend}"
model_size = "{model_size}"
chunk_duration = 0.5

[auto_name]
enabled = false
""".strip(),
        encoding="utf-8",
    )
    return AppConfig.load(cfg_path)


class _AbortAfterConstruction(Exception):
    """Raised by the fake transcriber to abort run_streaming_capture early."""


@pytest.mark.parametrize(
    "backend", ["openai-whisper", "mlx-whisper", "faster-whisper", "mlx-audio"]
)
def test_all_backends_construct_a_streaming_transcriber(
    tmp_path: Path, backend: str
) -> None:
    """Every backend path must result in a constructed StreamingTranscriber."""
    model_size = "cohere-nano" if backend == "mlx-audio" else "tiny"
    config = _config(tmp_path, backend, model_size)
    constructed: list[str] = []

    class _FakeTranscriber:
        def __init__(self, **kwargs):
            constructed.append(backend)
            raise _AbortAfterConstruction

    with (
        patch("escriba.audio.live_capture.StreamingTranscriber", _FakeTranscriber),
        patch("escriba.audio.live_capture._load_mlx_transcriber", return_value=None),
        patch("escriba.audio.live_capture._load_mlx_audio_transcriber", return_value=None),
    ):
        with pytest.raises(_AbortAfterConstruction):
            from escriba.audio.live_capture import run_streaming_capture

            run_streaming_capture(tmp_path, config=config)

    assert constructed, (
        f"StreamingTranscriber was never constructed for backend={backend!r}; "
        "fallback is broken"
    )


def test_mlx_available_uses_mlx_and_skips_faster_whisper(tmp_path: Path) -> None:
    """When mlx-whisper IS available, the mlx class is used and StreamingTranscriber is not."""
    config = _config(tmp_path, "mlx-whisper")
    mlx_constructed: list[bool] = []
    fw_constructed: list[bool] = []

    class _FakeMlxTranscriber:
        def __init__(self, **kwargs):
            mlx_constructed.append(True)
            raise _AbortAfterConstruction

    class _FakeFasterWhisper:
        def __init__(self, **kwargs):
            fw_constructed.append(True)
            raise _AbortAfterConstruction

    with (
        patch("escriba.audio.live_capture.StreamingTranscriber", _FakeFasterWhisper),
        patch("escriba.audio.live_capture._load_mlx_transcriber", return_value=_FakeMlxTranscriber),
    ):
        with pytest.raises(_AbortAfterConstruction):
            from escriba.audio.live_capture import run_streaming_capture

            run_streaming_capture(tmp_path, config=config)

    assert mlx_constructed, "mlx transcriber was never constructed on the happy path"
    assert not fw_constructed, (
        "StreamingTranscriber (faster-whisper) was constructed when mlx was available; "
        "the `if transcriber is None` guard is wrongly shadowing the mlx path"
    )


def _run_capture_expecting_abort(tmp_path: Path, config: AppConfig) -> None:
    from escriba.audio.live_capture import run_streaming_capture

    with pytest.raises(_AbortAfterConstruction):
        run_streaming_capture(tmp_path, config=config)


def test_mlx_audio_available_uses_cohere_transcriber(tmp_path: Path) -> None:
    """live_capture builds the mlx-audio class with the configured preset + dictionary."""
    config = _config(tmp_path, "mlx-audio", "cohere-2b")
    received: list[dict] = []

    class _FakeMlxAudio:
        def __init__(self, **kwargs):
            received.append(kwargs)
            raise _AbortAfterConstruction

    with (
        patch("escriba.audio.live_capture._load_mlx_audio_transcriber", return_value=_FakeMlxAudio),
        patch("escriba.audio.live_capture._load_mlx_transcriber") as load_whisper,
    ):
        _run_capture_expecting_abort(tmp_path, config)

    assert received and received[0]["model_size"] == "cohere-2b"
    assert received[0]["dictionary"] is config.dictionary
    load_whisper.assert_not_called()


def test_mlx_audio_unavailable_falls_back_to_mlx_whisper_default_size(tmp_path: Path) -> None:
    """Without mlx-audio, live_capture uses mlx-whisper with a Whisper size, not a Cohere preset."""
    config = _config(tmp_path, "mlx-audio", "cohere-nano")
    received: list[dict] = []

    class _FakeMlxWhisper:
        def __init__(self, **kwargs):
            received.append(kwargs)
            raise _AbortAfterConstruction

    with (
        patch("escriba.audio.live_capture._load_mlx_audio_transcriber", return_value=None),
        patch("escriba.audio.live_capture._load_mlx_transcriber", return_value=_FakeMlxWhisper),
    ):
        _run_capture_expecting_abort(tmp_path, config)

    assert received and received[0]["model_size"] == "medium"


def test_build_transcriber_selects_mlx_audio(tmp_path: Path) -> None:
    from escriba.app.session import _build_transcriber

    config = _config(tmp_path, "mlx-audio", "cohere-nano")
    with patch(
        "escriba.transcribe.streaming_mlx_audio.StreamingTranscriberMLXAudio"
    ) as mlx_audio_cls, patch(
        "escriba.transcribe.streaming_mlx.StreamingTranscriberMLX"
    ) as whisper_cls:
        result = _build_transcriber(config, realtime_output=False)

    assert result is mlx_audio_cls.return_value
    assert mlx_audio_cls.call_args.kwargs["model_size"] == "cohere-nano"
    assert mlx_audio_cls.call_args.kwargs["dictionary"] is config.dictionary
    whisper_cls.assert_not_called()


def test_build_transcriber_mlx_audio_import_error_falls_back_to_mlx_whisper(
    tmp_path: Path,
) -> None:
    from escriba.app.session import _build_transcriber

    config = _config(tmp_path, "mlx-audio", "cohere-nano")
    with patch(
        "escriba.transcribe.streaming_mlx_audio.StreamingTranscriberMLXAudio",
        side_effect=ImportError("no mlx"),
    ), patch("escriba.transcribe.streaming_mlx.StreamingTranscriberMLX") as whisper_cls:
        result = _build_transcriber(config, realtime_output=False)

    assert result is whisper_cls.return_value
    assert whisper_cls.call_args.kwargs["model_size"] == "medium"


def test_build_transcriber_falls_through_to_faster_whisper(tmp_path: Path) -> None:
    from escriba.app.session import _build_transcriber

    config = _config(tmp_path, "mlx-audio", "cohere-nano")
    with patch(
        "escriba.transcribe.streaming_mlx_audio.StreamingTranscriberMLXAudio",
        side_effect=ImportError("no mlx-audio"),
    ), patch(
        "escriba.transcribe.streaming_mlx.StreamingTranscriberMLX",
        side_effect=ImportError("no mlx-whisper"),
    ), patch("escriba.transcribe.streaming.StreamingTranscriber") as fw_cls:
        result = _build_transcriber(config, realtime_output=False)

    assert result is fw_cls.return_value
    assert fw_cls.call_args.kwargs["model_size"] == "medium"


def test_mlx_audio_loader_returns_none_when_mlx_audio_not_installed() -> None:
    """mlx.core alone (Python 3.10 marker case) must not count as mlx-audio support."""
    from escriba.audio import live_capture

    real_find_spec = live_capture.importlib.util.find_spec

    def fake_find_spec(name: str, *args, **kwargs):
        if name == "mlx_audio.stt":
            return None
        return real_find_spec(name, *args, **kwargs)

    with patch("escriba.audio.live_capture.importlib.util.find_spec", side_effect=fake_find_spec):
        assert live_capture._load_mlx_audio_transcriber() is None


def test_mlx_audio_construction_import_error_falls_back_to_mlx_whisper(tmp_path: Path) -> None:
    """live_capture matches session._build_transcriber: ImportError → mlx-whisper (medium)."""
    config = _config(tmp_path, "mlx-audio", "cohere-nano")
    received: list[dict] = []

    class _BrokenMlxAudio:
        def __init__(self, **kwargs):
            raise ImportError("No module named 'mlx_audio'")

    class _FakeMlxWhisper:
        def __init__(self, **kwargs):
            received.append(kwargs)
            raise _AbortAfterConstruction

    with (
        patch("escriba.audio.live_capture._load_mlx_audio_transcriber", return_value=_BrokenMlxAudio),
        patch("escriba.audio.live_capture._load_mlx_transcriber", return_value=_FakeMlxWhisper),
    ):
        _run_capture_expecting_abort(tmp_path, config)

    assert received and received[0]["model_size"] == "medium"


def test_mlx_audio_and_mlx_whisper_unavailable_fall_back_to_faster_whisper(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path, "mlx-audio", "cohere-nano")
    received: list[dict] = []

    class _FakeFasterWhisper:
        def __init__(self, **kwargs):
            received.append(kwargs)
            raise _AbortAfterConstruction

    with (
        patch("escriba.audio.live_capture._load_mlx_audio_transcriber", return_value=None),
        patch("escriba.audio.live_capture._load_mlx_transcriber", return_value=None),
        patch("escriba.audio.live_capture.StreamingTranscriber", _FakeFasterWhisper),
    ):
        _run_capture_expecting_abort(tmp_path, config)

    assert received and received[0]["model_size"] == "medium"


@pytest.mark.parametrize(
    ("backend", "model_size"),
    [("mlx-audio", "small"), ("mlx-whisper", "cohere-nano"), ("mlx-audio", "attacker/evil-model")],
)
def test_mismatched_cli_overrides_raise_config_validation_error(
    tmp_path: Path, backend: str, model_size: str
) -> None:
    """--backend/--model-size overrides get the same pairing rule as AppConfig."""
    from escriba.audio.live_capture import run_streaming_capture
    from escriba.config import ConfigValidationError

    config = _config(tmp_path, "mlx-whisper", "tiny")
    with (
        patch("escriba.audio.live_capture._load_mlx_audio_transcriber") as load_audio,
        patch("escriba.audio.live_capture._load_mlx_transcriber") as load_whisper,
        patch("escriba.audio.live_capture.StreamingTranscriber") as faster_whisper,
    ):
        with pytest.raises(ConfigValidationError, match="streaming.model_size"):
            run_streaming_capture(
                tmp_path,
                config=config,
                streaming_overrides={"backend": backend, "model_size": model_size},
            )

    load_audio.assert_not_called()
    load_whisper.assert_not_called()
    faster_whisper.assert_not_called()


def test_cli_live_stream_reports_mismatched_overrides_as_bad_parameter(
    tmp_path: Path,
) -> None:
    from typer.testing import CliRunner

    from escriba.cli import app

    with patch("escriba.cli._get_cfg", return_value=_config(tmp_path, "mlx-whisper", "tiny")):
        result = CliRunner().invoke(
            app,
            ["live-stream", "--output-dir", str(tmp_path), "--backend", "mlx-audio", "--model-size", "small"],
        )

    assert result.exit_code == 2
    assert "streaming.model_size" in result.output

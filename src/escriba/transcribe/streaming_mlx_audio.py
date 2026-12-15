"""Streaming transcriber backed by mlx-audio (Cohere Transcribe 2) on Apple Silicon.

Shares the chunk pipeline (decode, retries, clock, metrics, export) with the
mlx-whisper backend via ``MLXStreamingTranscriberBase``; this module only owns
model loading and Cohere-specific inference.
"""

from __future__ import annotations

import gc
import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional

from escriba.config import DictionaryConfig
from escriba.transcribe.config import HallucinationConfig, VADConfig
from escriba.transcribe.metrics import CaptureMetrics
from escriba.transcribe.mlx_audio_models import (
    COHERE_SUPPORTED_LANGUAGES,
    DEFAULT_MLX_AUDIO_MODEL,
    FALLBACK_LANGUAGE,
    MLX_AUDIO_MODEL_REPOS,
    effective_cohere_language,
    is_valid_mlx_audio_model,
    resolve_mlx_audio_repo,
)
from escriba.transcribe.streaming_mlx import (
    ChunkProcessingError,
    MLXStreamingTranscriberBase,
    release_metal_cache,
)
from escriba.transcribe.wav_decode import TARGET_SAMPLE_RATE, resegment_words

logger = logging.getLogger(__name__)

__all__ = [
    "COHERE_SUPPORTED_LANGUAGES",
    "MLX_AUDIO_MODEL_REPOS",
    "StreamingTranscriberMLXAudio",
    "has_cached_weights",
    "hf_hub_offline_for_current_thread",
    "is_valid_mlx_audio_model",
    "load_mlx_audio_model",
]

try:
    import mlx.core as mx

    MLX_CORE_AVAILABLE = True
except ImportError:
    MLX_CORE_AVAILABLE = False
    mx = None  # type: ignore[assignment]

TRANSCRIPT_MODE = "clean"
_THREAD_GATE_MARKER = "_escriba_thread_offline_gate"
_offline_scope = threading.local()
_offline_gate_install_lock = threading.Lock()


def _hf_hub_cache_dir() -> Path:
    from huggingface_hub import constants

    return Path(constants.HF_HUB_CACHE)


def has_cached_weights(repo_id: str, cache_dir: Optional[Path] = None) -> bool:
    """True if some cached snapshot holds ``config.json`` plus ``*.safetensors``.

    Inspects the hub cache directly: ``snapshot_download(local_files_only=True)``
    rejects snapshots missing README/.gitattributes that mlx-audio never fetches.
    """
    root = cache_dir or _hf_hub_cache_dir()
    snapshots = root / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if not snapshots.is_dir():
        return False
    return any(
        (snap / "config.json").is_file() and any(snap.glob("*.safetensors"))
        for snap in snapshots.iterdir()
        if snap.is_dir()
    )


def _install_thread_offline_gate() -> None:
    """Make ``huggingface_hub`` offline mode also honor a per-thread flag.

    Every Hub HTTP request checks ``constants.is_offline_mode()`` in the
    requesting thread, so wrapping it scopes offline mode to one thread
    without touching process-global ``HF_HUB_OFFLINE`` (which would break
    concurrent downloads elsewhere, e.g. the local LLM). Idempotent.
    """
    from huggingface_hub import constants

    with _offline_gate_install_lock:
        if getattr(constants.is_offline_mode, _THREAD_GATE_MARKER, False):
            return
        process_offline_mode = constants.is_offline_mode

        def is_offline_mode() -> bool:
            return bool(getattr(_offline_scope, "active", False)) or process_offline_mode()

        setattr(is_offline_mode, _THREAD_GATE_MARKER, True)
        constants.is_offline_mode = is_offline_mode


@contextmanager
def hf_hub_offline_for_current_thread() -> Iterator[None]:
    """Block Hugging Face Hub network access for the calling thread only."""
    _install_thread_offline_gate()
    previous = getattr(_offline_scope, "active", False)
    _offline_scope.active = True
    try:
        yield
    finally:
        _offline_scope.active = previous


def load_mlx_audio_model(repo_id: str) -> Any:
    """Load an mlx-audio STT model by repo id, offline when weights are cached.

    Always passes the repo id (a raw ``snapshots/<hash>`` path breaks
    mlx-audio's model_type inference). A cached snapshot that fails to load
    offline (e.g. an interrupted download) is retried online so it self-heals.
    """
    from mlx_audio.stt import load

    from escriba.summarize.llm_summary import ensure_hf_hub_token_env

    ensure_hf_hub_token_env()
    if has_cached_weights(repo_id):
        try:
            with hf_hub_offline_for_current_thread():
                return load(repo_id)
        except Exception as exc:
            logger.warning(
                "Cached snapshot of %s appears incomplete (%s); retrying online",
                repo_id,
                exc,
            )
    else:
        logger.info("Downloading mlx-audio model %s (first time only)...", repo_id)
    return load(repo_id)


def _collect_words(result: Any) -> list[dict[str, Any]]:
    words: list[dict[str, Any]] = []
    for segment in getattr(result, "segments", None) or []:
        words.extend(segment.get("words") or [])
    return words


class StreamingTranscriberMLXAudio(MLXStreamingTranscriberBase):
    """Real-time transcription with Cohere Transcribe 2 via mlx-audio."""

    EXPORT_COMPUTE_TYPE = "8bit"

    def __init__(
        self,
        model_size: str = DEFAULT_MLX_AUDIO_MODEL,
        language: str = FALLBACK_LANGUAGE,
        output_file: Optional[Path] = None,
        vad_enabled: bool = True,
        realtime_output: bool = True,
        vad_config: Optional[VADConfig] = None,
        hallucination_config: Optional[HallucinationConfig] = None,
        metrics: Optional[CaptureMetrics] = None,
        dictionary: Optional[DictionaryConfig] = None,
    ):
        if not MLX_CORE_AVAILABLE:
            raise ImportError("mlx-audio backend requires mlx. Install with: uv sync")
        super().__init__(
            model_size=model_size,
            language=language,
            output_file=output_file,
            vad_enabled=vad_enabled,
            realtime_output=realtime_output,
            vad_config=vad_config,
            hallucination_config=hallucination_config,
            metrics=metrics,
            dictionary=dictionary,
        )
        self.effective_language = effective_cohere_language(language)
        self.repo_id = resolve_mlx_audio_repo(model_size)
        self.model: Any = load_mlx_audio_model(self.repo_id)
        logger.info(
            "Using mlx-audio model: %s (language=%s)",
            self.repo_id,
            self.effective_language,
        )

    def _generate(self, audio_np: Any) -> Any:
        model = self.model
        if model is None:
            # Not a transient error: retrying a closed transcriber cannot succeed.
            raise ChunkProcessingError("mlx-audio transcriber is closed")
        return model.generate(
            mx.array(audio_np),
            sample_rate=TARGET_SAMPLE_RATE,
            language=self.effective_language,
            transcript_mode=TRANSCRIPT_MODE,
            word_timestamps=True,
        )

    def _infer_segments(
        self, audio_np: Any, chunk_duration: float
    ) -> list[dict[str, Any]]:
        result = self._call_with_retries(lambda: self._generate(audio_np))
        segments = resegment_words(_collect_words(result))
        if segments:
            return segments
        text = str(getattr(result, "text", "") or "").strip()
        if text:
            return [{"text": text, "start": 0.0, "end": chunk_duration}]
        return []

    def close(self) -> None:
        """Drop the model and release Metal memory. Safe to call repeatedly."""
        with self.lock:
            self.model = None
            gc.collect()
            release_metal_cache()

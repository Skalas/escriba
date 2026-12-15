"""Streaming transcriber using mlx-whisper for Apple Silicon GPU acceleration.

Also hosts ``MLXStreamingTranscriberBase``, the backend-agnostic chunk
pipeline (decode → bounded-retry inference → segment bookkeeping → metrics →
clock advance) shared with the mlx-audio backend.
"""

from __future__ import annotations

import gc
import logging
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, TypeVar

from escriba.config import DictionaryConfig
from escriba.transcribe.config import HallucinationConfig, VADConfig
from escriba.transcribe.metrics import CaptureMetrics
from escriba.transcribe.wav_decode import decode_wav_to_float32_16k

logger = logging.getLogger(__name__)

# Bounded retries for transient Metal / model inference failures.
CHUNK_INFERENCE_MAX_ATTEMPTS = 2
CHUNK_INFERENCE_RETRY_BACKOFF_S = 0.1
TRANSIENT_INFERENCE_ERRORS = (RuntimeError, MemoryError, OSError)

_T = TypeVar("_T")


class ChunkProcessingError(Exception):
    """Raised when a valid audio chunk cannot be transcribed after retries."""


def release_metal_cache() -> None:
    """Best-effort release of cached MLX Metal buffers."""
    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception:
        logger.debug("mx.clear_cache() unavailable or failed", exc_info=True)


# Verificar si mlx-whisper está disponible
try:
    import mlx_whisper

    MLX_AVAILABLE = True
except ImportError:
    MLX_AVAILABLE = False
    mlx_whisper = None

# Map model sizes to HuggingFace repo paths
MLX_MODEL_REPOS = {
    "tiny": "mlx-community/whisper-tiny",
    "tiny.en": "mlx-community/whisper-tiny.en",
    "base": "mlx-community/whisper-base",
    "base.en": "mlx-community/whisper-base.en",
    "small": "mlx-community/whisper-small",
    "small.en": "mlx-community/whisper-small.en",
    "medium": "mlx-community/whisper-medium",
    "medium.en": "mlx-community/whisper-medium.en",
    "large": "mlx-community/whisper-large-v3",
    "large-v2": "mlx-community/whisper-large-v2-mlx",
    "large-v3": "mlx-community/whisper-large-v3",
    "turbo": "mlx-community/whisper-large-v3-turbo",
}


def _mlx_whisper_model_holder() -> Any | None:
    try:
        from mlx_whisper.transcribe import ModelHolder
    except ImportError:
        return None
    return ModelHolder


class MLXStreamingTranscriberBase:
    """Shared chunk pipeline; subclasses implement ``_infer_segments``."""

    EXPORT_DEVICE = "mlx"
    EXPORT_COMPUTE_TYPE = "float16"

    def __init__(
        self,
        model_size: str,
        language: str,
        output_file: Optional[Path] = None,
        vad_enabled: bool = True,
        realtime_output: bool = True,
        vad_config: Optional[VADConfig] = None,
        hallucination_config: Optional[HallucinationConfig] = None,
        metrics: Optional[CaptureMetrics] = None,
        dictionary: Optional[DictionaryConfig] = None,
    ):
        self.model_size = model_size
        self.language = language
        self.output_file = output_file
        self.vad_enabled = vad_enabled
        self.realtime_output = realtime_output
        self.metrics = metrics
        self.vad_config = vad_config or VADConfig.from_env()
        self.hallucination_config = (
            hallucination_config or HallucinationConfig.from_env()
        )
        self.dictionary = dictionary or DictionaryConfig()

        self.transcription_buffer: list[str] = []
        self.segments: list[dict[str, Any]] = []
        self.start_time = time.time()
        self.accumulated_audio_time = 0.0
        self.lock = threading.Lock()

    def _infer_segments(
        self, audio_np: Any, chunk_duration: float
    ) -> list[dict[str, Any]]:
        """Return chunk-relative ``{"text", "start", "end"}`` segments.

        Transient failures should go through ``_call_with_retries`` so they
        surface as ``ChunkProcessingError``.
        """
        raise NotImplementedError

    def close(self) -> None:
        """Release Metal buffers held by inference. Safe to call repeatedly."""
        with self.lock:
            release_metal_cache()

    @staticmethod
    def _call_with_retries(infer: Callable[[], _T]) -> _T:
        """
        Run one inference call with bounded retries on transient failures.

        Raises:
            ChunkProcessingError: When all attempts fail with transient errors.
        """
        for attempt in range(1, CHUNK_INFERENCE_MAX_ATTEMPTS + 1):
            try:
                return infer()
            except TRANSIENT_INFERENCE_ERRORS as exc:
                if attempt < CHUNK_INFERENCE_MAX_ATTEMPTS:
                    logger.warning(
                        "Transient inference error on attempt %d/%d: %s",
                        attempt,
                        CHUNK_INFERENCE_MAX_ATTEMPTS,
                        exc,
                    )
                    time.sleep(CHUNK_INFERENCE_RETRY_BACKOFF_S)
                    continue
                logger.error(
                    "Inference failed after %d attempts",
                    CHUNK_INFERENCE_MAX_ATTEMPTS,
                    exc_info=True,
                )
                raise ChunkProcessingError(
                    f"Inference failed after {CHUNK_INFERENCE_MAX_ATTEMPTS} attempts"
                ) from exc
        raise AssertionError("unreachable")

    def _record_chunk_end(
        self, start_timestamp: Optional[float], had_transcription: bool
    ) -> None:
        if self.metrics and start_timestamp:
            self.metrics.record_chunk_end(
                start_timestamp, had_transcription=had_transcription
            )

    def _record_chunk_failure(self, start_timestamp: Optional[float]) -> None:
        if self.metrics:
            self.metrics.record_error()
        self._record_chunk_end(start_timestamp, had_transcription=False)

    def _store_segments(self, segments: list[dict[str, Any]]) -> list[str]:
        texts: list[str] = []
        for segment in segments:
            text = str(segment.get("text", "")).strip()
            if text:
                text = self.dictionary.apply_replacements(text)
            if text and not self._is_repetitive(text):
                texts.append(text)
                start = float(segment.get("start", 0.0))
                end = float(segment.get("end", start))
                self._handle_transcription(
                    text,
                    self.accumulated_audio_time + start,
                    self.accumulated_audio_time + end,
                )
            elif text:
                logger.debug("Filtered repetitive text: %s...", text[:50])
        return texts

    def process_wav_chunk(self, wav_data: bytes) -> Optional[str]:
        """
        Procesa un chunk de audio en formato WAV.

        Args:
            wav_data: Audio en formato WAV completo (con header)

        Returns:
            Texto transcrito en éxito, o ``None`` cuando el chunk es inválido,
            demasiado pequeño, o la inferencia completa sin detectar voz.

        Raises:
            ChunkProcessingError: La inferencia falló tras reintentos transitorios.
                A diferencia de ``None``, indica que había audio procesable pero
                no se pudo transcribir; el caller no debe tratarlo como silencio.
        """
        start_timestamp = None
        if self.metrics:
            start_timestamp = self.metrics.record_chunk_start()
            self.metrics.record_audio_level(wav_data)

        # Duración real del chunk. Se avanza el reloj por ella en el `finally`
        # incluso si la inferencia falla, para que los chunks posteriores
        # conserven timestamps alineados (#90). 0.0 hasta decodificar el header.
        chunk_duration = 0.0
        try:
            decoded = decode_wav_to_float32_16k(wav_data)
            if decoded is None:
                self._record_chunk_end(start_timestamp, had_transcription=False)
                return None
            audio_np, chunk_duration = decoded

            texts = self._store_segments(
                self._infer_segments(audio_np, chunk_duration)
            )
            result_text = " ".join(texts) if texts else None
            self._record_chunk_end(
                start_timestamp, had_transcription=result_text is not None
            )
            return result_text

        except ChunkProcessingError:
            logger.warning(
                "Chunk transcription failed after retries; %.2fs of audio is "
                "missing from the transcript (clock advanced to preserve sync)",
                chunk_duration,
            )
            self._record_chunk_failure(start_timestamp)
            raise
        except Exception as e:
            logger.error("Error processing WAV chunk: %s", e, exc_info=True)
            self._record_chunk_failure(start_timestamp)
            raise ChunkProcessingError("Unexpected error processing WAV chunk") from e
        finally:
            # Avanzar el reloj por la duración real del chunk aunque la
            # transcripción haya fallado: el audio ya consumió tiempo real, así
            # los timestamps de chunks posteriores no driften por lo perdido.
            if chunk_duration > 0:
                self.accumulated_audio_time += chunk_duration
                if self.metrics:
                    self.metrics.record_audio_duration(chunk_duration)

    def _is_repetitive(self, text: str) -> bool:
        """
        Check if text is repetitive (hallucination pattern).

        Returns:
            True if text appears to be repetitive hallucination
        """
        import re

        # Filter out punctuation-only segments (silence hallucinations like ".")
        stripped = text.strip()
        if not stripped or stripped in {".", "..", "...", ",", "!", "?", "-"}:
            return True

        # Filter if just whitespace and punctuation
        if re.match(r"^[\s\.\,\!\?\-\:\;]+$", stripped):
            return True

        words = text.lower().split()

        # For short texts (< 4 words), check if all words are the same
        if len(words) < 4:
            if len(words) >= 2 and len(set(words)) == 1:
                return True  # e.g., "best best" or "los los los"
            return False

        unique_words = set(words)
        unique_ratio = len(unique_words) / len(words)

        # If very few unique words relative to total, it's repetitive
        # e.g., "best best best best best best" has ratio 1/6 = 0.17
        if unique_ratio < 0.35:
            return True

        # Check for repeating n-grams (phrases)
        # e.g., "y eso era todo y eso era todo y eso era todo"
        for n in [2, 3, 4, 5]:  # Check 2-5 word phrases
            if len(words) >= n * 2:  # Need at least 2 repetitions
                ngrams = [" ".join(words[i : i + n]) for i in range(len(words) - n + 1)]
                ngram_counts: dict[str, int] = {}
                for ng in ngrams:
                    ngram_counts[ng] = ngram_counts.get(ng, 0) + 1

                # If any n-gram appears 3+ times, it's likely repetitive
                max_count = max(ngram_counts.values()) if ngram_counts else 0
                if max_count >= 3:
                    return True

        return False

    def _handle_transcription(
        self, text: str, start_time: float, end_time: float
    ) -> None:
        """Maneja una transcripción parcial."""
        with self.lock:
            self.transcription_buffer.append(text)
            self.segments.append(
                {
                    "start": start_time,
                    "end": end_time,
                    "text": text,
                }
            )

            absolute_start = self.start_time + start_time
            timestamp = time.strftime("%H:%M:%S", time.localtime(absolute_start))

            logger.info("Transcription: [%s] %s", timestamp, text)
            if self.realtime_output:
                print(f"[{timestamp}] {text}", flush=True)

            if self.output_file:
                self._append_to_file(
                    text, absolute_start, absolute_start + (end_time - start_time)
                )

    def _append_to_file(self, text: str, start_time: float, end_time: float) -> None:
        """Escribe transcripción a archivo en tiempo real."""
        output_file = self.output_file
        if output_file is None:
            return
        try:
            output_file.parent.mkdir(parents=True, exist_ok=True)
            timestamp = time.strftime("%H:%M:%S", time.localtime(start_time))
            with output_file.open("a", encoding="utf-8") as f:
                f.write(f"[{timestamp}] {text}\n")
                f.flush()
        except Exception as e:
            logger.error("Error writing to file: %s", e, exc_info=True)

    def get_full_transcript(self) -> str:
        """Obtiene la transcripción completa hasta el momento."""
        with self.lock:
            return " ".join(self.transcription_buffer)

    def export_transcript(self, formats: list[str], output_dir: Path) -> None:
        """Exporta la transcripción en los formatos especificados."""
        from escriba.transcribe.formats import (
            export_to_json,
            export_to_txt,
            export_to_srt,
            export_to_markdown,
        )

        with self.lock:
            segments = self.segments.copy()

        if not segments:
            logger.warning("No segments to export")
            return

        # Metadata para JSON
        metadata = {
            "model": self.model_size,
            "language": self.language,
            "device": self.EXPORT_DEVICE,
            "compute_type": self.EXPORT_COMPUTE_TYPE,
        }

        base_name = datetime.now().strftime("transcript_%Y%m%d_%H%M%S")

        for fmt in formats:
            if fmt == "json":
                output_path = output_dir / f"{base_name}.json"
                export_to_json(segments, output_path, metadata)
            elif fmt == "txt":
                output_path = output_dir / f"{base_name}.txt"
                export_to_txt(segments, output_path)
            elif fmt == "srt":
                output_path = output_dir / f"{base_name}.srt"
                export_to_srt(segments, output_path)
            elif fmt == "markdown":
                output_path = output_dir / f"{base_name}.md"
                export_to_markdown(segments, output_path)


class StreamingTranscriberMLX(MLXStreamingTranscriberBase):
    """
    Transcripción en tiempo real usando mlx-whisper.

    Optimizado para Apple Silicon con aceleración GPU real.
    """

    def __init__(
        self,
        model_size: str = "base",
        language: str = "es",
        output_file: Optional[Path] = None,
        vad_enabled: bool = True,
        realtime_output: bool = True,
        vad_config: Optional[VADConfig] = None,
        hallucination_config: Optional[HallucinationConfig] = None,
        metrics: Optional[CaptureMetrics] = None,
        dictionary: Optional[DictionaryConfig] = None,
    ):
        """
        Inicializa el transcriber MLX.

        Args:
            model_size: Tamaño del modelo (tiny, base, small, medium, large, turbo)
            language: Idioma para transcripción (código ISO 639-1)
            output_file: Archivo donde escribir transcripciones en tiempo real
            vad_enabled: Habilitar Voice Activity Detection
            realtime_output: Mostrar transcripciones en consola en tiempo real
            vad_config: Configuración VAD. Si es None, se carga desde variables de entorno.
            hallucination_config: Configuración para prevención de alucinaciones.
            metrics: Instancia de CaptureMetrics para tracking de métricas (opcional)
        """
        if not MLX_AVAILABLE:
            raise ImportError(
                "mlx-whisper not available. Install with: uv sync"
            )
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

        # Resolve model repo path and cache locally to avoid HF network checks
        repo_id = MLX_MODEL_REPOS.get(
            model_size, f"mlx-community/whisper-{model_size}"
        )
        self.model_path = self._resolve_model_path(repo_id)
        logger.info("Using MLX Whisper model: %s (path: %s)", repo_id, self.model_path)

    @staticmethod
    def _resolve_model_path(repo_id: str) -> str:
        """Resolve HF repo to a local path. Downloads on first use, then uses cache."""
        from huggingface_hub import snapshot_download

        try:
            # Try local cache first (no network)
            return snapshot_download(repo_id, local_files_only=True)
        except Exception:
            # Not cached yet — download once
            logger.info("Downloading model %s (first time only)...", repo_id)
            return snapshot_download(repo_id)

    def close(self) -> None:
        """Drop mlx-whisper's cached weights, then release Metal buffers.

        ``mlx_whisper.transcribe.ModelHolder`` keeps the loaded model alive
        process-wide; ``mx.clear_cache()`` alone would leave it resident.
        """
        with self.lock:
            model_holder = _mlx_whisper_model_holder()
            if model_holder is not None:
                model_holder.model = None
                model_holder.model_path = None
            gc.collect()
        super().close()

    def _whisper_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "path_or_hf_repo": self.model_path,
            "condition_on_previous_text": self.hallucination_config.condition_on_previous_text,
            "no_speech_threshold": self.hallucination_config.no_speech_threshold,
            "compression_ratio_threshold": self.hallucination_config.compression_ratio_threshold,
            "logprob_threshold": self.hallucination_config.logprob_threshold,
            "hallucination_silence_threshold": 2.0,
        }
        if self.language and self.language != "auto":
            kwargs["language"] = self.language
        if self.dictionary.initial_prompt:
            kwargs["initial_prompt"] = self.dictionary.initial_prompt
        return kwargs

    def _infer_segments(
        self, audio_np: Any, chunk_duration: float
    ) -> list[dict[str, Any]]:
        # Audio goes in as a numpy array, avoiding the ffmpeg dependency
        # that mlx_whisper.load_audio() requires.
        kwargs = self._whisper_kwargs()
        result = self._call_with_retries(
            lambda: mlx_whisper.transcribe(audio_np, **kwargs)
        )
        if not result:
            return []
        return list(result.get("segments", []))

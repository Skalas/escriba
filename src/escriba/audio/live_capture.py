from __future__ import annotations

import importlib.util
import logging
import shutil
import struct
import subprocess
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, TYPE_CHECKING

import numpy as np

from escriba.audio.device_detection import auto_detect_devices
from escriba.config import DEFAULT_WHISPER_MODEL_SIZE, validate_backend_model_size
from escriba.summarize import generate_summary
from escriba.transcribe import close_transcriber
from escriba.transcribe.metrics import CaptureMetrics
from escriba.transcribe.streaming import StreamingTranscriber
from escriba.utils.env import (
    get_bool_env,
    get_float_env,
    get_int_env,
    get_str_env,
)
from escriba.watch.watch_folder import watch_folder, wait_for_queue_empty

if TYPE_CHECKING:
    from escriba.config import AppConfig

# Optional backends are imported lazily: openai-whisper/torch (MPS) and
# mlx-whisper each cost ~0.5 s to import, which must not be paid at app
# startup when no streaming transcription is happening. Resolved on demand.
def _load_mlx_transcriber() -> Any | None:
    """Return the mlx-whisper transcriber class, or None if unavailable."""
    try:
        from escriba.transcribe.streaming_mlx import (
            MLX_AVAILABLE,
            StreamingTranscriberMLX,
        )

        return StreamingTranscriberMLX if MLX_AVAILABLE else None
    except ImportError:
        return None


def _load_mlx_audio_transcriber() -> Any | None:
    """Return the mlx-audio (Cohere 2) transcriber class, or None if unavailable."""
    try:
        from escriba.transcribe.streaming_mlx_audio import (
            MLX_CORE_AVAILABLE,
            StreamingTranscriberMLXAudio,
        )

        # mlx.core can exist without mlx-audio (it is gated to Python >= 3.11).
        if not MLX_CORE_AVAILABLE or importlib.util.find_spec("mlx_audio.stt") is None:
            return None
        return StreamingTranscriberMLXAudio
    except ImportError:
        return None


def _build_mlx_audio_transcriber(**kwargs: Any) -> Any | None:
    """Construct the mlx-audio transcriber, or None when the backend is unavailable.

    Mirrors ``session._build_transcriber``: an ImportError at construction
    falls back to mlx-whisper instead of aborting the capture.
    """
    transcriber_cls = _load_mlx_audio_transcriber()
    if transcriber_cls is None:
        return None
    try:
        transcriber = transcriber_cls(**kwargs)
    except ImportError:
        logger.warning("mlx-audio failed to import at load time", exc_info=True)
        return None
    logger.info("Using mlx-audio backend (Cohere Transcribe 2)")
    return transcriber


# Intentar importar ScreenCaptureKit (CLI Swift)
try:
    from escriba.audio.screen_capture import (
        ScreenCaptureAudioCapture,
        check_screen_recording_permission,
        request_screen_recording_permission,
        SWIFT_CLI_AVAILABLE,
    )

    SCREENCAPTUREKIT_AVAILABLE = SWIFT_CLI_AVAILABLE
except ImportError:
    SCREENCAPTUREKIT_AVAILABLE = False
    SWIFT_CLI_AVAILABLE = False

logger = logging.getLogger(__name__)

# The Swift audio-capture CLI always emits 16-bit PCM (2 bytes/sample).
SYSTEM_STREAM_BYTES_PER_SAMPLE = 2


def run_live_capture(
    output_dir: Path,
    combined_transcript: Path | None = None,
    *,
    config: AppConfig | None = None,
) -> None:
    """
    Captura audio en vivo usando ffmpeg y transcribe segmentos (modo legacy).

    Este modo captura audio en segmentos de 30 segundos y los transcribe
    usando Whisper CLI. Tiene mayor latencia que el modo streaming.

    Args:
        output_dir: Directorio donde guardar transcripciones
        combined_transcript: Archivo opcional para transcripción combinada
        config: AppConfig opcional (TOML/env resuelto)
    """
    if config is None:
        from escriba.config import AppConfig

        config = AppConfig.load(None)

    # Detección automática de dispositivos (como Notion AI)
    auto_detect = config.audio.auto_detect_devices

    if auto_detect:
        logger.info("Auto-detecting audio devices...")
        detected_system, detected_mic = auto_detect_devices()
        system_device = detected_system or config.audio.system_device
        mic_device = detected_mic or config.audio.mic_device
        logger.info("Using devices - System: %s, Mic: %s", system_device, mic_device)
    else:
        system_device = config.audio.system_device
        mic_device = config.audio.mic_device

    sample_rate = config.audio.sample_rate
    channels = config.audio.channels
    segment_seconds = get_int_env("SEGMENT_SECONDS", 30, min_value=1)

    # ffmpeg escribe en temp_dir, el mover los completa a watched_dir
    temp_segment_dir = Path(tempfile.mkdtemp(prefix="escriba-temp-"))
    watched_segment_dir = Path(tempfile.mkdtemp(prefix="escriba-watched-"))

    ffmpeg_cmd = _build_ffmpeg_command(
        system_device=system_device,
        mic_device=mic_device,
        sample_rate=sample_rate,
        channels=channels,
        segment_seconds=segment_seconds,
        output_dir=temp_segment_dir,
    )

    stop_event = threading.Event()
    process = subprocess.Popen(ffmpeg_cmd)

    # Thread que mueve segmentos completos de temp a watched
    mover_thread = threading.Thread(
        target=_move_completed_segments,
        args=(temp_segment_dir, watched_segment_dir, stop_event, segment_seconds),
        daemon=False,  # No daemon para poder esperarlo
    )
    mover_thread.start()

    work_queue = None
    worker_thread = None

    try:
        work_queue, worker_thread = watch_folder(
            input_dir=watched_segment_dir,
            output_dir=output_dir,
            combined_transcript=combined_transcript,
            extensions=[".wav"],
            stop_event=stop_event,
            skip_stability_check=True,  # Los archivos ya vienen completos del mover
        )
    except KeyboardInterrupt:
        logger.info("Interrupted, stopping gracefully...")
    finally:
        logger.info("Stopping ffmpeg...")
        stop_event.set()

        # Detener ffmpeg
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                logger.warning("ffmpeg did not stop, killing...")
                process.kill()

        # Esperar a que el mover termine (moverá el último segmento)
        logger.info("Waiting for segment mover to finish...")
        mover_thread.join(timeout=10.0)
        if mover_thread.is_alive():
            logger.warning("Segment mover did not finish in time")
        else:
            logger.info("Segment mover finished")

        # Esperar a que todas las transcripciones terminen
        if work_queue is not None and worker_thread is not None:
            wait_for_queue_empty(work_queue, worker_thread)

        _cleanup_temp_dir(temp_segment_dir, "temp segments")
        _cleanup_temp_dir(watched_segment_dir, "watched segments")
        logger.info("Shutdown complete")


def _build_ffmpeg_command(
    system_device: str,
    mic_device: str,
    sample_rate: int,
    channels: int,
    segment_seconds: int,
    output_dir: Path,
) -> list[str]:
    """
    Construye el comando ffmpeg para captura en modo legacy.

    Args:
        system_device: Índice o nombre del dispositivo de audio del sistema
        mic_device: Índice o nombre del dispositivo de micrófono
        sample_rate: Sample rate en Hz
        channels: Número de canales
        segment_seconds: Duración de cada segmento en segundos
        output_dir: Directorio donde guardar segmentos

    Returns:
        Lista de argumentos para subprocess.Popen
    """
    system_input = _format_device(system_device)
    mic_input = _format_device(mic_device)
    segment_pattern = str(output_dir / "segment_%Y%m%d_%H%M%S.wav")
    return [
        "ffmpeg",
        "-f",
        "avfoundation",
        "-i",
        system_input,
        "-f",
        "avfoundation",
        "-i",
        mic_input,
        "-filter_complex",
        "amix=inputs=2:duration=longest",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "-f",
        "segment",
        "-segment_time",
        str(segment_seconds),
        "-reset_timestamps",
        "1",
        "-strftime",
        "1",
        segment_pattern,
    ]


def _move_completed_segments(
    temp_dir: Path, watched_dir: Path, stop_event: threading.Event, segment_seconds: int
) -> None:
    """
    Mueve segmentos completos de temp_dir a watched_dir.

    Detecta que un segmento está completo cuando:
    - Aparece el siguiente segmento (ffmpeg abrió el nuevo archivo)
    - O después de segment_seconds + margen de seguridad
    """
    watched_dir.mkdir(parents=True, exist_ok=True)
    processed: set[Path] = set()
    last_seen: dict[str, tuple[int, float]] = {}

    while not stop_event.is_set():
        try:
            current_files = sorted(temp_dir.glob("segment_*.wav"))

            for file_path in current_files:
                if file_path in processed:
                    continue

                file_key = file_path.name
                current_size = file_path.stat().st_size
                current_time = time.time()

                # Si es el último archivo en orden, puede estar escribiéndose aún
                is_last = file_path == current_files[-1] if current_files else False

                # Si no es el último, o si pasó suficiente tiempo desde que vimos este archivo
                if not is_last:
                    # No es el último, entonces está completo
                    _move_file(file_path, watched_dir)
                    processed.add(file_path)
                    last_seen.pop(file_key, None)
                else:
                    # Es el último, verifica si está estable
                    if file_key in last_seen:
                        # Ya lo vimos antes, verifica si el tamaño cambió
                        last_size, last_time = last_seen[file_key]
                        if current_size == last_size and current_size > 1024:
                            # Tamaño estable y > 1KB, espera un poco más para asegurar
                            if current_time - last_time > 1.0:  # 1 segundo sin cambios
                                _move_file(file_path, watched_dir)
                                processed.add(file_path)
                                last_seen.pop(file_key, None)
                        else:
                            # Tamaño cambió, actualiza
                            last_seen[file_key] = (current_size, current_time)
                    else:
                        # Primera vez que lo vemos
                        last_seen[file_key] = (current_size, current_time)

            time.sleep(0.5)
        except Exception as e:
            logger.error("Error moving segments: %s", e, exc_info=True)
            time.sleep(1.0)

    # Al detenerse, mueve el último segmento pendiente si existe
    logger.info("Stopping segment mover, moving final segment if any...")
    time.sleep(2.0)  # Espera a que ffmpeg termine de escribir
    final_files = sorted(temp_dir.glob("segment_*.wav"))
    logger.info(
        f"Found {len(final_files)} files in temp dir, {len(processed)} already processed"
    )

    for file_path in final_files:
        if file_path not in processed:
            logger.info("Attempting to move final segment: %s", file_path.name)
            # Espera a que el archivo se estabilice (ffmpeg puede estar cerrando)
            moved = False
            for attempt in range(10):
                try:
                    size1 = file_path.stat().st_size
                    time.sleep(0.5)
                    size2 = file_path.stat().st_size
                    if size1 == size2 and size1 > 1024:
                        _move_file(file_path, watched_dir)
                        logger.info(
                            f"Moved final segment: {file_path.name} ({size1} bytes)"
                        )
                        moved = True
                        break
                    elif size1 != size2:
                        logger.debug(
                            f"File still changing: {size1} -> {size2}, waiting..."
                        )
                except FileNotFoundError:
                    logger.warning("File disappeared: %s", file_path.name)
                    break
                except Exception as e:
                    logger.error(
                        f"Error checking final segment {file_path}: {e}", exc_info=True
                    )
                    break

            if not moved:
                logger.warning("Could not stabilize final segment: %s", file_path.name)


def _move_file(source: Path, dest_dir: Path) -> None:
    """Mueve un archivo de source a dest_dir."""
    try:
        dest = dest_dir / source.name
        shutil.move(str(source), str(dest))
        logger.info("Moved completed segment: %s -> %s", source.name, dest)
    except Exception as e:
        logger.error("Failed to move %s: %s", source, e, exc_info=True)


def _format_device(device: str) -> str:
    """
    Formatea un dispositivo de audio para uso con ffmpeg.

    Args:
        device: Índice o nombre del dispositivo

    Returns:
        String formateado para ffmpeg (ej: ":0" o nombre completo)
    """
    device = device.strip()
    if device.startswith(":") or device.startswith("["):
        return device
    if device.isdigit():
        return f":{device}"
    return device


def _stop_capture_quietly(screen_capture) -> None:
    """Stop a screen-capture object, swallowing errors.

    Used on give-up paths before dropping the reference: nulling without
    stopping first leaks the live Swift child (the outer ``finally`` can no
    longer reach it once the reference is ``None``).
    """
    if not screen_capture:
        return
    try:
        screen_capture.stop()
    except Exception:
        logger.warning("Failed to stop screen capture during give-up", exc_info=True)


def _resample_int16(samples: np.ndarray, target_len: int) -> np.ndarray:
    """Linear-resample an int16 mono array to ``target_len`` samples.

    Used to reconcile the system stream (captured at the configured
    ``sample_rate``) with the mic stream (delivered by ffmpeg at the WAV's
    actual rate) so that equal *durations* — not equal byte counts — are mixed.
    """
    if target_len <= 0:
        return np.array([], dtype=np.int16)
    if len(samples) == target_len:
        return samples
    if len(samples) == 0:
        return np.zeros(target_len, dtype=np.int16)
    src_positions = np.linspace(0.0, len(samples) - 1, num=target_len)
    resampled = np.interp(
        src_positions, np.arange(len(samples)), samples.astype(np.float32)
    )
    return resampled.astype(np.int16)


def _parse_live_wav_header(wav_header: bytes) -> tuple[int, int, int, int] | None:
    """Validate the ffmpeg WAV header before deriving chunk sizes from it."""
    if len(wav_header) < 44:
        logger.error("Could not read complete WAV header")
        return None
    if wav_header[:4] != b"RIFF" or wav_header[8:12] != b"WAVE":
        logger.error("Invalid WAV header from ffmpeg")
        return None

    n_channels = struct.unpack("<H", wav_header[22:24])[0]
    file_sample_rate = struct.unpack("<I", wav_header[24:28])[0]
    bits_per_sample = struct.unpack("<H", wav_header[34:36])[0]
    bytes_per_sample = bits_per_sample // 8
    if (
        n_channels <= 0
        or file_sample_rate <= 0
        or bits_per_sample not in (8, 16, 32)
        or bytes_per_sample <= 0
    ):
        logger.error(
            "Invalid WAV stream parameters: channels=%s sample_rate=%s bits=%s",
            n_channels,
            file_sample_rate,
            bits_per_sample,
        )
        return None
    return n_channels, file_sample_rate, bits_per_sample, bytes_per_sample


def mix_audio(
    system: np.ndarray, mic: np.ndarray, mic_boost: float = 1.2
) -> np.ndarray:
    """
    Mezcla audio del sistema y micrófono con normalización dinámica.

    Aplica un boost al micrófono (usualmente más bajo que el sistema),
    mezcla ambos canales y normaliza para evitar clipping.

    Args:
        system: Array numpy con audio del sistema (int16)
        mic: Array numpy con audio del micrófono (int16)
        mic_boost: Factor de boost para el micrófono (default: 1.2)

    Returns:
        Array numpy con audio mezclado (int16)
    """
    # Manejar arrays vacíos
    if len(system) == 0 or len(mic) == 0:
        # Si alguno está vacío, retornar array vacío del mismo tipo
        return np.array([], dtype=np.int16)

    if len(system) != len(mic):
        raise ValueError(
            f"system and mic arrays must have equal length, got {len(system)} and {len(mic)}"
        )

    # Boost del micrófono (usualmente más bajo que sistema)
    mic_boosted = mic.astype(np.float32) * mic_boost

    # Mezclar en float32 para evitar overflow
    mixed = system.astype(np.float32) + mic_boosted

    # Normalizar para evitar clipping
    peak = np.abs(mixed).max()
    if peak > 32767.0:
        # Escalar para que el pico máximo sea 32767
        mixed = mixed * (32767.0 / peak)

    # Convertir de vuelta a int16
    return mixed.astype(np.int16)


class ChunkPump:
    """Buffer accumulation and duration-aligned chunk slicing for mixed capture."""

    def __init__(
        self,
        *,
        mic_chunk_bytes: int,
        system_chunk_bytes: int,
        pcm_chunk_bytes: int | None = None,
    ) -> None:
        """Configure per-stream chunk byte counts for equal-duration slices."""
        self.mic_chunk_bytes = mic_chunk_bytes
        self.system_chunk_bytes = system_chunk_bytes
        self.pcm_chunk_bytes = pcm_chunk_bytes or mic_chunk_bytes
        self._lock = threading.Lock()
        self.system_audio_buffer = bytearray()
        self.mic_audio_buffer = bytearray()
        self.pcm_buffer = bytearray()

    def append_mic(self, data: bytes) -> None:
        """Append raw mic PCM bytes from ffmpeg stdout."""
        with self._lock:
            self.mic_audio_buffer.extend(data)

    def append_system(self, data: bytes) -> None:
        """Append raw system PCM bytes from the Swift CLI callback."""
        with self._lock:
            self.system_audio_buffer.extend(data)

    def clear_system(self) -> None:
        """Drop buffered system audio (used after Swift CLI restart)."""
        with self._lock:
            self.system_audio_buffer.clear()

    def system_buffer_size(self) -> int:
        """Return current system buffer length (for debug logging)."""
        with self._lock:
            return len(self.system_audio_buffer)

    def try_pop_mixed_chunks(self) -> tuple[bytes, bytes] | None:
        """Pop equal-duration system + mic chunks when both streams are ready."""
        with self._lock:
            if (
                len(self.system_audio_buffer) >= self.system_chunk_bytes
                and len(self.mic_audio_buffer) >= self.mic_chunk_bytes
            ):
                system_chunk = bytes(
                    self.system_audio_buffer[: self.system_chunk_bytes]
                )
                mic_chunk = bytes(self.mic_audio_buffer[: self.mic_chunk_bytes])
                del self.system_audio_buffer[: self.system_chunk_bytes]
                del self.mic_audio_buffer[: self.mic_chunk_bytes]
                return system_chunk, mic_chunk
        return None

    def try_pop_mic_only(self) -> bytes | None:
        """Pop a mic chunk only when no system audio is buffered."""
        with self._lock:
            if self.system_audio_buffer:
                return None
            if len(self.mic_audio_buffer) >= self.mic_chunk_bytes:
                chunk = bytes(self.mic_audio_buffer[: self.mic_chunk_bytes])
                del self.mic_audio_buffer[: self.mic_chunk_bytes]
                return chunk
        return None

    def try_pop_system_only(self) -> bytes | None:
        """Pop a system chunk when the microphone is silent."""
        with self._lock:
            if len(self.system_audio_buffer) >= self.system_chunk_bytes:
                chunk = bytes(self.system_audio_buffer[: self.system_chunk_bytes])
                del self.system_audio_buffer[: self.system_chunk_bytes]
                return chunk
        return None

    def has_system_data(self) -> bool:
        """True when any system audio bytes are buffered."""
        with self._lock:
            return len(self.system_audio_buffer) > 0

    def mic_buffer_empty(self) -> bool:
        """True when no mic audio bytes are buffered."""
        with self._lock:
            return len(self.mic_audio_buffer) == 0

    def append_pcm(self, data: bytes) -> None:
        """Append mic-only PCM when ScreenCaptureKit is inactive."""
        with self._lock:
            self.pcm_buffer.extend(data)

    def try_pop_pcm_chunk(self) -> bytes | None:
        """Pop a mic-only chunk sized for the ffmpeg WAV rate."""
        with self._lock:
            if len(self.pcm_buffer) >= self.pcm_chunk_bytes:
                chunk = bytes(self.pcm_buffer[: self.pcm_chunk_bytes])
                del self.pcm_buffer[: self.pcm_chunk_bytes]
                return chunk
        return None


class CaptureSupervisor:
    """Swift-CLI spawn monitor/restart and ffmpeg stderr drain."""

    def __init__(
        self,
        stop_event: threading.Event,
        *,
        max_retries: int = 3,
        poll_interval: float = 5.0,
    ) -> None:
        """Create a supervisor bound to the capture stop event."""
        self.stop_event = stop_event
        self.max_retries = max_retries
        self.poll_interval = poll_interval
        self.stderr_tail: deque[str] = deque(maxlen=50)
        self._stderr_thread: threading.Thread | None = None
        self._monitor_thread: threading.Thread | None = None
        self.screen_capture: Any | None = None
        self.retry_count = 0

    def start_stderr_drain(self, process: subprocess.Popen) -> None:
        """Drain ffmpeg stderr into a bounded tail for post-mortem logs."""

        def read_stderr() -> None:
            if process.stderr:
                for line in iter(process.stderr.readline, b""):
                    if line:
                        line_str = line.decode("utf-8", errors="ignore").strip()
                        self.stderr_tail.append(line_str)
                        if (
                            "error" in line_str.lower()
                            or "warning" in line_str.lower()
                            or "failed" in line_str.lower()
                        ):
                            logger.warning("ffmpeg: %s", line_str)
                        else:
                            logger.debug("ffmpeg: %s", line_str)

        self._stderr_thread = threading.Thread(target=read_stderr, daemon=True)
        self._stderr_thread.start()

    def start_swift_monitor(
        self,
        screen_capture: Any,
        chunk_pump: ChunkPump,
    ) -> None:
        """Monitor the Swift CLI and restart it with exponential backoff."""
        self.screen_capture = screen_capture

        def monitor_swift_cli() -> None:
            nonlocal screen_capture

            if not screen_capture:
                return

            while not self.stop_event.is_set():
                if self.stop_event.wait(self.poll_interval):
                    break

                if self.stop_event.is_set():
                    break

                if screen_capture and screen_capture.process:
                    if screen_capture.process.poll() is not None:
                        if self.retry_count < self.max_retries:
                            self.retry_count += 1
                            backoff_time = min(2.0**self.retry_count, 10.0)

                            logger.warning(
                                "Swift CLI process ended unexpectedly. "
                                "Attempting to restart (%d/%d) "
                                "after %.1fs...",
                                self.retry_count,
                                self.max_retries,
                                backoff_time,
                            )

                            if self.stop_event.wait(backoff_time):
                                break

                            chunk_pump.clear_system()

                            if self.stop_event.is_set():
                                break

                            if screen_capture.restart():
                                logger.info("✓ Swift CLI restarted successfully")
                                self.retry_count = 0
                            else:
                                logger.error(
                                    "Failed to restart Swift CLI (%d/%d)",
                                    self.retry_count,
                                    self.max_retries,
                                )
                        else:
                            logger.error(
                                "Max retries (%d) reached for Swift CLI. "
                                "Continuing with microphone-only capture.",
                                self.max_retries,
                            )
                            _stop_capture_quietly(screen_capture)
                            screen_capture = None
                            self.screen_capture = None
                            break
                elif screen_capture and not screen_capture.is_capturing:
                    if self.retry_count < self.max_retries:
                        self.retry_count += 1
                        logger.warning(
                            "Swift CLI not capturing. Attempting restart (%d/%d)...",
                            self.retry_count,
                            self.max_retries,
                        )
                        if screen_capture.restart():
                            logger.info("✓ Swift CLI restarted successfully")
                            self.retry_count = 0
                        else:
                            logger.error(
                                "Failed to restart Swift CLI (%d/%d)",
                                self.retry_count,
                                self.max_retries,
                            )
                    else:
                        logger.error("Max retries reached for Swift CLI")
                        _stop_capture_quietly(screen_capture)
                        screen_capture = None
                        self.screen_capture = None
                        break

        self._monitor_thread = threading.Thread(target=monitor_swift_cli, daemon=True)
        self._monitor_thread.start()
        logger.debug("Started Swift CLI monitoring thread")

    def join_stderr(self, timeout: float = 2.0) -> None:
        """Wait briefly for the stderr drain thread to finish."""
        try:
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=timeout)
        except Exception:
            logger.debug("Failed to join ffmpeg stderr thread", exc_info=True)


def run_streaming_capture(
    output_dir: Path,
    combined_transcript: Path | None = None,
    *,
    config: AppConfig | None = None,
    streaming_overrides: dict[str, object] | None = None,
) -> None:
    """
    Captura y transcribe audio en tiempo real usando streaming.

    Similar a Notion AI Meeting Notes, procesa chunks pequeños (1-3s)
    y muestra transcripciones mientras ocurre la llamada.
    """
    if config is None:
        from escriba.config import AppConfig

        config = AppConfig.load(None)
    overrides = streaming_overrides or {}

    # Detección automática de dispositivos (como Notion AI)
    auto_detect = config.audio.auto_detect_devices

    if auto_detect:
        logger.info("Auto-detecting audio devices...")
        detected_system, detected_mic = auto_detect_devices()
        system_device = detected_system or config.audio.system_device
        mic_device = detected_mic or config.audio.mic_device
        logger.info("Using devices - System: %s, Mic: %s", system_device, mic_device)

        # ScreenCaptureKit captura el audio del sistema directamente
        # No necesitamos un dispositivo virtual
        logger.info(
            "Using ScreenCaptureKit for system audio capture (no virtual device needed)"
        )
    else:
        system_device = config.audio.system_device
        mic_device = config.audio.mic_device

    sample_rate = config.audio.sample_rate
    channels = config.audio.channels

    raw_chunk_duration = overrides.get(
        "chunk_duration", config.streaming.chunk_duration
    )
    if isinstance(raw_chunk_duration, (int, float, str)):
        chunk_duration = float(raw_chunk_duration)
    else:
        chunk_duration = float(config.streaming.chunk_duration)
    model_size = str(overrides.get("model_size", config.streaming.model_size))
    language = str(overrides.get("language", config.streaming.language))
    device = str(overrides.get("device", config.streaming.device))
    backend = str(overrides.get("backend", config.streaming.backend))
    vad_enabled = bool(overrides.get("vad_enabled", config.streaming.vad_enabled))
    realtime_output = bool(
        overrides.get("realtime_output", config.streaming.realtime_output)
    )
    export_formats = overrides.get("export_formats", config.streaming.export_formats)
    if not isinstance(export_formats, list):
        export_formats = config.streaming.export_formats

    show_metrics = bool(overrides.get("show_metrics", config.streaming.show_metrics))
    summarize_enabled = bool(overrides.get("summarize", config.streaming.summarize))
    summary_model = str(overrides.get("summary_model", config.streaming.summary_model))
    speaker_mode = str(overrides.get("speaker_mode", config.streaming.speaker.mode))
    # CLI overrides bypass AppConfig.validate(); apply the same pairing rule.
    validate_backend_model_size(backend, model_size)

    # Configurar archivo de salida
    output_file = combined_transcript or output_dir / "live_transcription.txt"

    # Crear instancia de métricas si está habilitado
    metrics = CaptureMetrics() if show_metrics else None

    transcriber: Any | None = None

    # Inicializar transcriber según el backend
    if backend == "mlx-audio":
        transcriber = _build_mlx_audio_transcriber(
            model_size=model_size,
            language=language,
            output_file=output_file,
            vad_enabled=vad_enabled,
            realtime_output=realtime_output,
            metrics=metrics,
            hallucination_config=config.hallucination,
            dictionary=config.dictionary,
        )
        if transcriber is None:
            logger.warning(
                "mlx-audio backend requested but not available. "
                "Falling back to mlx-whisper (model_size=%s).",
                DEFAULT_WHISPER_MODEL_SIZE,
            )
            backend = "mlx-whisper"
            model_size = DEFAULT_WHISPER_MODEL_SIZE

    if backend == "mlx-whisper":
        mlx_transcriber_cls = _load_mlx_transcriber()
        if mlx_transcriber_cls is None:
            logger.warning(
                "mlx-whisper backend requested but not available. "
                "Falling back to faster-whisper. "
                "Install: pip install mlx-whisper"
            )
            backend = "faster-whisper"
        else:
            logger.info("Using mlx-whisper backend (Apple Silicon GPU optimized)")
            transcriber = mlx_transcriber_cls(
                model_size=model_size,
                language=language,
                output_file=output_file,
                vad_enabled=vad_enabled,
                realtime_output=realtime_output,
                metrics=metrics,
                hallucination_config=config.hallucination,
            )
    elif backend == "openai-whisper":
        logger.warning(
            "openai-whisper backend has been removed. "
            "Falling back to faster-whisper. "
            "Use 'mlx-whisper' (recommended on Apple Silicon) or 'faster-whisper' instead."
        )
        backend = "faster-whisper"

    if transcriber is None:
        # faster-whisper: explicit default and fallback for unavailable/removed backends
        logger.info("Using faster-whisper backend (CPU optimized)")
        transcriber = StreamingTranscriber(
            model_size=model_size,
            language=language,
            output_file=output_file,
            device=device,
            vad_enabled=vad_enabled,
            realtime_output=realtime_output,
            metrics=metrics,
            speaker_mode=speaker_mode,
            speaker_threshold=config.streaming.speaker.threshold,
            vad_config=config.vad,
            hallucination_config=config.hallucination,
        )

    # Verificar si debemos usar Swift CLI para audio del sistema
    use_screen_capture = SCREENCAPTUREKIT_AVAILABLE and config.audio.audio_source in ("system", "both")

    # Por defecto usamos ScreenCaptureKit (mismo que Notion): captura sistema fiable.
    # Core Audio Taps en algunos macOS devuelve silencio; usar USE_CORE_AUDIO_TAPS=1 para probarlo.
    use_screen_capture_kit = not (
        overrides.get("use_core_audio_taps") is True
        or get_bool_env("USE_CORE_AUDIO_TAPS", False)
    )

    if use_screen_capture:
        # Verificar permisos de Screen Recording
        if not check_screen_recording_permission():
            logger.warning("Screen Recording permission not granted")
            request_screen_recording_permission()
            logger.info("Will attempt to use ScreenCaptureKit anyway...")

    # Validar que tenemos un dispositivo de micrófono
    if not mic_device:
        logger.error(
            "No microphone device detected or configured.\n"
            "Run 'ffmpeg -f avfoundation -list_devices true -i \"\"' to see available devices.\n"
            "Then set AUDIO_MIC_DEVICE=<index> in your environment or config."
        )
        raise RuntimeError("No microphone device available")

    logger.info("Using microphone device: %s", mic_device)

    # Construir comando ffmpeg para streaming (solo micrófono)
    ffmpeg_cmd = _build_streaming_ffmpeg_command(
        system_device=system_device,
        mic_device=mic_device,
        sample_rate=sample_rate,
        channels=channels,
        chunk_duration=chunk_duration,
    )
    logger.info("ffmpeg command: %s", ' '.join(ffmpeg_cmd))

    stop_event = threading.Event()
    process = None
    screen_capture = None
    # transcriber already initialized above

    try:
        logger.info("Starting streaming capture...")
        logger.info("Chunk duration: %ss", chunk_duration)
        logger.info("Model: %s, Language: %s", model_size, language)
        logger.info("Output file: %s", output_file)

        if use_screen_capture:
            logger.info(
                "Using Swift CLI (%s) for system audio + ffmpeg for microphone",
                "ScreenCaptureKit" if use_screen_capture_kit else "Core Audio Taps",
            )
        else:
            logger.info("Using ffmpeg for microphone only")
            logger.info("ffmpeg command: %s", ' '.join(ffmpeg_cmd))

        chunk_pump_holder: list[ChunkPump | None] = [None]
        supervisor = CaptureSupervisor(stop_event)

        # Iniciar ScreenCaptureKit si está disponible
        if use_screen_capture:
            try:

                def system_audio_callback(pcm_data: bytes):
                    """Callback para audio del sistema desde ScreenCaptureKit"""
                    pump = chunk_pump_holder[0]
                    if pump is None:
                        return
                    pump.append_system(pcm_data)
                    system_buffer_size = pump.system_buffer_size()
                    if system_buffer_size % 64000 == 0:
                        logger.debug(
                            "System audio buffer: %s bytes", system_buffer_size
                        )

                screen_capture = ScreenCaptureAudioCapture(
                    sample_rate=sample_rate,
                    channels=channels,
                    audio_callback=system_audio_callback,
                    use_screen_capture=use_screen_capture_kit,
                )

                if screen_capture.start():
                    logger.info(
                        "✓ Swift CLI (ScreenCaptureKit) started for system audio"
                    )
                else:
                    logger.warning(
                        "⚠️  Failed to start ScreenCaptureKit.\n"
                        "   Continuing with microphone-only capture.\n"
                        "   System audio will not be captured."
                    )
                    screen_capture = None
            except Exception as e:
                logger.error("Error starting ScreenCaptureKit: %s", e, exc_info=True)
                screen_capture = None

        # Iniciar ffmpeg con stdout como pipe (micrófono)
        process = subprocess.Popen(
            ffmpeg_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,  # Sin buffering
        )

        supervisor.start_stderr_drain(process)

        # Leer stream de audio desde stdout
        # ffmpeg con -f wav - escribe un WAV continuo con header al inicio
        logger.info("Capturing and transcribing audio... Press Ctrl+C to stop")

        # Leer header WAV completo (44 bytes típicamente) del micrófono
        # ffmpeg siempre envía header WAV, incluso cuando usamos ScreenCaptureKit
        wav_header = b""
        while len(wav_header) < 44 and not stop_event.is_set():
            poll_result = process.poll()
            if poll_result is not None:
                logger.error(
                    f"ffmpeg process died while reading WAV header. Exit code: {poll_result}"
                )
                # Give stderr_thread time to read, then dump what we have
                time.sleep(0.5)
                if process.stderr:
                    try:
                        remaining = process.stderr.read()
                        if remaining:
                            logger.error(
                                f"ffmpeg stderr (remaining):\n{remaining.decode('utf-8', errors='ignore')}"
                            )
                    except Exception:
                        pass
                logger.error(
                    f"ffmpeg command was: {' '.join(ffmpeg_cmd)}\n"
                    f"This usually means the microphone device could not be opened.\n"
                    f"Run 'ffmpeg -f avfoundation -list_devices true -i \"\"' to see available devices."
                )
                return
            stdout = process.stdout
            if stdout is None:
                logger.error("ffmpeg stdout pipe is unavailable")
                return
            chunk = stdout.read(44 - len(wav_header))
            if not chunk:
                if stop_event.is_set():
                    return
                time.sleep(0.1)
                continue
            wav_header += chunk

        parsed_header = _parse_live_wav_header(wav_header)
        if parsed_header is None:
            return

        n_channels, file_sample_rate, bits_per_sample, bytes_per_sample = parsed_header

        logger.info(
            f"WAV format: {n_channels} channels, {file_sample_rate} Hz, {bits_per_sample} bits"
        )

        # Calcular tamaño de chunk de audio (en bytes de datos PCM) para el
        # micrófono, derivado del rate real del WAV de ffmpeg.
        chunk_audio_bytes = int(
            file_sample_rate * n_channels * bytes_per_sample * chunk_duration
        )
        if chunk_audio_bytes <= 0:
            logger.error("Invalid chunk size calculated from WAV header")
            return

        # El stream de sistema lo entrega el Swift CLI al `sample_rate`
        # configurado (int16, `channels` canales), que puede diferir del rate
        # real del micrófono. Calcular su chunk por su PROPIO rate para mezclar
        # duraciones iguales, no bytes iguales (evita drift progresivo).
        system_chunk_bytes = int(
            sample_rate * channels * SYSTEM_STREAM_BYTES_PER_SAMPLE * chunk_duration
        )
        if file_sample_rate != sample_rate:
            logger.warning(
                "Sample rate mismatch: mic WAV=%dHz, system/config=%dHz. "
                "Sizing chunks per-stream by duration and resampling system "
                "audio to the mic rate before mixing.",
                file_sample_rate,
                sample_rate,
            )

        # Persist full session audio for optional diarization (post-run).
        session_wav_path = output_dir / f"session_{int(time.time())}.wav"
        session_wav_writer = None
        try:
            import wave

            session_wav_path.parent.mkdir(parents=True, exist_ok=True)
            session_wav_writer = wave.open(str(session_wav_path), "wb")
            session_wav_writer.setnchannels(n_channels)
            session_wav_writer.setsampwidth(bytes_per_sample)
            session_wav_writer.setframerate(file_sample_rate)
            logger.info("Recording session audio to: %s", session_wav_path)
        except Exception:
            logger.warning("Failed to open session WAV for diarization (continuing)")
            session_wav_writer = None

        chunk_pump = ChunkPump(
            mic_chunk_bytes=chunk_audio_bytes,
            system_chunk_bytes=system_chunk_bytes,
            pcm_chunk_bytes=chunk_audio_bytes,
        )
        chunk_pump_holder[0] = chunk_pump
        if use_screen_capture and screen_capture:
            supervisor.start_swift_monitor(screen_capture, chunk_pump)

        warned_no_system_audio = [False]
        logged_system_audio_ok = [False]
        system_amplitude_log_count = [0]

        # Thread para leer y procesar chunks
        def process_audio_stream(transcriber_local: Any) -> None:
            nonlocal screen_capture

            logger.debug("process_audio_stream started")
            iteration = 0

            while not stop_event.is_set():
                iteration += 1
                poll_result = process.poll()
                if poll_result is not None:
                    logger.error(
                        "ffmpeg process died unexpectedly after %d iterations. "
                        "Exit code: %s",
                        iteration,
                        poll_result,
                    )
                    logger.error("ffmpeg command was: %s", ' '.join(ffmpeg_cmd))
                    if supervisor.stderr_tail:
                        logger.error(
                            "ffmpeg stderr (recent):\n%s",
                            "\n".join(supervisor.stderr_tail),
                        )
                    if process.stderr:
                        try:
                            stderr_data = process.stderr.read()
                            if stderr_data:
                                stderr_text = stderr_data.decode(
                                    "utf-8", errors="ignore"
                                )
                                logger.error("ffmpeg stderr output:\n%s", stderr_text)
                        except Exception as e:
                            logger.error("Could not read ffmpeg stderr: %s", e)
                    break

                stdout = process.stdout
                if stdout is None:
                    logger.error("ffmpeg stdout pipe is unavailable")
                    break

                chunk = stdout.read(8192)

                active_capture = supervisor.screen_capture or screen_capture
                if active_capture and active_capture.is_capturing:
                    if chunk:
                        chunk_pump.append_mic(chunk)
                    mixed = chunk_pump.try_pop_mixed_chunks()
                    if mixed is not None:
                        system_chunk, mic_chunk = mixed
                        if not logged_system_audio_ok[0]:
                            logger.info(
                                "System audio (Core Audio Taps) + mic: mixing and recording"
                            )
                            logged_system_audio_ok[0] = True

                        system_array = np.frombuffer(system_chunk, dtype=np.int16)
                        mic_array = np.frombuffer(mic_chunk, dtype=np.int16)

                        if len(system_array) != len(mic_array):
                            system_array = _resample_int16(
                                system_array, len(mic_array)
                            )

                        if system_amplitude_log_count[0] < 5:
                            sys_max = int(np.abs(system_array).max())
                            logger.info(
                                "System chunk amplitude (max abs): %d (0 = silence from tap)",
                                sys_max,
                            )
                            if sys_max == 0 and system_amplitude_log_count[0] == 0:
                                logger.warning(
                                    "System audio is silence. Check permissions: "
                                    "System Settings > Privacy & Security > Screen & System Audio Recording — "
                                    "add your terminal app (Terminal, iTerm, Cursor) and enable it. Restart the terminal after granting."
                                )
                            system_amplitude_log_count[0] += 1

                        mic_boost = get_float_env(
                            "AUDIO_MIC_BOOST", 1.2, min_value=0.1, max_value=5.0
                        )
                        combined_array = mix_audio(system_array, mic_array, mic_boost)
                        combined_chunk = combined_array.tobytes()

                        wav_chunk = _create_wav_chunk(
                            wav_header,
                            combined_chunk,
                            n_channels,
                            file_sample_rate,
                            bits_per_sample,
                        )

                        try:
                            logger.debug(
                                "🎵 Processing COMBINED audio: System=%d bytes, "
                                "Mic=%d bytes, Combined=%d bytes",
                                len(system_chunk),
                                len(mic_chunk),
                                len(combined_chunk),
                            )
                            if session_wav_writer:
                                session_wav_writer.writeframes(combined_chunk)
                            result = transcriber_local.process_wav_chunk(wav_chunk)
                            if result:
                                logger.info("✅ Transcription (combined): %s", result)
                            else:
                                logger.debug(
                                    "No transcription result (silence or VAD filtered)"
                                )
                        except Exception as e:
                            logger.error(
                                "Error processing audio chunk: %s", e, exc_info=True
                            )
                    else:
                        mic_only_chunk = chunk_pump.try_pop_mic_only()
                        if mic_only_chunk is not None:
                            if not warned_no_system_audio[0]:
                                logger.warning(
                                    "No system audio from Swift CLI (Core Audio Taps). "
                                    "Recording mic only. Check Audio Capture permission and that audio is playing."
                                )
                                warned_no_system_audio[0] = True
                            logger.debug(
                                "⚠️  No system audio available, processing microphone only"
                            )

                            wav_chunk = _create_wav_chunk(
                                wav_header,
                                mic_only_chunk,
                                n_channels,
                                file_sample_rate,
                                bits_per_sample,
                            )

                            try:
                                logger.debug(
                                    "🎤 Processing microphone-only chunk: %d bytes",
                                    len(mic_only_chunk),
                                )
                                if session_wav_writer:
                                    session_wav_writer.writeframes(mic_only_chunk)
                                result = transcriber_local.process_wav_chunk(wav_chunk)
                                if result:
                                    logger.info(
                                        "✅ Transcription result (mic only): %s", result
                                    )
                            except Exception as e:
                                logger.error(
                                    "Error processing mic-only chunk: %s",
                                    e,
                                    exc_info=True,
                                )
                        else:
                            system_chunk = None
                            if chunk_pump.mic_buffer_empty():
                                system_chunk = chunk_pump.try_pop_system_only()
                            if system_chunk is not None:
                                logger.debug(
                                    "🔊 Processing system audio only (no microphone)"
                                )

                                if file_sample_rate != sample_rate:
                                    system_array = np.frombuffer(
                                        system_chunk, dtype=np.int16
                                    )
                                    target_len = int(
                                        len(system_array)
                                        * file_sample_rate
                                        / sample_rate
                                    )
                                    system_chunk = _resample_int16(
                                        system_array, target_len
                                    ).tobytes()

                                wav_chunk = _create_wav_chunk(
                                    wav_header,
                                    system_chunk,
                                    n_channels,
                                    file_sample_rate,
                                    bits_per_sample,
                                )

                                try:
                                    logger.debug(
                                        "🔊 Processing system-only chunk: %d bytes",
                                        len(system_chunk),
                                    )
                                    if session_wav_writer:
                                        session_wav_writer.writeframes(system_chunk)
                                    result = transcriber_local.process_wav_chunk(
                                        wav_chunk
                                    )
                                    if result:
                                        logger.info(
                                            "✅ Transcription result (system only): %s",
                                            result,
                                        )
                                except Exception as e:
                                    logger.error(
                                        "Error processing system-only chunk: %s",
                                        e,
                                        exc_info=True,
                                    )
                            else:
                                time.sleep(0.01)
                else:
                    if not chunk:
                        if stop_event.is_set():
                            break
                        time.sleep(0.05)
                        continue

                    chunk_pump.append_pcm(chunk)

                    pcm_chunk = chunk_pump.try_pop_pcm_chunk()
                    while pcm_chunk is not None:
                        wav_chunk = _create_wav_chunk(
                            wav_header,
                            pcm_chunk,
                            n_channels,
                            file_sample_rate,
                            bits_per_sample,
                        )

                        try:
                            if session_wav_writer:
                                session_wav_writer.writeframes(pcm_chunk)
                            result = transcriber_local.process_wav_chunk(wav_chunk)
                            if result:
                                logger.debug("Transcription result: %s...", result[:50])
                            else:
                                logger.debug(
                                    "No transcription result (silence or VAD filtered)"
                                )
                        except Exception as e:
                            logger.error(
                                "Error processing audio chunk: %s", e, exc_info=True
                            )
                        pcm_chunk = chunk_pump.try_pop_pcm_chunk()

            if stop_event.is_set():
                logger.info("process_audio_stream ending: stop_event was set")
            else:
                logger.warning(
                    "process_audio_stream ending after %d iterations "
                    "(ffmpeg died or no more data)",
                    iteration,
                )

        # Iniciar thread de procesamiento
        if transcriber is not None:
            process_thread = threading.Thread(
                target=process_audio_stream, args=(transcriber,), daemon=True
            )
            process_thread.start()
            logger.info("Audio processing thread started")
        else:
            process_thread = None
            logger.warning("Transcriber is None, audio processing thread NOT started!")

        interrupted = False

        # Esperar hasta que se detenga (solo si el hilo se inició correctamente)
        try:
            while (
                process_thread is not None
                and process_thread.is_alive()
                and not stop_event.is_set()
            ):
                time.sleep(0.5)

            # Log why we exited the loop
            if process_thread is None:
                logger.warning("Main loop exited: process_thread was None")
            elif not process_thread.is_alive():
                logger.warning("Main loop exited: process_thread died")
            elif stop_event.is_set():
                logger.info("Main loop exited: stop_event was set")
        except KeyboardInterrupt:
            logger.info("Interrupted, stopping gracefully...")
            interrupted = True
    except Exception as e:
        logger.error("Error in streaming capture: %s", e, exc_info=True)
    finally:
        logger.info("Stopping capture...")
        stop_event.set()

        # Detener ScreenCaptureKit
        if screen_capture:
            try:
                screen_capture.stop()
                logger.info("ScreenCaptureKit stopped")
            except Exception as e:
                logger.error("Error stopping ScreenCaptureKit: %s", e)

        # Close session WAV writer.
        try:
            if "session_wav_writer" in locals() and session_wav_writer:
                session_wav_writer.close()
        except Exception:
            logger.debug("Failed to close session WAV writer", exc_info=True)

        # Detener ffmpeg
        if process:
            try:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        logger.warning("ffmpeg did not stop, killing...")
                        process.kill()
                        try:
                            process.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            logger.warning("ffmpeg still running after kill()")
            finally:
                # Close pipes so daemon threads can exit
                try:
                    if process.stdout:
                        process.stdout.close()
                except Exception:
                    logger.debug("Failed to close ffmpeg stdout", exc_info=True)
                try:
                    if process.stderr:
                        process.stderr.close()
                except Exception:
                    logger.debug("Failed to close ffmpeg stderr", exc_info=True)

        # Asegurar que el thread de stderr termine (no bloqueante)
        try:
            if "supervisor" in locals():
                supervisor.join_stderr(timeout=2.0)
        except Exception:
            logger.debug("Failed to join ffmpeg stderr thread", exc_info=True)

        # Asegurar que el thread de procesamiento termine antes de exportar/resumir
        try:
            if "process_thread" in locals() and process_thread is not None:
                process_thread.join(timeout=5.0)
        except Exception:
            logger.debug("Failed to join processing thread", exc_info=True)

        # Exportar en formatos adicionales si se especificó
        # Optional: apply real diarization post-run.
        #
        run_pyannote = (
            speaker_mode == "pyannote"
            and "session_wav_path" in locals()
            and session_wav_path.exists()
            and transcriber is not None
        )
        if speaker_mode == "pyannote" and transcriber is not None and not run_pyannote:
            logger.warning(
                "Skipping pyannote diarization: no session WAV file "
                "(session_wav_path missing or file not created). "
                "Speaker labels will not be applied."
            )
        if run_pyannote:
            assert transcriber is not None
            labeled_transcriber = transcriber
            try:
                from escriba.speaker.diarization import (
                    assign_speakers_to_segments,
                    diarize_wav,
                )

                # Check if file has enough audio before attempting diarization
                try:
                    import wave

                    with wave.open(str(session_wav_path), "rb") as wav_check:
                        sample_rate = wav_check.getframerate()
                        n_frames = wav_check.getnframes()
                        duration = n_frames / sample_rate if sample_rate > 0 else 0.0

                    if duration < 2.0:
                        logger.warning(
                            f"Session audio too short ({duration:.2f}s) for pyannote diarization. "
                            f"Need at least 2-3 seconds. Skipping diarization."
                        )
                    else:
                        logger.info(
                            f"Running pyannote diarization on session audio ({duration:.2f}s)..."
                        )
                        turns = diarize_wav(session_wav_path)
                        # Update segments in-place for exports
                        if hasattr(labeled_transcriber, "lock") and hasattr(
                            labeled_transcriber, "segments"
                        ):
                            lock = getattr(labeled_transcriber, "lock", None)
                            if lock:
                                with lock:
                                    labeled_transcriber.segments = assign_speakers_to_segments(
                                        labeled_transcriber.segments, turns
                                    )
                            else:
                                labeled_transcriber.segments = assign_speakers_to_segments(
                                    labeled_transcriber.segments, turns
                                )
                        logger.info("Applied speaker labels from pyannote")
                except Exception as check_error:
                    # If duration check fails, try diarization anyway
                    logger.debug(
                        f"Could not check audio duration: {check_error}. Attempting diarization anyway..."
                    )
                    logger.info("Running pyannote diarization on session audio...")
                    turns = diarize_wav(session_wav_path)
                    # Update segments in-place for exports
                    if hasattr(labeled_transcriber, "lock") and hasattr(
                        labeled_transcriber, "segments"
                    ):
                        lock = getattr(labeled_transcriber, "lock", None)
                        if lock:
                            with lock:
                                labeled_transcriber.segments = assign_speakers_to_segments(
                                    labeled_transcriber.segments, turns
                                )
                        else:
                            labeled_transcriber.segments = assign_speakers_to_segments(
                                labeled_transcriber.segments, turns
                            )
                    logger.info("Applied speaker labels from pyannote")
            except RuntimeError as e:
                # RuntimeError from diarization.py includes helpful instructions
                error_msg = str(e)
                logger.error("pyannote diarization failed: %s", error_msg)
                # Only show full traceback if it's not a known issue (access denied, file too small, etc.)
                if "Access denied" not in error_msg and "too small" not in error_msg:
                    logger.debug("Full error details:", exc_info=True)
                logger.warning(
                    "Speaker diarization skipped. Transcription will continue without speaker labels."
                )
            except Exception as e:
                logger.error("pyannote diarization failed: %s", e, exc_info=True)
                logger.warning(
                    "Speaker diarization skipped. Transcription will continue without speaker labels."
                )
        if export_formats and transcriber is not None:
            logger.info("Exporting transcript in formats: %s", ', '.join(export_formats))
            try:
                transcriber.export_transcript(export_formats, output_dir)
            except Exception as e:
                logger.error("Error exporting transcript: %s", e, exc_info=True)

        logger.info("Post-run: export step completed")

        # Release ASR Metal memory before any summary LLM runs.
        if transcriber is not None:
            try:
                close_transcriber(transcriber)
            except Exception as e:
                logger.error("Error releasing transcriber: %s", e, exc_info=True)

        # Generar resumen si está habilitado
        summary_output = None
        if summarize_enabled and transcriber:
            try:
                logger.info("Generating summary...")
                full_transcript = transcriber.get_full_transcript()
                if full_transcript.strip():
                    summary_output = (
                        output_file.parent / f"{output_file.stem}_summary.json"
                    )
                    summary_data = generate_summary(
                        full_transcript, model=summary_model, output_path=summary_output
                    )
                    if summary_data:
                        logger.info("Summary generated and saved to: %s", summary_output)
                    else:
                        logger.warning("Failed to generate summary")
                else:
                    logger.warning("No transcript content to summarize")
            except Exception as e:
                logger.error("Error generating summary: %s", e, exc_info=True)

        logger.info("Post-run: summary step completed")

        # Enviar notificación si está habilitado
        notify_enabled = get_bool_env("STREAMING_NOTIFY", False)
        notify_platform = get_str_env("STREAMING_NOTIFY_PLATFORM", "telegram")
        if notify_enabled and summary_output and summary_output.exists():
            try:
                if notify_platform == "telegram":
                    from escriba.notify.telegram import send_summary

                    send_summary(summary_output)
            except Exception as e:
                logger.error("Error sending notification: %s", e, exc_info=True)

        logger.info("Post-run: notify step completed")

        # Mostrar métricas si están habilitadas (lock-timeout para evitar hangs)
        if metrics:
            try:
                metrics.print_summary(timeout_seconds=0.5)
            except Exception:
                logger.debug("Failed to print metrics", exc_info=True)

        logger.info("Post-run: metrics step completed")

        # Debug: list non-daemon threads that may keep process alive
        try:
            import threading as _threading

            alive = _threading.enumerate()
            non_daemon = [
                t
                for t in alive
                if not t.daemon and t is not _threading.current_thread()
            ]
            if non_daemon:
                logger.warning(
                    "Non-daemon threads still alive at shutdown: %s",
                    ", ".join(f"{t.name}({t.__class__.__name__})" for t in non_daemon),
                )
            else:
                logger.info("No non-daemon threads alive at shutdown")
        except Exception:
            logger.debug("Failed to enumerate threads", exc_info=True)

        logger.info("Shutdown complete")
        logger.info("Full transcript saved to: %s", output_file)


def _create_wav_chunk(
    original_header: bytes,
    pcm_data: bytes,
    n_channels: int,
    sample_rate: int,
    bits_per_sample: int,
) -> bytes:
    """
    Crea un chunk WAV completo con header y datos PCM.

    Args:
        original_header: Header WAV original (no se usa, pero se mantiene para compatibilidad)
        pcm_data: Datos PCM en formato int16
        n_channels: Número de canales
        sample_rate: Sample rate en Hz
        bits_per_sample: Bits por muestra (típicamente 16)

    Returns:
        Bytes del chunk WAV completo (header + datos)
    """
    # Calcular tamaños
    data_size = len(pcm_data)
    # Tamaño del archivo = 4 (RIFF) + 4 (file_size) + 4 (WAVE) +
    #                     4 (fmt ) + 4 (fmt_size) + 18 (fmt_data) +
    #                     4 (data) + 4 (data_size) + data_size
    # Total header = 44 bytes
    file_size = 36 + data_size  # 36 = tamaño del header sin RIFF y file_size

    # Crear header WAV completo desde cero
    header = bytearray()

    # RIFF chunk descriptor
    header.extend(b"RIFF")  # ChunkID
    header.extend(struct.pack("<I", file_size))  # ChunkSize
    header.extend(b"WAVE")  # Format

    # fmt sub-chunk
    header.extend(b"fmt ")  # Subchunk1ID
    header.extend(struct.pack("<I", 16))  # Subchunk1Size (16 para PCM)
    header.extend(struct.pack("<H", 1))  # AudioFormat (1 = PCM)
    header.extend(struct.pack("<H", n_channels))  # NumChannels
    header.extend(struct.pack("<I", sample_rate))  # SampleRate
    header.extend(
        struct.pack("<I", sample_rate * n_channels * (bits_per_sample // 8))
    )  # ByteRate
    header.extend(struct.pack("<H", n_channels * (bits_per_sample // 8)))  # BlockAlign
    header.extend(struct.pack("<H", bits_per_sample))  # BitsPerSample

    # data sub-chunk
    header.extend(b"data")  # Subchunk2ID
    header.extend(struct.pack("<I", data_size))  # Subchunk2Size

    # Combinar header + datos
    return bytes(header) + pcm_data


def _build_streaming_ffmpeg_command(
    system_device: str,
    mic_device: str,
    sample_rate: int,
    channels: int,
    chunk_duration: float,
) -> list[str]:
    """
    Construye comando ffmpeg para captura en streaming.

    Nota: chunk_duration no se usa en el comando actual, pero se mantiene
    para compatibilidad futura.

    Output a stdout en formato WAV para procesamiento en tiempo real.

    Nota: El audio del sistema se captura usando ScreenCaptureKit (API nativa de macOS).
    No se requiere BlackHole ni dispositivos virtuales.
    """
    # ScreenCaptureKit captura el audio del sistema directamente
    # Solo necesitamos el micrófono aquí
    mic_input = _format_device(mic_device)

    # Por ahora, solo capturamos el micrófono
    # El audio del sistema se capturará con ScreenCaptureKit en otro módulo
    # Por ahora solo capturamos el micrófono
    # El audio del sistema se capturará con ScreenCaptureKit
    return [
        "ffmpeg",
        "-f",
        "avfoundation",
        "-i",
        mic_input,  # Micrófono
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "-f",
        "wav",  # Formato WAV
        "-",  # Output a stdout
    ]


def _cleanup_temp_dir(path: Path, label: str) -> None:
    """
    Elimina un directorio temporal.

    Args:
        path: Ruta del directorio a eliminar
        label: Etiqueta descriptiva para logs
    """
    if not path.exists():
        return
    try:
        shutil.rmtree(path)
        logger.info("Removed %s directory: %s", label, path)
    except Exception:
        logger.exception("Failed to remove %s directory: %s", label, path)

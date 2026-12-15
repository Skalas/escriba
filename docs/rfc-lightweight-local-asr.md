# RFC: Backend `mlx-audio` (Cohere Transcribe 2) y Perfilado de Memoria para Máquinas Chicas

- **Estado:** Draft — pendiente de aprobación
- **Repo:** `Skalas/escriba` (`~/github/skalas/escriba`)
- **Fecha:** 2026-12-15
- **Evidencia previa:** Spike en Apple M4 (16 GB), 180s de reunión real en español (6×30s) + 15s de silencio `-60 dBFS`.

---

## 1. Problema y Objetivo

Hoy `escriba` está diseñado de facto para máquinas con `>= 24–32 GB` de RAM unificada:

1. **ASR pesado y propenso a alucinaciones (`mlx-whisper`):** usa pesos Whisper FP16 sin cuantizar (`medium` ≈ `1.5 GB`, `turbo` ≈ `1.5 GB` / `2.0 GB` Metal pico, `large-v3` ≈ `2.9 GB` / `3.4 GB` Metal pico) y alucina texto en inglés/galés ante ruido de fondo `-60 dBFS`.
2. **Resumen local mal calibrado para 16 GB (`src/escriba/summarize/llm_summary.py`):** `LOCAL_MODEL_PRESETS` asigna `gemma-4-26b-a4b-it-4bit` (`~14–16 GB` RAM) desde `16 GB` de RAM total, provocando swap severo al convivir con macOS + navegador + videollamada.
3. **Solapamiento Metal ASR + LLM al detener sesión (`src/escriba/app/session.py`):** `TranscriptionSession.stop()` corre `_refine_title()` (MLX LLM) mientras `self.transcriber` sigue reteniendo pesos y caché Metal del ASR.
4. **Arrastre innecesario de PyTorch en el install base (`pyproject.toml`):** `openai-whisper` (deprecado, sin imports en `src/`) y `pyannote-audio` (ya duplicado en `[project.optional-dependencies].diarization` con import lazy en `speaker/diarization.py`) obligan a instalar PyTorch completo aunque el usuario no use diarización `pyannote`.

**Objetivo:** Hacer que `escriba` corra fluido y sin swap en Macs Apple Silicon de **8 GB y 16 GB** bajando el pico Metal del ASR de `2.0–3.4 GB` a **`~670 MB`**, acelerando la transcripción **5.5x–12x**, eliminando alucinaciones en silencio, y evitando colisiones de memoria entre ASR y LLM local — sin romper configuraciones existentes (`mlx-whisper` y `faster-whisper`).

---

## 2. Evidencia del Spike (M4 16 GB, 6×30s reales en español)

| Modelo / Backend | Disco | Total 180s | RTx | Metal pico | Max RSS | Silencio 15s | Divergencia vs techo `cohere-2.0-8bit` |
|---|---:|---:|---:|---:|---:|---|---:|
| **`cohere-transcribe-2.0-nano-8bit`** (`mlx-audio`, `auto`) | `539 MB` | `2.86 s` | `62.9x` | **`670.4 MB`** | `770.7 MB` | `""` | **`2.8%`** |
| **`cohere-transcribe-2.0-nano-8bit`** (`mlx-audio`, `es`) | `539 MB` | `2.05 s` | `87.8x` | **`670.4 MB`** | `764.6 MB` | `""` | **`2.8%`** |
| `cohere-transcribe-2.0-8bit` (`mlx-audio`, `auto`) | `2.4 GB` | `5.83 s` | `30.9x` | `2,600.6 MB` | `2,108.5 MB` | `""` | `0.0%` (ref) |
| `whisper-large-v3-turbo` (`mlx-whisper`, `auto`) | `1.5 GB` | `15.83 s` | `11.4x` | `2,045.3 MB` | `1,724.5 MB` | `"Thank you."` | `9.6%` |
| `whisper-small-mlx` (`mlx-whisper`, `auto`) | `459 MB` | `6.23 s` | `28.9x` | `1,172.6 MB` | `692.6 MB` | loop galés ×7 | `20.4%` |
| `whisper-large-v3-mlx` (`mlx-whisper`, `auto`) | `2.9 GB` | `33.91 s` | `5.3x` | `3,446.5 MB` | `1,701.6 MB` | frase galesa | `6.8%` |
| `parakeet-tdt-0.6b-v3` (`mlx-audio`) | `2.3 GB` | `4.51 s` | `39.9x` | `3,230.5 MB` | `1,497.6 MB` | `""` | `28.2%` (Spanglish roto) |

**Decisión de modelo:** Se adopta **`cohere-transcribe-2.0-nano-8bit`** (tier ligero `<= 16 GB`) y **`cohere-transcribe-2.0-8bit`** (tier precisión `>= 24 GB`) vía **`mlx-audio`**. Se descarta `parakeet-tdt-0.6b-v3` en MLX por peso FP32 (`3.2 GB` Metal pico) y colapso en code-switching español/inglés.

---

## 3. Alcance y No-Alcance

### En alcance
1. **Nuevo backend `mlx-audio`** (`StreamingTranscriberMLXAudio`) para modelos `cohere_asr_v2` con inferencia en memoria (`mx.array`), carga segura desde caché y re-segmentación fina por `words[]`.
2. **DRY en decodificación WAV y contrato compartido** entre `StreamingTranscriberMLX` y `StreamingTranscriberMLXAudio`.
3. **Liberación determinista de memoria Metal** (`transcriber.close()`) en `TranscriptionSession.stop()` antes de invocar `_refine_title()` y al finalizar `retranscribe_from_wav()`.
4. **Recalibración de tiers por RAM** (ASR recomendado + `LOCAL_MODEL_PRESETS` en `llm_summary.py`).
5. **Adelgazamiento de dependencias base** en `pyproject.toml`: agregar `mlx-audio>=0.6.10` (`mlx>=0.32.5`), sacar `openai-whisper` y mover `pyannote-audio` exclusivamente a `[project.optional-dependencies].diarization`.
6. **UI Settings (`src/escriba/app/static/index.html`) y validación (`src/escriba/config.py`)** actualizadas para seleccionar `mlx-audio` y sus presets de modelo (`cohere-nano`, `cohere-2b`), además de exponer `turbo` en Whisper.

### Fuera de alcance (explicitado)
- Backend CPU ONNX (`sherpa-onnx`) para Intel/Linux/Windows — se deja como seguimiento independiente si se requiere soporte no-Apple-Silicon.
- Sustituir `pyannote` por otro diarizador neuronal.
- Cambiar el schema de SQLite (`transcriber.db`) o el formato de exportación Markdown/JSON.

---

## 4. Arquitectura por Capas y Archivos a Modificar

### 4.1 Domain / Shared Audio & Segmentation (`src/escriba/transcribe/`)
- **Nuevo `src/escriba/transcribe/wav_decode.py`:**
  - `decode_wav_to_float32_16k(wav_data: bytes) -> tuple[np.ndarray, float] | None` — extrae la validación RIFF/WAVE, conversión `int16`/`int32` → `float32`, downmix a mono y resampling a `16 kHz` hoy embebida en `StreamingTranscriberMLX.process_wav_chunk`.
  - `resegment_words(words: list[dict[str, Any]], *, max_pause_s: float = 0.7, max_segment_s: float = 12.0) -> list[dict[str, Any]]` — parte el segmento único de 30s que emite `cohere-transcribe-2.0` en sub-segmentos naturales con `{"text", "start", "end"}` cuando:
    - la palabra termina en puntuación fuerte (`.`, `?`, `!`, `…`), o
    - la pausa entre palabras consecutivas (`next.start - prev.end`) es `>= max_pause_s`, o
    - la duración acumulada del segmento alcanza `max_segment_s` (resguardo para bloques sin puntuación como el observado en el spike).
- **Modificado `src/escriba/transcribe/streaming_mlx.py`:**
  - Reutiliza `decode_wav_to_float32_16k` (DRY).
  - Expone `close() -> None` que ejecuta `mx.clear_cache()` (best-effort) para liberar buffers Metal.

### 4.2 Infrastructure — Nuevo Transcriber `mlx-audio` (`src/escriba/transcribe/streaming_mlx_audio.py`)
- **Catálogo de modelos (`MLX_AUDIO_MODEL_REPOS`):**
  - `"cohere-nano"` → `"mlx-community/cohere-transcribe-2.0-nano-8bit"` (default para `mlx-audio`)
  - `"cohere-2b"` → `"mlx-community/cohere-transcribe-2.0-8bit"`
  - Escape hatch: si `model_size` contiene `"/"` (repo HF explícito), se pasa tal cual.
- **Idiomas soportados por `cohere-transcribe-2.0` (`COHERE_SUPPORTED_LANGUAGES`):**
  - `{"auto", "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}`.
  - Si `config.streaming.language` no está en ese conjunto, se registra warning claro y se cae a `"auto"` (o se valida en `AppConfig.validate()` con mensaje accionable).
- **Carga segura del modelo (lección directa del spike):**
  - **Nunca** pasar el path interno `snapshots/<hash>` a `mlx_audio.stt.load()` (rompe detección de `model_type`).
  - **Nunca** validar caché con `snapshot_download(..., local_files_only=True)` (falla con `IncompleteSnapshotError` si faltan `README.md`/`.gitattributes`).
  - Verificar si existe al menos un snapshot con `config.json` + `*.safetensors` bajo `HF_HUB_CACHE` para el `repo_id`; si existe, cargar `mlx_audio.stt.load(repo_id)` con `HF_HUB_OFFLINE=1` temporal (scoped, restaurando env) para arranque 0-red; si no existe, dejar que `mlx_audio.stt.load(repo_id)` descargue normalmente (espejando `HUGGINGFACE_TOKEN` vía `ensure_hf_hub_token_env()`).
- **Inferencia por chunk (`process_wav_chunk(wav_data: bytes) -> Optional[str]`):**
  - Mismo contrato público y mismas garantías de reloj (`accumulated_audio_time` siempre avanza en `finally`) y métricas (`CaptureMetrics`) que `StreamingTranscriberMLX`.
  - Decodifica con `decode_wav_to_float32_16k`, construye `mx.array(audio_np)` en memoria y llama:
    ```python
    model.generate(
        mx.array(audio_np),
        sample_rate=16000,
        language=effective_language,
        transcript_mode="clean",
        word_timestamps=True,
    )
    ```
  - Re-segmenta `result.segments[0]["words"]` con `resegment_words(...)` (fallback al segmento completo si `words` viene vacío), aplica `dictionary.apply_replacements(text)`, filtra repetitivos y registra segmentos con `accumulated_audio_time + start/end`.
  - **Reintentos:** misma política acotada (`CHUNK_INFERENCE_MAX_ATTEMPTS = 2`, `ChunkProcessingError`).
  - **Liberación (`close() -> None`):** bajo `self.lock`, suelta `self.model = None`, llama `gc.collect()` y `mx.clear_cache()`.

### 4.3 Application — Configuración, Fábrica y Ciclo de Vida
- **`src/escriba/config.py`:**
  - `VALID_BACKENDS`: añadir `"mlx-audio"`.
  - `StreamingConfig`: mantener default retrocompatible en `AppConfig` o elegir default inteligente cuando no hay `escriba.toml` — **decisión recomendada:** en `escriba.toml.example` proponer `backend = "mlx-audio"` y `model_size = "cohere-nano"` para instalaciones nuevas, pero en `StreamingConfig` validar coherencia `(backend, model_size)` (si alguien cambia `backend = "mlx-audio"` conservando `model_size = "medium"` de Whisper, **no fallar silenciosamente**: o mapear alias conocidos o rechazar con `ConfigValidationError` claro en `PUT /api/config`; ver §5 Trade-offs).
  - `SpeakerConfig`: evaluar si el default en instalaciones nuevas pasa a `"simple"` cuando `pyannote-audio` no está instalado (fallback explícito con warning en lugar de crash, conservando `"pyannote"` si el usuario ya lo tiene configurado e instalado).
- **`src/escriba/app/session.py`:**
  - `_build_transcriber(config, *, realtime_output: bool)`: nueva rama `if config.streaming.backend == "mlx-audio":` → `StreamingTranscriberMLXAudio(...)`, con fallback explícito con warning a `mlx-whisper` → `faster-whisper` solo ante `ImportError`.
  - `TranscriptionSession.stop()`: invocar `self.transcriber.close()` (si existe) en un paso `_run_cleanup_step("transcriber release", ...)` **después** de `_export()` y **antes** de `_refine_title()`, evitando el solapamiento Metal ASR + LLM en máquinas de 8 GB.
  - `retranscribe_from_wav()`: envolver en `try / finally` llamando `transcriber.close()`.
- **`src/escriba/audio/live_capture.py`:**
  - Añadir soporte del backend `mlx-audio` en el camino CLI/live_capture (junto a `_load_mlx_transcriber`), para que CLI y app de menú usen la misma fábrica o mantengan paridad.
- **`src/escriba/summarize/llm_summary.py`:**
  - Recalibrar `LOCAL_MODEL_PRESETS`:
    - `(8, "mlx-community/gemma-4-e4b-it-4bit")` — cubre `8 GB` y `16 GB` sin swap (`~3.5 GB` pico).
    - `(24, "mlx-community/gemma-4-26b-a4b-it-4bit")` — sube de `16` → `24` GB (o `32` GB; en 24 GB aún deja `~8–9 GB` para macOS + app si el ASR ya liberó caché).
  - Añadir helper `recommend_asr_preset() -> tuple[str, str]` basado en `get_system_ram_gb()` (para `/api/models` o onboarding/UI):
    - `<= 16 GB` → `("mlx-audio", "cohere-nano")`
    - `>= 24 GB` → `("mlx-audio", "cohere-2b")` (o `cohere-nano` si prioriza velocidad).

### 4.4 Presentation — Settings SPA (`src/escriba/app/static/index.html`)
- Añadir `<option value="mlx-audio">mlx-audio (Cohere 2 — fast/low RAM)</option>` en `#s-backend`.
- Hacer dinámico `#s-model-size` según el valor de `#s-backend`:
  - `mlx-audio`: `cohere-nano` (`~540 MB · 8 GB+ RAM`), `cohere-2b` (`~2.4 GB · 16–24 GB+ RAM`).
  - `mlx-whisper` / `faster-whisper`: `tiny`, `base`, `small`, `medium`, `turbo`, `large`.
- Al cambiar `#s-backend` en Settings, seleccionar automáticamente el default válido de ese backend si el `model_size` actual no pertenece a la lista del nuevo backend (evitando estados inválidos al guardar).
- Mostrar nota breve junto a Dictionary/Initial Prompt indicando que `dictionary.terms` (biasing acústico `initial_prompt`) aplica solo a backends Whisper; `dictionary.replacements` aplica a todos los backends.

### 4.5 Packaging (`pyproject.toml` + `uv.lock`)
- **Agregar a `dependencies`:** `"mlx-audio>=0.6.10"` (con `mlx>=0.32.5` resuelto por `uv`; verificar compatibilidad con `mlx-lm>=0.20.0` durante el build).
- **Remover de `dependencies`:**
  - `"openai-whisper>=20250625"` (sin uso en `src/`, arrastraba PyTorch).
  - `"pyannote-audio>=4.0.3"` (queda exclusivamente en `[project.optional-dependencies].diarization = ["pyannote-audio>=4.0.3"]`).
- **Nota de compatibilidad:** verificar si `mlx-audio` se marca con marker `sys_platform == 'darwin' and platform_machine == 'arm64'` (igual conviene revisar si `mlx-whisper`/`mlx-lm` ya están sin marker; mantener consistencia con `pyproject.toml` actual de app macOS-only).

---

## 5. Contratos Clave y Trade-offs

1. **Trade-off `model_size` al cambiar de backend (`mlx-whisper` → `mlx-audio`):**
   - *Opción 1 (recomendada — estricta y explícita):* `AppConfig.validate()` valida que cuando `backend == "mlx-audio"`, `model_size` esté en `MLX_AUDIO_MODEL_REPOS` o sea un repo HF válido (`org/model`). Si un usuario viejo cambia solo `backend` en `escriba.toml` y deja `model_size = "medium"`, recibe un `ConfigValidationError` claro indicando `cohere-nano` o `cohere-2b`. La UI sincroniza ambos selects automáticamente.
   - *Alternativa descartada:* mapear silenciosamente `"medium" -> "cohere-nano"` — esconde qué modelo realmente corre y confunde la vista About/Logs.
2. **Trade-off `initial_prompt` (vocabulario propio):**
   - `cohere-transcribe-2.0` no expone `initial_prompt` acústico. `dictionary.apply_replacements` sí corre post-transcripción. Quienes necesiten biasing acústico pesado o idiomas fuera de los 14 de Cohere 2 conservan `mlx-whisper` + `turbo` a un click en Settings.
3. **Trade-off precisión numérica de `cohere-nano`:**
   - En el spike, `cohere-nano` tuvo 1 error de dígito (`2027` vs `2026`) en 180s mientras `cohere-2b` acertó. Por eso exponemos ambos presets (`cohere-nano` y `cohere-2b`) y documentamos el criterio en UI.
4. **Umbral de `gemma-4-26b-a4b-it-4bit` (`24 GB` vs `32 GB`):**
   - En `24 GB` con el ASR descargado (`close()`), `gemma-4-26b-a4b-it-4bit` (~14.5 GB) corre sin swap; en `16 GB` swappea siempre. Subirlo a **`24 GB`** es el umbral mínimo seguro (y si prefieres margen holgado en 24 GB con muchas pestañas abiertas, se puede subir a `32 GB`).

---

## 6. Plan de Pruebas y Gates de Verificación

1. **Unit tests nuevos (`tests/test_streaming_mlx_audio.py`, `tests/test_wav_decode.py`):**
   - `resegment_words`: split por puntuación (`.`, `?`, `!`), split por pausa `>= 0.7s`, split por `max_segment_s` en bloques sin puntuación, fallback cuando `words=[]`, preservación exacta de offsets `accumulated_audio_time + start/end`.
   - Carga offline: pasa `repo_id` (nunca path de snapshot) y activa `HF_HUB_OFFLINE=1` cuando existe caché local sin requerir `README.md`/`.gitattributes`.
   - `process_wav_chunk`: pasa `mx.array` 16 kHz en memoria, aplica `dictionary.apply_replacements`, reintenta errores transitorios, lanza `ChunkProcessingError` al agotar reintentos y avanza reloj en `finally`.
   - `close()`: limpia referencia de modelo e invoca `mx.clear_cache()`.
2. **Tests existentes a extender:**
   - `tests/test_t3_config_validation.py`: acepta `backend = "mlx-audio"` con `cohere-nano`/`cohere-2b` y `org/repo`; rechaza `model_size = "medium"` bajo `mlx-audio`.
   - `tests/test_backend_fallback.py` y `tests/test_session.py`: `_build_transcriber` selecciona `StreamingTranscriberMLXAudio` y `TranscriptionSession.stop()` llama `transcriber.close()` antes de `_refine_title()`.
   - `tests/test_llm_provider.py` / `tests/test_t4_model_probe.py`: `recommend_model()` devuelve `gemma-4-e4b-it-4bit` en 16 GB y `gemma-4-26b-a4b-it-4bit` recién en `>= 24 GB`.
   - `tests/test_spa.py`: verifica opciones de `#s-backend` y sincronización de `#s-model-size`.
3. **Gates deterministas del repo:**
   - `uv sync` (verificar resolución limpia `mlx>=0.32.5` + `mlx-audio>=0.6.10` + `mlx-lm` sin `torch` en el default).
   - `uv run pytest`
   - `uv run ruff check src tests`
   - `uv run mypy src`
   - Smoke test real en vivo con un chunk WAV en `mlx-audio` (`cohere-nano`) verificando re-segmentación + `close()`.

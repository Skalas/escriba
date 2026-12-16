# RFC: Pivote Agent-First para Escriba (Sensor Local + Markdown Canónico + `escriba mcp`)

- **Estado:** Draft — pendiente de aprobación
- **Repo:** `Skalas/escriba` (`~/github/skalas/escriba`)
- **Fecha:** 2026-12-15
- **Audiencia objetivo:** Uso personal (Miguel + Hermes + `brain`) y equipo de ingeniería (GOES u otros devs que operan con **Claude Code**, **Codex**, **Cursor** o **Hermes**).
- **Decisión de producto base:** Escriba **no** compite con Granola ni intenta ser una app de gestión de conocimiento/notas. Su rol es ser la **capa local, privada y sin fricción de captura de audio + transcripción para agentes de IA**.

---

## 1. Problema y Objetivo

### Diagnóstico actual (verificado en auditoría de UI y código)
Escriba hoy mezcla dos productos incompatibles:
1. **Motor local sólido (alto valor, irremplazable por chat):** captura CoreAudio + micrófono con audífonos Bluetooth en stereo (`swift-audio-capture/`), transcripción 100% on-device en Apple Silicon (`mlx-audio` / `cohere-nano`, `mlx-whisper`), detección de llamadas, lectura de Apple Calendar, `watch_folder` y adaptadores de exportación (`src/escriba/knowledge/`).
2. **Dashboard web monolítico (alto costo, redundante frente a agentes):** `src/escriba/app/static/index.html` (5,289 líneas / 234 KB, 205 funciones globales, 105 estilos inline, polling `setInterval`, `pywebview` con titlebar opaca estándar, Settings de 3,987px con 51 inputs, edición de notas en dos `<textarea>` crudos y base SQLite aislada del contexto real del usuario).

Para usuarios que ya trabajan con agentes (Claude Code, Codex, Hermes):
- Un dashboard de carpetas/notas/templates duplica su base de conocimiento y produce resúmenes *stateless* inferiores a los que genera un agente con acceso al repo, ADRs, issues y memoria.
- Mantener y pulir una interfaz competitiva contra Granola/Hyprnote consume esfuerzo desproporcionado sin retorno.

### Objetivo
Pivotar Escriba a una arquitectura **Agent-First**:
1. **Contrato canónico en disco:** cada sesión finalizada (grabación en vivo o archivo ingerido vía `watch_folder`) genera un Markdown limpio con YAML frontmatter estable y transcript agrupado por turnos, legible directamente por humanos y agentes (`@archivo.md`).
2. **Servidor MCP local (`escriba mcp`):** interfaz primaria para Claude Code, Codex, Cursor y Hermes sobre `stdio` (con búsqueda FTS5 real, lectura de sesiones, renombrado de speakers asistido por agente, control de grabación y transcripción de archivos externos como notas de voz de iPhone).
3. **Menubar mínimo de confianza:** superficie macOS ultraligera enfocada únicamente en estado de captura, señal de audio real, auto-detección no intrusiva y acceso rápido al último `.md` — congelando el dashboard web como modo legacy opt-in.
4. **Onboarding en 2 minutos para equipo:** `escriba setup` y `escriba doctor` para permisos macOS, descarga del modelo ligero (`cohere-nano`) e impresión del snippet exacto de configuración MCP.

---

## 2. Alcance y No-Alcance

### En alcance
1. **Contrato Markdown Agent-First (`v2`)** en `src/escriba/transcribe/formats.py` y `src/escriba/knowledge/local_markdown.py`, activado por defecto en `~/Documents/Escriba/` (configurable vía `escriba.toml`).
2. **Índice FTS5 en SQLite (`src/escriba/app/database.py`)** con tokenizer `unicode61 remove_diacritics 2` para búsqueda multi-término e insensible a acentos en español/inglés sobre título, notas y segmentos.
3. **Servidor MCP `escriba mcp` (`src/escriba/mcp/server.py` — nuevo)** sobre transporte `stdio`, con carga lazy (cero import de `mlx`/`whisper`/`rumps` al arranque; startup objetivo `< 300 ms`).
4. **Unificación de `watch_folder` con el pipeline de sesiones:** audios externos (ej. iPhone Voice Memos vía Apple Shortcut + carpeta sincronizada) crean sesión en `Database`, corren `LocalMarkdownAdapter` y disparan hooks (`CustomScriptAdapter` / `WebhookAdapter`), quedando visibles al instante en `escriba mcp`.
5. **Adelgazamiento del Menubar (`src/escriba/app/menubar.py`):**
   - Reemplazar carácter Unicode `"\u3030"` (`〰`) por template icon monocromático nativo (`resources/`).
   - Eliminar el modal bloqueante `osascript display dialog` en `_show_call_dialog` en favor de notificación macOS no intrusiva / acción directa en menú.
   - Añadir submenú `Recent Sessions` (copiar path / abrir `.md` / revelar en Finder), opción `Quick Scratchpad` ligera (anclas humanas opcionales durante llamada) e indicador de señal activa (mic/system).
   - Mover la apertura del dashboard web a acción secundaria explícita (`escriba app --legacy-ui` / ítem `Open Legacy Dashboard`), sin promoverlo como flujo principal.
6. **CLI de ergonomía para equipo (`src/escriba/cli.py`):**
   - `escriba mcp` — arranca servidor MCP `stdio`.
   - `escriba doctor` — valida permisos macOS (Mic + System Audio / Screen Recording), binario `swift-audio-capture`, modelo descargado, SQLite y rutas de export.
   - `escriba setup` — asistente interactivo corto (elige perfil `local-fast` con `cohere-nano`, verifica permisos, imprime snippet MCP para Claude Code, Codex y Hermes).
   - `escriba sessions` / `escriba show <id>` / `escriba search <q>` / `escriba transcribe <file>` — utilidades UNIX directas con `--json` para scripts y agentes sin MCP.
7. **Receta de integración Hermes + `brain` (documentación + hook de ejemplo en `docs/` y `scripts/`):** flujo completo de post-recording hook para ingesta automática a `brain/meetings/` + resumen en Matrix, y Apple Shortcut para reuniones presenciales desde iPhone.

### Fuera de alcance
- Rediseñar o migrar `src/escriba/app/static/index.html` a React/Vue/Tauri/SwiftUI. El dashboard queda **congelado en modo mantenimiento mínimo** (`legacy`) y se retirará en v2.x si no se usa.
- Eliminar `src/escriba/summarize/` en esta fase: permanece funcional como capacidad opcional (incluyendo el proveedor `openai-compat` recién agregado) para quien quiera auto-títulos o resúmenes offline sin agente externo.
- Sincronización cloud propia, cuentas de usuario, o bot que se una a llamadas de Zoom/Meet/Teams.
- Transporte MCP remoto multi-tenant (solo `stdio` local en v1; HTTP/SSE local queda reservado si surge necesidad concreta).

---

## 3. Diseño Técnico por Capas

### 3.1 Domain — Contratos de Datos y Formato Canónico

#### A. Formato Markdown Canónico (`src/escriba/transcribe/formats.py`)
Reemplazar el formato actual (sin frontmatter, con tags `<a id="seg-N"></a>` por línea y segmentos sin agrupar) por un formato limpio, estable y amigable para LLMs y herramientas de texto:

```markdown
---
schema_version: 2
session_id: "537c9afd-187a-42f9-9234-dcbe7ed4b0fa"
title: "Arquitectura GOES AI Brain — Revisión RFC v2"
started_at: "2026-12-15T16:36:51-06:00"
ended_at: "2026-12-15T17:24:16-06:00"
duration_seconds: 2845
source: "live_call" # "live_call" | "watch_folder" | "cli_file"
model: "mlx-community/cohere-transcribe-2.0-nano-8bit"
language: "es"
calendar_event: "Arquitectura GOES AI Brain"
attendees:
  - "Miguel Escalante"
  - "Carlos Méndez"
speakers:
  SPEAKER_00: "Miguel Escalante"
  SPEAKER_01: "Carlos Méndez"
audio_path: "/Users/skalas/.escriba/audio/537c9afd.wav"
---

# Arquitectura GOES AI Brain — Revisión RFC v2

## Scratchpad

- Validar separación Git vs SQL
- Revisar latencia bge-m3

## Transcript

### Miguel Escalante (00:04)
Arrancamos con la revisión del RFC versión 2 de GOES AI Brain. La pregunta principal es si mantenemos los ADRs en Git o en base de datos.

### Carlos Méndez (00:19)
Para mí Git es innegociable en los documentos normativos. Necesitamos diff, PR review y trazabilidad exacta de quién aprobó cada cambio.
```

**Reglas del contrato:**
- **Agrupación de turnos consecutivos:** fusionar segmentos adyacentes del mismo speaker cuando el silencio entre ellos sea `<= 8.0s` (constante tipada `TURN_MERGE_GAP_SECONDS = 8.0`), conservando el timestamp inicial del turno. Reduce ~40–60% de ruido de tokens para agentes sin perder precisión temporal.
- **Sin HTML inline:** eliminar `<a id="seg-..."></a>` del export canónico (si la UI legacy necesita deep-links, los resuelve desde SQLite por `segment.id`).
- **Nombre de archivo determinista:** `YYYY-MM-DD_HHMM_<slug-titulo>_<short-id>.md` dentro de `output_dir` (default `~/Documents/Escriba/`). Renombrar título o speakers reescribe el archivo y limpia la versión anterior (comportamiento ya existente en `LocalMarkdownAdapter._remove_stale_exports`).
- **Escritura atómica:** escribir a archivo temporal en el mismo directorio y hacer `os.replace()` para que ningún agente o watcher lea un `.md` a medio escribir.

#### B. Errores Tipados (`src/escriba/mcp/errors.py` / dominio compartido)
- `SessionNotFoundError(session_id)`
- `AudioFileValidationError(path, reason)`
- `RecordingStateError(detail)` (ej. `start_recording` cuando ya hay grabación activa, o daemon no corriendo)

---

### 3.2 Infrastructure — SQLite FTS5, Watch Ingestion y Servidor MCP

#### A. Búsqueda Full-Text en SQLite (`src/escriba/app/database.py`)
Actualmente `Database.search_segments` hace dos `SELECT ... WHERE LOWER(...) LIKE LOWER(?)` con full table scan y falla ante múltiples palabras o acentos (`reunion` no matchea `reunión`).

- Añadir tabla virtual FTS5 en migración idempotente al abrir la DB:
  ```sql
  CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts USING fts5(
      text,
      session_id UNINDEXED,
      segment_id UNINDEXED,
      tokenize = 'unicode61 remove_diacritics 2'
  );
  ```
- Mantener sincronizada vía triggers SQLite (`AFTER INSERT`, `AFTER UPDATE`, `AFTER DELETE` sobre `segments`) + backfill automático único si `segments_fts` está vacía y `segments` tiene filas.
- Exponer `Database.search_fts(query: str, *, limit: int = 20, since: str | None = None, session_id: str | None = None) -> list[dict]` devolviendo resultados rankeados por `bm25(segments_fts)` con `snippet(...)`, `start_time`, `speaker` resuelto y metadata de sesión.
- Conservar `search_segments()` delegando a FTS5 (con fallback seguro si la query tiene caracteres especiales de sintaxis FTS5, sanitizando tokens entre comillas dobles).

#### B. Servidor MCP `escriba mcp` (`src/escriba/mcp/server.py` — nuevo)
- **Dependencia:** agregar `mcp>=1.2.0` (`FastMCP`, transporte `stdio`) a `pyproject.toml`.
- **Aislamiento de arranque (crítico):** `src/escriba/mcp/server.py` solo importa `Database`, `AppConfig`, `formats`, `DaemonClient` (cuando se invoca control en vivo) y `mcp.server.fastmcp`. **Prohibido importar `mlx`, `mlx_audio`, `faster_whisper`, `pywebview` o `rumps` a nivel de módulo.** Tiempo objetivo de handshake MCP: `< 300 ms`.
- **Logging estricto a `stderr`:** en transporte `stdio`, `stdout` es exclusivo para frames JSON-RPC. Todo `logging` se redirige a `sys.stderr`.

**Catálogo exacto de herramientas MCP (7 tools, todas con schemas estrictos y outputs estructurados):**

1. **`list_sessions`**
   - Input: `limit: int = 20` (máx 100), `since: str | None = None` (ISO-8601 date/datetime), `query: str | None = None` (filtro por título), `status: str | None = None`.
   - Output: lista de sesiones con `id`, `title`, `started_at`, `duration_seconds`, `status`, `segment_count`, `speakers`, `has_user_notes`, `markdown_path`.
2. **`get_session`**
   - Input: `session_id: str` (`"latest"` permitido como alias de la sesión más reciente), `include_transcript: bool = True`, `grouped_turns: bool = True`, `max_chars: int | None = None`.
   - Output: metadata completa + `user_notes` + `notes_text` (si existe) + `speakers` + `transcript` (turnos agrupados o segmentos crudos con timestamps) + `markdown_path`.
3. **`search_transcripts`**
   - Input: `query: str`, `limit: int = 20` (máx 50), `since: str | None = None`, `session_id: str | None = None`.
   - Output: hits FTS5 rankeados con `session_id`, `session_title`, `started_at`, `segment_id`, `start_time`, `speaker`, `snippet`, `markdown_path`.
4. **`rename_speakers`**
   - Input: `session_id: str`, `mapping: dict[str, str]` (ej. `{"SPEAKER_00": "Miguel Escalante", "SPEAKER_01": "Carlos Méndez"}`).
   - Acción: persiste en `speaker_labels`, regenera el `.md` canónico en `output_dir` de forma atómica y devuelve el mapa actualizado.
   - Valor real: el agente lee el transcript + asistentes de calendario, deduce quién habla en cada etiqueta y limpia los speakers en una sola llamada.
5. **`update_session_metadata`**
   - Input: `session_id: str`, `title: str | None = None`, `user_notes: str | None = None`.
   - Acción: permite al agente corregir el título genérico (`Session 2026-...`) por un título semántico o adjuntar notas curadas, sincronizando el `.md` canónico.
6. **`recording_control`**
   - Input: `action: Literal["status", "start", "stop"]`, `title: str | None = None`.
   - Acción: consulta o controla la instancia activa de Escriba vía HTTP local (`127.0.0.1:PORT`) o `DaemonClient` (Unix socket). Devuelve estado claro (`idle`, `recording`, `elapsed_seconds`, `session_id`, o error accionable si Escriba menubar/daemon no está corriendo).
7. **`transcribe_audio`**
   - Input: `file_path: str`, `title: str | None = None`, `language: str | None = None`.
   - Acción: valida extensión soportada (`SUPPORTED_EXTENSIONS`) y existencia local, transcribe on-device con el backend configurado (`mlx-audio` por defecto), guarda sesión en `Database`, exporta el `.md` canónico y dispara hooks configurados. Retorna `session_id`, `markdown_path` y resumen de duración/segmentos.

**MCP Resources (opcionales, bajo costo, alto valor):**
- `escriba://sessions/latest` → Markdown canónico de la última reunión.
- `escriba://sessions/{session_id}` → Markdown canónico de una sesión específica.

#### C. Unificación de `watch_folder` (`src/escriba/watch/watch_folder.py`)
Actualmente `watch_folder` llama a `transcribe_file()` directamente y solo escribe `.txt`/`.json` sueltos sin registrar la sesión en SQLite ni disparar `knowledge/`.
- Extraer un caso de uso compartido `ingest_audio_file(path: Path, *, db: Database, config: AppConfig, source: str, title: str | None = None) -> dict` en `src/escriba/app/ingestion.py` (reusado por `watch_folder`, CLI `escriba transcribe` y MCP `transcribe_audio`).
- Flujo unificado: validar audio → transcribir con backend configurado (respetando `cohere-nano` / `mlx-audio`, no solo `faster-whisper`) → insertar sesión + segmentos en `Database` → exportar Markdown canónico vía `LocalMarkdownAdapter` → ejecutar hooks configurados (`CustomScriptAdapter` / `WebhookAdapter`).
- Habilitar `watch_folder` opcional desde `escriba.toml`:
  ```toml
  [ingest]
  watch_dir = "~/Library/Mobile Documents/com~apple~CloudDocs/EscribaInbox"
  enabled = false
  archive_processed = true
  ```
  Esto cierra el flujo **iPhone (reuniones presenciales) → Apple Shortcut → carpeta sincronizada → Escriba transcribe local → Markdown + MCP + Hermes**.

---

### 3.3 Application — Defaults Agent-First y Configuración (`config.py`, `export_worker.py`)

- **Export Markdown habilitado por defecto:** cambiar el default de `KnowledgeStoreConfig` para que `local_markdown` escriba automáticamente a `~/Documents/Escriba` al finalizar cada sesión (configurable o desactivable con `provider = "none"`), sin requerir que el usuario configure nada manualmente tras instalar.
- **Post-hooks componibles:** permitir ejecutar **simultáneamente** `local_markdown` (siempre disponible como salida canónica en disco) **más** un hook opcional (`custom_script` o `webhook`) para notificar a Hermes u otro agente cuando termina una sesión. Hoy `KnowledgeStoreConfig.provider` es excluyente (`local_markdown` *o* `custom_script` *o* `webhook`), lo cual obliga a elegir entre guardar el `.md` o disparar un script.
  - Propuesta limpia en `escriba.toml`:
    ```toml
    [output]
    markdown_dir = "~/Documents/Escriba"
    auto_export_markdown = true

    [hooks]
    on_session_complete_script = "" # ruta bajo ~/.escriba/scripts o Application Support
    on_session_complete_webhook = ""
    ```
    Mantener lectura backward-compatible de `[knowledge_store]` existente.
- **Payload del hook (`src/escriba/knowledge/payload.py`):** agregar `markdown_path` explícito al JSON que recibe `CustomScriptAdapter` / `WebhookAdapter`, para que el script receptor (ej. puente hacia Hermes) solo tenga que leer ese archivo.

---

### 3.4 Presentation — Menubar Ultraligero y CLI (`menubar.py`, `cli.py`)

#### A. Menubar (`src/escriba/app/menubar.py`)
Reducir la UI gráfica a una barra de estado sobria y confiable:
- **Ícono nativo:** usar un template icon PNG/PDF monocromático (`resources/menubar-idle.png`, `resources/menubar-rec.png` con `template=True` en `rumps`) que se adapta a Light/Dark Mode de macOS; mostrar cronómetro compacto solo al grabar (`14:32`).
- **Indicador de salud de audio en vivo:** en el primer ítem informativo del menú durante grabación, mostrar estado real del stream (`Capturing: System + Mic · 12 segments`) o advertencia inmediata si lleva `> 15s` sin frames de audio (`Warning: no audio signal detected`).
- **Adiós `osascript display dialog`:** reemplazar `_show_call_dialog` por notificación macOS no bloqueante (`rumps.notification("Escriba", "Call detected", "Click Record in menu bar to capture")` + ítem destacado `Record detected call (Zoom)` arriba del menú) o inicio automático silencioso cuando `start_mode = "auto"`. Nunca robar foco de teclado en medio de una llamada.
- **Menú principal limpio:**
  - `Start Recording` / `Stop Recording (14:32)`
  - `Quick Note…` (solo durante grabación: entrada rápida opcional que se guarda en `user_notes` / `## Scratchpad`)
  - Separador
  - `Recent Sessions ▸` (últimas 5 sesiones; click abre el `.md` en el editor por defecto, o sub-acción `Copy Markdown Path`)
  - `Audio Source ▸` (`System + Mic`, `Mic Only`, `System Only`)
  - `Open Recordings Folder` (`open ~/Documents/Escriba`)
  - `Edit Config (escriba.toml)`
  - Separador
  - `Open Legacy Dashboard` (solo si el usuario lo pide explícitamente; no se lanza al inicio)
  - `Quit`

#### B. CLI (`src/escriba/cli.py`)
Comandos de primera clase para uso en terminal y onboarding del equipo:
- `escriba mcp` — arranca el servidor MCP `stdio`.
- `escriba doctor` — checklist ejecutable con exit code `0`/`1`:
  - macOS version + arquitectura Apple Silicon
  - Binario `swift-audio-capture` compilado y ejecutable
  - Permisos: Micrófono + System Audio / Screen Recording
  - Modelo ASR local descargado y ruta de caché
  - Directorio de salida Markdown escribible + estado de SQLite/FTS5
  - Estado del daemon/menubar (corriendo o detenido)
- `escriba setup` — onboarding interactivo en < 2 min:
  1. Crea `escriba.toml` con defaults recomendados (`mlx-audio`, `cohere-nano`, `audio_source = "both"`, `auto_export_markdown = true`).
  2. Pre-descarga el modelo ASR (`cohere-nano`, ~540 MB).
  3. Corre `escriba doctor`.
  4. Imprime los snippets listos para copiar y pegar en:
     - **Claude Code:** `claude mcp add escriba -- uv --directory /path/to/escriba run escriba mcp` (o `escriba mcp` si está instalado globalmente con `uv tool install`).
     - **Codex CLI:** bloque `[mcp_servers.escriba]` en `~/.codex/config.toml`.
     - **Hermes Agent:** bloque `mcp_servers.escriba` en `~/.hermes/config.yaml`.
- `escriba sessions [--limit 20] [--json]`
- `escriba show <session_id|latest> [--raw] [--json]`
- `escriba search <query> [--limit 20] [--json]`
- `escriba transcribe <audio_path> [--title "..."] [--json]`

#### C. Política para el Dashboard Web (`index.html` + `pywebview`)
- **Fase actual (v1.6):** se congela `src/escriba/app/static/index.html` (no más inversión de features ni rediseño visual). Sigue accesible vía `escriba app --legacy-ui` o desde `Open Legacy Dashboard` por si alguien necesita reproducir audio con seek o hacer merge/split manual mientras adopta el flujo agent-first.
- **Fase posterior (v2.0):** evaluar eliminación de `pywebview` y `index.html` una vez que `escriba mcp` + menubar + CLI lleven 30 días en uso diario sin necesitar el dashboard.

---

## 4. Integración de Referencia: Miguel (Hermes + `brain`) y Equipo

### Flujo A — Equipo GOES / Devs con Claude Code o Codex (0 infraestructura extra)
1. Instalar Escriba (`uv tool install` o `git clone` + `escriba setup`).
2. Dejar `escriba app` corriendo en el menubar (auto-detecta llamadas de Meet/Teams/Zoom).
3. Registrar `escriba mcp` en Claude Code / Codex.
4. Al terminar una reunión, en su terminal del proyecto:
   - *"Usa escriba para leer mi última reunión, renombra los speakers según quién habló, extrae decisiones técnicas y abre los issues pendientes en este repo."*

### Flujo B — Miguel (Hermes + `brain` + Matrix + iPhone)
1. **Reuniones en Mac:** Escriba graba en local → al colgar escribe `~/Documents/Escriba/<fecha>_<slug>.md` → `on_session_complete_script` dispara un script ligero (`scripts/notify_hermes.py`, fuera del core) o copia a la bandeja de ingesta de Hermes → Hermes lee el `.md`, cruza con `brain` (proyectos, personas, delegaciones, ADRs), crea la nota curada en `brain/meetings/` y avisa en Matrix con el resumen + próximos pasos.
2. **Reuniones presenciales (iPhone):** Apple Shortcut de 1 tap graba audio y lo guarda en carpeta sincronizada (iCloud Drive / Tailscale / Syncthing) → `escriba watch` en el Mac procesa el archivo con `ingest_audio_file()` → genera sesión en SQLite + `.md` canónico → dispara el mismo hook hacia Hermes + queda consultable en `escriba mcp`.

---

## 5. Trade-offs y Decisiones de Diseño

1. **SDK oficial `mcp` (`FastMCP`) vs. JSON-RPC `stdio` a mano:**
   - **Decisión:** usar `mcp>=1.2.0` (`FastMCP`).
   - **Por qué:** evita bugs sutiles de negociación de protocolo, validación de JSON Schema y framing `stdio` entre Claude Code, Codex, Cursor y Hermes. Trade-off: 1 dependencia nueva, acotada y estándar de facto.
2. **Congelar dashboard legacy vs. borrar `index.html` + `pywebview` de inmediato:**
   - **Decisión:** congelar y ocultar detrás de `Open Legacy Dashboard` / `--legacy-ui` en v1.6; borrar en v2.0.
   - **Por qué:** permite validar el flujo agent-first en uso real sin romper workflows de emergencia (ej. split/merge o reproducción de audio) y evita PRs destructivos mezclados con features nuevas.
3. **¿SQLite sigue siendo fuente de verdad o pasamos a solo archivos Markdown?**
   - **Decisión:** SQLite sigue siendo la fuente de verdad transaccional (segmentos en streaming, FTS5, speakers, estado de sesión); el `.md` en `~/Documents/Escriba/` es una **proyección canónica sincronizada y atómica** (reconstruible desde SQLite con `escriba export --all`).
   - **Por qué:** evita corrupción por escrituras concurrentes durante grabación en vivo mientras entrega archivos planos impecables a agentes y herramientas UNIX.
4. **Control de grabación desde MCP (`recording_control`):**
   - **Decisión:** comunicar MCP con el proceso menubar/daemon vía HTTP local (`127.0.0.1:PORT`) o Unix socket existente, nunca instanciando audio capture dentro del proceso `stdio` de MCP.
   - **Por qué:** los clientes MCP arrancan y matan subprocesos `stdio` libremente; la captura de audio debe vivir en un proceso persistente independiente.
5. **Empaquetado para el equipo:**
   - **Decisión:** soportar instalación limpia vía `uv` (`uv tool install` o repo clonado con `uv run escriba`) + `escriba setup`.
   - **Por qué:** todo el equipo objetivo ya maneja terminal/Git/uv; evitar notarización `.dmg` / Tauri ahorra semanas de fricción de release.

---

## 6. Plan de Implementación por Sprints

### Sprint 1 — Base Agent-First (Contrato Markdown + FTS5 + `escriba mcp` + CLI)
- `src/escriba/transcribe/formats.py`: formato Markdown v2 (YAML frontmatter + turnos agrupados `TURN_MERGE_GAP_SECONDS`, sin anchors HTML) + tests unitarios.
- `src/escriba/knowledge/local_markdown.py` + `src/escriba/config.py`: escritura atómica, export Markdown habilitado por defecto y desacople de `[output]` + `[hooks]` (compatibilidad con `[knowledge_store]`).
- `src/escriba/app/database.py`: tabla virtual `segments_fts` (FTS5 `unicode61 remove_diacritics 2`), triggers, backfill idempotente y `search_fts()`.
- `src/escriba/app/ingestion.py` + `src/escriba/watch/watch_folder.py`: unificar `ingest_audio_file()` para que archivos externos entren a SQLite + Markdown + hooks.
- `src/escriba/mcp/server.py` + `pyproject.toml`: servidor `escriba mcp` (`stdio`, lazy imports, 7 tools + 2 resources) con tests de contrato MCP end-to-end.
- `src/escriba/cli.py`: `escriba mcp`, `escriba sessions`, `escriba show`, `escriba search`, `escriba transcribe`.

### Sprint 2 — Menubar de Confianza + Onboarding Equipo (`setup` / `doctor`)
- `src/escriba/app/menubar.py` + `resources/`: template icon nativo, eliminación de `osascript display dialog`, indicador de señal de audio activa, submenú `Recent Sessions` (abrir `.md` / copiar path), `Quick Note…` opcional y degradación del dashboard a `Open Legacy Dashboard`.
- `src/escriba/cli.py`: `escriba doctor` y `escriba setup` (con snippets listos para Claude Code, Codex y Hermes).
- `docs/agent-integration.md` + `scripts/examples/`: guía corta de instalación para equipo + receta de integración Hermes + `brain` + Apple Shortcut para iPhone.

---

## 7. Criterios de Aceptación y Verificación

### Gates deterministas del repo
- `uv run ruff check .` → 0 errores.
- `uv run mypy src` → 0 errores.
- `uv run pytest` → 100% verde (incluyendo suite nueva: `test_markdown_v2.py`, `test_fts5_search.py`, `test_mcp_server.py`, `test_ingestion_watch.py`, `test_doctor_cli.py`).

### Verificación funcional end-to-end
1. **Latencia de arranque MCP:** `time escriba mcp` handshake `initialize` + `tools/list` en `< 300 ms` sin importar `mlx` ni `faster_whisper` (verificado con test en subproceso limpio inspeccionando `sys.modules`).
2. **Búsqueda FTS5 en español:** buscar `reunion arquitectura` encuentra `"reunión sobre la arquitectura del RFC"` y devuelve snippet + `markdown_path`.
3. **Flujo completo con agente real:** conectar `escriba mcp` a Claude Code o Hermes, listar sesiones, leer `latest`, invocar `rename_speakers` y confirmar que el `.md` en `~/Documents/Escriba/` se actualiza atómicamente con los nuevos nombres en frontmatter y transcript.
4. **Flujo móvil (`watch_folder`):** soltar un `.m4a`/`.wav` de prueba en la carpeta vigilada y comprobar en `< 10s` que aparece como sesión en `list_sessions` (MCP), tiene `.md` v2 en disco y dispara el hook configurado.
5. **Menubar sin popups bloqueantes:** simular detección de llamada y verificar que no se invoca `osascript display dialog` ni se roba foco de ventana.

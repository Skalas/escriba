# Escriba

macOS menu bar app for local audio transcription (system audio + microphone) using Whisper on Apple Silicon.

## Installing

```bash
make install
```

This builds the `.app` bundle via `setup_app.py` and copies it to `/Applications/Escriba.app`. Do NOT use `pip install -e .` or `uv pip install` — the app runs through `uv` from the project directory.

## Running in development

```bash
uv run escriba app
```

## Key commands

- `make install` — build .app bundle and copy to /Applications
- `make download-model` — pre-download the local LLM model
- `uv run escriba app` — start menu bar app + HTTP server (dev)
- `uv run escriba live-stream` — CLI streaming transcription
- `uv run escriba list-devices` — list audio input devices
- `uv run escriba download-model` — download local LLM model
- `uv run escriba daemon start` — start background transcription daemon
- `uv run escriba watch-folder` — auto-transcribe new audio files in a folder
- `uv run escriba create-issues` — create GitHub issues from transcript
- `uv run escriba mcp` — stdio MCP server for agents (7 tools + `escriba://sessions/...` resources)
- `uv run escriba sessions|show <id|latest>|search <q>|transcribe <file>` — agent CLI (`--json`)
- `uv run escriba export [--all | <id>] [--output-dir DIR]` — rebuild canonical Markdown from SQLite

## Architecture

```
src/escriba/
├── app/                  # Menu bar app + web dashboard
│   ├── menubar.py        # rumps menu bar integration
│   ├── server.py         # stdlib HTTP server (no framework), port 19876
│   ├── session.py        # TranscriptionSession lifecycle
│   ├── database.py       # SQLite: folders, sessions, segments, segments_fts (FTS5)
│   ├── ingestion.py      # ingest_audio_file(): file → session → Markdown → hooks
│   ├── session_views.py  # Agent-facing queries/edits shared by MCP + CLI
│   └── static/index.html # Single-file SPA dashboard (HTML+CSS+JS)
├── audio/                # Audio capture
│   ├── screen_capture.py # ScreenCaptureKit system audio
│   ├── live_capture.py   # Live + streaming capture
│   ├── mic_monitor.py    # Microphone monitoring
│   ├── call_detection.py # Detect active calls
│   └── device_detection.py
├── transcribe/           # Whisper backends
│   ├── streaming.py      # Generic streaming transcription
│   ├── streaming_mlx.py  # MLX-whisper backend (Apple Silicon)
│   ├── streaming_mps.py  # MPS backend
│   ├── whisper.py        # faster-whisper / openai-whisper
│   ├── formats.py        # Export formats (txt, json)
│   └── config.py         # Transcription config
├── summarize/
│   └── llm_summary.py    # AI notes: local (mlx-lm), Gemini, Claude
├── speaker/              # Speaker detection/diarization
├── daemon/               # Background daemon mode
├── calendar/             # Apple Calendar integration
├── integrations/         # GitHub issues from transcripts
├── notify/               # Telegram notifications
├── watch/                # Folder watcher (ingests via ingestion.py when [ingest] on)
├── knowledge/            # Canonical Markdown v2 export, legacy stores, [hooks]
├── mcp/                  # `escriba mcp` (FastMCP, stdio) + typed agent errors
├── config.py             # AppConfig from escriba.toml
└── cli.py                # Typer CLI entry point
```

## Tech stack

- **Python 3.10+** managed with **uv** (never use pip directly)
- **Whisper backends**: mlx-whisper (default on Apple Silicon), faster-whisper, openai-whisper
- **Audio capture**: ScreenCaptureKit (system) + sounddevice (mic), Swift CLI helper
- **Menu bar**: rumps
- **Web dashboard**: stdlib `http.server`, single HTML file SPA
- **Database**: SQLite via stdlib `sqlite3`
- **AI summaries**: mlx-lm (local), google-genai, anthropic
- **Config**: `escriba.toml` (TOML), `.env` for API keys

## Dashboard (index.html)

Single-file SPA at `src/escriba/app/static/index.html`. Contains all CSS, HTML, and JS inline. Key design decisions:

- **No build step** — plain HTML/CSS/JS, no bundler or framework
- **Apple HIG-inspired** — SF Pro font, system colors, 12px radius cards
- **Dark mode** — auto via `prefers-color-scheme`, separate token set
- **SVG icons** — all icons are inline SVGs (Lucide-style), no emoji icons
- **Accessibility** — `aria-label` on icon buttons, `:focus-visible` rings, `prefers-reduced-motion`
- **Design tokens** — CSS custom properties for all colors, shadows, radii, transitions

### Dashboard views

1. **Empty state** — microphone SVG illustration, prompt to start recording
2. **Live view** — real-time transcript during recording, AI notes generation
3. **Session detail** — past session transcript, notes (markdown), audio player with segment sync
4. **Settings** — audio, transcription, speaker detection, AI model, keyboard shortcuts

### API endpoints (server.py)

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/status` | Recording status |
| GET | `/api/version` | App version, git build, backend/model, platform |
| GET | `/api/sessions` | List all sessions + folders |
| GET | `/api/sessions/:id` | Session detail + segments |
| GET | `/api/sessions/:id/audio` | Serve WAV with Range support |
| GET | `/api/config` | Current config + env key status |
| GET | `/api/models` | Available AI models |
| POST | `/api/recording/start` | Start recording |
| POST | `/api/recording/stop` | Stop recording |
| POST | `/api/sessions/merge` | Merge multiple sessions |
| POST | `/api/sessions/move` | Move sessions to folder |
| POST | `/api/sessions/:id/generate-notes` | AI-generate notes |
| POST | `/api/prompts/enhance` | AI-refine a user's prompt text |
| POST | `/api/sessions/:id/retranscribe` | Re-transcribe from WAV |
| PUT | `/api/config` | Update config + env keys |
| PUT | `/api/sessions/:id/rename` | Rename session |
| DELETE | `/api/sessions/:id` | Delete session |
| POST/PUT/DELETE | `/api/folders/...` | Folder CRUD |

## Config

- `escriba.toml` in project root — all app settings
- `.env` for API keys (`GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, `HUGGINGFACE_TOKEN`)
- Never put inline comments on `.env` values — python-dotenv parses them as part of the value
- `[prompts]` section holds the user-customizable AI `system_prompt` (must keep the `{transcript}` and `{prompt}` placeholders) and `[[prompts.templates]]` quick-prompt chips; empty values fall back to `DEFAULT_SYSTEM_PROMPT` / `DEFAULT_PROMPT_TEMPLATES` in `config.py`
- `PUT /api/config` deep-merges into existing `escriba.toml` (via `update_config_toml`), so partial saves no longer overwrite other sections
- `[output]` — canonical Markdown v2 (`markdown_dir`, `auto_export_markdown = true`); falls back to `[knowledge_store.local-markdown].output_dir` and replaces that legacy provider when enabled
- `[hooks]` — `on_session_complete_script` (jailed under `knowledge_store.custom-script.scripts_dir`) / `on_session_complete_webhook` (HTTPS); payload includes `markdown_path`
- `[ingest]` — `watch_dir`, `enabled`, `archive_processed` for `escriba watch`
- MCP server must never import mlx/mlx_audio/faster_whisper/rumps/pywebview/sounddevice at module level (guarded by `tests/test_mcp_server.py`); `mcp` is pinned `<2` (FastMCP API)
- `[auto_record]` — mic-activation auto-record (opt-in, `enabled = false` by default):
  - `start_mode`: `"prompt"` (dialog + menu item) or `"auto"` (start immediately via `try_start_recording`)
  - `cooldown_seconds`: after dismissing the prompt, ignore new detections for this long (default 60)
  - `poll_interval`: menubar poll interval in seconds (default 3)
  - `start_debounce_seconds`: mic must stay active this long before a call is considered started (default 3.0)
  - `stop_debounce_seconds`: mic must stay inactive this long before a call is considered ended (default 5.0)

## Dependencies

Managed via `uv sync`. To add extras: `uv sync --extra <name>`. Never use `uv pip install`.

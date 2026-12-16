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
├── app/                  # Menu bar app + Preferences window
│   ├── menubar.py        # rumps menu bar integration
│   ├── server.py         # stdlib HTTP server (no framework), port 19876
│   ├── session.py        # TranscriptionSession lifecycle
│   ├── database.py       # SQLite: folders, sessions, segments, segments_fts (FTS5)
│   ├── ingestion.py      # ingest_audio_file(): file → session → Markdown → hooks
│   ├── session_views.py  # Agent-facing queries/edits shared by MCP + CLI
│   └── static/preferences.html # Preferences window (HTML+CSS+JS)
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
- **Preferences window**: stdlib `http.server` + pywebview, single HTML file (`GET /preferences`)
- **Database**: SQLite via stdlib `sqlite3`
- **AI summaries**: mlx-lm (local), google-genai, anthropic
- **Config**: `escriba.toml` (TOML), `.env` for API keys

## Preferences (preferences.html)

Single-file window at `src/escriba/app/static/preferences.html`. Served at `GET /preferences` (`/` redirects there) and opened from the menu bar item **Preferences…** (`Cmd+,`). Contains all CSS, HTML, and JS inline. Key design decisions:

- **No build step** — plain HTML/CSS/JS, no bundler or framework
- **Compact window** — Capture, Transcription, Output, and Advanced
- **Light and dark** — `color-scheme: light dark`
- **Diff saves** — the window sends only changed sections; `PUT /api/config` deep-merges
- **Non-consuming status poll** — `GET /api/status?peek=1` so one-shot errors stay available to `escriba mcp`

### Local API (server.py)

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/preferences` | Preferences window |
| GET | `/api/status` | Recording status. `?peek=1` does not consume one-shot errors or warnings |
| GET | `/api/version` | App version, git build, backend/model, platform |
| GET | `/api/config` | Current config + env key status |
| PUT | `/api/config` | Deep-merge config + env keys |
| POST | `/api/config/reload` | Reload `escriba.toml` into the running app |
| POST | `/api/config/open` | Open `escriba.toml` in the default editor |
| GET | `/api/models` | Available ASR models |
| POST | `/api/recording/start` | Start recording |
| POST | `/api/recording/stop` | Stop recording |
| POST | `/api/download-model` | Start a local model download |
| GET | `/api/download-model/status` | Download progress |
| POST | `/api/download-model/cancel` | Cancel the in-flight download |
| GET | `/api/calendar/calendars` | Calendars for the allowlist |
| GET | `/api/doctor` | Local health checks and MCP snippets |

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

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

## Architecture

```
src/escriba/
├── app/                  # Menu bar app + Preferences window
│   ├── menubar.py        # rumps menu bar integration
│   ├── server.py         # stdlib HTTP server (no framework), port 19876
│   ├── session.py        # TranscriptionSession lifecycle
│   ├── database.py       # SQLite: folders, sessions, segments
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
│   └── llm_summary.py    # AI notes: local (mlx-lm), Gemini, Codex
├── speaker/              # Speaker detection/diarization
├── daemon/               # Background daemon mode
├── calendar/             # Apple Calendar integration
├── integrations/         # GitHub issues from transcripts
├── notify/               # Telegram notifications
├── watch/                # Folder watcher for audio files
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

Single-file window at `src/escriba/app/static/preferences.html`. Served at `GET /preferences` (`/` redirects there) and opened from the menu bar item **Preferences…** (`Cmd+,`). Contains all CSS, HTML, and JS inline.

- **No build step** — plain HTML/CSS/JS, no bundler or framework
- **Compact window** — Capture, Transcription, Output, and Advanced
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

## Dependencies

Managed via `uv sync`. To add extras: `uv sync --extra <name>`. Never use `uv pip install`.

<!-- metate:codebase-memory start -->
## Code Discovery — prefer the knowledge graph

This repo is indexed by **codebase-memory-mcp**. For **structural** code discovery,
prefer its MCP tools over plain grep / file-by-file reading.

Priority for code questions (functions, classes, routes, callers, call chains, impact, dead code):
1. `search_graph` — find symbols by name/label/pattern
2. `trace_path` — who calls X / what X calls (call chains, data flow, cross-service)
3. `get_code_snippet` — exact symbol source by qualified name
4. `query_graph` — Cypher for complex patterns
5. `get_architecture` — high-level project map

Fall back to grep freely for: string literals, error messages, config and non-code
files, or when the graph returns too little. If the repo isn't indexed yet, run
`index_repository` first. Always read a file before editing it.
<!-- metate:codebase-memory end -->

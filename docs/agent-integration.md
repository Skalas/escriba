# Agent integration playbook

Escriba records and transcribes meetings on your Mac, then writes one Markdown
file per session. Agents get at those notes in one of two ways: over MCP, or by
reading the Markdown files directly. This guide covers the team install, both
access paths, and an optional post-recording hook.

## 1. Two-minute team install

```bash
git clone <escriba repo> && cd escriba
uv sync                                  # Python + deps, no pip
(cd swift-audio-capture && swift build -c release)   # system-audio tap
uv run escriba setup                     # writes agent-first defaults, runs doctor
uv run escriba doctor                    # re-check any time; exit 1 = something is broken
make install                             # optional: /Applications/Escriba.app
```

`escriba setup` only adds keys that are missing from `escriba.toml`. It never
overwrites a value you already set. Rewriting the file drops TOML comments, so
keep notes elsewhere. The defaults are:

| Key | Default | Why |
|-----|---------|-----|
| `streaming.backend` / `model_size` | `mlx-audio` / `cohere-nano` | Fast on-device ASR. Added only when *both* keys are unset |
| `audio.audio_source` | `both` | System audio + microphone |
| `[knowledge_store.local-markdown]` `output_dir` | `~/Documents/Escriba` | Where Markdown notes are written |

Useful flags: `--non-interactive` (CI/scripts), `--download-model`
(pre-fetch the ASR weights so the first recording starts offline), `--json`,
`--config PATH`.

`escriba doctor` checks the platform (Apple Silicon, macOS 14.2+), the Swift
`audio-capture` binary, capture permissions (it never triggers a prompt), the
ASR model cache, the SQLite/FTS5 database, the Markdown folder, and whether the
local server is up. Only `fail` results make it exit 1. Warnings such as
"server not running" are informational.

## 2. Connect an agent over MCP

`escriba setup` prints these snippets with your checkout path filled in.
`<repo>` below is the absolute path of your Escriba checkout.

**Claude Code**

```bash
claude mcp add escriba -- uv run --directory <repo> escriba mcp
```

**Codex CLI** (`~/.codex/config.toml`)

```toml
[mcp_servers.escriba]
command = "uv"
args = ["run", "--directory", "<repo>", "escriba", "mcp"]
```

**Hermes Agent** (`config.yaml`)

```yaml
mcp_servers:
  escriba:
    command: "uv"
    args: ["run", "--directory", "<repo>", "escriba", "mcp"]
```

Generate them programmatically with
`escriba.app.setup_wizard.generate_mcp_snippets(escriba_bin=..., repo_dir=...)`.

## 3. No MCP: just reference the Markdown

Every finished session is exported to
`~/Documents/Escriba/<Session name>_<id8>.md`. Any agent that can read files can
use it:

```text
> Summarize the decisions in @~/Documents/Escriba/Weekly_sync_3f9c2a1b.md
```

From the menu bar, **Recent Sessions** opens the latest notes and
**Copy Latest Path** puts the newest file's path on the clipboard, ready to
paste after `@`.

## 4. Power-user recipe: recordings flow into your second brain

The goal: every meeting ends up in `~/brain/meetings/`, and your agent gets an
inbox event it can act on (follow-ups, tasks, CRM notes).

1. **Post-recording hook.** Keep the local Markdown export on and add the
   hook next to it. The two compose, so the note is still written to
   `markdown_dir` before the script runs:

   ```bash
   mkdir -p ~/.escriba/scripts
   cp scripts/examples/notify_hermes.py ~/.escriba/scripts/
   chmod +x ~/.escriba/scripts/notify_hermes.py
   ```

   ```toml
   [output]
   auto_export_markdown = true
   markdown_dir = "~/Documents/Escriba"

   [hooks]
   on_session_complete_script = "~/.escriba/scripts/notify_hermes.py"
   ```

   Do not switch `knowledge_store.provider` to `"custom-script"` for this:
   that replaces the Markdown export instead of adding to it.

   The script reads the session JSON on stdin. It accepts `session_id` /
   `markdown_path` when present and `session.id` otherwise. It atomically
   writes `$ESCRIBA_INBOX_DIR/<timestamp>_<id>.json` (default `~/brain/inbox`),
   and, when `ESCRIBA_MEETINGS_DIR` is set, copies the Markdown note there too.
   It never shells out, and session IDs are sanitized before they become file
   names.

2. **In-person meetings from the iPhone.** Create an Apple Shortcut that
   records with *Voice Memos*/*Record Audio* and saves the file to an iCloud
   Drive folder, e.g. `iCloud Drive/Escriba Inbox`. On the Mac, run:

   ```bash
   uv run escriba watch \
     --dir ~/Library/Mobile\ Documents/com~apple~CloudDocs/Escriba\ Inbox \
     --output-dir ~/brain/meetings/voice-memos
   ```

   Synced audio is transcribed as it arrives, and the transcripts land in
   `--output-dir`, where your agent can read them like any other note.

3. **Point your agent at the inbox.** Have Hermes (or any agent) watch
   `~/brain/inbox` and read the `markdown_path` / `meeting_note` from each
   event.

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| Menu shows "Warning: no audio signal detected" | Nothing has been transcribed after 15 s. Check the Bluetooth headset profile, then run `escriba doctor` |
| `swift_audio_capture` fails | `cd swift-audio-capture && swift build -c release` |
| `asr_model` warns | `escriba setup --download-model` |
| Agent can't find notes | `escriba doctor` prints the resolved Markdown folder |

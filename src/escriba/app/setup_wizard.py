"""``escriba setup`` — write agent-first defaults, fetch the model, run doctor.

Pure orchestration: returns a result dict and leaves all printing to the CLI
layer so ``--json`` output stays machine-readable.
"""

from __future__ import annotations

import json
import shlex
from collections.abc import Callable
from pathlib import Path
from typing import Any

from escriba.app.doctor import asr_repo_id, run_doctor
from escriba.config import KnowledgeStoreMdConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
CONFIG_FILENAME = "escriba.toml"
MCP_SERVER_NAME = "escriba"
MCP_SUBCOMMAND = "mcp"

# backend + model_size are a unit: a Whisper size under mlx-audio (or the
# reverse) fails validation, so they are only added when both are absent.
RECOMMENDED_STREAMING = {"backend": "mlx-audio", "model_size": "cohere-nano"}
RECOMMENDED_AUDIO = {"audio_source": "both"}
# TOML section name read by AppConfig.load() (hyphen, unlike the dataclass field).
LOCAL_MARKDOWN_SECTION = "local-markdown"
RECOMMENDED_MARKDOWN = {"output_dir": KnowledgeStoreMdConfig().output_dir}

DOWNLOAD_SKIPPED = "skipped"
DOWNLOAD_DONE = "downloaded"
DOWNLOAD_FAILED = "failed"
DOWNLOAD_UNSUPPORTED = "unsupported"


# --- MCP snippets -------------------------------------------------------------


def _mcp_command(escriba_bin: str | None, repo_dir: Path | None) -> list[str]:
    if escriba_bin:
        return [escriba_bin, MCP_SUBCOMMAND]
    directory = repo_dir or PROJECT_ROOT
    return ["uv", "run", "--directory", str(directory), "escriba", MCP_SUBCOMMAND]


def generate_mcp_snippets(
    escriba_bin: str | None = None, repo_dir: Path | None = None
) -> dict[str, str]:
    """Copy-paste MCP registration for Claude Code, Codex CLI and Hermes.

    Defaults to ``uv run --directory <repo> escriba mcp`` because Escriba runs
    from its project directory rather than a global install.
    """
    command, *args = _mcp_command(escriba_bin, repo_dir)
    quoted_args = json.dumps(args)
    return {
        "claude_code": shlex.join(
            ["claude", "mcp", "add", MCP_SERVER_NAME, "--", command, *args]
        ),
        "codex": (
            f"[mcp_servers.{MCP_SERVER_NAME}]\n"
            f"command = {json.dumps(command)}\n"
            f"args = {quoted_args}\n"
        ),
        "hermes": (
            "mcp_servers:\n"
            f"  {MCP_SERVER_NAME}:\n"
            f"    command: {json.dumps(command)}\n"
            f"    args: {quoted_args}\n"
        ),
    }


# --- config defaults ------------------------------------------------------------


def _load_existing(path: Path) -> dict[str, Any]:
    from escriba.config import _load_toml

    return _load_toml(path) if path.exists() else {}


def missing_recommended_defaults(existing: dict[str, Any]) -> dict[str, Any]:
    """The recommended keys the user has not set, as a nested update dict."""
    updates: dict[str, Any] = {}
    streaming = existing.get("streaming", {})
    if not any(key in streaming for key in RECOMMENDED_STREAMING):
        updates["streaming"] = dict(RECOMMENDED_STREAMING)
    audio = existing.get("audio", {})
    if "audio_source" not in audio and "mic_only" not in audio:
        updates["audio"] = dict(RECOMMENDED_AUDIO)
    local_markdown = existing.get("knowledge_store", {}).get(LOCAL_MARKDOWN_SECTION, {})
    if "output_dir" not in local_markdown:
        updates["knowledge_store"] = {LOCAL_MARKDOWN_SECTION: dict(RECOMMENDED_MARKDOWN)}
    return updates


def _flatten_keys(updates: dict[str, Any], prefix: str = "") -> list[str]:
    keys: list[str] = []
    for key, value in updates.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, dict):
            keys.extend(_flatten_keys(value, f"{dotted}."))
        else:
            keys.append(dotted)
    return keys


def _default_config_path() -> Path:
    from escriba.config import resolve_config_path

    return resolve_config_path() or PROJECT_ROOT / CONFIG_FILENAME


# --- model download ---------------------------------------------------------------


def _download_repo(repo_id: str) -> None:
    from escriba.summarize.llm_summary import download_model_snapshot

    download_model_snapshot(repo_id)


def _download_model(
    config: Any, downloader: Callable[[str], None]
) -> dict[str, Any]:
    repo_id = asr_repo_id(config.streaming.backend, config.streaming.model_size)
    if repo_id is None:
        return {"status": DOWNLOAD_UNSUPPORTED, "repo_id": None}
    try:
        downloader(repo_id)
    except Exception as exc:
        return {"status": DOWNLOAD_FAILED, "repo_id": repo_id, "error": str(exc)}
    return {"status": DOWNLOAD_DONE, "repo_id": repo_id}


def _ask_yes_no(question: str) -> bool:
    try:
        return input(f"{question} [y/N] ").strip().lower() in {"y", "yes"}
    except EOFError:
        return False


# --- orchestration ------------------------------------------------------------------


def run_setup(
    *,
    non_interactive: bool = False,
    config_path: Path | None = None,
    download_model: bool = False,
    ask: Callable[[str], bool] = _ask_yes_no,
    downloader: Callable[[str], None] = _download_repo,
) -> dict[str, Any]:
    """Create/complete ``escriba.toml``, optionally fetch the ASR model, run doctor.

    Existing keys are never overwritten. Interactive mode confirms before
    writing and offers the model download; ``non_interactive`` never prompts.
    """
    from escriba.config import AppConfig, update_config_toml

    path = config_path or _default_config_path()
    existed = path.exists()
    updates = missing_recommended_defaults(_load_existing(path))
    added_keys = _flatten_keys(updates)

    write = bool(updates) and (
        non_interactive or ask(f"Add {', '.join(added_keys)} to {path}?")
    )
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        update_config_toml(updates, path)

    config = AppConfig.load(path)

    if not download_model and not non_interactive:
        download_model = ask("Download the transcription model now?")
    model = (
        _download_model(config, downloader)
        if download_model
        else {"status": DOWNLOAD_SKIPPED, "repo_id": None}
    )

    report = run_doctor(config)
    return {
        "ok": report.ok,
        "config_path": str(path),
        "config_created": write and not existed,
        "added_keys": added_keys if write else [],
        "model_download": model,
        "doctor": report.to_dict(),
        "mcp_snippets": generate_mcp_snippets(),
    }

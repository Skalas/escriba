from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import typer
from dotenv import load_dotenv

from escriba.audio.call_detection import (
    wait_for_call_start,
)
from escriba.audio.device_detection import (
    list_audio_devices,
    auto_detect_devices,
)
from escriba.app import session_views
from escriba.app.database import Database
from escriba.audio.live_capture import run_live_capture, run_streaming_capture
from escriba.config import AppConfig, ConfigValidationError, config_to_dict
from escriba.knowledge.export_worker import export_session_markdown
from escriba.mcp.errors import EscribaAgentError
from escriba.transcribe.formats import format_turn_timestamp
from escriba.daemon.client import DaemonClient, is_daemon_running
from escriba.daemon.server import run_daemon
from escriba.watch.watch_folder import watch_folder


logger = logging.getLogger(__name__)

T = TypeVar("T")


app = typer.Typer(
    name="escriba",
    add_completion=False,
    invoke_without_command=True,
    help="Escriba - Local system + mic audio transcription (macOS).",
)


@app.callback()
def _main_callback(
    ctx: typer.Context,
    config: Path | None = typer.Option(
        None,
        "--config",
        help="Path to Escriba TOML config.",
        exists=False,
        dir_okay=False,
        file_okay=True,
        readable=True,
    ),
    print_config: bool = typer.Option(
        False,
        "--print-config",
        help="Print resolved config as JSON and exit.",
    ),
) -> None:
    load_dotenv()
    # Mirror HUGGINGFACE_TOKEN into the vars huggingface_hub reads, once, at the
    # process entry point — covers every command and any spawn child (which
    # inherits os.environ), so no model-loading path can download anonymously.
    from escriba.summarize.llm_summary import ensure_hf_hub_token_env

    ensure_hf_hub_token_env()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if ctx.invoked_subcommand in CONFIG_TOLERANT_COMMANDS:
        # doctor/setup diagnose or repair a broken config themselves.
        ctx.obj = {"config": None, "config_path": config}
        return
    cfg = AppConfig.load(config)
    ctx.obj = {"config": cfg}

    if print_config:
        print(json.dumps(config_to_dict(cfg), indent=2, ensure_ascii=False))
        raise typer.Exit(code=0)


def _get_cfg(ctx: typer.Context) -> AppConfig:
    cfg = (ctx.obj or {}).get("config")
    if not isinstance(cfg, AppConfig):
        # Should not happen, but keep a safe fallback.
        cfg = AppConfig.load(None)
    return cfg


@app.command("live")
def cmd_live(
    ctx: typer.Context,
    output_dir: Path = typer.Option(
        Path("transcripts"),
        "--output-dir",
        help="Directorio donde guardar transcripciones.",
    ),
    combined: Path | None = typer.Option(
        None, "--combined", help="Archivo para transcripción combinada."
    ),
) -> None:
    cfg = _get_cfg(ctx)
    run_live_capture(output_dir, combined, config=cfg)


@app.command("live-stream")
def cmd_live_stream(
    ctx: typer.Context,
    auto_start: bool = typer.Option(
        False,
        "--auto-start",
        help="Esperar automáticamente a que inicie una llamada antes de comenzar la transcripción.",
    ),
    output_dir: Path = typer.Option(
        Path("transcripts"),
        "--output-dir",
        help="Directorio donde guardar transcripciones.",
    ),
    combined: Path | None = typer.Option(
        None, "--combined", help="Archivo para transcripción combinada en tiempo real."
    ),
    model_size: str | None = typer.Option(
        None,
        "--model-size",
        help=(
            "Modelo: mlx-audio → cohere-nano, cohere-2b, mlx-community/<model>; "
            "Whisper → tiny, base, small, medium, turbo, large."
        ),
    ),
    chunk_duration: float | None = typer.Option(
        None,
        "--chunk-duration",
        help="Duración de chunks en segundos (default: 15.0).",
        min=0.5,
    ),
    language: str | None = typer.Option(
        None,
        "--language",
        help="Idioma para transcripción (código ISO 639-1).",
    ),
    no_realtime_output: bool = typer.Option(
        False,
        "--no-realtime-output",
        help="No mostrar transcripciones en consola en tiempo real.",
    ),
    device: str | None = typer.Option(
        None,
        "--device",
        help="Dispositivo a usar para transcripción (auto|cpu|cuda).",
    ),
    format: str | None = typer.Option(
        None,
        "--format",
        help="Formatos de exportación separados por comas (txt,json). Ejemplo: txt,json.",
    ),
    backend: str | None = typer.Option(
        None,
        "--backend",
        help="Backend: mlx-audio|mlx-whisper|faster-whisper (openai-whisper: deprecated).",
    ),
    metrics: bool = typer.Option(
        False,
        "--metrics",
        help="Mostrar métricas de captura y transcripción al finalizar.",
    ),
    summarize: bool = typer.Option(
        False,
        "--summarize",
        help="Generar resumen automático con LLM al finalizar.",
    ),
    summary_model: str | None = typer.Option(
        None,
        "--summary-model",
        help="Modelo LLM para resumen (gemini o claude).",
    ),
    speaker_detection: bool = typer.Option(
        False,
        "--speaker-detection",
        help="(Legacy) Habilitar detección simple de cambios de speaker.",
    ),
) -> None:
    cfg = _get_cfg(ctx)

    # Auto-start when call detected
    if auto_start:
        print("Waiting for call to start...")
        app_name = wait_for_call_start()
        if app_name:
            print(f"Call detected in {app_name}. Starting transcription...")
        else:
            print("No call detected. Starting anyway...")

    # Apply CLI overrides (flags > config > env)
    overrides: dict[str, object] = {}
    if model_size:
        overrides["model_size"] = model_size
    if chunk_duration is not None:
        overrides["chunk_duration"] = chunk_duration
    if language:
        overrides["language"] = language
    if no_realtime_output:
        overrides["realtime_output"] = False
    if device:
        overrides["device"] = device
    if format:
        overrides["export_formats"] = [
            v.strip() for v in format.split(",") if v.strip()
        ]
    if backend:
        overrides["backend"] = backend
    if metrics:
        overrides["show_metrics"] = True
    if summarize:
        overrides["summarize"] = True
    if summary_model:
        overrides["summary_model"] = summary_model
    if speaker_detection:
        # Keep compatibility with previous flag: enables simple mode.
        overrides["speaker_mode"] = "simple"

    try:
        run_streaming_capture(
            output_dir,
            combined_transcript=combined,
            config=cfg,
            streaming_overrides=overrides,
        )
    except ConfigValidationError as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("watch")
def cmd_watch(
    ctx: typer.Context,
    input_dir: Path | None = typer.Option(
        None,
        "--dir",
        help="Directorio a observar (default: [ingest].watch_dir o ./audios).",
    ),
    output_dir: Path = typer.Option(
        Path("transcripts"),
        "--output-dir",
        help="Directorio donde guardar transcripciones (modo legacy).",
    ),
    combined: Path | None = typer.Option(
        None, "--combined", help="Archivo para transcripción combinada."
    ),
    ingest: bool | None = typer.Option(
        None,
        "--ingest/--no-ingest",
        help="Crear sesiones + Markdown + hooks (default: [ingest].enabled).",
    ),
) -> None:
    cfg = _get_cfg(ctx)
    use_ingest = cfg.ingest.enabled if ingest is None else ingest
    watch_dir = input_dir or Path(cfg.ingest.watch_dir or "audios").expanduser()
    watch_folder(
        input_dir=watch_dir,
        output_dir=output_dir,
        combined_transcript=combined,
        db=_open_db() if use_ingest else None,
        config=cfg if use_ingest else None,
        archive_processed=use_ingest and cfg.ingest.archive_processed,
    )


@app.command("list-devices")
def cmd_list_devices() -> None:
    print("Detecting audio devices...\n")
    devices = list_audio_devices()

    if devices["inputs"]:
        print("Available audio input devices:")
        for device in devices["inputs"]:
            print(f"  [{device['index']}] {device['name']} (type: {device['type']})")
    else:
        print("No audio input devices found.")

    print("\nAuto-detection results:")
    system_device, mic_device = auto_detect_devices()
    if system_device:
        print(f"  System audio: Device {system_device}")
    else:
        print("  System audio: Using ScreenCaptureKit (no device needed)")
    if mic_device:
        print(f"  Microphone: Device {mic_device}")
    else:
        print("  Microphone: Not found")


daemon_app = typer.Typer(name="daemon", help="Gestiona el daemon de transcripción.")
app.add_typer(daemon_app, name="daemon")


@daemon_app.command("start")
def daemon_start(
    model_size: str = typer.Option(
        "base", "--model-size", help="Tamaño del modelo a cargar."
    ),
) -> None:
    if is_daemon_running():
        print("Daemon is already running.")
        raise typer.Exit(code=0)
    print(f"Starting daemon with model: {model_size}")
    run_daemon(model_size=model_size)


def _daemon_call(action):
    """Run a DaemonClient call, turning a lost connection into a clean message.

    Guards the TOCTOU window where the daemon dies between the liveness check
    and the command, so the CLI never surfaces a raw ConnectionError traceback.
    """
    try:
        return action(DaemonClient())
    except ConnectionError:
        print("Daemon is not running.")
        raise typer.Exit(code=1)


@daemon_app.command("stop")
def daemon_stop() -> None:
    if not is_daemon_running():
        print("Daemon is not running.")
        raise typer.Exit(code=0)
    response = _daemon_call(lambda c: c.stop_daemon())
    if response.get("success"):
        print("Daemon stopped.")
    else:
        raise typer.Exit(code=1)


@daemon_app.command("status")
def daemon_status() -> None:
    if not is_daemon_running():
        print("Daemon is not running.")
        raise typer.Exit(code=0)
    response = _daemon_call(lambda c: c.status())
    if response.get("success"):
        status = response.get("status", {})
        print("Daemon Status:")
        print(f"  Running: {status.get('running', False)}")
        print(f"  Model loaded: {status.get('model_loaded', False)}")
        print(f"  Model size: {status.get('model_size', 'N/A')}")
        print(f"  Recording: {status.get('recording', False)}")
    else:
        raise typer.Exit(code=1)


@daemon_app.command("start-recording")
def daemon_start_recording(
    output_dir: Path = typer.Option(Path("transcripts"), "--output-dir"),
    combined: Path | None = typer.Option(None, "--combined"),
) -> None:
    if not is_daemon_running():
        print("Daemon is not running. Start it with: escriba daemon start")
        raise typer.Exit(code=1)
    response = _daemon_call(
        lambda c: c.start_recording(
            output_dir=str(output_dir), combined=str(combined) if combined else None
        )
    )
    if response.get("success"):
        print(f"Recording started. Output: {output_dir}")
    else:
        raise typer.Exit(code=1)


@daemon_app.command("stop-recording")
def daemon_stop_recording() -> None:
    if not is_daemon_running():
        print("Daemon is not running.")
        raise typer.Exit(code=0)
    response = _daemon_call(lambda c: c.stop_recording())
    if response.get("success"):
        print("Recording stopped.")
    else:
        raise typer.Exit(code=1)


@app.command("app")
def cmd_app(ctx: typer.Context) -> None:
    """Launch the menu bar app with web dashboard."""
    cfg = _get_cfg(ctx)
    from escriba.app.menubar import run_menubar_app

    run_menubar_app(config=cfg)


@app.command("create-issues")
def cmd_create_issues(
    transcript: Path = typer.Option(
        ..., "--transcript", help="Ruta al archivo de transcripción."
    ),
    repo: str = typer.Option(
        ..., "--repo", help="Repositorio en formato 'owner/repo'."
    ),
    model: str = typer.Option(
        "gemini", "--model", help="Modelo LLM (gemini o claude)."
    ),
) -> None:
    from escriba.integrations.github import create_issues_from_transcript

    if not transcript.exists():
        raise typer.BadParameter(f"Transcript file not found: {transcript}")

    print(f"Creating issues from transcript: {transcript}")
    print(f"Repository: {repo}")

    issues = create_issues_from_transcript(
        transcript_path=transcript,
        repo=repo,
        model=model,
    )

    if issues:
        print(f"\nCreated {len(issues)} issue(s):")
        for issue in issues:
            print(f"  #{issue['number']}: {issue['title']}")
            print(f"    {issue['url']}")
    else:
        print("No issues created.")


@app.command("check-update")
def cmd_check_update(
    ctx: typer.Context,
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Print structured JSON result.",
    ),
    current: str | None = typer.Option(
        None,
        "--current",
        help="Override running version (soak tests; also ESCRIBA_VERSION_OVERRIDE).",
    ),
) -> None:
    """Check GitHub for a newer Escriba release."""
    from escriba.app.updates import check_for_updates

    result = check_for_updates(override=current)
    if json_output:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    elif result.update_available:
        typer.echo(
            f"Update available: {result.current} -> {result.latest}"
            + (f" ({result.release_url})" if result.release_url else "")
        )
    elif result.error:
        typer.echo(f"No update info ({result.error}). Current version: {result.current}")
    else:
        typer.echo(f"Up to date ({result.current}).")
    if result.update_available:
        raise typer.Exit(code=2)


@app.command("update")
def cmd_update(
    ctx: typer.Context,
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Skip confirmation prompt.",
    ),
) -> None:
    """Download and install the latest Escriba release (macOS dev/install tree)."""
    from escriba.app.updates import (
        UpgradePreflightError,
        check_for_updates,
        run_upgrade_blocking,
    )

    check = check_for_updates(soak=False)
    if not check.update_available:
        if check.error:
            typer.echo(f"No update available ({check.error}).")
        else:
            typer.echo(f"Already on latest release ({check.current}).")
        raise typer.Exit(code=0)

    typer.echo(f"Update available: {check.current} -> {check.latest}")
    if check.release_notes_snippet:
        typer.echo(check.release_notes_snippet)
        typer.echo("")
    if not yes and not typer.confirm("Install update now?", default=True):
        raise typer.Exit(code=0)

    def on_progress(step: str, message: str) -> None:
        typer.echo(f"[{step}] {message}")

    try:
        result = run_upgrade_blocking(
            recording_active=False,
            release_tag=check.latest,
            assets=check.assets,
            on_progress=on_progress,
        )
    except UpgradePreflightError as exc:
        typer.echo(f"Update blocked: {exc.message}", err=True)
        raise typer.Exit(code=1) from exc
    except RuntimeError as exc:
        typer.echo(f"Update failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Installed to {result['installed_path']}")
    typer.echo("Quit and reopen Escriba from /Applications to run the new version.")


@app.command("download-model")
def cmd_download_model(
    ctx: typer.Context,
    model: str | None = typer.Option(
        None,
        "--model",
        help="HuggingFace model repo ID. Defaults to best model for your hardware.",
    ),
) -> None:
    """Pre-download the local LLM model so it's ready when you need it."""
    from escriba.summarize.llm_summary import recommend_model, get_system_ram_gb

    cfg = _get_cfg(ctx)
    model_id = model or cfg.local_llm.model

    if model_id == "auto":
        recommended = recommend_model()
        if not recommended:
            ram = get_system_ram_gb()
            print(f"No local model available for {ram}GB RAM.")
            print("Set a model explicitly: escriba download-model --model mlx-community/gemma-4-e4b-it-4bit")
            raise typer.Exit(code=1)
        model_id = recommended

    ram = get_system_ram_gb()
    print(f"System RAM: {ram}GB")
    print(f"Downloading model: {model_id}")
    print("This may take a while on first download...\n")

    try:
        from escriba.app.model_download import ModelDownloadService, ModelDownloadError

        ModelDownloadService().download_blocking(model_id)
        print(f"\nModel ready: {model_id}")
    except ImportError:
        print("Error: mlx-lm is not installed. Run: uv sync")
        raise typer.Exit(code=1)
    except ModelDownloadError as e:
        print(f"Error downloading model: {e.message}")
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# Agent-first commands (scriptable; --json for agents without MCP)
# ---------------------------------------------------------------------------


def _open_db() -> Database:
    """Open the session DB without ending another process's live recording."""
    return Database(close_stale=False)


def _print_json(payload: object) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))


def _run_agent_query(ctx: typer.Context, query: Callable[[Database, AppConfig], T]) -> T:
    """Run ``query`` against the DB; agent errors become exit code 1 on stderr."""
    try:
        return query(_open_db(), _get_cfg(ctx))
    except (EscribaAgentError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


def _short_id(session_id: str | None) -> str:
    return (session_id or "")[:8]


@app.command("mcp")
def cmd_mcp() -> None:
    """Run the Escriba MCP server over stdio (for Claude Code, Codex, Cursor...)."""
    from escriba.mcp.server import run_mcp_stdio

    run_mcp_stdio()


@app.command("sessions")
def cmd_sessions(
    ctx: typer.Context,
    limit: int = typer.Option(20, "--limit", help="Max sessions (1-100)."),
    since: str | None = typer.Option(None, "--since", help="ISO-8601 date/datetime."),
    query: str | None = typer.Option(None, "--query", help="Filter by title words."),
    as_json: bool = typer.Option(False, "--json", help="Print JSON."),
) -> None:
    """List recent sessions, newest first."""
    sessions = _run_agent_query(
        ctx,
        lambda db, cfg: session_views.list_session_summaries(
            db, cfg, limit=limit, since=since, query=query
        ),
    )
    if as_json:
        _print_json(sessions)
        return
    for item in sessions:
        duration = format_turn_timestamp(item["duration_seconds"])
        print(f"{_short_id(item['id'])}  {item['started_at'] or '-':<32}  {duration:>8}  {item['title']}")


@app.command("show")
def cmd_show(
    ctx: typer.Context,
    session_id: str = typer.Argument(..., help="Session id or 'latest'."),
    raw: bool = typer.Option(False, "--raw", help="Ungrouped segments with timestamps."),
    as_json: bool = typer.Option(False, "--json", help="Print JSON."),
) -> None:
    """Print a session as canonical Markdown (or raw segments / JSON)."""
    if as_json:
        _print_json(
            _run_agent_query(
                ctx,
                lambda db, cfg: session_views.session_detail(
                    db, cfg, session_id, grouped_turns=not raw
                ),
            )
        )
        return
    if raw:
        detail = _run_agent_query(
            ctx,
            lambda db, cfg: session_views.session_detail(db, cfg, session_id, grouped_turns=False),
        )
        for seg in detail["transcript"]:
            speaker = f"{seg['speaker']}: " if seg["speaker"] else ""
            print(f"[{seg['timestamp']}] {speaker}{seg['text']}")
        return
    print(
        _run_agent_query(ctx, lambda db, _cfg: session_views.render_session_markdown(db, session_id)),
        end="",
    )


@app.command("search")
def cmd_search(
    ctx: typer.Context,
    query: str = typer.Argument(..., help="Words to search (accent-insensitive)."),
    limit: int = typer.Option(20, "--limit", help="Max hits (1-50)."),
    as_json: bool = typer.Option(False, "--json", help="Print JSON."),
) -> None:
    """Full-text search across transcripts and session titles."""
    hits = _run_agent_query(
        ctx, lambda db, cfg: session_views.search_hits(db, cfg, query, limit=limit)
    )
    if as_json:
        _print_json(hits)
        return
    for hit in hits:
        stamp = format_turn_timestamp(hit["start_time"]) if hit["start_time"] is not None else "--:--"
        speaker = f"{hit['speaker']}: " if hit["speaker"] else ""
        print(f"{_short_id(hit['session_id'])}  {hit['session_title']}  [{stamp}] {speaker}{hit['snippet']}")


@app.command("transcribe")
def cmd_transcribe(
    ctx: typer.Context,
    audio_path: Path = typer.Argument(..., help="Audio/video file to transcribe."),
    title: str | None = typer.Option(None, "--title", help="Session title."),
    language: str | None = typer.Option(None, "--language", help="Language code (es, en...)."),
    as_json: bool = typer.Option(False, "--json", help="Print JSON."),
) -> None:
    """Transcribe a file on-device and save it as a session (+ Markdown + hooks)."""
    from escriba.app.ingestion import ingest_audio_file

    result = _run_agent_query(
        ctx,
        lambda db, cfg: ingest_audio_file(
            audio_path, db=db, config=cfg, source="cli_file", title=title, language=language
        ),
    )
    if as_json:
        _print_json(result)
        return
    print(f"Session {result['session_id']}: {result['title']} ({result['segment_count']} segments)")
    if result["markdown_path"]:
        print(result["markdown_path"])


@app.command("export")
def cmd_export(
    ctx: typer.Context,
    session_id: str | None = typer.Argument(None, help="Session id or 'latest'."),
    export_all: bool = typer.Option(False, "--all", help="Export every session."),
    output_dir: Path | None = typer.Option(
        None, "--output-dir", help="Target dir (default: [output].markdown_dir)."
    ),
) -> None:
    """(Re)build canonical Markdown files from the database."""
    if export_all == (session_id is not None):
        typer.echo("Error: pass a session id or --all (not both).", err=True)
        raise typer.Exit(code=2)

    def export(db: Database, cfg: AppConfig) -> list[Path]:
        target = (output_dir or Path(cfg.output.markdown_dir)).expanduser()
        ids = (
            [s["id"] for s in db.list_sessions(limit=-1)]
            if export_all
            else [session_views.resolve_session(db, session_id or "")["id"]]
        )
        written = (export_session_markdown(db, cfg, sid, output_dir=target) for sid in ids)
        return [path for path in written if path]

    for path in _run_agent_query(ctx, export):
        print(path)


from escriba.cli_onboarding import CONFIG_TOLERANT_COMMANDS, register_onboarding_commands  # noqa: E402

register_onboarding_commands(app)


def main() -> None:
    app()


if __name__ == "__main__":
    main()

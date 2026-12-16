"""Typer commands for team onboarding: ``escriba doctor`` and ``escriba setup``.

Kept out of ``cli.py`` so it registers with a single call and stays isolated
from unrelated CLI changes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import typer

from escriba.app.doctor import (
    CheckResult,
    DoctorReport,
    format_report,
    report_to_json,
    run_doctor,
)
from escriba.app.setup_wizard import DOWNLOAD_FAILED, run_setup

EXIT_OK = 0
EXIT_FAILED = 1
DOCTOR_COMMAND = "doctor"
SETUP_COMMAND = "setup"
# The root callback skips its eager AppConfig.load() for these, so a broken
# escriba.toml becomes a clean diagnostic instead of a traceback.
CONFIG_TOLERANT_COMMANDS = frozenset({DOCTOR_COMMAND, SETUP_COMMAND})
SNIPPET_TITLES = {
    "claude_code": "Claude Code",
    "codex": "Codex CLI (~/.codex/config.toml)",
    "hermes": "Hermes Agent (config.yaml)",
}


def _context_config(ctx: typer.Context) -> Any:
    obj = ctx.obj or {}
    return obj.get("config")


def _context_config_path(ctx: typer.Context) -> Path | None:
    obj = ctx.obj or {}
    loaded = obj.get("config")
    return loaded.config_path if loaded is not None else obj.get("config_path")


def doctor_command(
    ctx: typer.Context,
    as_json: bool = typer.Option(False, "--json", help="Print the report as JSON."),
) -> None:
    """Diagnose this Escriba install (exit code 1 if any check fails)."""
    report = run_doctor(_context_config(ctx), config_path=_context_config_path(ctx))
    typer.echo(report_to_json(report) if as_json else format_report(report))
    raise typer.Exit(code=EXIT_OK if report.ok else EXIT_FAILED)


def _print_setup_summary(result: dict[str, Any]) -> None:
    created = "Created" if result["config_created"] else "Using"
    typer.echo(f"{created} config: {result['config_path']}")
    if result["added_keys"]:
        typer.echo("Added defaults: " + ", ".join(result["added_keys"]))
    model = result["model_download"]
    if model["status"] != "skipped":
        typer.echo(f"Model download: {model['status']} {model.get('repo_id') or ''}".rstrip())
        if model.get("error"):
            typer.echo(f"  {model['error']}")
    typer.echo("\nDoctor:")
    checks = [CheckResult(**check) for check in result["doctor"]["checks"]]
    typer.echo(format_report(DoctorReport(checks=checks)))
    typer.echo("\nConnect your agent to Escriba over MCP:")
    for key, title in SNIPPET_TITLES.items():
        typer.echo(f"\n# {title}\n{result['mcp_snippets'][key].rstrip()}")


def setup_command(
    ctx: typer.Context,
    non_interactive: bool = typer.Option(
        False, "--non-interactive", help="Never prompt; apply recommended defaults."
    ),
    download_model: bool = typer.Option(
        False, "--download-model", help="Pre-download the transcription model."
    ),
    config: Path | None = typer.Option(
        None, "--config", dir_okay=False, help="escriba.toml to create or update."
    ),
    as_json: bool = typer.Option(False, "--json", help="Print the result as JSON."),
) -> None:
    """Create escriba.toml with agent-first defaults, then run doctor."""
    config_path = config or _context_config_path(ctx)
    try:
        result = run_setup(
            non_interactive=non_interactive or as_json,
            config_path=config_path,
            download_model=download_model,
        )
    except ValueError as exc:
        typer.echo(f"Setup failed: {exc}", err=True)
        raise typer.Exit(code=EXIT_FAILED) from exc
    if as_json:
        typer.echo(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        _print_setup_summary(result)
    failed = result["model_download"]["status"] == DOWNLOAD_FAILED
    raise typer.Exit(code=EXIT_FAILED if failed else EXIT_OK)


def register_onboarding_commands(app: typer.Typer) -> None:
    app.command(DOCTOR_COMMAND)(doctor_command)
    app.command(SETUP_COMMAND)(setup_command)

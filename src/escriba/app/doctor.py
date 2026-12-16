"""``escriba doctor`` — fast, side-effect-free installation diagnostics.

Every check is a plain function returning a :class:`CheckResult`; probes that
touch the OS are injectable so tests never depend on the host machine. No
check may prompt the user, download anything, or mutate state.
"""

from __future__ import annotations

import json
import os
import platform
import socket
import sqlite3
from collections.abc import Callable
from functools import partial
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from escriba.app.markdown_paths import resolve_markdown_dir

Status = Literal["ok", "warn", "fail"]
CheckFn = Callable[[], "CheckResult"]

STATUS_OK: Status = "ok"
STATUS_WARN: Status = "warn"
STATUS_FAIL: Status = "fail"
STATUS_SYMBOLS: dict[str, str] = {"ok": "✓", "warn": "!", "fail": "✗"}

APPLE_SILICON_ARCH = "arm64"
MIN_MACOS_FOR_AUDIO_TAPS = (14, 2)
SERVER_HOST = "127.0.0.1"
SERVER_PROBE_TIMEOUT_S = 0.5
SWIFT_BUILD_HINT = "cd swift-audio-capture && swift build -c release"
SCREEN_AUDIO_PANE = (
    "System Settings › Privacy & Security › Screen & System Audio Recording"
)
MICROPHONE_PANE = "System Settings › Privacy & Security › Microphone"


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: Status
    detail: str
    fix_hint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DoctorReport:
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(check.status != STATUS_FAIL for check in self.checks)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "checks": [check.to_dict() for check in self.checks]}


# --- platform ---------------------------------------------------------------


def _parse_version(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split(".") if part.isdigit())


def check_platform(
    *,
    system: Callable[[], str] = platform.system,
    machine: Callable[[], str] = platform.machine,
    mac_version: Callable[[], str] = lambda: platform.mac_ver()[0],
) -> CheckResult:
    name = "platform"
    if system() != "Darwin":
        return CheckResult(
            name, STATUS_FAIL, f"{system()} is not supported", "Escriba requires macOS."
        )
    arch = machine()
    version = mac_version() or "unknown"
    detail = f"macOS {version} ({arch})"
    if arch != APPLE_SILICON_ARCH:
        return CheckResult(
            name,
            STATUS_WARN,
            f"{detail}: MLX backends need Apple Silicon",
            'Set streaming.backend = "faster-whisper" in escriba.toml.',
        )
    if _parse_version(version) < MIN_MACOS_FOR_AUDIO_TAPS:
        return CheckResult(
            name,
            STATUS_WARN,
            f"{detail}: system audio capture needs macOS 14.2+",
            "Update macOS, or record with audio_source = \"mic\".",
        )
    return CheckResult(name, STATUS_OK, detail)


# --- swift audio capture ----------------------------------------------------


def _locate_swift_cli() -> Path | None:
    from escriba.audio.screen_capture import _find_swift_cli

    return _find_swift_cli()


def check_swift_audio_capture(
    *, locate: Callable[[], Path | None] = _locate_swift_cli
) -> CheckResult:
    name = "swift_audio_capture"
    binary = locate()
    if binary is None:
        return CheckResult(
            name, STATUS_FAIL, "audio-capture binary not found", SWIFT_BUILD_HINT
        )
    if not os.access(binary, os.X_OK):
        return CheckResult(
            name, STATUS_FAIL, f"{binary} is not executable", f"chmod +x {binary}"
        )
    return CheckResult(name, STATUS_OK, str(binary))


# --- permissions ------------------------------------------------------------


def _preflight_screen_capture() -> bool | None:
    """Non-prompting TCC preflight; None when the API is unavailable."""
    try:
        from Quartz import CGPreflightScreenCaptureAccess
    except ImportError:
        return None
    return bool(CGPreflightScreenCaptureAccess())


def check_permissions(
    *, preflight_screen_capture: Callable[[], bool | None] = _preflight_screen_capture
) -> CheckResult:
    """Report capture permissions without ever triggering a consent dialog.

    TCC grants belong to the responsible app (Terminal when run from a shell,
    Escriba.app from the menu bar), so this is indicative for this process.
    Microphone access cannot be read without prompting; it is confirmed on
    the first recording.
    """
    name = "permissions"
    granted = preflight_screen_capture()
    if granted is None:
        return CheckResult(
            name,
            STATUS_WARN,
            "Cannot verify capture permissions on this Python build",
            f"Check {SCREEN_AUDIO_PANE} and {MICROPHONE_PANE}.",
        )
    if not granted:
        return CheckResult(
            name,
            STATUS_WARN,
            "Screen & System Audio Recording not granted to this process",
            f"Enable it in {SCREEN_AUDIO_PANE}, then restart the app.",
        )
    return CheckResult(
        name,
        STATUS_OK,
        "Screen & System Audio Recording granted; microphone is confirmed on first recording",
        f"If the mic stays silent, check {MICROPHONE_PANE}.",
    )


# --- ASR model --------------------------------------------------------------


def asr_repo_id(backend: str, model_size: str) -> str | None:
    """HF repo holding the weights for an MLX backend; None if not HF-cached."""
    if backend == "mlx-audio":
        from escriba.transcribe.mlx_audio_models import resolve_mlx_audio_repo

        return resolve_mlx_audio_repo(model_size)
    if backend == "mlx-whisper":
        from escriba.transcribe.streaming_mlx import MLX_MODEL_REPOS

        return MLX_MODEL_REPOS.get(model_size, f"mlx-community/whisper-{model_size}")
    return None


def _is_repo_cached(repo_id: str) -> bool:
    from escriba.summarize.llm_summary import is_model_cached

    return is_model_cached(repo_id)


def check_asr_model(
    config: Any, *, is_cached: Callable[[str], bool] = _is_repo_cached
) -> CheckResult:
    name = "asr_model"
    backend = config.streaming.backend
    model_size = config.streaming.model_size
    label = f"{backend} / {model_size}"
    repo_id = asr_repo_id(backend, model_size)
    if repo_id is None:
        return CheckResult(
            name, STATUS_OK, f"{label} (downloaded by the backend on first use)"
        )
    if is_cached(repo_id):
        return CheckResult(name, STATUS_OK, f"{label} cached ({repo_id})")
    return CheckResult(
        name,
        STATUS_WARN,
        f"{label} not downloaded yet; first recording will download {repo_id}",
        "escriba setup --download-model",
    )


# --- database ---------------------------------------------------------------


def _default_db_path() -> Path:
    from escriba.app.database import _DB_FILENAME, _DEFAULT_DB_DIR

    return _DEFAULT_DB_DIR / _DB_FILENAME


def _sqlite_supports_fts5() -> bool:
    try:
        with sqlite3.connect(":memory:") as conn:
            conn.execute("CREATE VIRTUAL TABLE probe USING fts5(body)")
    except sqlite3.OperationalError:
        return False
    return True


def check_database(db_path: Path | None = None) -> CheckResult:
    name = "database"
    path = db_path or _default_db_path()
    if not _sqlite_supports_fts5():
        return CheckResult(
            name,
            STATUS_FAIL,
            f"SQLite {sqlite3.sqlite_version} lacks FTS5",
            "Use the uv-managed Python (uv sync) which ships FTS5.",
        )
    if not path.exists():
        return CheckResult(
            name, STATUS_OK, f"No database yet at {path}; created on first launch"
        )
    try:
        conn = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
        try:
            sessions = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
            has_fts = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE name = 'segments_fts'"
            ).fetchone()
        finally:
            conn.close()
    except sqlite3.Error as exc:
        return CheckResult(
            name,
            STATUS_FAIL,
            f"Cannot read {path}: {exc}",
            "Quit Escriba and restore the database from a backup.",
        )
    if not has_fts:
        return CheckResult(
            name,
            STATUS_WARN,
            f"{sessions} sessions; full-text index pending migration",
            "Launch `escriba app` once to migrate.",
        )
    return CheckResult(name, STATUS_OK, f"{sessions} sessions; full-text index ready")


# --- markdown output --------------------------------------------------------


def _nearest_existing_parent(path: Path) -> Path:
    for candidate in (path, *path.parents):
        if candidate.exists():
            return candidate
    return Path(path.anchor)


def check_markdown_output(config: Any) -> CheckResult:
    name = "markdown_output"
    folder = resolve_markdown_dir(config)
    if folder.exists() and not folder.is_dir():
        return CheckResult(
            name, STATUS_FAIL, f"{folder} exists but is not a directory", None
        )
    target = folder if folder.exists() else _nearest_existing_parent(folder)
    if not os.access(target, os.W_OK):
        return CheckResult(
            name,
            STATUS_FAIL,
            f"{target} is not writable",
            "Set output_dir under [knowledge_store.local-markdown] to a writable folder.",
        )
    if folder.exists():
        return CheckResult(name, STATUS_OK, f"{folder} (writable)")
    return CheckResult(name, STATUS_OK, f"{folder} (created on first export)")


# --- daemon / server --------------------------------------------------------


def check_daemon_server(
    port: int | None = None, *, timeout: float = SERVER_PROBE_TIMEOUT_S
) -> CheckResult:
    name = "daemon_server"
    if port is None:
        from escriba.app.server import PORT

        port = PORT
    try:
        with socket.create_connection((SERVER_HOST, port), timeout=timeout):
            pass
    except OSError:
        return CheckResult(
            name,
            STATUS_WARN,
            f"Escriba is not running on {SERVER_HOST}:{port}",
            "Start it with `escriba app`.",
        )
    return CheckResult(name, STATUS_OK, f"Running on {SERVER_HOST}:{port}")


# --- orchestration ----------------------------------------------------------


def checks_without_config() -> list[CheckFn]:
    """Checks that still run when escriba.toml cannot be loaded."""
    return [
        check_platform,
        check_swift_audio_capture,
        check_permissions,
        check_database,
        check_daemon_server,
    ]


def default_checks(config: Any) -> list[CheckFn]:
    return [
        check_platform,
        check_swift_audio_capture,
        check_permissions,
        partial(check_asr_model, config),
        check_database,
        partial(check_markdown_output, config),
        check_daemon_server,
    ]


def load_config_check(config_path: Path | None = None) -> tuple[Any | None, CheckResult]:
    """Load escriba.toml, turning parse/validation errors into a ``fail`` result.

    The file is parsed here first because ``AppConfig.load()`` logs a TOML
    syntax error and silently falls back to defaults, which would hide it.
    """
    from escriba.config import AppConfig, _load_toml, resolve_config_path

    path = resolve_config_path(config_path)
    try:
        if path is not None and path.is_file():
            _load_toml(path)
        config = AppConfig.load(path)
    except ValueError as exc:
        cause = f": {exc.__cause__}" if exc.__cause__ else ""
        return None, CheckResult(
            "config",
            STATUS_FAIL,
            f"Cannot load config: {exc}{cause}",
            "Fix escriba.toml, or point ESCRIBA_CONFIG / --config at a valid file.",
        )
    source = str(config.config_path) if config.config_path else "built-in defaults"
    return config, CheckResult("config", STATUS_OK, source)


def _run_check(check: CheckFn) -> CheckResult:
    try:
        return check()
    except Exception as exc:
        func = getattr(check, "func", check)
        name = getattr(func, "__name__", "check").removeprefix("check_")
        return CheckResult(name, STATUS_FAIL, f"Check crashed: {exc!r}")


def run_doctor(
    config: Any | None = None,
    checks: list[CheckFn] | None = None,
    *,
    config_path: Path | None = None,
) -> DoctorReport:
    """Run every check; a crashing check becomes a ``fail`` result, never a crash.

    Without ``config``, loads it from ``config_path`` (or the default lookup);
    a broken config is reported as a ``config`` failure and only the checks
    that do not depend on it run.
    """
    if checks is not None:
        return DoctorReport(checks=[_run_check(check) for check in checks])
    results: list[CheckResult] = []
    if config is None:
        config, config_result = load_config_check(config_path)
        results.append(config_result)
    checks = default_checks(config) if config is not None else checks_without_config()
    results.extend(_run_check(check) for check in checks)
    return DoctorReport(checks=results)


def format_report(report: DoctorReport) -> str:
    width = max((len(check.name) for check in report.checks), default=0)
    lines = []
    for check in report.checks:
        symbol = STATUS_SYMBOLS[check.status]
        lines.append(f"{symbol} {check.name.ljust(width)}  {check.detail}")
        if check.fix_hint and check.status != STATUS_OK:
            lines.append(f"  {' ' * width}  → {check.fix_hint}")
    counts = {status: 0 for status in STATUS_SYMBOLS}
    for check in report.checks:
        counts[check.status] += 1
    verdict = "Ready" if report.ok else "Not ready"
    lines.append("")
    lines.append(
        f"{verdict}: {counts['ok']} ok, {counts['warn']} warning(s), {counts['fail']} failure(s)"
    )
    return "\n".join(lines)


def report_to_json(report: DoctorReport) -> str:
    return json.dumps(report.to_dict(), indent=2, ensure_ascii=False)

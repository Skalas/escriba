"""``escriba doctor`` / ``escriba setup``: checks, report, CLI exit codes, snippets."""

from __future__ import annotations

import json
import os
import shlex
import socket
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from typer.testing import CliRunner

import escriba.app.setup_wizard as setup_wizard
import escriba.cli_onboarding as cli_onboarding
from escriba.app import doctor
from escriba.app.doctor import CheckResult, DoctorReport, run_doctor
from escriba.app.setup_wizard import generate_mcp_snippets, run_setup
from escriba.cli import app
from escriba.config import AppConfig, KnowledgeStoreMdConfig, _load_toml

COHERE_NANO_REPO = "mlx-community/cohere-transcribe-2.0-nano-8bit"


def _ok(name: str = "a") -> CheckResult:
    return CheckResult(name, "ok", "fine")


def _report(*statuses: str) -> DoctorReport:
    return DoctorReport(
        checks=[CheckResult(f"c{i}", s, "detail", "hint") for i, s in enumerate(statuses)]  # type: ignore[arg-type]
    )


def _never_ask(question: str) -> bool:
    raise AssertionError(f"non-interactive setup prompted: {question}")


# --- report / orchestration -------------------------------------------------


def test_run_doctor_healthy_and_warn_only_is_ok() -> None:
    report = run_doctor(checks=[_ok, lambda: CheckResult("b", "warn", "meh")])
    assert report.ok
    assert [c["status"] for c in report.to_dict()["checks"]] == ["ok", "warn"]


def test_run_doctor_any_fail_is_not_ok() -> None:
    report = run_doctor(checks=[_ok, lambda: CheckResult("b", "fail", "broken")])
    assert not report.ok
    assert report.to_dict()["ok"] is False


def test_run_doctor_turns_crashing_check_into_named_failure() -> None:
    def check_exploding() -> CheckResult:
        raise RuntimeError("boom")

    report = run_doctor(checks=[check_exploding])
    assert report.checks[0].name == "exploding"
    assert report.checks[0].status == "fail"
    assert "boom" in report.checks[0].detail


def test_run_doctor_reports_broken_config_and_runs_independent_checks(
    tmp_path, monkeypatch
) -> None:
    broken = tmp_path / "escriba.toml"
    broken.write_text('[streaming]\nbackend = "bogus"\n')
    monkeypatch.setattr(doctor, "checks_without_config", lambda: [_ok])

    report = run_doctor(config_path=broken)

    assert [c.name for c in report.checks] == ["config", "a"]
    assert report.checks[0].status == "fail"
    assert "streaming.backend" in report.checks[0].detail
    assert not report.ok


def test_run_doctor_reports_loaded_config_source(tmp_path, monkeypatch) -> None:
    good = tmp_path / "escriba.toml"
    good.write_text("[audio]\nmic_boost = 2.0\n")
    monkeypatch.setattr(doctor, "default_checks", lambda _cfg: [])

    report = run_doctor(config_path=good)

    assert report.checks == [CheckResult("config", "ok", str(good))]


def test_default_checks_cover_every_area() -> None:
    names = {
        getattr(getattr(c, "func", c), "__name__", "") for c in doctor.default_checks(AppConfig())
    }
    assert names == {
        "check_platform",
        "check_swift_audio_capture",
        "check_permissions",
        "check_asr_model",
        "check_database",
        "check_markdown_output",
        "check_daemon_server",
    }


def test_format_report_shows_hints_for_problems_only() -> None:
    text = doctor.format_report(_report("ok", "fail"))
    assert text.count("→ hint") == 1
    assert "Not ready: 1 ok, 0 warning(s), 1 failure(s)" in text


# --- individual checks ------------------------------------------------------


@pytest.mark.parametrize(
    ("system", "arch", "version", "status"),
    [
        ("Darwin", "arm64", "15.2", "ok"),
        ("Darwin", "arm64", "14.1", "warn"),
        ("Darwin", "x86_64", "15.2", "warn"),
        ("Linux", "x86_64", "", "fail"),
    ],
)
def test_check_platform(system: str, arch: str, version: str, status: str) -> None:
    result = doctor.check_platform(
        system=lambda: system, machine=lambda: arch, mac_version=lambda: version
    )
    assert result.status == status


def test_check_swift_audio_capture(tmp_path: Path) -> None:
    binary = tmp_path / "audio-capture"
    binary.write_text("#!/bin/sh\n")
    assert doctor.check_swift_audio_capture(locate=lambda: None).status == "fail"
    assert doctor.check_swift_audio_capture(locate=lambda: binary).status == "fail"
    binary.chmod(0o755)
    assert doctor.check_swift_audio_capture(locate=lambda: binary).status == "ok"


@pytest.mark.parametrize(("granted", "status"), [(True, "ok"), (False, "warn"), (None, "warn")])
def test_check_permissions_never_fails(granted: bool | None, status: str) -> None:
    result = doctor.check_permissions(preflight_screen_capture=lambda: granted)
    assert result.status == status
    assert result.fix_hint and "System Settings" in result.fix_hint


def test_check_asr_model_uses_configured_repo() -> None:
    cfg = SimpleNamespace(streaming=SimpleNamespace(backend="mlx-audio", model_size="cohere-nano"))
    seen: list[str] = []

    cached = doctor.check_asr_model(cfg, is_cached=lambda repo: seen.append(repo) or True)
    missing = doctor.check_asr_model(cfg, is_cached=lambda _repo: False)

    assert seen == [COHERE_NANO_REPO]
    assert cached.status == "ok"
    assert missing.status == "warn"
    assert missing.fix_hint == "escriba setup --download-model"


def test_check_database(tmp_path: Path) -> None:
    db_path = tmp_path / "transcriber.db"
    assert doctor.check_database(db_path).status == "ok"  # not created yet

    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE sessions (id TEXT)")
        conn.execute("INSERT INTO sessions VALUES ('s1')")
    pending = doctor.check_database(db_path)
    assert pending.status == "warn"
    assert "1 sessions" in pending.detail

    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE VIRTUAL TABLE segments_fts USING fts5(text)")
    assert doctor.check_database(db_path).status == "ok"

    db_path.write_bytes(b"not a database")
    assert doctor.check_database(db_path).status == "fail"


def test_check_markdown_output(tmp_path: Path) -> None:
    def cfg(path: Path) -> SimpleNamespace:
        return SimpleNamespace(
            knowledge_store=SimpleNamespace(local_markdown=SimpleNamespace(output_dir=str(path)))
        )

    assert doctor.check_markdown_output(cfg(tmp_path)).status == "ok"
    assert doctor.check_markdown_output(cfg(tmp_path / "new" / "dir")).status == "ok"
    not_dir = tmp_path / "file"
    not_dir.write_text("x")
    assert doctor.check_markdown_output(cfg(not_dir)).status == "fail"
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        if not os.access(locked, os.W_OK):
            assert doctor.check_markdown_output(cfg(locked / "notes")).status == "fail"
    finally:
        locked.chmod(0o700)


def test_check_daemon_server_running_and_stopped() -> None:
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]
        assert doctor.check_daemon_server(port).status == "ok"
    stopped = doctor.check_daemon_server(port)
    assert stopped.status == "warn"
    assert stopped.fix_hint and "escriba app" in stopped.fix_hint


# --- doctor CLI ---------------------------------------------------------------


@pytest.mark.parametrize(("statuses", "exit_code"), [(("ok", "warn"), 0), (("ok", "fail"), 1)])
def test_doctor_cli_exit_code_and_json(monkeypatch, statuses, exit_code) -> None:
    monkeypatch.setattr(
        cli_onboarding, "run_doctor", lambda _cfg, **_kw: _report(*statuses)
    )

    result = CliRunner().invoke(app, ["doctor", "--json"])

    assert result.exit_code == exit_code
    payload = json.loads(result.stdout)
    assert payload["ok"] is (exit_code == 0)
    assert [c["status"] for c in payload["checks"]] == list(statuses)


def test_doctor_cli_text_output(monkeypatch) -> None:
    monkeypatch.setattr(cli_onboarding, "run_doctor", lambda _cfg, **_kw: _report("ok"))
    result = CliRunner().invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "Ready: 1 ok" in result.stdout


# --- MCP snippets -------------------------------------------------------------


def test_mcp_snippets_default_to_uv_run_in_repo(tmp_path: Path) -> None:
    snippets = generate_mcp_snippets(repo_dir=tmp_path)
    expected_args = ["run", "--directory", str(tmp_path), "escriba", "mcp"]

    claude = shlex.split(snippets["claude_code"])
    assert claude[:5] == ["claude", "mcp", "add", "escriba", "--"]
    assert claude[5:] == ["uv", *expected_args]

    codex = _parse_toml(snippets["codex"])["mcp_servers"]["escriba"]
    assert codex == {"command": "uv", "args": expected_args}

    hermes = yaml.safe_load(snippets["hermes"])["mcp_servers"]["escriba"]
    assert hermes == {"command": "uv", "args": expected_args}


def test_mcp_snippets_with_installed_binary_and_spaces() -> None:
    snippets = generate_mcp_snippets(escriba_bin="/Apps/My Tools/escriba")
    assert shlex.split(snippets["claude_code"])[-2:] == ["/Apps/My Tools/escriba", "mcp"]
    codex = _parse_toml(snippets["codex"])["mcp_servers"]["escriba"]
    assert codex == {"command": "/Apps/My Tools/escriba", "args": ["mcp"]}
    assert yaml.safe_load(snippets["hermes"])["mcp_servers"]["escriba"]["args"] == ["mcp"]


def _parse_toml(text: str) -> dict:
    try:
        import tomllib
    except ModuleNotFoundError:  # py3.10
        import tomli as tomllib
    return tomllib.loads(text)


# --- setup --------------------------------------------------------------------


@pytest.fixture
def healthy_doctor(monkeypatch):
    monkeypatch.setattr(setup_wizard, "run_doctor", lambda _cfg: _report("ok"))


def test_setup_creates_config_with_agent_first_defaults(tmp_path, healthy_doctor) -> None:
    path = tmp_path / "escriba.toml"

    result = run_setup(non_interactive=True, config_path=path, ask=_never_ask)

    data = _load_toml(path)
    assert data["streaming"] == {"backend": "mlx-audio", "model_size": "cohere-nano"}
    assert data["audio"] == {"audio_source": "both"}
    default_dir = KnowledgeStoreMdConfig().output_dir
    assert data["knowledge_store"]["local-markdown"]["output_dir"] == default_dir
    loaded = AppConfig.load(path)
    assert loaded.streaming.backend == "mlx-audio"
    assert loaded.knowledge_store.local_markdown.output_dir == default_dir
    assert result["config_created"] is True
    assert result["ok"] is True
    assert set(result["mcp_snippets"]) == {"claude_code", "codex", "hermes"}
    assert result["model_download"]["status"] == "skipped"


def test_setup_preserves_existing_user_keys(tmp_path, healthy_doctor) -> None:
    path = tmp_path / "escriba.toml"
    path.write_text(
        '[streaming]\nbackend = "mlx-whisper"\n\n'
        "[audio]\nmic_boost = 2.0\n\n"
        '[knowledge_store.local-markdown]\noutput_dir = "~/brain/meetings"\n'
    )

    result = run_setup(non_interactive=True, config_path=path, ask=_never_ask)

    data = _load_toml(path)
    assert data["streaming"] == {"backend": "mlx-whisper"}  # pair never half-filled
    assert data["audio"] == {"mic_boost": 2.0, "audio_source": "both"}
    assert data["knowledge_store"]["local-markdown"]["output_dir"] == "~/brain/meetings"
    loaded = AppConfig.load(path)
    assert loaded.knowledge_store.local_markdown.output_dir == "~/brain/meetings"
    assert loaded.audio.mic_boost == 2.0
    assert result["added_keys"] == ["audio.audio_source"]
    assert result["config_created"] is False


def test_setup_is_idempotent(tmp_path, healthy_doctor) -> None:
    path = tmp_path / "escriba.toml"
    run_setup(non_interactive=True, config_path=path, ask=_never_ask)
    before = path.read_bytes()

    result = run_setup(non_interactive=True, config_path=path, ask=_never_ask)

    assert path.read_bytes() == before
    assert result["added_keys"] == []


def test_setup_interactive_decline_writes_nothing(tmp_path, healthy_doctor) -> None:
    path = tmp_path / "escriba.toml"
    path.write_text("[audio]\nmic_boost = 2.0\n")
    before = path.read_bytes()

    result = run_setup(config_path=path, ask=lambda _q: False)

    assert path.read_bytes() == before
    assert result["added_keys"] == []
    assert result["model_download"]["status"] == "skipped"


def test_setup_downloads_configured_model(tmp_path, healthy_doctor) -> None:
    downloaded: list[str] = []
    result = run_setup(
        non_interactive=True,
        config_path=tmp_path / "escriba.toml",
        download_model=True,
        ask=_never_ask,
        downloader=downloaded.append,
    )
    assert downloaded == [COHERE_NANO_REPO]
    assert result["model_download"] == {"status": "downloaded", "repo_id": COHERE_NANO_REPO}


def test_setup_reports_download_failure(tmp_path, healthy_doctor) -> None:
    def _offline(_repo: str) -> None:
        raise OSError("offline")

    result = run_setup(
        non_interactive=True,
        config_path=tmp_path / "escriba.toml",
        download_model=True,
        ask=_never_ask,
        downloader=_offline,
    )
    assert result["model_download"]["status"] == "failed"
    assert "offline" in result["model_download"]["error"]


def test_setup_cli_non_interactive_json(tmp_path, healthy_doctor) -> None:
    path = tmp_path / "escriba.toml"

    result = CliRunner().invoke(
        app, ["setup", "--non-interactive", "--json", "--config", str(path)]
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["config_path"] == str(path)
    assert "claude mcp add escriba" in payload["mcp_snippets"]["claude_code"]
    assert path.exists()


def test_setup_cli_text_prints_snippets(tmp_path, healthy_doctor) -> None:
    result = CliRunner().invoke(
        app, ["setup", "--non-interactive", "--config", str(tmp_path / "escriba.toml")]
    )
    assert result.exit_code == 0, result.output
    for title in ("Claude Code", "Codex CLI", "Hermes Agent"):
        assert title in result.stdout


def test_setup_cli_rejects_unparseable_config(tmp_path, healthy_doctor) -> None:
    path = tmp_path / "escriba.toml"
    path.write_text("[[[ not toml")

    result = CliRunner().invoke(app, ["setup", "--non-interactive", "--config", str(path)])

    assert result.exit_code == 1
    assert "Setup failed" in result.output


# --- broken default config: no tracebacks ------------------------------------------


BROKEN_CONFIGS = {
    "unparseable": "[[[ not toml",
    "invalid": '[streaming]\nbackend = "bogus"\n',
}


@pytest.fixture(params=sorted(BROKEN_CONFIGS))
def broken_default_config(request, tmp_path, monkeypatch) -> Path:
    path = tmp_path / "escriba.toml"
    path.write_text(BROKEN_CONFIGS[request.param])
    monkeypatch.setenv("ESCRIBA_CONFIG", str(path))
    return path


def _assert_clean_exit_1(result) -> None:
    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit)  # typer.Exit, not a crash
    assert "Traceback" not in result.output


def test_doctor_cli_reports_broken_default_config(broken_default_config, monkeypatch) -> None:
    monkeypatch.setattr(doctor, "checks_without_config", lambda: [_ok])

    result = CliRunner().invoke(app, ["doctor"])

    _assert_clean_exit_1(result)
    assert "\u2717 config" in result.stdout
    assert "Cannot load config" in result.stdout


def test_doctor_cli_json_with_broken_default_config(broken_default_config, monkeypatch) -> None:
    monkeypatch.setattr(doctor, "checks_without_config", lambda: [])

    result = CliRunner().invoke(app, ["doctor", "--json"])

    _assert_clean_exit_1(result)
    payload = json.loads(result.stdout)
    assert payload["ok"] is False
    assert payload["checks"][0]["name"] == "config"


def test_setup_cli_reports_broken_default_config(broken_default_config, healthy_doctor) -> None:
    result = CliRunner().invoke(app, ["setup", "--non-interactive"])

    _assert_clean_exit_1(result)
    assert "Setup failed:" in result.output


def test_other_commands_still_validate_config_eagerly(tmp_path, monkeypatch) -> None:
    path = tmp_path / "escriba.toml"
    path.write_text(BROKEN_CONFIGS["invalid"])
    monkeypatch.setenv("ESCRIBA_CONFIG", str(path))

    result = CliRunner().invoke(app, ["--print-config"])
    assert result.exit_code != 0
    assert isinstance(result.exception, ValueError)

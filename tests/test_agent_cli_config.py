"""Agent CLI commands and [output]/[hooks]/[ingest] config sections."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from escriba import cli
from escriba.app.database import Database
from escriba.config import (
    DEFAULT_MARKDOWN_DIR,
    AppConfig,
    ConfigValidationError,
    HooksConfig,
    KnowledgeStoreConfig,
    KnowledgeStoreMdConfig,
    OutputConfig,
    config_to_dict,
)
from escriba.knowledge import factory
from escriba.knowledge.export_worker import run_knowledge_store_export

# --- config -------------------------------------------------------------------


def _load(tmp_path: Path, body: str) -> AppConfig:
    path = tmp_path / "escriba.toml"
    path.write_text(body, encoding="utf-8")
    return AppConfig.load(path)


def test_agent_first_defaults() -> None:
    cfg = AppConfig()
    assert cfg.output.markdown_dir == DEFAULT_MARKDOWN_DIR
    assert cfg.output.auto_export_markdown is True
    assert cfg.hooks.on_session_complete_script == ""
    assert cfg.ingest.enabled is False and cfg.ingest.archive_processed is True


def test_sections_load_from_toml(tmp_path: Path) -> None:
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    cfg = _load(
        tmp_path,
        f"""
[output]
markdown_dir = "{tmp_path / 'md'}"
auto_export_markdown = false

[hooks]
on_session_complete_script = "notify.sh"

[knowledge_store.custom-script]
scripts_dir = "{scripts}"

[ingest]
watch_dir = "{tmp_path / 'inbox'}"
enabled = true
archive_processed = false
""",
    )
    assert cfg.output.markdown_dir == str(tmp_path / "md")
    assert cfg.output.auto_export_markdown is False
    assert cfg.hooks.on_session_complete_script == "notify.sh"
    assert cfg.ingest.enabled is True and cfg.ingest.archive_processed is False
    dumped = config_to_dict(cfg)
    assert dumped["output"]["auto_export_markdown"] is False
    assert dumped["ingest"]["watch_dir"] == str(tmp_path / "inbox")


def test_legacy_knowledge_store_dir_seeds_markdown_dir(tmp_path: Path) -> None:
    cfg = _load(tmp_path, '[knowledge_store.local-markdown]\noutput_dir = "~/Notes/Meetings"\n')
    assert cfg.output.markdown_dir == "~/Notes/Meetings"
    assert cfg.knowledge_store.local_markdown.output_dir == "~/Notes/Meetings"


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ('[hooks]\non_session_complete_script = "/etc/passwd"\n', "hooks.on_session_complete_script"),
        ('[hooks]\non_session_complete_webhook = "http://example.com/hook"\n', "hooks.on_session_complete_webhook"),
        ("[ingest]\nenabled = true\n", "ingest.watch_dir is required"),
    ],
)
def test_invalid_sections_raise(tmp_path: Path, body: str, message: str) -> None:
    with pytest.raises(ConfigValidationError, match=message):
        _load(tmp_path, body)


# --- CLI ----------------------------------------------------------------------


@pytest.fixture
def cli_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Database]:
    database = Database(tmp_path / "cli.db")
    monkeypatch.setattr(cli, "_open_db", lambda: database)
    monkeypatch.setenv("ESCRIBA_CONFIG", str(tmp_path / "missing.toml"))
    sid = database.create_session(name="Reunión semanal")
    database.add_segments(
        sid,
        [
            {"start": 0.0, "end": 1.0, "text": "Hablamos de la arquitectura", "speaker": "SPEAKER_00"},
            {"start": 2.0, "end": 3.0, "text": "y del presupuesto", "speaker": "SPEAKER_00"},
        ],
    )
    database.stop_session(sid)
    yield database
    database.close()


def _invoke(*args: str) -> tuple[int, str, str]:
    result = CliRunner().invoke(cli.app, list(args))
    return result.exit_code, result.stdout, result.stderr


def test_sessions_json(cli_db: Database) -> None:
    code, out, _ = _invoke("sessions", "--json", "--query", "reunion")
    assert code == 0
    rows = json.loads(out)
    assert [r["title"] for r in rows] == ["Reunión semanal"]


def test_show_latest_markdown_raw_and_json(cli_db: Database) -> None:
    code, out, _ = _invoke("show", "latest")
    assert code == 0
    assert out.startswith("---\nschema_version: 2\n")
    assert "### SPEAKER_00 (00:00)\nHablamos de la arquitectura y del presupuesto" in out

    code, out, _ = _invoke("show", "latest", "--raw")
    assert out.splitlines() == [
        "[00:00] SPEAKER_00: Hablamos de la arquitectura",
        "[00:02] SPEAKER_00: y del presupuesto",
    ]

    code, out, _ = _invoke("show", "latest", "--json")
    assert json.loads(out)["transcript"][0]["text"].startswith("Hablamos")


def test_show_unknown_session_exits_1(cli_db: Database) -> None:
    code, _, err = _invoke("show", "nope")
    assert code == 1
    assert "Session not found: nope" in err


def test_search_json(cli_db: Database) -> None:
    code, out, _ = _invoke("search", "arquitectura", "--json")
    assert code == 0
    assert json.loads(out)[0]["session_title"] == "Reunión semanal"
    code, _, err = _invoke("search", "x", "--limit", "99")
    assert code == 1 and "limit must be between 1 and 50" in err


def test_export_requires_exactly_one_target(cli_db: Database) -> None:
    assert _invoke("export")[0] == 2
    assert _invoke("export", "latest", "--all")[0] == 2


def test_export_all_writes_canonical_files(cli_db: Database, tmp_path: Path) -> None:
    out_dir = tmp_path / "export"
    code, out, _ = _invoke("export", "--all", "--output-dir", str(out_dir))
    assert code == 0
    written = [Path(line) for line in out.splitlines()]
    assert len(written) == 1 and written[0].parent == out_dir
    assert "schema_version: 2" in written[0].read_text(encoding="utf-8")


def test_transcribe_invalid_file_exits_1(cli_db: Database, tmp_path: Path) -> None:
    code, _, err = _invoke("transcribe", str(tmp_path / "missing.m4a"), "--json")
    assert code == 1
    assert "file does not exist" in err


# --- export pipeline: provider "none", disabled Markdown, hook secrets -----------

REAL_GET_KNOWLEDGE_STORE = factory.get_knowledge_store
REAL_GET_MARKDOWN_ADAPTER = factory.get_markdown_adapter


def test_provider_none_is_valid_and_noop() -> None:
    cfg = AppConfig(knowledge_store=KnowledgeStoreConfig(provider="none"))
    cfg.validate()
    store = REAL_GET_KNOWLEDGE_STORE(cfg.knowledge_store)
    assert isinstance(store, factory.NullKnowledgeStore)
    store.export({"id": "x"}, None, None, [])


def test_auto_export_false_writes_no_markdown_anywhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(factory, "get_knowledge_store", REAL_GET_KNOWLEDGE_STORE)
    monkeypatch.setattr(factory, "get_markdown_adapter", REAL_GET_MARKDOWN_ADAPTER)
    db = Database(tmp_path / "x.db")
    try:
        sid = db.create_session(name="Silent")
        db.add_segments(sid, [{"start": 0.0, "end": 1.0, "text": "hola"}])
        db.stop_session(sid)
        cfg = AppConfig(
            output=OutputConfig(markdown_dir=str(tmp_path / "md"), auto_export_markdown=False),
            knowledge_store=KnowledgeStoreConfig(
                provider="local-markdown",
                local_markdown=KnowledgeStoreMdConfig(output_dir=str(tmp_path / "legacy")),
            ),
        )
        assert run_knowledge_store_export(db, sid, cfg) is True
    finally:
        db.close()
    assert list(tmp_path.rglob("*.md")) == []


def test_hook_webhook_sends_no_token_unless_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    from escriba.knowledge import webhook as webhook_mod

    monkeypatch.setenv("ESCRIBA_WEBHOOK_TOKEN", "legacy-secret")
    monkeypatch.setattr(webhook_mod, "validate_webhook_url", lambda url, **_: url)
    captured: list[dict[str, str]] = []

    class FakeResponse:
        status = 200

        def __enter__(self) -> "FakeResponse":
            return self

        def __exit__(self, *exc: object) -> None:
            return None

    def fake_urlopen(request: object, timeout: float) -> FakeResponse:
        captured.append(dict(request.header_items()))  # type: ignore[attr-defined]
        return FakeResponse()

    monkeypatch.setattr(webhook_mod.urllib.request, "urlopen", fake_urlopen)
    cfg = AppConfig(hooks=HooksConfig(on_session_complete_webhook="https://hooks.example.com/x"))
    (adapter,) = factory.get_hook_adapters(cfg)
    adapter.export({"id": "s"}, None, None, [])
    assert "Authorization" not in captured[-1]

    monkeypatch.setenv("ESCRIBA_HOOK_WEBHOOK_TOKEN", "hook-secret")
    cfg = AppConfig(
        hooks=HooksConfig(
            on_session_complete_webhook="https://hooks.example.com/x",
            on_session_complete_webhook_auth_env="ESCRIBA_HOOK_WEBHOOK_TOKEN",
        )
    )
    (adapter,) = factory.get_hook_adapters(cfg)
    adapter.export({"id": "s"}, None, None, [])
    assert captured[-1]["Authorization"] == "Bearer hook-secret"


def test_hook_webhook_auth_env_is_validated(tmp_path: Path) -> None:
    with pytest.raises(ConfigValidationError, match="on_session_complete_webhook_auth_env"):
        _load(tmp_path, '[hooks]\non_session_complete_webhook_auth_env = "GEMINI_API_KEY"\n')

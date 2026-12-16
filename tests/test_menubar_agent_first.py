"""Agent-first menu bar: template icons, non-blocking call notice, live health,
Recent Sessions, Quick Note, and the compact Preferences window."""

from __future__ import annotations

import dataclasses
import struct
import threading
import zlib
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import escriba.app.menubar as menubar
from escriba.app.markdown_paths import find_session_markdown, resolve_markdown_dir
from escriba.app.menubar import (
    NO_SIGNAL_WARNING,
    NO_SIGNAL_WARNING_SECONDS,
    TranscriberMenuBar,
    describe_capture_status,
    format_elapsed,
)
from escriba.config import AppConfig, KnowledgeStoreConfig, KnowledgeStoreMdConfig, OutputConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
MENUBAR_SOURCE = REPO_ROOT / "src" / "escriba" / "app" / "menubar.py"
ICON_NAMES = ("menubar-idle.png", "menubar-rec.png")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


# --- fakes -----------------------------------------------------------------


class FakeDB:
    def __init__(self, sessions: list[dict] | None = None) -> None:
        self._lock = threading.RLock()
        self.sessions = sessions or []
        self.user_notes: dict[str, str] = {}

    def list_sessions(self, limit: int = 100) -> list[dict]:
        return self.sessions[:limit]

    def get_user_notes(self, session_id: str) -> str:
        return self.user_notes.get(session_id, "")

    def save_user_notes(self, session_id: str, notes: str) -> None:
        self.user_notes[session_id] = notes


class FakeSession:
    def __init__(self, config: AppConfig, *, age_s: float, segments: int = 0) -> None:
        self.config = config
        self.is_active = True
        self.start_time = datetime.now() - timedelta(seconds=age_s)
        self.db_session_id = "sess-1"
        self.segments = [{"text": "hi"}] * segments

    def get_segments(self) -> list[dict]:
        return list(self.segments)


@pytest.fixture
def config(tmp_path: Path) -> AppConfig:
    markdown_dir = tmp_path / "notes"
    return AppConfig(
        output=OutputConfig(markdown_dir=str(markdown_dir)),
        knowledge_store=KnowledgeStoreConfig(
            local_markdown=KnowledgeStoreMdConfig(output_dir=str(markdown_dir))
        ),
        config_path=tmp_path / "escriba.toml",
    )


@pytest.fixture
def side_effects(monkeypatch):
    """Capture every OS side effect; fail loudly if anything shells out."""
    calls = SimpleNamespace(opened=[], copied=[], notifications=MagicMock())
    monkeypatch.setattr(menubar, "_open_path", lambda path, *f: calls.opened.append(path))
    monkeypatch.setattr(menubar, "_copy_to_clipboard", calls.copied.append)
    monkeypatch.setattr(menubar.rumps, "notification", calls.notifications)

    def _no_subprocess(*args, **kwargs):
        raise AssertionError(f"unexpected subprocess call: {args!r}")

    monkeypatch.setattr(menubar.subprocess, "run", _no_subprocess)
    monkeypatch.setattr(menubar.subprocess, "Popen", _no_subprocess)
    return calls


def _make_bar(monkeypatch, tmp_path, config, sessions=None) -> TranscriberMenuBar:
    db = FakeDB(sessions)
    monkeypatch.setattr(menubar, "Database", lambda: db)
    monkeypatch.setattr(menubar.rumps.rumps, "application_support", lambda _n: str(tmp_path))
    return TranscriberMenuBar(config)


def _start_fake_recording(bar: TranscriberMenuBar, session: FakeSession) -> None:
    with bar.app_state._lock:
        bar.app_state.session = session


# --- icons -----------------------------------------------------------------


@pytest.mark.parametrize("name", ICON_NAMES)
def test_template_icon_is_valid_36px_black_rgba_png(name: str) -> None:
    data = (REPO_ROOT / "resources" / name).read_bytes()
    assert data.startswith(PNG_SIGNATURE)
    width, height, depth, color_type = struct.unpack(">IIBB", data[16:26])
    assert (width, height, depth, color_type) == (36, 36, 8, 6)

    idat_start = data.index(b"IDAT")
    idat_len = struct.unpack(">I", data[idat_start - 4 : idat_start])[0]
    raw = zlib.decompress(data[idat_start + 4 : idat_start + 4 + idat_len])
    stride = 1 + width * 4
    pixels = b"".join(raw[r * stride + 1 : (r + 1) * stride] for r in range(height))
    alphas = pixels[3::4]
    assert set(pixels[0::4]) | set(pixels[1::4]) | set(pixels[2::4]) == {0}
    assert 0 in alphas and 255 in alphas  # transparent ground, opaque glyph


def test_menubar_source_has_no_wavy_dash_or_osascript() -> None:
    source = MENUBAR_SOURCE.read_text(encoding="utf-8")
    assert "\\u3030" not in source and "〰" not in source
    assert "osascript" not in source


def test_menubar_uses_template_icon_and_empty_idle_title(
    monkeypatch, tmp_path, config, side_effects
) -> None:
    bar = _make_bar(monkeypatch, tmp_path, config)
    assert bar.icon.endswith("menubar-idle.png")
    assert bar.template is True
    assert bar.title == ""


def test_menubar_falls_back_to_text_title_without_icons(
    monkeypatch, tmp_path, config, side_effects
) -> None:
    monkeypatch.setattr(menubar, "_find_resource", lambda _name: None)
    bar = _make_bar(monkeypatch, tmp_path, config)
    assert bar.icon is None
    assert bar.title == "Escriba"


# --- call detection --------------------------------------------------------


def test_call_detection_notifies_and_reveals_menu_item(
    monkeypatch, tmp_path, config, side_effects
) -> None:
    bar = _make_bar(monkeypatch, tmp_path, config)
    assert bar._call_item.hidden

    bar._show_call_dialog("Zoom")

    side_effects.notifications.assert_called_once()
    kwargs = side_effects.notifications.call_args.kwargs
    assert kwargs["subtitle"] == "Call detected (Zoom)"
    assert "Record detected call" in kwargs["message"]
    assert not bar._call_item.hidden


def test_call_notification_failure_is_swallowed(
    monkeypatch, tmp_path, config, side_effects
) -> None:
    bar = _make_bar(monkeypatch, tmp_path, config)
    side_effects.notifications.side_effect = RuntimeError("no Info.plist")

    bar._show_call_dialog(None)

    assert not bar._call_item.hidden


# --- live audio health -----------------------------------------------------


def test_format_elapsed_is_compact() -> None:
    assert format_elapsed(872) == "14:32"
    assert format_elapsed(3723) == "1:02:03"


def test_capture_status_warns_only_after_threshold_with_no_segments() -> None:
    assert describe_capture_status("both", 0, NO_SIGNAL_WARNING_SECONDS - 1) == (
        "Capturing: System + Mic · 0 segments"
    )
    assert describe_capture_status("both", 0, NO_SIGNAL_WARNING_SECONDS + 1) == (
        NO_SIGNAL_WARNING
    )
    assert describe_capture_status("mic", 1, 120) == "Capturing: Mic Only · 1 segment"


def test_ui_tick_shows_warning_then_clears_when_segments_arrive(
    monkeypatch, tmp_path, config, side_effects
) -> None:
    bar = _make_bar(monkeypatch, tmp_path, config)
    session = FakeSession(config, age_s=NO_SIGNAL_WARNING_SECONDS + 5)
    _start_fake_recording(bar, session)

    bar._sync_ui_state(None)

    assert bar._status_item.title == NO_SIGNAL_WARNING
    assert not bar._status_item.hidden
    assert not bar._quick_note_item.hidden
    assert bar.icon.endswith("menubar-rec.png")
    assert bar.title == "00:20"

    session.segments = [{"text": "hello"}] * 5
    bar._sync_ui_state(None)

    assert bar._status_item.title == "Capturing: System + Mic · 5 segments"


def test_ui_tick_restores_idle_layout_when_recording_ends(
    monkeypatch, tmp_path, config, side_effects
) -> None:
    bar = _make_bar(monkeypatch, tmp_path, config)
    session = FakeSession(config, age_s=3)
    _start_fake_recording(bar, session)
    bar._sync_ui_state(None)

    session.is_active = False
    bar._sync_ui_state(None)

    assert bar._status_item.hidden and bar._quick_note_item.hidden
    assert bar.icon.endswith("menubar-idle.png")
    assert bar.title == ""
    assert bar._recording_item.title == "Start Recording"


def test_ui_tick_treats_claimed_stop_as_idle(
    monkeypatch, tmp_path, config, side_effects
) -> None:
    bar = _make_bar(monkeypatch, tmp_path, config)
    _start_fake_recording(bar, FakeSession(config, age_s=3))
    with bar.app_state._lock:
        bar.app_state._stop_in_progress = True

    bar._sync_ui_state(None)

    assert bar._recording_item.title == "Start Recording"
    assert bar._status_item.hidden


# --- recent sessions -------------------------------------------------------


SESSIONS = [
    {"id": "abcdef12-0000", "name": "Weekly sync", "started_at": "2026-12-14T10:30:00"},
    {"id": "99999999-1111", "name": "Design review", "started_at": "2026-12-13T09:00:00"},
]


def test_recent_sessions_populate_from_db(monkeypatch, tmp_path, config, side_effects) -> None:
    bar = _make_bar(monkeypatch, tmp_path, config, sessions=SESSIONS)

    titles = [item.title for item in bar._recent_menu.values() if hasattr(item, "title")]

    assert "Weekly sync · 2026-12-14 10:30" in titles
    assert "Design review · 2026-12-13 09:00" in titles
    assert "Copy Latest Path" in titles


def test_recent_sessions_empty_state(monkeypatch, tmp_path, config, side_effects) -> None:
    bar = _make_bar(monkeypatch, tmp_path, config)
    assert list(bar._recent_menu.keys()) == ["No sessions yet"]


def test_open_session_opens_markdown_or_copies_id(
    monkeypatch, tmp_path, config, side_effects
) -> None:
    bar = _make_bar(monkeypatch, tmp_path, config, sessions=SESSIONS)
    notes_dir = resolve_markdown_dir(config)
    notes_dir.mkdir(parents=True)
    exported = notes_dir / "Weekly sync_abcdef12.md"
    exported.write_text("# Weekly sync")

    bar.open_session("abcdef12-0000")
    bar.open_session("99999999-1111")

    assert side_effects.opened == [exported]
    assert side_effects.copied == ["99999999-1111"]


def test_copy_latest_path_copies_newest_markdown(
    monkeypatch, tmp_path, config, side_effects
) -> None:
    bar = _make_bar(monkeypatch, tmp_path, config, sessions=SESSIONS)
    notes_dir = resolve_markdown_dir(config)
    notes_dir.mkdir(parents=True)
    (notes_dir / "Weekly sync_abcdef12.md").write_text("x")

    bar.copy_latest_path(None)

    assert side_effects.copied == [str(notes_dir / "Weekly sync_abcdef12.md")]


def test_find_session_markdown_matches_id_prefix(tmp_path: Path) -> None:
    (tmp_path / "Other_00000000.md").write_text("x")
    target = tmp_path / "Standup_abcdef12.md"
    target.write_text("x")
    assert find_session_markdown(tmp_path, "abcdef12-rest") == target
    assert find_session_markdown(tmp_path, "ffffffff") is None
    assert find_session_markdown(tmp_path / "missing", "abcdef12") is None


def test_stop_marks_recent_sessions_for_refresh(
    monkeypatch, tmp_path, config, side_effects
) -> None:
    bar = _make_bar(monkeypatch, tmp_path, config, sessions=[])
    bar.db.sessions = SESSIONS
    bar._recent_sessions_dirty = True

    bar._sync_ui_state(None)

    assert "abcdef12-0000" in bar._recent_menu.keys()


# --- quick note ------------------------------------------------------------


def _fake_window(monkeypatch, *, clicked: int, text: str) -> MagicMock:
    window_cls = MagicMock()
    window_cls.return_value.run.return_value = SimpleNamespace(clicked=clicked, text=text)
    monkeypatch.setattr(menubar.rumps, "Window", window_cls)
    return window_cls


def test_quick_note_appends_timestamped_bullet(
    monkeypatch, tmp_path, config, side_effects
) -> None:
    bar = _make_bar(monkeypatch, tmp_path, config)
    bar.db.user_notes["sess-1"] = "- earlier note"
    _start_fake_recording(bar, FakeSession(config, age_s=65))
    window_cls = _fake_window(monkeypatch, clicked=1, text="  Follow up with legal ")

    bar.add_quick_note(None)

    window_cls.assert_called_once()
    assert bar.db.user_notes["sess-1"] == "- earlier note\n- [01:05] Follow up with legal"


def test_quick_note_cancel_or_blank_writes_nothing(
    monkeypatch, tmp_path, config, side_effects
) -> None:
    bar = _make_bar(monkeypatch, tmp_path, config)
    _start_fake_recording(bar, FakeSession(config, age_s=5))

    _fake_window(monkeypatch, clicked=0, text="ignored")
    bar.add_quick_note(None)
    _fake_window(monkeypatch, clicked=1, text="   ")
    bar.add_quick_note(None)

    assert bar.db.user_notes == {}


def test_quick_note_requires_active_recording(
    monkeypatch, tmp_path, config, side_effects
) -> None:
    bar = _make_bar(monkeypatch, tmp_path, config)
    window_cls = _fake_window(monkeypatch, clicked=1, text="note")

    bar.add_quick_note(None)

    window_cls.assert_not_called()


# --- layout / settings -----------------------------------------------------


def test_preferences_menu_item_uses_command_comma(
    monkeypatch, tmp_path, config, side_effects
) -> None:
    bar = _make_bar(monkeypatch, tmp_path, config)
    keys = list(bar.menu.keys())

    assert not any("Dashboard" in key for key in keys)
    assert "Preferences…" in keys
    assert bar.menu["Preferences…"].key == ","
    assert keys.index("Preferences…") < keys.index("Reload Config")
    assert keys[-1] == "Quit"


def test_preferences_launcher_is_compact_and_rebuilds_when_stale(
    monkeypatch, tmp_path, config, side_effects
) -> None:
    app = tmp_path / "Escriba Preferences.app"
    monkeypatch.setattr(menubar, "_PREFERENCES_APP", app)

    menubar._ensure_preferences_app()
    launcher = app / "Contents" / "MacOS" / "open-preferences"
    plist = app / "Contents" / "Info.plist"
    text = launcher.read_text(encoding="utf-8")
    plist_bytes = plist.read_bytes()
    assert "width=680" in text
    assert "height=520" in text
    assert "min_size=(620, 460)" in text
    assert "background_color" not in text

    launcher.write_text(text + "\n# stale\n", encoding="utf-8")
    menubar._ensure_preferences_app()
    assert "# stale" not in launcher.read_text(encoding="utf-8")
    assert plist.read_bytes() == plist_bytes

    plist.write_bytes(plist_bytes + b" ")
    menubar._ensure_preferences_app()
    assert plist.read_bytes() == plist_bytes
    assert "width=680" in launcher.read_text(encoding="utf-8")


def test_reload_defers_menu_mutations_until_sync(
    monkeypatch, tmp_path, config, side_effects
) -> None:
    bar = _make_bar(monkeypatch, tmp_path, config)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    reloaded = dataclasses.replace(
        config,
        auto_record=dataclasses.replace(config.auto_record, poll_interval=7),
    )
    monkeypatch.setattr(
        menubar.AppConfig,
        "load",
        classmethod(lambda cls, config_path=None: reloaded),
    )
    applied: list[str] = []
    bar._sync_audio_source_checkmarks = lambda: applied.append("checks")  # type: ignore[method-assign]
    bar._mic_poll_timer = SimpleNamespace(interval=1)

    bar._do_reload()
    assert bar._config_ui_dirty is True
    assert applied == []
    assert bar._mic_poll_timer.interval == 1

    bar._sync_ui_state(None)
    assert applied == ["checks"]
    assert bar._mic_poll_timer.interval == 7
    assert bar._config_ui_dirty is False


def test_audio_source_switch_persists_and_updates_config(
    monkeypatch, tmp_path, config, side_effects
) -> None:
    config.config_path.write_text('[audio]\nmic_boost = 2.0\n')
    bar = _make_bar(monkeypatch, tmp_path, config)
    assert bar._audio_source_menu["System + Mic"].state == 1

    bar.set_audio_source("mic")

    assert bar.config.audio.audio_source == "mic"
    assert bar.app_state.config.audio.audio_source == "mic"
    assert bar._audio_source_menu["Mic Only"].state == 1
    assert bar._audio_source_menu["System + Mic"].state == 0
    saved = AppConfig.load(config.config_path)
    assert saved.audio.audio_source == "mic"
    assert saved.audio.mic_boost == 2.0


def test_open_recordings_folder_creates_and_opens(
    monkeypatch, tmp_path, config, side_effects
) -> None:
    bar = _make_bar(monkeypatch, tmp_path, config)
    folder = resolve_markdown_dir(config)

    bar.open_recordings_folder(None)

    assert folder.is_dir()
    assert side_effects.opened == [folder]

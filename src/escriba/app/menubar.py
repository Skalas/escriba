"""macOS menu bar app for Escriba."""

from __future__ import annotations

import logging
import os
import plistlib
import signal
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, NamedTuple

import rumps

from escriba.app.database import Database
from escriba.app.markdown_paths import find_session_markdown, resolve_markdown_dir
from escriba.app.server import AppState, PORT, _ThreadingHTTPServer, start_server
from escriba.audio.call_state import CallEvent
from escriba.config import (
    AppConfig,
    ConfigValidationError,
    resolve_config_path,
    update_config_toml,
)
from escriba.summarize.llm_summary import (
    reap_orphaned_inference_workers,
    shutdown_local_inference,
)

logger = logging.getLogger(__name__)

# Persistent location for the Preferences viewer .app. The name is distinct
# from /Applications/Escriba.app so LaunchServices does not mix the two.
_PREFERENCES_APP_DIR = Path.home() / "Library" / "Application Support" / "Escriba"
_PREFERENCES_APP = _PREFERENCES_APP_DIR / "Escriba Preferences.app"

# Upper bound on how long quit waits for an in-flight session stop to finish
# before it stops waiting. Covers stop()'s own internal joins (process-thread
# join + title-thread join + mic close) with headroom, so a normal stop always
# completes before the DB connection is closed.
QUIT_STOP_TIMEOUT_S = 45.0

APP_NAME = "Escriba"
PREFERENCES_BUNDLE_ID = "com.escriba.preferences"
MENUBAR_IDLE_ICON = "menubar-idle.png"
MENUBAR_REC_ICON = "menubar-rec.png"
UI_TICK_SECONDS = 1
# A recording this old with zero transcribed segments almost always means
# capture is broken (Bluetooth profile flip, revoked permission, dead tap).
NO_SIGNAL_WARNING_SECONDS = 15.0
NO_SIGNAL_WARNING = "Warning: no audio signal detected"
RECENT_SESSIONS_LIMIT = 5
RECENT_SESSION_TITLE_MAX = 40
CLIPBOARD_TIMEOUT_S = 5
AUDIO_SOURCE_LABELS: dict[str, str] = {
    "both": "System + Mic",
    "mic": "Mic Only",
    "system": "System Only",
}
CALL_ITEM_TITLE = "Record detected call"


class MicPollAction(Enum):
    """Actions produced by the mic-activation poll decide step."""

    AUTO_STOP = "auto_stop"
    HIDE_WHILE_RECORDING = "hide_while_recording"
    HIDE_CALL_ENDED = "hide_call_ended"
    COOLDOWN = "cooldown"
    NONE = "none"
    AUTO_START = "auto_start"
    PROMPT = "prompt"


class MicPollSnapshot(NamedTuple):
    """Detect output for one mic-activation poll tick."""

    event: CallEvent
    is_recording: bool
    auto_started: bool


def _preferences_python(project_dir: Path) -> str:
    """Prefer the project venv, then the interpreter running the menu bar."""
    venv_python = project_dir / ".venv" / "bin" / "python3"
    if venv_python.exists():
        return str(venv_python)
    return sys.executable


def _preferences_launcher_text(project_dir: Path) -> str:
    """Bash launcher for the compact Preferences window.

    No opaque ``background_color``: WKWebView should follow the page's
    ``color-scheme: light dark``.
    """
    python_bin = _preferences_python(project_dir)
    return (
        "#!/usr/bin/env bash\n"
        f'cd "{project_dir}"\n'
        f'exec "{python_bin}" -c "\n'
        "import sys\n"
        "import webview\n"
        "url = sys.argv[1] if len(sys.argv) > 1 else "
        f"'http://127.0.0.1:{PORT}/preferences'\n"
        "webview.create_window("
        "'Escriba Preferences', url, width=680, height=520, min_size=(620, 460))\n"
        "webview.start()\n"
        '" "$@"\n'
    )


def _preferences_info_plist(*, include_icon: bool) -> dict[str, Any]:
    plist: dict[str, Any] = {
        "CFBundleName": "Escriba Preferences",
        "CFBundleDisplayName": "Escriba Preferences",
        "CFBundleIdentifier": PREFERENCES_BUNDLE_ID,
        "CFBundleVersion": "1.0",
        "CFBundleExecutable": "open-preferences",
        "CFBundlePackageType": "APPL",
        "NSHighResolutionCapable": True,
    }
    if include_icon:
        plist["CFBundleIconFile"] = "Escriba"
    return plist


def _ensure_preferences_app(icon_path: Path | None = None) -> Path:
    """Create or refresh the .app bundle that opens Preferences.

    macOS Cmd+Tab reads the name from Info.plist. Rebuild whenever the
    launcher script or the plist bytes differ from what this process would
    write, so a moved checkout or a size change cannot leave a stale window.
    """
    contents = _PREFERENCES_APP / "Contents"
    macos = contents / "MacOS"
    resources = contents / "Resources"
    project_dir = Path(__file__).resolve().parent.parent.parent.parent
    include_icon = bool(icon_path and icon_path.exists())
    script = _preferences_launcher_text(project_dir)
    plist_bytes = plistlib.dumps(_preferences_info_plist(include_icon=include_icon))
    launcher = macos / "open-preferences"
    plist_path = contents / "Info.plist"
    needs_rebuild = not launcher.exists() or not plist_path.exists()
    if not needs_rebuild:
        needs_rebuild = (
            launcher.read_text() != script or plist_path.read_bytes() != plist_bytes
        )

    if needs_rebuild:
        macos.mkdir(parents=True, exist_ok=True)
        resources.mkdir(parents=True, exist_ok=True)
        if include_icon and icon_path is not None:
            (resources / "Escriba.icns").write_bytes(icon_path.read_bytes())
        plist_path.write_bytes(plist_bytes)
        launcher.write_text(script)
        launcher.chmod(
            launcher.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
        )
        logger.info("Created preferences app at %s", _PREFERENCES_APP)

    return _PREFERENCES_APP


def _find_resource(filename: str) -> Path | None:
    """Locate a file in ``resources/`` (source tree, install dir, or .app bundle)."""
    import sys

    roots = [Path(__file__).resolve().parent.parent.parent.parent]
    env_root = os.environ.get("ESCRIBA_PROJECT_ROOT", "").strip()
    if env_root:
        roots.append(Path(env_root))
    candidates = [root / "resources" / filename for root in roots]
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).parent.parent / "Resources" / filename)
    return next((path for path in candidates if path.exists()), None)


def _find_icon() -> Path | None:
    """Find the Escriba.icns icon file."""
    return _find_resource("Escriba.icns")


def _find_menubar_icon(recording: bool) -> str | None:
    """Path to the monochrome template icon for the given recording state."""
    icon = _find_resource(MENUBAR_REC_ICON if recording else MENUBAR_IDLE_ICON)
    return str(icon) if icon else None


def format_elapsed(seconds: float) -> str:
    """Compact menu bar timer: ``"14:32"``, or ``"1:02:03"`` past an hour."""
    minutes, secs = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def describe_capture_status(
    audio_source: str, segment_count: int, elapsed_seconds: float
) -> str:
    """One-line live capture health shown in the menu while recording."""
    if segment_count == 0 and elapsed_seconds > NO_SIGNAL_WARNING_SECONDS:
        return NO_SIGNAL_WARNING
    label = AUDIO_SOURCE_LABELS.get(audio_source, audio_source)
    noun = "segment" if segment_count == 1 else "segments"
    return f"Capturing: {label} \u00b7 {segment_count} {noun}"


def _recent_session_title(session: dict[str, Any]) -> str:
    name = (session.get("name") or "Untitled session").strip()
    if len(name) > RECENT_SESSION_TITLE_MAX:
        name = name[: RECENT_SESSION_TITLE_MAX - 1] + "\u2026"
    started = str(session.get("started_at") or "")[:16].replace("T", " ")
    return f"{name} \u00b7 {started}" if started else name


def _open_path(path: Path, *flags: str) -> None:
    """Hand ``path`` to LaunchServices (``open``) without blocking the UI."""
    subprocess.Popen(["open", *flags, str(path)])


def _copy_to_clipboard(text: str) -> None:
    subprocess.run(
        ["pbcopy"], input=text, text=True, check=True, timeout=CLIPBOARD_TIMEOUT_S
    )


class RecordingSnapshot(NamedTuple):
    """What the menu needs to render one UI tick of an active recording."""

    is_active: bool
    elapsed_seconds: float = 0.0
    segment_count: int = 0
    audio_source: str = ""
    db_session_id: str | None = None


def _notify(title: str, subtitle: str, message: str):
    """Send a notification; headless runs (no Info.plist / notification center)
    cannot show one, which must never break the caller."""
    try:
        rumps.notification(title=title, subtitle=subtitle, message=message)
    except Exception:
        logger.debug("Notification unavailable, skipping: %s", subtitle, exc_info=True)


class TranscriberMenuBar(rumps.App):
    """Menu bar app that controls transcription sessions."""

    def __init__(self, config: AppConfig):
        self._idle_icon = _find_menubar_icon(recording=False)
        self._rec_icon = _find_menubar_icon(recording=True) or self._idle_icon
        super().__init__(
            APP_NAME,
            title=self._idle_title(),
            icon=self._idle_icon,
            template=True,
            quit_button=None,
        )
        self.config = config
        self.db = Database()
        self.app_state = AppState(config=config, db=self.db)
        self.app_state.reload_config = self._do_reload
        self.server: _ThreadingHTTPServer | None = None

        # Mic activation detection state
        self._prompt_cooldown_until: float = 0
        self._last_detected_app: str | None = None
        # session_id of the recording auto-started by call detection; only that
        # session is auto-stopped on hangup (a hand-started one keeps running).
        self._auto_started_session_id: str | None = None
        self._call_state = self._make_call_state_machine(config)

        self._last_active = False
        self._mic_poll_timer: rumps.Timer | None = None
        self._recent_sessions: list[dict[str, Any]] = []
        # Set from the stop thread; the main-thread UI tick rebuilds the menu
        # because AppKit menus must only be mutated on the main thread.
        self._recent_sessions_dirty = False
        # PUT /api/config reloads from an HTTP worker. The tick applies AppKit
        # menu state on the main thread.
        self._config_ui_dirty = False

        self._build_menu()
        self._refresh_recent_sessions()

    def _build_menu(self) -> None:
        # Initial titles double as rumps menu keys, so they must be unique.
        self._call_item = rumps.MenuItem(
            CALL_ITEM_TITLE, callback=self._record_detected_call
        )
        self._call_item.hidden = True
        self._status_item = rumps.MenuItem("Capturing")
        self._status_item.hidden = True
        self._recording_item = rumps.MenuItem(
            "Start Recording", callback=self.toggle_recording
        )
        self._quick_note_item = rumps.MenuItem(
            "Quick Note\u2026", callback=self.add_quick_note
        )
        self._quick_note_item.hidden = True
        self._recent_menu = rumps.MenuItem("Recent Sessions")
        self._audio_source_menu = rumps.MenuItem("Audio Source")
        for source, label in AUDIO_SOURCE_LABELS.items():
            self._audio_source_menu[label] = rumps.MenuItem(
                label, callback=self._make_audio_source_callback(source)
            )
        self._sync_audio_source_checkmarks()
        self.menu = [
            self._call_item,
            self._status_item,
            self._recording_item,
            self._quick_note_item,
            None,
            self._recent_menu,
            self._audio_source_menu,
            rumps.MenuItem("Open Recordings Folder", callback=self.open_recordings_folder),
            rumps.MenuItem("Edit Config", callback=self.edit_config),
            rumps.MenuItem("Preferences…", callback=self.open_preferences, key=","),
            rumps.MenuItem("Reload Config", callback=self.reload_config),
            rumps.MenuItem("Quit", callback=self.quit_app),
        ]

    def _idle_title(self) -> str:
        return "" if self._idle_icon else APP_NAME

    @staticmethod
    def _make_call_state_machine(config: AppConfig):
        from escriba.audio.call_state import CallStateMachine

        ar = config.auto_record
        return CallStateMachine(
            start_debounce=ar.start_debounce_seconds,
            stop_debounce=ar.stop_debounce_seconds,
        )

    def _do_reload(self):
        from dotenv import load_dotenv

        from escriba.calendar.apple_calendar import clear_upcoming_events_cache

        load_dotenv(override=True)
        new_config = AppConfig.load()
        self.config = new_config
        with self.app_state._lock:
            self.app_state.config = new_config
        self._call_state = self._make_call_state_machine(new_config)
        self._config_ui_dirty = True
        clear_upcoming_events_cache()
        logger.info(
            "Config reloaded: backend=%s, model=%s",
            new_config.streaming.backend,
            new_config.streaming.model_size,
        )
        _notify(
            "Escriba", "Config reloaded", f"model={new_config.streaming.model_size}"
        )
        return new_config

    @rumps.timer(UI_TICK_SECONDS)
    def _sync_ui_state(self, _):
        """Keep icon, elapsed timer, capture health and Recent Sessions in sync."""
        snapshot = self._read_recording_snapshot()
        if snapshot.is_active != self._last_active:
            self._set_recording_ui(snapshot.is_active)
        if snapshot.is_active:
            self._render_live_status(snapshot)
        if self._config_ui_dirty:
            self._sync_audio_source_checkmarks()
            if self._mic_poll_timer is not None:
                self._mic_poll_timer.interval = self.config.auto_record.poll_interval
            self._config_ui_dirty = False
        if self._recent_sessions_dirty:
            self._refresh_recent_sessions()

    def _read_recording_snapshot(self) -> RecordingSnapshot:
        with self.app_state._lock:
            session = self.app_state.session
            # A claimed stop counts as idle so the tick never re-shows a stopping session.
            stopping = self.app_state._stop_in_progress
            if session is None or not session.is_active or stopping:
                return RecordingSnapshot(is_active=False)
        # Segment reads take the transcriber lock; never nest it under app_state's.
        started = session.start_time
        elapsed = (datetime.now() - started).total_seconds() if started else 0.0
        return RecordingSnapshot(
            is_active=True,
            elapsed_seconds=elapsed,
            segment_count=len(session.get_segments()),
            audio_source=session.config.audio.audio_source,
            db_session_id=session.db_session_id,
        )

    def _set_recording_ui(self, active: bool) -> None:
        """Switch icon and menu items between the idle and recording layouts."""
        self._last_active = active
        self._recording_item.title = "Stop Recording" if active else "Start Recording"
        self._status_item.hidden = not active
        self._quick_note_item.hidden = not active
        if active:
            self._status_item.title = describe_capture_status(
                self.config.audio.audio_source, 0, 0.0
            )
            self.icon = self._rec_icon
            self.title = format_elapsed(0)
        else:
            self.icon = self._idle_icon
            self.title = self._idle_title()
            self._recent_sessions_dirty = True

    def _render_live_status(self, snapshot: RecordingSnapshot) -> None:
        self.title = format_elapsed(snapshot.elapsed_seconds)
        self._status_item.title = describe_capture_status(
            snapshot.audio_source, snapshot.segment_count, snapshot.elapsed_seconds
        )

    def _detect_mic_poll_state(self) -> MicPollSnapshot:
        """Sample mic + call-state machine and current recording flags."""
        from escriba.audio.mic_monitor import call_mic_active

        running = call_mic_active()
        event = self._call_state.update(running, time.monotonic())

        with self.app_state._lock:
            session = self.app_state.session
            is_recording = bool(session and session.is_active)
            current_id = session.canonical_session_id if session else None

        auto_started = (
            self._auto_started_session_id is not None
            and current_id == self._auto_started_session_id
        )
        return MicPollSnapshot(event, is_recording, auto_started)

    def _decide_mic_poll_action(self, snap: MicPollSnapshot) -> MicPollAction:
        """Map a mic-poll snapshot to a single action."""
        from escriba.audio.call_state import should_auto_stop

        if should_auto_stop(snap.event, snap.is_recording, snap.auto_started):
            return MicPollAction.AUTO_STOP
        if snap.is_recording:
            return MicPollAction.HIDE_WHILE_RECORDING
        if snap.event == CallEvent.CALL_ENDED:
            return MicPollAction.HIDE_CALL_ENDED
        if time.time() < self._prompt_cooldown_until:
            return MicPollAction.COOLDOWN
        if snap.event != CallEvent.CALL_STARTED:
            return MicPollAction.NONE
        if self.config.auto_record.start_mode == "auto":
            return MicPollAction.AUTO_START
        return MicPollAction.PROMPT

    def _act_mic_poll_action(self, action: MicPollAction) -> None:
        """Apply a decided mic-poll action (start/stop/UI/prompt)."""
        from escriba.audio.call_detection import get_call_app_label_if_mic_active

        if action is MicPollAction.AUTO_STOP:
            logger.info("Call ended, auto-stopping recording")
            self._begin_stop_recording_session()
            return
        if action is MicPollAction.HIDE_WHILE_RECORDING:
            if not self._call_item.hidden:
                self._call_item.hidden = True
            return
        if action is MicPollAction.HIDE_CALL_ENDED:
            self._call_item.hidden = True
            return
        if action in {MicPollAction.COOLDOWN, MicPollAction.NONE}:
            return

        app_name = get_call_app_label_if_mic_active(True)
        self._last_detected_app = app_name
        context = f" ({app_name})" if app_name else ""
        self._call_item.title = f"{CALL_ITEM_TITLE}{context}"
        self._call_item.hidden = False

        if action is MicPollAction.AUTO_START:
            self._call_item.hidden = True
            self._begin_start_recording_session(detected_app=app_name, auto=True)
            return

        if action is MicPollAction.PROMPT:
            logger.info("Mic activation detected, notifying user")
            self._show_call_dialog(app_name)

    def _check_mic_activation(self, _):
        """Poll CoreAudio and drive debounced call start/end handling."""
        if not self.config.auto_record.enabled:
            return

        try:
            snap = self._detect_mic_poll_state()
            action = self._decide_mic_poll_action(snap)
            self._act_mic_poll_action(action)
        except Exception:
            logger.debug("Mic activation check failed", exc_info=True)

    def _show_call_dialog(self, app_name: str | None):
        """Announce a detected call without blocking: notify + reveal the menu item.

        The cooldown keeps a flapping mic from re-notifying for the same call.
        """
        self._call_item.hidden = False
        self._prompt_cooldown_until = (
            time.time() + self.config.auto_record.cooldown_seconds
        )
        _notify(
            APP_NAME,
            f"Call detected ({app_name})" if app_name else "Call detected",
            f"Click '{CALL_ITEM_TITLE}' in the menu bar to capture.",
        )

    def _record_detected_call(self, _):
        """User clicked the 'Record Call' menu item (responds to a detected call)."""
        self._call_item.hidden = True
        self._begin_start_recording_session(
            detected_app=self._last_detected_app, auto=True
        )

    def reload_config(self, _):
        self._do_reload()

    def _begin_stop_recording_session(self) -> bool:
        """Stop the active recording session. Returns True if stop was initiated."""
        _data, status, session = self.app_state.begin_stop_recording()
        if status != 200 or session is None:
            return False

        self._set_recording_ui(False)
        self._auto_started_session_id = None

        def _stop_async():
            try:
                self.app_state.complete_stop_recording(session)
            except Exception:
                logger.exception("Session stop failed")
            self._recent_sessions_dirty = True
            _notify(APP_NAME, "Recording stopped", "Transcript saved.")

        threading.Thread(target=_stop_async, daemon=True).start()
        return True

    def _begin_start_recording_session(
        self, detected_app: str | None = None, auto: bool = False
    ) -> bool:
        """Start a recording session. Returns True if start succeeded.

        When ``auto`` is True the recording was initiated by call detection, so
        its session id is remembered and it will be auto-stopped on hangup; a
        hand-started recording (``auto`` False) is never auto-stopped.
        """
        data, _status = self.app_state.try_start_recording(detected_app=detected_app)
        self._last_detected_app = None

        if not data.get("ok"):
            _notify("Escriba", "Error", data.get("error", "Failed to start"))
            return False

        with self.app_state._lock:
            session = self.app_state.session
            self._auto_started_session_id = (
                session.canonical_session_id if (auto and session) else None
            )

        self._set_recording_ui(True)
        detail = f" ({detected_app})" if detected_app else ""
        _notify("Escriba", "Recording started", f"Capturing system audio...{detail}")
        return True

    def toggle_recording(self, sender):
        with self.app_state._lock:
            session = self.app_state.session
            is_active = session.is_active if session else False

        if is_active:
            self._begin_stop_recording_session()
        else:
            self._begin_start_recording_session(detected_app=self._last_detected_app)

    # --- Recent Sessions -------------------------------------------------

    def _markdown_dir(self) -> Path:
        return resolve_markdown_dir(self.config)

    def _refresh_recent_sessions(self) -> None:
        """Rebuild the Recent Sessions submenu from the DB (main thread only)."""
        self._recent_sessions_dirty = False
        try:
            self._recent_sessions = self.db.list_sessions(limit=RECENT_SESSIONS_LIMIT)
        except Exception:
            logger.warning("Could not load recent sessions", exc_info=True)
            self._recent_sessions = []
        # rumps only allocates the submenu on first insert; clear() before that crashes.
        if len(self._recent_menu):
            self._recent_menu.clear()
        if not self._recent_sessions:
            self._recent_menu["No sessions yet"] = rumps.MenuItem("No sessions yet")
            return
        for session in self._recent_sessions:
            self._recent_menu[session["id"]] = rumps.MenuItem(
                _recent_session_title(session),
                callback=self._make_open_session_callback(session["id"]),
            )
        self._recent_menu.add(rumps.separator)
        self._recent_menu["Copy Latest Path"] = rumps.MenuItem(
            "Copy Latest Path", callback=self.copy_latest_path
        )

    def _make_open_session_callback(self, session_id: str) -> Callable[[Any], None]:
        return lambda _sender: self.open_session(session_id)

    def open_session(self, session_id: str) -> None:
        """Open the session's exported Markdown, or copy its ID if not exported."""
        markdown = find_session_markdown(self._markdown_dir(), session_id)
        if markdown is not None:
            _open_path(markdown)
            return
        self._copy_and_notify(
            session_id, "Markdown not exported yet", "Session ID copied to clipboard."
        )

    def copy_latest_path(self, _) -> None:
        if not self._recent_sessions:
            return
        session_id = self._recent_sessions[0]["id"]
        markdown = find_session_markdown(self._markdown_dir(), session_id)
        if markdown is not None:
            self._copy_and_notify(str(markdown), "Path copied", markdown.name)
        else:
            self._copy_and_notify(
                session_id, "No Markdown export yet", "Session ID copied instead."
            )

    def _copy_and_notify(self, text: str, subtitle: str, message: str) -> None:
        try:
            _copy_to_clipboard(text)
        except (OSError, subprocess.SubprocessError):
            logger.warning("Clipboard copy failed", exc_info=True)
            _notify(APP_NAME, "Copy failed", "Could not access the clipboard.")
            return
        _notify(APP_NAME, subtitle, message)

    # --- Audio source / files ---------------------------------------------

    def _make_audio_source_callback(self, source: str) -> Callable[[Any], None]:
        return lambda _sender: self.set_audio_source(source)

    def _sync_audio_source_checkmarks(self) -> None:
        current = self.config.audio.audio_source
        for source, label in AUDIO_SOURCE_LABELS.items():
            self._audio_source_menu[label].state = int(source == current)

    def set_audio_source(self, source: str) -> None:
        """Persist the audio source and apply it to the next recording."""
        if source == self.config.audio.audio_source:
            return
        config_path = self.config.config_path or resolve_config_path()
        if config_path is not None:
            try:
                update_config_toml({"audio": {"audio_source": source}}, config_path)
            except ConfigValidationError as exc:
                logger.warning(
                    "Could not save audio source to %s", config_path, exc_info=True
                )
                _notify(APP_NAME, "Could not save audio source", str(exc))
                return
            except (OSError, ValueError):
                logger.warning("Could not save audio source to %s", config_path, exc_info=True)
        new_config = replace(
            self.config, audio=replace(self.config.audio, audio_source=source)
        )
        self.config = new_config
        with self.app_state._lock:
            self.app_state.config = new_config
            recording = bool(self.app_state.session and self.app_state.session.is_active)
        self._sync_audio_source_checkmarks()
        label = AUDIO_SOURCE_LABELS[source]
        when = "Applies to the next recording." if recording else "Ready to record."
        _notify(APP_NAME, f"Audio source: {label}", when)

    def open_recordings_folder(self, _) -> None:
        folder = self._markdown_dir()
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError:
            logger.warning("Could not create recordings folder %s", folder, exc_info=True)
            _notify(APP_NAME, "Folder unavailable", str(folder))
            return
        _open_path(folder)

    def edit_config(self, _) -> None:
        config_path = self.config.config_path or resolve_config_path()
        if config_path is None or not Path(config_path).exists():
            _notify(APP_NAME, "No escriba.toml found", "Run `escriba setup` to create one.")
            return
        _open_path(Path(config_path), "-t")

    # --- Quick Note -------------------------------------------------------

    def add_quick_note(self, _) -> None:
        """Append a timestamped bullet to the recording's user notes."""
        snapshot = self._read_recording_snapshot()
        if not snapshot.is_active or not snapshot.db_session_id:
            _notify(APP_NAME, "Quick Note unavailable", "Start a recording first.")
            return
        response = rumps.Window(
            message="Add a note to this recording.",
            title="Quick Note",
            default_text="",
            ok="Add",
            cancel="Cancel",
            dimensions=(320, 80),
        ).run()
        text = (response.text or "").strip()
        if not response.clicked or not text:
            return
        bullet = f"- [{format_elapsed(snapshot.elapsed_seconds)}] {text}"
        self._append_user_note(snapshot.db_session_id, bullet)

    def _append_user_note(self, session_id: str, bullet: str) -> None:
        # The DB lock serializes this SQLite read-modify-write against other
        # writers in this process.
        with self.db._lock:
            existing = self.db.get_user_notes(session_id).rstrip("\n")
            updated = f"{existing}\n{bullet}" if existing else bullet
            self.db.save_user_notes(session_id, updated)

    def run(self, **options):
        """Start the mic poll timer from config, then enter the rumps run loop."""
        self._mic_poll_timer = rumps.Timer(
            self._check_mic_activation,
            self.config.auto_record.poll_interval,
        )
        self._mic_poll_timer.start()
        super().run(**options)

    def open_preferences(self, _) -> None:
        url = f"http://127.0.0.1:{PORT}/preferences"
        try:
            app_bundle = _ensure_preferences_app(icon_path=_find_icon())
            if not app_bundle.exists():
                raise FileNotFoundError(f"Preferences app not found: {app_bundle}")
            subprocess.Popen(["open", "-a", str(app_bundle), "--args", url])
        except Exception:
            logger.warning(
                "Preferences app launch failed, falling back to browser", exc_info=True
            )
            import webbrowser

            webbrowser.open(url)

    def _terminate_preferences(self) -> None:
        """Ask the Preferences viewer app (if running) to quit."""
        try:
            from AppKit import NSRunningApplication

            running = NSRunningApplication.runningApplicationsWithBundleIdentifier_(
                PREFERENCES_BUNDLE_ID
            )
            for preferences in running:
                preferences.terminate()
        except Exception:
            logger.debug("Preferences termination failed", exc_info=True)

    def quit_app(self, _):
        import threading

        self._terminate_preferences()
        with self.app_state._lock:
            session = self.app_state.session
            active = session is not None and session.is_active
        stop_completed = True
        if active:
            _data, status, claimed = self.app_state.begin_stop_recording()
            if status == 200 and claimed is not None:

                def _stop_claimed() -> None:
                    try:
                        self.app_state.complete_stop_recording(claimed)
                    except Exception:
                        logger.exception("Session stop failed during quit")
                        self.app_state.finish_stop_recording()

                stop_thread = threading.Thread(target=_stop_claimed, daemon=True)
                stop_thread.start()
                stop_thread.join(timeout=QUIT_STOP_TIMEOUT_S)
                stop_completed = not stop_thread.is_alive()
                if not stop_completed:
                    logger.warning(
                        "Session stop still running after %.0fs at quit — leaving the DB "
                        "connection open so the in-flight stop can finish its write",
                        QUIT_STOP_TIMEOUT_S,
                    )
            else:
                # Another stop already claimed; wait for the guard to clear.
                deadline = time.monotonic() + QUIT_STOP_TIMEOUT_S
                while time.monotonic() < deadline:
                    with self.app_state._lock:
                        if not self.app_state._stop_in_progress:
                            break
                    time.sleep(0.05)
                with self.app_state._lock:
                    stop_completed = not self.app_state._stop_in_progress
        if self.server:
            self.server.shutdown()
        # Only close the DB once we know no stop is still writing to it.
        if stop_completed:
            self.db.close()
        # rumps.quit_application() terminates through AppKit, so the atexit hook
        # concurrent.futures relies on never runs and the (non-daemon) MLX
        # worker would be adopted by launchd holding ~14 GB (#215).
        shutdown_local_inference()
        rumps.quit_application()


def _install_inference_shutdown_signals() -> None:
    """Reap the inference worker on SIGTERM, then fall back to the default.

    Covers ordinary termination (``kill``, ``launchctl stop``). SIGINT is
    deliberately not handled: ``rumps.App.run`` installs a Mach interrupt
    handler that replaces any Python-level SIGINT handler, so Ctrl-C routes
    straight to ``NSApp.terminate:`` and a handler registered here would be
    dead code. That path, like SIGKILL and AppKit teardown, is covered by the
    worker-side watchdog.
    """
    try:
        previous = signal.getsignal(signal.SIGTERM)
    except (ValueError, OSError):
        logger.debug("Could not read the current SIGTERM handler", exc_info=True)
        return

    def _handler(signum, frame, _previous=previous):
        if callable(_previous):
            # Delegate without shutting down: a pre-existing handler may log and
            # keep running rather than exit, and the shutdown flag is never
            # cleared -- latching it on a survivable signal would leave local
            # inference refusing every later request until restart.
            _previous(signum, frame)
            return
        # SIG_DFL, SIG_IGN, or None (a handler installed from non-Python code,
        # which PyObjC does). This process is going away, so reap first, then
        # re-raise: falling through without it would consume the signal and
        # leave the app running.
        shutdown_local_inference()
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)

    try:
        signal.signal(signal.SIGTERM, _handler)
    except (ValueError, OSError):
        logger.debug("Could not install the SIGTERM shutdown handler", exc_info=True)


def run_menubar_app(config: AppConfig | None = None):
    """Launch the menu bar app."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    from dotenv import load_dotenv

    load_dotenv()

    if config is None:
        config = AppConfig.load()

    logger.info(
        "Config: backend=%s, model=%s",
        config.streaming.backend,
        config.streaming.model_size,
    )

    # Configure local LLM cache TTL from config
    try:
        from escriba.summarize.llm_summary import configure_local_cache

        configure_local_cache(ttl=config.local_llm.cache_ttl)
    except Exception:
        logger.debug("Could not configure local LLM cache", exc_info=True)

    # Installs predating #215 have stranded workers no shutdown hook can reach.
    # Runs off the main thread: the sweep shells out to ps and can wait out a
    # SIGTERM grace, and nothing should delay the menu bar appearing.
    def _sweep_orphans() -> None:
        try:
            reap_orphaned_inference_workers()
        except Exception:
            logger.warning("Orphaned inference worker sweep failed", exc_info=True)

    threading.Thread(
        target=_sweep_orphans, name="inference-orphan-sweep", daemon=True
    ).start()

    _install_inference_shutdown_signals()

    # Pre-build the Preferences app so the first Preferences… click is instant.
    try:
        _ensure_preferences_app(icon_path=_find_icon())
    except Exception:
        logger.warning("Could not pre-build preferences app", exc_info=True)

    app = TranscriberMenuBar(config)
    app.server = start_server(app.app_state)
    logger.info("Preferences at http://127.0.0.1:%s/preferences", PORT)
    app.run()

"""Tests for HTTP server hardening: recording lock, body limits, status codes."""

from __future__ import annotations

import http.client
import json
import os
import threading
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from escriba.app.database import Database
from escriba.app.server import (
    MAX_BODY_BYTES,
    ApiError,
    AppState,
    _Handler,
    start_server,
)
from escriba.config import AppConfig
from tests.conftest import make_handler as _make_handler

@pytest.fixture
def minimal_config(tmp_path: Path) -> AppConfig:
    cfg_path = tmp_path / "escriba.toml"
    cfg_path.write_text(
        """
[audio]
audio_source = "mic"
sample_rate = 16000
channels = 1

[streaming]
backend = "mlx-whisper"
model_size = "tiny"
chunk_duration = 0.5

[auto_name]
enabled = false
""".strip(),
        encoding="utf-8",
    )
    return AppConfig.load(cfg_path)

@pytest.fixture
def app_state(minimal_config: AppConfig, tmp_path: Path) -> AppState:
    db = Database(tmp_path / "server-test.db")
    return AppState(config=minimal_config, db=db)

def test_t1_concurrent_recording_start_yields_one_active_session(
    app_state: AppState,
) -> None:
    """T1: only one concurrent start succeeds; the other gets 409."""
    created: list[object] = []

    class FakeSession:
        canonical_session_id = "fake-session"

        def __init__(self, config, database=None):
            self.config = config
            self.db = database
            self.is_active = False
            self.error = None
            created.append(self)

        def start(self) -> None:
            threading.Event().wait(0.05)
            self.is_active = True

    results: list[tuple[dict, int]] = []

    def worker() -> None:
        results.append(app_state.try_start_recording())

    with patch("escriba.app.session.TranscriptionSession", FakeSession):
        t1 = threading.Thread(target=worker)
        t2 = threading.Thread(target=worker)
        t1.start()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)

    statuses = [status for _payload, status in results]
    assert statuses.count(200) == 1
    assert statuses.count(409) == 1
    assert sum(1 for session in created if session.is_active) == 1
    assert app_state.session is not None
    assert app_state.session.is_active is True

def test_t2_oversized_body_rejected_with_413_before_read(
    app_state: AppState,
) -> None:
    """T2: bodies over ~1MB return 413 and are not read from the socket."""
    handler = _make_handler(app_state)
    handler.headers = {"Content-Length": str(MAX_BODY_BYTES + 1)}
    handler.rfile = MagicMock()

    with pytest.raises(ApiError) as exc_info:
        handler._parse_json_body()

    assert exc_info.value.status == 413
    handler.rfile.read.assert_not_called()

def test_t3_structured_http_status_codes(app_state: AppState) -> None:
    """T3: bad input -> 400, missing resource -> 404, conflict -> 409."""
    handler = _make_handler(app_state)

    handler.headers = {"Content-Length": "12"}
    handler.rfile = BytesIO(b"not-json!!!")
    with pytest.raises(ApiError) as bad_json:
        handler._parse_json_body()
    assert bad_json.value.status == 400

    handler.path = "/api/does-not-exist"
    seen: list[tuple[dict, int]] = []
    handler._respond = lambda result: seen.append(result)  # type: ignore[method-assign]
    handler.do_GET()
    payload, status = seen[-1]
    assert status == 404
    assert payload["ok"] is False

    class ActiveSession:
        canonical_session_id = "fake-session"

        def __init__(self, config, database=None):
            self.config = config
            self.db = database
            self.is_active = False
            self.error = None

        def start(self) -> None:
            self.is_active = True

    with patch("escriba.app.session.TranscriptionSession", ActiveSession):
        first = app_state.try_start_recording()
        second = app_state.try_start_recording()

    assert first[1] == 200
    assert second[1] == 409
    assert second[0]["error"] == "Already recording"

    captured: list[tuple[int, dict]] = []

    def capture_json(data: dict, status: int = 200) -> None:
        captured.append((status, data))

    handler._json_response = capture_json  # type: ignore[method-assign]
    handler._respond_error(ApiError("Invalid JSON body", 400))
    assert captured[-1][0] == 400
    assert captured[-1][1] == {"ok": False, "error": "Invalid JSON body"}

class _DisconnectWriter:
    """Fake wfile that simulates a client closing the socket mid-write."""

    def write(self, data: bytes) -> int:
        raise BrokenPipeError()

    def flush(self) -> None:
        return None

def test_respond_unexpected_swallows_client_disconnect_on_write(
    app_state: AppState, caplog: pytest.LogCaptureFixture
) -> None:
    """Error responses must not double-fault when the client already left."""
    import logging

    caplog.set_level(logging.DEBUG)
    handler = _make_handler(app_state)
    handler.send_response = MagicMock()
    handler.send_header = MagicMock()
    handler.end_headers = MagicMock()
    handler.wfile = _DisconnectWriter()

    handler._respond_unexpected(RuntimeError("boom"))

    assert any(
        "Client disconnected during JSON response" in record.getMessage()
        for record in caplog.records
    )

# ---------------------------------------------------------------------------
# T4 — TG1: lock-hold latency
# ---------------------------------------------------------------------------

def test_tg1_try_start_recording_releases_lock_before_slow_start(
    app_state: AppState,
) -> None:
    """try_start_recording must not hold app_state._lock while session.start() runs."""
    in_start = threading.Event()
    allow_finish = threading.Event()
    lock_acquired_during_start = threading.Event()

    class SlowSession:
        canonical_session_id = "fake-session"

        def __init__(self, config, database=None):
            self.config = config
            self.db = database
            self.is_active = False
            self.error = None

        def start(self) -> None:
            in_start.set()
            allow_finish.wait(timeout=5)
            self.is_active = True

    def _do_start() -> None:
        app_state.try_start_recording()

    def _probe_lock() -> None:
        in_start.wait(timeout=5)
        # The lock must be acquirable while start() is running.
        acquired = app_state._lock.acquire(timeout=1.0)
        if acquired:
            lock_acquired_during_start.set()
            app_state._lock.release()
        allow_finish.set()

    with patch("escriba.app.session.TranscriptionSession", SlowSession):
        t_start = threading.Thread(target=_do_start)
        t_probe = threading.Thread(target=_probe_lock)
        t_start.start()
        t_probe.start()
        t_start.join(timeout=10)
        t_probe.join(timeout=10)

    assert lock_acquired_during_start.is_set(), (
        "app_state._lock was held during session.start(), "
        "which would block /api/status and other reads"
    )

# ---------------------------------------------------------------------------
# T4 — TG2: on-the-wire HTTP dispatch
# ---------------------------------------------------------------------------

@pytest.fixture
def live_server(minimal_config: AppConfig, tmp_path: Path):
    """Start the real HTTP server on an ephemeral port; yield (server, port)."""
    db = Database(tmp_path / "tg2-test.db")
    state = AppState(config=minimal_config, db=db)
    server = start_server(state, port=0)
    port = server.server_address[1]
    yield server, port
    server.shutdown()
    db.close()

def _http(
    port: int, method: str, path: str, body: bytes = b"", headers: dict | None = None
) -> tuple[int, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    # State-changing routes require application/json (CSRF guard). Default it
    # here so routing tests behave like a real same-origin client; the Host
    # header http.client sets (127.0.0.1:<port>) is already allow-listed.
    req_headers = dict(headers or {})
    if method in ("POST", "PUT", "DELETE"):
        req_headers.setdefault("Content-Type", "application/json")
    conn.request(method, path, body=body or None, headers=req_headers)
    resp = conn.getresponse()
    status = resp.status
    data = json.loads(resp.read())
    conn.close()
    return status, data

def test_tg2_get_status_returns_200_ok(live_server) -> None:
    """GET /api/status over a real socket returns 200 with ok:true."""
    _, port = live_server
    status, body = _http(port, "GET", "/api/status")
    assert status == 200
    assert body["ok"] is True
    assert body["is_active"] is False

def test_tg2_stop_when_not_recording_returns_409(live_server) -> None:
    """POST /api/recording/stop when idle returns 409 with structured error."""
    _, port = live_server
    status, body = _http(port, "POST", "/api/recording/stop")
    assert status == 409
    assert body["ok"] is False
    assert "error" in body

def test_tg2_oversized_content_length_returns_413(live_server) -> None:
    """POST with Content-Length > MAX_BODY_BYTES returns 413 — server checks header before read."""
    _, port = live_server
    # Declare a huge Content-Length but don't send a body; the server rejects
    # on the header check before attempting any body read.
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.putrequest("POST", "/api/recording/start")
    conn.putheader("Content-Length", str(MAX_BODY_BYTES + 1))
    conn.putheader("Content-Type", "application/json")
    conn.endheaders()
    resp = conn.getresponse()
    assert resp.status == 413
    body = json.loads(resp.read())
    assert body["ok"] is False
    conn.close()

def test_tg2_unknown_route_returns_404(live_server) -> None:
    """GET to an unknown path returns 404."""
    _, port = live_server
    status, body = _http(port, "GET", "/api/does-not-exist")
    assert status == 404
    assert body["ok"] is False

# ---------------------------------------------------------------------------
# T5 — chunked / missing Content-Length body-size cap
# ---------------------------------------------------------------------------

def test_t5_no_content_length_oversized_body_rejected_413(app_state: AppState) -> None:
    """Bodies without Content-Length that exceed the cap must return 413."""
    handler = _make_handler(app_state)
    handler.headers = {}  # no Content-Length header
    handler.rfile = BytesIO(b"x" * (MAX_BODY_BYTES + 1))

    with pytest.raises(ApiError) as exc_info:
        handler._read_body_bytes()

    assert exc_info.value.status == 413

def test_t5_no_content_length_small_body_allowed(app_state: AppState) -> None:
    """A small body without Content-Length is accepted normally."""
    handler = _make_handler(app_state)
    handler.headers = {}
    payload = b'{"key": "value"}'
    handler.rfile = BytesIO(payload)

    result = handler._read_body_bytes()
    assert result == payload

def test_t5_no_content_length_body_at_exact_cap_allowed(app_state: AppState) -> None:
    """A body exactly at the cap (not over) must be accepted."""
    handler = _make_handler(app_state)
    handler.headers = {}
    handler.rfile = BytesIO(b"x" * MAX_BODY_BYTES)

    result = handler._read_body_bytes()
    assert len(result) == MAX_BODY_BYTES

# ---------------------------------------------------------------------------
# T3 — malformed / ambiguous POST path hardening
# ---------------------------------------------------------------------------

def test_t3_post_trailing_slash_stripped_correctly(live_server) -> None:
    """Trailing slash on a known POST route must not break routing."""
    _, port = live_server
    # /api/recording/stop/ (trailing slash) should behave like /api/recording/stop
    status, body = _http(port, "POST", "/api/recording/stop/")
    # Not recording → 409; the important thing is it reaches the handler (not 404/500)
    assert status in (409, 200)
    assert body["ok"] is False or body.get("ok") is True

# ---------------------------------------------------------------------------
# T6 — user-notes endpoint
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# v1.0.0 T4 — /api/version no longer leaks the absolute project_dir path
# ---------------------------------------------------------------------------

def test_t4_version_omits_absolute_project_dir(live_server) -> None:
    """GET /api/version returns build info but not the absolute project_dir path."""
    _, port = live_server
    status, body = _http(port, "GET", "/api/version")
    assert status == 200
    assert body["ok"] is True
    assert "version" in body
    assert "project_dir" not in body

# ---------------------------------------------------------------------------
# v1.0.0 T5 — saved-session generate-notes returns notes; the SPA is the sole
# persister (a server-side save would race the SPA and duplicate/clobber notes).
# ---------------------------------------------------------------------------

def test_put_config_uses_mkstemp_for_validation_copy(
    app_state: AppState, tmp_path: Path
) -> None:
    """Config validation reserves temp files atomically via mkstemp."""
    import os

    cfg_path = tmp_path / "escriba.toml"
    cfg_path.write_text("[audio]\nsample_rate = 16000\n", encoding="utf-8")
    app_state.config = AppConfig.load(cfg_path)

    handler = _make_handler(app_state)
    validate_path = tmp_path / "validate.toml"
    fd = os.open(validate_path, os.O_CREAT | os.O_RDWR)
    with patch("tempfile.mkstemp", return_value=(fd, str(validate_path))) as mkstemp:
        payload, status = handler._put_config(
            {"streaming": {"chunk_duration": app_state.config.streaming.chunk_duration}}
        )
    assert status == 200
    assert payload["ok"] is True
    mkstemp.assert_called_once()

def test_put_config_rejects_invalid_calendar_calendars(
    app_state: AppState, tmp_path: Path
) -> None:
    """PUT /api/config rejects non-string calendar.calendars entries."""
    cfg_path = tmp_path / "escriba.toml"
    cfg_path.write_text("[audio]\nsample_rate = 16000\n", encoding="utf-8")
    app_state.config = AppConfig.load(cfg_path)

    handler = _make_handler(app_state)
    payload, status = handler._put_config({"calendar": {"calendars": [1, 2]}})
    assert status == 400
    assert payload["ok"] is False

def test_put_config_clears_persisted_custom_system_prompt(
    app_state: AppState, tmp_path: Path
) -> None:
    """Reset-to-default must remove a previously saved custom system prompt."""
    from escriba.config import _load_toml

    cfg_path = tmp_path / "escriba.toml"
    cfg_path.write_text(
        """
[audio]
sample_rate = 16000

[prompts]
system_prompt = "Custom {transcript} {prompt}"
""".strip(),
        encoding="utf-8",
    )
    app_state.config = AppConfig.load(cfg_path)

    handler = _make_handler(app_state)
    payload, status = handler._put_config(
        {"prompts": {"system_prompt": "", "templates": []}}
    )
    assert status == 200
    assert payload["ok"] is True
    data = _load_toml(cfg_path)
    assert "prompts" not in data or "system_prompt" not in data.get("prompts", {})
    assert app_state.config.prompts.effective_system_prompt

def test_put_config_does_not_persist_default_system_prompt(
    app_state: AppState, tmp_path: Path
) -> None:
    from escriba.config import DEFAULT_SYSTEM_PROMPT, _load_toml

    cfg_path = tmp_path / "escriba.toml"
    cfg_path.write_text("[audio]\nsample_rate = 16000\n", encoding="utf-8")
    app_state.config = AppConfig.load(cfg_path)

    handler = _make_handler(app_state)
    payload, status = handler._put_config(
        {"prompts": {"system_prompt": DEFAULT_SYSTEM_PROMPT, "templates": []}}
    )
    assert status == 200
    assert payload["ok"] is True
    data = _load_toml(cfg_path)
    assert "prompts" not in data or "system_prompt" not in data.get("prompts", {})

# ---------------------------------------------------------------------------
# Atomic append-notes (#174 / T1–T4)
# ---------------------------------------------------------------------------

def test_start_recording_accepts_optional_session_name(app_state: AppState) -> None:
    """POST /api/recording/start may pre-title the session from a calendar event."""
    handler = _make_handler(app_state)
    with patch.object(
        app_state, "try_start_recording", return_value=({"ok": True}, 200)
    ) as mocked:
        payload, status = handler._start_recording({"name": "Standup with design"})
    assert status == 200
    assert payload["ok"] is True
    mocked.assert_called_once_with(session_name="Standup with design")

def test_calendar_calendars_endpoint_returns_entries(app_state: AppState) -> None:
    from escriba.config import AppConfig, CalendarConfig

    handler = _make_handler(app_state)
    app_state.config = AppConfig(calendar=CalendarConfig(calendars=("Work",)))
    fake_entries = [
        {"name": "Work", "skipped": False, "selected": True},
        {"name": "Birthdays", "skipped": True, "selected": False},
    ]
    with patch(
        "escriba.calendar.apple_calendar.describe_calendars_for_settings",
        return_value=(fake_entries, None),
    ) as mocked:
        payload, status = handler._get_calendar_calendars()
    assert status == 200
    assert payload["ok"] is True
    assert payload["calendars"] == fake_entries
    mocked.assert_called_once_with(("Work",))

def test_calendar_calendars_surfaces_permission_error(app_state: AppState) -> None:
    handler = _make_handler(app_state)
    with patch(
        "escriba.calendar.apple_calendar.describe_calendars_for_settings",
        return_value=([], "permission_denied"),
    ):
        payload, status = handler._get_calendar_calendars()
    assert status == 200
    assert payload["calendar_error"] == "permission_denied"
    assert "permission_hint" in payload

def test_calendar_calendars_surfaces_allowlist_mismatch_hint(
    app_state: AppState,
) -> None:
    from escriba.config import AppConfig, CalendarConfig

    handler = _make_handler(app_state)
    app_state.config = AppConfig(calendar=CalendarConfig(calendars=("Gone",)))
    fake_entries = [
        {"name": "Work", "skipped": False, "selected": False},
    ]
    with patch(
        "escriba.calendar.apple_calendar.describe_calendars_for_settings",
        return_value=(fake_entries, None),
    ):
        payload, status = handler._get_calendar_calendars()
    assert status == 200
    assert "calendar_hint" in payload

def test_calendar_calendars_rejects_foreign_host(live_server) -> None:
    """GET /api/calendar/calendars applies the localhost Host allowlist."""
    _, port = live_server
    status, body = _http(
        port,
        "GET",
        "/api/calendar/calendars",
        headers={"Host": "evil.example"},
    )
    assert status == 421
    assert body["ok"] is False

def test_stopped_session_error_is_served_once(app_state: AppState) -> None:
    """A stop-time error must not pin the dashboard banner open forever."""
    handler = _make_handler(app_state)

    stopped = MagicMock()
    stopped.is_active = False
    stopped.error = "Recording did not stop cleanly"
    stopped.get_status.return_value = {
        "is_active": False,
        "session_id": "s1",
        "elapsed": "00:01:00",
        "segments_count": 3,
        "error": "Recording did not stop cleanly",
    }

    def consume():
        error, stopped.error = stopped.error, None
        stopped.get_status.return_value = {
            **stopped.get_status.return_value,
            "error": None,
        }
        return error

    stopped.consume_error.side_effect = consume
    stopped.consume_warning_item.return_value = None
    app_state.session = stopped

    first = handler._get_status()
    second = handler._get_status()

    assert first["error"] == "Recording did not stop cleanly"
    assert second["error"] is None

def test_active_session_error_is_not_consumed(app_state: AppState) -> None:
    """An in-flight session's error stays put — it is still current."""
    handler = _make_handler(app_state)

    active = MagicMock()
    active.is_active = True
    active.get_status.return_value = {"is_active": True, "error": "mic died"}
    active.peek_warning_item.return_value = None
    app_state.session = active

    assert handler._get_status()["error"] == "mic died"
    active.consume_error.assert_not_called()

def test_active_session_oneshot_warning_survives_status_call(
    app_state: AppState,
) -> None:
    """A one-shot warning set at start() must survive a status call that does not render it.

    W1: direct/mic_fallback are set once and never re-armed. If _get_status
    consumed them on every call, init() and reconcile callers (which ignore
    the warning field) would silently discard the message before the user ever
    sees it.
    """
    handler = _make_handler(app_state)

    active = MagicMock()
    active.is_active = True
    active.get_status.return_value = {"is_active": True, "error": None}
    active.peek_warning_item.return_value = (
        "direct",
        "Microphone unavailable — recording system audio only",
    )
    app_state.session = active

    first = handler._get_status()
    second = handler._get_status()

    # Warning visible on both calls — peek does not consume it.
    assert (
        first.get("warning") == "Microphone unavailable — recording system audio only"
    )
    assert first.get("warning_source") == "direct"
    assert (
        second.get("warning") == "Microphone unavailable — recording system audio only"
    )
    # consume_warning_item must never be called while is_active.
    active.consume_warning_item.assert_not_called()
    assert active.peek_warning_item.call_count == 2

# --- capture warnings on the status endpoint --------------------------------

def test_status_endpoint_delivers_the_warning_once(tmp_path) -> None:
    """A stopped session's warning is delivered once, not pinned to the banner.

    Lives here rather than with the capture-degradation tests because it
    exercises the status endpoint: keeping it there made a commit that changed
    only capture depend on a later server change.
    """
    import dataclasses

    from escriba.app.database import Database
    from escriba.app.server import AppState
    from escriba.app.session import TranscriptionSession
    from escriba.config import AppConfig
    from tests.conftest import make_handler

    base = AppConfig()
    config = dataclasses.replace(
        base, audio=dataclasses.replace(base.audio, audio_source="both")
    )
    session = TranscriptionSession(config)

    warning = "Microphone unavailable — recording system audio only."
    session.warning = warning
    app_state = AppState(
        config=session.config, db=Database(tmp_path / "status-test.db")
    )
    app_state.session = session
    handler = make_handler(app_state)

    assert handler._get_status()["warning"] == warning
    assert "warning" not in handler._get_status()


def test_peek_status_leaves_stopped_oneshot_for_a_later_read(live_server) -> None:
    """GET /api/status?peek=1 must not consume a stopped session's error or warning."""
    _, port = live_server
    stopped = MagicMock()
    stopped.is_active = False
    stopped.error = "Recording did not stop cleanly"
    warning = ("tap_dead", "System audio went silent")
    stopped.get_status.return_value = {
        "is_active": False,
        "session_id": "s1",
        "elapsed": "00:01:00",
        "segments_count": 1,
        "error": "Recording did not stop cleanly",
    }
    stopped.peek_warning_item.return_value = warning

    def consume_error():
        error, stopped.error = stopped.error, None
        stopped.get_status.return_value = {
            **stopped.get_status.return_value,
            "error": None,
        }
        return error

    def consume_warning():
        item = stopped.peek_warning_item.return_value
        stopped.peek_warning_item.return_value = None
        return item

    stopped.consume_error.side_effect = consume_error
    stopped.consume_warning_item.side_effect = consume_warning
    _Handler.app_state.session = stopped

    peek_status, peek_body = _http(port, "GET", "/api/status?peek=1")
    assert peek_status == 200
    assert peek_body["error"] == "Recording did not stop cleanly"
    assert peek_body["warning"] == "System audio went silent"
    assert peek_body["warning_source"] == "tap_dead"
    stopped.consume_error.assert_not_called()
    stopped.consume_warning_item.assert_not_called()

    status, body = _http(port, "GET", "/api/status")
    assert status == 200
    assert body["error"] == "Recording did not stop cleanly"
    assert body["warning"] == "System audio went silent"
    assert body["warning_source"] == "tap_dead"

    again_status, again = _http(port, "GET", "/api/status")
    assert again_status == 200
    assert again.get("error") is None
    assert "warning" not in again


def _raw_http(
    port: int, method: str, path: str, body: bytes = b""
) -> tuple[int, str, bytes]:
    """Return status, Content-Type, and raw body without JSON decoding."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    headers = {}
    if method in ("POST", "PUT", "DELETE"):
        headers["Content-Type"] = "application/json"
    conn.request(method, path, body=body or None, headers=headers)
    resp = conn.getresponse()
    status = resp.status
    content_type = resp.getheader("Content-Type") or ""
    location = resp.getheader("Location") or ""
    payload = resp.read()
    conn.close()
    return status, f"{content_type}\n{location}", payload


# ---------------------------------------------------------------------------
# Preferences window routes and config API
# ---------------------------------------------------------------------------

def test_root_redirects_to_preferences(live_server) -> None:
    """GET / is a raw 302 to /preferences with an empty body."""
    _, port = live_server
    status, meta, payload = _raw_http(port, "GET", "/")
    content_type, location = meta.split("\n", 1)
    assert status == 302
    assert location == "/preferences"
    assert payload == b""
    assert content_type == ""


def test_preferences_refuses_framing(live_server) -> None:
    """GET /preferences sends the clickjacking headers before the body."""
    _, port = live_server
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("GET", "/preferences")
    resp = conn.getresponse()
    assert resp.status == 200
    assert resp.getheader("X-Frame-Options") == "DENY"
    assert resp.getheader("Content-Security-Policy") == "frame-ancestors 'none'"
    body = resp.read()
    conn.close()
    assert b"Escriba Preferences" in body


def test_preferences_page_is_html(live_server) -> None:
    """GET /preferences serves the preferences document."""
    _, port = live_server
    status, meta, payload = _raw_http(port, "GET", "/preferences")
    content_type, _location = meta.split("\n", 1)
    assert status == 200
    assert "text/html" in content_type
    assert b"Escriba Preferences" in payload
    assert b'id="save-btn"' in payload


def test_get_config_includes_preferences_fields(app_state: AppState) -> None:
    """GET /api/config exposes the sections and allowlist the window edits."""
    handler = _make_handler(app_state)
    body = handler._get_config()
    config = body["config"]
    assert body["ok"] is True
    assert set(config["output"]) == {"markdown_dir", "auto_export_markdown"}
    assert set(config["hooks"]) == {
        "on_session_complete_script",
        "on_session_complete_webhook",
        "on_session_complete_webhook_auth_env",
    }
    assert set(config["ingest"]) == {"watch_dir", "enabled", "archive_processed"}
    assert "speaker" not in config["streaming"]
    assert config["speaker"]["mode"] == app_state.config.streaming.speaker.mode
    assert config["speaker"]["threshold"] == app_state.config.streaming.speaker.threshold
    assert isinstance(body["scripts_dir"], str) and body["scripts_dir"]
    assert body["webhook_auth_env_allowlist"] == [
        "ESCRIBA_HOOK_WEBHOOK_TOKEN",
        "ESCRIBA_WEBHOOK_TOKEN",
    ]
    assert set(body["env_keys"]) == {
        "GEMINI_API_KEY",
        "ANTHROPIC_API_KEY",
        "HUGGINGFACE_TOKEN",
    }
    assert all(isinstance(value, bool) for value in body["env_keys"].values())
    assert body["config_error"] is None


def test_get_config_surfaces_malformed_toml(app_state: AppState) -> None:
    """A broken escriba.toml is reported and left on disk."""
    path = app_state.config.config_path
    assert path is not None
    original = path.read_bytes()
    broken = b"[[[not toml\n"
    path.write_bytes(broken)
    body = _make_handler(app_state)._get_config()
    assert body["config_error"] is not None
    assert "malformed TOML" in body["config_error"]
    assert path.read_bytes() == broken
    path.write_bytes(original)


def test_put_config_round_trips_preferences_sections(
    app_state: AppState, tmp_path: Path
) -> None:
    """PUT persists output, hooks, ingest, speaker, auto-record, VAD, and whisper."""
    notes = tmp_path / "notes"
    watch = tmp_path / "watch"
    config_path = app_state.config.config_path
    handler = _make_handler(app_state)
    payload, status = handler._put_config(
        {
            "output": {
                "markdown_dir": str(notes),
                "auto_export_markdown": True,
            },
            "hooks": {
                "on_session_complete_script": "on-complete.sh",
                "on_session_complete_webhook": "https://example.com/hook",
                "on_session_complete_webhook_auth_env": "ESCRIBA_WEBHOOK_TOKEN",
            },
            "ingest": {
                "watch_dir": str(watch),
                "enabled": True,
                "archive_processed": True,
            },
            "speaker": {"mode": "simple", "threshold": 0.45},
            "auto_record": {"enabled": True, "start_mode": "prompt"},
            "vad": {"min_silence_ms": 420, "threshold": 0.55},
            "whisper": {
                "condition_on_previous_text": False,
                "no_speech_threshold": 0.7,
                "compression_ratio_threshold": 2.2,
                "logprob_threshold": -1.1,
            },
        }
    )
    assert status == 200, payload
    assert payload["ok"] is True
    saved = AppConfig.load(config_path)
    assert saved.output.markdown_dir == str(notes)
    assert saved.output.auto_export_markdown is True
    assert saved.hooks.on_session_complete_script == "on-complete.sh"
    assert saved.hooks.on_session_complete_webhook == "https://example.com/hook"
    assert saved.hooks.on_session_complete_webhook_auth_env == "ESCRIBA_WEBHOOK_TOKEN"
    assert saved.ingest.watch_dir == str(watch)
    assert saved.ingest.enabled is True
    assert saved.ingest.archive_processed is True
    assert saved.streaming.speaker.mode == "simple"
    assert saved.streaming.speaker.threshold == 0.45
    assert "speaker" not in payload["config"]["streaming"]
    assert payload["config"]["speaker"] == {"mode": "simple", "threshold": 0.45}
    assert saved.auto_record.enabled is True
    assert saved.auto_record.start_mode == "prompt"
    assert saved.vad.min_silence_duration_ms == 420
    assert saved.vad.threshold == 0.55
    assert saved.hallucination.condition_on_previous_text is False
    assert saved.hallucination.no_speech_threshold == 0.7
    assert saved.hallucination.compression_ratio_threshold == 2.2
    assert saved.hallucination.logprob_threshold == -1.1


def test_put_config_refuses_to_overwrite_malformed_toml(app_state: AppState) -> None:
    """A syntax error blocks the write and leaves the bytes untouched."""
    path = app_state.config.config_path
    assert path is not None
    broken = b"this = [\n"
    path.write_bytes(broken)
    payload, status = _make_handler(app_state)._put_config(
        {"audio": {"mic_boost": 2.0}}
    )
    assert status == 422
    assert payload["ok"] is False
    assert payload["error_code"] == "malformed_toml"
    assert "malformed TOML" in payload["error"]
    assert "Cannot save" in payload["error"]
    assert path.read_bytes() == broken


@pytest.mark.parametrize(
    ("active", "starting", "stopping"),
    [(True, False, False), (False, True, False), (False, False, True)],
)
def test_put_config_rejects_while_recording_is_busy(
    app_state: AppState, active: bool, starting: bool, stopping: bool
) -> None:
    """Settings stay put while a session is active or a start/stop is in flight."""
    session = MagicMock()
    session.is_active = active
    app_state.session = session if active else None
    app_state._start_in_progress = starting
    app_state._stop_in_progress = stopping
    payload, status = _make_handler(app_state)._put_config(
        {"streaming": {"chunk_duration": 8}}
    )
    assert status == 409
    assert payload["error_code"] == "recording_active"
    assert payload["error"] == "Stop recording before changing settings"


def test_put_config_sets_and_clears_env_keys(
    app_state: AppState, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Env writes land beside escriba.toml and clear the Hugging Face mirrors."""
    for key in (
        "GEMINI_API_KEY",
        "HUGGINGFACE_TOKEN",
        "HF_TOKEN",
        "HUGGINGFACE_HUB_TOKEN",
    ):
        monkeypatch.delenv(key, raising=False)
    handler = _make_handler(app_state)
    payload, status = handler._put_config(
        {"GEMINI_API_KEY": "gemini-secret", "HUGGINGFACE_TOKEN": "hf-secret"}
    )
    assert status == 200, payload
    path = app_state.config.config_path
    assert path is not None
    env_file = path.parent / ".env"
    stored = env_file.read_text(encoding="utf-8")
    assert "GEMINI_API_KEY=" in stored
    assert "gemini-secret" in stored
    assert os.environ["GEMINI_API_KEY"] == "gemini-secret"
    assert os.environ["HUGGINGFACE_TOKEN"] == "hf-secret"
    assert os.environ["HF_TOKEN"] == "hf-secret"
    assert os.environ["HUGGINGFACE_HUB_TOKEN"] == "hf-secret"

    payload, status = handler._put_config(
        {"clear_env_keys": ["GEMINI_API_KEY", "HUGGINGFACE_TOKEN"]}
    )
    assert status == 200, payload
    stored = env_file.read_text(encoding="utf-8")
    assert "GEMINI_API_KEY" not in stored
    assert "HUGGINGFACE_TOKEN" not in stored
    assert "HF_TOKEN" not in stored
    assert "gemini-secret" not in os.environ
    assert "hf-secret" not in os.environ


def test_put_config_rejects_unknown_clear_env_keys(app_state: AppState) -> None:
    """Unknown clear_env_keys are a 400, not a silent no-op."""
    with pytest.raises(ApiError) as caught:
        _make_handler(app_state)._put_config({"clear_env_keys": ["NOT_A_REAL_KEY"]})
    assert caught.value.status == 400
    assert "unknown keys" in caught.value.message


def test_list_models_catalogs_every_backend(app_state: AppState) -> None:
    """ASR catalogs cover the three backends and keep the LLM model list."""
    payload, status = _make_handler(app_state)._list_models()
    assert status == 200, payload
    catalogs = payload["asr_models"]
    assert set(catalogs) == {"mlx-audio", "mlx-whisper", "faster-whisper"}
    nano = next(row for row in catalogs["mlx-audio"] if row["id"] == "cohere-nano")
    assert nano["recommended"] is True
    assert nano["downloadable"] is True
    assert nano["repo_id"]
    faster = catalogs["faster-whisper"][0]
    assert faster["downloadable"] is False
    assert faster["repo_id"] is None
    assert faster["cached"] is None
    assert "en" in payload["cohere_supported_languages"]
    assert "ru" not in payload["cohere_supported_languages"]
    assert "models" in payload


def test_list_models_includes_configured_whisper_variant(
    app_state: AppState, tmp_path: Path
) -> None:
    """A custom mlx-whisper size such as small.en stays selectable."""
    cfg_path = tmp_path / "variant.toml"
    cfg_path.write_text(
        """
[streaming]
backend = "mlx-whisper"
model_size = "small.en"
chunk_duration = 1
""".strip(),
        encoding="utf-8",
    )
    app_state.config = AppConfig.load(cfg_path)
    payload, status = _make_handler(app_state)._list_models()
    assert status == 200, payload
    ids = [row["id"] for row in payload["asr_models"]["mlx-whisper"]]
    assert "small.en" in ids


def test_asr_download_does_not_commit_summary_model(app_state: AppState) -> None:
    """ASR downloads start with commit=False and leave summary_model alone."""
    summary_before = app_state.config.streaming.summary_model
    started = SimpleNamespace(
        message="Downloading",
        model_id="mlx-community/whisper-tiny",
        total_bytes=128,
    )
    handler = _make_handler(app_state)
    with patch.object(
        app_state.model_download,
        "start_background_download",
        return_value=started,
    ) as mocked:
        payload, status = handler._download_model(
            {"kind": "asr", "backend": "mlx-whisper", "model_size": "tiny"}
        )
    assert status == 200, payload
    assert payload["model"] == started.model_id
    assert mocked.call_args.kwargs["commit"] is False
    assert mocked.call_args.kwargs["persist_model"] is None
    assert app_state.config.streaming.summary_model == summary_before

    refused, refused_status = handler._download_model(
        {"kind": "asr", "backend": "faster-whisper", "model_size": "tiny"}
    )
    assert refused_status == 400
    assert refused["error"] == "Backend does not support pre-downloading"


def test_doctor_uses_process_database_and_bound_port(app_state: AppState, tmp_path: Path) -> None:
    """The in-process doctor names this database and does not probe a fixed port."""
    missing = tmp_path / "missing-doctor.db"
    app_state.db._db_path = missing
    handler = _make_handler(app_state)
    handler.server = SimpleNamespace(server_address=("127.0.0.1", 23456))
    report = handler._get_doctor()
    checks = {item["name"]: item for item in report["doctor"]["checks"]}
    assert str(missing) in checks["database"]["detail"]
    assert checks["daemon_server"]["detail"] == "Listening on 127.0.0.1:23456"
    assert checks["daemon_server"]["status"] == "ok"
    assert set(report["mcp_snippets"]) >= {"claude_code", "codex", "hermes"}


def test_live_doctor_reports_the_bound_port(live_server) -> None:
    """GET /api/doctor describes the port this process actually bound."""
    _server, port = live_server
    status, body = _http(port, "GET", "/api/doctor")
    assert status == 200, body
    assert set(body["mcp_snippets"]) >= {"claude_code", "codex", "hermes"}
    daemon = next(
        item for item in body["doctor"]["checks"] if item["name"] == "daemon_server"
    )
    assert daemon["detail"] == f"Listening on 127.0.0.1:{port}"


def test_open_config_ignores_client_path_and_404s_when_missing(
    live_server, minimal_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /api/config/open launches the resolved file, never a client path."""
    _server, port = live_server
    calls: list[list[str]] = []

    def fake_popen(args, *args_rest, **kwargs):
        calls.append(list(args))
        return MagicMock()

    monkeypatch.setattr("subprocess.Popen", fake_popen)
    status, body = _http(
        port,
        "POST",
        "/api/config/open",
        body=json.dumps({"path": "/tmp/not-escriba.toml"}).encode(),
    )
    assert status == 200, body
    assert calls == [["open", "-t", str(minimal_config.config_path)]]
    assert body["config_path"] == str(minimal_config.config_path)

    minimal_config.config_path.unlink()
    calls.clear()
    status, body = _http(port, "POST", "/api/config/open", body=b"{}")
    assert status == 404
    assert body["error"] == (
        "No escriba.toml found yet — save preferences first or run escriba setup"
    )
    assert calls == []


def test_status_busy_while_start_is_in_progress(app_state: AppState) -> None:
    """busy is true during start even when no session exists yet."""
    app_state.session = None
    app_state._start_in_progress = True
    status = _make_handler(app_state)._get_status()
    assert status["is_active"] is False
    assert status["busy"] is True


def test_reload_config_rejects_malformed_toml(app_state: AppState) -> None:
    """POST /api/config/reload returns 400 and does not rewrite a broken file."""
    path = app_state.config.config_path
    assert path is not None
    broken = b"{not toml\n"
    path.write_bytes(broken)
    payload, status = _make_handler(app_state)._reload_config()
    assert status == 400
    assert "malformed TOML" in payload["error"]
    assert path.read_bytes() == broken

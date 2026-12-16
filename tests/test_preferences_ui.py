"""Playwright coverage for the compact Preferences window."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from escriba.app.database import Database
from escriba.app.server import AppState, start_server
from escriba.config import AppConfig

try:
    from playwright.sync_api import expect, sync_playwright
except ImportError:  # pragma: no cover - optional dev extra
    expect = None
    sync_playwright = None

pytestmark = pytest.mark.skipif(
    sync_playwright is None,
    reason=(
        "playwright is not installed — uv sync && uv run playwright install chromium"
    ),
)

_CHROMIUM_SKIP = "Chromium not installed — run: uv run playwright install chromium"
_TABS = ("capture", "transcription", "output", "advanced")


class _LiveSession:
    """Recording stand-in that the status poll can flip without opening a mic."""

    def __init__(self) -> None:
        self.is_active = True

    def get_status(self) -> dict:
        return {
            "is_active": self.is_active,
            "session_id": "preferences-session",
            "error": None,
        }

    def peek_warning_item(self):
        return None

    def consume_warning_item(self):
        return None

    def consume_error(self):
        return None


def _write_config(path: Path) -> AppConfig:
    path.write_text(
        """
[audio]
audio_source = "mic"
sample_rate = 16000
channels = 1

[streaming]
backend = "mlx-whisper"
model_size = "tiny"
chunk_duration = 4

[auto_name]
enabled = false
""".strip(),
        encoding="utf-8",
    )
    return AppConfig.load(path)


@pytest.fixture
def prefs(tmp_path: Path):
    cfg_path = tmp_path / "escriba.toml"
    config = _write_config(cfg_path)
    db = Database(tmp_path / "preferences.db")
    state = AppState(config=config, db=db)
    server = start_server(state, port=0)
    port = server.server_address[1]
    yield SimpleNamespace(
        port=port,
        state=state,
        path=cfg_path,
        url=f"http://127.0.0.1:{port}/preferences",
    )
    server.shutdown()
    db.close()


@pytest.fixture
def page(prefs):
    assert sync_playwright is not None
    with sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch(headless=True)
        except Exception:
            pytest.skip(_CHROMIUM_SKIP)
        context = browser.new_context(
            viewport={"width": 680, "height": 520},
            permissions=["clipboard-read", "clipboard-write"],
        )
        tab = context.new_page()
        tab.set_default_timeout(20_000)
        yield tab
        context.close()
        browser.close()


def _open(page, prefs) -> None:
    page.goto(prefs.url, wait_until="domcontentloaded")
    page.wait_for_function("() => window.__prefsReady === true")


def _click_switch(page, element_id: str) -> None:
    """Click the visible switch until it is on. A native click toggles."""
    switch = page.locator(f"label.switch:has(#{element_id})")
    box = page.locator(f"#{element_id}")
    if box.is_checked():
        switch.click()
        expect(box).not_to_be_checked()
    switch.click()
    expect(box).to_be_checked()


def _pane_overflow(page, tab: str) -> tuple[int, int, int, int]:
    page.locator(f"button.tab[data-tab='{tab}']").click()
    return page.locator(f"#tab-{tab}").evaluate(
        """el => [el.scrollHeight, el.clientHeight, el.scrollWidth, el.clientWidth]"""
    )


def _body_colors(page, scheme: str) -> tuple[str, str, str]:
    page.emulate_media(color_scheme=scheme)
    page.reload(wait_until="domcontentloaded")
    page.wait_for_function("() => window.__prefsReady === true")
    bg, fg, thumb = page.evaluate(
        """() => {
          const style = getComputedStyle(document.body);
          const knob = document.querySelector(".switch span");
          const thumb = getComputedStyle(knob, "::after").backgroundColor;
          return [style.backgroundColor, style.color, thumb];
        }"""
    )
    return bg, fg, thumb


def test_tabs_fit_and_honor_color_scheme(page, prefs) -> None:
    """Each pane fits the compact window, and light and dark colors differ."""
    _open(page, prefs)
    expect(page.locator("#save-btn")).to_be_disabled()
    expect(page.locator("#save-status")).to_have_text("All changes saved")
    save_opacity = page.locator("#save-btn").evaluate("el => getComputedStyle(el).opacity")
    assert save_opacity == "0.42"
    page.locator("button.tab[data-tab='output']").click()
    page.wait_for_selector("#doctor-row button")
    for tab in _TABS:
        scroll_h, client_h, scroll_w, client_w = _pane_overflow(page, tab)
        assert scroll_h > 0
        assert scroll_h <= client_h, f"{tab} overflows vertically {scroll_h} > {client_h}"
        assert scroll_w <= client_w + 1, f"{tab} overflows horizontally {scroll_w} > {client_w}"
    page.locator("button.tab[data-tab='output']").click()
    for element_id in ("auto-export", "ingest-enabled", "ingest-archive"):
        box = page.locator(f"#{element_id}").bounding_box()
        assert box is not None and box["width"] >= 32 and box["height"] >= 18, element_id
    page.locator("button.tab[data-tab='capture']").click()
    empty_calendars_hidden = page.locator("#calendars").evaluate(
        """el => el.hidden || getComputedStyle(el).display === 'none' || el.children.length > 0"""
    )
    assert empty_calendars_hidden

    light_bg, light_fg, light_thumb = _body_colors(page, "light")
    dark_bg, dark_fg, dark_thumb = _body_colors(page, "dark")
    assert light_bg != dark_bg
    assert light_fg != dark_fg
    assert light_bg != light_fg
    assert dark_bg != dark_fg
    assert light_thumb == "rgb(255, 255, 255)"
    assert dark_thumb == "rgb(255, 255, 255)"


def test_save_round_trips_every_tab(page, prefs, tmp_path: Path) -> None:
    """Edits on all four tabs persist to escriba.toml and survive reload."""
    notes = tmp_path / "notes"
    watch = tmp_path / "inbox"
    _open(page, prefs)

    page.locator("#audio-source button[data-value='system']").click()
    page.locator("#auto-record button[data-value='prompt']").click()
    page.locator("button.tab[data-tab='transcription']").click()
    page.locator("#backend button[data-value='mlx-audio']").click()
    expect(page.locator("#model")).to_have_value("cohere-nano")
    page.locator("#speaker button[data-value='simple']").click()

    page.locator("button.tab[data-tab='output']").click()
    page.locator("#markdown-dir").fill(str(notes))
    _click_switch(page, "auto-export")
    page.locator("#webhook").fill("https://example.com/hook")
    page.locator("#webhook-auth").select_option("ESCRIBA_WEBHOOK_TOKEN")
    page.locator("#watch-dir").fill(str(watch))
    _click_switch(page, "ingest-enabled")
    _click_switch(page, "ingest-archive")

    page.locator("button.tab[data-tab='advanced']").click()
    page.locator("#chunk").fill("12")
    page.locator("#vad-details summary").click()
    page.locator("#vad-silence").fill("450")

    page.locator("#save-btn").click()
    expect(page.locator("#save-status")).to_have_text("Saved")

    saved = AppConfig.load(prefs.path)
    assert saved.audio.audio_source == "system"
    assert saved.auto_record.enabled is True
    assert saved.auto_record.start_mode == "prompt"
    assert saved.streaming.backend == "mlx-audio"
    assert saved.streaming.model_size == "cohere-nano"
    assert saved.streaming.speaker.mode == "simple"
    assert saved.output.markdown_dir == str(notes)
    assert saved.output.auto_export_markdown is True
    assert saved.hooks.on_session_complete_webhook == "https://example.com/hook"
    assert saved.hooks.on_session_complete_webhook_auth_env == "ESCRIBA_WEBHOOK_TOKEN"
    assert saved.ingest.watch_dir == str(watch)
    assert saved.ingest.enabled is True
    assert saved.ingest.archive_processed is True
    assert saved.streaming.chunk_duration == 12
    assert saved.vad.min_silence_duration_ms == 450

    page.reload(wait_until="domcontentloaded")
    page.wait_for_function("() => window.__prefsReady === true")
    assert page.locator("#vad-details").evaluate("el => el.open") is False
    page.locator("button.tab[data-tab='advanced']").click()
    page.locator("#vad-details summary").click()
    expect(page.locator("#vad-silence")).to_have_value("450")
    page.locator("button.tab[data-tab='transcription']").click()
    expect(page.locator("#model")).to_have_value("cohere-nano")
    expect(page.locator("#speaker button[data-value='simple']")).to_have_attribute(
        "aria-pressed", "true"
    )


def test_mcp_switcher_copy_and_doctor_strip(page, prefs) -> None:
    """MCP snippets, copy feedback, and doctor pills come from /api/doctor."""
    _open(page, prefs)
    page.locator("button.tab[data-tab='output']").click()
    page.wait_for_function(
        "() => (document.getElementById('mcp-snippet').textContent || '').length > 0"
    )
    claude = page.locator("#mcp-snippet").inner_text()
    page.locator("#mcp-switch button[data-value='codex']").click()
    page.wait_for_function(
        "(previous) => document.getElementById('mcp-snippet').textContent !== previous",
        arg=claude,
    )
    codex = page.locator("#mcp-snippet").inner_text()
    page.locator("#mcp-switch button[data-value='hermes']").click()
    page.wait_for_function(
        "(previous) => document.getElementById('mcp-snippet').textContent !== previous",
        arg=codex,
    )
    page.locator("#copy-mcp").click()
    expect(page.locator("#copy-mcp")).to_have_text("Copied ✓")

    page.wait_for_selector("#doctor-row button")
    titles = page.locator("#doctor-row button").evaluate_all(
        "els => els.map((el) => el.title)"
    )
    assert titles
    assert all(titles)
    page.locator("#recheck").click()
    page.wait_for_selector("#doctor-row button")
    assert page.locator("#doctor-row button").count() >= 1


def test_queue_save_flushes_when_recording_stops(page, prefs) -> None:
    """Queue Save keeps the form and writes it once recording goes idle."""
    _open(page, prefs)
    page.locator("button.tab[data-tab='advanced']").click()
    page.locator("#chunk").fill("15")
    session = _LiveSession()
    prefs.state.session = session
    expect(page.locator("#save-btn")).to_have_text("Queue Save")
    expect(page.locator("#banner")).to_have_text(
        "Recording in progress — changes will wait until recording stops"
    )
    page.locator("#save-btn").click()
    expect(page.locator("#save-status")).to_have_text(
        "Queued — will save when recording ends"
    )
    expect(page.locator("#chunk")).to_have_value("15")
    session.is_active = False
    expect(page.locator("#save-status")).to_have_text("Saved", timeout=10_000)
    assert AppConfig.load(prefs.path).streaming.chunk_duration == 15


def test_queued_validation_failure_does_not_retry(page, prefs) -> None:
    """A rejected queued save stays failed instead of retrying every poll."""
    _open(page, prefs)
    page.locator("button.tab[data-tab='output']").click()
    _click_switch(page, "ingest-enabled")
    session = _LiveSession()
    prefs.state.session = session
    expect(page.locator("#save-btn")).to_have_text("Queue Save")
    puts: list[str] = []

    def _count(request) -> None:
        if request.method == "PUT" and request.url.endswith("/api/config"):
            puts.append(request.url)

    page.on("request", _count)
    page.locator("#save-btn").click()
    expect(page.locator("#save-status")).to_have_text(
        "Queued — will save when recording ends"
    )
    session.is_active = False
    expect(page.locator("#save-status")).to_contain_text(
        "ingest.watch_dir is required when ingest.enabled is true",
        timeout=10_000,
    )
    expect(page.locator("#save-btn")).to_have_text("Save Changes")
    settled = len(puts)
    assert settled >= 1
    page.wait_for_timeout(6000)
    assert len(puts) == settled
    expect(page.locator("#save-status")).to_contain_text(
        "ingest.watch_dir is required when ingest.enabled is true"
    )
    expect(page.locator("#save-btn")).not_to_have_text("Queued…")
    assert AppConfig.load(prefs.path).ingest.enabled is False


def test_malformed_toml_put_disables_save(page, prefs) -> None:
    """Saving over a file that broke after load shows the banner and stops."""
    _open(page, prefs)
    broken = b"[[[not toml\n"
    prefs.path.write_bytes(broken)
    page.locator("button.tab[data-tab='advanced']").click()
    page.locator("#chunk").fill("9")
    page.locator("#save-btn").click()
    expect(page.locator("#banner")).to_contain_text("malformed TOML")
    expect(page.locator("#save-btn")).to_be_disabled()
    expect(page.locator("#save-status")).not_to_have_text(
        "Queued — will save when recording ends"
    )
    assert prefs.path.read_bytes() == broken


def test_malformed_toml_disables_save(page, prefs) -> None:
    """A parse error is shown, Save stays disabled, and the file is not rewritten."""
    broken = b"[[[not toml\n"
    prefs.path.write_bytes(broken)
    page.goto(prefs.url, wait_until="domcontentloaded")
    expect(page.locator("#banner")).to_contain_text("malformed TOML")
    expect(page.locator("#banner")).to_contain_text("Open escriba.toml")
    expect(page.locator("#save-btn")).to_be_disabled()
    assert prefs.path.read_bytes() == broken


def test_unrelated_save_keeps_external_audio_source(page, prefs, tmp_path: Path) -> None:
    """Saving Markdown output must not clobber an audio source written on disk."""
    notes = tmp_path / "notes"
    _open(page, prefs)
    text = prefs.path.read_text(encoding="utf-8")
    prefs.path.write_text(
        text.replace('audio_source = "mic"', 'audio_source = "system"', 1),
        encoding="utf-8",
    )
    page.locator("button.tab[data-tab='output']").click()
    page.locator("#markdown-dir").fill(str(notes))
    page.locator("#save-btn").click()
    expect(page.locator("#save-status")).to_have_text("Saved")
    saved = AppConfig.load(prefs.path)
    assert saved.audio.audio_source == "system"
    assert saved.output.markdown_dir == str(notes)


def test_mlx_audio_warns_for_unsupported_language(page, prefs) -> None:
    """Cohere warns for Russian and stays quiet for English."""
    _open(page, prefs)
    page.locator("button.tab[data-tab='transcription']").click()
    page.locator("#backend button[data-value='mlx-audio']").click()
    page.locator("#language").select_option("ru")
    expect(page.locator("#lang-warn")).to_be_visible()
    expect(page.locator("#lang-warn")).to_contain_text(
        "ru is not supported by Cohere. It will fall back to auto."
    )
    page.locator("#language").select_option("en")
    expect(page.locator("#lang-warn")).to_be_hidden()

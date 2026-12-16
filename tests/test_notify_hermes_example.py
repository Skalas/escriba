"""Reference post-recording hook (scripts/examples/notify_hermes.py)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "examples" / "notify_hermes.py"


def _run(payload: str, env_overrides: dict[str, str]) -> subprocess.CompletedProcess:
    env = {**os.environ, **env_overrides}
    return subprocess.run(
        [sys.executable, "-I", str(SCRIPT)],
        input=payload,
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )


def test_writes_inbox_event_and_copies_markdown(tmp_path: Path) -> None:
    note = tmp_path / "Weekly sync_abcdef12.md"
    note.write_text("# Weekly sync")
    inbox, meetings = tmp_path / "inbox", tmp_path / "meetings"
    payload = json.dumps(
        {"session_id": "abcdef12-0000", "markdown_path": str(note), "session": {"name": "Weekly sync"}}
    )

    result = _run(payload, {"ESCRIBA_INBOX_DIR": str(inbox), "ESCRIBA_MEETINGS_DIR": str(meetings)})

    assert result.returncode == 0, result.stderr
    [event_file] = list(inbox.glob("*.json"))
    event = json.loads(event_file.read_text())
    assert event["type"] == "escriba.session_complete"
    assert event["session_id"] == "abcdef12-0000"
    assert event["title"] == "Weekly sync"
    assert (meetings / note.name).read_text() == "# Weekly sync"
    assert event["meeting_note"] == str(meetings / note.name)
    assert not list(inbox.glob(".tmp-*"))


def test_accepts_knowledge_store_payload_and_sanitizes_id(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    payload = json.dumps({"session": {"id": "../../etc/passwd"}, "summary": None})

    result = _run(payload, {"ESCRIBA_INBOX_DIR": str(inbox)})

    assert result.returncode == 0, result.stderr
    [event_file] = list(inbox.iterdir())
    assert event_file.parent == inbox
    assert "/" not in event_file.name.removesuffix(".json").split("_", 1)[1]


def test_rejects_invalid_payload(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    for payload in ("not json", "[]", json.dumps({"session": {}})):
        result = _run(payload, {"ESCRIBA_INBOX_DIR": str(inbox)})
        assert result.returncode == 2
    assert not inbox.exists()

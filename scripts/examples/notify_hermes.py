#!/usr/bin/env python3
"""Reference post-recording hook: drop an inbox event for an agent (stdlib only).

Escriba runs the hook with the session JSON on stdin (never via a shell). This
script turns it into one small event file an agent such as Hermes can poll:

    $ESCRIBA_INBOX_DIR/<timestamp>_<session_id>.json   (default ~/brain/inbox)

Optionally, when ESCRIBA_MEETINGS_DIR is set (e.g. ~/brain/meetings), the
exported Markdown is copied there too. All writes are atomic (temp file +
rename), so a polling agent never reads a half-written file.

Accepted payload shapes (both are read):
    {"session_id": "...", "markdown_path": "...", "session": {...}, ...}
    {"session": {"id": "...", "name": "..."}, "summary": {...}, ...}

Exit codes: 0 written, 2 invalid payload, 3 filesystem error.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

INBOX_ENV = "ESCRIBA_INBOX_DIR"
MEETINGS_ENV = "ESCRIBA_MEETINGS_DIR"
DEFAULT_INBOX_DIR = "~/brain/inbox"
EVENT_TYPE = "escriba.session_complete"
SAFE_ID = re.compile(r"[^A-Za-z0-9_-]")
MAX_ID_LEN = 64

EXIT_OK = 0
EXIT_BAD_PAYLOAD = 2
EXIT_FS_ERROR = 3


class PayloadError(ValueError):
    """The stdin payload is not a usable session-complete event."""


def parse_event(raw: str) -> dict[str, Any]:
    """Extract the fields an agent needs from Escriba's hook payload."""
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise PayloadError(f"stdin is not JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise PayloadError("payload must be a JSON object")
    session = payload.get("session") if isinstance(payload.get("session"), dict) else {}
    session_id = payload.get("session_id") or session.get("id")
    if not isinstance(session_id, str) or not session_id.strip():
        raise PayloadError("payload has no session_id")
    markdown_path = payload.get("markdown_path")
    return {
        "type": EVENT_TYPE,
        "session_id": session_id,
        "title": session.get("name") or payload.get("title") or "Untitled session",
        "started_at": session.get("started_at"),
        "markdown_path": markdown_path if isinstance(markdown_path, str) else None,
        "received_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def safe_component(value: str) -> str:
    """Filename-safe token: untrusted IDs can never traverse or inject paths."""
    return SAFE_ID.sub("_", value)[:MAX_ID_LEN] or "session"


def atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".tmp-", suffix=target.suffix)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def copy_markdown(markdown_path: str, meetings_dir: Path) -> Path | None:
    source = Path(markdown_path).expanduser()
    if source.suffix != ".md" or not source.is_file():
        return None
    target = meetings_dir / source.name
    atomic_write_bytes(target, source.read_bytes())
    return target


def write_event(event: dict[str, Any], inbox_dir: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = inbox_dir / f"{stamp}_{safe_component(event['session_id'])}.json"
    atomic_write_bytes(target, json.dumps(event, indent=2, ensure_ascii=False).encode())
    return target


def main() -> int:
    try:
        event = parse_event(sys.stdin.read())
    except PayloadError as exc:
        print(f"notify_hermes: {exc}", file=sys.stderr)
        return EXIT_BAD_PAYLOAD
    inbox_dir = Path(os.environ.get(INBOX_ENV) or DEFAULT_INBOX_DIR).expanduser()
    meetings_env = os.environ.get(MEETINGS_ENV)
    try:
        if meetings_env and event["markdown_path"]:
            copied = copy_markdown(event["markdown_path"], Path(meetings_env).expanduser())
            if copied is not None:
                event["meeting_note"] = str(copied)
        written = write_event(event, inbox_dir)
    except OSError as exc:
        print(f"notify_hermes: cannot write event: {exc}", file=sys.stderr)
        return EXIT_FS_ERROR
    print(written)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())

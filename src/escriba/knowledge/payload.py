"""Shared session export payload for knowledge-store adapters."""
from __future__ import annotations

from pathlib import Path
from typing import Any


def build_export_payload(
    session: dict[str, Any],
    summary_json: dict[str, Any] | None,
    audio_path: Path | None,
    segments: list[dict[str, Any]] | None = None,
    markdown_path: Path | str | None = None,
) -> dict[str, Any]:
    """Build the JSON-serializable export body shared by webhook and custom-script.

    ``markdown_path`` points at the canonical Markdown v2 file so a receiving
    hook (e.g. an agent bridge) only has to read that one file.
    """
    return {
        "session": session,
        "summary": summary_json,
        "audio_path": str(audio_path) if audio_path else None,
        "segments": segments or [],
        "markdown_path": str(markdown_path) if markdown_path else None,
    }

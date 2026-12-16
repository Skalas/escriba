"""LocalMarkdownAdapter — writes one canonical Markdown v2 file per session."""

from __future__ import annotations

import logging
import os
import re
import tempfile
import threading
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any

from escriba.knowledge.port import KnowledgeStore
from escriba.transcribe.formats import DEFAULT_SESSION_SOURCE, build_canonical_markdown

logger = logging.getLogger(__name__)

SHORT_ID_LENGTH = 8
MAX_SLUG_LENGTH = 60
DEFAULT_SLUG = "session"
_NON_SLUG_CHARS = re.compile(r"[^a-z0-9]+")

# Serializes write + stale-cleanup so concurrent exports of one session (e.g.
# a rename racing a notes save) never delete each other's freshly written file.
_EXPORT_LOCK = threading.Lock()


def slugify_title(title: str | None) -> str:
    """ASCII, lowercase, hyphen-separated slug (accents folded, max 60 chars)."""
    ascii_title = (
        unicodedata.normalize("NFKD", title or "").encode("ascii", "ignore").decode()
    )
    slug = _NON_SLUG_CHARS.sub("-", ascii_title.lower()).strip("-")
    return slug[:MAX_SLUG_LENGTH].rstrip("-") or DEFAULT_SLUG


def _local_start_prefix(started_at: str | None) -> str | None:
    """``YYYY-MM-DD_HHMM`` in local time, or None when unparseable."""
    if not started_at:
        return None
    try:
        started = datetime.fromisoformat(started_at)
    except ValueError:
        return None
    if started.tzinfo is not None:
        started = started.astimezone()
    return started.strftime("%Y-%m-%d_%H%M")


def canonical_filename(session: dict[str, Any]) -> str:
    """Deterministic ``YYYY-MM-DD_HHMM_<slug>_<short-id>.md`` for a session."""
    short_id = (session.get("id") or "")[:SHORT_ID_LENGTH]
    parts = [
        _local_start_prefix(session.get("started_at")),
        slugify_title(session.get("name")),
        short_id,
    ]
    return "_".join(part for part in parts if part) + ".md"


def _write_atomic(path: Path, content: str) -> None:
    """Write via a temp file in the same dir + ``os.replace`` (no partial reads)."""
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


class LocalMarkdownAdapter(KnowledgeStore):
    """Writes one canonical Markdown file per session into output_dir."""

    def __init__(self, output_dir: str = "~/Documents/Escriba") -> None:
        self._output_dir = Path(output_dir).expanduser()

    @property
    def output_dir(self) -> Path:
        return self._output_dir

    def path_for(self, session: dict[str, Any]) -> Path:
        """Where this session's canonical Markdown lives (may not exist yet)."""
        return self._output_dir / canonical_filename(session)

    def write(
        self,
        session: dict[str, Any],
        segments: list[dict[str, Any]] | None = None,
        summary_json: dict[str, Any] | None = None,
    ) -> Path:
        """Render and atomically write the session's Markdown; return its path.

        Raises:
            OSError: When the directory or file cannot be written.
        """
        content = self._build_markdown(session, summary_json, segments)
        with _EXPORT_LOCK:
            self._output_dir.mkdir(parents=True, exist_ok=True)
            path = self.path_for(session)
            _write_atomic(path, content)
            self._remove_stale_exports(session, path)
        logger.info("KnowledgeStore: exported session %s → %s", session.get("id"), path)
        return path

    def export(
        self,
        session: dict[str, Any],
        summary_json: dict[str, Any] | None,
        audio_path: Path | None,
        segments: list[dict[str, Any]] | None = None,
        markdown_path: Path | None = None,
    ) -> None:
        try:
            self.write(session, segments, summary_json)
        except Exception as exc:
            logger.error(
                "KnowledgeStore: export failed for session %s: %s",
                session.get("id"),
                exc,
                exc_info=True,
            )

    def _remove_stale_exports(self, session: dict[str, Any], current: Path) -> None:
        """Delete earlier exports of this session written under an older name."""
        short_id = (session.get("id") or "")[:SHORT_ID_LENGTH]
        if not short_id:
            return
        for stale in self._output_dir.glob(f"*_{short_id}.md"):
            if stale != current:
                stale.unlink(missing_ok=True)
                logger.info("KnowledgeStore: removed stale export %s", stale)

    @staticmethod
    def _build_markdown(
        session: dict[str, Any],
        summary_json: dict[str, Any] | None,
        segments: list[dict[str, Any]] | None = None,
    ) -> str:
        source = session.get("source") or DEFAULT_SESSION_SOURCE
        lines: list[str] = [
            build_canonical_markdown(session, segments or [], source=source).rstrip("\n")
        ]
        if summary_json:
            lines.append("\n## AI Summary\n")
            for key, val in summary_json.items():
                if isinstance(val, list) and val:
                    lines.append(f"\n### {key.replace('_', ' ').title()}\n")
                    for item in val:
                        if isinstance(item, dict):
                            task = item.get("task", "")
                            assignee = item.get("assignee", "")
                            line = f"- {task}"
                            if assignee:
                                line += f" — {assignee}"
                            lines.append(line)
                        else:
                            lines.append(f"- {item}")
                elif isinstance(val, str) and val:
                    lines.append(f"\n### {key.replace('_', ' ').title()}\n\n{val}")
        return "\n".join(lines) + "\n"

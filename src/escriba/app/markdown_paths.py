"""Locate the Markdown export directory and a session's exported file.

Shared by the menu bar (Recent Sessions, Open Recordings Folder) and the
doctor/setup onboarding commands so all three agree on where notes live.
"""

from __future__ import annotations

import glob
from pathlib import Path
from typing import Any

from escriba.config import KnowledgeStoreMdConfig

DEFAULT_MARKDOWN_DIR = KnowledgeStoreMdConfig().output_dir
# LocalMarkdownAdapter names exports "<safe name>_<first 8 id chars>.md".
SESSION_ID_PREFIX_LEN = 8


def resolve_markdown_dir(config: Any) -> Path:
    """Return the configured Markdown export directory (expanded, not created).

    Precedence: ``output.markdown_dir`` (newer configs), then
    ``[knowledge_store.local-markdown] output_dir``, then the dataclass default.
    """
    output_dir = getattr(getattr(config, "output", None), "markdown_dir", None)
    if not output_dir:
        knowledge_store = getattr(config, "knowledge_store", None)
        local_markdown = getattr(knowledge_store, "local_markdown", None)
        output_dir = getattr(local_markdown, "output_dir", None)
    return Path(output_dir or DEFAULT_MARKDOWN_DIR).expanduser()


def find_session_markdown(markdown_dir: Path, session_id: str) -> Path | None:
    """Return the newest exported ``.md`` for ``session_id``, or None."""
    prefix = (session_id or "")[:SESSION_ID_PREFIX_LEN]
    if not prefix or not markdown_dir.is_dir():
        return None
    matches = [
        path
        for path in markdown_dir.glob(f"*_{glob.escape(prefix)}.md")
        if path.is_file()
    ]
    if not matches:
        return None
    return max(matches, key=lambda path: path.stat().st_mtime)

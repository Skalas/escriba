"""Session export pipeline: canonical Markdown + legacy knowledge store + hooks.

The three outputs compose: ``[output]`` writes the canonical Markdown v2 file,
then the legacy ``[knowledge_store]`` provider and the ``[hooks]`` adapters run
with that file's ``markdown_path``. Every step is fail-soft.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from escriba.knowledge import factory

if TYPE_CHECKING:
    from escriba.app.database import Database
    from escriba.config import AppConfig
    from escriba.knowledge.port import KnowledgeStore

logger = logging.getLogger(__name__)

# Never run as post-export adapters: "local-markdown" is superseded by
# ``[output]`` (``auto_export_markdown = false`` means no Markdown at all) and
# "none" disables the legacy store.
_SUPERSEDED_LEGACY_PROVIDERS = frozenset({"local-markdown", factory.DISABLED_PROVIDER})


def _has_exportable_content(
    session: dict[str, Any], segments: list[dict[str, Any]]
) -> bool:
    """A session with no transcript and no notes would export an empty stub."""
    if segments:
        return True
    return bool(
        (session.get("user_notes") or "").strip()
        or (session.get("notes_text") or "").strip()
    )


def _post_export_adapters(config: "AppConfig") -> list["KnowledgeStore"]:
    """Legacy webhook/custom-script provider (if configured) plus ``[hooks]``."""
    adapters: list[KnowledgeStore] = []
    if config.knowledge_store.provider not in _SUPERSEDED_LEGACY_PROVIDERS:
        adapters.append(factory.get_knowledge_store(config.knowledge_store))
    adapters.extend(factory.get_hook_adapters(config))
    return adapters


def _load_exportable(
    db: "Database", session_id: str
) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    session = db.get_session(session_id)
    if not session:
        return None
    segments = db.get_segments(session_id)
    if not _has_exportable_content(session, segments):
        logger.info("Knowledge store export skipped for empty session %s", session_id)
        return None
    return session, segments


def export_session_markdown(
    db: "Database",
    config: "AppConfig",
    session_id: str,
    *,
    output_dir: Path | None = None,
) -> Path | None:
    """Write (or refresh) the session's canonical Markdown and return its path.

    Without ``output_dir`` this honors ``[output]`` (returns None when
    ``auto_export_markdown`` is off). An explicit ``output_dir`` always exports.
    Returns None for unknown or empty sessions.

    Raises:
        OSError: When the Markdown file cannot be written.
    """
    if output_dir is None and not config.output.auto_export_markdown:
        return None
    loaded = _load_exportable(db, session_id)
    if loaded is None:
        return None
    session, segments = loaded
    if output_dir is not None:
        from escriba.knowledge.local_markdown import LocalMarkdownAdapter

        return LocalMarkdownAdapter(output_dir=str(output_dir)).write(session, segments)
    return factory.get_markdown_adapter(config.output).write(session, segments)


def markdown_path_for(config: "AppConfig", session: dict[str, Any]) -> Path | None:
    """Existing canonical Markdown path for ``session`` (None if not written)."""
    if not config.output.auto_export_markdown:
        return None
    path = factory.get_markdown_adapter(config.output).path_for(session)
    return path if path.is_file() else None


def run_session_hooks(
    db: "Database",
    config: "AppConfig",
    session_id: str,
    *,
    markdown_path: Path | None,
    audio_path: Path | None = None,
) -> bool:
    """Run the legacy knowledge store + ``[hooks]`` with ``markdown_path``.

    Returns False when any adapter could not be built or raised.
    """
    loaded = _load_exportable(db, session_id)
    if loaded is None:
        return True
    session, segments = loaded
    if audio_path is None and session.get("audio_path"):
        audio_path = Path(session["audio_path"])
    try:
        adapters = _post_export_adapters(config)
    except Exception as exc:
        logger.error("Session hooks unavailable for %s: %s", session_id, exc, exc_info=True)
        return False
    ok = True
    for adapter in adapters:
        try:
            adapter.export(
                session=session,
                summary_json=None,
                audio_path=audio_path,
                segments=segments,
                markdown_path=markdown_path,
            )
        except Exception as exc:
            ok = False
            logger.error(
                "Session hook %s failed for %s: %s",
                type(adapter).__name__,
                session_id,
                exc,
                exc_info=True,
            )
    return ok


@dataclass(frozen=True)
class SessionExportResult:
    """Outcome of :func:`export_session`."""

    markdown_path: Path | None
    ok: bool


def export_session(
    db: "Database",
    config: "AppConfig",
    session_id: str,
    *,
    audio_path: Path | None = None,
) -> SessionExportResult:
    """Canonical Markdown, then legacy store + ``[hooks]`` with its path (fail-soft).

    The single post-session/post-edit export path shared by live sessions,
    dashboard edits, ingestion and MCP edits. Never raises.
    """
    markdown_ok = True
    markdown_path: Path | None = None
    try:
        markdown_path = export_session_markdown(db, config, session_id)
    except Exception as exc:
        markdown_ok = False
        logger.error(
            "Markdown export failed for session %s: %s", session_id, exc, exc_info=True
        )
    try:
        hooks_ok = run_session_hooks(
            db, config, session_id, markdown_path=markdown_path, audio_path=audio_path
        )
    except Exception as exc:
        hooks_ok = False
        logger.error(
            "Knowledge store export failed for session %s: %s",
            session_id,
            exc,
            exc_info=True,
        )
    return SessionExportResult(markdown_path=markdown_path, ok=markdown_ok and hooks_ok)


def run_knowledge_store_export(
    db: "Database",
    session_id: str,
    config: "AppConfig",
    audio_path: Path | None = None,
) -> bool:
    """Thread-target wrapper around :func:`export_session`.

    Returns True when every step ran or was intentionally skipped, False on
    any failure. ``audio_path`` defaults to the session's stored audio path.
    """
    return export_session(db, config, session_id, audio_path=audio_path).ok

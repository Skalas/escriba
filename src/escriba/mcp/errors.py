"""Typed errors shared by ingestion, the MCP server and the agent CLI."""

from __future__ import annotations

from pathlib import Path


class EscribaAgentError(Exception):
    """Base class for agent-facing errors with an actionable message."""


class SessionNotFoundError(EscribaAgentError):
    """Raised when a session id (or the ``latest`` alias) does not resolve."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        super().__init__(f"Session not found: {session_id}")


class AudioFileValidationError(EscribaAgentError):
    """Raised when an audio file cannot be ingested (missing, wrong type, ...)."""

    def __init__(self, path: Path | str, reason: str) -> None:
        self.path = str(path)
        self.reason = reason
        super().__init__(f"Invalid audio file {self.path}: {reason}")


class RecordingStateError(EscribaAgentError):
    """Raised when a recording action conflicts with the live capture state."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)

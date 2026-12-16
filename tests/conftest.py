"""Shared test helpers and fixtures."""

from __future__ import annotations

from io import BytesIO
from unittest.mock import MagicMock

import pytest

from escriba.app.server import AppState, _Handler


def make_handler(app_state: AppState) -> _Handler:
    """Build a minimal _Handler wired to app_state, suitable for unit tests."""
    handler = _Handler.__new__(_Handler)
    handler.app_state = app_state
    handler.headers = {}
    handler.rfile = BytesIO()
    handler.wfile = BytesIO()
    handler.connection = MagicMock()
    handler.client_address = ("127.0.0.1", 12345)
    return handler


@pytest.fixture(autouse=True)
def _isolate_knowledge_store(tmp_path_factory, monkeypatch):
    """Keep background knowledge exports out of the real ~/Documents/Escriba.

    Canonical ``[output]`` exports pointed at the default directory are
    redirected too; tests that configure an explicit ``markdown_dir`` keep it.
    """
    from escriba.config import DEFAULT_MARKDOWN_DIR
    from escriba.knowledge import factory
    from escriba.knowledge.local_markdown import LocalMarkdownAdapter

    out_dir = tmp_path_factory.mktemp("knowledge-store")
    monkeypatch.setattr(
        factory,
        "get_knowledge_store",
        lambda _ks_config: LocalMarkdownAdapter(output_dir=str(out_dir)),
    )

    def _isolated_markdown_adapter(output_config):
        target = output_config.markdown_dir
        if target == DEFAULT_MARKDOWN_DIR:
            target = str(out_dir)
        return LocalMarkdownAdapter(output_dir=target)

    monkeypatch.setattr(factory, "get_markdown_adapter", _isolated_markdown_adapter)
    return out_dir

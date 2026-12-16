"""Knowledge-store provider factory."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from escriba.knowledge.port import KnowledgeStore

DISABLED_PROVIDER = "none"

if TYPE_CHECKING:
    from escriba.config import AppConfig, KnowledgeStoreConfig, OutputConfig
    from escriba.knowledge.local_markdown import LocalMarkdownAdapter


class NullKnowledgeStore(KnowledgeStore):
    """``provider = "none"``: legacy knowledge-store export disabled."""

    def export(
        self,
        session: dict[str, Any],
        summary_json: dict[str, Any] | None,
        audio_path: Path | None,
        segments: list[dict[str, Any]] | None = None,
        markdown_path: Path | None = None,
    ) -> None:
        return None


def get_knowledge_store(ks_config: "KnowledgeStoreConfig") -> KnowledgeStore:
    """Return the KnowledgeStore implementation for the configured provider."""
    from typing import Callable

    from escriba.knowledge.custom_script import CustomScriptAdapter
    from escriba.knowledge.local_markdown import LocalMarkdownAdapter
    from escriba.knowledge.webhook import WebhookAdapter

    _registry: dict[str, Callable[[], KnowledgeStore]] = {
        DISABLED_PROVIDER: NullKnowledgeStore,
        "local-markdown": lambda: LocalMarkdownAdapter(
            output_dir=ks_config.local_markdown.output_dir
        ),
        "webhook": lambda: WebhookAdapter(
            url=ks_config.webhook.url,
            auth_env=ks_config.webhook.auth_env,
            timeout_seconds=ks_config.webhook.timeout_seconds,
        ),
        "custom-script": lambda: CustomScriptAdapter(
            script_path=ks_config.custom_script.path,
            scripts_dir=ks_config.custom_script.scripts_dir,
            timeout_seconds=ks_config.custom_script.timeout_seconds,
        ),
    }
    factory = _registry.get(ks_config.provider)
    if factory is None:
        raise ValueError(f"Unknown knowledge provider: {ks_config.provider!r}")
    return factory()


def get_markdown_adapter(output_config: "OutputConfig") -> "LocalMarkdownAdapter":
    """Return the canonical Markdown v2 writer for ``[output]``."""
    from escriba.knowledge.local_markdown import LocalMarkdownAdapter

    return LocalMarkdownAdapter(output_dir=output_config.markdown_dir)


def get_hook_adapters(config: "AppConfig") -> list[KnowledgeStore]:
    """Adapters for ``[hooks]`` (script/webhook), reusing knowledge_store limits."""
    from escriba.knowledge.custom_script import CustomScriptAdapter
    from escriba.knowledge.webhook import WebhookAdapter

    ks = config.knowledge_store
    adapters: list[KnowledgeStore] = []
    script = config.hooks.on_session_complete_script.strip()
    if script:
        adapters.append(
            CustomScriptAdapter(
                script_path=script,
                scripts_dir=ks.custom_script.scripts_dir,
                timeout_seconds=ks.custom_script.timeout_seconds,
            )
        )
    webhook = config.hooks.on_session_complete_webhook.strip()
    if webhook:
        adapters.append(
            WebhookAdapter(
                url=webhook,
                auth_env=config.hooks.on_session_complete_webhook_auth_env,
                timeout_seconds=ks.webhook.timeout_seconds,
            )
        )
    return adapters

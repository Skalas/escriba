"""mlx-audio (Cohere Transcribe 2) model catalog.

Dependency-free so config validation can use it without importing MLX.
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

MLX_AUDIO_MODEL_REPOS: dict[str, str] = {
    "cohere-nano": "mlx-community/cohere-transcribe-2.0-nano-8bit",
    "cohere-2b": "mlx-community/cohere-transcribe-2.0-8bit",
}
DEFAULT_MLX_AUDIO_MODEL = "cohere-nano"

COHERE_SUPPORTED_LANGUAGES: frozenset[str] = frozenset(
    {"auto", "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}
)
FALLBACK_LANGUAGE = "auto"

# Custom repos are limited to mlx-community: mlx-audio dispatches on the repo's
# config.json and some loaders use trust_remote_code, so an arbitrary namespace
# would mean executing untrusted code. Same single-namespace boundary as mlx-whisper.
TRUSTED_MLX_AUDIO_NAMESPACE = "mlx-community"
_TRUSTED_REPO_ID_PATTERN = re.compile(
    rf"^{re.escape(TRUSTED_MLX_AUDIO_NAMESPACE)}/[A-Za-z0-9][\w.-]*$"
)
ALLOWED_MLX_AUDIO_MODELS_HINT = (
    f"only built-in presets {sorted(MLX_AUDIO_MODEL_REPOS)!r} or "
    f"'{TRUSTED_MLX_AUDIO_NAMESPACE}/<model>' ids are allowed"
)


def is_valid_mlx_audio_model(model_size: str) -> bool:
    """True for a known preset or an ``mlx-community/<model>`` repo id."""
    if model_size in MLX_AUDIO_MODEL_REPOS:
        return True
    return bool(_TRUSTED_REPO_ID_PATTERN.match(model_size)) and ".." not in model_size


def resolve_mlx_audio_repo(model_size: str) -> str:
    """Map a preset name to its repo id; ``mlx-community/<model>`` ids pass through."""
    if not is_valid_mlx_audio_model(model_size):
        raise ValueError(
            f"Unknown mlx-audio model {model_size!r}; {ALLOWED_MLX_AUDIO_MODELS_HINT}"
        )
    return MLX_AUDIO_MODEL_REPOS.get(model_size, model_size)


def effective_cohere_language(language: str) -> str:
    """Return ``language`` if Cohere 2 supports it, else warn and use ``auto``."""
    normalized = (language or FALLBACK_LANGUAGE).strip().lower()
    if normalized in COHERE_SUPPORTED_LANGUAGES:
        return normalized
    logger.warning(
        "Language %r is not supported by Cohere Transcribe 2 (supported: %s); "
        "falling back to %r",
        language,
        ", ".join(sorted(COHERE_SUPPORTED_LANGUAGES)),
        FALLBACK_LANGUAGE,
    )
    return FALLBACK_LANGUAGE

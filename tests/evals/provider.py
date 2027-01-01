from pathlib import Path

from obsidian_harness.config import LLMSettings
from obsidian_harness.provider import OpenAICompatibleProvider


def load_provider_settings(project_root: Path) -> LLMSettings:
    return LLMSettings(_env_file=project_root / ".env")


def create_eval_provider(settings: LLMSettings) -> OpenAICompatibleProvider:
    if settings.api_url:
        return OpenAICompatibleProvider(settings.api_key, settings.model, settings.api_url)
    return OpenAICompatibleProvider(settings.api_key, settings.model)

from obsidian_harness.config import LLMSettings
from obsidian_harness.provider import OpenAICompatibleProvider


def create_provider() -> OpenAICompatibleProvider:

    settings = LLMSettings()
    api_key = settings.api_key
    if not api_key and not settings.api_url:
        raise ValueError("Set LLM_API_KEY or LLM_API_URL before sending a prompt.")
    if not settings.api_url:
        return OpenAICompatibleProvider(api_key, settings.model)

    return OpenAICompatibleProvider(api_key, settings.model, settings.api_url)

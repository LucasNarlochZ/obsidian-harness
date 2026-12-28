from obsidian_harness.config import LLMSettings
from obsidian_harness.provider import OpenAICompatibleProvider
import aiosqlite


def create_provider() -> OpenAICompatibleProvider:

    settings = LLMSettings()
    api_key = settings.api_key
    if not api_key and not settings.api_url:
        raise ValueError("Set LLM_API_KEY or LLM_API_URL before sending a prompt.")
    if not settings.api_url:
        return OpenAICompatibleProvider(api_key, settings.model)

    return OpenAICompatibleProvider(api_key, settings.model, settings.api_url)


async def create_connection(path: str) -> aiosqlite.Connection:
    connection = await aiosqlite.connect(path)

    connection.row_factory = aiosqlite.Row

    await connection.execute("PRAGMA journal_mode = WAL")
    await connection.execute("PRAGMA foreign_keys = ON")
    await connection.execute("PRAGMA busy_timeout = 5000")

    return connection

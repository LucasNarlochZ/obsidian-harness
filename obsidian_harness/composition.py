import os
from pathlib import Path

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

    await connection.execute(
        "CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
    )
    async with connection.execute("PRAGMA table_info(sessions)") as cursor:
        columns = [row["name"] for row in await cursor.fetchall()]
    if "name" not in columns:
        await connection.execute("ALTER TABLE sessions ADD COLUMN name TEXT NOT NULL DEFAULT ''")
    await connection.execute(
        "CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, payload TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE)"
    )
    await connection.execute("CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id)")
    await connection.commit()

    return connection


async def create_cli():
    from obsidian_harness.agent import Agent
    from obsidian_harness.cli import CLI
    from obsidian_harness.sqlite_session_repository import SQLiteSessionRepository
    from obsidian_harness.tools import TOOLS

    data_dir = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "obsidian"
    data_dir.mkdir(parents=True, exist_ok=True)
    connection = await create_connection(str(data_dir / "sessions.db"))
    repository = SQLiteSessionRepository(connection)
    return CLI(repository, lambda: Agent(create_provider(), TOOLS, repository)), connection

import pytest

from obsidian_harness.composition import create_connection
from obsidian_harness.in_memory_session_repository import InMemorySessionRepository
from obsidian_harness.sqlite_session_repository import SQLiteSessionRepository


@pytest.mark.asyncio
async def test_in_memory_session_name_uses_first_prompt():
    repository = InMemorySessionRepository()
    session_id = await repository.create_session("a" * 60)

    assert [(session.id, session.name) for session in await repository.list_sessions()] == [
        (session_id, "a" * 50)
    ]


@pytest.mark.asyncio
async def test_sqlite_migrates_existing_sessions_and_stores_names(tmp_path):
    import sqlite3

    path = tmp_path / "sessions.db"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)")
        connection.execute("INSERT INTO sessions (id) VALUES ('old')")

    connection = await create_connection(str(path))
    try:
        repository = SQLiteSessionRepository(connection)
        session_id = await repository.create_session("b" * 60)
        assert [(session.id, session.name) for session in await repository.list_sessions()] == [
            ("old", ""), (session_id, "b" * 50)
        ]
    finally:
        await connection.close()

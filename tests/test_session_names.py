from pathlib import Path

import pytest

from obsidian_harness.composition import create_connection
from obsidian_harness.in_memory_session_repository import InMemorySessionRepository
from obsidian_harness.sqlite_session_repository import SQLiteSessionRepository


MIGRATIONS = Path(__file__).parents[1] / "obsidian_harness/migrations"
MIGRATION = MIGRATIONS / "create_session_name_column.sql"


@pytest.mark.asyncio
async def test_in_memory_session_name_uses_first_prompt():
    repository = InMemorySessionRepository()
    session_id = await repository.create_session("a" * 60)

    assert [(session.id, session.name) for session in await repository.list_sessions()] == [
        (session_id, "a" * 50)
    ]


@pytest.mark.asyncio
async def test_sqlite_reads_manually_migrated_sessions_and_stores_names(tmp_path):
    import sqlite3

    path = tmp_path / "sessions.db"
    with sqlite3.connect(path) as connection:
        connection.executescript((MIGRATIONS / "initial_migration.sql").read_text())
        connection.execute("INSERT INTO sessions (id) VALUES ('old')")
        connection.executescript(MIGRATION.read_text())

    connection = await create_connection(str(path))
    try:
        repository = SQLiteSessionRepository(connection)
        session_id = await repository.create_session("b" * 60)
        assert [(session.id, session.name) for session in await repository.list_sessions()] == [
            ("old", ""), (session_id, "b" * 50)
        ]
    finally:
        await connection.close()


def test_session_name_migration_upgrades_existing_table():
    import sqlite3

    with sqlite3.connect(":memory:") as connection:
        connection.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY)")
        connection.execute("INSERT INTO sessions (id) VALUES ('old')")
        connection.executescript(MIGRATION.read_text())
        assert connection.execute("SELECT name FROM sessions").fetchone() == ("",)


@pytest.mark.asyncio
async def test_sqlite_reopens_existing_database(tmp_path):
    path = str(tmp_path / "sessions.db")
    connection = await create_connection(path)
    await connection.executescript((MIGRATIONS / "initial_migration.sql").read_text())
    await connection.executescript(MIGRATION.read_text())
    repository = SQLiteSessionRepository(connection)
    session_id = await repository.create_session("First prompt")
    await connection.close()

    connection = await create_connection(path)
    try:
        sessions = await SQLiteSessionRepository(connection).list_sessions()
        assert [(session.id, session.name) for session in sessions] == [(session_id, "First prompt")]
    finally:
        await connection.close()


@pytest.mark.asyncio
async def test_existing_database_is_not_upgraded_automatically(tmp_path):
    import sqlite3

    path = tmp_path / "sessions.db"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY)")

    connection = await create_connection(str(path))
    try:
        async with connection.execute("PRAGMA table_info(sessions)") as cursor:
            assert "name" not in [row["name"] for row in await cursor.fetchall()]
    finally:
        await connection.close()


@pytest.mark.asyncio
async def test_opening_fresh_database_does_not_create_schema(tmp_path):
    connection = await create_connection(str(tmp_path / "sessions.db"))
    try:
        async with connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'") as cursor:
            assert await cursor.fetchall() == []
    finally:
        await connection.close()

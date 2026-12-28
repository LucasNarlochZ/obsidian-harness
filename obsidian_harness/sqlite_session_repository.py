import os
from uuid import uuid4

from pydantic import TypeAdapter

from obsidian_harness.models import Message, SystemMessage
from obsidian_harness.types.repository import SessionRepository


import aiosqlite

message_adapter = TypeAdapter(Message)

system_prompt = SystemMessage(
    role="system",
    content=(
        "You are an Obsidian assistant.\n"
        f"You operate within a restricted workspace: {os.getcwd()}.\n"
        "All filesystem paths are relative to the workspace root.\n"
        'Use "." to inspect the current directory. '
        "Directory listings are limited to 100 entries; inspect specific directories when needed."
    ),
)


class SQLiteSessionRepository(SessionRepository):
    def __init__(self, connection: aiosqlite.Connection):
        self.connection = connection

    async def create_session(self):
        session_id = str(uuid4())

        await self.connection.execute(
            "INSERT INTO sessions (id) VALUES (?)", (session_id,)
        )

        await self.append_message(session_id, system_prompt)

        await self.connection.commit()

        return session_id

    async def append_message(self, session_id: str, message: Message) -> None:
        await self.connection.execute(
            "INSERT INTO messages (session_id, payload) VALUES (?, ?)",
            (session_id, message_adapter.dump_json(message).decode()),
        )

        await self.connection.commit()

    async def list_messages(self, session_id: str) -> list[Message]:
        async with self.connection.execute(
            """
        SELECT payload FROM messages WHERE session_id = ? ORDER BY id;
        """,
            (session_id,),
        ) as cursor:
            rows = await cursor.fetchall()

        return [message_adapter.validate_json(row["payload"]) for row in rows]

    async def list_sessions(self) -> list[str]:
        async with self.connection.execute("SELECT id FROM sessions") as cursor:
            rows = await cursor.fetchall()

        return [row["id"] for row in rows]

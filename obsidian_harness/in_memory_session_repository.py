import os
from uuid import uuid4

from obsidian_harness.models import Message, SystemMessage
from obsidian_harness.types.repository import SESSION_NAME_LIMIT, Session, SessionRepository


class InMemorySessionRepository(SessionRepository):
    def __init__(self) -> None:
        self._sessions: dict[str, list[Message]] = {}
        self._names: dict[str, str] = {}

    async def create_session(self, name: str = "") -> str:
        session_id = str(uuid4())
        self._names[session_id] = name[:SESSION_NAME_LIMIT]
        self._sessions[session_id] = [
            SystemMessage(
                role="system",
                content=(
                    "You are an Obsidian assistant.\n"
                    f"You operate within a restricted workspace: {os.getcwd()}.\n"
                    "All filesystem paths are relative to the workspace root.\n"
                    'Use "." to inspect the current directory. '
                    "Directory listings are limited to 100 entries; inspect specific directories when needed."
                ),
            )
        ]
        return session_id

    async def append_message(self, session_id: str, message: Message) -> None:
        self._sessions[session_id].append(message.model_copy(deep=True))

    async def list_messages(self, session_id: str) -> list[Message]:
        return [message.model_copy(deep=True) for message in self._sessions.get(session_id, [])]

    async def list_sessions(self) -> list[Session]:
        return [Session(id=session_id, name=name) for session_id, name in self._names.items()]

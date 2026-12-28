from dataclasses import dataclass
from typing import Protocol

from obsidian_harness.models import Message


SESSION_NAME_LIMIT = 50


@dataclass(frozen=True)
class Session:
    id: str
    name: str


class SessionRepository(Protocol):
    async def create_session(self, name: str = "") -> str: ...

    async def append_message(self, session_id: str, message: Message) -> None: ...

    async def list_messages(self, session_id: str) -> list[Message]: ...

    async def list_sessions(self) -> list[Session]: ...

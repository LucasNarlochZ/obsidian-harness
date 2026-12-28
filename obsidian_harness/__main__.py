import os
import sys
from typing import AsyncIterator
import asyncio

from obsidian_harness.composition import create_connection, create_provider
from obsidian_harness.events import (
    ExecutionFailed,
    ExecutionFinished,
    ExecutionStarted,
    TextDelta,
    ToolCallFailed,
    ToolCallStarted,
)
from obsidian_harness.sqlite_session_repository import SQLiteSessionRepository

from .agent import Agent
from .tools import TOOLS

from pathlib import Path


async def main() -> int:
    data_dir = (
        Path(
            os.environ.get(
                "XDG_DATA_HOME",
                Path.home() / ".local/share",
            )
        )
        / "obsidian"
    )

    data_dir.mkdir(parents=True, exist_ok=True)

    database_path = data_dir / "sessions.db"

    connection = await create_connection(str(database_path))
    session_repository = SQLiteSessionRepository(connection)
    agent: Agent | None = None
    session_id: str | None = None
    try:
        while True:
            prompt = input("You: ")
            if prompt == "exit":
                return 0
            if prompt == "list_sessions":
                sessions = await session_repository.list_sessions()

                print("Sessions:")
                for session in sessions:
                    print(session)

                continue

            if prompt == "resume_session":
                provided_session_id = str(input("Session id: "))
                sessions = await session_repository.list_sessions()

                if provided_session_id not in sessions:
                    print("Desired session does not exists")
                else:
                    session_id = provided_session_id

                continue

            if session_id is None:
                session_id = await session_repository.create_session()

            if agent is None:
                agent = Agent(create_provider(), TOOLS, session_repository)
            async for event in agent.stream(session_id, prompt):
                match event:
                    case ExecutionStarted():
                        print("Execução Iniciada")
                    case ToolCallStarted():
                        print(
                            f"Chamando ferramenta: {event.call.name}, {event.call.arguments}"
                        )
                    case TextDelta():
                        print(event.content, end="")
                    case ToolCallFailed():
                        print(f"Chamada de ferramenta falhou: {event.error}")
                    case ExecutionFailed():
                        print(f"Execução falhou: {event.error}")
                    case ExecutionFinished():
                        print()
                        print(f"Execução Finalizada")
                        print(
                            f"Output tokens: {event.summary.output_tokens}, Total Context: {event.summary.input_tokens}"
                        )
    except EOFError:
        return 0
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130
    finally:
        await connection.close()


if __name__ == "__main__":
    asyncio.run(main())

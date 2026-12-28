import os
import sys
from typing import AsyncIterator
import asyncio

from obsidian_harness.composition import create_provider
from obsidian_harness.events import (
    ExecutionFailed,
    ExecutionFinished,
    ExecutionStarted,
    TextDelta,
    ToolCallFailed,
    ToolCallStarted,
)

from .agent import Agent
from .tools import TOOLS


async def main() -> int:
    agent: Agent | None = None
    try:
        while True:
            prompt = input("You: ")
            if prompt == "exit":
                return 0
            if agent is None:
                agent = Agent(create_provider(), TOOLS)
            async for event in agent.stream(prompt):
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


if __name__ == "__main__":
    asyncio.run(main())

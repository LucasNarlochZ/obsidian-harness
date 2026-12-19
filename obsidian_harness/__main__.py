import os
import sys
from typing import AsyncIterator
import asyncio

from obsidian_harness.events import (
    ExecutionFailed,
    ExecutionFinished,
    ExecutionStarted,
    TextDelta,
    ToolCallFailed,
    ToolCallStarted,
)

from .agent import Agent
from .config import LLMSettings
from .provider import OpenAICompatibleProvider
from .tools import TOOLS


def create_provider() -> OpenAICompatibleProvider:

    settings = LLMSettings()
    api_key = settings.api_key
    if not api_key and not settings.api_url:
        raise ValueError("Set LLM_API_KEY or LLM_API_URL before sending a prompt.")
    if not settings.api_url:
        return OpenAICompatibleProvider(api_key, settings.model)

    return OpenAICompatibleProvider(api_key, settings.model, settings.api_url)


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
                        print(f"Chamando ferramenta: {event.call.name}")
                    case TextDelta():
                        print(event.content, end="")
                    case ToolCallFailed():
                        print(f"Chamada de ferramenta falhou: {event.error}")
                    case ExecutionFailed():
                        print(f"Execução falhou: {event.error}")
                    case ExecutionFinished():
                        print()
                        print("Execução Finalizada")
    except EOFError:
        return 0
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130


if __name__ == "__main__":
    asyncio.run(main())

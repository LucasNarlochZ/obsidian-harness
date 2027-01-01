from dataclasses import dataclass
import os
from typing import Sequence
from unittest.mock import Mock

import pytest

from obsidian_harness.agent import Agent
from obsidian_harness.config import AgentSettings
from obsidian_harness.context_manager import ContextBudget, ContextManager
from obsidian_harness.in_memory_session_repository import InMemorySessionRepository
from obsidian_harness.events import ModelCompleted, TokenUsage, ToolCall
from obsidian_harness.models import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolDefinition,
    UserMessage,
)
from obsidian_harness.tools import (
    ListDirectoryArguments,
    ReadFileArguments,
    RegisteredTool,
    Tool,
)
from obsidian_harness.types.provider import Provider


SYSTEM = SystemMessage(
    role="system",
    content=(
        "You are an Obsidian assistant.\n"
        f"You operate within a restricted workspace: {os.getcwd()}.\n"
        "All filesystem paths are relative to the workspace root.\n"
        'Use "." to inspect the current directory. '
        "Directory listings are limited to 100 entries; inspect specific directories when needed."
    ),
)

USER = UserMessage(
    role="user",
    content="Minha Mensagem",
)

FILE_CONTENT = "file content"

DIRECTORY_CONTENT = [
    {
        "name": "dir1",
        "path": "/proc",
        "type": "directory",
    }
]


@dataclass
class ProviderCall:
    messages: list[Message]
    tools: list[ToolDefinition]


class MockProvider(Provider):
    def __init__(self, responses: Sequence[AssistantMessage]):
        self.responses = iter(responses)
        self.calls: list[ProviderCall] = []

    def generate(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition],
    ) -> AssistantMessage:
        self.calls.append(
            ProviderCall(
                messages=list(messages),
                tools=list(tools),
            )
        )

        try:
            return next(self.responses)
        except StopIteration:
            raise AssertionError(
                "Unexpected provider call: no responses remaining"
            ) from None

    async def stream(self, messages, tools):
        response = self.generate(messages, tools)
        yield ModelCompleted(
            text=response.content or "",
            tool_calls=[
                ToolCall(id=call.id, name=call.function.name, arguments=call.function.arguments)
                for call in response.tool_calls or []
            ],
            usage=TokenUsage(input_tokens=0, output_tokens=0),
            message=response,
        )

    @property
    def call_count(self) -> int:
        return len(self.calls)

    @property
    def last_call(self) -> ProviderCall:
        return self.calls[-1]

    @property
    def last_messages(self) -> list[Message]:
        return self.last_call.messages


@dataclass
class AgentContext:
    agent: Agent
    provider: MockProvider
    tools: dict[str, RegisteredTool]
    read_file: Mock
    list_directory: Mock

    @property
    def definitions(self) -> list[ToolDefinition]:
        return [tool.definition() for tool in self.tools.values()]

    async def send(self, content: str = USER.content):
        session_id = await self.agent.session_repository.create_session()
        return [event async for event in self.agent.stream(session_id, content)]


@pytest.fixture
def make_agent():
    def factory(*responses: AssistantMessage) -> AgentContext:
        read_file = Mock(return_value=FILE_CONTENT)
        list_directory = Mock(return_value=DIRECTORY_CONTENT)

        tools: dict[str, RegisteredTool] = {
            "read_file": Tool(
                name="read_file",
                description="Reads the contents of a file",
                parameters=ReadFileArguments,
                handler=read_file,
            ),
            "list_directory": Tool(
                name="list_directory",
                description="Lists files and directories",
                parameters=ListDirectoryArguments,
                handler=list_directory,
            ),
        }

        provider = MockProvider(responses)
        repository = InMemorySessionRepository()
        settings = AgentSettings()

        return AgentContext(
            agent=Agent(provider, tools, settings, repository, ContextManager(repository, ContextBudget(), settings)),
            provider=provider,
            tools=tools,
            read_file=read_file,
            list_directory=list_directory,
        )

    return factory



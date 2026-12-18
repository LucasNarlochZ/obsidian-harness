from typing import Sequence

from obsidian_harness.agent import Agent
from obsidian_harness.models import (
    AssistantMessage,
    FunctionCall,
    Message,
    SystemMessage,
    ToolCall,
    ToolDefinition,
    ToolMessage,
    UserMessage,
)
from obsidian_harness.tools import (
    ListDirectoryArguments,
    ReadFileArguments,
    RegisteredTool,
    Tool,
)
from obsidian_harness.types.provider import Provider

import pytest

MOCK_READ_FILE = Tool(
    name="read_file",
    description="Reads the contents of a file",
    parameters=ReadFileArguments,
    handler=lambda arguments: "file content",
)
MOCK_LIST_DIRECTORY = Tool(
    name="list_directory",
    description="Lists files and directories at a given path",
    parameters=ListDirectoryArguments,
    handler=lambda arguments: [{"name": "dir1", "path": "/proc", "type": "good type"}],
)

MOCK_TOOLS: dict[str, RegisteredTool] = {
    MOCK_READ_FILE.name: MOCK_READ_FILE,
    MOCK_LIST_DIRECTORY.name: MOCK_LIST_DIRECTORY,
}


class MockProvider(Provider):
    def __init__(self, responses: Sequence[AssistantMessage]):
        self.responses = iter(responses)
        self.calls = []

    def generate(
        self, messages: Sequence[Message], tools: Sequence[ToolDefinition]
    ) -> AssistantMessage:
        self.calls.append((list(messages), tools))
        return next(self.responses)


@pytest.fixture
def responses():
    return [
        AssistantMessage(
            role="assistant",
            tool_calls=[
                ToolCall(
                    id="1",
                    type="function",
                    function=FunctionCall(
                        name="read_file", arguments='{"path": "/proc"}'
                    ),
                )
            ],
        ),
        AssistantMessage(role="assistant", content="thats is my response"),
    ]


@pytest.fixture
def provider(responses):
    return MockProvider(responses=responses)


@pytest.fixture
def agent(provider) -> Agent:
    return Agent(provider, MOCK_TOOLS)


def test_agent_call_one_tool(
    agent: Agent,
    provider: MockProvider,
    responses: list[AssistantMessage],
):
    agent.send_message("Minha Mensagem")

    message = UserMessage(
        role="user",
        content="Minha Mensagem",
    )
    system = SystemMessage(
        role="system",
        content="You are an Obsidian assistant.",
    )
    definitions = [tool.definition() for tool in MOCK_TOOLS.values()]

    assert provider.calls == [
        (
            [system, message],
            definitions,
        ),
        (
            [
                system,
                message,
                responses[0],
                ToolMessage(
                    role="tool",
                    tool_call_id="1",
                    content='"file content"',
                ),
            ],
            definitions,
        ),
    ]

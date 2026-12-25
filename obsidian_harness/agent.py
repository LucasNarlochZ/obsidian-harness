from collections.abc import Mapping
import json
import os
from typing import AsyncGenerator
from uuid import uuid4

from obsidian_harness.events import (
    AgentEvent,
    ExecutionFailed,
    ExecutionFinished,
    ExecutionStarted,
    ModelCompleted,
    ModelFailed,
    ModelStarted,
    TextDelta,
    ToolCallCompleted,
    ToolCallFailed,
    ToolCallStarted,
)
from obsidian_harness.types.provider import Provider

from .models import Message, SystemMessage, ToolMessage, UserMessage
from .tools import RegisteredTool


class Agent:
    def __init__(self, provider: Provider, tools: Mapping[str, RegisteredTool]) -> None:
        self.provider = provider
        self.tools = tools
        self.messages: list[Message] = [
            SystemMessage(
                role="system",
                content=(
                    "You are an Obsidian assistant.\n"
                    f"You operate within a restricted workspace: {os.getcwd()}.\n"
                    "All filesystem paths are relative to the workspace root.\n"
                    'Use "." to inspect the current directory. '
                    "Directory listings are limited to 100 entries; inspect specific directories when needed."
                ),
            ),
        ]

    def send_message(self, message: str) -> str | None:
        messages: list[Message] = [
            *self.messages,
            UserMessage(role="user", content=message),
        ]
        definitions = [tool.definition() for tool in self.tools.values()]

        for _ in range(5):
            response = self.provider.generate(messages, definitions)
            messages.append(response)
            calls = response.tool_calls
            if not calls:
                self.messages = messages
                return response.content

            for call in calls:
                name = call.function.name
                tool = self.tools.get(name)
                if tool is None:
                    raise ValueError(f"Tool not found: {name}")

                arguments = call.function.arguments
                print(f"Executando tool: {name}, args: {arguments}")
                output = tool.execute(arguments)
                messages.append(
                    ToolMessage(
                        role="tool",
                        tool_call_id=call.id,
                        content=json.dumps(output, ensure_ascii=False),
                    )
                )

        self.messages = messages
        return None

    async def stream(self, message: str) -> AsyncGenerator[AgentEvent]:
        execution_id = str(uuid4())
        messages: list[Message] = [
            *self.messages,
            UserMessage(role="user", content=message),
        ]
        definitions = [tool.definition() for tool in self.tools.values()]

        yield ExecutionStarted(execution_id=execution_id)
        for _ in range(5):
            async for event in self.provider.stream(messages, definitions):
                match event:
                    case TextDelta():
                        yield event
                    case ModelStarted():
                        yield event
                    case ModelFailed():
                        yield ExecutionFailed(
                            execution_id=execution_id, error=event.error
                        )
                        return
                    case ModelCompleted():
                        messages.append(event.message)
                        calls = event.tool_calls
                        if not calls:
                            self.messages = messages
                            yield ExecutionFinished(
                                execution_id=execution_id, text=event.text
                            )
                            return
                        for call in calls:
                            name = call.name
                            tool = self.tools.get(name)
                            if tool is None:
                                yield ToolCallFailed(
                                    call_id=call.id, error=f"Tool not found: {name}"
                                )
                                yield ExecutionFailed(
                                    execution_id=execution_id,
                                    error=f"Tool not found: {name}",
                                )

                                return

                            arguments = call.arguments
                            yield ToolCallStarted(call=call)
                            try:
                                output = tool.execute(arguments)
                                result = json.dumps(output, ensure_ascii=False)
                            except Exception as e:
                                yield ToolCallFailed(call_id=call.id, error=str(e))
                                result = json.dumps({"error": str(e)}, ensure_ascii=False)
                            else:
                                yield ToolCallCompleted(call_id=call.id, result=result)
                            messages.append(
                                ToolMessage(
                                    role="tool",
                                    tool_call_id=call.id,
                                    content=result,
                                )
                            )

                        self.messages = messages
        yield ExecutionFailed(
            execution_id=execution_id,
            error="Execution limit reached",
        )

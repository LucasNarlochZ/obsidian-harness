from collections.abc import Mapping
import json
from time import monotonic
from typing import AsyncGenerator
from uuid import uuid4

from obsidian_harness.config import AgentSettings
from obsidian_harness.context_manager import ContextManager
from obsidian_harness.events import (
    AgentEvent,
    ExecutionFailed,
    ExecutionFinished,
    ExecutionStarted,
    ExecutionSummary,
    ModelCompleted,
    ModelFailed,
    ModelStarted,
    TextDelta,
    ToolCallCompleted,
    ToolCallFailed,
    ToolCallStarted,
)
from obsidian_harness.types.provider import Provider
from obsidian_harness.types.repository import SessionRepository

from .models import Message, ToolMessage, UserMessage
from .tools import RegisteredTool


class Agent:
    def __init__(
        self,
        provider: Provider,
        tools: Mapping[str, RegisteredTool],
        settings: AgentSettings,
        session_repository: SessionRepository,
        context_manager: ContextManager,
    ) -> None:
        self.provider = provider
        self.tools = tools
        self.settings = settings
        self.session_repository = session_repository
        self.context_manager = context_manager

    async def stream(
        self, session_id: str, message: str
    ) -> AsyncGenerator[AgentEvent, None]:
        execution_id = str(uuid4())
        started = monotonic()
        summary = ExecutionSummary()

        def finish_summary() -> ExecutionSummary:
            summary.duration_ms = int((monotonic() - started) * 1000)
            return summary.model_copy()

        await self.session_repository.append_message(
            session_id, UserMessage(role="user", content=message)
        )
        definitions = [tool.definition() for tool in self.tools.values()]

        yield ExecutionStarted(execution_id=execution_id)
        for _ in range(self.settings.max_turns_per_execution):
            messages: list[Message] = await self.context_manager.build_context(
                session_id
            )
            summary.model_calls += 1
            async for event in self.provider.stream(messages, definitions):
                match event:
                    case TextDelta():
                        yield event
                    case ModelStarted():
                        summary.model = event.model
                        yield event
                    case ModelFailed():
                        yield ExecutionFailed(
                            execution_id=execution_id,
                            error=event.error,
                            summary=finish_summary(),
                        )
                        return
                    case ModelCompleted():
                        summary.input_tokens += event.usage.input_tokens
                        summary.output_tokens += event.usage.output_tokens
                        await self.session_repository.append_message(
                            session_id, event.message
                        )
                        calls = event.tool_calls
                        if not calls:
                            yield ExecutionFinished(
                                execution_id=execution_id,
                                text=event.text,
                                summary=finish_summary(),
                            )
                            return
                        for call in calls:
                            summary.tool_calls += 1
                            name = call.name
                            tool = self.tools.get(name)
                            if tool is None:
                                summary.failed_tool_calls += 1
                                yield ToolCallFailed(
                                    call_id=call.id, error=f"Tool not found: {name}"
                                )
                                yield ExecutionFailed(
                                    execution_id=execution_id,
                                    error=f"Tool not found: {name}",
                                    summary=finish_summary(),
                                )

                                return

                            arguments = call.arguments
                            yield ToolCallStarted(call=call)
                            try:
                                output = tool.execute(arguments)
                                result = (
                                    output
                                    if isinstance(output, str)
                                    else json.dumps(output, ensure_ascii=False)
                                )
                            except Exception as e:
                                summary.failed_tool_calls += 1
                                yield ToolCallFailed(call_id=call.id, error=str(e))
                                result = json.dumps(
                                    {"error": str(e)}, ensure_ascii=False
                                )
                            else:
                                yield ToolCallCompleted(call_id=call.id, result=result)
                            tool_message = ToolMessage(
                                role="tool",
                                tool_call_id=call.id,
                                content=result,
                            )
                            await self.session_repository.append_message(
                                session_id, tool_message
                            )

        yield ExecutionFailed(
            execution_id=execution_id,
            error="Execution limit reached",
            summary=finish_summary(),
        )

    def get_context_size(self):
        return self.context_manager.get_context_size()

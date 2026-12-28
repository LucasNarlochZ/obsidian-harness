from dataclasses import dataclass
from obsidian_harness.models import Message, ToolMessage
from obsidian_harness.types.repository import SessionRepository


@dataclass
class ContextBudget:
    context_window_tokens: int = 128_000
    reserved_output_tokens: int = 8192
    used_tokens: int = 0

    @property
    def available_tokens(self) -> int:
        return (
            self.context_window_tokens - self.reserved_output_tokens - self.used_tokens
        )

    @property
    def utilization(self) -> float:
        return self.used_tokens / (
            self.context_window_tokens - self.reserved_output_tokens
        )


class ContextManager:
    def __init__(
        self,
        session_repository: SessionRepository,
        budget: ContextBudget,
        max_tool_output_tokens: int = 8192,
    ):
        self.session_repository = session_repository
        self.max_tool_output_tokens = max_tool_output_tokens
        self.budget = budget

    async def build_context(self, session_id: str) -> list[Message]:
        messages = await self.session_repository.list_messages(session_id)

        context: list[Message] = []

        for message in messages:
            if isinstance(message, ToolMessage):
                message = message.model_copy(
                    update={"content": self.truncate_tool_output(message.content)}
                )

            context.append(message)

        self.budget.used_tokens = self.estimate_tokens(context)

        return context

    def truncate_tool_output(self, output: str) -> str:
        if len(output) / 4 <= self.max_tool_output_tokens:
            return output

        marker = "\n[Output truncated]\n"
        budget = self.max_tool_output_tokens - len(marker)

        if budget < 2:
            raise ValueError("Character limit is too small")

        head = budget // 2
        tail = budget - head

        return output[:head] + marker + output[-tail:]

    def estimate_tokens(self, messages: list[Message]) -> int:
        return sum(
            (len(message.model_dump_json(exclude_none=True)) + 3) // 4
            for message in messages
        )

    def get_context_size(self):
        return self.budget.used_tokens

from dataclasses import dataclass
from obsidian_harness.config import AgentSettings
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
        settings: AgentSettings,
    ):
        self.session_repository = session_repository
        self.budget = budget
        self.settings = settings

    async def build_context(self, session_id: str) -> list[Message]:
        messages = await self.session_repository.list_messages(session_id)

        context: list[Message] = []

        for message in messages:
            if isinstance(message, ToolMessage):
                message = message.model_copy(
                    update={
                        "content": self.offload_tool_output(
                            session_id, message.tool_call_id, message.content
                        )
                    }
                )

            context.append(message)

        self.budget.used_tokens = self.estimate_tokens(context)

        return context

    def offload_tool_output(
        self, session_id: str, tool_call_id: str, output: str
    ) -> str:
        char_limit = self.settings.max_tool_output_tokens * 4
        if len(output) <= char_limit:
            return output

        output_dir = self.settings.tool_outputs_dir
        output_file = output_dir / f"{session_id}-{tool_call_id}.log"
        marker = (
            f"\n[Middle of output omitted. "
            f"The content before this marker is the original beginning. "
            f"The content after this marker is the original ending. "
            f"Full output: {output_file}. "
            f"Total lines: {len(output.splitlines())}. "
            f"Use read_file with line ranges if additional content is needed.]\n"
        )

        budget = char_limit - len(marker)
        if budget < 2:
            raise ValueError("Tool output limit is too small for the file reference")

        head = budget // 2
        tail = budget - head

        output_dir.mkdir(parents=True, exist_ok=True)
        try:
            with output_file.open("x", encoding="utf-8") as file:
                file.write(output)
        except FileExistsError:
            pass

        return output[:head] + marker + output[-tail:]

    def estimate_tokens(self, messages: list[Message]) -> int:
        return sum(
            (len(message.model_dump_json(exclude_none=True)) + 3) // 4
            for message in messages
        )

    def get_context_size(self):
        return self.budget.used_tokens

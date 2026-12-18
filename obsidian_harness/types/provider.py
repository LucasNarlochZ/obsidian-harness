from typing import Protocol, Sequence

from obsidian_harness.models import AssistantMessage, Message, ToolDefinition


class Provider(Protocol):
    def generate(
        self, messages: Sequence[Message], tools: Sequence[ToolDefinition]
    ) -> AssistantMessage: ...

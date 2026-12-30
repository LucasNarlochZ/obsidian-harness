from typing import AsyncGenerator, Protocol, Sequence

from obsidian_harness.events import ProviderEvent
from obsidian_harness.models import AssistantMessage, Message, ToolDefinition


class Provider(Protocol):
    def generate(
        self, messages: Sequence[Message], tools: Sequence[ToolDefinition]
    ) -> AssistantMessage: ...

    def stream(
        self, messages: Sequence[Message], tools: Sequence[ToolDefinition]
    ) -> AsyncGenerator[ProviderEvent, None]: ...

from collections.abc import Sequence
from typing import Protocol
from urllib.request import Request, urlopen, HTTPError

from pydantic import Field

from obsidian_harness.types.provider import Provider

from .models import AssistantMessage, ChatModel, Message, ToolDefinition


class ChatCompletionRequest(ChatModel):
    model: str
    messages: list[Message]
    tools: list[ToolDefinition]
    reasoning_effort: str | None = None


class ChatChoice(ChatModel):
    message: AssistantMessage


class ChatError(ChatModel):
    message: str


class ChatCompletion(ChatModel):
    choices: list[ChatChoice] = Field(default_factory=list)
    error: ChatError | None = None


class LLMProvider(Protocol):
    def generate(
        self, messages: Sequence[Message], tools: Sequence[ToolDefinition]
    ) -> AssistantMessage: ...


class OpenAICompatibleProvider(Provider):
    def __init__(
        self,
        api_key: str | None,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        *,
        reasoning_effort: str | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.url = f"{base_url.rstrip('/')}/chat/completions"
        self.reasoning_effort = reasoning_effort

    def generate(
        self, messages: Sequence[Message], tools: Sequence[ToolDefinition]
    ) -> AssistantMessage:
        payload = ChatCompletionRequest(
            model=self.model, messages=list(messages), tools=list(tools)
        )
        if self.reasoning_effort is not None:
            payload.reasoning_effort = self.reasoning_effort
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(
            self.url,
            data=payload.model_dump_json(exclude_unset=True).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(request, timeout=60) as response:
                completion = ChatCompletion.model_validate_json(response.read())
        except HTTPError as e:
            print(e.read().decode("utf-8"))
            raise
        if completion.error is not None:
            raise RuntimeError(completion.error.message)
        if completion.choices:
            return completion.choices[0].message
        return AssistantMessage(role="assistant", content=None)

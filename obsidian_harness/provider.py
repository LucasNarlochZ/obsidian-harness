from collections.abc import Sequence
from typing import Protocol
from urllib.request import Request, urlopen, HTTPError

from pydantic import Field, JsonValue

from obsidian_harness.types.provider import Provider

from .models import (
    AssistantMessage,
    ChatModel,
    FunctionCall,
    Message,
    ToolCall,
    ToolDefinition,
)


class ResponseRequest(ChatModel):
    model: str
    input: list[dict[str, JsonValue]]
    tools: list[dict[str, JsonValue]]
    store: bool = False
    include: list[str] = Field(default_factory=lambda: ["reasoning.encrypted_content"])
    reasoning: dict[str, str] | None = None


class ResponseError(ChatModel):
    message: str


class Response(ChatModel):
    status: str
    output: list[dict[str, JsonValue]] = Field(default_factory=list)
    error: ResponseError | None = None


def response_input(messages: Sequence[Message]) -> list[dict[str, JsonValue]]:
    items: list[dict[str, JsonValue]] = []
    for message in messages:
        if message.role in ("system", "user"):
            items.append({"role": message.role, "content": message.content})
        elif message.role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message.tool_call_id,
                    "output": message.content,
                }
            )
        elif isinstance(message, AssistantMessage) and message.output_items is not None:
            items.extend(message.output_items)
        elif isinstance(message, AssistantMessage):
            if message.content is not None:
                items.append({"role": "assistant", "content": message.content})
            for call in message.tool_calls or []:
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call.id,
                        "name": call.function.name,
                        "arguments": call.function.arguments,
                    }
                )
    return items


def assistant_message(response: Response) -> AssistantMessage:
    if response.error is not None:
        raise RuntimeError(response.error.message)
    if response.status != "completed":
        raise RuntimeError(f"Response status: {response.status}")

    text: list[str] = []
    calls: list[ToolCall] = []
    for item in response.output:
        if item.get("type") == "message":
            content = item.get("content", [])
            if not isinstance(content, list):
                raise ValueError("Invalid response message content")
            for part in content:
                if isinstance(part, dict) and part.get("type") == "output_text":
                    value = part.get("text")
                    if isinstance(value, str):
                        text.append(value)
        elif item.get("type") == "function_call":
            call_id = item.get("call_id")
            name = item.get("name")
            arguments = item.get("arguments")
            if not all(isinstance(value, str) for value in (call_id, name, arguments)):
                raise ValueError("Invalid response function call")
            assert isinstance(call_id, str)
            assert isinstance(name, str)
            assert isinstance(arguments, str)
            calls.append(
                ToolCall(
                    id=call_id,
                    type="function",
                    function=FunctionCall(name=name, arguments=arguments),
                )
            )
    return AssistantMessage(
        role="assistant",
        content="".join(text) if text else None,
        tool_calls=calls or None,
        output_items=response.output,
    )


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
        self.url = f"{base_url.rstrip('/')}/responses"
        self.reasoning_effort = reasoning_effort

    def generate(
        self, messages: Sequence[Message], tools: Sequence[ToolDefinition]
    ) -> AssistantMessage:
        payload = ResponseRequest(
            model=self.model,
            input=response_input(messages),
            tools=[
                {
                    "type": "function",
                    "name": tool.function.name,
                    "description": tool.function.description,
                    "parameters": tool.function.parameters,
                    "strict": False,
                }
                for tool in tools
            ],
        )
        if self.reasoning_effort is not None:
            payload.reasoning = {"effort": self.reasoning_effort}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(
            self.url,
            data=payload.model_dump_json(exclude_none=True).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(request, timeout=60) as response:
                result = Response.model_validate_json(response.read())
        except HTTPError as e:
            print(e.read().decode("utf-8"))
            raise
        return assistant_message(result)

from collections.abc import Sequence
from typing import AsyncGenerator, Protocol

from openai import AsyncOpenAI, OpenAI

from pydantic import Field, JsonValue

from obsidian_harness.events import (
    ModelCompleted,
    ModelFailed,
    ModelStarted,
    ProviderEvent,
    TextDelta,
    TokenUsage,
    ToolCall as ToolCallEvent,
)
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


class OpenAICompatibleProvider(Provider):
    def __init__(
        self,
        api_key: str | None,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        *,
        reasoning_effort: str | None = None,
    ) -> None:
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.api_key = api_key
        self.base_url = base_url

    def _payload(
        self, messages: Sequence[Message], tools: Sequence[ToolDefinition]
    ) -> dict:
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
            reasoning={"effort": self.reasoning_effort}
            if self.reasoning_effort
            else None,
        )
        return payload.model_dump(exclude_none=True)

    def generate(
        self, messages: Sequence[Message], tools: Sequence[ToolDefinition]
    ) -> AssistantMessage:
        with OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=60.0,
            max_retries=0,
            _enforce_credentials=False,
        ) as client:
            result = client.responses.create(**self._payload(messages, tools))
        return assistant_message(
            Response.model_validate(result.model_dump(exclude_unset=True))
        )

    async def stream(
        self, messages: Sequence[Message], tools: Sequence[ToolDefinition]
    ) -> AsyncGenerator[ProviderEvent, None]:
        yield ModelStarted(model=self.model)
        try:
            async with AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=60.0,
                max_retries=0,
                _enforce_credentials=False,
            ) as client:
                stream = await client.responses.create(
                    **self._payload(messages, tools), stream=True
                )
                async with stream:
                    async for event in stream:
                        if event.type == "response.output_text.delta":
                            yield TextDelta(content=event.delta)
                        elif event.type == "response.completed":
                            response = event.response
                            message = assistant_message(
                                Response.model_validate(
                                    response.model_dump(exclude_unset=True)
                                )
                            )
                            usage = response.usage
                            yield ModelCompleted(
                                text=message.content or "",
                                tool_calls=[
                                    ToolCallEvent(
                                        id=call.id,
                                        name=call.function.name,
                                        arguments=call.function.arguments,
                                    )
                                    for call in message.tool_calls or []
                                ],
                                message=message,
                                usage=TokenUsage(
                                    input_tokens=usage.input_tokens if usage else 0,
                                    output_tokens=usage.output_tokens if usage else 0,
                                    cached_tokens=(
                                        usage.input_tokens_details.cached_tokens
                                        if usage and usage.input_tokens_details
                                        else 0
                                    ),
                                ),
                            )
                        elif (
                            event.type == "response.failed"
                            or event.type == "response.incomplete"
                        ):
                            response = event.response
                            error = response.error
                            yield ModelFailed(
                                error=error.message
                                if error
                                else f"Response status: {response.status}"
                            )
                        elif event.type == "error":
                            yield ModelFailed(error=event.message)
        except Exception as error:
            yield ModelFailed(error=str(error))

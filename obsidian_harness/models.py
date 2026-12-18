from typing import Annotated, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, JsonValue


class ChatModel(BaseModel):
    model_config = ConfigDict(strict=True)


class SystemMessage(ChatModel):
    role: Literal["system"]
    content: str


class UserMessage(ChatModel):
    role: Literal["user"]
    content: str


class FunctionCall(ChatModel):
    name: str
    arguments: str


class ToolCall(ChatModel):
    id: str
    type: Literal["function"]
    function: FunctionCall


class AssistantMessage(ChatModel):
    role: Literal["assistant"]
    content: str | None = None
    tool_calls: list[ToolCall] | None = None
    reasoning: str | None = None
    reasoning_details: list[dict[str, JsonValue]] | None = None
    output_items: list[dict[str, JsonValue]] | None = None


class ToolMessage(ChatModel):
    role: Literal["tool"]
    tool_call_id: str
    content: str


Message: TypeAlias = Annotated[
    SystemMessage | UserMessage | AssistantMessage | ToolMessage, Field(discriminator="role")
]


class FunctionDefinition(ChatModel):
    name: str
    description: str
    parameters: dict[str, JsonValue]


class ToolDefinition(ChatModel):
    type: Literal["function"]
    function: FunctionDefinition

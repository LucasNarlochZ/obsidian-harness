from typing import Annotated, Literal

from pydantic import BaseModel, Field

from obsidian_harness.models import Message


class TextDelta(BaseModel):
    type: Literal["text_delta"] = "text_delta"
    content: str


class TokenUsage(BaseModel):
    input_tokens: int
    output_tokens: int
    cached_tokens: int = 0


class ToolCall(BaseModel):
    type: Literal["tool_call"] = "tool_call"
    id: str
    name: str
    arguments: str


class ModelStarted(BaseModel):
    type: Literal["model_started"] = "model_started"
    model: str


class ModelCompleted(BaseModel):
    type: Literal["model_completed"] = "model_completed"
    text: str
    tool_calls: list[ToolCall]
    usage: TokenUsage
    message: Message


class ModelFailed(BaseModel):
    type: Literal["model_failed"] = "model_failed"
    error: str


ProviderEvent = Annotated[
    ModelStarted | TextDelta | ModelCompleted | ModelFailed,
    Field(discriminator="type"),
]


class ExecutionStarted(BaseModel):
    type: Literal["execution_started"] = "execution_started"
    execution_id: str


class ExecutionFailed(BaseModel):
    type: Literal["execution_failed"] = "execution_failed"
    execution_id: str
    error: str


class ExecutionFinished(BaseModel):
    type: Literal["execution_started"] = "execution_started"
    execution_id: str
    text: str


class ToolCallStarted(BaseModel):
    type: Literal["tool_call_started"] = "tool_call_started"
    call: ToolCall


class ToolCallFailed(BaseModel):
    type: Literal["tool_call_failed"] = "tool_call_failed"
    call_id: str
    error: str


class ToolCallCompleted(BaseModel):
    type: Literal["tool_call_completed"] = "tool_call_completed"
    call_id: str
    result: str


AgentEvent = Annotated[
    TextDelta
    | ExecutionFailed
    | ExecutionFinished
    | ExecutionStarted
    | ToolCallStarted
    | ToolCallCompleted
    | ToolCallFailed
    | ModelStarted
    | ModelCompleted,
    Field(discriminator="type"),
]

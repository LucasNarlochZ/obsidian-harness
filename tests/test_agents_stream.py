import json
from unittest.mock import Mock

import pytest

pytestmark = pytest.mark.unit


from obsidian_harness.agent import Agent
from obsidian_harness.config import AgentSettings
from obsidian_harness.context_manager import ContextBudget, ContextManager
from obsidian_harness.in_memory_session_repository import InMemorySessionRepository
from obsidian_harness.events import (
    ExecutionFailed,
    ExecutionFinished,
    ExecutionStarted,
    ModelCompleted,
    ModelFailed,
    ModelStarted,
    TextDelta,
    TokenUsage,
    ToolCall,
    ToolCallCompleted,
    ToolCallFailed,
    ToolCallStarted,
)
from obsidian_harness.models import AssistantMessage, ToolMessage, UserMessage
from obsidian_harness.tools import ReadFileArguments, Tool


def completed(text="", calls=None):
    return ModelCompleted(
        text=text,
        tool_calls=calls or [],
        usage=TokenUsage(input_tokens=1, output_tokens=1),
        message=AssistantMessage(role="assistant", content=text),
    )


def make_provider(*event_sequences):
    sequences = iter(event_sequences)
    calls = []

    async def stream(messages, tools):
        calls.append((list(messages), list(tools)))
        for event in next(sequences):
            yield event

    provider = Mock()
    provider.stream.side_effect = stream
    return provider, calls


async def collect(agent):
    session_id = await agent.session_repository.create_session()
    return [event async for event in agent.stream(session_id, "Read my note")]


def make_agent(provider, tools):
    repository = InMemorySessionRepository()
    settings = AgentSettings()
    return Agent(provider, tools, settings, repository, ContextManager(repository, ContextBudget(), settings))


@pytest.mark.asyncio
async def test_stream_forwards_model_events_and_finishes_execution():
    started = ModelStarted(model="test-model")
    deltas = [TextDelta(content="Hello"), TextDelta(content=" world")]
    provider, calls = make_provider([started, *deltas, completed("Hello world")])
    agent = make_agent(provider, {})

    events = await collect(agent)

    assert isinstance(events[0], ExecutionStarted)
    assert events[1:4] == [started, *deltas]
    assert events[4] == ExecutionFinished(
        execution_id=events[0].execution_id, text="Hello world", summary=events[4].summary
    )
    assert len(events) == 5
    assert calls[0][0][-1] == UserMessage(role="user", content="Read my note")
    assert calls[0][1] == []
    session_id = (await agent.session_repository.list_sessions())[0].id
    assert await agent.session_repository.list_messages(session_id) == [
        *calls[0][0], completed("Hello world").message
    ]


@pytest.mark.asyncio
async def test_stream_executes_tool_and_sends_result_to_provider():
    handler = Mock(return_value="note contents")
    tool = Tool(
        name="read_file",
        description="Read a file",
        parameters=ReadFileArguments,
        handler=handler,
    )
    call = ToolCall(id="call-1", name="read_file", arguments='{"path":"note.md"}')
    request = completed(calls=[call])
    provider, calls = make_provider([request], [completed("Done")])
    agent = make_agent(provider, {"read_file": tool})

    events = await collect(agent)

    handler.assert_called_once_with(ReadFileArguments(path="note.md"))
    assert events[1:3] == [
        ToolCallStarted(call=call),
        ToolCallCompleted(call_id="call-1", result="note contents"),
    ]
    assert events[3] == ExecutionFinished(
        execution_id=events[0].execution_id, text="Done", summary=events[-1].summary
    )
    assert calls[1][0] == [
        *calls[0][0],
        request.message,
        ToolMessage(
            role="tool", tool_call_id="call-1", content="note contents"
        ),
    ]
    assert calls[0][1] == calls[1][1] == [tool.definition()]


@pytest.mark.asyncio
async def test_stream_translates_model_failure_to_execution_failure():
    provider, _ = make_provider([ModelFailed(error="provider unavailable")])
    events = await collect(make_agent(provider, {}))

    assert len(events) == 2
    assert events[1] == ExecutionFailed(
        execution_id=events[0].execution_id, error="provider unavailable", summary=events[-1].summary
    )


@pytest.mark.asyncio
async def test_stream_reports_unknown_tool_and_stops():
    call = ToolCall(id="missing-1", name="missing", arguments="{}")
    provider, calls = make_provider([completed(calls=[call])])
    events = await collect(make_agent(provider, {}))

    assert events[1:] == [
        ToolCallFailed(call_id="missing-1", error="Tool not found: missing"),
        ExecutionFailed(
            execution_id=events[0].execution_id, error="Tool not found: missing", summary=events[-1].summary
        ),
    ]
    assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", ["{", "{}", '{"path": 42}'])
async def test_stream_reports_invalid_tool_arguments_to_model(arguments):
    handler = Mock()
    tool = Tool("read_file", "Read a file", ReadFileArguments, handler)
    call = ToolCall(id="invalid-1", name="read_file", arguments=arguments)
    request = completed(calls=[call])
    provider, calls = make_provider(
        [request], [completed("Please provide a valid path")]
    )

    events = await collect(make_agent(provider, {"read_file": tool}))

    handler.assert_not_called()
    assert events[1] == ToolCallStarted(call=call)
    assert isinstance(events[2], ToolCallFailed)
    assert events[2].call_id == call.id
    assert events[2].error
    assert events[3] == ExecutionFinished(
        execution_id=events[0].execution_id, text="Please provide a valid path", summary=events[3].summary
    )
    assert calls[1][0][-1] == ToolMessage(
        role="tool",
        tool_call_id=call.id,
        content=json.dumps({"error": events[2].error}, ensure_ascii=False),
    )


@pytest.mark.asyncio
async def test_stream_reports_tool_execution_failure_to_model():
    handler = Mock(side_effect=PermissionError("Permission denied"))
    tool = Tool("read_file", "Read a file", ReadFileArguments, handler)
    call = ToolCall(id="failed-1", name="read_file", arguments='{"path":"note.md"}')
    provider, calls = make_provider(
        [completed(calls=[call])], [completed("Access denied")]
    )

    events = await collect(make_agent(provider, {"read_file": tool}))

    handler.assert_called_once_with(ReadFileArguments(path="note.md"))
    assert events[1:] == [
        ToolCallStarted(call=call),
        ToolCallFailed(call_id=call.id, error="Permission denied"),
        ExecutionFinished(execution_id=events[0].execution_id, text="Access denied", summary=events[-1].summary),
    ]
    assert calls[1][0][-1] == ToolMessage(
        role="tool", tool_call_id=call.id, content='{"error": "Permission denied"}'
    )


@pytest.mark.asyncio
async def test_stream_can_retry_after_invalid_arguments():
    handler = Mock(return_value="note contents")
    tool = Tool("read_file", "Read a file", ReadFileArguments, handler)
    invalid = ToolCall(id="invalid", name="read_file", arguments="{}")
    retry = ToolCall(id="retry", name="read_file", arguments='{"path":"note.md"}')
    provider, calls = make_provider(
        [completed(calls=[invalid])],
        [completed(calls=[retry])],
        [completed("Done")],
    )

    events = await collect(make_agent(provider, {"read_file": tool}))

    handler.assert_called_once_with(ReadFileArguments(path="note.md"))
    assert isinstance(events[2], ToolCallFailed)
    assert events[3:5] == [
        ToolCallStarted(call=retry),
        ToolCallCompleted(call_id=retry.id, result="note contents"),
    ]
    assert events[5] == ExecutionFinished(
        execution_id=events[0].execution_id, text="Done", summary=events[-1].summary
    )
    assert calls[2][0][-1] == ToolMessage(
        role="tool", tool_call_id=retry.id, content="note contents"
    )


@pytest.mark.asyncio
async def test_execution_summary_aggregates_usage_and_failed_tools():
    handler = Mock(side_effect=ValueError("failed"))
    tool = Tool("read_file", "Read a file", ReadFileArguments, handler)
    call = ToolCall(id="1", name="read_file", arguments='{"path":"note.md"}')
    provider, _ = make_provider(
        [ModelStarted(model="test-model"), completed(calls=[call])],
        [ModelStarted(model="test-model"), completed("Done")],
    )
    events = await collect(make_agent(provider, {"read_file": tool}))
    summary = events[-1].summary
    assert summary.model == "test-model"
    assert (summary.input_tokens, summary.output_tokens) == (2, 2)
    assert (summary.model_calls, summary.tool_calls, summary.failed_tool_calls) == (2, 1, 1)
    assert summary.duration_ms >= 0


@pytest.mark.asyncio
async def test_failed_execution_includes_summary():
    provider, _ = make_provider([ModelStarted(model="test-model"), ModelFailed(error="offline")])
    events = await collect(make_agent(provider, {}))
    assert isinstance(events[-1], ExecutionFailed)
    assert events[-1].summary.model == "test-model"
    assert events[-1].summary.model_calls == 1
    assert events[-1].summary.duration_ms >= 0


@pytest.mark.asyncio
async def test_stream_respects_max_turns_environment(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MAX_TURNS_PER_EXECUTION", "2")
    call = ToolCall(id="1", name="read_file", arguments='{"path":"note.md"}')
    provider, calls = make_provider(*[[completed(calls=[call])] for _ in range(3)])
    tool = Tool("read_file", "Read a file", ReadFileArguments, Mock(return_value="note"))
    events = await collect(make_agent(provider, {"read_file": tool}))
    assert len(calls) == 2
    assert isinstance(events[-1], ExecutionFailed)
    assert events[-1].summary.model_calls == 2

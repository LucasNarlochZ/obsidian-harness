import json

import pytest

from obsidian_harness.events import ExecutionSummary
from evals.records import append_record


def test_append_record_preserves_previous_executions(tmp_path):
    path = tmp_path / "results.jsonl"
    summary = ExecutionSummary(model="model-a", input_tokens=5, model_calls=2)
    append_record(path, "first", "abc1234", True, summary, [])
    append_record(path, "second", "abc1234", False, summary, [])
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [record["case"] for record in records] == ["first", "second"]
    assert records[0] == {
        "case": "first", "model": "model-a", "git_commit": "abc1234",
        "success": True, "input_tokens": 5, "output_tokens": 0,
        "tool_calls": 0, "failed_tool_calls": 0, "model_calls": 2,
        "duration_ms": 0,
        "trace": [],
    }
    assert records[1]["success"] is False


@pytest.mark.asyncio
async def test_trace_records_ordered_events_and_final_response(tmp_path):
    from obsidian_harness.events import (
        ExecutionFinished, ExecutionStarted, ModelStarted, TextDelta,
        ToolCall, ToolCallCompleted, ToolCallStarted,
    )
    from evals.records import trace_stream

    call = ToolCall(id="call-1", name="read_file", arguments='{"path":"note.md"}')
    events = [
        ExecutionStarted(execution_id="run-1"), ModelStarted(model="model-a"),
        ToolCallStarted(call=call), ToolCallCompleted(call_id="call-1", result='"note"'),
        TextDelta(content="Done"),
        ExecutionFinished(execution_id="run-1", text="Done"),
    ]

    async def stream(message):
        for event in events:
            yield event

    trace = []
    received = [event async for event in trace_stream(stream("Read note"), "Read note", trace)]
    assert received == events
    assert [event["type"] for event in trace] == [
        "input", "execution_started", "model_started", "tool_call_started",
        "tool_call_completed", "execution_finished",
    ]
    assert trace[0]["text"] == "Read note"
    assert trace[3]["call"]["name"] == "read_file"
    assert trace[3]["call"]["arguments"] == '{"path":"note.md"}'
    assert trace[4]["result"] == '"note"'
    assert trace[-1]["text"] == "Done"

    path = tmp_path / "results.jsonl"
    append_record(path, "case", "abc1234", True, events[-1].summary, trace)
    assert json.loads(path.read_text())["trace"] == trace


@pytest.mark.asyncio
async def test_trace_preserves_tool_and_execution_errors():
    from obsidian_harness.events import ExecutionFailed, ToolCallFailed
    from evals.records import trace_stream

    events = [ToolCallFailed(call_id="1", error="unavailable"),
              ExecutionFailed(execution_id="run-1", error="stopped")]

    async def stream():
        for event in events:
            yield event

    trace = []
    assert [event async for event in trace_stream(stream(), "prompt", trace)] == events
    assert trace[1]["error"] == "unavailable"
    assert trace[-1]["error"] == "stopped"

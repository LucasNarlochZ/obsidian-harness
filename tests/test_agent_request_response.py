import json

import pytest

pytestmark = pytest.mark.unit

from conftest import DIRECTORY_CONTENT, FILE_CONTENT, SYSTEM, USER, ProviderCall
from obsidian_harness.models import (
    AssistantMessage,
    FunctionCall,
    ToolCall,
    ToolMessage,
)
from obsidian_harness.tools import ReadFileArguments


def assistant(content: str) -> AssistantMessage:
    return AssistantMessage(
        role="assistant",
        content=content,
    )


def tool_call(
    name: str,
    call_id: str = "1",
    **arguments,
) -> ToolCall:
    return ToolCall(
        id=call_id,
        type="function",
        function=FunctionCall(
            name=name,
            arguments=json.dumps(arguments),
        ),
    )


def assistant_with_tools(*calls: ToolCall) -> AssistantMessage:
    return AssistantMessage(
        role="assistant",
        tool_calls=list(calls),
    )


def tool_result(call_id: str, content) -> ToolMessage:
    return ToolMessage(
        role="tool",
        tool_call_id=call_id,
        content=json.dumps(content),
    )


def test_agent_without_tool_calls(make_agent):
    ctx = make_agent(assistant("Hello"))

    ctx.send()

    assert ctx.provider.calls == [
        ProviderCall(
            messages=[SYSTEM, USER],
            tools=ctx.definitions,
        )
    ]

    ctx.read_file.assert_not_called()
    ctx.list_directory.assert_not_called()


def test_agent_call_one_tool(make_agent):
    request = assistant_with_tools(tool_call("read_file", path="/proc"))

    ctx = make_agent(
        request,
        assistant("Done"),
    )

    ctx.send()

    assert ctx.provider.calls == [
        ProviderCall(
            messages=[SYSTEM, USER],
            tools=ctx.definitions,
        ),
        ProviderCall(
            messages=[
                SYSTEM,
                USER,
                request,
                tool_result("1", FILE_CONTENT),
            ],
            tools=ctx.definitions,
        ),
    ]

    ctx.read_file.assert_called_once()
    ctx.list_directory.assert_not_called()


def test_agent_call_multiple_tools(make_agent):
    request = assistant_with_tools(
        tool_call("read_file", call_id="1", path="/proc"),
        tool_call("list_directory", call_id="2", path="/proc"),
    )

    ctx = make_agent(
        request,
        assistant("Done"),
    )

    ctx.send()

    assert ctx.provider.call_count == 2

    assert ctx.provider.last_messages == [
        SYSTEM,
        USER,
        request,
        tool_result("1", FILE_CONTENT),
        tool_result("2", DIRECTORY_CONTENT),
    ]

    ctx.read_file.assert_called_once()
    ctx.list_directory.assert_called_once()


def test_agent_sequential_tool_calls(make_agent):
    first_request = assistant_with_tools(
        tool_call("list_directory", call_id="1", path="/proc")
    )

    second_request = assistant_with_tools(
        tool_call("read_file", call_id="2", path="/proc/file")
    )

    ctx = make_agent(
        first_request,
        second_request,
        assistant("Done"),
    )

    ctx.send()

    assert ctx.provider.call_count == 3

    assert ctx.provider.calls[1].messages == [
        SYSTEM,
        USER,
        first_request,
        tool_result("1", DIRECTORY_CONTENT),
    ]

    assert ctx.provider.last_messages == [
        SYSTEM,
        USER,
        first_request,
        tool_result("1", DIRECTORY_CONTENT),
        second_request,
        tool_result("2", FILE_CONTENT),
    ]

    ctx.list_directory.assert_called_once()
    ctx.read_file.assert_called_once()


def test_agent_call_same_tool_multiple_times(make_agent):
    request = assistant_with_tools(
        tool_call("read_file", call_id="1", path="/first"),
        tool_call("read_file", call_id="2", path="/second"),
    )

    ctx = make_agent(
        request,
        assistant("Done"),
    )

    ctx.read_file.side_effect = [
        "First file",
        "Second file",
    ]

    ctx.send()

    assert ctx.read_file.call_count == 2

    assert ctx.provider.last_messages == [
        SYSTEM,
        USER,
        request,
        tool_result("1", "First file"),
        tool_result("2", "Second file"),
    ]


def test_agent_passes_tool_arguments(make_agent):
    request = assistant_with_tools(tool_call("read_file", path="/notes/test.md"))

    ctx = make_agent(
        request,
        assistant("Done"),
    )

    ctx.send()

    ctx.read_file.assert_called_once_with(ReadFileArguments(path="/notes/test.md"))


def test_agent_preserves_tool_call_id(make_agent):
    request = assistant_with_tools(
        tool_call(
            "read_file",
            call_id="call_abc123",
            path="/proc",
        )
    )

    ctx = make_agent(
        request,
        assistant("Done"),
    )

    ctx.send()

    assert ctx.provider.last_messages[-1] == tool_result(
        "call_abc123",
        FILE_CONTENT,
    )


def test_agent_exposes_tools_on_every_iteration(make_agent):
    first_request = assistant_with_tools(
        tool_call("read_file", call_id="1", path="/proc")
    )

    second_request = assistant_with_tools(
        tool_call("list_directory", call_id="2", path="/proc")
    )

    ctx = make_agent(
        first_request,
        second_request,
        assistant("Done"),
    )

    ctx.send()

    assert ctx.provider.call_count == 3

    for call in ctx.provider.calls:
        assert call.tools == ctx.definitions


@pytest.mark.parametrize(
    "result",
    [
        "plain text",
        "",
        42,
        True,
        False,
        None,
        [],
        {},
        ["first", "second"],
        {"name": "example", "nested": {"value": 42}},
    ],
)
def test_agent_serializes_tool_result(make_agent, result):
    request = assistant_with_tools(tool_call("read_file", path="/proc"))

    ctx = make_agent(
        request,
        assistant("Done"),
    )

    ctx.read_file.return_value = result

    ctx.send()

    assert ctx.provider.last_messages[-1] == tool_result(
        "1",
        result,
    )


def test_send_message_respects_max_turns_environment(make_agent, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MAX_TURNS_PER_EXECUTION", "2")
    request = assistant_with_tools(tool_call("read_file", path="note.md"))
    ctx = make_agent(request, request, assistant("Too late"))
    assert ctx.send() is None
    assert ctx.provider.call_count == 2

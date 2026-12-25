from unittest.mock import MagicMock, patch

import pytest

pytestmark = pytest.mark.unit


from obsidian_harness.models import (
    AssistantMessage,
    FunctionCall,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from obsidian_harness.provider import OpenAICompatibleProvider
from obsidian_harness.tools import READ_FILE


def sdk_response(body):
    response = MagicMock()
    response.model_dump.return_value = body
    return response


def test_provider_sends_responses_request_and_reads_text():
    provider = OpenAICompatibleProvider(
        "secret", "test-model", "https://example.com/v1"
    )
    body = {
        "status": "completed",
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "Hello"},
                    {"type": "output_text", "text": " there"},
                ],
            },
        ],
    }
    with patch("obsidian_harness.provider.OpenAI") as client:
        send = client.return_value.__enter__.return_value.responses.create
        send.return_value = sdk_response(body)
        result = provider.generate(
            [
                SystemMessage(role="system", content="Help"),
                UserMessage(role="user", content="Hi"),
            ],
            [READ_FILE.definition()],
        )

    payload = send.call_args.kwargs
    assert client.call_args.kwargs["base_url"] == "https://example.com/v1"
    assert client.call_args.kwargs["api_key"] == "secret"
    assert payload == {
        "model": "test-model",
        "input": [
            {"role": "system", "content": "Help"},
            {"role": "user", "content": "Hi"},
        ],
        "tools": [
            {
                "type": "function",
                "name": "read_file",
                "description": "Reads the contents of a file",
                "parameters": READ_FILE.definition().function.parameters,
                "strict": False,
            }
        ],
        "store": False,
        "include": ["reasoning.encrypted_content"],
    }
    assert result.content == "Hello there"
    assert result.output_items == body["output"]


def test_provider_replays_output_and_tool_result():
    provider = OpenAICompatibleProvider(None, "test-model", "http://localhost:11434/v1")
    output = [
        {"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque"},
        {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "read_file",
            "arguments": '{"path":"note.md"}',
        },
    ]
    first = {"status": "completed", "output": output}
    second = {
        "status": "completed",
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Summary"}],
            },
        ],
    }
    with patch("obsidian_harness.provider.OpenAI") as client:
        send = client.return_value.__enter__.return_value.responses.create
        send.side_effect = [sdk_response(first), sdk_response(second)]
        result = provider.generate([UserMessage(role="user", content="Read it")], [])
        assert result.tool_calls == [
            ToolCall(
                id="call_1",
                type="function",
                function=FunctionCall(name="read_file", arguments='{"path":"note.md"}'),
            )
        ]
        followup = provider.generate(
            [
                UserMessage(role="user", content="Read it"),
                result,
                ToolMessage(role="tool", tool_call_id="call_1", content='"contents"'),
            ],
            [],
        )

    payload = send.call_args_list[1].kwargs
    assert payload["input"] == [
        {"role": "user", "content": "Read it"},
        *output,
        {"type": "function_call_output", "call_id": "call_1", "output": '"contents"'},
    ]
    assert followup.content == "Summary"


def test_provider_rejects_incomplete_response():
    provider = OpenAICompatibleProvider(None, "test-model")
    with patch("obsidian_harness.provider.OpenAI") as client:
        client.return_value.__enter__.return_value.responses.create.return_value = (
            sdk_response({"status": "incomplete", "output": []})
        )
        with pytest.raises(RuntimeError, match="Response status: incomplete"):
            provider.generate([UserMessage(role="user", content="Hi")], [])


def test_provider_streams_text_and_completion():
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    provider = OpenAICompatibleProvider("secret", "test-model")
    body = {
        "status": "completed",
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": "Hello"}]},
        ],
    }
    response = sdk_response(body)
    response.usage = SimpleNamespace(
        input_tokens=3,
        output_tokens=1,
        input_tokens_details=SimpleNamespace(cached_tokens=2),
    )
    events = [
        SimpleNamespace(type="response.output_text.delta", delta="Hello"),
        SimpleNamespace(type="response.completed", response=response),
    ]
    stream = MagicMock()
    stream.__aenter__ = AsyncMock(return_value=stream)
    stream.__aexit__ = AsyncMock(return_value=None)
    stream.__aiter__.return_value = events
    client = MagicMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=None)
    client.responses.create = AsyncMock(return_value=stream)
    with patch("obsidian_harness.provider.AsyncOpenAI", return_value=client):
        result = asyncio.run(collect_stream(provider))

    assert [event.type for event in result] == [
        "model_started",
        "text_delta",
        "model_completed",
    ]
    assert result[1].content == "Hello"
    assert result[2].text == "Hello"
    assert result[2].usage.cached_tokens == 2
    assert client.responses.create.call_args.kwargs["stream"] is True


async def collect_stream(provider):
    return [
        event
        async for event in provider.stream([UserMessage(role="user", content="Hi")], [])
    ]

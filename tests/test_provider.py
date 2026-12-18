import json
from unittest.mock import patch

import pytest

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


class FakeHTTPResponse:
    def __init__(self, body):
        self.body = json.dumps(body).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def read(self):
        return self.body


def test_provider_sends_responses_request_and_reads_text():
    provider = OpenAICompatibleProvider("secret", "test-model", "https://example.com/v1")
    body = {
        "status": "completed",
        "output": [
            {"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": "Hello"},
                {"type": "output_text", "text": " there"},
            ]},
        ],
    }
    with patch("obsidian_harness.provider.urlopen", return_value=FakeHTTPResponse(body)) as send:
        result = provider.generate(
            [SystemMessage(role="system", content="Help"), UserMessage(role="user", content="Hi")],
            [READ_FILE.definition()],
        )

    request = send.call_args.args[0]
    payload = json.loads(request.data)
    assert request.full_url == "https://example.com/v1/responses"
    assert request.get_header("Authorization") == "Bearer secret"
    assert payload == {
        "model": "test-model",
        "input": [{"role": "system", "content": "Help"}, {"role": "user", "content": "Hi"}],
        "tools": [{
            "type": "function",
            "name": "read_file",
            "description": "Reads the contents of a file",
            "parameters": READ_FILE.definition().function.parameters,
            "strict": False,
        }],
        "store": False,
        "include": ["reasoning.encrypted_content"],
    }
    assert result.content == "Hello there"
    assert result.output_items == body["output"]


def test_provider_replays_output_and_tool_result():
    provider = OpenAICompatibleProvider(None, "test-model", "http://localhost:11434/v1")
    output = [
        {"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque"},
        {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "read_file", "arguments": '{"path":"note.md"}'},
    ]
    first = {"status": "completed", "output": output}
    second = {"status": "completed", "output": [
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Summary"}]},
    ]}
    with patch("obsidian_harness.provider.urlopen", side_effect=[FakeHTTPResponse(first), FakeHTTPResponse(second)]) as send:
        result = provider.generate([UserMessage(role="user", content="Read it")], [])
        assert result.tool_calls == [ToolCall(id="call_1", type="function", function=FunctionCall(name="read_file", arguments='{"path":"note.md"}'))]
        followup = provider.generate([
            UserMessage(role="user", content="Read it"),
            result,
            ToolMessage(role="tool", tool_call_id="call_1", content='"contents"'),
        ], [])

    payload = json.loads(send.call_args_list[1].args[0].data)
    assert payload["input"] == [
        {"role": "user", "content": "Read it"},
        *output,
        {"type": "function_call_output", "call_id": "call_1", "output": '"contents"'},
    ]
    assert followup.content == "Summary"


def test_provider_rejects_incomplete_response():
    provider = OpenAICompatibleProvider(None, "test-model")
    with patch("obsidian_harness.provider.urlopen", return_value=FakeHTTPResponse({"status": "incomplete", "output": []})):
        with pytest.raises(RuntimeError, match="Response status: incomplete"):
            provider.generate([UserMessage(role="user", content="Hi")], [])

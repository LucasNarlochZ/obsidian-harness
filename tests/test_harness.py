from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from pydantic import JsonValue, ValidationError

from obsidian_harness.agent import Agent
from obsidian_harness.__main__ import create_provider
from obsidian_harness.models import (
    AssistantMessage,
    FunctionCall,
    Message,
    SystemMessage,
    ToolCall,
    ToolDefinition,
    ToolMessage,
    UserMessage,
)
from obsidian_harness.provider import ChatCompletion, OpenAICompatibleProvider
from obsidian_harness.tools import LIST_DIRECTORY, READ_FILE, TOOLS, ListDirectoryArguments


ROOT = Path(__file__).resolve().parents[1]


def tool_call(name: str, arguments: dict[str, JsonValue], call_id: str = "call_1") -> ToolCall:
    return ToolCall(
        id=call_id,
        type="function",
        function=FunctionCall(name=name, arguments=json.dumps(arguments)),
    )


class ScriptedProvider:
    def __init__(self, *responses: AssistantMessage) -> None:
        self.responses = iter(responses)
        self.requests: list[tuple[list[Message], list[ToolDefinition]]] = []

    def generate(
        self, messages: Sequence[Message], tools: Sequence[ToolDefinition]
    ) -> AssistantMessage:
        self.requests.append((list(messages), list(tools)))
        return next(self.responses)


class FileToolTests(unittest.TestCase):
    def test_pydantic_tool_schema_comes_from_strict_argument_model(self) -> None:
        parameters = LIST_DIRECTORY.definition().function.parameters
        self.assertEqual(
            parameters,
            ListDirectoryArguments.model_json_schema(),
        )
        self.assertIs(parameters["additionalProperties"], False)
        with self.assertRaises(ValidationError):
            LIST_DIRECTORY.execute('{"path":".","recursive":"false"}')

    def test_read_file_preserves_utf8_text_and_line_endings(self) -> None:
        with TemporaryDirectory(dir=ROOT) as directory:
            note = Path(directory) / "note.md"
            note.write_bytes("# Revisão\r\n".encode("utf-8"))
            self.assertEqual(
                READ_FILE.execute(json.dumps({"path": str(note)})), "# Revisão\r\n"
            )

    def test_list_directory_defaults_to_shallow_and_does_not_follow_symlinks(self) -> None:
        with TemporaryDirectory(dir=ROOT) as directory:
            root = Path(directory)
            (root / "notes").mkdir()
            (root / "notes" / "note.md").touch()
            (root / "alias").symlink_to(root / "notes", target_is_directory=True)
            path = str(root.relative_to(ROOT))
            shallow = LIST_DIRECTORY.execute(json.dumps({"path": path}))
            self.assertEqual(
                {entry["name"]: entry["type"] for entry in shallow},
                {"alias": "symlink", "notes": "directory"},
            )
            entries = LIST_DIRECTORY.execute(json.dumps({"path": path, "recursive": True}))
            self.assertEqual(len(entries), 3)
            self.assertIn(
                {"name": "note.md", "path": str(root / "notes" / "note.md"), "type": "file"},
                entries,
            )

    def test_file_tools_reject_invalid_arguments(self) -> None:
        for name, arguments in (
            ("read_file", {}),
            ("read_file", {"path": 1}),
            ("read_file", []),
            ("list_directory", {"path": ".", "recursive": 1}),
        ):
            with self.subTest(name=name, arguments=arguments), self.assertRaises(ValidationError):
                TOOLS[name].execute(json.dumps(arguments))


class AgentTests(unittest.TestCase):
    def test_tool_results_follow_the_assistant_message_in_call_order(self) -> None:
        with TemporaryDirectory(dir=ROOT) as directory:
            first = Path(directory) / "first.md"
            second = Path(directory) / "second.md"
            first.write_text("first", encoding="utf-8")
            second.write_text("second", encoding="utf-8")
            calls = [
                tool_call("read_file", {"path": str(first)}),
                tool_call("read_file", {"path": str(second)}, "call_2"),
            ]
            assistant = AssistantMessage(role="assistant", content=None, tool_calls=calls)
            provider = ScriptedProvider(assistant, AssistantMessage(role="assistant", content="Done"))
            self.assertEqual(Agent(provider, TOOLS).send_message("Read both notes"), "Done")

        messages, schemas = provider.requests[1]
        self.assertEqual(messages[0], SystemMessage(role="system", content="You are an Obsidian assistant."))
        self.assertEqual(messages[1], UserMessage(role="user", content="Read both notes"))
        self.assertEqual(messages[2], assistant)
        self.assertEqual(
            messages[3:],
            [
                ToolMessage(role="tool", tool_call_id="call_1", content='"first"'),
                ToolMessage(role="tool", tool_call_id="call_2", content='"second"'),
            ],
        )
        self.assertEqual([schema.function.name for schema in schemas], list(TOOLS))
        self.assertEqual(schemas[1].function.parameters["required"], ["path"])

    def test_next_turn_includes_previous_assistant_answer(self) -> None:
        answer = AssistantMessage(role="assistant", content="First answer")
        provider = ScriptedProvider(answer, AssistantMessage(role="assistant", content="Second answer"))
        agent = Agent(provider, {})
        self.assertEqual(agent.send_message("First question"), "First answer")
        self.assertEqual(agent.send_message("Follow up"), "Second answer")
        self.assertEqual(provider.requests[1][0][-2:], [answer, UserMessage(role="user", content="Follow up")])

    def test_each_turn_stops_after_five_tool_rounds(self) -> None:
        call = tool_call("list_directory", {"path": "."})
        replies = [AssistantMessage(role="assistant", tool_calls=[call])] * 5
        provider = ScriptedProvider(*replies, AssistantMessage(role="assistant", content="Next turn"))
        agent = Agent(provider, TOOLS)
        self.assertIsNone(agent.send_message("Keep listing"))
        self.assertEqual(len(provider.requests), 5)
        self.assertEqual(agent.send_message("New question"), "Next turn")

    def test_failed_tool_call_leaves_conversation_ready_for_another_turn(self) -> None:
        call = tool_call("missing", {})
        provider = ScriptedProvider(
            AssistantMessage(role="assistant", tool_calls=[call]),
            AssistantMessage(role="assistant", content="Recovered"),
        )
        agent = Agent(provider, {})
        with self.assertRaisesRegex(ValueError, "Tool not found"):
            agent.send_message("Call an unknown tool")
        self.assertEqual(agent.send_message("Try again"), "Recovered")
        self.assertEqual(len(provider.requests[1][0]), 2)


class ProviderTests(unittest.TestCase):
    def test_completion_rejects_non_string_tool_arguments(self) -> None:
        with self.assertRaises(ValidationError):
            ChatCompletion.model_validate_json(
                '{"choices":[{"message":{"role":"assistant","tool_calls":'
                '[{"id":"call_1","type":"function","function":'
                '{"name":"read_file","arguments":{"path":"note.md"}}}]}}]}'
            )

    def test_openai_compatible_provider_posts_chat_completion(self) -> None:
        requests: list[tuple[str, str, object]] = []
        reply = AssistantMessage(role="assistant", content="Hello")

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, self.headers["Authorization"], data))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"choices": [{"message": reply.model_dump()}]}).encode())

            def log_message(self, format: str, *args: object) -> None:
                pass

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
            thread.start()
            try:
                provider = OpenAICompatibleProvider(
                    "test-token", "test-model", f"http://127.0.0.1:{server.server_port}/api/v1/"
                )
                call = tool_call("read_file", {"path": "note.md"})
                reasoning_details: list[dict[str, JsonValue]] = [
                    {"type": "reasoning.encrypted", "data": "opaque"},
                ]
                messages: list[Message] = [
                    UserMessage(role="user", content="Hi"),
                    AssistantMessage(
                        role="assistant", content=None, tool_calls=[call],
                        reasoning_details=reasoning_details,
                    ),
                    ToolMessage(role="tool", tool_call_id=call.id, content='"note"'),
                ]
                self.assertEqual(provider.generate(messages, [READ_FILE.definition()]), reply)
            finally:
                server.shutdown()
                thread.join()

        self.assertEqual(requests, [
            (
                "/api/v1/chat/completions",
                "Bearer test-token",
                {
                    "model": "test-model",
                    "messages": [
                        {"role": "user", "content": "Hi"},
                        {
                            "role": "assistant", "content": None,
                            "tool_calls": [call.model_dump()],
                            "reasoning_details": reasoning_details,
                        },
                        {"role": "tool", "tool_call_id": "call_1", "content": '"note"'},
                    ],
                    "tools": [READ_FILE.definition().model_dump()],
                },
            )
        ])


class CliTests(unittest.TestCase):
    def test_llm_settings_load_from_dotenv(self) -> None:
        with TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            Path(directory, ".env").write_text(
                "LLM_API_URL=http://localhost:11434/v1\nLLM_MODEL=dotenv-model\n",
                encoding="utf-8",
            )
            previous = Path.cwd()
            try:
                os.chdir(directory)
                provider = create_provider()
            finally:
                os.chdir(previous)

        self.assertIsNone(provider.api_key)
        self.assertEqual(provider.url, "http://localhost:11434/v1/chat/completions")
        self.assertEqual(provider.model, "dotenv-model")

    def test_environment_overrides_dotenv_and_keeps_openrouter_defaults(self) -> None:
        with TemporaryDirectory() as directory, patch.dict(
            os.environ, {"LLM_API_KEY": "environment-key"}, clear=True,
        ):
            Path(directory, ".env").write_text("LLM_API_KEY=dotenv-key\n", encoding="utf-8")
            previous = Path.cwd()
            try:
                os.chdir(directory)
                provider = create_provider()
            finally:
                os.chdir(previous)

        self.assertEqual(provider.api_key, "environment-key")
        self.assertEqual(provider.url, "https://openrouter.ai/api/v1/chat/completions")
        self.assertEqual(provider.model, "openrouter/free")

    def test_missing_llm_key_and_url_reports_configuration_error(self) -> None:
        with TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            previous = Path.cwd()
            try:
                os.chdir(directory)
                with self.assertRaisesRegex(ValueError, "LLM_API_KEY.*LLM_API_URL"):
                    create_provider()
            finally:
                os.chdir(previous)

    def test_llm_url_allows_a_keyless_custom_endpoint(self) -> None:
        with TemporaryDirectory() as directory, patch.dict(
            os.environ,
            {"LLM_API_KEY": "", "LLM_API_URL": "http://localhost:11434/v1", "LLM_MODEL": "local-model"},
        ):
            previous = Path.cwd()
            try:
                os.chdir(directory)
                provider = create_provider()
            finally:
                os.chdir(previous)

        self.assertIsNone(provider.api_key)
        self.assertEqual(provider.url, "http://localhost:11434/v1/chat/completions")
        self.assertEqual(provider.model, "local-model")

    def test_custom_url_does_not_inherit_legacy_openrouter_key(self) -> None:
        with TemporaryDirectory() as directory, patch.dict(
            os.environ,
            {"LLM_API_URL": "http://localhost:11434/v1", "OPENROUTER_API_KEY": "legacy-key"},
            clear=True,
        ):
            previous = Path.cwd()
            try:
                os.chdir(directory)
                provider = create_provider()
            finally:
                os.chdir(previous)

        self.assertIsNone(provider.api_key)

    def test_ollama_runs_the_cli_tool_loop_without_an_api_key(self) -> None:
        requests: list[tuple[str, str | None, dict[str, JsonValue]]] = []

        with TemporaryDirectory(dir=ROOT) as directory:
            note = Path(directory) / "note.md"
            note.write_text("# Local note", encoding="utf-8")
            call = tool_call("read_file", {"path": str(note)})
            replies = iter([
                AssistantMessage(role="assistant", content="", tool_calls=[call]),
                AssistantMessage(role="assistant", content="The title is Local note."),
            ])

            class Handler(BaseHTTPRequestHandler):
                def do_POST(self) -> None:
                    data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    requests.append((self.path, self.headers.get("Authorization"), data))
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    message = next(replies).model_dump(exclude_unset=True)
                    self.wfile.write(json.dumps({"choices": [{"message": message}]}).encode())

                def log_message(self, format: str, *args: object) -> None:
                    pass

            with HTTPServer(("127.0.0.1", 0), Handler) as server:
                thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
                thread.start()
                try:
                    result = subprocess.run(
                        [sys.executable, "-m", "obsidian_harness"], cwd=ROOT,
                        input="Read my note\nexit\n", capture_output=True, text=True, timeout=5,
                        env={
                            **os.environ,
                            "OBSIDIAN_HARNESS_PROVIDER": "ollama",
                            "OPENROUTER_API_KEY": "",
                            "OLLAMA_MODEL": "local-model",
                            "OLLAMA_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1",
                        },
                    )
                finally:
                    server.shutdown()
                    thread.join()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("The title is Local note.", result.stdout)
        self.assertEqual([(path, auth) for path, auth, _ in requests], [("/v1/chat/completions", None)] * 2)
        self.assertEqual(requests[0][2]["model"], "local-model")
        self.assertEqual(requests[0][2]["reasoning_effort"], "none")
        self.assertEqual(
            requests[1][2]["messages"],
            [
                {"role": "system", "content": "You are an Obsidian assistant."},
                {"role": "user", "content": "Read my note"},
                {"role": "assistant", "content": "", "tool_calls": [call.model_dump()]},
                {"role": "tool", "tool_call_id": "call_1", "content": '"# Local note"'},
            ],
        )

    def test_ollama_reports_missing_model(self) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "obsidian_harness"], cwd=ROOT,
            input="Read a note\n", capture_output=True, text=True, timeout=5,
            env={**os.environ, "OBSIDIAN_HARNESS_PROVIDER": "ollama", "OLLAMA_MODEL": ""},
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("OLLAMA_MODEL", result.stderr)

    def test_module_exits_without_an_api_key_on_exit_or_eof(self) -> None:
        env = {
            key: value for key, value in os.environ.items()
            if key not in {"OPENROUTER_API_KEY", "OBSIDIAN_HARNESS_PROVIDER"}
        }
        for stdin in ("exit\n", ""):
            with self.subTest(stdin=stdin):
                result = subprocess.run(
                    [sys.executable, "-m", "obsidian_harness"], cwd=ROOT,
                    input=stdin, capture_output=True, text=True, env=env, timeout=5,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout, "You: ")

    def test_module_reports_missing_key_when_a_prompt_is_submitted(self) -> None:
        env = {
            key: value for key, value in os.environ.items()
            if key not in {
                "OPENROUTER_API_KEY", "OBSIDIAN_HARNESS_PROVIDER",
                "LLM_API_KEY", "LLM_API_URL", "LLM_MODEL",
            }
        }
        env["PYTHONPATH"] = str(ROOT)
        with TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-m", "obsidian_harness"], cwd=directory,
                input="Read a note\n", capture_output=True, text=True, env=env, timeout=5,
            )
        self.assertEqual(result.returncode, 1)
        self.assertIn("LLM_API_KEY or LLM_API_URL", result.stderr)

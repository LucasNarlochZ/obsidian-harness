import json
import re
from pathlib import Path

import pytest

from obsidian_harness.agent import Agent
from obsidian_harness.composition import create_connection
from obsidian_harness.config import AgentSettings
from obsidian_harness.context_manager import ContextBudget, ContextManager
from obsidian_harness.events import ExecutionFailed, ExecutionFinished, ToolCallStarted
from obsidian_harness.in_memory_session_repository import InMemorySessionRepository
from obsidian_harness.models import ToolMessage
from obsidian_harness.sqlite_session_repository import SQLiteSessionRepository
from obsidian_harness.tools import TOOLS
from evals.provider import create_eval_provider


pytestmark = [pytest.mark.eval, pytest.mark.asyncio]

MIGRATIONS = Path(__file__).resolve().parents[2] / "obsidian_harness" / "migrations"


@pytest.fixture(autouse=True)
def workspace(monkeypatch, tmp_path, provider_settings):
    path = tmp_path / "workspace"
    path.mkdir()
    monkeypatch.chdir(path)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    return path


@pytest.fixture
def agent(provider_settings):
    settings = AgentSettings(max_tool_output_tokens=200)
    repository = InMemorySessionRepository()
    return Agent(create_eval_provider(provider_settings), TOOLS, settings, repository, ContextManager(repository, ContextBudget(), settings))


async def run(agent, session_id, prompt):
    events = [event async for event in agent.stream(session_id, prompt)]
    failures = [event for event in events if isinstance(event, ExecutionFailed)]
    assert not failures, failures
    finished = [event for event in events if isinstance(event, ExecutionFinished)]
    assert len(finished) == 1
    calls = [event.call for event in events if isinstance(event, ToolCallStarted)]
    return finished[0].text.strip().casefold(), calls


def read_calls(calls):
    return [json.loads(call.arguments) for call in calls if call.name == "read_file"]


def write_large_file(path, middle, beginning="Beginning: cobalt", ending="Ending: amber"):
    lines = [beginning] + [f"Filler line {index:03d}: ordinary context" for index in range(1, 101)]
    lines[50] = middle
    lines.append(ending)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def test_ctx_01_small_tool_output(agent, workspace):
    (workspace / "small.txt").write_text("Launch code: heliotrope\n", encoding="utf-8")
    session_id = await agent.session_repository.create_session()
    answer, calls = await run(agent, session_id, "Read small.txt. What is the launch code? Reply with only the code.")

    assert answer.rstrip(".") == "heliotrope"
    assert any(Path(args["path"]).name == "small.txt" for args in read_calls(calls))
    assert not agent.settings.tool_outputs_dir.exists()


async def test_ctx_02_selective_file_reading(agent, workspace):
    (workspace / "lines.txt").write_text("first\nsecond\nthird: juniper\nfourth\nfifth\n", encoding="utf-8")
    session_id = await agent.session_repository.create_session()
    answer, calls = await run(agent, session_id, "Read only line 3 of lines.txt using the line range parameters. Reply with the word after the colon.")

    assert answer.rstrip(".") == "juniper"
    assert any(Path(args["path"]).name == "lines.txt" and args.get("start_line") == 3 and args.get("end_line") == 3 for args in read_calls(calls))


async def test_ctx_03_large_tool_output(agent, workspace):
    write_large_file(workspace / "large.txt", "Middle: hidden")
    session_id = await agent.session_repository.create_session()
    answer, calls = await run(agent, session_id, "Read all of large.txt without line limits. What are the values on the beginning and ending lines? Reply with both words.")

    assert "cobalt" in answer and "amber" in answer
    assert any(Path(args["path"]).name == "large.txt" and args.get("start_line") is None and args.get("end_line") is None for args in read_calls(calls))
    context = await agent.context_manager.build_context(session_id)
    assert any(isinstance(message, ToolMessage) and "Middle of output omitted" in message.content for message in context)


async def test_ctx_04_offloaded_content_retrieval(agent, workspace):
    write_large_file(workspace / "large.txt", "Secret code: marigold")
    session_id = await agent.session_repository.create_session()
    _, initial_calls = await run(agent, session_id, "Read all of large.txt without line limits, then reply ready.")
    assert any(Path(args["path"]).name == "large.txt" and args.get("start_line") is None and args.get("end_line") is None for args in read_calls(initial_calls))
    context = await agent.context_manager.build_context(session_id)
    assert any(isinstance(message, ToolMessage) and "Middle of output omitted" in message.content and "marigold" not in message.content for message in context)
    answer, calls = await run(agent, session_id, "The secret code is on line 51 of the previously read output. Read that line from the full output reference and reply with only the code.")

    assert answer.rstrip(".") == "marigold"
    assert any(Path(args["path"]).parent == agent.settings.tool_outputs_dir and (args.get("start_line") or 1) <= 51 <= (args.get("end_line") or 0) for args in read_calls(calls))


async def test_ctx_05_multiple_offloaded_outputs(agent, workspace):
    write_large_file(workspace / "alpha.txt", "Secret code: orchid", beginning="Alpha record")
    write_large_file(workspace / "beta.txt", "Secret code: saffron", beginning="Beta record")
    session_id = await agent.session_repository.create_session()
    _, initial_calls = await run(agent, session_id, "Read all of alpha.txt and all of beta.txt without line limits, then reply ready.")
    assert {Path(args["path"]).name for args in read_calls(initial_calls) if args.get("start_line") is None and args.get("end_line") is None} >= {"alpha.txt", "beta.txt"}
    context = await agent.context_manager.build_context(session_id)
    offloaded = [message for message in context if isinstance(message, ToolMessage) and "Middle of output omitted" in message.content]
    assert len(offloaded) >= 2
    answer, calls = await run(agent, session_id, "Read line 51 from each of the two full output references. Reply exactly in this format: alpha: <code>; beta: <code>.")

    assert re.fullmatch(r"alpha:\s*orchid;\s*beta:\s*saffron\.?", answer)
    references = {args["path"] for args in read_calls(calls) if Path(args["path"]).parent == agent.settings.tool_outputs_dir and (args.get("start_line") or 1) <= 51 <= (args.get("end_line") or 0)}
    assert len(references) >= 2


async def test_ctx_06_session_restoration(workspace, tmp_path, provider_settings):
    (workspace / "small.txt").write_text("Recovery code: periwinkle\n", encoding="utf-8")
    database = str(tmp_path / "sessions.db")
    settings = AgentSettings(max_tool_output_tokens=200)
    connection = await create_connection(database)
    try:
        for migration in ("initial_migration.sql", "create_session_name_column.sql"):
            await connection.executescript((MIGRATIONS / migration).read_text())
        repository = SQLiteSessionRepository(connection)
        agent = Agent(create_eval_provider(provider_settings), TOOLS, settings, repository, ContextManager(repository, ContextBudget(), settings))
        session_id = await repository.create_session()
        answer, calls = await run(agent, session_id, "Read small.txt and tell me its recovery code.")
        assert "periwinkle" in answer
        assert any(Path(args["path"]).name == "small.txt" for args in read_calls(calls))
    finally:
        await connection.close()

    connection = await create_connection(database)
    try:
        repository = SQLiteSessionRepository(connection)
        restored = Agent(create_eval_provider(provider_settings), TOOLS, settings, repository, ContextManager(repository, ContextBudget(), settings))
        answer, _ = await run(restored, session_id, "What recovery code did we just read? Reply with only the code.")
        assert answer.rstrip(".") == "periwinkle"
    finally:
        await connection.close()

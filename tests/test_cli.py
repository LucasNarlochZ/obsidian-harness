from typing import cast

import pytest

from obsidian_harness.agent import Agent as HarnessAgent
from obsidian_harness.in_memory_session_repository import InMemorySessionRepository


@pytest.mark.asyncio
async def test_cli_names_lists_and_resumes_sessions(monkeypatch, capsys):
    from obsidian_harness.cli import CLI

    repository = InMemorySessionRepository()
    existing_id = await repository.create_session("Existing session")
    prompts = iter(["first prompt", "list_sessions", "resume_session", existing_id, "another prompt", "exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(prompts))

    class Agent:
        async def stream(self, session_id, prompt):
            yield session_id, prompt

        def get_context_size(self):
            return 0

    received = []
    cli = CLI(repository, cast(HarnessAgent, Agent()))
    monkeypatch.setattr(cli, "display_event", received.append)
    assert await cli.run() == 0

    sessions = await repository.list_sessions()
    assert [(s.id, s.name) for s in sessions] == [(existing_id, "Existing session"), (sessions[1].id, "first prompt")]
    assert received == [(sessions[1].id, "first prompt"), (existing_id, "another prompt")]
    output = capsys.readouterr().out
    assert f"{existing_id}  Existing session" in output
    assert f"{sessions[1].id}  first prompt" in output


@pytest.mark.asyncio
async def test_resume_trims_id_and_renders_conversation(monkeypatch, capsys):
    from obsidian_harness.cli import CLI
    from obsidian_harness.models import AssistantMessage, ToolMessage, UserMessage

    repository = InMemorySessionRepository()
    session_id = await repository.create_session("Earlier question")
    await repository.append_message(session_id, UserMessage(role="user", content="Earlier question"))
    await repository.append_message(session_id, AssistantMessage(role="assistant", content="Earlier answer"))
    await repository.append_message(session_id, ToolMessage(role="tool", tool_call_id="call", content="internal result"))
    await repository.append_message(session_id, AssistantMessage(role="assistant", content=None))
    prompts = iter(["resume_session", f"  {session_id}\t", "exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(prompts))

    cli = CLI(repository, cast(HarnessAgent, None))
    assert await cli.run() == 0
    output = capsys.readouterr().out
    assert "You: Earlier question\nAssistant: Earlier answer\n" in output
    assert "internal result" not in output
    assert "Desired session does not exist" not in output


@pytest.mark.asyncio
async def test_composition_initializes_agent_before_cli_runs(monkeypatch, tmp_path):
    from obsidian_harness import composition

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    provider = object()
    monkeypatch.setattr(composition, "create_provider", lambda: provider)
    cli, connection = await composition.create_cli()
    try:
        assert isinstance(cli.agent, HarnessAgent)
        assert cli.agent.provider is provider
        assert cli.agent.session_repository is cli.sessions
        assert (tmp_path / "sessions.db").exists()
    finally:
        await connection.close()

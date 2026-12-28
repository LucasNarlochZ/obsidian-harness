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

    received = []
    cli = CLI(repository, lambda: cast(HarnessAgent, Agent()))
    monkeypatch.setattr(cli, "display_event", received.append)
    assert await cli.run() == 0

    sessions = await repository.list_sessions()
    assert [(s.id, s.name) for s in sessions] == [(existing_id, "Existing session"), (sessions[1].id, "first prompt")]
    assert received == [(sessions[1].id, "first prompt"), (existing_id, "another prompt")]
    output = capsys.readouterr().out
    assert f"{existing_id}  Existing session" in output
    assert f"{sessions[1].id}  first prompt" in output

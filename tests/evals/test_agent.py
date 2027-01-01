from collections import defaultdict
import json

from obsidian_harness.events import ExecutionFinished, ToolCallStarted
import pytest


pytestmark = pytest.mark.eval


from pathlib import Path
from obsidian_harness.agent import Agent
from obsidian_harness.config import AgentSettings
from obsidian_harness.context_manager import ContextBudget, ContextManager
from obsidian_harness.in_memory_session_repository import InMemorySessionRepository
from evals.provider import create_eval_provider
from obsidian_harness.tools import TOOLS


@pytest.fixture(autouse=True)
def workspace(monkeypatch, provider_settings):
    path = Path(__file__).resolve().parent.parent / "sample_vault"
    monkeypatch.chdir(path)
    return path


@pytest.fixture
def agent(provider_settings):
    repository = InMemorySessionRepository()
    settings = AgentSettings()
    return Agent(create_eval_provider(provider_settings), TOOLS, settings, repository, ContextManager(repository, ContextBudget(), settings))


@pytest.mark.asyncio
async def test_can_list_local_files(agent):
    prompt = "what is in the current directory?"
    events_by_type = defaultdict(list)

    session_id = await agent.session_repository.create_session()
    async for event in agent.stream(session_id, prompt):
        events_by_type[type(event)].append(event)

    assert ExecutionFinished in events_by_type

    response = events_by_type[ExecutionFinished][0].text

    assert "Home.md" in response
    assert len(events_by_type[ToolCallStarted]) == 1
    assert any(
        event.call.name == "list_directory" for event in events_by_type[ToolCallStarted]
    )


@pytest.mark.asyncio
async def test_answer_garden_open_date(agent):
    prompt = "When will the community garden open?"
    events_by_type = defaultdict(list)

    session_id = await agent.session_repository.create_session()
    async for event in agent.stream(session_id, prompt):
        events_by_type[type(event)].append(event)

    assert ExecutionFinished in events_by_type

    response = events_by_type[ExecutionFinished][0].text

    assert "May 16" in response

from pathlib import Path

import pytest

from obsidian_harness.agent import Agent
from obsidian_harness.config import AgentSettings
from obsidian_harness.context_manager import ContextBudget, ContextManager
from obsidian_harness.in_memory_session_repository import InMemorySessionRepository
from evals.provider import create_eval_provider
from obsidian_harness.events import ExecutionFailed, ExecutionFinished
from obsidian_harness.tools import TOOLS


pytestmark = [pytest.mark.eval, pytest.mark.asyncio]


@pytest.fixture(autouse=True)
def workspace(monkeypatch, provider_settings):
    monkeypatch.chdir(Path(__file__).resolve().parent.parent / "sample_vault")


@pytest.fixture
def agent(provider_settings):
    repository = InMemorySessionRepository()
    settings = AgentSettings()
    return Agent(create_eval_provider(provider_settings), TOOLS, settings, repository, ContextManager(repository, ContextBudget(), settings))


async def answer(agent, prompt):
    session_id = await agent.session_repository.create_session()
    async for event in agent.stream(session_id, prompt):
        if isinstance(event, ExecutionFailed):
            pytest.fail(f"Agent execution failed: {event.error}")
        if isinstance(event, ExecutionFinished):
            return event.text.strip().casefold()
    pytest.fail("Agent execution ended without a final answer")


async def test_latest_volunteer_count(agent):
    response = await answer(
        agent,
        "Using the latest information in the vault, how many garden volunteers "
        "are confirmed and how many more are needed to reach the target? "
        "Reply using only this format: confirmed: <number>; needed: <number>. "
        "Use digits for both numbers.",
    )
    assert response.rstrip(".") == "confirmed: 6; needed: 2"


async def test_water_inspection_and_confirmation(agent):
    response = await answer(
        agent,
        "Using the latest information in the vault, did the garden water "
        "inspection pass, and has written confirmation been received? "
        "Reply using only this format: inspection passed: <yes or no>; "
        "written confirmation received: <yes or no>.",
    )
    assert response.rstrip(".") == (
        "inspection passed: yes; written confirmation received: no"
    )


async def test_garden_budget_after_rain_barrel(agent):
    response = await answer(
        agent,
        "If the proposed rain barrel and stand are approved and paid from the "
        "garden budget, with no other spending, what would the remaining garden "
        "budget be? Has that purchase already been approved? Keep the seed "
        "library budget separate. Reply using only this format: remaining: "
        "<dollar amount>; already approved: <yes or no>. Use digits for the "
        "amount and include the dollar sign.",
    )
    assert response.rstrip(".") == "remaining: $535; already approved: no"

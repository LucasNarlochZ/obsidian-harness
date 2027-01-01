import subprocess
from pathlib import Path

import pytest

from obsidian_harness.agent import Agent
from obsidian_harness.events import ExecutionFailed, ExecutionFinished
from evals.provider import load_provider_settings
from evals.records import append_record, trace_stream


@pytest.fixture(autouse=True)
def require_provider(workspace, provider_settings):
    if not provider_settings.api_key and not provider_settings.api_url:
        pytest.skip("Live evaluations require LLM_API_KEY or LLM_API_URL")


@pytest.fixture
def provider_settings():
    return load_provider_settings(Path(__file__).resolve().parents[2])


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.when == "call":
        item.eval_report = report


@pytest.fixture(autouse=True)
def record_executions(request, monkeypatch):
    executions = []
    original = Agent.stream

    async def stream(agent, session_id, message):
        trace = []
        async for event in trace_stream(original(agent, session_id, message), message, trace):
            if isinstance(event, (ExecutionFinished, ExecutionFailed)):
                executions.append((event, trace))
            yield event

    monkeypatch.setattr(Agent, "stream", stream)
    yield
    if not executions:
        return
    root = Path(__file__).resolve().parents[2]
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=root,
        capture_output=True, text=True, check=False,
    )
    report = getattr(request.node, "eval_report", None)
    for event, trace in executions:
        append_record(
            root / "tests" / "evals" / "results.jsonl",
            request.node.name.removeprefix("test_"),
            commit.stdout.strip() if commit.returncode == 0 else None,
            bool(report and report.passed and isinstance(event, ExecutionFinished)),
            event.summary,
            trace,
        )

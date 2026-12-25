import json
from collections.abc import AsyncIterator
from pathlib import Path

from obsidian_harness.events import AgentEvent, ExecutionSummary, TextDelta


async def trace_stream(
    events: AsyncIterator[AgentEvent], prompt: str, trace: list[dict]
) -> AsyncIterator[AgentEvent]:
    trace.append({"type": "input", "text": prompt})
    async for event in events:
        if not isinstance(event, TextDelta):
            trace.append(event.model_dump(mode="json"))
        yield event


def append_record(
    path: Path, case: str, git_commit: str | None, success: bool,
    summary: ExecutionSummary, trace: list[dict],
) -> None:
    record = {
        "case": case, "model": summary.model, "git_commit": git_commit,
        "success": success, **summary.model_dump(exclude={"model"}), "trace": trace,
    }
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(record, ensure_ascii=False) + "\n")

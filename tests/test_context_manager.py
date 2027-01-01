import pytest

from obsidian_harness.config import AgentSettings
from obsidian_harness.context_manager import ContextBudget, ContextManager
from obsidian_harness.in_memory_session_repository import InMemorySessionRepository
from obsidian_harness.models import ToolMessage, UserMessage
from obsidian_harness.tools import ReadFileArguments, read_file


@pytest.mark.asyncio
async def test_large_tool_output_is_offloaded_without_changing_history(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    settings = AgentSettings(max_tool_output_tokens=100)
    repository = InMemorySessionRepository()
    session_id = await repository.create_session()
    original = "first line\n" + "middle\n" * 100 + "last line\n"
    message = ToolMessage(role="tool", tool_call_id="call-1", content=original)
    await repository.append_message(session_id, UserMessage(role="user", content="read"))
    await repository.append_message(session_id, message)
    manager = ContextManager(repository, ContextBudget(), settings)

    context = await manager.build_context(session_id)
    output = context[-1].content
    output_file = settings.tool_outputs_dir / f"{session_id}-call-1.log"

    assert len(output) <= 400
    assert output.startswith("first line\n")
    assert output.endswith("last line\n")
    assert str(output_file) in output
    assert "Total lines: 102" in output
    assert output_file.read_text() == original
    assert read_file(ReadFileArguments(path=str(output_file), start_line=2, end_line=3)) == "middle\nmiddle\n"
    assert (await repository.list_messages(session_id))[-1] == message
    assert manager.get_context_size() == manager.estimate_tokens(context)
    assert await manager.build_context(session_id) == context


def test_tool_output_at_limit_is_not_offloaded(tmp_path):
    settings = AgentSettings(data_dir=tmp_path, max_tool_output_tokens=10)
    manager = ContextManager(InMemorySessionRepository(), ContextBudget(), settings)

    assert manager.offload_tool_output("session", "call", "x" * 40) == "x" * 40
    assert not settings.tool_outputs_dir.exists()


def test_tool_output_limit_too_small_for_reference(tmp_path):
    settings = AgentSettings(data_dir=tmp_path, max_tool_output_tokens=1)
    manager = ContextManager(InMemorySessionRepository(), ContextBudget(), settings)

    with pytest.raises(ValueError, match="too small"):
        manager.offload_tool_output("session", "call", "long output")
    assert not settings.tool_outputs_dir.exists()

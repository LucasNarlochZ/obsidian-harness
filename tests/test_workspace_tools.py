import pytest

from obsidian_harness.in_memory_session_repository import InMemorySessionRepository
from obsidian_harness.models import SystemMessage
from obsidian_harness.tools import ListDirectoryArguments, ReadFileArguments, list_directory, read_file


@pytest.mark.asyncio
async def test_system_prompt_identifies_workspace(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    repository = InMemorySessionRepository()
    session_id = await repository.create_session()
    message = (await repository.list_messages(session_id))[0]
    assert isinstance(message, SystemMessage)
    prompt = message.content
    assert str(tmp_path) in prompt
    assert '"."' in prompt


@pytest.mark.parametrize("tool,arguments", [
    (read_file, ReadFileArguments(path="../outside")),
    (list_directory, ListDirectoryArguments(path="..")),
])
def test_tools_reject_paths_outside_workspace(tool, arguments, monkeypatch, tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    with pytest.raises(ValueError, match="workspace"):
        tool(arguments)


def test_read_file_rejects_symlink_outside_workspace(monkeypatch, tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.write_text("secret")
    (workspace / "link").symlink_to(outside)
    monkeypatch.chdir(workspace)
    with pytest.raises(ValueError, match="workspace"):
        read_file(ReadFileArguments(path="link"))


def test_recursive_listing_is_limited_and_reports_truncation(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for index in range(105):
        (tmp_path / str(index)).mkdir()
    result = list_directory(ListDirectoryArguments(path=".", recursive=True))
    assert len(result["entries"]) == 100
    assert result["truncated"] is True


def test_small_listing_is_not_truncated(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "note.md").write_text("note")
    result = list_directory(ListDirectoryArguments(path="."))
    assert result["truncated"] is False
    assert result["entries"][0]["name"] == "note.md"

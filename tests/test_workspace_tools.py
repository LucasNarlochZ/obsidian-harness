import pytest
from pydantic import ValidationError

from obsidian_harness.in_memory_session_repository import InMemorySessionRepository
from obsidian_harness.models import SystemMessage
from obsidian_harness.tools import ListDirectoryArguments, ReadFileArguments, list_directory, read_file


def test_read_file_selects_inclusive_line_range(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "note.txt").write_text("one\ntwo\nthree\nfour\n")
    assert read_file(ReadFileArguments(path="note.txt", start_line=2, end_line=3)) == "two\nthree\n"
    assert read_file(ReadFileArguments(path="note.txt", end_line=2)) == "one\ntwo\n"
    assert read_file(ReadFileArguments(path="note.txt", start_line=4)) == "four\n"
    assert read_file(ReadFileArguments(path="note.txt", start_line=5)) == ""


@pytest.mark.parametrize("bounds", [{"start_line": 0}, {"end_line": 0}, {"start_line": 3, "end_line": 2}])
def test_read_file_rejects_invalid_ranges(bounds):
    with pytest.raises(ValidationError):
        ReadFileArguments(path="note.txt", **bounds)


def test_read_file_accepts_tool_output_directory(monkeypatch, tmp_path):
    workspace = tmp_path / "vault"
    workspace.mkdir()
    output_dir = tmp_path / "data" / "tool_outputs"
    output_dir.mkdir(parents=True)
    output = output_dir / "result.log"
    output.write_text("result")
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    assert read_file(ReadFileArguments(path=str(output))) == "result"
    secret = tmp_path / "data" / "secret"
    secret.write_text("secret")
    (output_dir / "link").symlink_to(secret)
    with pytest.raises(ValueError, match="workspace"):
        read_file(ReadFileArguments(path=str(output_dir / "link")))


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

from obsidian_harness.config import LLMSettings

import pytest

pytestmark = pytest.mark.unit


def test_default_model_uses_openai(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LLM_MODEL", raising=False)

    assert LLMSettings().model == "gpt-4.1-mini"


def test_execution_turns_default_and_dotenv(monkeypatch, tmp_path):
    from obsidian_harness.config import AgentSettings

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MAX_TURNS_PER_EXECUTION", raising=False)
    assert AgentSettings().max_turns_per_execution == 30
    (tmp_path / ".env").write_text("MAX_TURNS_PER_EXECUTION=4\n")
    assert AgentSettings().max_turns_per_execution == 4
    monkeypatch.setenv("MAX_TURNS_PER_EXECUTION", "2")
    assert AgentSettings().max_turns_per_execution == 2


@pytest.mark.parametrize("value", ["0", "-1", "invalid"])
def test_execution_turns_must_be_positive(monkeypatch, tmp_path, value):
    from obsidian_harness.config import AgentSettings
    from pydantic import ValidationError

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MAX_TURNS_PER_EXECUTION", value)
    with pytest.raises(ValidationError):
        AgentSettings()

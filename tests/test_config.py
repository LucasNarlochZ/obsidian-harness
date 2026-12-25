from obsidian_harness.config import LLMSettings

import pytest

pytestmark = pytest.mark.unit


def test_default_model_uses_openai(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LLM_MODEL", raising=False)

    assert LLMSettings().model == "gpt-4.1-mini"

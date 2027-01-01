from obsidian_harness.config import LLMSettings


def test_eval_provider_settings_use_project_dotenv_after_workspace_change(monkeypatch, tmp_path):
    from evals.provider import load_provider_settings

    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_text("LLM_API_KEY=dotenv-key\nLLM_MODEL=dotenv-model\n")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_URL", raising=False)
    monkeypatch.setenv("LLM_MODEL", "environment-model")

    settings = load_provider_settings(project)

    assert settings.api_key == "dotenv-key"
    assert settings.model == "environment-model"


def test_eval_provider_uses_loaded_settings(monkeypatch):
    from evals import provider

    calls = []
    monkeypatch.setattr(provider, "OpenAICompatibleProvider", lambda *args: calls.append(args))
    settings = LLMSettings(api_key="example", api_url="https://example.test/v1", model="test-model", _env_file=None)

    provider.create_eval_provider(settings)

    assert calls == [("example", "test-model", "https://example.test/v1")]

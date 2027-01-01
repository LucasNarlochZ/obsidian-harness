from pathlib import Path
from pydantic import Field, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="LLM_", env_file=".env", extra="ignore", env_ignore_empty=True
    )

    api_key: str | None = None
    api_url: str | None = None
    model: str = "gpt-4.1-mini"


class AgentSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", env_ignore_empty=True
    )

    max_turns_per_execution: int = Field(default=30, gt=0)

    data_dir: Path = Path.home() / ".local" / "share" / "obsidian-harness"

    max_tool_output_tokens: int = 8192

    @computed_field
    @property
    def tool_outputs_dir(self) -> Path:
        return self.data_dir / "tool_outputs"

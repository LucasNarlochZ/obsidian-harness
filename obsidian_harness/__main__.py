import os
import sys

from .agent import Agent
from .provider import OpenAICompatibleProvider
from .tools import TOOLS


def create_provider() -> OpenAICompatibleProvider:
    provider = os.environ.get("OBSIDIAN_HARNESS_PROVIDER", "openrouter")
    if provider == "ollama":
        model = os.environ.get("OLLAMA_MODEL")
        if not model:
            raise ValueError("Set OLLAMA_MODEL to an installed Ollama model that supports tools.")
        base_url = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
        return OpenAICompatibleProvider(None, model, base_url, reasoning_effort="none")

    if provider == "openrouter":
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("Set OPENROUTER_API_KEY before sending a prompt.")
        return OpenAICompatibleProvider(api_key, "openrouter/free", "https://openrouter.ai/api/v1")

    raise ValueError("Set OBSIDIAN_HARNESS_PROVIDER to openrouter or ollama.")


def main() -> int:
    agent: Agent | None = None
    try:
        while True:
            prompt = input("You: ")
            if prompt == "exit":
                return 0
            if agent is None:
                agent = Agent(create_provider(), TOOLS)
            response = agent.send_message(prompt)
            print("undefined" if response is None else response)
    except EOFError:
        return 0
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

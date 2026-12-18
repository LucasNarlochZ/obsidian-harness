import os
import sys

from .agent import Agent
from .config import LLMSettings
from .provider import OpenAICompatibleProvider
from .tools import TOOLS


def create_provider() -> OpenAICompatibleProvider:

    settings = LLMSettings()
    api_key = settings.api_key
    if not api_key and not settings.api_url:
        raise ValueError("Set LLM_API_KEY or LLM_API_URL before sending a prompt.")
    if not settings.api_url:
        return OpenAICompatibleProvider(api_key, settings.model)

    return OpenAICompatibleProvider(api_key, settings.model, settings.api_url)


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


if __name__ == "__main__":
    raise SystemExit(main())

from collections.abc import Mapping
import json

from .models import Message, SystemMessage, ToolMessage, UserMessage
from .provider import LLMProvider
from .tools import RegisteredTool


class Agent:
    def __init__(self, provider: LLMProvider, tools: Mapping[str, RegisteredTool]) -> None:
        self.provider = provider
        self.tools = tools
        self.messages: list[Message] = [
            SystemMessage(role="system", content="You are an Obsidian assistant."),
        ]

    def send_message(self, message: str) -> str | None:
        messages: list[Message] = [*self.messages, UserMessage(role="user", content=message)]
        definitions = [tool.definition() for tool in self.tools.values()]

        for _ in range(5):
            response = self.provider.generate(messages, definitions)
            messages.append(response)
            calls = response.tool_calls
            if not calls:
                self.messages = messages
                return response.content

            for call in calls:
                name = call.function.name
                tool = self.tools.get(name)
                if tool is None:
                    raise ValueError(f"Tool not found: {name}")

                arguments = call.function.arguments
                print(f"Executando tool: {name}, args: {arguments}")
                output = tool.execute(arguments)
                messages.append(
                    ToolMessage(
                        role="tool",
                        tool_call_id=call.id,
                        content=json.dumps(output, ensure_ascii=False),
                    )
                )

        self.messages = messages
        return None

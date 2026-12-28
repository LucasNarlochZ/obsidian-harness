import sys

from obsidian_harness.agent import Agent
from obsidian_harness.events import (
    ExecutionFailed,
    ExecutionFinished,
    ExecutionStarted,
    TextDelta,
    ToolCallFailed,
    ToolCallStarted,
)
from obsidian_harness.models import AssistantMessage, UserMessage
from obsidian_harness.types.repository import SessionRepository


class CLI:
    def __init__(self, sessions: SessionRepository, agent: Agent):
        self.sessions = sessions
        self.agent = agent

    async def run(self) -> int:
        session_id: str | None = None
        try:
            while True:
                prompt = input("You: ")
                if prompt == "exit":
                    return 0
                if prompt == "list_sessions":
                    print("Sessions:")
                    for session in await self.sessions.list_sessions():
                        print(f"{session.id}  {session.name}")
                    continue
                if prompt == "resume_session":
                    requested_id = input("Session id: ").strip()
                    if any(
                        session.id == requested_id
                        for session in await self.sessions.list_sessions()
                    ):
                        session_id = requested_id
                        for message in await self.sessions.list_messages(session_id):
                            if isinstance(message, UserMessage):
                                print(f"You: {message.content}")
                            elif (
                                isinstance(message, AssistantMessage)
                                and message.content
                            ):
                                print(f"Assistant: {message.content}")
                    else:
                        print("Desired session does not exist")
                    continue
                if session_id is None:
                    session_id = await self.sessions.create_session(prompt)
                async for event in self.agent.stream(session_id, prompt):
                    self.display_event(event)
                print(f"Total Context: {self.agent.get_context_size()}")
        except EOFError:
            return 0
        except KeyboardInterrupt:
            print(file=sys.stderr)
            return 130

    @staticmethod
    def display_event(event):
        match event:
            case ExecutionStarted():
                print("Execution started")
            case ToolCallStarted():
                print(f"Calling tool: {event.call.name}, {event.call.arguments}")
            case TextDelta():
                print(event.content, end="")
            case ToolCallFailed():
                print(f"Tool call failed: {event.error}")
            case ExecutionFailed():
                print(f"Execution failed: {event.error}")
            case ExecutionFinished():
                print()
                print("Execution finished")
                print(f"Output tokens: {event.summary.output_tokens}")

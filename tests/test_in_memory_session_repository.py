import pytest

from obsidian_harness.in_memory_session_repository import InMemorySessionRepository
from obsidian_harness.models import UserMessage


@pytest.mark.asyncio
async def test_sessions_store_ordered_messages_independently():
    repository = InMemorySessionRepository()
    first = await repository.create_session()
    second = await repository.create_session()
    message = UserMessage(role="user", content="Hello")

    await repository.append_message(first, message)

    assert first != second
    assert [session.id for session in await repository.list_sessions()] == [first, second]
    assert (await repository.list_messages(first))[1:] == [message]
    assert len(await repository.list_messages(second)) == 1
    assert (await repository.list_messages(first))[0].role == "system"

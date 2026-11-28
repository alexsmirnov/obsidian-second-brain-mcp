"""Chat model fake for tests that exercise structured relevance selection."""

from typing import Any, cast

from langchain_core.language_models import BaseChatModel

type Reply = dict[str, Any] | list[str] | BaseException

UNUSABLE_REPLIES: list[dict[str, Any]] = [
    {"ids": []},
    {},
    {"ids": ["not-an-offered-id"]},
]


class _StructuredModel:
    def __init__(self, owner: "ScriptedChatModel") -> None:
        self._owner = owner

    async def ainvoke(self, messages):
        self._owner.calls.append(messages)
        reply = self._owner.next_reply()
        if isinstance(reply, BaseException):
            raise reply
        return self._owner.schema.model_validate(reply)


class ScriptedChatModel:
    """Validates scripted replies against the schema the code under test asked for.

    Replies run through the real schema, so an empty or unknown selection fails
    validation exactly as it would with a real model. The last reply repeats when
    the script runs out only if ``repeat_last`` is set.
    """

    def __init__(self, replies: list[Reply], *, repeat_last: bool = False) -> None:
        self._replies = list(replies)
        self._repeat_last = repeat_last
        self.calls: list[Any] = []
        self.schema: Any = None

    def as_chat_model(self) -> BaseChatModel:
        """This fake typed as the chat model that the code under test expects."""
        return cast(BaseChatModel, self)

    def next_reply(self) -> Reply:
        if self._repeat_last and len(self._replies) == 1:
            return self._replies[0]
        return self._replies.pop(0)  # IndexError on an unexpected extra call

    def with_structured_output(self, schema, **options):
        self.schema = schema
        return _StructuredModel(self)
